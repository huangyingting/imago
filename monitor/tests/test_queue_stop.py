"""Safety checks for the coordinated empty-queue shutdown policy."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml
from file_control_store import FileControlStore
from service_config import vm_state_key
from state_store import StateStore

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "queue_stop"))
import coordination
import distributor
import watch


class ProbeTests(unittest.TestCase):
    def run_probe(self, status, jobs, *, indexed=(), files=(), second=None, pending=0, database=None):
        responses = [status, jobs, second or status, jobs]
        streams = [io.StringIO(json.dumps(value)) for value in responses]
        if database is None:
            database = mock.MagicMock()
            database.execute.return_value.fetchall.return_value = list(indexed)
            database.execute.return_value.fetchone.return_value = (pending,)
        self.database = database
        output = io.StringIO()
        with (
            mock.patch("urllib.request.urlopen", side_effect=streams),
            mock.patch(
                "builtins.open",
                return_value=io.BytesIO(b'sources = ["/data/imago/prompts/**/*.txt"]'),
            ),
            mock.patch.object(sqlite3, "connect", return_value=database),
            mock.patch.object(Path, "rglob", return_value=iter(files)),
            contextlib.redirect_stdout(output),
        ):
            try:
                exec(watch.REMOTE_PROBE, {})  # noqa: S102
            except SystemExit as exc:
                self.assertEqual(exc.code, 0)
        return json.loads(output.getvalue())

    def setUp(self):
        self.status = {
            "mode": "source",
            "ready": True,
            "instance_id": "instance",
            "queue": {"pending": 0},
            "current": {"source": "idle"},
        }
        self.jobs = {"counts": {"queued": 0, "running": 0}}

    def test_empty_requires_consistent_index_and_second_status(self):
        self.assertEqual(
            self.run_probe(self.status, self.jobs),
            {"empty": True, "instance_id": "instance"},
        )

    def test_probe_derives_the_current_source_identity_from_config(self):
        self.run_probe(self.status, self.jobs)
        expected = hashlib.blake2b(
            json.dumps({"sources": ["/data/imago/prompts/**/*.txt"]}, sort_keys=True, ensure_ascii=False).encode(),
            digest_size=16,
        ).hexdigest().upper()
        self.assertEqual(expected, "FAEE3CCC98EA886C6EF9C364941CA679")
        for call in self.database.execute.call_args_list:
            self.assertEqual(call.args[1], (expected,))
        self.assertNotIn("A4E66635563E657486AC76F7FD71CD27", watch.REMOTE_PROBE)

    def test_real_index_rejects_an_old_identity_and_accepts_the_current_one(self):
        path = "/data/imago/prompts/a.txt"
        file = mock.Mock()
        file.is_file.return_value = True
        file.resolve.return_value = path
        file.stat.return_value = mock.Mock(st_dev=1, st_ino=2, st_size=3, st_mtime_ns=4)
        with sqlite3.connect(":memory:") as database:
            database.executescript("""
                CREATE TABLE source_files(file_id INTEGER, source_id BLOB, path TEXT, device INTEGER, inode INTEGER, size INTEGER, mtime_ns INTEGER, active INTEGER);
                CREATE TABLE source_prompts(source_id BLOB, file_id INTEGER, pending INTEGER, active INTEGER);
            """)
            old = bytes.fromhex("A4E66635563E657486AC76F7FD71CD27")
            current = bytes.fromhex("FAEE3CCC98EA886C6EF9C364941CA679")
            database.execute("INSERT INTO source_files VALUES (1,?,?,?,?,?,?,1)", (old, path, 1, 2, 3, 4))
            database.execute("INSERT INTO source_prompts VALUES (?,1,0,1)", (old,))
            with self.assertRaisesRegex(ValueError, "not fully indexed"):
                self.run_probe(self.status, self.jobs, files=[file], database=database)
            database.execute("UPDATE source_files SET source_id=?", (current,))
            database.execute("UPDATE source_prompts SET source_id=?", (current,))
            self.assertTrue(self.run_probe(self.status, self.jobs, files=[file], database=database)["empty"])

    def test_probe_uses_configured_ssh_key(self):
        with (
            mock.patch.object(watch, "SSH_KEY", Path("/tmp/queue-stop-key")),
            mock.patch.object(watch, "SSH_KNOWN_HOSTS", Path("/tmp/queue-known-hosts")),
            mock.patch.object(watch, "SSH_USER", "admin"),
            mock.patch.object(watch, "SSH_DOMAIN", "example.com"),
            mock.patch.object(watch, "SSH_PORT", "2222"),
            mock.patch.object(watch, "run", return_value='{"empty":true,"instance_id":"i"}') as run,
        ):
            self.assertTrue(watch.probe("VM-A")["empty"])
        self.assertIn("admin@vm-a.example.com", run.call_args.args[0])
        self.assertEqual(run.call_args.kwargs, {"timeout": 40, "as_operator": True})
        port = run.call_args.args[0].index("-p")
        self.assertEqual(run.call_args.args[0][port + 1], "2222")
        self.assertIn("/tmp/queue-stop-key", run.call_args.args[0])
        self.assertIn("UserKnownHostsFile=/tmp/queue-known-hosts", run.call_args.args[0])
        self.assertIn("IdentitiesOnly=yes", run.call_args.args[0])
        self.assertEqual(run.call_args.args[0][-1],
                         "/usr/bin/python3 /usr/local/libexec/imago-queue-stop-proof-v1")

    def test_probe_without_ssh_destination_fails_closed(self):
        with (
            mock.patch.object(watch, "SSH_KEY", Path("/tmp/queue-stop-key")),
            mock.patch.object(watch, "SSH_KNOWN_HOSTS", Path("/tmp/queue-known-hosts")),
            mock.patch.object(watch, "SSH_USER", "admin"),
            mock.patch.object(watch, "SSH_DOMAIN", ""),
            mock.patch.object(watch, "run") as run,
        ):
            self.assertIsNone(watch.probe("VM-A"))
        run.assert_not_called()

    def test_busy_or_in_flight_work_is_not_empty(self):
        for status, jobs in [
            ({**self.status, "queue": {"pending": 1}}, self.jobs),
            (self.status, {"counts": {"queued": 0, "running": 1}}),
            ({**self.status, "current": {"source": "file"}}, self.jobs),
        ]:
            with self.subTest(status=status, jobs=jobs):
                self.assertFalse(self.run_probe(status, jobs)["empty"])

    def test_unreconciled_files_are_not_accepted(self):
        with self.assertRaisesRegex(ValueError, "not fully indexed"):
            self.run_probe(
                self.status, self.jobs, indexed=[("/missing.txt", 1, 2, 3, 4)]
            )

    def test_new_work_during_scan_is_not_accepted(self):
        second = {**self.status, "queue": {"pending": 1}}
        with self.assertRaisesRegex(ValueError, "queue changed"):
            self.run_probe(self.status, self.jobs, second=second)

    def test_unknown_counts_and_unready_service_fail_closed(self):
        for status, jobs in [
            ({**self.status, "ready": False}, self.jobs),
            (self.status, {"counts": {"queued": 0}}),
            ({**self.status, "queue": {"pending": False}}, self.jobs),
        ]:
            with self.subTest(status=status, jobs=jobs), self.assertRaises(ValueError):
                self.run_probe(status, jobs)


class CoordinationTests(unittest.TestCase):
    def test_exclusive_lock_prevents_concurrent_shutdown_and_distribution(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "lock"
            path.touch()
            with (
                coordination.shared_lock(path),
                self.assertRaises(BlockingIOError),
                coordination.shared_lock(path, blocking=False),
            ):
                pass

    def test_removing_and_restoring_vm_preserves_other_configuration(self):
        text = (
            "global:\n  service_name: imago\ncredentials: {}\nvms:\n"
            "  - name: A\n    vm_name: A\n  - name: B\n    vm_name: B\n"
            "later:\n  retained: true\n"
        )
        removed, block = watch.config_without_vm(text, "A")
        self.assertNotIn("name: A", removed)
        restored = watch.config_with_vm(removed, "A", block)
        import yaml

        original = yaml.safe_load(text)
        actual = yaml.safe_load(restored)
        self.assertEqual(actual["later"], original["later"])
        self.assertEqual({x["name"] for x in actual["vms"]}, {"A", "B"})

    def test_distributor_excludes_reserved_and_records_before_copy(self):
        with tempfile.TemporaryDirectory() as temp:
            script = Path(temp) / "worker.py"
            script.write_text(
                """import argparse, subprocess\nDEFAULT_TARGETS=("VM-B","VM-A")\nclass DistributionError(Exception): pass\ndef eligible_targets(args):\n assert args.targets==["VM-A"]; return args.targets\ndef distribute_one(args,repo,target,source):\n assert EVENTS==[{"VM-A": 1234.0}]\ndef main():\n args=argparse.Namespace(targets=list(DEFAULT_TARGETS))\n selected=eligible_targets(args)\n distribute_one(args,None,selected[0],None)\n return 0\n"""
            )
            events = []
            real_load = distributor.importlib.util.module_from_spec

            def load(spec):
                module = real_load(spec)
                module.EVENTS = events
                return module

            with (
                mock.patch.object(distributor, "SCRIPT", script),
                mock.patch.object(
                    distributor, "shared_lock", return_value=contextlib.nullcontext()
                ),
                mock.patch.object(
                    distributor, "load_state", return_value={"records": {"VM-B": {}}}
                ),
                mock.patch.object(distributor, "load_assignments", return_value={}),
                mock.patch.object(distributor.time, "time", return_value=1234.0),
                mock.patch.object(
                    distributor,
                    "atomic_json",
                    side_effect=lambda path, value, **kw: events.append(value.copy()),
                ),
                mock.patch.object(
                    distributor.importlib.util, "module_from_spec", side_effect=load
                ),
            ):
                self.assertEqual(distributor.main(), 0)


class CycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "state.json"
        self.path.write_text(
            json.dumps({"version": 1, "records": {}, "observations": {}})
        )
        self.local = {
            "VM-A": {
                "name": "VM-A",
                "subscription_id": "sub",
                "resource_group": "VM-A",
                "vm_name": "VM-A",
            }
        }
        self.config = Path(self.temp.name) / "config.yaml"
        self.config.write_text(
            "global: {}\ncredentials: {}\nvms:\n  - name: VM-A\n    vm_name: VM-A\n"
        )
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(mock.patch.object(watch, "CONFIG", self.config))
        self.stack.enter_context(
            mock.patch.object(
                watch,
                "load_state",
                side_effect=lambda: coordination.load_state(self.path),
            )
        )
        self.stack.enter_context(
            mock.patch.object(
                watch,
                "save",
                side_effect=lambda state: coordination.atomic_json(self.path, state),
            )
        )
        self.stack.enter_context(
            mock.patch.object(
                watch, "local_inventory", side_effect=lambda: self.local.copy()
            )
        )
        self.function = self.stack.enter_context(
            mock.patch.object(watch, "function_inventory", return_value={})
        )
        self.assignments = self.stack.enter_context(
            mock.patch.object(watch, "load_assignments", return_value={})
        )
        self.probe = self.stack.enter_context(
            mock.patch.object(
                watch, "probe", return_value={"empty": True, "instance_id": "i"}
            )
        )
        self.process = self.stack.enter_context(
            mock.patch.object(watch, "process_local")
        )

    def state(self):
        return coordination.load_state(self.path)

    def test_requires_two_empty_checks_and_persists_reservation_before_action(self):
        watch.cycle("key", now=1000)
        self.assertIn("VM-A", self.state()["observations"])
        watch.cycle("key", now=1299)
        self.process.assert_not_called()
        self.process.side_effect = lambda *args: self.assertEqual(
            self.state()["records"]["VM-A"]["phase"], "reserved"
        )
        watch.cycle("key", now=1300)
        self.process.assert_called_once()

    def test_recent_assignment_resets_confirmation(self):
        watch.cycle("key", now=1000)
        self.assignments.return_value = {"VM-A": 1100}
        watch.cycle("key", now=1301)
        self.process.assert_not_called()
        self.assertEqual(self.state()["observations"]["VM-A"]["since"], 1301)

    def test_unknown_or_busy_resets_observation_and_never_stops(self):
        watch.cycle("key", now=1000)
        self.probe.return_value = None
        watch.cycle("key", now=1400)
        self.assertEqual(self.state()["observations"], {})
        self.process.assert_not_called()

    def test_function_inventory_failure_prevents_all_shutdowns(self):
        self.function.side_effect = OSError("unavailable")
        with self.assertRaises(OSError):
            watch.cycle("key", now=1000)
        self.process.assert_not_called()

    def test_overlapping_monitors_are_not_touched(self):
        self.function.return_value = {
            "VM-A": {"control": {"mode": "managed", "generation": 0}, "state": {}}
        }
        watch.cycle("key", now=1000)
        self.assertEqual(self.state()["observations"], {})
        self.process.assert_not_called()


class ActionsTests(unittest.TestCase):
    def local_setup(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        config = {
            "global": {"control_file": str(root / "control.json"), "state_file": str(root / "state.json")},
            "credentials": {"local": {"auth_type": "managed_identity"}},
            "vms": [{"name": "VM-A", "credential": "local", "subscription_id": "s",
                     "resource_group": "g", "vm_name": "VM-A", "job_check": {"type": "always"},
                     "services": [{"name": "imago"}]}],
        }
        path = root / "config.yaml"
        path.write_text(yaml.safe_dump(config))
        (root / "control.json").write_text('{"schema_version":1,"vms":{}}')
        return config, path

    def test_confirmed_empty_local_vm_requests_deallocation_without_config_change(self):
        config, path = self.local_setup()
        original = path.read_text()
        record = {
            "name": "VM-A",
            "kind": "local",
            "phase": "reserved",
            "subscription_id": "s",
            "resource_group": "g",
            "vm_name": "VM-A",
            "previous_generation": 0,
        }
        state = {"records": {"VM-A": record}, "observations": {}}
        local = {"VM-A": {}}
        with (
            mock.patch.object(watch, "CONFIG", path),
            mock.patch.object(
                watch, "probe", return_value={"empty": True, "instance_id": "i"}
            ),
            mock.patch.object(watch, "deallocate") as deallocate,
            mock.patch.object(watch, "remove_local") as remove,
            mock.patch.object(watch, "save"),
        ):
            watch.process_local("VM-A", record, state, local)
        self.assertEqual(path.read_text(), original)
        deallocate.assert_not_called()
        remove.assert_not_called()
        self.assertIn("VM-A", local)
        self.assertEqual(record["phase"], "requested")
        controls = FileControlStore(config["global"]["control_file"])
        control = controls.get_vm_control(vm_state_key(config["vms"][0]))
        self.assertEqual(control["mode"], "suspended")
        self.assertEqual(control["desired_power"], "deallocated")
        self.assertEqual(control["generation"], 1)

    def test_work_appearing_before_local_stop_keeps_monitoring(self):
        _, path = self.local_setup()
        state = {
            "records": {
                "VM-A": {
                    "name": "VM-A",
                    "kind": "local",
                    "phase": "reserved",
                    "subscription_id": "s",
                    "resource_group": "g",
                    "vm_name": "VM-A",
                    "previous_generation": 0,
                }
            },
            "observations": {},
        }
        with (
            mock.patch.object(watch, "CONFIG", path),
            mock.patch.object(
                watch, "probe", return_value={"empty": False, "instance_id": "i"}
            ),
            mock.patch.object(watch, "restore_local") as restore,
            mock.patch.object(watch, "deallocate") as deallocate,
            mock.patch.object(watch, "save"),
        ):
            watch.process_local("VM-A", state["records"]["VM-A"], state, {})
        restore.assert_not_called()
        deallocate.assert_not_called()
        self.assertNotIn("VM-A", state["records"])

    def test_local_shutdown_waits_for_action_owner_acknowledgement(self):
        config, path = self.local_setup()
        vm = config["vms"][0]
        key = vm_state_key(vm)
        controls = FileControlStore(config["global"]["control_file"])
        control = controls.set_vm_control(
            key, mode="suspended", desired_power="deallocated", reason=watch.REASON,
            requested_at="2026-12-19T00:00:00Z", requested_by="queue-stop",
        )
        record = {"name": "VM-A", "kind": "local", "phase": "requested",
                  "previous_generation": 0, "generation": control["generation"]}
        state = {"records": {"VM-A": record}, "observations": {}}
        with mock.patch.object(watch, "CONFIG", path), mock.patch.object(watch, "save"):
            watch.process_local("VM-A", record, state, {})
            self.assertEqual(record["phase"], "requested")
            runtime = StateStore(config["global"]["state_file"])
            runtime.update_vm_state(key, control_generation_applied=1,
                                    control_mode_applied="suspended",
                                    last_power_state="PowerState/deallocated")
            watch.process_local("VM-A", record, state, {})
        self.assertEqual(record["phase"], "retired")

    def test_function_control_change_prevents_shutdown(self):
        state = {
            "records": {
                "VM-C": {
                    "name": "VM-C",
                    "kind": "function",
                    "phase": "reserved",
                    "previous_generation": 2,
                }
            },
            "observations": {},
        }
        original = {"VM-C": {"control": {"mode": "managed", "generation": 2}}}
        newer = {"VM-C": {"control": {"mode": "observe", "generation": 3}}}
        with (
            mock.patch.object(
                watch, "probe", return_value={"empty": True, "instance_id": "i"}
            ),
            mock.patch.object(watch, "function_inventory", return_value=newer),
            mock.patch.object(watch, "function_request") as request,
            mock.patch.object(watch, "save"),
        ):
            watch.process_function(
                "VM-C", state["records"]["VM-C"], state, "key", original
            )
        request.assert_not_called()
        self.assertNotIn("VM-C", state["records"])

    def test_function_vm_is_suspended_with_deallocation_after_empty_recheck(self):
        record = {
            "name": "VM-C",
            "kind": "function",
            "phase": "reserved",
            "previous_generation": 2,
        }
        state = {"records": {"VM-C": record}, "observations": {}}
        current = {"VM-C": {"control": {"mode": "managed", "generation": 2}}}
        result = {
            "control": {
                "mode": "suspended",
                "desired_power": "deallocated",
                "generation": 3,
                "reason": watch.REASON,
            }
        }
        with (
            mock.patch.object(
                watch, "probe", return_value={"empty": True, "instance_id": "i"}
            ),
            mock.patch.object(watch, "function_inventory", return_value=current),
            mock.patch.object(
                watch, "function_request", return_value=result
            ) as request,
            mock.patch.object(watch, "save"),
        ):
            watch.process_function("VM-C", record, state, "key", current)
        request.assert_called_once_with(
            "key",
            "/VM-C/control",
            {
                "mode": "suspended",
                "desired_power": "deallocated",
                "reason": watch.REASON,
                "expected_generation": 2,
            },
        )
        self.assertEqual(record["phase"], "requested")
        self.assertEqual(record["generation"], 3)


if __name__ == "__main__":
    unittest.main()
