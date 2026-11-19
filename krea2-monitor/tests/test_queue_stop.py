"""Safety checks for the coordinated empty-queue shutdown policy."""

from __future__ import annotations

import contextlib
import io
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "queue_stop"))
import coordination
import distributor
import watch


class ProbeTests(unittest.TestCase):
    def run_probe(self, status, jobs, *, indexed=(), files=(), second=None, pending=0):
        responses = [status, jobs, second or status, jobs]
        streams = [io.StringIO(json.dumps(value)) for value in responses]
        database = mock.MagicMock()
        database.execute.return_value.fetchall.return_value = list(indexed)
        database.execute.return_value.fetchone.return_value = (pending,)
        output = io.StringIO()
        with (
            mock.patch("urllib.request.urlopen", side_effect=streams),
            mock.patch(
                "builtins.open",
                return_value=io.BytesIO(b'sources = ["/data/krea2/prompts/**/*.txt"]'),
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
            "global:\n  service_name: krea2pipe\ncredentials: {}\nvms:\n"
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
                """import argparse, subprocess\nDEFAULT_TARGETS=("AIMY","AGSEA")\nclass DistributionError(Exception): pass\ndef eligible_targets(args):\n assert args.targets==["AGSEA"]; return args.targets\ndef distribute_one(args,repo,target,source):\n assert EVENTS==[{"AGSEA": 1234.0}]\ndef main():\n args=argparse.Namespace(targets=list(DEFAULT_TARGETS))\n selected=eligible_targets(args)\n distribute_one(args,None,selected[0],None)\n return 0\n"""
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
                    distributor, "load_state", return_value={"records": {"AIMY": {}}}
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
            "AGSEA": {
                "name": "AGSEA",
                "subscription_id": "sub",
                "resource_group": "AGSEA",
                "vm_name": "AGSEA",
            }
        }
        self.config = Path(self.temp.name) / "config.yaml"
        self.config.write_text(
            "global: {}\ncredentials: {}\nvms:\n  - name: AGSEA\n    vm_name: AGSEA\n"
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
        self.assertIn("AGSEA", self.state()["observations"])
        watch.cycle("key", now=1299)
        self.process.assert_not_called()
        self.process.side_effect = lambda *args: self.assertEqual(
            self.state()["records"]["AGSEA"]["phase"], "reserved"
        )
        watch.cycle("key", now=1300)
        self.process.assert_called_once()

    def test_recent_assignment_resets_confirmation(self):
        watch.cycle("key", now=1000)
        self.assignments.return_value = {"AGSEA": 1100}
        watch.cycle("key", now=1301)
        self.process.assert_not_called()
        self.assertEqual(self.state()["observations"]["AGSEA"]["since"], 1301)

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
            "AGSEA": {"control": {"mode": "managed", "generation": 0}, "state": {}}
        }
        watch.cycle("key", now=1000)
        self.assertEqual(self.state()["observations"], {})
        self.process.assert_not_called()


class ActionsTests(unittest.TestCase):
    def test_confirmed_empty_local_vm_is_removed_before_deallocation(self):
        record = {
            "name": "AGSEA",
            "kind": "local",
            "phase": "reserved",
            "block": "  - name: AGSEA\n",
            "subscription_id": "s",
            "resource_group": "g",
            "vm_name": "AGSEA",
        }
        state = {"records": {"AGSEA": record}, "observations": {}}
        local = {"AGSEA": {}}
        events = []
        with (
            mock.patch.object(watch, "power_state", return_value="PowerState/running"),
            mock.patch.object(
                watch, "probe", return_value={"empty": True, "instance_id": "i"}
            ),
            mock.patch.object(
                watch,
                "remove_local",
                side_effect=lambda name: (
                    events.append("removed") or "backup",
                    "block",
                ),
            ),
            mock.patch.object(
                watch,
                "deallocate",
                side_effect=lambda item: events.append("deallocated"),
            ),
            mock.patch.object(watch, "save"),
        ):
            watch.process_local("AGSEA", record, state, local)
        self.assertEqual(events, ["removed", "deallocated"])
        self.assertEqual(record["phase"], "stopping")
        self.assertNotIn("AGSEA", local)

    def test_work_appearing_before_local_stop_restores_monitoring(self):
        state = {
            "records": {
                "AGSEA": {
                    "name": "AGSEA",
                    "kind": "local",
                    "phase": "removed",
                    "block": "  - name: AGSEA\n",
                    "subscription_id": "s",
                    "resource_group": "g",
                    "vm_name": "AGSEA",
                }
            },
            "observations": {},
        }
        with (
            mock.patch.object(watch, "power_state", return_value="PowerState/running"),
            mock.patch.object(
                watch, "probe", return_value={"empty": False, "instance_id": "i"}
            ),
            mock.patch.object(watch, "restore_local") as restore,
            mock.patch.object(watch, "deallocate") as deallocate,
            mock.patch.object(watch, "save"),
        ):
            watch.process_local("AGSEA", state["records"]["AGSEA"], state, {})
        restore.assert_called_once()
        deallocate.assert_not_called()
        self.assertNotIn("AGSEA", state["records"])

    def test_function_control_change_prevents_shutdown(self):
        state = {
            "records": {
                "AGJE": {
                    "name": "AGJE",
                    "kind": "function",
                    "phase": "reserved",
                    "previous_generation": 2,
                }
            },
            "observations": {},
        }
        original = {"AGJE": {"control": {"mode": "managed", "generation": 2}}}
        newer = {"AGJE": {"control": {"mode": "observe", "generation": 3}}}
        with (
            mock.patch.object(
                watch, "probe", return_value={"empty": True, "instance_id": "i"}
            ),
            mock.patch.object(watch, "function_inventory", return_value=newer),
            mock.patch.object(watch, "function_request") as request,
            mock.patch.object(watch, "save"),
        ):
            watch.process_function(
                "AGJE", state["records"]["AGJE"], state, "key", original
            )
        request.assert_not_called()
        self.assertNotIn("AGJE", state["records"])

    def test_function_vm_is_suspended_with_deallocation_after_empty_recheck(self):
        record = {
            "name": "AGJE",
            "kind": "function",
            "phase": "reserved",
            "previous_generation": 2,
        }
        state = {"records": {"AGJE": record}, "observations": {}}
        current = {"AGJE": {"control": {"mode": "managed", "generation": 2}}}
        result = {
            "control": {
                "mode": "suspended",
                "desired_power": "deallocated",
                "generation": 3,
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
            watch.process_function("AGJE", record, state, "key", current)
        request.assert_called_once_with(
            "key",
            "/AGJE/control",
            {
                "mode": "suspended",
                "desired_power": "deallocated",
                "reason": watch.REASON,
            },
        )
        self.assertEqual(record["phase"], "retired")
        self.assertEqual(record["generation"], 3)


if __name__ == "__main__":
    unittest.main()
