"""Safety checks for the coordinated empty-queue shutdown policy."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml
from control_store import default_vm_control
from file_control_store import FileControlStore
from service_config import vm_state_key
from state_store import StateStore

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "queue_stop"))
import coordination
import distributor
import watch


class ProbeTests(unittest.TestCase):
    def test_proof_program_runs_the_imago_drain_check(self):
        with mock.patch("os.execv", side_effect=SystemExit(0)) as execv:
            with self.assertRaises(SystemExit):
                exec(watch.REMOTE_PROBE, {})  # noqa: S102
        execv.assert_called_once_with(
            "/usr/local/libexec/imago-service",
            ["imago-service", "--check-source-drained"],
        )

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

    def test_function_requests_use_the_configured_api_base(self):
        response = mock.MagicMock()
        response.__enter__.return_value = io.StringIO('{"vms": []}')
        with (
            mock.patch.object(watch, "FUNCTION_URL", "https://function-app.example/api"),
            mock.patch.object(watch, "FUNCTION_AUTH_SCOPE", None),
            mock.patch("urllib.request.urlopen", return_value=response) as urlopen,
        ):
            self.assertEqual(watch.function_request("key", "/VM-A/control"), {"vms": []})
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "https://function-app.example/api/v1/vms/VM-A/control")
        self.assertEqual(request.get_header("X-functions-key"), "key")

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
                "control": default_vm_control(),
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
            "VM-A": {"control": default_vm_control(), "state": {}}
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
        with (
            mock.patch.object(watch, "CONFIG", path),
            mock.patch.object(
                watch, "probe", return_value={"empty": True, "instance_id": "i"}
            ),
            mock.patch.object(watch, "save"),
        ):
            watch.process_local("VM-A", record, state)
        self.assertEqual(path.read_text(), original)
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
            mock.patch.object(watch, "save"),
        ):
            watch.process_local("VM-A", state["records"]["VM-A"], state)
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
            watch.process_local("VM-A", record, state)
            self.assertEqual(record["phase"], "requested")
            runtime = StateStore(config["global"]["state_file"])
            runtime.update_vm_state(key, control_generation_applied=1,
                                    control_mode_applied="suspended",
                                    last_power_state="PowerState/deallocated")
            watch.process_local("VM-A", record, state)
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
