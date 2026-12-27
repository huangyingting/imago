from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import yaml

from control_store import ControlStoreError, default_vm_control
from file_control_store import FileControlStore
from monitor import load_local_controls
from service_config import vm_state_key
from unified_gateway import GatewayError, UnifiedMonitor, UnixServer, argument_parser

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "queue_stop"))
import watch


def config(root: Path):
    return {
        "global": {
            "state_file": str(root / "state.json"),
            "control_file": str(root / "control.json"),
        },
        "credentials": {"local": {"auth_type": "managed_identity"}},
        "vms": [
            {
                "name": "LOCAL",
                "credential": "local",
                "subscription_id": "sub-local",
                "resource_group": "rg",
                "vm_name": "local",
                "job_check": {"type": "always"},
                "services": [{"name": "imago"}],
            }
        ],
    }


def remote_vm(name="REMOTE", subscription="sub-remote", vm_name="remote"):
    return {
        "name": name,
        "subscription_id": subscription,
        "resource_group": "rg",
        "vm_name": vm_name,
        "services": ["imago"],
        "monitor_service": True,
        "control": {"mode": "managed", "generation": 0},
        "state": {},
    }


class UnifiedGatewayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = config(self.root)
        (self.root / "config.yaml").write_text(yaml.safe_dump(self.config))
        (self.root / "state.json").write_text('{"schema_version":1,"vms":{}}')
        (self.root / "control.json").write_text('{"schema_version":1,"vms":{}}')
        (self.root / "key").write_text("test-only")
        (self.root / "coordination.lock").touch()
        (self.root / "queue-state.json").write_text(
            '{"version":1,"records":{},"observations":{}}'
        )
        self.gateway = UnifiedMonitor(
            str(self.root / "config.yaml"),
            "https://function.example/api",
            str(self.root / "key"),
            str(self.root / "coordination.lock"),
            str(self.root / "queue-state.json"),
        )

    def test_cli_reads_function_url_from_environment_and_accepts_override(self):
        args = ["--config", "config.yaml", "--function-key-file", "key",
                "--coordination-lock", "lock", "--queue-state", "queue.json",
                "--socket", "socket"]
        url = "https://function-app.example/api"
        with patch.dict(os.environ, {"IMAGO_GATEWAY_FUNCTION_URL": url}):
            self.assertEqual(argument_parser().parse_args(args).function_url, url)
            self.assertEqual(argument_parser().parse_args(
                [*args, "--function-url", "https://override.example/api"]
            ).function_url, "https://override.example/api")
        with (patch.dict(os.environ, {}, clear=True),
              contextlib.redirect_stderr(io.StringIO()),
              self.assertRaises(SystemExit)):
            argument_parser().parse_args(args)

    def test_list_combines_two_owners_without_exposing_credentials(self):
        with patch.object(self.gateway, "_remote", return_value={"vms": [remote_vm()]}):
            vms = self.gateway.list_vms()["vms"]
        self.assertEqual(
            [(v["name"], v["owner"]) for v in vms],
            [("LOCAL", "local"), ("REMOTE", "function")],
        )
        self.assertNotIn("credential", vms[0])
        self.assertFalse(any(v["ownership_conflict"] for v in vms))

    def test_local_service_control_is_seen_by_local_worker(self):
        with patch.object(self.gateway, "_remote", return_value={"vms": [remote_vm()]}):
            result = self.gateway.change("LOCAL", "service", "DELETE", "imago.service")
        self.assertFalse(result["enabled"])
        snapshot = load_local_controls(self.config)
        self.assertEqual(snapshot["LOCAL"]["mode"], "managed")
        self.assertEqual(snapshot["LOCAL"]["service_overrides"], {"imago": False})

    def test_function_vm_change_is_forwarded_to_its_only_owner(self):
        with patch.object(
            self.gateway,
            "_remote",
            side_effect=[{"vms": [remote_vm()]}, {"enabled": False}],
        ) as remote:
            self.gateway.change("REMOTE", "service", "DELETE", "imago")
        self.assertEqual(
            remote.call_args.args, ("DELETE", "/v1/vms/REMOTE/services/imago")
        )
        self.assertEqual(
            json.loads((self.root / "control.json").read_text())["vms"], {}
        )

    def test_replace_local_service_set_is_persisted_atomically(self):
        with patch.object(self.gateway, "_remote", return_value={"vms": [remote_vm()]}):
            result = self.gateway.change(
                "LOCAL", "services", "PUT", body={"services": ["other.service"]}
            )
        self.assertEqual(result["services"], ["other"])
        control = load_local_controls(self.config)["LOCAL"]
        self.assertEqual(control["service_overrides"], {"imago": False, "other": True})
        self.assertTrue(control["service_set_managed"])

    def test_duplicate_name_or_resource_fails_closed(self):
        for remote in (
            remote_vm(name="LOCAL"),
            remote_vm(subscription="sub-local", vm_name="local"),
        ):
            with (
                self.subTest(remote=remote),
                patch.object(self.gateway, "_remote", return_value={"vms": [remote]}),
            ):
                with self.assertRaises(GatewayError) as raised:
                    self.gateway.change("LOCAL", "service", "DELETE", "imago")
            self.assertEqual(raised.exception.status, 409)
        self.assertEqual(
            json.loads((self.root / "control.json").read_text())["vms"], {}
        )

    def test_unreachable_function_prevents_ambiguous_local_changes(self):
        with patch.object(
            self.gateway, "_remote", side_effect=GatewayError(503, "offline")
        ):
            with self.assertRaises(GatewayError) as raised:
                self.gateway.change("LOCAL", "service", "DELETE", "imago")
        self.assertEqual(raised.exception.status, 503)
        self.assertEqual(
            json.loads((self.root / "control.json").read_text())["vms"], {}
        )

    def test_queue_shutdown_reservation_blocks_control_change(self):
        (self.root / "queue-state.json").write_text(
            '{"version":1,"records":{"LOCAL":{"phase":"reserved"}},"observations":{}}'
        )
        with patch.object(self.gateway, "_remote") as remote:
            with self.assertRaises(GatewayError) as raised:
                self.gateway.change("LOCAL", "service", "DELETE", "imago")
        self.assertEqual(raised.exception.status, 409)
        remote.assert_not_called()
        self.assertEqual(
            json.loads((self.root / "control.json").read_text())["vms"], {}
        )

    def test_corrupt_or_missing_local_controls_fail_closed(self):
        path = self.root / "control.json"
        path.write_text("{")
        with self.assertRaises(ControlStoreError):
            FileControlStore(str(path))
        path.unlink()
        with self.assertRaises(ControlStoreError):
            FileControlStore(str(path))

    def test_file_backends_preserve_independent_updates(self):
        a = FileControlStore(str(self.root / "control.json"))
        b = FileControlStore(str(self.root / "control.json"))
        key = vm_state_key(self.config["vms"][0])
        a.set_service_monitoring(
            key,
            service_name="imago",
            enabled=False,
            requested_at="2026-12-18T00:00:00Z",
            requested_by="one",
        )
        b.set_service_monitoring(
            key,
            service_name="other",
            enabled=True,
            requested_at="2026-12-18T00:01:00Z",
            requested_by="two",
        )
        self.assertEqual(
            a.get_vm_control(key)["service_overrides"], {"imago": False, "other": True}
        )

    def test_concurrent_file_controls_do_not_lose_updates(self):
        path = str(self.root / "control.json")
        key = vm_state_key(self.config["vms"][0])
        barrier = threading.Barrier(2)

        def update(service):
            store = FileControlStore(path)
            barrier.wait(timeout=5)
            return store.set_service_monitoring(
                key,
                service_name=service,
                enabled=False,
                requested_at="2026-12-18T00:00:00Z",
                requested_by=service,
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(update, ("imago", "other")))
        control = FileControlStore(path).get_vm_control(key)
        self.assertEqual(control["service_overrides"], {"imago": False, "other": False})
        self.assertEqual(control["generation"], 2)

    def test_queue_shutdown_excludes_disabled_service_and_observe_mode(self):
        path = self.root / "config.yaml"
        self.assertIn("LOCAL", watch.local_inventory(path))
        store = FileControlStore(str(self.root / "control.json"))
        key = vm_state_key(self.config["vms"][0])
        store.set_service_monitoring(
            key,
            service_name="imago",
            enabled=False,
            requested_at="2026-12-18T00:00:00Z",
            requested_by="one",
        )
        self.assertNotIn("LOCAL", watch.local_inventory(path))
        store.set_service_monitoring(
            key,
            service_name="imago",
            enabled=True,
            requested_at="2026-12-18T00:01:00Z",
            requested_by="one",
        )
        store.set_vm_control(
            key,
            mode="observe",
            desired_power=None,
            reason="maintenance",
            requested_at="2026-12-18T00:02:00Z",
            requested_by="one",
        )
        self.assertNotIn("LOCAL", watch.local_inventory(path))

    def test_function_queue_shutdown_excludes_power_only_vm(self):
        response = {
            "vms": [
                {"name": "A", "services": ["imago"], "monitor_service": False,
                 "control": default_vm_control()},
                {"name": "B", "services": ["imago"], "monitor_service": True,
                 "control": default_vm_control()},
            ]
        }
        with patch.object(watch, "function_request", return_value=response):
            self.assertEqual(set(watch.function_inventory("test")), {"B"})

    def test_explicit_queue_shutdown_opt_in_keeps_service_monitoring_disabled(self):
        path = self.root / "config.yaml"
        store = FileControlStore(str(self.root / "control.json"))
        key = vm_state_key(self.config["vms"][0])
        store.set_service_monitoring(
            key, service_name="imago", enabled=False,
            requested_at="2026-12-18T00:00:00Z", requested_by="operator",
        )
        with patch.dict(os.environ, {"IMAGO_QUEUE_STOP_ADDITIONAL_VMS": "LOCAL"}):
            self.assertIn("LOCAL", watch.local_inventory(path))
            self.assertFalse(store.get_vm_control(key)["service_overrides"]["imago"])
            store.set_vm_control(
                key, mode="observe", desired_power=None, reason="maintenance",
                requested_at="2026-12-18T00:01:00Z", requested_by="operator",
            )
            self.assertNotIn("LOCAL", watch.local_inventory(path))

    def test_function_queue_shutdown_opt_in_is_explicit(self):
        response = {
            "vms": [
                {"name": name, "services": [], "monitor_service": False,
                 "control": default_vm_control()}
                for name in ("A", "B")
            ]
        }
        with (patch.dict(os.environ, {"IMAGO_QUEUE_STOP_ADDITIONAL_VMS": "A"}),
              patch.object(watch, "function_request", return_value=response)):
            self.assertEqual(set(watch.function_inventory("test")), {"A"})

    def test_queue_shutdown_opt_in_rejects_invalid_names(self):
        with patch.dict(os.environ, {"IMAGO_QUEUE_STOP_ADDITIONAL_VMS": "A,,B"}):
            with self.assertRaises(ValueError):
                watch.local_inventory(self.root / "config.yaml")

    def test_unix_socket_serves_the_unified_inventory(self):
        path = str(self.root / "gateway.sock")
        with (
            patch.object(self.gateway, "_remote", return_value={"vms": [remote_vm()]}),
            UnixServer(path, self.gateway) as server,
        ):
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(thread.join, 2)
            self.addCleanup(server.shutdown)
            client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.addCleanup(client.close)
            client.connect(path)
            client.sendall(b"GET /v1/vms HTTP/1.0\r\nHost: local\r\n\r\n")
            response = http.client.HTTPResponse(client)
            response.begin()
            self.assertEqual(response.status, 200)
            body = json.loads(response.read())
            self.assertEqual({v["name"] for v in body["vms"]}, {"LOCAL", "REMOTE"})


if __name__ == "__main__":
    unittest.main()
