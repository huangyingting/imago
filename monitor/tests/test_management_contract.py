from __future__ import annotations

import base64
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import yaml

from control_store import BlobControlStore, ControlStoreConflictError, ControlValidationError
from command_store import FileCommandStore
from file_control_store import FileControlStore
from function_app import management_list_vms
from management import ManagementError, ManagementService
from management_auth import LocalPermissions, authorize, function_roles
from monitor import load_config, load_local_controls
from service_config import vm_state_key
from state_store import StateStore
from test_management_api import valid_config
from unified_gateway import GatewayError, UnifiedMonitor


class ManagementContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = valid_config()
        self.vm = self.config["vms"][0]
        self.key = vm_state_key(self.vm)
        self.config["global"].update(
            control_file=str(self.root / "control.json"), state_file=str(self.root / "state.json"),
            command_store_dir=str(self.root / "commands"),
        )
        (self.root / "control.json").write_text('{"schema_version":1,"vms":{}}')
        (self.root / "config.yaml").write_text(yaml.safe_dump(self.config))

    def store(self):
        return FileControlStore(self.config["global"]["control_file"])

    def service(self):
        return ManagementService(self.config, self.store(), StateStore(self.config["global"]["state_file"]),
                                 owner="local", takes_effect="next poll")

    def test_local_legacy_control_and_state_are_bound_before_listing(self):
        legacy = {"mode": "suspended", "desired_power": None, "reason": "old",
                  "generation": 4, "requested_at": "2026-12-19T00:00:00Z", "requested_by": "old"}
        (self.root / "control.json").write_text(json.dumps({"schema_version": 1, "vms": {"vm-one": legacy}}))
        (self.root / "state.json").write_text(json.dumps({"vm-one": {"recovery_lockout": True}}))
        snapshot = load_local_controls(self.config)
        self.assertEqual(snapshot["vm-one"]["generation"], 4)
        self.assertNotIn("vm-one", json.loads((self.root / "control.json").read_text())["vms"])
        self.assertEqual(self.service().list_vms()["vms"][0]["state"]["recovery_lockout"], True)
        self.assertNotIn("vm-one", json.loads((self.root / "state.json").read_text()))

    def test_expected_generation_conflicts_but_identical_retry_is_idempotent(self):
        store = self.store()
        args = {"mode": "suspended", "desired_power": "deallocated", "reason": "maintenance",
                "requested_at": "2026-12-19T00:00:00Z", "requested_by": "operator"}
        first = store.set_vm_control(self.key, expected_generation=0, **args)
        second = store.set_vm_control(self.key, expected_generation=0, **args)
        self.assertEqual(first, second)
        with self.assertRaises(ControlStoreConflictError):
            store.set_vm_control(self.key, expected_generation=0, **{**args, "mode": "managed",
                                                                      "desired_power": None})
        with self.assertRaises(ControlValidationError):
            store.set_vm_control(self.key, expected_generation=True, **args)
        self.assertEqual(store.get_vm_control(self.key)["generation"], 1)

    def test_blob_and_file_controls_apply_same_generation_rules(self):
        downloader = Mock()
        downloader.readall.return_value = b'{"schema_version":1,"vms":{}}'
        downloader.properties = SimpleNamespace(etag='"old"')
        blob = Mock()
        blob.download_blob.return_value = downloader
        blob.upload_blob.return_value = {"etag": '"new"'}
        with patch("control_store.BlobClient", return_value=blob):
            cloud = BlobControlStore("https://storage.example", "state", "control.json", Mock())
        args = {"mode": "observe", "desired_power": None, "reason": None,
                "requested_at": "2026-12-19T00:00:00Z", "requested_by": "operator"}
        for store in (cloud, self.store()):
            self.assertEqual(store.set_vm_control(self.key, expected_generation=0, **args)["generation"], 1)
            with self.assertRaises(ControlStoreConflictError):
                store.set_vm_control(self.key, expected_generation=0, **{**args, "mode": "managed"})

    def test_public_shape_matches_for_local_and_function(self):
        local = self.service().list_vms()["vms"][0]
        controls = Mock()
        controls.etag = None
        controls.get_vm_control.return_value = {"mode": "managed", "generation": 0}
        state = Mock()
        state.get_vm_state.return_value = {}
        with (patch("function_app.load_function_config", return_value=load_config(str(self.root / "config.yaml"))),
              patch("function_app.build_blob_state_store", return_value=state),
              patch("function_app.build_blob_control_store", return_value=controls)):
            response = management_list_vms(Mock())
        remote = json.loads(response.get_body())["vms"][0]
        self.assertEqual(local.keys(), remote.keys())
        self.assertEqual(local["configured_services"], remote["configured_services"])
        self.assertEqual(local["state"].keys(), remote["state"].keys())

    def test_permissions_are_separate_for_read_control_and_guest_actions(self):
        authorize(["monitor.read"], "list-vms")
        authorize(["monitor.guest-read"], "vm-commands", "POST", "service-status")
        with self.assertRaises(ManagementError) as raised:
            authorize(["monitor.guest-read"], "vm-commands", "POST", "service-restart")
        self.assertEqual(raised.exception.status, 403)
        with self.assertRaises(ManagementError):
            authorize(["monitor.control"], "command", "DELETE")
        authorize(["monitor.guest-execute"], "command", "DELETE")

    def test_gateway_user_and_group_roles_are_explicit(self):
        path = self.root / "permissions.json"
        path.write_text(json.dumps({"default": [], "users": {str(os.getuid()): ["read"]},
                                    "groups": {"missing": ["admin"]}}))
        policy = LocalPermissions(str(path))
        self.assertEqual(policy.roles(os.getuid(), os.getgid()), ["read"])
        self.assertEqual(LocalPermissions().roles(os.getuid(), os.getgid()), ["admin"])

    def test_entra_rejects_missing_principal_and_accepts_platform_roles(self):
        with self.assertRaises(ManagementError) as raised:
            function_roles({}, True)
        self.assertEqual(raised.exception.status, 401)
        claims = base64.b64encode(json.dumps({"claims": [{"typ": "roles", "val": "monitor.control"}]}).encode()).decode()
        self.assertEqual(function_roles({"x-ms-client-principal-id": "operator",
                                         "x-ms-client-principal": claims}, True), (["monitor.control"], "operator"))

    def test_gateway_proxies_guest_commands_and_rejects_ownership_conflicts(self):
        (self.root / "key").write_text("key")
        (self.root / "queue.lock").touch()
        (self.root / "queue.json").write_text('{"version":1,"records":{},"observations":{}}')
        gateway = UnifiedMonitor(str(self.root / "config.yaml"), "https://function.example/api",
                                 str(self.root / "key"), str(self.root / "queue.lock"), str(self.root / "queue.json"))
        remote = {"name": "REMOTE", "subscription_id": "sub", "resource_group": "rg", "vm_name": "remote"}
        with patch.object(gateway, "_remote", side_effect=[{"vms": [remote]}, {"command": {"id": "remote"}}]) as call:
            result = gateway.change("REMOTE", "commands", "POST", body={"action": "service-status", "reason": "test"},
                                    headers={"Idempotency-Key": "request"})
        self.assertEqual(result["command"]["id"], "remote")
        self.assertEqual(call.call_args.kwargs["headers"]["Idempotency-Key"], "request")
        with patch.object(gateway, "_remote", return_value={"vms": [{**remote, "vm_name": "azure-vm-one",
                                                                    "subscription_id": "subscription-one",
                                                                    "resource_group": "rg-one"}]}):
            with self.assertRaises(GatewayError) as raised:
                gateway.change("REMOTE", "commands", "POST", body={})
        self.assertEqual(raised.exception.status, 409)

    def test_local_guest_commands_use_same_service_and_persist(self):
        self.vm["allowed_guest_actions"] = ["service-status"]
        store = FileCommandStore(self.config["global"]["command_store_dir"])
        service = ManagementService(self.config, self.store(), StateStore(self.config["global"]["state_file"]),
                                    store, owner="local", takes_effect="next poll")
        record = service.submit_command("vm-one", {"action": "service-status", "reason": "diagnostics"},
                                        "request-one", "uid:1")["command"]
        self.assertEqual(record["status"], "pending")
        self.assertEqual(service.command(record["id"], "GET")["command"], record)
        self.assertEqual(service.list_commands("vm-one", 100)["commands"], [record])
        self.assertEqual(service.command(record["id"], "DELETE")["command"]["status"], "cancelled")


if __name__ == "__main__":
    unittest.main()
