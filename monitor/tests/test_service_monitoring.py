from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from azure.core.exceptions import ResourceModifiedError

import monitor
from azure_client import PowerState, StartResult
from control_store import (
    BlobControlStore,
    ControlStoreConflictError,
    ControlValidationError,
)
from function_app import (
    management_list_vms,
    management_replace_services,
    management_service_monitoring,
)
from service_config import monitored_services
from state_store import DEFAULT_VM_STATE, cleared_recovery_state
from test_management_api import FakeState, control_record, valid_config


def control_store(initial):
    downloader = Mock()
    downloader.readall.return_value = json.dumps(
        {"schema_version": 1, "vms": initial}
    ).encode()
    downloader.properties = SimpleNamespace(etag='"old"')
    blob = Mock()
    blob.download_blob.return_value = downloader
    blob.upload_blob.return_value = {"etag": '"new"'}
    with patch("control_store.BlobClient", return_value=blob):
        store = BlobControlStore(
            "https://storage.example", "state", "control.json", Mock()
        )
    return store, blob


class ServiceControlStoreTests(unittest.TestCase):
    def test_replace_is_atomic_and_remains_authoritative_after_config_changes(self):
        store, blob = control_store({"vm-one": control_record()})
        updated = store.set_monitored_services(
            "vm-one",
            configured_services=["imago"],
            services=["other.service"],
            requested_at="2026-12-18T00:00:00Z",
            requested_by="operator",
        )
        self.assertTrue(updated["service_set_managed"])
        self.assertEqual(updated["service_overrides"], {"imago": False, "other": True})
        self.assertEqual(updated["mode"], "managed")
        vm = {"services": [{"name": "imago"}, {"name": "new-configured"}]}
        effective = monitored_services(vm, updated["service_overrides"], True)
        self.assertEqual([x["name"] for x in effective], ["other"])
        self.assertEqual(blob.upload_blob.call_count, 1)

    def test_service_controls_preserve_vm_policy_and_survive_policy_update(self):
        original = control_record(mode="suspended", reason="maintenance")
        store, blob = control_store({"vm-one": original})
        disabled = store.set_service_monitoring(
            "vm-one",
            service_name="imago.service",
            enabled=False,
            requested_at="2026-12-18T00:00:00Z",
            requested_by="operator",
        )
        self.assertEqual(disabled["mode"], "suspended")
        self.assertEqual(disabled["reason"], "maintenance")
        self.assertEqual(disabled["service_overrides"], {"imago": False})
        self.assertEqual(disabled["generation"], 2)
        store.set_service_monitoring(
            "vm-one",
            service_name="imago",
            enabled=False,
            requested_at="2026-12-18T00:01:00Z",
            requested_by="operator",
        )
        self.assertEqual(blob.upload_blob.call_count, 1)
        updated = store.set_vm_control(
            "vm-one",
            mode="managed",
            desired_power=None,
            reason=None,
            requested_at="2026-12-18T00:02:00Z",
            requested_by="operator",
        )
        self.assertEqual(updated["service_overrides"], {"imago": False})
        self.assertEqual(updated["mode"], "managed")

    def test_service_write_rejects_bad_names_and_rolls_back_conflicts(self):
        store, blob = control_store({"vm-one": control_record()})
        for name in ("--help", "a/b", "x;reboot", ""):
            with self.subTest(name=name), self.assertRaises(ControlValidationError):
                store.set_service_monitoring(
                    "vm-one",
                    service_name=name,
                    enabled=True,
                    requested_at="2026-12-18T00:00:00Z",
                    requested_by="operator",
                )
        blob.upload_blob.side_effect = ResourceModifiedError("changed")
        with self.assertRaises(ControlStoreConflictError):
            store.set_service_monitoring(
                "vm-one",
                service_name="imago",
                enabled=False,
                requested_at="2026-12-18T00:00:00Z",
                requested_by="operator",
            )
        self.assertNotIn("service_overrides", store.get_vm_control("vm-one"))


class ServiceControlRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.config = valid_config()
        self.vm = self.config["vms"][0]
        self.cache = Mock()
        self.cache.compute_client.return_value = Mock()

    def process(self, state, controller, overrides):
        control = {**control_record(), "service_overrides": overrides}
        with patch("monitor.VmController", return_value=controller):
            monitor.process_vm(
                self.vm,
                self.config["global"],
                self.cache,
                self.config["credentials"],
                state,
                control,
            )

    def test_disabled_service_still_checks_power_and_restarts_evicted_vm(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/deallocated")
        controller.start.return_value = StartResult(succeeded=True)
        state = FakeState({"last_power_state": "PowerState/running"})
        with patch("monitor.check_service_state") as service_check:
            self.process(state, controller, {"imago": False})
        controller.get_power_state.assert_called_once()
        controller.start.assert_called_once()
        service_check.assert_not_called()

    def test_disabling_one_service_preserves_other_service_monitoring(self):
        self.vm["services"] = [{"name": "imago"}, {"name": "vllm"}]
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        reason = "vllm returned to inactive after its one cloud recovery"
        state = FakeState(
            {
                "recovery_lockout": True,
                "recovery_lockout_reason": reason,
                "service_states": {
                    "vllm": {
                        **cleared_recovery_state(),
                        "recovery_lockout": True,
                        "recovery_lockout_reason": reason,
                    }
                },
            }
        )
        with (
            patch("monitor.check_service_state", return_value="active") as check,
            patch("monitor.is_imago_working", return_value=True),
        ):
            self.process(state, controller, {"vllm": False})
        self.assertFalse(state.data["recovery_lockout"])
        self.assertNotIn("vllm", state.data["service_states"])
        self.assertEqual(check.call_args.args[1], "imago")
        controller.stop.assert_not_called()

    def test_adding_service_monitors_new_service_even_if_default_disabled(self):
        self.vm["monitor_service"] = False
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        state = FakeState()
        with (
            patch("monitor.check_service_state", return_value="active") as check,
            patch("monitor.is_imago_working", return_value=True),
        ):
            self.process(state, controller, {"other": True})
        self.assertEqual(check.call_args.args[1], "other")
        self.assertEqual(check.call_count, 1)

    def test_disabling_service_does_not_clear_unrelated_vm_lockout(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/deallocated")
        state = FakeState(
            {
                "recovery_lockout": True,
                "recovery_lockout_reason": "unrelated incident",
            }
        )
        with patch("monitor.check_service_state") as check:
            self.process(state, controller, {"imago": False})
        self.assertTrue(state.data["recovery_lockout"])
        controller.start.assert_not_called()
        check.assert_not_called()


class ServiceControlApiTests(unittest.TestCase):
    def test_replace_services_changes_set_in_one_write(self):
        store, blob = control_store({})
        req = Mock()
        req.route_params = {"name": "vm-one"}
        req.get_json.return_value = {"services": ["other.service"]}
        req.headers = {}
        with (
            patch("function_app.load_function_config", return_value=valid_config()),
            patch("function_app.build_blob_control_store", return_value=store),
        ):
            response = management_replace_services(req)
        body = json.loads(response.get_body())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(body["services"], ["other"])
        self.assertEqual(body["control"]["mode"], "managed")
        self.assertEqual(blob.upload_blob.call_count, 1)

    def test_delete_persists_one_service_and_keeps_vm_control(self):
        store, _ = control_store({})
        req = Mock()
        req.route_params = {"name": "vm-one", "service": "imago.service"}
        req.method = "DELETE"
        req.headers = {}
        with (
            patch("function_app.load_function_config", return_value=valid_config()),
            patch("function_app.build_blob_control_store", return_value=store),
        ):
            response = management_service_monitoring(req)
        body = json.loads(response.get_body())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(body["service"], "imago")
        self.assertFalse(body["enabled"])
        self.assertEqual(body["control"]["mode"], "managed")
        self.assertEqual(body["control"]["service_overrides"], {"imago": False})

    def test_add_and_list_effective_services(self):
        store, _ = control_store({})
        req = Mock()
        req.route_params = {"name": "vm-one", "service": "other"}
        req.method = "PUT"
        req.headers = {}
        state = Mock()
        state.get_vm_state.return_value = dict(DEFAULT_VM_STATE)
        with (
            patch("function_app.load_function_config", return_value=valid_config()),
            patch("function_app.build_blob_control_store", return_value=store),
            patch("function_app.build_blob_state_store", return_value=state),
        ):
            self.assertEqual(management_service_monitoring(req).status_code, 200)
            result = json.loads(management_list_vms(Mock()).get_body())["vms"][0]
        self.assertEqual(result["services"], ["imago", "other"])

    def test_unknown_vm_and_service_do_not_write(self):
        store, blob = control_store({})
        req = Mock()
        req.route_params = {"name": "unknown", "service": "imago"}
        req.method = "DELETE"
        req.headers = {}
        with (
            patch("function_app.load_function_config", return_value=valid_config()),
            patch("function_app.build_blob_control_store", return_value=store),
        ):
            self.assertEqual(management_service_monitoring(req).status_code, 404)
            req.route_params = {"name": "vm-one", "service": "unknown"}
            self.assertEqual(management_service_monitoring(req).status_code, 404)
        blob.upload_blob.assert_not_called()
