from __future__ import annotations

import inspect
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import azure.functions as func
from azure.core.exceptions import ResourceModifiedError, ResourceNotFoundError

import monitor
from azure_client import PowerState
from command_store import CommandStoreConflictError
from control_store import (
    BlobControlStore,
    ControlStoreConflictError,
    ControlStoreError,
    ControlValidationError,
    default_vm_control,
)
from function_app import (
    app,
    management_command,
    management_enable_vm,
    management_list_commands,
    management_list_vms,
    management_set_control,
    management_submit_command,
    management_unlock_recovery,
    monitor_timer,
)
from service_config import vm_state_key
from state_store import DEFAULT_VM_STATE, StateStoreError


def valid_config():
    return {
        "global": {
            "poll_interval_seconds": 300,
            "recovery_timeout_seconds": 900,
            "service_name": "imago",
        },
        "credentials": {
            "local": {
                "auth_type": "managed_identity",
            }
        },
        "vms": [
            {
                "name": "vm-one",
                "credential": "local",
                "subscription_id": "subscription-one",
                "resource_group": "rg-one",
                "vm_name": "azure-vm-one",
                "job_check": {"type": "always"},
                "work_check": {"type": "systemd_only"},
            }
        ],
    }


def control_record(
    mode="managed",
    desired_power=None,
    reason=None,
    generation=1,
):
    return {
        "mode": mode,
        "desired_power": desired_power,
        "reason": reason,
        "generation": generation,
        "requested_at": "2026-08-19T10:00:00Z",
        "requested_by": "operator-one",
    }


class FakeState:
    def __init__(self, initial=None):
        self.data = dict(DEFAULT_VM_STATE)
        self.data.update(initial or {})
        self.updates = []

    def get_vm_state(self, _name):
        return dict(self.data)

    def bind_vm_key(self, _legacy_name, _stable_key):
        return self.get_vm_state(_stable_key)

    def update_vm_state(self, _name, **kwargs):
        self.data.update(kwargs)
        self.updates.append(kwargs)

    def mutate_vm_state(self, _name, mutator):
        candidate = dict(self.data)
        changed = mutator(candidate)
        if changed:
            self.data = candidate
            self.updates.append(candidate)
        return changed


class BlobControlStoreTests(unittest.TestCase):
    def test_missing_blob_defaults_to_managed_and_is_created_on_first_write(self):
        blob_client = Mock()
        blob_client.download_blob.side_effect = ResourceNotFoundError("missing")
        blob_client.upload_blob.return_value = {"etag": '"new-etag"'}

        with patch("control_store.BlobClient", return_value=blob_client):
            store = BlobControlStore(
                "https://state.blob.core.windows.net",
                "monitor-state",
                "control.json",
                Mock(),
            )
            self.assertEqual(store.get_vm_control("vm-one"), default_vm_control())
            record = store.set_vm_control(
                "vm-one",
                mode="managed",
                desired_power=None,
                reason=None,
                requested_at="2026-08-19T10:00:00Z",
                requested_by="operator-one",
            )

        self.assertEqual(record["generation"], 1)
        upload_call = blob_client.upload_blob.call_args
        self.assertFalse(upload_call.kwargs["overwrite"])
        self.assertIn(b'"schema_version": 1', upload_call.args[0])
        self.assertIn(b'"vm-one"', upload_call.args[0])

    def test_existing_blob_is_updated_with_etag(self):
        downloader = Mock()
        downloader.readall.return_value = json.dumps(
            {
                "schema_version": 1,
                "vms": {"vm-one": control_record()},
            }
        ).encode()
        downloader.properties = SimpleNamespace(etag='"old-etag"')
        blob_client = Mock()
        blob_client.download_blob.return_value = downloader
        blob_client.upload_blob.return_value = {"etag": '"new-etag"'}

        with patch("control_store.BlobClient", return_value=blob_client):
            store = BlobControlStore(
                "https://state.blob.core.windows.net",
                "monitor-state",
                "control.json",
                Mock(),
            )
            record = store.set_vm_control(
                "vm-one",
                mode="suspended",
                desired_power="deallocated",
                reason="maintenance",
                requested_at="2026-08-19T11:00:00Z",
                requested_by="operator-two",
            )

        self.assertEqual(record["generation"], 2)
        upload_call = blob_client.upload_blob.call_args
        self.assertTrue(upload_call.kwargs["overwrite"])
        self.assertEqual(upload_call.kwargs["etag"], '"old-etag"')

    def test_migrates_legacy_control_to_stable_vm_key(self):
        downloader = Mock()
        downloader.readall.return_value = json.dumps(
            {
                "schema_version": 1,
                "vms": {"vm-one": control_record()},
            }
        ).encode()
        downloader.properties = SimpleNamespace(etag='"old-etag"')
        blob_client = Mock()
        blob_client.download_blob.return_value = downloader
        blob_client.upload_blob.return_value = {"etag": '"new-etag"'}

        stable_key = vm_state_key(valid_config()["vms"][0])
        with patch("control_store.BlobClient", return_value=blob_client):
            store = BlobControlStore(
                "https://state.blob.core.windows.net",
                "monitor-state",
                "control.json",
                Mock(),
            )
            store.bind_vm_key("vm-one", stable_key)

        self.assertEqual(store.get_vm_control(stable_key), control_record())
        self.assertEqual(store.get_vm_control("vm-one"), default_vm_control())
        payload = json.loads(blob_client.upload_blob.call_args.args[0])
        self.assertIn(stable_key, payload["vms"])
        self.assertNotIn("vm-one", payload["vms"])

    def test_conflicting_legacy_and_stable_controls_fail_closed(self):
        stable_key = vm_state_key(valid_config()["vms"][0])
        legacy = control_record()
        stable = {**legacy, "generation": legacy["generation"] + 1}
        downloader = Mock()
        downloader.readall.return_value = json.dumps(
            {
                "schema_version": 1,
                "vms": {
                    "vm-one": legacy,
                    stable_key: stable,
                },
            }
        ).encode()
        downloader.properties = SimpleNamespace(etag='"old-etag"')
        blob_client = Mock()
        blob_client.download_blob.return_value = downloader

        with patch("control_store.BlobClient", return_value=blob_client):
            store = BlobControlStore(
                "https://state.blob.core.windows.net",
                "monitor-state",
                "control.json",
                Mock(),
            )
            with self.assertRaisesRegex(ControlStoreError, "Conflicting"):
                store.bind_vm_key("vm-one", stable_key)

        blob_client.upload_blob.assert_not_called()

    def test_identical_control_is_idempotent(self):
        downloader = Mock()
        downloader.readall.return_value = json.dumps(
            {
                "schema_version": 1,
                "vms": {"vm-one": control_record()},
            }
        ).encode()
        downloader.properties = SimpleNamespace(etag='"old-etag"')
        blob_client = Mock()
        blob_client.download_blob.return_value = downloader

        with patch("control_store.BlobClient", return_value=blob_client):
            store = BlobControlStore(
                "https://state.blob.core.windows.net",
                "monitor-state",
                "control.json",
                Mock(),
            )
            record = store.set_vm_control(
                "vm-one",
                mode="managed",
                desired_power=None,
                reason=None,
                requested_at="2026-08-19T12:00:00Z",
                requested_by="operator-two",
            )

        self.assertEqual(record["generation"], 1)
        blob_client.upload_blob.assert_not_called()

    def test_concurrent_update_is_reported_as_conflict(self):
        downloader = Mock()
        downloader.readall.return_value = json.dumps(
            {
                "schema_version": 1,
                "vms": {"vm-one": control_record()},
            }
        ).encode()
        downloader.properties = SimpleNamespace(etag='"old-etag"')
        blob_client = Mock()
        blob_client.download_blob.return_value = downloader
        blob_client.upload_blob.side_effect = ResourceModifiedError("changed")

        with patch("control_store.BlobClient", return_value=blob_client):
            store = BlobControlStore(
                "https://state.blob.core.windows.net",
                "monitor-state",
                "control.json",
                Mock(),
            )
            with self.assertRaises(ControlStoreConflictError):
                store.set_vm_control(
                    "vm-one",
                    mode="observe",
                    desired_power=None,
                    reason="inspection",
                    requested_at="2026-08-19T11:00:00Z",
                    requested_by="operator-two",
                )

        self.assertEqual(store.get_vm_control("vm-one")["mode"], "managed")

    def test_suspended_control_requires_reason(self):
        blob_client = Mock()
        blob_client.download_blob.side_effect = ResourceNotFoundError("missing")

        with patch("control_store.BlobClient", return_value=blob_client):
            store = BlobControlStore(
                "https://state.blob.core.windows.net",
                "monitor-state",
                "control.json",
                Mock(),
            )
            with self.assertRaisesRegex(ControlStoreError, "reason is required"):
                store.set_vm_control(
                    "vm-one",
                    mode="suspended",
                    desired_power=None,
                    reason=None,
                    requested_at="2026-08-19T11:00:00Z",
                    requested_by="operator-two",
                )


class RuntimeControlTests(unittest.TestCase):
    def setUp(self):
        self.config = valid_config()
        self.vm_config = self.config["vms"][0]
        self.global_config = self.config["global"]
        self.credentials = self.config["credentials"]
        self.credential_cache = Mock()
        self.credential_cache.compute_client.return_value = Mock()

    def process(self, state, control):
        monitor.process_vm(
            self.vm_config,
            self.global_config,
            self.credential_cache,
            self.credentials,
            state,
            control,
        )

    def test_suspended_without_power_request_makes_no_azure_call(self):
        state = FakeState(
            {
                "start_retry_pending": True,
                "start_retry_attempts": 2,
            }
        )

        self.process(
            state,
            control_record(mode="suspended", reason="maintenance"),
        )

        self.credential_cache.compute_client.assert_not_called()
        self.assertFalse(state.data["start_retry_pending"])
        self.assertEqual(state.data["control_mode_applied"], "suspended")
        self.assertEqual(state.data["control_generation_applied"], 1)

    def test_suspended_deallocation_is_applied_once(self):
        for power in ("running", "stopped", "deallocated"):
            with self.subTest(power=power):
                controller = Mock()
                controller.get_power_state.return_value = PowerState(
                    f"PowerState/{power}",
                )
                controller.stop.return_value = True
                state = FakeState()
                control = control_record(
                    mode="suspended",
                    desired_power="deallocated",
                    reason="maintenance",
                )

                with patch("monitor.VmController", return_value=controller):
                    self.process(state, control)
                    self.process(state, control)

                if power == "deallocated":
                    controller.stop.assert_not_called()
                else:
                    controller.stop.assert_called_once_with(deallocate=True)
                controller.get_power_state.assert_called_once_with()
                self.assertEqual(
                    state.data["last_power_state"], "PowerState/deallocated",
                )
                self.assertEqual(state.data["control_generation_applied"], 1)

    def test_failed_suspended_deallocation_remains_pending(self):
        for power in ("running", "stopped"):
            with self.subTest(power=power):
                controller = Mock()
                controller.get_power_state.return_value = PowerState(
                    f"PowerState/{power}",
                )
                controller.stop.return_value = False
                state = FakeState()
                control = control_record(
                    mode="suspended",
                    desired_power="deallocated",
                    reason="maintenance",
                )
                with patch("monitor.VmController", return_value=controller):
                    self.process(state, control)
                    self.process(state, control)
                self.assertEqual(controller.stop.call_count, 2)
                controller.stop.assert_called_with(deallocate=True)
                self.assertEqual(state.data["control_generation_applied"], 0)

    def test_unconfirmed_suspended_deallocation_waits_for_a_known_state(self):
        for power in (None, "unknown", "starting", "stopping", "deallocating"):
            with self.subTest(power=power):
                controller = Mock()
                controller.get_power_state.return_value = (
                    PowerState(f"PowerState/{power}") if power else None
                )
                state = FakeState()
                control = control_record(
                    mode="suspended", desired_power="deallocated",
                    reason="maintenance",
                )
                with patch("monitor.VmController", return_value=controller):
                    self.process(state, control)
                    self.process(state, control)
                controller.stop.assert_not_called()
                self.assertEqual(controller.get_power_state.call_count, 2)
                self.assertEqual(state.data["control_generation_applied"], 0)

    def test_operator_observe_suppresses_job_gated_start(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState(
            "PowerState/deallocated"
        )
        state = FakeState(
            {
                "start_retry_pending": True,
                "start_retry_attempts": 2,
            }
        )

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.has_pending_job") as has_pending_job,
        ):
            self.process(
                state,
                control_record(mode="observe", reason="inspection"),
            )

        has_pending_job.assert_not_called()
        controller.start.assert_not_called()
        self.assertFalse(state.data["start_retry_pending"])
        self.assertEqual(state.data["control_mode_applied"], "observe")

    def test_operator_observe_preserves_recovery_incident(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        state = FakeState(
            {
                "cloud_recovery_issued": True,
                "recovery_started_at": 1000,
            }
        )

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state", return_value="active"),
            patch("monitor.is_imago_working", return_value=True),
        ):
            self.process(
                state,
                control_record(mode="observe", reason="inspection"),
            )

        self.assertTrue(state.data["cloud_recovery_issued"])
        self.assertEqual(state.data["recovery_started_at"], 1000)
        controller.stop.assert_not_called()

    def test_invalid_runtime_control_fails_before_azure_calls(self):
        state = FakeState()

        with self.assertRaisesRegex(StateStoreError, "invalid durable control mode"):
            self.process(
                state,
                {
                    **control_record(),
                    "mode": "invalid",
                },
            )

        self.credential_cache.compute_client.assert_not_called()

    def test_run_once_routes_controls_by_vm_name(self):
        controls = {"vm-one": control_record(mode="observe", reason="inspection")}

        with patch("monitor.process_vm") as process_vm:
            monitor.run_once(
                self.config,
                self.credential_cache,
                Mock(),
                controls,
            )

        self.assertIs(process_vm.call_args.args[5], controls["vm-one"])


class ManagementApiTests(unittest.TestCase):
    @staticmethod
    def request(name="vm-one", body=None, headers=None):
        request = Mock()
        request.route_params = {"name": name}
        request.headers = headers or {}
        request.get_json.return_value = body
        return request

    @staticmethod
    def response_json(response):
        return json.loads(response.get_body().decode("utf-8"))

    def test_put_control_persists_suspension(self):
        store = Mock()
        store.etag = '"new-etag"'
        store.set_vm_control.return_value = control_record(
            mode="suspended",
            desired_power="deallocated",
            reason="maintenance",
        )
        request = self.request(
            body={
                "mode": "suspended",
                "desired_power": "deallocated",
                "reason": "maintenance",
            }
        )

        with (
            patch("function_app.load_function_config", return_value=valid_config()),
            patch("function_app.build_blob_control_store", return_value=store),
        ):
            response = management_set_control(request)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.response_json(response)["control"]["mode"], "suspended")
        self.assertEqual(
            store.set_vm_control.call_args.kwargs["requested_by"],
            "function-key",
        )
        self.assertEqual(
            store.set_vm_control.call_args.args[0],
            vm_state_key(valid_config()["vms"][0]),
        )

    def test_put_control_accepts_managed_without_reason(self):
        store = Mock()
        store.etag = '"new-etag"'
        store.set_vm_control.return_value = control_record(
            mode="managed",
            reason=None,
            generation=2,
        )
        request = self.request(body={"mode": "managed"})

        with (
            patch("function_app.load_function_config", return_value=valid_config()),
            patch("function_app.build_blob_control_store", return_value=store),
        ):
            response = management_set_control(request)

        self.assertEqual(response.status_code, 200)
        self.assertIsNone(store.set_vm_control.call_args.kwargs["reason"])

    def test_put_control_rejects_unknown_vm(self):
        request = self.request(name="missing", body={"mode": "managed"})

        with patch("function_app.load_function_config", return_value=valid_config()):
            response = management_set_control(request)

        self.assertEqual(response.status_code, 404)

    def test_put_control_rejects_unknown_fields(self):
        request = self.request(body={"mode": "managed", "config": {}})

        with patch("function_app.load_function_config", return_value=valid_config()):
            response = management_set_control(request)

        self.assertEqual(response.status_code, 400)
        self.assertIn("Unknown control fields", self.response_json(response)["error"])

    def test_put_control_returns_conflict_for_concurrent_write(self):
        store = Mock()
        store.set_vm_control.side_effect = ControlStoreConflictError("changed")
        request = self.request(body={"mode": "managed"})

        with (
            patch("function_app.load_function_config", return_value=valid_config()),
            patch("function_app.build_blob_control_store", return_value=store),
        ):
            response = management_set_control(request)

        self.assertEqual(response.status_code, 409)

    def test_put_control_returns_bad_request_for_invalid_control(self):
        store = Mock()
        store.set_vm_control.side_effect = ControlValidationError("invalid mode")
        request = self.request(body={"mode": "invalid"})

        with (
            patch("function_app.load_function_config", return_value=valid_config()),
            patch("function_app.build_blob_control_store", return_value=store),
        ):
            response = management_set_control(request)

        self.assertEqual(response.status_code, 400)

    def test_put_control_returns_service_unavailable_for_storage_error(self):
        store = Mock()
        store.set_vm_control.side_effect = ControlStoreError("storage unavailable")
        request = self.request(body={"mode": "managed"})

        with (
            patch("function_app.load_function_config", return_value=valid_config()),
            patch("function_app.build_blob_control_store", return_value=store),
        ):
            response = management_set_control(request)

        self.assertEqual(response.status_code, 503)

    def test_list_vms_returns_control_and_cached_state(self):
        state = Mock()
        state.get_vm_state.return_value = dict(DEFAULT_VM_STATE)
        controls = Mock()
        controls.etag = '"etag"'
        controls.get_vm_control.return_value = default_vm_control()

        with (
            patch("function_app.load_function_config", return_value=valid_config()),
            patch("function_app.build_blob_state_store", return_value=state),
            patch("function_app.build_blob_control_store", return_value=controls),
        ):
            response = management_list_vms(Mock())

        payload = self.response_json(response)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["vms"][0]["name"], "vm-one")
        self.assertEqual(payload["vms"][0]["services"], ["imago"])
        self.assertEqual(payload["vms"][0]["control"]["mode"], "managed")

    def test_unlock_recovery_updates_blob_state(self):
        state = Mock()
        state.get_vm_state.return_value = dict(DEFAULT_VM_STATE)
        request = self.request()

        with (
            patch("function_app.load_function_config", return_value=valid_config()),
            patch("function_app.build_blob_state_store", return_value=state),
        ):
            response = management_unlock_recovery(request)

        self.assertEqual(response.status_code, 200)
        state.update_vm_state.assert_called_once()
        self.assertFalse(
            state.update_vm_state.call_args.kwargs["recovery_lockout"]
        )

    def test_enable_clears_permanent_disable(self):
        state = Mock()
        state.get_vm_state.return_value = dict(DEFAULT_VM_STATE)
        request = self.request()

        with (
            patch("function_app.load_function_config", return_value=valid_config()),
            patch("function_app.build_blob_state_store", return_value=state),
        ):
            response = management_enable_vm(request)

        self.assertEqual(response.status_code, 200)
        self.assertFalse(
            state.update_vm_state.call_args.kwargs["permanently_disabled"]
        )

    def test_timer_fails_before_monitor_cycle_when_control_is_unavailable(self):
        timer = SimpleNamespace(past_due=False)

        with (
            patch("function_app.load_function_config", return_value=valid_config()),
            patch("function_app.build_blob_state_store", return_value=Mock()),
            patch(
                "function_app.build_blob_control_store",
                side_effect=ControlStoreError("storage unavailable"),
            ),
            patch("function_app.run_once") as run_once,
        ):
            with self.assertRaisesRegex(ControlStoreError, "storage unavailable"):
                monitor_timer(timer)

        run_once.assert_not_called()

    def test_submit_command_queues_allowlisted_action(self):
        config = valid_config()
        config["guest_actions"] = {
            "inspect-service": {"script": ["systemctl status imago"]}
        }
        config["vms"][0]["allowed_guest_actions"] = ["inspect-service"]
        store = Mock()
        store.submit.return_value = {"id": "command-one", "status": "pending"}
        request = self.request(
            body={"action": "inspect-service", "reason": "diagnose"},
            headers={"Idempotency-Key": "request-one"},
        )

        with (
            patch("function_app.load_function_config", return_value=config),
            patch("function_app.build_blob_command_store", return_value=store),
        ):
            response = management_submit_command(request)

        self.assertEqual(response.status_code, 202)
        self.assertEqual(
            store.submit.call_args.kwargs["requested_by"], "function-key"
        )
        self.assertEqual(
            store.submit.call_args.kwargs["idempotency_key"], "request-one"
        )
        self.assertEqual(
            store.submit.call_args.kwargs["vm_resource_id"],
            "/subscriptions/subscription-one/resourceGroups/rg-one"
            "/providers/Microsoft.Compute/virtualMachines/azure-vm-one",
        )

    def test_submit_command_requires_idempotency_key(self):
        config = valid_config()
        config["guest_actions"] = {
            "inspect-service": {"script": ["systemctl status imago"]}
        }
        config["vms"][0]["allowed_guest_actions"] = ["inspect-service"]
        request = self.request(
            body={"action": "inspect-service", "reason": "diagnose"}
        )

        with patch("function_app.load_function_config", return_value=config):
            response = management_submit_command(request)

        self.assertEqual(response.status_code, 400)
        self.assertIn("Idempotency-Key", self.response_json(response)["error"])

    def test_submit_command_returns_conflict_for_reused_key_payload(self):
        config = valid_config()
        config["guest_actions"] = {
            "inspect-service": {"script": ["systemctl status imago"]}
        }
        config["vms"][0]["allowed_guest_actions"] = ["inspect-service"]
        store = Mock()
        store.submit.side_effect = CommandStoreConflictError(
            "Idempotency key was already used for a different command"
        )
        request = self.request(
            body={"action": "inspect-service", "reason": "different"},
            headers={"Idempotency-Key": "request-one"},
        )

        with (
            patch("function_app.load_function_config", return_value=config),
            patch("function_app.build_blob_command_store", return_value=store),
        ):
            response = management_submit_command(request)

        self.assertEqual(response.status_code, 409)

    def test_submit_command_rejects_disallowed_action(self):
        request = self.request(
            body={"action": "raw-shell", "reason": "diagnose"},
            headers={"Idempotency-Key": "request-one"},
        )

        with patch("function_app.load_function_config", return_value=valid_config()):
            response = management_submit_command(request)

        self.assertEqual(response.status_code, 400)

    def test_multi_service_command_requires_service_target(self):
        config = valid_config()
        vm = config["vms"][0]
        vm.pop("work_check")
        vm["services"] = [{"name": "service-one"}, {"name": "service-two"}]
        vm["allowed_guest_actions"] = ["service-status"]
        request = self.request(
            body={"action": "service-status", "reason": "diagnose"},
            headers={"Idempotency-Key": "request-one"},
        )

        with patch("function_app.load_function_config", return_value=config):
            response = management_submit_command(request)

        self.assertEqual(response.status_code, 400)
        self.assertIn("requires service", self.response_json(response)["error"])

    def test_multi_service_command_persists_selected_service(self):
        config = valid_config()
        vm = config["vms"][0]
        vm.pop("work_check")
        vm["services"] = [{"name": "service-one"}, {"name": "service-two"}]
        vm["allowed_guest_actions"] = ["service-status"]
        store = Mock()
        store.submit.return_value = {"id": "command-one", "status": "pending"}
        request = self.request(
            body={
                "action": "service-status",
                "service": "service-two",
                "reason": "diagnose",
            },
            headers={"Idempotency-Key": "request-one"},
        )

        with (
            patch("function_app.load_function_config", return_value=config),
            patch("function_app.build_blob_command_store", return_value=store),
        ):
            response = management_submit_command(request)

        self.assertEqual(response.status_code, 202)
        self.assertEqual(
            store.submit.call_args.kwargs["service_name"],
            "service-two",
        )

    def test_list_commands_returns_records(self):
        store = Mock()
        store.list.return_value = [{"id": "command-one"}]
        request = Mock()
        request.params = {}

        with (
            patch("function_app.load_function_config", return_value=valid_config()),
            patch("function_app.build_blob_command_store", return_value=store),
        ):
            response = management_list_commands(request)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            self.response_json(response)["commands"][0]["id"], "command-one"
        )

    def test_delete_command_cancels_pending_record(self):
        store = Mock()
        store.cancel.return_value = {"id": "command-one", "status": "cancelled"}
        request = Mock()
        request.route_params = {"command_id": "command-one"}
        request.method = "DELETE"

        with (
            patch("function_app.load_function_config", return_value=valid_config()),
            patch("function_app.build_blob_command_store", return_value=store),
        ):
            response = management_command(request)

        self.assertEqual(response.status_code, 200)
        store.cancel.assert_called_once()


class ManagementDeploymentContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.functions = app.get_functions()

    @staticmethod
    def read_project_file(*parts):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, *parts), encoding="utf-8") as source:
            return source.read()

    def test_function_routes_require_platform_function_key(self):
        routes = set()
        for function in self.functions:
            for binding in function.get_bindings():
                definition = binding.get_dict_repr()
                if definition["type"] == "httpTrigger":
                    routes.add(definition["route"])
                    self.assertEqual(
                        definition["authLevel"], func.AuthLevel.FUNCTION,
                        definition["route"],
                    )
        self.assertEqual(routes, {
            "v1/notifications/test",
            "v1/vms",
            "v1/vms/{name}/control",
            "v1/vms/{name}/services",
            "v1/vms/{name}/services/{service}",
            "v1/vms/{name}/unlock-recovery",
            "v1/vms/{name}/enable",
            "v1/vms/{name}/commands",
            "v1/commands",
            "v1/commands/{command_id}",
        })

    def test_function_input_bindings_match_python_parameters(self):
        for function in self.functions:
            parameters = set(
                inspect.signature(function.get_user_function()).parameters
            )
            input_bindings = set()
            for binding in function.get_bindings():
                definition = binding.get_dict_repr()
                direction = definition.get("direction")
                if getattr(direction, "name", None) == "IN":
                    input_bindings.add(definition["name"])
            self.assertEqual(
                input_bindings,
                parameters,
                f"{function.get_function_name()} input bindings do not match "
                "its Python signature",
            )

    def test_infrastructure_binds_control_blob(self):
        template = self.read_project_file("infra", "main.bicep")

        self.assertIn("IMAGO_CONTROL_BLOB: 'control.json'", template)
        self.assertIn("IMAGO_COMMAND_PREFIX: 'commands'", template)

    def test_both_deployment_scripts_package_runtime_modules(self):
        powershell = self.read_project_file("infra", "deploy.ps1")
        bash = self.read_project_file("infra", "deploy.sh")

        self.assertIn("'control_store.py'", powershell)
        self.assertIn('"$PROJECT_ROOT/control_store.py"', bash)
        self.assertIn("'command_store.py'", powershell)
        self.assertIn("'blob_command_store.py'", powershell)
        self.assertIn("'guest_actions.py'", powershell)
        self.assertIn("'durability.py'", powershell)
        self.assertIn("'service_config.py'", powershell)
        self.assertIn('"$PROJECT_ROOT/command_store.py"', bash)
        self.assertIn('"$PROJECT_ROOT/blob_command_store.py"', bash)
        self.assertIn('"$PROJECT_ROOT/guest_actions.py"', bash)
        self.assertIn('"$PROJECT_ROOT/durability.py"', bash)
        self.assertIn('"$PROJECT_ROOT/service_config.py"', bash)

    def test_both_deployment_scripts_verify_all_registered_functions(self):
        powershell = self.read_project_file("infra", "deploy.ps1")
        bash = self.read_project_file("infra", "deploy.sh")
        expected_functions = (
            "management_command",
            "management_enable_vm",
            "management_list_commands",
            "management_list_vms",
            "management_set_control",
            "management_submit_command",
            "management_unlock_recovery",
            "monitor_timer",
        )

        self.assertIn("'functionapp', 'function', 'list'", powershell)
        self.assertIn("az functionapp function list", bash)
        for function_name in expected_functions:
            self.assertIn(function_name, powershell)
            self.assertIn(function_name, bash)


if __name__ == "__main__":
    unittest.main()
