from __future__ import annotations

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from azure.core.exceptions import ResourceExistsError

from azure_client import GuestCommandResult, PowerState, VmController
from blob_command_store import BlobCommandStore
from command_store import (
    CommandStoreConflictError,
    FileCommandStore,
    new_command_record,
    validate_command_record,
)
from guest_actions import resolve_guest_action
import monitor
from state_store import DEFAULT_VM_STATE

VM_RESOURCE_ID = (
    "/subscriptions/subscription-one/resourceGroups/rg-one"
    "/providers/Microsoft.Compute/virtualMachines/azure-vm-one"
)


def command_config():
    return {
        "global": {
            "poll_interval_seconds": 60,
            "recovery_timeout_seconds": 900,
            "service_name": "krea2",
        },
        "guest_actions": {
            "inspect-service": {
                "script": ["systemctl status krea2 --no-pager"],
                "timeout_seconds": 90,
            }
        },
        "credentials": {
            "account-one": {
                "auth_type": "managed_identity",
            }
        },
        "vms": [
            {
                "name": "vm-one",
                "credential": "account-one",
                "subscription_id": "subscription-one",
                "resource_group": "rg-one",
                "vm_name": "azure-vm-one",
                "allowed_guest_actions": ["inspect-service"],
                "job_check": {"type": "always"},
                "work_check": {"type": "systemd_only"},
            }
        ],
    }


def pending_command():
    return new_command_record(
        "vm-one",
        "inspect-service",
        vm_resource_id=VM_RESOURCE_ID,
        reason="diagnose service",
        requested_at="2026-08-20T00:00:00Z",
        requested_by="operator-one",
        expires_at="2999-08-20T02:00:00Z",
    )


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


class FileCommandStoreTests(unittest.TestCase):
    def test_legacy_command_loads_without_an_assumed_resource_identity(self):
        record = pending_command()
        record["schema_version"] = 1
        record.pop("vm_resource_id")

        loaded = validate_command_record(record, "legacy command")

        self.assertEqual(loaded["schema_version"], 1)
        self.assertIsNone(loaded["vm_resource_id"])

    def test_directory_entries_are_fsynced(self):
        with tempfile.TemporaryDirectory() as directory:
            store = FileCommandStore(directory)
            with patch("command_store.fsync_directory") as fsync_directory:
                record = store.submit(
                    "vm-one",
                    "inspect-service",
                    vm_resource_id=VM_RESOURCE_ID,
                    reason="diagnose",
                    requested_at="2026-08-20T00:00:00Z",
                    requested_by="operator",
                    expires_at="2026-08-20T01:00:00Z",
                )
                store.cancel(record["id"], "2026-08-20T00:02:00Z")
                store.prune("2026-08-21T00:00:00Z")

            self.assertEqual(fsync_directory.call_count, 3)
            fsync_directory.assert_called_with(directory)

    def test_command_lifecycle_is_persisted(self):
        with tempfile.TemporaryDirectory() as directory:
            store = FileCommandStore(directory)
            record = store.submit(
                "vm-one",
                "inspect-service",
                vm_resource_id=VM_RESOURCE_ID,
                service_name="service-one",
                reason="diagnose",
                requested_at="2026-08-20T00:00:00Z",
                requested_by="operator",
                expires_at="2026-08-20T01:00:00Z",
            )
            store.mark_dispatching(record["id"], "2026-08-20T00:01:00Z")
            completed = store.complete(
                record["id"],
                status="succeeded",
                completed_at="2026-08-20T00:02:00Z",
                exit_code=0,
                stdout="active",
                stdout_truncated=True,
            )

            self.assertEqual(completed["status"], "succeeded")
            self.assertEqual(completed["schema_version"], 2)
            self.assertEqual(completed["vm_resource_id"], VM_RESOURCE_ID)
            self.assertEqual(completed["service_name"], "service-one")
            self.assertEqual(completed["stdout"], "active")
            self.assertTrue(completed["stdout_truncated"])
            self.assertEqual(store.get(record["id"]), completed)

    def test_idempotent_submit_returns_existing_command(self):
        with tempfile.TemporaryDirectory() as directory:
            store = FileCommandStore(directory)
            first = store.submit(
                "vm-one",
                "inspect-service",
                vm_resource_id=VM_RESOURCE_ID,
                reason="diagnose",
                requested_at="2026-08-20T00:00:00Z",
                requested_by="operator",
                expires_at="2026-08-20T01:00:00Z",
                idempotency_key="request-one",
            )
            retried = store.submit(
                "vm-one",
                "inspect-service",
                vm_resource_id=VM_RESOURCE_ID,
                reason="diagnose",
                requested_at="2026-08-20T00:00:05Z",
                requested_by="operator",
                expires_at="2026-08-20T01:00:05Z",
                idempotency_key="request-one",
            )

            self.assertEqual(retried, first)
            self.assertEqual(len(store.list(limit=None)), 1)

    def test_idempotency_key_reuse_with_different_payload_conflicts(self):
        with tempfile.TemporaryDirectory() as directory:
            store = FileCommandStore(directory)
            store.submit(
                "vm-one",
                "inspect-service",
                vm_resource_id=VM_RESOURCE_ID,
                reason="first",
                requested_at="2026-08-20T00:00:00Z",
                requested_by="operator",
                expires_at="2026-08-20T01:00:00Z",
                idempotency_key="request-one",
            )

            with self.assertRaisesRegex(
                CommandStoreConflictError,
                "different command",
            ):
                store.submit(
                    "vm-one",
                    "inspect-service",
                    vm_resource_id=VM_RESOURCE_ID,
                    reason="different",
                    requested_at="2026-08-20T00:00:05Z",
                    requested_by="operator",
                    expires_at="2026-08-20T01:00:05Z",
                    idempotency_key="request-one",
                )

    def test_only_pending_command_can_be_cancelled(self):
        with tempfile.TemporaryDirectory() as directory:
            store = FileCommandStore(directory)
            record = store.submit(
                "vm-one",
                "inspect-service",
                vm_resource_id=VM_RESOURCE_ID,
                reason="diagnose",
                requested_at="2026-08-20T00:00:00Z",
                requested_by="operator",
                expires_at="2026-08-20T01:00:00Z",
            )
            store.mark_dispatching(record["id"], "2026-08-20T00:01:00Z")

            with self.assertRaises(CommandStoreConflictError):
                store.cancel(record["id"], "2026-08-20T00:02:00Z")

    def test_list_filters_by_vm_and_status(self):
        with tempfile.TemporaryDirectory() as directory:
            store = FileCommandStore(directory)
            expected = store.submit(
                "vm-one",
                "inspect-service",
                vm_resource_id=VM_RESOURCE_ID,
                reason="diagnose",
                requested_at="2026-08-20T00:00:00Z",
                requested_by="operator",
                expires_at="2026-08-20T01:00:00Z",
            )
            store.submit(
                "vm-two",
                "inspect-service",
                vm_resource_id=(
                    "/subscriptions/subscription-one/resourceGroups/rg-one"
                    "/providers/Microsoft.Compute/virtualMachines/azure-vm-two"
                ),
                reason="diagnose",
                requested_at="2026-08-20T00:01:00Z",
                requested_by="operator",
                expires_at="2026-08-20T01:00:00Z",
            )

            records = store.list(vm_name="vm-one", statuses={"pending"})

            self.assertEqual([record["id"] for record in records], [expected["id"]])

    def test_list_without_limit_returns_all_matching_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            store = FileCommandStore(directory)
            first = store.submit(
                "vm-one",
                "inspect-service",
                vm_resource_id=VM_RESOURCE_ID,
                reason="first",
                requested_at="2026-08-20T00:00:00Z",
                requested_by="operator",
                expires_at="2026-08-20T01:00:00Z",
            )
            second = store.submit(
                "vm-one",
                "inspect-service",
                vm_resource_id=VM_RESOURCE_ID,
                reason="second",
                requested_at="2026-08-20T00:01:00Z",
                requested_by="operator",
                expires_at="2026-08-20T01:00:00Z",
            )

            records = store.list(statuses={"pending"}, limit=None)

            self.assertEqual(
                [record["id"] for record in records],
                [second["id"], first["id"]],
            )

    def test_prune_removes_only_old_terminal_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            store = FileCommandStore(directory)
            old = store.submit(
                "vm-one",
                "inspect-service",
                vm_resource_id=VM_RESOURCE_ID,
                reason="old",
                requested_at="2026-08-01T00:00:00Z",
                requested_by="operator",
                expires_at="2026-08-01T01:00:00Z",
            )
            store.mark_dispatching(old["id"], "2026-08-01T00:01:00Z")
            store.complete(
                old["id"],
                status="succeeded",
                completed_at="2026-08-01T00:02:00Z",
                exit_code=0,
            )
            pending = store.submit(
                "vm-one",
                "inspect-service",
                vm_resource_id=VM_RESOURCE_ID,
                reason="pending",
                requested_at="2026-08-20T00:00:00Z",
                requested_by="operator",
                expires_at="2026-08-20T01:00:00Z",
            )

            removed = store.prune("2026-08-10T00:00:00Z")

            self.assertEqual(removed, 1)
            self.assertEqual(store.get(pending["id"])["status"], "pending")


class BlobCommandStoreTests(unittest.TestCase):
    def test_idempotent_submit_returns_existing_blob_command(self):
        existing = new_command_record(
            "vm-one",
            "inspect-service",
            vm_resource_id=VM_RESOURCE_ID,
            reason="diagnose",
            requested_at="2026-08-20T00:00:00Z",
            requested_by="operator",
            expires_at="2026-08-20T01:00:00Z",
            idempotency_key="request-one",
        )
        downloader = Mock()
        downloader.readall.return_value = json.dumps(existing).encode()
        downloader.properties = SimpleNamespace(etag='"old-etag"')
        blob = Mock()
        blob.blob_name = f"commands/{existing['id']}.json"
        blob.upload_blob.side_effect = ResourceExistsError("exists")
        blob.download_blob.return_value = downloader
        container = Mock()
        container.get_blob_client.return_value = blob
        service = Mock()
        service.get_container_client.return_value = container

        with patch("blob_command_store.BlobServiceClient", return_value=service):
            store = BlobCommandStore(
                "https://state.blob.core.windows.net",
                "monitor-state",
                "commands",
                Mock(),
            )
            retried = store.submit(
                "vm-one",
                "inspect-service",
                vm_resource_id=VM_RESOURCE_ID,
                reason="diagnose",
                requested_at="2026-08-20T00:00:05Z",
                requested_by="operator",
                expires_at="2026-08-20T01:00:05Z",
                idempotency_key="request-one",
            )

        self.assertEqual(retried, existing)

    def test_blob_idempotency_key_payload_conflict_is_rejected(self):
        existing = new_command_record(
            "vm-one",
            "inspect-service",
            vm_resource_id=VM_RESOURCE_ID,
            reason="diagnose",
            requested_at="2026-08-20T00:00:00Z",
            requested_by="operator",
            expires_at="2026-08-20T01:00:00Z",
            idempotency_key="request-one",
        )
        downloader = Mock()
        downloader.readall.return_value = json.dumps(existing).encode()
        downloader.properties = SimpleNamespace(etag='"old-etag"')
        blob = Mock()
        blob.blob_name = f"commands/{existing['id']}.json"
        blob.upload_blob.side_effect = ResourceExistsError("exists")
        blob.download_blob.return_value = downloader
        container = Mock()
        container.get_blob_client.return_value = blob
        service = Mock()
        service.get_container_client.return_value = container

        with patch("blob_command_store.BlobServiceClient", return_value=service):
            store = BlobCommandStore(
                "https://state.blob.core.windows.net",
                "monitor-state",
                "commands",
                Mock(),
            )
            with self.assertRaisesRegex(
                CommandStoreConflictError, "different command"
            ):
                store.submit(
                    "vm-one",
                    "service-status",
                    vm_resource_id=VM_RESOURCE_ID,
                    reason="diagnose",
                    requested_at="2026-08-20T00:00:05Z",
                    requested_by="operator",
                    expires_at="2026-08-20T01:00:05Z",
                    idempotency_key="request-one",
                )

    def test_dispatch_update_uses_blob_etag(self):
        record = pending_command()
        downloader = Mock()
        downloader.readall.return_value = json.dumps(record).encode()
        downloader.properties = SimpleNamespace(etag='"old-etag"')
        blob = Mock()
        blob.blob_name = f"commands/{record['id']}.json"
        blob.download_blob.return_value = downloader
        container = Mock()
        container.get_blob_client.return_value = blob
        service = Mock()
        service.get_container_client.return_value = container

        with patch("blob_command_store.BlobServiceClient", return_value=service):
            store = BlobCommandStore(
                "https://state.blob.core.windows.net",
                "monitor-state",
                "commands",
                Mock(),
            )
            updated = store.mark_dispatching(
                record["id"], "2026-08-20T00:01:00Z"
            )

        self.assertEqual(updated["status"], "dispatching")
        self.assertEqual(blob.upload_blob.call_args.kwargs["etag"], '"old-etag"')


class GuestCommandConfigurationTests(unittest.TestCase):
    def test_accepts_allowlisted_guest_action(self):
        config = command_config()

        self.assertIs(monitor.validate_config(config), config)

    def test_rejects_unknown_allowed_action(self):
        config = command_config()
        config["vms"][0]["allowed_guest_actions"] = ["missing"]

        with self.assertRaisesRegex(monitor.ConfigError, "unknown actions"):
            monitor.validate_config(config)

    def test_rejects_action_script_that_is_not_a_list(self):
        config = command_config()
        config["guest_actions"]["inspect-service"]["script"] = "whoami"

        with self.assertRaisesRegex(monitor.ConfigError, "non-empty list"):
            monitor.validate_config(config)

    def test_accepts_builtin_action_without_custom_definition(self):
        config = command_config()
        config["guest_actions"] = {}
        config["vms"][0]["allowed_guest_actions"] = ["service-status"]

        monitor.validate_config(config)
        action = resolve_guest_action("service-status", config["vms"][0], config)

        self.assertIn("systemctl show krea2", action["script"][0])
        self.assertIn("ActiveState", action["script"][0])

    def test_builtin_action_uses_vm_service_override(self):
        config = command_config()
        config["vms"][0]["service_name"] = "t2i-frame-generator"

        action = resolve_guest_action("service-status", config["vms"][0], config)

        self.assertIn("t2i-frame-generator", action["script"][0])

    def test_multi_service_action_requires_target(self):
        config = command_config()
        vm = config["vms"][0]
        vm.pop("work_check")
        vm["services"] = [{"name": "service-one"}, {"name": "service-two"}]

        with self.assertRaisesRegex(ValueError, "requires service"):
            resolve_guest_action("service-status", vm, config)

        action = resolve_guest_action(
            "service-status",
            vm,
            config,
            service_name="service-two",
        )
        self.assertIn("service-two", action["script"][0])

    def test_custom_action_cannot_override_builtin(self):
        config = command_config()
        config["guest_actions"]["service-status"] = {"script": ["true"]}

        with self.assertRaisesRegex(monitor.ConfigError, "cannot override"):
            monitor.validate_config(config)

    def test_accepts_multiple_services(self):
        config = command_config()
        vm = config["vms"][0]
        vm.pop("work_check")
        vm["services"] = [
            {"name": "service-one", "work_check": {"type": "systemd_only"}},
            {"name": "service-two", "work_check": {"type": "systemd_only"}},
        ]

        monitor.validate_config(config)

        self.assertEqual(
            [service["name"] for service in monitor.configured_services(vm, config["global"])],
            ["service-one", "service-two"],
        )

    def test_rejects_duplicate_services(self):
        config = command_config()
        vm = config["vms"][0]
        vm.pop("work_check")
        vm["services"] = [{"name": "same"}, {"name": "same"}]

        with self.assertRaisesRegex(monitor.ConfigError, "duplicate service"):
            monitor.validate_config(config)

    def test_rejects_mixed_legacy_and_multi_service_config(self):
        config = command_config()
        config["vms"][0]["services"] = [{"name": "service-one"}]

        with self.assertRaisesRegex(monitor.ConfigError, "cannot be combined"):
            monitor.validate_config(config)


class GuestCommandExecutionTests(unittest.TestCase):
    def test_structured_run_command_extracts_guest_exit_and_streams(self):
        controller = VmController(Mock(), "rg-one", "vm-one")
        marker = "KREA2_GUEST_COMMAND_fixed"
        output = (
            f"{marker}:EXIT:7\n"
            f"{marker}:STDOUT_TRUNCATED:0\n"
            f"{marker}:STDERR_TRUNCATED:0\n"
            f"{marker}:STDOUT\nstandard output\n"
            f"{marker}:STDERR\nstandard error\n"
            f"{marker}:END"
        )
        with (
            patch("azure_client.uuid.uuid4", return_value=SimpleNamespace(hex="fixed")),
            patch.object(
                controller,
                "_run_command_messages",
                return_value=(True, [f"[stdout]\n{output}\n[stderr]\n"]),
            ),
        ):
            result = controller.run_guest_command(["exit 7"])

        self.assertTrue(result.confirmed)
        self.assertEqual(result.exit_code, 7)
        self.assertEqual(result.stdout, "standard output")
        self.assertEqual(result.stderr, "standard error")

    def test_structured_run_command_preserves_guest_truncation_flags(self):
        controller = VmController(Mock(), "rg-one", "vm-one")
        marker = "KREA2_GUEST_COMMAND_fixed"
        output = (
            f"{marker}:EXIT:0\n"
            f"{marker}:STDOUT_TRUNCATED:1\n"
            f"{marker}:STDERR_TRUNCATED:1\n"
            f"{marker}:STDOUT\nstandard output\n"
            f"{marker}:STDERR\nstandard error\n"
            f"{marker}:END"
        )
        with (
            patch("azure_client.uuid.uuid4", return_value=SimpleNamespace(hex="fixed")),
            patch.object(
                controller,
                "_run_command_messages",
                return_value=(True, [f"[stdout]\n{output}\n[stderr]\n"]),
            ) as run_command,
        ):
            result = controller.run_guest_command(["printf output"])

        self.assertTrue(result.confirmed)
        self.assertTrue(result.stdout_truncated)
        self.assertTrue(result.stderr_truncated)
        wrapper = run_command.call_args.args[0][0]
        self.assertIn('head -c 2048 "$_krea2_stdout"', wrapper)
        self.assertIn('head -c 1024 "$_krea2_stderr"', wrapper)

    def test_running_vm_executes_command_and_skips_monitoring(self):
        config = command_config()
        vm_cfg = config["vms"][0]
        command = pending_command()
        command_store = Mock()
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        controller.run_guest_command.return_value = GuestCommandResult(
            confirmed=True,
            exit_code=0,
            stdout="active",
        )
        credential_cache = Mock()
        credential_cache.compute_client.return_value = Mock()

        with patch("monitor.VmController", return_value=controller):
            monitor.process_guest_command(
                vm_cfg,
                config,
                credential_cache,
                command_store,
                command,
            )

        command_store.mark_dispatching.assert_called_once()
        self.assertEqual(
            command_store.complete.call_args.kwargs["status"], "succeeded"
        )
        controller.run_guest_command.assert_called_once_with(
            ["systemctl status krea2 --no-pager"],
            timeout_seconds=90,
        )

    def test_stopped_vm_fails_without_running_script(self):
        config = command_config()
        command_store = Mock()
        controller = Mock()
        controller.get_power_state.return_value = PowerState(
            "PowerState/deallocated"
        )
        credential_cache = Mock()
        credential_cache.compute_client.return_value = Mock()

        with patch("monitor.VmController", return_value=controller):
            monitor.process_guest_command(
                config["vms"][0],
                config,
                credential_cache,
                command_store,
                pending_command(),
            )

        self.assertEqual(command_store.complete.call_args.kwargs["status"], "failed")
        controller.run_guest_command.assert_not_called()

    def test_operator_observe_rejects_command_without_azure_call(self):
        config = command_config()
        command_store = Mock()
        credential_cache = Mock()

        monitor.process_guest_command(
            config["vms"][0],
            config,
            credential_cache,
            command_store,
            pending_command(),
            {
                "mode": "observe",
                "desired_power": None,
                "generation": 1,
            },
        )

        command_store.mark_dispatching.assert_called_once()
        self.assertEqual(command_store.complete.call_args.kwargs["status"], "failed")
        credential_cache.compute_client.assert_not_called()

    def test_command_expiring_during_power_check_is_not_dispatched(self):
        config = command_config()
        command_store = Mock()
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        credential_cache = Mock()
        credential_cache.compute_client.return_value = Mock()

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor._command_expired", side_effect=[False, True]),
        ):
            monitor.process_guest_command(
                config["vms"][0],
                config,
                credential_cache,
                command_store,
                pending_command(),
            )

        command_store.mark_dispatching.assert_not_called()
        self.assertEqual(command_store.complete.call_args.kwargs["status"], "expired")
        controller.run_guest_command.assert_not_called()

    def test_run_once_routes_pending_command_instead_of_monitor(self):
        config = command_config()
        command = pending_command()
        command_store = Mock()
        command_store.list.return_value = [command]

        with (
            patch("monitor.process_guest_command") as process_guest_command,
            patch("monitor.process_vm") as process_vm,
        ):
            monitor.run_once(
                config,
                Mock(),
                Mock(),
                command_store=command_store,
            )

        process_guest_command.assert_called_once()
        process_vm.assert_not_called()
        command_store.list.assert_called_once_with(
            statuses={"pending", "dispatching"},
            limit=None,
        )

    def test_run_once_routes_command_by_resource_id_after_alias_rename(self):
        config = command_config()
        config["vms"][0]["name"] = "renamed-vm"
        command_store = Mock()
        command_store.list.return_value = [pending_command()]

        with (
            patch("monitor.process_guest_command") as process_guest_command,
            patch("monitor.process_vm") as process_vm,
        ):
            monitor.run_once(
                config,
                Mock(),
                Mock(),
                command_store=command_store,
            )

        process_guest_command.assert_called_once()
        self.assertEqual(
            process_guest_command.call_args.args[0]["name"],
            "renamed-vm",
        )
        process_vm.assert_not_called()

    def test_run_once_fails_closed_for_legacy_pending_command(self):
        config = command_config()
        command = pending_command()
        command["schema_version"] = 1
        command.pop("vm_resource_id")
        command_store = Mock()
        command_store.list.return_value = [command]

        with (
            patch("monitor.process_guest_command") as process_guest_command,
            patch("monitor.process_vm") as process_vm,
        ):
            monitor.run_once(
                config,
                Mock(),
                Mock(),
                command_store=command_store,
            )

        command_store.mark_dispatching.assert_called_once()
        self.assertEqual(
            command_store.complete.call_args.kwargs["status"],
            "failed",
        )
        self.assertIn(
            "target identity",
            command_store.complete.call_args.kwargs["error"],
        )
        process_guest_command.assert_not_called()
        process_vm.assert_called_once()

    def test_run_once_marks_stale_dispatch_as_indeterminate_without_replay(self):
        config = command_config()
        command = pending_command()
        command["status"] = "dispatching"
        command["dispatched_at"] = "2000-01-01T00:01:00Z"
        command_store = Mock()
        command_store.list.return_value = [command]

        with (
            patch("monitor.process_guest_command") as process_guest_command,
            patch("monitor.process_vm") as process_vm,
        ):
            monitor.run_once(
                config,
                Mock(),
                Mock(),
                command_store=command_store,
            )

        self.assertEqual(
            command_store.complete.call_args.kwargs["status"],
            "indeterminate",
        )
        process_guest_command.assert_not_called()
        process_vm.assert_not_called()

    def test_run_once_quarantines_fresh_legacy_dispatch(self):
        config = command_config()
        command = pending_command()
        command["schema_version"] = 1
        command.pop("vm_resource_id")
        command["status"] = "dispatching"
        command["dispatched_at"] = "2999-08-20T00:01:00Z"
        command_store = Mock()
        command_store.list.return_value = [command]

        with (
            patch("monitor.process_guest_command") as process_guest_command,
            patch("monitor.process_vm") as process_vm,
        ):
            monitor.run_once(
                config,
                Mock(),
                Mock(),
                command_store=command_store,
            )

        command_store.complete.assert_not_called()
        process_guest_command.assert_not_called()
        process_vm.assert_not_called()

    def test_builtin_action_uses_its_timeout_for_stale_dispatch(self):
        config = command_config()
        config["guest_actions"] = {}
        config["vms"][0]["allowed_guest_actions"] = ["service-status"]
        command = new_command_record(
            "vm-one",
            "service-status",
            vm_resource_id=VM_RESOURCE_ID,
            service_name="krea2",
            reason="diagnose",
            requested_at="2026-08-20T00:00:00Z",
            requested_by="operator-one",
            expires_at="2026-08-20T02:00:00Z",
        )
        command["status"] = "dispatching"
        command["dispatched_at"] = "2026-08-20T00:00:00Z"

        self.assertTrue(
            monitor._command_dispatch_stale(
                command,
                config,
                monitor.datetime.fromisoformat("2026-08-20T00:03:01+00:00"),
            )
        )

    def test_run_once_skips_vm_while_command_is_still_dispatching(self):
        config = command_config()
        command = pending_command()
        command["status"] = "dispatching"
        command["dispatched_at"] = "2999-08-20T00:01:00Z"
        command_store = Mock()
        command_store.list.return_value = [command]

        with (
            patch("monitor.process_guest_command") as process_guest_command,
            patch("monitor.process_vm") as process_vm,
        ):
            monitor.run_once(
                config,
                Mock(),
                Mock(),
                command_store=command_store,
            )

        command_store.complete.assert_not_called()
        process_guest_command.assert_not_called()
        process_vm.assert_not_called()


class MultiServiceRuntimeTests(unittest.TestCase):
    def multi_config(self):
        config = command_config()
        vm = config["vms"][0]
        vm.pop("work_check")
        vm["services"] = [
            {"name": "service-one", "work_check": {"type": "systemd_only"}},
            {"name": "service-two", "work_check": {"type": "systemd_only"}},
        ]
        return config

    def test_running_vm_checks_all_services(self):
        config = self.multi_config()
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        credential_cache = Mock()
        credential_cache.compute_client.return_value = Mock()
        state = FakeState()

        with (
            patch("monitor.VmController", return_value=controller),
            patch(
                "monitor.check_service_state",
                side_effect=["active", "active"],
            ) as check_service_state,
            patch("monitor.is_krea2_working", return_value=True),
        ):
            monitor.process_vm(
                config["vms"][0],
                config["global"],
                credential_cache,
                config["credentials"],
                state,
            )

        self.assertEqual(
            [call.args[1] for call in check_service_state.call_args_list],
            ["service-one", "service-two"],
        )
        controller.stop.assert_not_called()

    def test_service_recovery_state_is_cleared_independently(self):
        config = self.multi_config()
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        credential_cache = Mock()
        credential_cache.compute_client.return_value = Mock()
        state = FakeState(
            {
                "service_states": {
                    "service-one": {
                        "cloud_recovery_issued": True,
                        "recovery_started_at": 1000,
                    },
                    "service-two": {
                        "cloud_recovery_issued": False,
                        "recovery_started_at": None,
                    },
                }
            }
        )

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state", side_effect=["active", "active"]),
            patch("monitor.is_krea2_working", return_value=True),
        ):
            monitor.process_vm(
                config["vms"][0],
                config["global"],
                credential_cache,
                config["credentials"],
                state,
            )

        service_states = state.data["service_states"]
        self.assertFalse(service_states["service-one"]["cloud_recovery_issued"])
        self.assertFalse(service_states["service-two"]["cloud_recovery_issued"])

    def test_second_failure_locks_vm_and_identifies_service(self):
        config = self.multi_config()
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        controller.stop.return_value = True
        credential_cache = Mock()
        credential_cache.compute_client.return_value = Mock()
        state = FakeState(
            {
                "service_states": {
                    "service-one": {
                        "cloud_recovery_issued": True,
                        "recovery_started_at": 1000,
                    }
                }
            }
        )

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state", return_value="failed"),
        ):
            monitor.process_vm(
                config["vms"][0],
                config["global"],
                credential_cache,
                config["credentials"],
                state,
            )

        self.assertTrue(state.data["recovery_lockout"])
        self.assertIn("service-one", state.data["recovery_lockout_reason"])
        self.assertTrue(
            state.data["service_states"]["service-one"]["recovery_lockout"]
        )
        self.assertTrue(
            any(
                update.get("recovery_lockout")
                and "service_states" in update
                for update in state.updates
            )
        )
        controller.stop.assert_called_once_with(deallocate=True)

    def test_second_failure_retries_when_configured(self):
        config = self.multi_config()
        config["vms"][0]["retry_failed_service"] = True
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        credential_cache = Mock()
        credential_cache.compute_client.return_value = Mock()
        state = FakeState(
            {
                "service_states": {
                    "service-one": {
                        "cloud_recovery_issued": True,
                        "recovery_started_at": 1000,
                    }
                }
            }
        )

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state", return_value="failed"),
            patch("monitor.restart_service", return_value=True) as restart,
        ):
            monitor.process_vm(
                config["vms"][0],
                config["global"],
                credential_cache,
                config["credentials"],
                state,
            )

        self.assertFalse(state.data["recovery_lockout"])
        self.assertTrue(
            state.data["service_states"]["service-one"]["cloud_recovery_issued"]
        )
        restart.assert_called_once()
        controller.stop.assert_not_called()

    def test_legacy_incident_migrates_by_persisted_service_identity(self):
        config = self.multi_config()
        state = FakeState(
            {
                "cloud_recovery_issued": True,
                "recovery_started_at": 1000,
                "recovery_service_name": "service-two",
            }
        )
        vm_state = state.get_vm_state("vm-one")

        updated = monitor._synchronize_recovery_state(
            "vm-one",
            config["vms"][0],
            vm_state,
            state,
            2000,
            config["vms"][0]["services"],
        )

        self.assertIn("service-two", updated["service_states"])
        self.assertTrue(
            updated["service_states"]["service-two"]["cloud_recovery_issued"]
        )
        self.assertFalse(updated["cloud_recovery_issued"])

    def test_legacy_incident_without_identity_fails_closed(self):
        config = self.multi_config()
        state = FakeState(
            {
                "cloud_recovery_issued": True,
                "recovery_started_at": 1000,
            }
        )

        updated = monitor._synchronize_recovery_state(
            "vm-one",
            config["vms"][0],
            state.get_vm_state("vm-one"),
            state,
            2000,
            config["vms"][0]["services"],
        )

        self.assertTrue(updated["recovery_lockout"])
        self.assertIn(
            "cannot be assigned safely",
            updated["recovery_lockout_reason"],
        )

    def test_multi_service_incident_migrates_back_only_to_matching_service(self):
        config = command_config()
        state = FakeState(
            {
                "service_states": {
                    "krea2": {
                        "cloud_recovery_issued": True,
                        "recovery_started_at": 1000,
                    }
                }
            }
        )
        services = monitor.configured_services(
            config["vms"][0], config["global"]
        )

        updated = monitor._synchronize_recovery_state(
            "vm-one",
            config["vms"][0],
            state.get_vm_state("vm-one"),
            state,
            2000,
            services,
        )

        self.assertTrue(updated["cloud_recovery_issued"])
        self.assertEqual(updated["recovery_service_name"], "krea2")
        self.assertEqual(updated["service_states"], {})


if __name__ == "__main__":
    unittest.main()
