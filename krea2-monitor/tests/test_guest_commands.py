from __future__ import annotations

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from azure_client import GuestCommandResult, PowerState, VmController
from blob_command_store import BlobCommandStore
from command_store import (
    CommandStoreConflictError,
    FileCommandStore,
    new_command_record,
)
import monitor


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
        reason="diagnose service",
        requested_at="2026-08-20T00:00:00Z",
        requested_by="operator-one",
        expires_at="2999-08-20T02:00:00Z",
    )


class FileCommandStoreTests(unittest.TestCase):
    def test_command_lifecycle_is_persisted(self):
        with tempfile.TemporaryDirectory() as directory:
            store = FileCommandStore(directory)
            record = store.submit(
                "vm-one",
                "inspect-service",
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
            )

            self.assertEqual(completed["status"], "succeeded")
            self.assertEqual(completed["stdout"], "active")
            self.assertEqual(store.get(record["id"]), completed)

    def test_only_pending_command_can_be_cancelled(self):
        with tempfile.TemporaryDirectory() as directory:
            store = FileCommandStore(directory)
            record = store.submit(
                "vm-one",
                "inspect-service",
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
                reason="diagnose",
                requested_at="2026-08-20T00:00:00Z",
                requested_by="operator",
                expires_at="2026-08-20T01:00:00Z",
            )
            store.submit(
                "vm-two",
                "inspect-service",
                reason="diagnose",
                requested_at="2026-08-20T00:01:00Z",
                requested_by="operator",
                expires_at="2026-08-20T01:00:00Z",
            )

            records = store.list(vm_name="vm-one", statuses={"pending"})

            self.assertEqual([record["id"] for record in records], [expected["id"]])

    def test_prune_removes_only_old_terminal_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            store = FileCommandStore(directory)
            old = store.submit(
                "vm-one",
                "inspect-service",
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
                reason="pending",
                requested_at="2026-08-20T00:00:00Z",
                requested_by="operator",
                expires_at="2026-08-20T01:00:00Z",
            )

            removed = store.prune("2026-08-10T00:00:00Z")

            self.assertEqual(removed, 1)
            self.assertEqual(store.get(pending["id"])["status"], "pending")


class BlobCommandStoreTests(unittest.TestCase):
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


class GuestCommandExecutionTests(unittest.TestCase):
    def test_structured_run_command_extracts_guest_exit_and_streams(self):
        controller = VmController(Mock(), "rg-one", "vm-one")
        marker = "KREA2_GUEST_COMMAND_fixed"
        output = (
            f"{marker}:EXIT:7\n"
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

    def test_run_once_marks_stale_dispatch_as_indeterminate_without_replay(self):
        config = command_config()
        command = pending_command()
        command["status"] = "dispatching"
        command["dispatched_at"] = "2026-08-20T00:01:00Z"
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
        process_vm.assert_called_once()


if __name__ == "__main__":
    unittest.main()
