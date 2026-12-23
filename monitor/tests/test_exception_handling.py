from __future__ import annotations

import copy
import json
import os
import stat
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import hooks
import monitor
import admin_cli
from azure.core.exceptions import AzureError, ResourceModifiedError, ResourceNotFoundError
from azure_client import (
    GuestCommandResult,
    PersistentDeviceCodeCredential,
    PowerState,
    StartResult,
    VmController,
    _format_run_command_output,
    build_credential,
)
from blob_state_store import BlobStateStore
from control_store import BlobControlStore, ControlStoreConflictError
from function_app import (
    load_function_config,
    management_test_notification,
    monitor_timer,
)
from infra import prepare_parameters
from notifications import NotificationError
from service_config import vm_state_key
from state_store import (
    DEFAULT_VM_STATE, STATE_SCHEMA_VERSION, StateStore, StateStoreError, VmStateView,
    cleared_recovery_state, state_document, validate_state_data,
)


def imago_recovery(**incident):
    return {"service_states": {"imago": {**cleared_recovery_state(), **incident}}}


def imago_incident(state):
    return state.data["service_states"]["imago"]


def valid_config():
    return monitor.validate_config({
        "global": {
            "poll_interval_seconds": 60,
            "start_retry_interval_seconds": 900,
            "recovery_timeout_seconds": 900,
        },
        "credentials": {
            "account-one": {
                "auth_type": "device_code",
                "tenant_id": "tenant-one",
            }
        },
        "vms": [
            {
                "name": "vm-one",
                "credential": "account-one",
                "subscription_id": "subscription-one",
                "resource_group": "rg-one",
                "vm_name": "vm-one",
                "job_check": {"type": "always"},
                "services": [{"name": "imago", "work_check": {"type": "systemd_only"}}],
            }
        ],
    })


class ConfigValidationTests(unittest.TestCase):
    def test_accepts_valid_config(self):
        config = valid_config()
        self.assertIs(monitor.validate_config(config), config)

    def test_fills_every_global_default_once(self):
        config = monitor.validate_config({**valid_config(), "global": {}})
        self.assertEqual(config["global"], monitor.GLOBAL_DEFAULTS)
        self.assertIsNot(config["global"], monitor.GLOBAL_DEFAULTS)

    def test_rejects_unknown_global_key(self):
        config = valid_config()
        config["global"]["remote_exec_method"] = "run-command"

        with self.assertRaisesRegex(monitor.ConfigError, "global contains unknown fields: remote_exec_method"):
            monitor.validate_config(config)

    def test_requires_credential_auth_type(self):
        config = valid_config()
        del config["credentials"]["account-one"]["auth_type"]

        with self.assertRaisesRegex(monitor.ConfigError, "auth_type must be one of"):
            monitor.validate_config(config)

    def test_rejects_unknown_credential_reference(self):
        config = valid_config()
        config["vms"][0]["credential"] = "missing"

        with self.assertRaisesRegex(monitor.ConfigError, "unknown credential"):
            monitor.validate_config(config)

    def test_rejects_duplicate_vm_names(self):
        config = valid_config()
        config["vms"].append(dict(config["vms"][0]))

        with self.assertRaisesRegex(monitor.ConfigError, "Duplicate VM name"):
            monitor.validate_config(config)

    def test_rejects_duplicate_azure_vm_targets(self):
        config = valid_config()
        duplicate = dict(config["vms"][0])
        duplicate["name"] = "second-alias"
        duplicate["resource_group"] = "RG-ONE"
        duplicate["vm_name"] = "VM-ONE"
        config["vms"].append(duplicate)

        with self.assertRaisesRegex(monitor.ConfigError, "same Azure VM"):
            monitor.validate_config(config)

    def test_rejects_command_job_check(self):
        config = valid_config()
        config["vms"][0]["job_check"] = {
            "type": "command",
            "command": "check-for-work",
        }

        with self.assertRaisesRegex(monitor.ConfigError, "job_check.type"):
            monitor.validate_config(config)

    def test_rejects_incomplete_hook(self):
        config = valid_config()
        config["vms"][0]["services"][0]["work_check"] = {"type": "log_activity"}

        with self.assertRaisesRegex(
            monitor.ConfigError, "log_activity must be a mapping"
        ):
            monitor.validate_config(config)

    def test_rejects_unsafe_service_name(self):
        config = valid_config()
        config["vms"][0]["services"][0]["name"] = "imago; shutdown now"

        with self.assertRaisesRegex(monitor.ConfigError, "name is invalid"):
            monitor.validate_config(config)

    def test_rejects_invalid_http_hook_url(self):
        config = valid_config()
        config["vms"][0]["job_check"] = {
            "type": "http",
            "http": "https:///missing-host",
        }

        with self.assertRaisesRegex(monitor.ConfigError, "valid HTTP"):
            monitor.validate_config(config)

    def test_accepts_system_assigned_managed_identity(self):
        config = valid_config()
        config["credentials"]["account-one"] = {
            "auth_type": "managed_identity"
        }

        monitor.validate_config(config)

    def test_accepts_user_assigned_managed_identity(self):
        config = valid_config()
        config["credentials"]["account-one"] = {
            "auth_type": "managed_identity",
            "client_id": "managed-identity-client-id",
        }

        monitor.validate_config(config)

    def test_accepts_observation_only_vm(self):
        config = valid_config()
        config["vms"][0]["observe_only"] = True

        self.assertIs(monitor.validate_config(config), config)

    def test_rejects_non_boolean_observation_only_value(self):
        config = valid_config()
        config["vms"][0]["observe_only"] = "true"

        with self.assertRaisesRegex(monitor.ConfigError, "observe_only"):
            monitor.validate_config(config)

    def test_accepts_disabled_service_monitoring(self):
        config = valid_config()
        config["vms"][0]["monitor_service"] = False

        self.assertIs(monitor.validate_config(config), config)

    def test_rejects_non_boolean_monitor_service_value(self):
        config = valid_config()
        config["vms"][0]["monitor_service"] = "false"

        with self.assertRaisesRegex(monitor.ConfigError, "monitor_service"):
            monitor.validate_config(config)

    def test_rejects_invalid_recovery_timeout(self):
        config = valid_config()
        config["global"]["recovery_timeout_seconds"] = 0

        with self.assertRaisesRegex(monitor.ConfigError, "recovery_timeout_seconds"):
            monitor.validate_config(config)

    def test_rejects_fractional_integer_setting(self):
        config = valid_config()
        config["global"]["poll_interval_seconds"] = 1.5

        with self.assertRaisesRegex(
            monitor.ConfigError,
            "poll_interval_seconds must be a positive integer",
        ):
            monitor.validate_config(config)

    def test_rejects_unknown_hook_fields(self):
        config = valid_config()
        config["vms"][0]["job_check"] = {
            "type": "always",
            "http": "https://queue.example.test/pending",
        }

        with self.assertRaisesRegex(monitor.ConfigError, "unknown fields: http"):
            monitor.validate_config(config)

    def test_rejects_unknown_log_activity_fields(self):
        config = valid_config()
        config["vms"][0]["services"][0]["work_check"] = {
            "type": "log_activity",
            "log_activity": {
                "path": "/var/log/imago.log",
                "max_idle_second": 60,
            },
        }

        with self.assertRaisesRegex(
            monitor.ConfigError,
            "unknown fields: max_idle_second",
        ):
            monitor.validate_config(config)

    def test_rejects_non_string_certificate_password(self):
        config = valid_config()
        config["credentials"]["account-one"] = {
            "auth_type": "certificate",
            "tenant_id": "tenant-one",
            "client_id": "client-one",
            "certificate_path": "/run/secrets/client.pem",
            "certificate_password": 1234,
        }

        with self.assertRaisesRegex(
            monitor.ConfigError,
            "certificate_password must be a non-empty string",
        ):
            monitor.validate_config(config)

    def test_rejects_non_string_device_code_client_id(self):
        config = valid_config()
        config["credentials"]["account-one"]["client_id"] = 1234

        with self.assertRaisesRegex(
            monitor.ConfigError,
            "client_id must be a non-empty string",
        ):
            monitor.validate_config(config)

    def test_rejects_invalid_start_retry_interval(self):
        config = valid_config()
        config["global"]["start_retry_interval_seconds"] = 0

        with self.assertRaisesRegex(
            monitor.ConfigError, "start_retry_interval_seconds"
        ):
            monitor.validate_config(config)

    def test_rejects_start_retry_max_below_initial_interval(self):
        config = valid_config()
        config["global"]["start_retry_interval_seconds"] = 900
        config["global"]["start_retry_max_interval_seconds"] = 899

        with self.assertRaisesRegex(
            monitor.ConfigError, "start_retry_max_interval_seconds"
        ):
            monitor.validate_config(config)

    def test_rejects_empty_recovery_reset_token(self):
        config = valid_config()
        config["vms"][0]["recovery_reset_token"] = "  "

        with self.assertRaisesRegex(monitor.ConfigError, "recovery_reset_token"):
            monitor.validate_config(config)

    def test_load_config_wraps_invalid_yaml(self):
        with tempfile.NamedTemporaryFile("w", delete=False) as config_file:
            config_file.write("global: [")
            config_path = config_file.name
        self.addCleanup(os.unlink, config_path)

        with self.assertRaisesRegex(monitor.ConfigError, "Invalid YAML"):
            monitor.load_config(config_path)


class AuthenticationCommandTests(unittest.TestCase):
    def test_authenticates_named_device_credential_without_monitor_state(self):
        credential = Mock()
        config = valid_config()
        argv = [
            "monitor.py",
            "--config",
            "/tmp/config.yaml",
            "--authenticate",
            "account-one",
        ]

        with (
            patch("sys.argv", argv),
            patch("monitor.load_config", return_value=config),
            patch("monitor.setup_logging"),
            patch("monitor.build_credential", return_value=credential),
            patch("monitor.StateStore") as state_store,
            patch("builtins.print"),
        ):
            result = monitor.main()

        self.assertEqual(result, 0)
        credential.authenticate.assert_called_once_with(
            scopes=("https://management.azure.com/.default",)
        )
        credential.close.assert_called_once_with()
        state_store.assert_not_called()

    def test_rejects_unknown_authentication_credential(self):
        with self.assertRaisesRegex(monitor.ConfigError, "Unknown credential"):
            monitor.authenticate_device_code_credential(valid_config(), "missing")

    def test_rejects_non_device_authentication_credential(self):
        config = valid_config()
        config["credentials"]["account-one"] = {
            "auth_type": "managed_identity",
        }

        with self.assertRaisesRegex(monitor.ConfigError, "does not use device_code"):
            monitor.authenticate_device_code_credential(config, "account-one")


class StateStoreTests(unittest.TestCase):
    def test_rejects_corrupt_state_instead_of_resetting_it(self):
        with tempfile.NamedTemporaryFile("w", delete=False) as state_file:
            state_file.write("{not-json")
            state_path = state_file.name
        self.addCleanup(os.unlink, state_path)

        with self.assertRaisesRegex(StateStoreError, "Cannot load state file"):
            StateStore(state_path)

    def write_state(self, document):
        with tempfile.NamedTemporaryFile("w", delete=False) as state_file:
            json.dump(document, state_file)
            state_path = state_file.name
        self.addCleanup(os.unlink, state_path)
        return state_path

    def test_rejects_non_mapping_vm_state(self):
        state_path = self.write_state(state_document({"vm-one": "invalid"}))

        with self.assertRaisesRegex(StateStoreError, "invalid VM state entry"):
            StateStore(state_path)

    def test_rejects_string_boolean_state(self):
        state_path = self.write_state(state_document(
            {"vm-one": {**DEFAULT_VM_STATE, "permanently_disabled": "false"}}
        ))

        with self.assertRaisesRegex(
            StateStoreError,
            r"permanently_disabled must be boolean",
        ):
            StateStore(state_path)

    def test_upgrades_an_unversioned_state_file_once_keeping_latches(self):
        # One release only, with state_upgrade.
        state_path = self.write_state({"vm-one": {"recovery_lockout": True}})

        StateStore(state_path)

        with open(state_path, encoding="utf-8") as fh:
            written = json.load(fh)
        self.assertEqual(written["schema_version"], 1)
        self.assertEqual(set(written["vms"]["vm-one"]), set(DEFAULT_VM_STATE))
        self.assertTrue(written["vms"]["vm-one"]["recovery_lockout"])
        self.assertTrue(StateStore(state_path).get_vm_state("vm-one")["recovery_lockout"])

    def test_rejects_other_schema_versions_and_extra_top_level_keys(self):
        for document in (
            {"schema_version": 2, "vms": {}},
            {"schema_version": "1", "vms": {}},
            {"schema_version": 1, "vms": {}, "extra": {}},
            {"schema_version": 1},
        ):
            with self.subTest(document=document):
                with self.assertRaises(StateStoreError):
                    StateStore(self.write_state(document))

    def test_rejects_incomplete_or_unknown_vm_fields(self):
        incomplete = dict(DEFAULT_VM_STATE)
        del incomplete["control_mode_applied"]
        with self.assertRaisesRegex(StateStoreError, "missing control_mode_applied"):
            StateStore(self.write_state(state_document({"vm-one": incomplete})))
        with self.assertRaisesRegex(StateStoreError, "unknown fields retired"):
            StateStore(self.write_state(state_document(
                {"vm-one": {**DEFAULT_VM_STATE, "retired": True}}
            )))

    def test_rejects_incomplete_service_state(self):
        vm_state = {
            **DEFAULT_VM_STATE,
            "service_states": {"imago": {"cloud_recovery_issued": True}},
        }

        with self.assertRaisesRegex(
            StateStoreError,
            "service 'imago' is missing recovery_lockout, "
            "recovery_lockout_reason, recovery_started_at",
        ):
            StateStore(self.write_state(state_document({"vm-one": vm_state})))

    def test_new_vm_starts_from_default_state_and_saves_complete_record(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = os.path.join(directory, "state.json")
            store = StateStore(state_path)

            self.assertEqual(store.get_vm_state("vm-one"), DEFAULT_VM_STATE)
            self.assertFalse(os.path.exists(state_path))
            store.update_vm_state("vm-one", recovery_lockout=True)

            with open(state_path, encoding="utf-8") as handle:
                saved = json.load(handle)

        self.assertEqual(saved, state_document(
            {"vm-one": {**DEFAULT_VM_STATE, "recovery_lockout": True}}
        ))
        self.assertEqual(saved["schema_version"], STATE_SCHEMA_VERSION)

    def test_rejects_unknown_field_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = os.path.join(directory, "state.json")
            store = StateStore(state_path)

            with self.assertRaisesRegex(StateStoreError, "unknown fields retired"):
                store.update_vm_state("vm-one", retired=True)

            self.assertFalse(os.path.exists(state_path))

    def test_rejects_invalid_state_updates_before_persisting(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = os.path.join(directory, "state.json")
            store = StateStore(state_path)

            with self.assertRaisesRegex(
                StateStoreError,
                r"permanently_disabled must be boolean",
            ):
                store.update_vm_state(
                    "vm-one",
                    permanently_disabled="false",
                )

            self.assertFalse(os.path.exists(state_path))

    def test_separate_store_instances_merge_under_the_file_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = os.path.join(directory, "state.json")
            monitor_store = StateStore(state_path)
            admin_store = StateStore(state_path)

            monitor_store.update_vm_state(
                "vm-one",
                recovery_lockout=True,
            )
            admin_store.update_vm_state(
                "vm-one",
                permanently_disabled=True,
            )

            vm_state = StateStore(state_path).get_vm_state("vm-one")

        self.assertTrue(vm_state["recovery_lockout"])
        self.assertTrue(vm_state["permanently_disabled"])

    def test_vm_state_key_ignores_display_name(self):
        config = valid_config()
        renamed = {**config["vms"][0], "name": "renamed-vm"}

        self.assertEqual(vm_state_key(renamed), vm_state_key(config["vms"][0]))

    def test_recovery_reservation_is_atomic_across_file_store_instances(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = os.path.join(directory, "state.json")
            first = StateStore(state_path)
            second = StateStore(state_path)
            first_state = first.get_vm_state("vm-one")
            second_state = second.get_vm_state("vm-one")

            self.assertTrue(
                monitor._reserve_service_recovery(
                    VmStateView(first, "vm-one"),
                    first_state,
                    "imago",
                    1000,
                )
            )
            self.assertFalse(
                monitor._reserve_service_recovery(
                    VmStateView(second, "vm-one"),
                    second_state,
                    "imago",
                    1000,
                )
            )

    def test_root_save_preserves_existing_state_owner_and_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = os.path.join(directory, "state.json")
            store = StateStore(state_path)
            store.update_vm_state("vm-one", recovery_lockout=True)
            os.chmod(state_path, 0o640)
            owner = os.stat(state_path)

            with (
                patch("state_store._running_as_root", return_value=True),
                patch("state_store.os.fchown") as fchown,
                patch("state_store.os.fchmod") as fchmod,
            ):
                store.update_vm_state("vm-one", recovery_lockout=False)

        self.assertEqual(fchown.call_count, 2)
        self.assertTrue(
            all(
                call.args[1:] == (owner.st_uid, owner.st_gid)
                for call in fchown.call_args_list
            )
        )
        fchmod.assert_called_once()
        self.assertEqual(fchmod.call_args.args[1], 0o640)

    def test_root_lock_rejects_symlink_without_changing_target_owner(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = os.path.join(directory, "state.json")
            target = os.path.join(directory, "target")
            with open(target, "w", encoding="utf-8") as handle:
                handle.write("protected")
            os.symlink(target, f"{state_path}.lock")
            store = StateStore(state_path)

            with (
                patch("state_store._running_as_root", return_value=True),
                patch("state_store.os.fchown") as fchown,
            ):
                with self.assertRaisesRegex(
                    StateStoreError,
                    "Cannot lock state file",
                ):
                    store.update_vm_state("vm-one", recovery_lockout=True)
            fchown.assert_not_called()

    def test_save_preserves_existing_state_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = os.path.join(directory, "state.json")
            store = StateStore(state_path)
            store.update_vm_state("vm-one", recovery_lockout=True)
            os.chmod(state_path, 0o640)

            store.update_vm_state("vm-one", recovery_lockout=False)

            self.assertEqual(stat.S_IMODE(os.stat(state_path).st_mode), 0o640)

    def test_wraps_atomic_save_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(os.path.join(directory, "state.json"))
            with patch("state_store.os.replace", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(StateStoreError, "Cannot save state"):
                    store.update_vm_state("vm-one", start_retry_attempts=1)


class AdminCliTests(unittest.TestCase):
    def test_unlock_recovery_clears_incident_and_lockout(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = os.path.join(directory, "state.json")
            store = StateStore(state_path)
            store.update_vm_state(
                vm_state_key(valid_config()["vms"][0]),
                service_states=imago_recovery(
                    cloud_recovery_issued=True,
                    recovery_started_at=1000,
                    recovery_lockout=True,
                    recovery_lockout_reason="failed twice",
                )["service_states"],
                recovery_lockout=True,
                recovery_lockout_reason="failed twice",
            )
            argv = [
                "admin_cli.py",
                "--state-file",
                state_path,
                "unlock-recovery",
                "vm-one",
            ]

            with (
                patch("sys.argv", argv),
                patch("admin_cli.load_config", return_value=valid_config()),
            ):
                self.assertEqual(admin_cli.main(), 0)

            vm_state = StateStore(state_path).get_vm_state(
                vm_state_key(valid_config()["vms"][0])
            )

        self.assertEqual(vm_state["service_states"], {})
        self.assertFalse(vm_state["recovery_lockout"])

    def test_enable_clears_idle_disable_and_recovery_lockout(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = os.path.join(directory, "state.json")
            store = StateStore(state_path)
            store.update_vm_state(
                "vm-one",
                permanently_disabled=True,
                disabled_reason="idle",
                recovery_lockout=True,
                recovery_lockout_reason="failed twice",
            )
            argv = [
                "admin_cli.py",
                "--state-file",
                state_path,
                "enable",
                "vm-one",
            ]

            with (
                patch("sys.argv", argv),
                patch("admin_cli.load_config", return_value=valid_config()),
            ):
                self.assertEqual(admin_cli.main(), 0)

            vm_state = StateStore(state_path).get_vm_state(
                vm_state_key(valid_config()["vms"][0])
            )

        self.assertFalse(vm_state["permanently_disabled"])
        self.assertFalse(vm_state["recovery_lockout"])


class BlobStateStoreTests(unittest.TestCase):
    def test_creates_missing_state_blob(self):
        blob_client = Mock()
        blob_client.download_blob.side_effect = ResourceNotFoundError("missing")
        blob_client.upload_blob.return_value = {"etag": '"new-etag"'}

        with patch("blob_state_store.BlobClient", return_value=blob_client):
            store = BlobStateStore(
                "https://state.blob.core.windows.net",
                "monitor-state",
                "state.json",
                Mock(),
            )
            store.update_vm_state("vm-one", start_retry_attempts=1)

        upload_call = blob_client.upload_blob.call_args
        self.assertFalse(upload_call.kwargs["overwrite"])
        self.assertIn(b'"start_retry_attempts": 1', upload_call.args[0])

    def test_updates_existing_blob_with_etag(self):
        downloader = Mock()
        downloader.readall.return_value = json.dumps(state_document(
            {"vm-one": {**DEFAULT_VM_STATE, "start_retry_attempts": 1}}
        )).encode()
        downloader.properties = SimpleNamespace(etag='"old-etag"')
        blob_client = Mock()
        blob_client.download_blob.return_value = downloader
        blob_client.upload_blob.return_value = {"etag": '"new-etag"'}

        with patch("blob_state_store.BlobClient", return_value=blob_client):
            store = BlobStateStore(
                "https://state.blob.core.windows.net",
                "monitor-state",
                "state.json",
                Mock(),
            )
            store.update_vm_state("vm-one", start_retry_attempts=2)

        upload_call = blob_client.upload_blob.call_args
        self.assertTrue(upload_call.kwargs["overwrite"])
        self.assertEqual(upload_call.kwargs["etag"], '"old-etag"')
        self.assertEqual(json.loads(upload_call.args[0]), state_document(
            {"vm-one": {**DEFAULT_VM_STATE, "start_retry_attempts": 2}}
        ))

    def test_upgrades_an_unversioned_blob_once_keeping_latches(self):
        # One release only, with state_upgrade.
        downloader = Mock()
        downloader.readall.return_value = json.dumps({
            "vm-one": {"permanently_disabled": True, "service_states": {
                "imago": {"cloud_recovery_issued": True},
            }},
        }).encode()
        downloader.properties = SimpleNamespace(etag='"old-etag"')
        blob_client = Mock()
        blob_client.download_blob.return_value = downloader
        blob_client.upload_blob.return_value = {"etag": '"new-etag"'}

        with patch("blob_state_store.BlobClient", return_value=blob_client):
            store = BlobStateStore(
                "https://state.blob.core.windows.net", "monitor-state", "state.json", Mock(),
            )

        payload, kwargs = blob_client.upload_blob.call_args
        written = json.loads(payload[0])
        self.assertEqual(written["schema_version"], 1)
        vm = written["vms"]["vm-one"]
        self.assertEqual(set(vm), set(DEFAULT_VM_STATE))
        self.assertTrue(vm["permanently_disabled"])
        self.assertTrue(vm["service_states"]["imago"]["cloud_recovery_issued"])
        self.assertEqual(kwargs["etag"], '"old-etag"')
        self.assertTrue(store.get_vm_state("vm-one")["permanently_disabled"])

    def test_rejects_concurrent_blob_update(self):
        downloader = Mock()
        downloader.readall.return_value = b'{"schema_version": 1, "vms": {}}'
        downloader.properties = SimpleNamespace(etag='"old-etag"')
        blob_client = Mock()
        blob_client.download_blob.return_value = downloader
        blob_client.upload_blob.side_effect = ResourceModifiedError("changed")

        with patch("blob_state_store.BlobClient", return_value=blob_client):
            store = BlobStateStore(
                "https://state.blob.core.windows.net",
                "monitor-state",
                "state.json",
                Mock(),
            )
            with self.assertRaisesRegex(StateStoreError, "changed concurrently"):
                store.update_vm_state("vm-one", start_retry_attempts=1)


class BlobConcurrencyTests(unittest.TestCase):
    def test_upload_etag_cannot_adopt_a_concurrent_writers_revision(self):
        for store_type, error_type in (
            (BlobStateStore, StateStoreError),
            (BlobControlStore, ControlStoreConflictError),
        ):
            for initially_exists in (False, True):
                with self.subTest(
                    store=store_type.__name__, initially_exists=initially_exists,
                ):
                    self.check_interleaved_writes(
                        store_type, error_type, initially_exists,
                    )

    def check_interleaved_writes(self, store_type, error_type, initially_exists):
        payload = b'{"schema_version": 1, "vms": {}}' if initially_exists else None
        revision = 1 if initially_exists else 0
        interleave = True
        blob = Mock()

        def download():
            if payload is None:
                raise ResourceNotFoundError("missing")
            downloader = Mock()
            downloader.readall.return_value = payload
            downloader.properties = SimpleNamespace(etag=str(revision))
            return downloader

        def make_store():
            return store_type(
                "https://state.blob.core.windows.net", "monitor-state",
                "record.json", Mock(),
            )

        def write(store, name):
            if store_type is BlobStateStore:
                store.update_vm_state(name, recovery_lockout=True)
            else:
                store.set_vm_control(
                    name, mode="suspended", desired_power="deallocated",
                    reason="maintenance", requested_at="2026-08-19T10:00:00Z",
                    requested_by="operator-one",
                )

        def upload(data, **kwargs):
            nonlocal payload, revision, interleave
            if payload is not None and kwargs.get("etag") != str(revision):
                raise ResourceModifiedError("changed")
            payload = data
            revision += 1
            uploaded_etag = str(revision)
            if interleave:
                interleave = False
                write(make_store(), "concurrent-vm")
            return {"etag": uploaded_etag}

        blob.download_blob.side_effect = download
        blob.upload_blob.side_effect = upload
        blob.get_blob_properties.side_effect = lambda: SimpleNamespace(
            etag=str(revision),
        )
        with patch(f"{store_type.__module__}.BlobClient", return_value=blob):
            original = make_store()
            write(original, "original-vm")
            with self.assertRaisesRegex(error_type, "changed concurrently"):
                write(original, "stale-vm")
            self.assertEqual(original._etag, str(2 if initially_exists else 1))
            fresh = make_store()
            if store_type is BlobStateStore:
                self.assertTrue(
                    fresh.get_vm_state("concurrent-vm")["recovery_lockout"],
                )
            else:
                self.assertEqual(
                    fresh.get_vm_control("concurrent-vm")["mode"], "suspended",
                )
        saved = json.loads(payload)
        self.assertEqual(set(saved["vms"]), {"original-vm", "concurrent-vm"})
        blob.get_blob_properties.assert_not_called()


class AzureClientTests(unittest.TestCase):
    def test_device_code_prompt_is_flushed_immediately(self):
        with patch("builtins.print") as print_message:
            PersistentDeviceCodeCredential._show_device_code(
                "https://microsoft.com/devicelogin",
                "ABCD-EFGH",
                Mock(),
            )

        print_message.assert_called_once_with(
            "Open https://microsoft.com/devicelogin and enter code "
            "ABCD-EFGH to sign in.",
            flush=True,
        )

    def test_builds_system_assigned_managed_identity_credential(self):
        with patch("azure_client.ManagedIdentityCredential") as credential_type:
            credential = build_credential(
                "managed", {"auth_type": "managed_identity"}
            )

        self.assertIs(credential, credential_type.return_value)
        credential_type.assert_called_once_with()

    def test_builds_user_assigned_managed_identity_credential(self):
        with patch("azure_client.ManagedIdentityCredential") as credential_type:
            credential = build_credential(
                "managed",
                {
                    "auth_type": "managed_identity",
                    "client_id": "managed-client-id",
                },
            )

        self.assertIs(credential, credential_type.return_value)
        credential_type.assert_called_once_with(client_id="managed-client-id")

    def test_device_credential_serializes_token_access(self):
        active = 0
        peak_active = 0
        lock = threading.Lock()

        def get_token(*_args, **_kwargs):
            nonlocal active, peak_active
            with lock:
                active += 1
                peak_active = max(peak_active, active)
            time.sleep(0.05)
            with lock:
                active -= 1
            return Mock()

        with (
            patch(
                "azure_client.PersistentDeviceCodeCredential._load_record",
                return_value=Mock(),
            ),
            patch("azure_client.DeviceCodeCredential") as credential_type,
        ):
            credential_type.return_value.get_token.side_effect = get_token
            credential = build_credential(
                "device",
                {"auth_type": "device_code", "tenant_id": "tenant-one"},
            )
            threads = [
                threading.Thread(
                    target=credential.get_token,
                    args=("https://management.azure.com/.default",),
                )
                for _ in range(2)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

        self.assertEqual(peak_active, 1)

    def test_device_credential_authenticate_replaces_saved_record(self):
        initial_record = Mock()
        refreshed_record = Mock()

        with (
            patch(
                "azure_client.PersistentDeviceCodeCredential._load_record",
                return_value=initial_record,
            ),
            patch(
                "azure_client.PersistentDeviceCodeCredential._persist_record"
            ) as persist_record,
            patch("azure_client.DeviceCodeCredential") as credential_type,
        ):
            initial_credential = credential_type.return_value
            initial_credential.authenticate.return_value = refreshed_record
            credential = build_credential(
                "device",
                {"auth_type": "device_code", "tenant_id": "tenant-one"},
            )
            result = credential.authenticate(
                scopes=("https://management.azure.com/.default",)
            )

        self.assertIs(result, refreshed_record)
        initial_credential.authenticate.assert_called_once_with(
            scopes=("https://management.azure.com/.default",)
        )
        persist_record.assert_called_once_with()
        initial_credential.close.assert_called_once_with()
        self.assertIs(credential._record, refreshed_record)
        self.assertEqual(credential_type.call_count, 2)

    def test_formats_run_command_stream_wrappers(self):
        output = _format_run_command_output(
            ["Enable succeeded:\n[stdout]\nactive\n\n[stderr]\nwarning\n"]
        )

        self.assertEqual(output, "active\nwarning")

    def test_run_command_uses_typed_request_and_clean_output(self):
        result = SimpleNamespace(
            value=[
                SimpleNamespace(
                    message="Enable succeeded:\n[stdout]\ninactive\n\n[stderr]\n"
                )
            ]
        )
        poller = Mock()
        poller.result.return_value = result
        operations = Mock()
        operations.begin_run_command.return_value = poller
        client = SimpleNamespace(virtual_machines=operations)

        ok, output = VmController(client, "rg-one", "vm-one").run_command(
            ["systemctl is-active imago || true"]
        )

        self.assertTrue(ok)
        self.assertEqual(output, "inactive")
        request = operations.begin_run_command.call_args.args[2]
        self.assertEqual(request.command_id, "RunShellScript")

    def test_run_command_timeout_is_reported_as_failure(self):
        poller = Mock()
        poller.result.side_effect = TimeoutError("timed out")
        operations = Mock()
        operations.begin_run_command.return_value = poller
        client = SimpleNamespace(virtual_machines=operations)

        ok, output = VmController(client, "rg-one", "vm-one").run_command(
            ["true"]
        )

        self.assertFalse(ok)
        self.assertIn("timed out", output)

    def test_run_command_conflict_is_retried(self):
        result = SimpleNamespace(value=[])
        poller = Mock()
        poller.result.return_value = result
        operations = Mock()
        operations.begin_run_command.side_effect = [
            AzureError("(Conflict) Run command extension execution is in progress"),
            poller,
        ]
        client = SimpleNamespace(virtual_machines=operations)

        with patch("azure_client.time.sleep") as sleep:
            ok, output = VmController(client, "rg-one", "vm-one").run_command(
                ["true"]
            )

        self.assertTrue(ok)
        self.assertEqual(output, "")
        self.assertEqual(operations.begin_run_command.call_count, 2)
        sleep.assert_called_once_with(10)

    def test_spot_capacity_start_failure_is_retryable(self):
        error = AzureError(
            "ResourceOperationFailure: OverconstrainedAllocationRequest"
        )
        error.error = SimpleNamespace(
            code="ResourceOperationFailure",
            details=[SimpleNamespace(code="OverconstrainedAllocationRequest")],
        )
        poller = Mock()
        poller.result.side_effect = error
        operations = Mock()
        operations.begin_start.return_value = poller
        client = SimpleNamespace(virtual_machines=operations)

        outcome = VmController(client, "rg-one", "vm-one").start()

        self.assertFalse(outcome)
        self.assertTrue(outcome.retryable)
        self.assertEqual(outcome.error_code, "OverconstrainedAllocationRequest")
        poller.result.assert_called_once_with(timeout=900)

    def test_authorization_start_failure_is_not_retryable(self):
        error = AzureError("AuthorizationFailed")
        error.error = SimpleNamespace(code="AuthorizationFailed", details=[])
        poller = Mock()
        poller.result.side_effect = error
        operations = Mock()
        operations.begin_start.return_value = poller
        client = SimpleNamespace(virtual_machines=operations)

        outcome = VmController(client, "rg-one", "vm-one").start()

        self.assertFalse(outcome)
        self.assertFalse(outcome.retryable)
        self.assertEqual(outcome.error_code, "AuthorizationFailed")
        poller.result.assert_called_once_with(timeout=900)

    def test_stop_has_a_bounded_wait(self):
        poller = Mock()
        poller.result.side_effect = TimeoutError("timed out")
        operations = Mock()
        operations.begin_deallocate.return_value = poller
        client = SimpleNamespace(virtual_machines=operations)

        stopped = VmController(client, "rg-one", "vm-one").stop()

        self.assertFalse(stopped)
        poller.result.assert_called_once_with(timeout=900)


class HookFailureTests(unittest.TestCase):
    def test_unknown_job_hook_fails_closed(self):
        self.assertFalse(
            hooks.has_pending_job({"type": "not-a-real-hook"})
        )

    def test_failed_work_command_is_indeterminate(self):
        vm_controller = Mock()
        vm_controller.run_guest_command.return_value = GuestCommandResult(
            confirmed=False,
            error="Azure unavailable",
        )

        result = hooks.is_imago_working(
            vm_controller,
            {"type": "command", "command": "check-work"},
            "active",
        )

        self.assertIsNone(result)

    def test_nonzero_work_command_is_not_working(self):
        vm_controller = Mock()
        vm_controller.run_guest_command.return_value = GuestCommandResult(
            confirmed=True,
            exit_code=1,
            stderr="not healthy",
        )

        result = hooks.is_imago_working(
            vm_controller,
            {"type": "command", "command": "check-work"},
            "active",
        )

        self.assertFalse(result)

    def test_unavailable_log_activity_is_indeterminate(self):
        vm_controller = Mock()
        vm_controller.run_command.return_value = (False, "timeout")

        result = hooks.is_imago_working(
            vm_controller,
            {
                "type": "log_activity",
                "log_activity": {
                    "path": "/var/log/imago worker.log",
                    "max_idle_seconds": 60,
                },
            },
            "active",
        )

        self.assertIsNone(result)
        script = vm_controller.run_command.call_args.args[0][0]
        self.assertIn("'/var/log/imago worker.log'", script)

    def test_log_activity_ignores_stderr_after_numeric_output(self):
        vm_controller = Mock()
        vm_controller.run_command.return_value = (True, "12\nwarning from shell")

        result = hooks.is_imago_working(
            vm_controller,
            {
                "type": "log_activity",
                "log_activity": {
                    "path": "/var/log/imago.log",
                    "max_idle_seconds": 60,
                },
            },
            "active",
        )

        self.assertTrue(result)


class FakeState:
    """One VM's state, held to the stored record contract."""

    def __init__(self, initial=None):
        self.data = {**copy.deepcopy(DEFAULT_VM_STATE), **(initial or {})}
        self.validate(self.data)
        self.updates = []

    @staticmethod
    def validate(data):
        validate_state_data(state_document({"vm": data}), "Fake state")

    def get_vm_state(self, _name):
        return copy.deepcopy(self.data)

    def update_vm_state(self, _name, **kwargs):
        self.validate({**self.data, **kwargs})
        self.data.update(kwargs)
        self.updates.append(kwargs)

    def mutate_vm_state(self, _name, mutator):
        candidate = copy.deepcopy(self.data)
        changed = mutator(candidate)
        if changed:
            self.validate(candidate)
            self.data = candidate
            self.updates.append(candidate)
        return changed


class RuntimeSafetyTests(unittest.TestCase):
    def setUp(self):
        self.vm_config = valid_config()["vms"][0]
        self.global_config = valid_config()["global"]
        self.credentials = valid_config()["credentials"]
        self.credential_cache = Mock()
        self.credential_cache.compute_client.return_value = Mock()

    def test_indeterminate_work_check_does_not_stop_vm(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        state = FakeState()

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state", return_value="active"),
            patch("monitor.is_imago_working", return_value=None),
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        controller.stop.assert_not_called()
        self.assertFalse(state.data["permanently_disabled"])

    def test_idle_lockout_is_durable_before_vm_deallocation(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        state = FakeState()

        def assert_disabled_before_stop(*, deallocate):
            self.assertTrue(deallocate)
            self.assertTrue(state.data["permanently_disabled"])
            self.assertEqual(
                state.data["disabled_reason"],
                "imago active but not performing work",
            )
            return True

        controller.stop.side_effect = assert_disabled_before_stop
        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state", return_value="active"),
            patch("monitor.is_imago_working", return_value=False),
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        self.assertTrue(state.data["stopped_by_monitor"])
        self.assertEqual(
            state.data["last_power_state"],
            "PowerState/deallocated",
        )

    def test_running_permanently_disabled_vm_retries_deallocation(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        controller.stop.return_value = True
        state = FakeState(
            {
                "permanently_disabled": True,
                "disabled_reason": "imago active but not performing work",
            }
        )

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state") as check_service_state,
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        controller.stop.assert_called_once_with(deallocate=True)
        check_service_state.assert_not_called()
        self.assertTrue(state.data["stopped_by_monitor"])

    def test_observation_only_starts_stopped_vm_with_pending_work(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState(
            "PowerState/deallocated"
        )
        controller.start.return_value = True
        state = FakeState()
        vm_config = dict(self.vm_config, observe_only=True)

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.has_pending_job", return_value=True) as has_pending_job,
        ):
            monitor.process_vm(
                vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        has_pending_job.assert_called_once_with(vm_config["job_check"])
        controller.start.assert_called_once_with()
        controller.stop.assert_not_called()
        self.assertEqual(state.data["last_power_state"], "PowerState/running")

    def test_service_monitoring_disabled_skips_service_check(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        state = FakeState()
        vm_config = dict(self.vm_config, monitor_service=False)

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state") as check_service_state,
        ):
            monitor.process_vm(
                vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        check_service_state.assert_not_called()
        controller.run_command.assert_not_called()
        controller.stop.assert_not_called()

    def test_service_monitoring_disabled_clears_lockout_and_starts_vm(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState(
            "PowerState/deallocated"
        )
        controller.start.return_value = True
        state = FakeState()
        state.data.update(
            {
                "recovery_lockout": True,
                "recovery_lockout_reason": "service failed twice",
                "permanently_disabled": True,
                "disabled_reason": "service idle",
            }
        )
        vm_config = dict(self.vm_config, monitor_service=False)

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.has_pending_job", return_value=True),
        ):
            monitor.process_vm(
                vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        controller.start.assert_called_once_with()
        self.assertFalse(state.data["recovery_lockout"])
        self.assertFalse(state.data["permanently_disabled"])

    def test_retryable_start_failure_is_persisted(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState(
            "PowerState/deallocated"
        )
        controller.start.return_value = StartResult(
            succeeded=False,
            retryable=True,
            error_code="OverconstrainedAllocationRequest",
            error_message="Spot capacity unavailable",
        )
        state = FakeState()

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.has_pending_job", return_value=True),
            patch("monitor.time.time", return_value=1000),
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        self.assertTrue(state.data["start_retry_pending"])
        self.assertEqual(state.data["start_retry_attempts"], 1)
        self.assertEqual(
            state.data["start_retry_error_code"],
            "OverconstrainedAllocationRequest",
        )

    def test_start_intent_save_failure_prevents_start(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState(
            "PowerState/deallocated"
        )
        state = FakeState()

        def fail_start_intent(_name, **kwargs):
            if kwargs.get("start_retry_pending"):
                raise StateStoreError("cannot persist start intent")

        state.update_vm_state = Mock(side_effect=fail_start_intent)

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.has_pending_job", return_value=True),
        ):
            with self.assertRaisesRegex(StateStoreError, "start intent"):
                monitor.process_vm(
                    self.vm_config,
                    self.global_config,
                    self.credential_cache,
                    self.credentials,
                    state,
                )

        controller.start.assert_not_called()

    def test_unknown_power_state_retries_pending_capacity_failure(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/unknown")
        controller.start.return_value = StartResult(succeeded=True)
        state = FakeState(
            {
                "start_retry_pending": True,
                "start_retry_attempts": 1,
                "start_retry_last_attempt_at": 1000,
                "start_retry_error_code": "OverconstrainedAllocationRequest",
            }
        )

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.has_pending_job", return_value=True),
            patch("monitor.time.time", return_value=1900),
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        controller.start.assert_called_once_with()
        self.assertFalse(state.data["start_retry_pending"])
        self.assertEqual(state.data["last_power_state"], "PowerState/running")

    def test_unknown_power_state_waits_until_start_retry_is_due(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/unknown")
        state = FakeState(
            {
                "start_retry_pending": True,
                "start_retry_attempts": 1,
                "start_retry_last_attempt_at": 1000,
                "start_retry_error_code": "OverconstrainedAllocationRequest",
            }
        )

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.has_pending_job") as has_pending_job,
            patch("monitor.time.time", return_value=1898),
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        has_pending_job.assert_not_called()
        controller.start.assert_not_called()
        self.assertTrue(state.data["start_retry_pending"])

    def test_start_retry_defaults_to_fifteen_minutes(self):
        global_config = monitor.validate_config({**valid_config(), "global": {}})["global"]
        state = {**DEFAULT_VM_STATE, "start_retry_last_attempt_at": 1000}

        self.assertFalse(monitor._start_retry_due(state, global_config, 1898))
        self.assertTrue(monitor._start_retry_due(state, global_config, 1899))

    def test_start_retry_backoff_caps_at_thirty_minutes(self):
        global_config = {
            "start_retry_interval_seconds": 900,
            "start_retry_max_interval_seconds": 1800,
        }

        self.assertEqual(
            monitor._start_retry_delay_seconds(
                {"start_retry_attempts": 1}, global_config
            ),
            900,
        )
        self.assertEqual(
            monitor._start_retry_delay_seconds(
                {"start_retry_attempts": 2}, global_config
            ),
            1800,
        )
        self.assertEqual(
            monitor._start_retry_delay_seconds(
                {"start_retry_attempts": 20}, global_config
            ),
            1800,
        )

    def test_pending_start_retry_is_cancelled_when_work_clears(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/unknown")
        state = FakeState(
            {
                "start_retry_pending": True,
                "start_retry_attempts": 2,
                "start_retry_last_attempt_at": 1000,
                "start_retry_error_code": "OverconstrainedAllocationRequest",
            }
        )

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.has_pending_job", return_value=False),
            patch("monitor.time.time", return_value=2800),
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        controller.start.assert_not_called()
        self.assertFalse(state.data["start_retry_pending"])
        self.assertEqual(state.data["start_retry_attempts"], 0)

    def test_pending_start_retry_is_cancelled_by_recovery_lockout(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/unknown")
        state = FakeState(
            {
                "recovery_lockout": True,
                "start_retry_pending": True,
                "start_retry_attempts": 2,
                "start_retry_last_attempt_at": 1000,
            }
        )

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.has_pending_job") as has_pending_job,
            patch("monitor.time.time", return_value=1060),
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        has_pending_job.assert_not_called()
        controller.start.assert_not_called()
        self.assertFalse(state.data["start_retry_pending"])

    def test_running_vm_clears_pending_start_retry(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        state = FakeState(
            {
                "start_retry_pending": True,
                "start_retry_attempts": 2,
                "start_retry_last_attempt_at": 1000,
                "start_retry_error_code": "OverconstrainedAllocationRequest",
            }
        )

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state", return_value="active"),
            patch("monitor.is_imago_working", return_value=True),
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        controller.start.assert_not_called()
        self.assertFalse(state.data["start_retry_pending"])
        self.assertEqual(state.data["start_retry_attempts"], 0)

    def test_transitioning_vm_preserves_pending_start_retry(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/starting")
        state = FakeState(
            {
                "start_retry_pending": True,
                "start_retry_attempts": 2,
                "start_retry_last_attempt_at": 1000,
            }
        )

        with patch("monitor.VmController", return_value=controller):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        controller.start.assert_not_called()
        self.assertTrue(state.data["start_retry_pending"])

    def test_unknown_power_state_without_pending_intent_remains_fail_closed(self):
        controller = Mock()
        controller.get_power_state.return_value = None
        state = FakeState()

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.has_pending_job", return_value=False),
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        controller.start.assert_not_called()

    def test_observation_only_leaves_stopped_vm_without_pending_work(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState(
            "PowerState/deallocated"
        )
        state = FakeState()
        vm_config = dict(self.vm_config, observe_only=True)

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.has_pending_job", return_value=False),
        ):
            monitor.process_vm(
                vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        controller.start.assert_not_called()
        controller.stop.assert_not_called()
        self.assertEqual(state.data["last_power_state"], "PowerState/deallocated")

    def test_observation_only_does_not_restart_failed_service(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        state = FakeState()
        vm_config = dict(self.vm_config, observe_only=True)

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state", return_value="failed"),
            patch("monitor.restart_service") as restart_service,
        ):
            monitor.process_vm(
                vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        restart_service.assert_not_called()
        controller.start.assert_not_called()
        controller.stop.assert_not_called()

    def test_observation_only_does_not_stop_idle_service(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        state = FakeState()
        vm_config = dict(self.vm_config, observe_only=True)

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state", return_value="active"),
            patch("monitor.is_imago_working", return_value=False),
        ):
            monitor.process_vm(
                vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        controller.start.assert_not_called()
        controller.stop.assert_not_called()
        self.assertFalse(state.data["permanently_disabled"])

    def test_unconfirmed_restart_still_consumes_single_recovery_grant(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        state = FakeState()

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state", return_value="failed"),
            patch("monitor.restart_service", return_value=False),
            patch("monitor.time.time", return_value=1000),
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        controller.stop.assert_not_called()
        self.assertTrue(imago_incident(state)["cloud_recovery_issued"])
        self.assertEqual(imago_incident(state)["recovery_started_at"], 1000)

    def test_recovery_grant_is_persisted_before_restart_command(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        state = FakeState()

        def assert_grant_is_durable(_controller, _service_name):
            self.assertTrue(imago_incident(state)["cloud_recovery_issued"])
            self.assertEqual(imago_incident(state)["recovery_started_at"], 1234)
            return True

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state", return_value="failed"),
            patch("monitor.restart_service", side_effect=assert_grant_is_durable),
            patch("monitor.time.time", return_value=1234),
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        controller.stop.assert_not_called()

    def test_recovery_grant_save_failure_prevents_restart_command(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        state = FakeState()
        state.mutate_vm_state = Mock(
            side_effect=StateStoreError("cannot reserve recovery")
        )

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state", return_value="failed"),
            patch("monitor.restart_service") as restart,
            patch("monitor.time.time", return_value=1234),
        ):
            with self.assertRaisesRegex(StateStoreError, "cannot reserve recovery"):
                monitor.process_vm(
                    self.vm_config,
                    self.global_config,
                    self.credential_cache,
                    self.credentials,
                    state,
                )

        restart.assert_not_called()

    def test_first_failed_service_gets_one_cloud_recovery(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        state = FakeState()

        with (
            patch("monitor.VmController", return_value=controller),
            patch(
                "monitor.check_service_state", return_value="failed"
            ) as check_service_state,
            patch("monitor.restart_service", return_value=True) as restart_service,
            patch("monitor.time.time", return_value=1000),
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        check_service_state.assert_called_once_with(controller, "imago")
        restart_service.assert_called_once_with(controller, "imago")
        controller.stop.assert_not_called()
        self.assertTrue(imago_incident(state)["cloud_recovery_issued"])
        self.assertEqual(imago_incident(state)["recovery_started_at"], 1000)

    def test_inactive_service_gets_one_cloud_recovery(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        state = FakeState()

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state", return_value="inactive"),
            patch("monitor.restart_service", return_value=True) as restart_service,
            patch("monitor.time.time", return_value=1000),
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        restart_service.assert_called_once_with(controller, "imago")
        self.assertTrue(imago_incident(state)["cloud_recovery_issued"])
        self.assertEqual(imago_incident(state)["recovery_started_at"], 1000)

    def test_second_failed_state_locks_out_before_deallocation(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        controller.stop.return_value = True
        state = FakeState(imago_recovery(cloud_recovery_issued=True, recovery_started_at=1000))

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state", return_value="failed"),
            patch("monitor.restart_service") as restart_service,
            patch("monitor.time.time", return_value=1200),
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        restart_service.assert_not_called()
        controller.stop.assert_called_once_with(deallocate=True)
        lockout_update = next(
            update for update in state.updates if update.get("recovery_lockout")
        )
        stop_update = next(
            update
            for update in state.updates
            if update.get("last_power_state") == "PowerState/deallocated"
        )
        self.assertLess(
            state.updates.index(lockout_update), state.updates.index(stop_update)
        )
        self.assertTrue(state.data["recovery_lockout"])

    def test_lockout_persistence_failure_prevents_deallocation(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        state = FakeState(imago_recovery(cloud_recovery_issued=True, recovery_started_at=1000))
        original_update = state.update_vm_state

        def fail_lockout(_name, **kwargs):
            if kwargs.get("recovery_lockout"):
                raise StateStoreError("cannot persist lockout")
            original_update(_name, **kwargs)

        state.update_vm_state = Mock(side_effect=fail_lockout)

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state", return_value="failed"),
            patch("monitor.time.time", return_value=1200),
        ):
            with self.assertRaisesRegex(StateStoreError, "cannot persist lockout"):
                monitor.process_vm(
                    self.vm_config,
                    self.global_config,
                    self.credential_cache,
                    self.credentials,
                    state,
                )

        controller.stop.assert_not_called()

    def test_running_locked_vm_retries_failed_deallocation_next_poll(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        controller.stop.return_value = False
        state = FakeState(
            {
                **imago_recovery(
                    cloud_recovery_issued=True,
                    recovery_lockout=True,
                    recovery_lockout_reason="still failed",
                ),
                "recovery_lockout": True,
                "recovery_lockout_reason": "still failed",
            }
        )

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state") as check_service_state,
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        check_service_state.assert_not_called()
        controller.stop.assert_called_once_with(deallocate=True)
        self.assertTrue(state.data["recovery_lockout"])

    def test_observation_only_does_not_deallocate_running_locked_vm(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        state = FakeState(
            {
                **imago_recovery(
                    cloud_recovery_issued=True,
                    recovery_lockout=True,
                    recovery_lockout_reason="still failed",
                ),
                "recovery_lockout": True,
                "recovery_lockout_reason": "still failed",
            }
        )
        vm_config = dict(self.vm_config, observe_only=True)

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state") as check_service_state,
        ):
            monitor.process_vm(
                vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        check_service_state.assert_not_called()
        controller.stop.assert_not_called()
        self.assertTrue(state.data["recovery_lockout"])

    def test_stopped_locked_vm_never_runs_job_check_or_starts(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState(
            "PowerState/deallocated"
        )
        state = FakeState(
            {
                "recovery_lockout": True,
                "recovery_lockout_reason": "service failed twice",
            }
        )

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.has_pending_job") as has_pending_job,
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        has_pending_job.assert_not_called()
        controller.start.assert_not_called()

    def test_active_service_clears_recovery_incident(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        state = FakeState(imago_recovery(cloud_recovery_issued=True, recovery_started_at=1000))

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state", return_value="active"),
            patch("monitor.is_imago_working", return_value=True),
            patch("monitor.time.time", return_value=1100),
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        self.assertFalse(imago_incident(state)["cloud_recovery_issued"])
        self.assertIsNone(imago_incident(state)["recovery_started_at"])

    def test_active_recovery_preserves_applied_reset_token_hash(self):
        token_hash = monitor.hashlib.sha256(b"generation-2").hexdigest()
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        state = FakeState(
            {
                **imago_recovery(cloud_recovery_issued=True, recovery_started_at=1000),
                "recovery_reset_token_hash": token_hash,
            }
        )

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state", return_value="active"),
            patch("monitor.is_imago_working", return_value=True),
            patch("monitor.time.time", return_value=1100),
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        self.assertFalse(imago_incident(state)["cloud_recovery_issued"])
        self.assertEqual(state.data["recovery_reset_token_hash"], token_hash)

    def test_unknown_service_state_never_locks_or_deallocates(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        state = FakeState(imago_recovery(cloud_recovery_issued=True, recovery_started_at=0))

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state", return_value="unknown"),
            patch("monitor.time.time", return_value=5000),
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        controller.stop.assert_not_called()
        self.assertFalse(state.data["recovery_lockout"])

    def test_transitional_recovery_waits_before_timeout(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        state = FakeState(imago_recovery(cloud_recovery_issued=True, recovery_started_at=1000))

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state", return_value="activating"),
            patch("monitor.time.time", return_value=1800),
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        controller.stop.assert_not_called()
        self.assertFalse(state.data["recovery_lockout"])

    def test_transitional_recovery_timeout_locks_before_deallocation(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        controller.stop.return_value = True
        state = FakeState(imago_recovery(cloud_recovery_issued=True, recovery_started_at=1000))

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state", return_value="activating"),
            patch("monitor.time.time", return_value=1900),
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        controller.stop.assert_called_once_with(deallocate=True)
        self.assertTrue(state.data["recovery_lockout"])

    def test_observation_only_suppresses_recovery_timeout_lockout(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/running")
        state = FakeState(imago_recovery(cloud_recovery_issued=True, recovery_started_at=1000))
        vm_config = dict(self.vm_config, observe_only=True)

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state", return_value="activating"),
            patch("monitor.time.time", return_value=2000),
        ):
            monitor.process_vm(
                vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        controller.stop.assert_not_called()
        self.assertFalse(state.data["recovery_lockout"])

    def test_changed_recovery_reset_token_clears_lockout(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState(
            "PowerState/deallocated"
        )
        controller.start.return_value = True
        state = FakeState(
            {
                **imago_recovery(
                    cloud_recovery_issued=True,
                    recovery_lockout=True,
                    recovery_lockout_reason="failed",
                ),
                "recovery_lockout": True,
                "recovery_lockout_reason": "failed",
            }
        )
        vm_config = dict(self.vm_config, recovery_reset_token="generation-2")

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.has_pending_job", return_value=True),
            patch("monitor.time.time", return_value=2000),
        ):
            monitor.process_vm(
                vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        self.assertFalse(state.data["recovery_lockout"])
        self.assertEqual(state.data["service_states"], {})
        self.assertIsNotNone(state.data["recovery_reset_token_hash"])
        controller.start.assert_called_once_with()

    def test_same_recovery_reset_token_does_not_clear_lockout_again(self):
        token_hash = monitor.hashlib.sha256(b"generation-2").hexdigest()
        controller = Mock()
        controller.get_power_state.return_value = PowerState(
            "PowerState/deallocated"
        )
        state = FakeState(
            {
                "recovery_lockout": True,
                "recovery_lockout_reason": "failed again",
                "recovery_reset_token_hash": token_hash,
            }
        )
        vm_config = dict(self.vm_config, recovery_reset_token="generation-2")

        with patch("monitor.VmController", return_value=controller):
            monitor.process_vm(
                vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        self.assertTrue(state.data["recovery_lockout"])
        controller.start.assert_not_called()

    def test_restart_service_clears_limiter_and_queues_nonblocking_restart(self):
        controller = Mock()
        controller.run_command.return_value = (
            True,
            "IMAGO_MONITOR_RESTART_ACCEPTED",
        )

        self.assertTrue(monitor.restart_service(controller, "imago"))

        script = controller.run_command.call_args.args[0][0]
        self.assertIn("systemctl reset-failed imago", script)
        self.assertIn("systemctl --no-block restart imago", script)
        self.assertLess(
            script.index("systemctl reset-failed"),
            script.index("systemctl --no-block restart"),
        )

        controller.run_command.return_value = (True, "restart rejected")
        self.assertFalse(monitor.restart_service(controller, "imago"))

    def test_service_state_ignores_stderr_text(self):
        controller = Mock()
        controller.run_command.return_value = (
            True,
            "active\nwarning written to stderr",
        )

        self.assertEqual(monitor.check_service_state(controller, "imago"), "active")

    def test_unknown_power_state_does_not_run_commands(self):
        controller = Mock()
        controller.get_power_state.return_value = PowerState("PowerState/unknown")
        state = FakeState()

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.check_service_state") as check_service_state,
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        check_service_state.assert_not_called()
        controller.start.assert_not_called()
        controller.stop.assert_not_called()

    def test_missing_power_state_without_intent_does_not_start(self):
        controller = Mock()
        controller.get_power_state.return_value = None
        state = FakeState({"last_power_state": "PowerState/running"})

        with (
            patch("monitor.VmController", return_value=controller),
            patch("monitor.has_pending_job") as has_pending_job,
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        controller.start.assert_not_called()
        has_pending_job.assert_not_called()
        self.assertEqual(state.data["last_power_state"], "PowerState/unknown")
        self.assertFalse(state.data["start_retry_pending"])

    def test_missing_power_state_without_pending_work_leaves_vm_unchanged(self):
        controller = Mock()
        controller.get_power_state.return_value = None
        state = FakeState()
        with patch("monitor.VmController", return_value=controller), patch(
            "monitor.has_pending_job", return_value=False
        ):
            monitor.process_vm(
                self.vm_config,
                self.global_config,
                self.credential_cache,
                self.credentials,
                state,
            )

        controller.start.assert_not_called()
        controller.stop.assert_not_called()
        self.assertEqual(state.data["last_power_state"], "PowerState/unknown")

    def test_state_store_error_stops_cycle(self):
        with patch(
            "monitor.process_vm", side_effect=StateStoreError("disk full")
        ):
            with self.assertRaisesRegex(StateStoreError, "disk full"):
                monitor.run_once(valid_config(), Mock(), Mock())

    def test_vm_failure_does_not_skip_other_vms(self):
        config = valid_config()
        second_vm = dict(config["vms"][0])
        second_vm["name"] = "vm-two"
        second_vm["vm_name"] = "vm-two"
        config["vms"].append(second_vm)

        with patch(
            "monitor.process_vm",
            side_effect=[RuntimeError("first VM failed"), None],
        ) as process_vm:
            monitor.run_once(config, Mock(), Mock())

        self.assertEqual(process_vm.call_count, 2)

    def test_vms_are_processed_concurrently(self):
        config = valid_config()
        config["global"]["max_concurrent_vms"] = 2
        second_vm = dict(config["vms"][0])
        second_vm["name"] = "vm-two"
        second_vm["vm_name"] = "vm-two"
        config["vms"].append(second_vm)
        lock = threading.Lock()
        active = 0
        peak_active = 0

        def process_concurrently(*_args):
            nonlocal active, peak_active
            with lock:
                active += 1
                peak_active = max(peak_active, active)
            time.sleep(0.05)
            with lock:
                active -= 1

        with patch("monitor.process_vm", side_effect=process_concurrently):
            monitor.run_once(config, Mock(), Mock())

        self.assertEqual(peak_active, 2)


class FunctionAppTests(unittest.TestCase):
    def test_loads_function_config_from_json_setting(self):
        with patch.dict(
            os.environ,
            {"IMAGO_MONITOR_CONFIG_JSON": json.dumps(valid_config())},
            clear=False,
        ):
            config = load_function_config()

        self.assertEqual(config["vms"][0]["name"], "vm-one")

    def test_timer_runs_one_monitor_cycle(self):
        timer = SimpleNamespace(past_due=False)
        state = Mock()
        control_store = Mock()
        controls = {"vm-one": {"mode": "managed", "generation": 1}}
        control_store.get_vm_control.return_value = controls["vm-one"]
        config = valid_config()

        with (
            patch("function_app.load_function_config", return_value=config),
            patch("function_app.build_blob_state_store", return_value=state),
            patch(
                "function_app.build_blob_control_store",
                return_value=control_store,
            ),
            patch("function_app.run_once") as run_once,
        ):
            monitor_timer(timer)

        run_once.assert_called_once()
        self.assertIs(run_once.call_args.args[0], config)
        self.assertIs(run_once.call_args.args[2], state)
        self.assertEqual(run_once.call_args.args[3], controls)

    def test_timer_reconciles_notifications_after_monitor_cycle(self):
        timer = SimpleNamespace(past_due=False)
        state = Mock()
        notifier = Mock()
        control_store = Mock()
        control_store.get_vm_control.return_value = {
            "mode": "managed",
            "generation": 1,
        }
        config = valid_config()

        with (
            patch("function_app.load_function_config", return_value=config),
            patch("function_app.build_blob_state_store", return_value=state),
            patch(
                "function_app.build_blob_control_store",
                return_value=control_store,
            ),
            patch("function_app.build_containment_notifier", return_value=notifier),
            patch("function_app.run_once") as run_once,
        ):
            monitor_timer(timer)

        run_once.assert_called_once()
        notifier.reconcile.assert_called_once_with(config, state)

    def test_notification_failure_does_not_fail_monitor_cycle(self):
        timer = SimpleNamespace(past_due=False)
        notifier = Mock()
        notifier.reconcile.side_effect = NotificationError("email unavailable")
        control_store = Mock()
        control_store.get_vm_control.return_value = {
            "mode": "managed",
            "generation": 1,
        }

        with (
            patch("function_app.load_function_config", return_value=valid_config()),
            patch("function_app.build_blob_state_store", return_value=Mock()),
            patch(
                "function_app.build_blob_control_store",
                return_value=control_store,
            ),
            patch("function_app.build_containment_notifier", return_value=notifier),
            patch("function_app.run_once"),
        ):
            monitor_timer(timer)

    def test_notification_test_route_sends_configured_email(self):
        notifier = Mock()
        notifier.send_test.return_value = {
            "id": "operation-one",
            "status": "Succeeded",
        }

        with patch(
            "function_app.build_containment_notifier", return_value=notifier
        ):
            response = management_test_notification(Mock())

        self.assertEqual(response.status_code, 200)
        notifier.send_test.assert_called_once_with()


class DeploymentParameterTests(unittest.TestCase):
    @staticmethod
    def _read_project_file(*parts):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(project_root, *parts)
        with open(path, encoding="utf-8") as source_file:
            return source_file.read()

    def test_flex_template_sets_python_runtime_in_function_config(self):
        template = self._read_project_file("infra", "main.bicep")

        self.assertNotIn("FUNCTIONS_WORKER_RUNTIME:", template)
        self.assertIn("name: 'python'", template)
        self.assertIn("version: '3.12'", template)

    def test_flex_template_uses_governance_compliant_private_storage(self):
        template = self._read_project_file("infra", "main.bicep")

        self.assertIn("publicNetworkAccess: 'Disabled'", template)
        self.assertIn("defaultAction: 'Deny'", template)
        self.assertIn("allowSharedKeyAccess: false", template)
        self.assertIn("allowBlobPublicAccess: false", template)
        self.assertIn("AzureWebJobsStorage__credential: 'managedidentity'", template)
        self.assertIn("AzureWebJobsStorage__blobServiceUri:", template)
        self.assertIn("AzureWebJobsStorage__queueServiceUri:", template)
        self.assertIn("AzureWebJobsStorage__tableServiceUri:", template)
        self.assertIn(
            "storageBlobDataOwnerRoleId = 'b7e6dc6d-f1e8-4753-8033-0f276bb0955b'",
            template,
        )
        self.assertIn(
            "storageQueueDataContributorRoleId = '974c5e8b-45b9-4653-ba55-5f855dd0fb88'",
            template,
        )
        self.assertIn(
            "storageTableDataContributorRoleId = '0a9a7e1f-b9d0-4cc4-a60d-0319b160aaa3'",
            template,
        )
        self.assertIn("resource storageBlobOwner", template)
        self.assertIn("resource storageQueueContributor", template)
        self.assertIn("resource storageTableContributor", template)
        self.assertIn("Microsoft.Network/virtualNetworks", template)
        self.assertIn("Microsoft.Network/privateEndpoints", template)
        self.assertIn("Microsoft.Network/privateDnsZones", template)
        self.assertIn("serviceName: 'Microsoft.App/environments'", template)
        self.assertIn("virtualNetworkSubnetId: functionIntegrationSubnetId", template)
        self.assertIn("vnetRouteAllEnabled: true", template)
        self.assertIn("privateEndpointNetworkPolicies: 'Disabled'", template)
        self.assertIn("name: 'blob'", template)
        self.assertIn("name: 'queue'", template)
        self.assertIn("name: 'table'", template)
        self.assertNotIn("Microsoft.Insights/", template)
        self.assertNotIn("Microsoft.OperationalInsights/", template)
        self.assertNotIn("APPLICATIONINSIGHTS_", template)

    def test_template_configures_managed_identity_email_notifications(self):
        template = self._read_project_file("infra", "main.bicep")

        self.assertIn("Microsoft.Communication/emailServices@", template)
        self.assertIn("Microsoft.Communication/communicationServices@", template)
        self.assertIn("name: 'AzureManagedDomain'", template)
        self.assertIn("domainManagement: 'AzureManaged'", template)
        self.assertIn("IMAGO_EMAIL_RECIPIENTS: notificationRecipients", template)
        self.assertIn("param notificationRecipients string\n", template)
        self.assertNotRegex(template, r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}")
        self.assertIn("resource communicationEmailOwner", template)
        self.assertNotIn("connectionString", template)

        for script_name in ("deploy.sh", "deploy.ps1"):
            script = self._read_project_file("infra", script_name)
            self.assertIn("notifications.py", script)
            self.assertIn("'--notification-recipients'" if script_name.endswith(".ps1")
                          else '--notification-recipients "$NOTIFICATION_RECIPIENTS"', script)

    def test_deployment_refreshes_identity_storage_binding(self):
        deploy_script = self._read_project_file("infra", "deploy.sh")

        refresh = deploy_script.index("functionapp deployment config set")
        restart = deploy_script.index("functionapp restart")
        publish = deploy_script.index("func azure functionapp publish")
        self.assertLess(refresh, restart)
        self.assertLess(restart, publish)
        self.assertIn(
            "--deployment-storage-auth-type SystemAssignedIdentity",
            deploy_script,
        )
        self.assertIn('--function-app-name "$FUNCTION_APP_NAME"', deploy_script)
        self.assertLess(
            deploy_script.index("az account show"),
            deploy_script.index("az group create"),
        )

    def test_powershell_deployment_refreshes_identity_storage_binding(self):
        deploy_script = self._read_project_file("infra", "deploy.ps1")

        refresh = deploy_script.index("'functionapp', 'deployment', 'config', 'set'")
        restart = deploy_script.index("'functionapp', 'restart'")
        publish = deploy_script.index("'azure', 'functionapp', 'publish'")
        self.assertLess(refresh, restart)
        self.assertLess(restart, publish)
        self.assertIn(
            "'--deployment-storage-auth-type', 'SystemAssignedIdentity'",
            deploy_script,
        )
        self.assertIn("'--function-app-name', $FunctionAppName", deploy_script)
        self.assertLess(
            deploy_script.index("'account', 'show'"),
            deploy_script.index("'group', 'create'"),
        )

    def test_function_example_configures_two_unique_vms(self):
        config = json.loads(
            self._read_project_file("function.config.example.json")
        )

        self.assertEqual(len(config["vms"]), 2)
        self.assertEqual(
            len({vm["name"] for vm in config["vms"]}),
            len(config["vms"]),
        )
        self.assertIs(monitor.validate_config(config), config)

    def test_parameter_generator_defaults_to_ten_minutes(self):
        config = valid_config()
        config["credentials"]["account-one"] = {
            "auth_type": "managed_identity"
        }

        with tempfile.TemporaryDirectory() as directory:
            config_path = os.path.join(directory, "config.json")
            output_path = os.path.join(directory, "parameters.json")
            with open(config_path, "w", encoding="utf-8") as config_file:
                json.dump(config, config_file)

            argv = [
                "prepare_parameters.py",
                "--config",
                config_path,
                "--output",
                output_path,
                "--environment-name",
                "test",
                "--function-app-name",
                "imago-monitor-test",
                "--location",
                "southeastasia",
                "--notification-recipients",
                "ops@example.com",
            ]
            with patch("sys.argv", argv):
                self.assertEqual(prepare_parameters.main(), 0)

            with open(output_path, encoding="utf-8") as output_file:
                parameters = json.load(output_file)

        self.assertEqual(
            parameters["parameters"]["monitorSchedule"]["value"],
            "0 */10 * * * *",
        )
        self.assertEqual(
            parameters["parameters"]["functionAppName"]["value"],
            "imago-monitor-test",
        )
        self.assertEqual(
            parameters["parameters"]["notificationRecipients"]["value"],
            "ops@example.com",
        )

    def test_parameter_generator_rejects_invalid_notification_recipients(self):
        config = valid_config()
        config["credentials"]["account-one"] = {"auth_type": "managed_identity"}

        with tempfile.TemporaryDirectory() as directory:
            config_path = os.path.join(directory, "config.json")
            with open(config_path, "w", encoding="utf-8") as config_file:
                json.dump(config, config_file)

            for recipients in ("", "ops", "ops@example.com,,"):
                argv = [
                    "prepare_parameters.py",
                    "--config", config_path,
                    "--output", os.path.join(directory, "parameters.json"),
                    "--environment-name", "test",
                    "--function-app-name", "imago-monitor-test",
                    "--location", "eastus",
                    "--notification-recipients", recipients,
                ]
                with self.subTest(recipients=recipients), patch("sys.argv", argv):
                    with self.assertRaisesRegex(ValueError, "notification-recipients"):
                        prepare_parameters.main()

    def test_builds_unique_cross_subscription_vm_scopes(self):
        config = valid_config()
        duplicate = dict(config["vms"][0])
        duplicate["name"] = "vm-two"
        duplicate["vm_name"] = "vm-two"
        config["vms"].append(duplicate)
        config["credentials"]["account-one"] = {"auth_type": "managed_identity"}

        with tempfile.TemporaryDirectory() as directory:
            config_path = os.path.join(directory, "config.json")
            output_path = os.path.join(directory, "parameters.json")
            with open(config_path, "w", encoding="utf-8") as config_file:
                json.dump(config, config_file)

            argv = [
                "prepare_parameters.py",
                "--config",
                config_path,
                "--output",
                output_path,
                "--environment-name",
                "test",
                "--function-app-name",
                "imago-monitor-test",
                "--location",
                "eastus",
                "--notification-recipients",
                "ops@example.com",
            ]
            with patch("sys.argv", argv):
                self.assertEqual(prepare_parameters.main(), 0)

            with open(output_path, encoding="utf-8") as output_file:
                parameters = json.load(output_file)

        scopes = parameters["parameters"]["monitoredVmScopes"]["value"]
        self.assertEqual(
            scopes,
            [
                {
                    "subscriptionId": "subscription-one",
                    "resourceGroup": "rg-one",
                }
            ],
        )

    def test_rejects_non_managed_identity_function_config(self):
        config = valid_config()

        with tempfile.TemporaryDirectory() as directory:
            config_path = os.path.join(directory, "config.json")
            output_path = os.path.join(directory, "parameters.json")
            with open(config_path, "w", encoding="utf-8") as config_file:
                json.dump(config, config_file)

            argv = [
                "prepare_parameters.py",
                "--config",
                config_path,
                "--output",
                output_path,
                "--environment-name",
                "test",
                "--function-app-name",
                "imago-monitor-test",
                "--location",
                "eastus",
                "--notification-recipients",
                "ops@example.com",
            ]
            with patch("sys.argv", argv):
                with self.assertRaisesRegex(ValueError, "managed_identity"):
                    prepare_parameters.main()

    def test_rejects_invalid_environment_name(self):
        config = valid_config()
        config["credentials"]["account-one"] = {"auth_type": "managed_identity"}

        with tempfile.TemporaryDirectory() as directory:
            config_path = os.path.join(directory, "config.json")
            output_path = os.path.join(directory, "parameters.json")
            with open(config_path, "w", encoding="utf-8") as config_file:
                json.dump(config, config_file)

            argv = [
                "prepare_parameters.py",
                "--config",
                config_path,
                "--output",
                output_path,
                "--environment-name",
                "Invalid Name",
                "--function-app-name",
                "imago-monitor-test",
                "--location",
                "eastus",
                "--notification-recipients",
                "ops@example.com",
            ]
            with patch("sys.argv", argv):
                with self.assertRaisesRegex(ValueError, "environment-name"):
                    prepare_parameters.main()

    def test_rejects_invalid_function_app_name(self):
        config = valid_config()
        config["credentials"]["account-one"] = {"auth_type": "managed_identity"}

        with tempfile.TemporaryDirectory() as directory:
            config_path = os.path.join(directory, "config.json")
            output_path = os.path.join(directory, "parameters.json")
            with open(config_path, "w", encoding="utf-8") as config_file:
                json.dump(config, config_file)

            argv = [
                "prepare_parameters.py",
                "--config",
                config_path,
                "--output",
                output_path,
                "--environment-name",
                "test",
                "--function-app-name",
                "Invalid_Name",
                "--location",
                "eastus",
                "--notification-recipients",
                "ops@example.com",
            ]
            with patch("sys.argv", argv):
                with self.assertRaisesRegex(ValueError, "function-app-name"):
                    prepare_parameters.main()


if __name__ == "__main__":
    unittest.main()
