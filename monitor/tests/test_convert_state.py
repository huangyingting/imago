"""Tests for the one-time state conversion tool (delete with the tool)."""
from __future__ import annotations

import io
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from azure.core import MatchConditions
from azure.core.exceptions import (
    ResourceExistsError,
    ResourceModifiedError,
    ResourceNotFoundError,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import convert_state  # noqa: E402
import monitor  # noqa: E402
from state_store import (  # noqa: E402
    DEFAULT_VM_STATE,
    StateStore,
    cleared_recovery_state,
)

VM_ONE = "azure:/subscriptions/secret-sub/resourceGroups/secret-rg/providers/Microsoft.Compute/virtualMachines/secret-vm-one"
VM_TWO = "azure:/subscriptions/secret-sub/resourceGroups/secret-rg/providers/Microsoft.Compute/virtualMachines/secret-vm-two"


def legacy_state():
    """A state written by older releases: incomplete records, one retired field."""
    return {
        VM_ONE: {
            "permanently_disabled": True,
            "disabled_reason": "imago.service stopped doing work",
            "last_power_state": "PowerState/deallocated",
            "service_states": {
                "imago": {"cloud_recovery_issued": True, "recovery_started_at": 1000},
            },
            "recovery_service_name": "imago",
        },
        VM_TWO: {
            **DEFAULT_VM_STATE,
            "recovery_lockout": True,
            "recovery_lockout_reason": "imago failed after its recovery",
            "control_generation_applied": 3,
            "control_mode_applied": "suspended",
            "service_states": {
                "imago": {
                    **cleared_recovery_state(),
                    "cloud_recovery_issued": True,
                    "recovery_started_at": 2000,
                    "recovery_lockout": True,
                    "recovery_lockout_reason": "imago failed after its recovery",
                },
                "vllm": {"recovery_lockout": False},
            },
        },
    }


def previous_reader_view(stored, vm_key):
    """What the previous monitor saw: VM fields filled on read, services merged."""
    view = {**DEFAULT_VM_STATE, **stored[vm_key]}
    view["service_states"] = {
        name: {**cleared_recovery_state(), **service}
        for name, service in view["service_states"].items()
    }
    return view


class ConvertDocumentTests(unittest.TestCase):
    def test_new_reader_sees_what_the_previous_reader_saw(self):
        stored = legacy_state()
        conversion = convert_state.convert(json.loads(json.dumps(stored)))

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "state.json")
            Path(path).write_bytes(convert_state.serialize(conversion.document))
            store = StateStore(path)
            for vm_key in stored:
                with self.subTest(vm=vm_key[-6:]):
                    seen = store.get_vm_state(vm_key)
                    previous = previous_reader_view(stored, vm_key)
                    for field in DEFAULT_VM_STATE:
                        if field != "service_states":
                            self.assertEqual(seen[field], previous[field])
                    for name in previous["service_states"]:
                        self.assertEqual(
                            monitor._service_recovery_state(seen, name),
                            {
                                key: previous["service_states"][name][key]
                                for key in cleared_recovery_state()
                            },
                        )

    def test_latches_and_recovery_records_are_preserved(self):
        conversion = convert_state.convert(legacy_state())
        vms = conversion.document["vms"]

        self.assertTrue(vms[VM_ONE]["permanently_disabled"])
        self.assertEqual(vms[VM_ONE]["disabled_reason"], "imago.service stopped doing work")
        self.assertEqual(
            vms[VM_ONE]["service_states"]["imago"],
            {**cleared_recovery_state(), "cloud_recovery_issued": True,
             "recovery_started_at": 1000},
        )
        self.assertTrue(vms[VM_TWO]["recovery_lockout"])
        self.assertTrue(vms[VM_TWO]["service_states"]["imago"]["recovery_lockout"])
        self.assertEqual(vms[VM_TWO]["control_mode_applied"], "suspended")
        self.assertNotIn("recovery_service_name", vms[VM_ONE])

    def test_reports_filled_and_dropped_fields(self):
        conversion = convert_state.convert(legacy_state())
        first, second = conversion.vms

        self.assertIn("recovery_lockout", first.filled)
        self.assertNotIn("permanently_disabled", first.filled)
        self.assertEqual(first.dropped, ["recovery_service_name"])
        self.assertEqual(first.latches, ["permanently_disabled"])
        self.assertEqual(first.services[0].filled, ["recovery_lockout", "recovery_lockout_reason"])
        self.assertEqual(second.filled, [])
        self.assertEqual(second.latches, ["recovery_lockout"])
        self.assertEqual((second.recovery_used, second.service_lockouts), (1, 1))

    def test_rejects_values_the_previous_reader_rejected(self):
        for stored in (
            {VM_ONE: {"permanently_disabled": "false"}},
            {VM_ONE: "invalid"},
            {VM_ONE: {"service_states": {"imago": {"cloud_recovery_issued": 1}}}},
            [],
        ):
            with self.subTest(stored=stored):
                with self.assertRaises(convert_state.ConversionError):
                    convert_state.convert(stored)

    def test_rejects_an_invalid_versioned_document(self):
        with self.assertRaises(convert_state.ConversionError):
            convert_state.convert({"schema_version": 1, "vms": {VM_ONE: {}}})


class FileConversionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = os.path.join(self.directory.name, "state.json")
        self.original = json.dumps(legacy_state()).encode()
        Path(self.path).write_bytes(self.original)
        os.chmod(self.path, 0o640)

    def run_tool(self, *extra):
        out = io.StringIO()
        target = convert_state.FileTarget(self.path)
        status = convert_state.run(target, dry_run="--dry-run" in extra, out=out)
        return status, out.getvalue()

    def test_dry_run_prints_masked_summary_and_writes_nothing(self):
        status, output = self.run_tool("--dry-run")

        self.assertEqual(status, 0)
        self.assertEqual(Path(self.path).read_bytes(), self.original)
        self.assertFalse(os.path.exists(self.path + convert_state.BACKUP_SUFFIX))
        self.assertIn("VMs: 2", output)
        self.assertIn("VM #1: filled", output)
        self.assertIn("latches permanently_disabled", output)
        self.assertIn("dropped recovery_service_name", output)
        self.assertIn("Dry run; nothing written.", output)
        for secret in ("secret", "subscriptions", "imago failed", "stopped doing work"):
            self.assertNotIn(secret, output)

    def test_apply_replaces_atomically_keeps_backup_and_is_idempotent(self):
        status, _ = self.run_tool()

        self.assertEqual(status, 0)
        self.assertEqual(
            json.loads(Path(self.path).read_text()),
            convert_state.convert(legacy_state()).document,
        )
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o640)
        self.assertEqual(
            Path(self.path + convert_state.BACKUP_SUFFIX).read_bytes(), self.original,
        )
        StateStore(self.path)
        converted = Path(self.path).read_bytes()

        status, output = self.run_tool()

        self.assertEqual(status, 0)
        self.assertIn("Already at the current version; nothing to do.", output)
        self.assertEqual(Path(self.path).read_bytes(), converted)

    def test_invalid_state_is_left_untouched(self):
        invalid = json.dumps({VM_ONE: {"recovery_lockout": "yes"}}).encode()
        Path(self.path).write_bytes(invalid)

        status, output = self.run_tool()

        self.assertEqual(status, convert_state.EXIT_INVALID)
        self.assertNotIn("secret", output)
        self.assertEqual(Path(self.path).read_bytes(), invalid)

    def test_concurrent_change_writes_nothing(self):
        target = convert_state.FileTarget(self.path)
        reads = iter((self.original, b"{}"))
        target.read = lambda: (next(reads), None)

        status = convert_state.run(target, dry_run=False, out=io.StringIO())

        self.assertEqual(status, convert_state.EXIT_CONFLICT)
        self.assertEqual(Path(self.path).read_bytes(), self.original)

    def test_a_different_existing_backup_stops_the_conversion(self):
        Path(self.path + convert_state.BACKUP_SUFFIX).write_bytes(b"{}")

        status, _ = self.run_tool()

        self.assertEqual(status, convert_state.EXIT_INVALID)
        self.assertEqual(Path(self.path).read_bytes(), self.original)

    def test_missing_state_file_is_a_no_op(self):
        os.unlink(self.path)

        status, output = self.run_tool()

        self.assertEqual(status, 0)
        self.assertIn("absent", output)
        self.assertFalse(os.path.exists(self.path))


class FakeBlob:
    """A blob with ETag preconditions, like Azure Blob Storage."""

    def __init__(self, payload=None):
        self.payload = payload
        self.etag = 1
        self.uploads = []

    def download_blob(self):
        if self.payload is None:
            raise ResourceNotFoundError("missing")
        return SimpleNamespace(
            readall=lambda: self.payload,
            properties=SimpleNamespace(etag=f'"{self.etag}"'),
        )

    def upload_blob(self, data, *, overwrite, etag=None, match_condition=None,
                    content_settings=None):
        self.uploads.append({"overwrite": overwrite, "etag": etag,
                             "match_condition": match_condition})
        if not overwrite and self.payload is not None:
            raise ResourceExistsError("exists")
        if etag is not None and etag != f'"{self.etag}"':
            raise ResourceModifiedError("changed")
        self.payload = data
        self.etag += 1
        return {"etag": f'"{self.etag}"'}


class BlobConversionTests(unittest.TestCase):
    def setUp(self):
        self.original = json.dumps(legacy_state()).encode()
        self.state = FakeBlob(self.original)
        self.backup = FakeBlob()
        self.target = convert_state.BlobTarget(self.state, self.backup)

    def run_tool(self, dry_run=False):
        out = io.StringIO()
        return convert_state.run(self.target, dry_run=dry_run, out=out), out.getvalue()

    def test_apply_backs_up_then_writes_with_etag_precondition(self):
        status, output = self.run_tool()

        self.assertEqual(status, 0, output)
        self.assertEqual(self.backup.payload, self.original)
        self.assertEqual(self.backup.uploads, [
            {"overwrite": False, "etag": None, "match_condition": None},
        ])
        self.assertEqual(self.state.uploads, [{
            "overwrite": True, "etag": '"1"',
            "match_condition": MatchConditions.IfNotModified,
        }])
        self.assertEqual(
            json.loads(self.state.payload), convert_state.convert(legacy_state()).document,
        )
        self.assertNotIn("secret", output)

    def test_second_run_is_a_no_op(self):
        self.run_tool()
        converted = self.state.payload

        status, output = self.run_tool()

        self.assertEqual(status, 0)
        self.assertIn("Already at the current version", output)
        self.assertEqual(self.state.payload, converted)
        self.assertEqual(len(self.state.uploads), 1)

    def test_dry_run_uploads_nothing(self):
        status, output = self.run_tool(dry_run=True)

        self.assertEqual(status, 0)
        self.assertEqual(self.state.uploads + self.backup.uploads, [])
        self.assertIn("Dry run; nothing written.", output)

    def test_concurrent_writer_wins_and_nothing_is_overwritten(self):
        download = self.state.download_blob

        def download_then_concurrent_write():
            result = download()
            self.state.payload = b'{"other": {}}'
            self.state.etag += 1
            return result

        self.state.download_blob = download_then_concurrent_write

        status, _ = self.run_tool()

        self.assertEqual(status, convert_state.EXIT_CONFLICT)
        self.assertEqual(self.state.payload, b'{"other": {}}')

    def test_missing_blob_is_a_no_op(self):
        self.state.payload = None

        status, output = self.run_tool()

        self.assertEqual(status, 0)
        self.assertIn("absent", output)
        self.assertEqual(self.state.uploads, [])

    def test_matching_backup_from_an_interrupted_run_is_reused(self):
        self.backup.payload = self.original

        status, _ = self.run_tool()

        self.assertEqual(status, 0)
        self.assertEqual(self.backup.payload, self.original)
        self.assertEqual(json.loads(self.state.payload)["schema_version"], 1)

    def test_different_backup_stops_before_the_state_is_written(self):
        self.backup.payload = b"{}"

        status, _ = self.run_tool()

        self.assertEqual(status, convert_state.EXIT_INVALID)
        self.assertEqual(self.state.payload, self.original)

    def test_storage_errors_report_codes_without_resource_names(self):
        def denied():
            raise type("HttpResponseError", (Exception,), {
                "status_code": 403, "error_code": "AuthorizationFailure",
            })("https://secret-account.blob/x denied")

        self.state.download_blob = denied

        status, output = self.run_tool(dry_run=True)

        self.assertEqual(status, convert_state.EXIT_INVALID)
        self.assertIn("status_code 403", output)
        self.assertIn("AuthorizationFailure", output)
        self.assertNotIn("secret", output)


class CommandLineTests(unittest.TestCase):
    def test_file_mode_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "state.json")
            Path(path).write_text(json.dumps(legacy_state()))
            out = io.StringIO()
            with patch("sys.stdout", out):
                self.assertEqual(convert_state.main(["--file", path, "--dry-run"]), 0)
                self.assertEqual(convert_state.main(["--file", path]), 0)
            self.assertEqual(
                StateStore(path).all(),
                convert_state.convert(legacy_state()).document["vms"],
            )

    def test_blob_mode_needs_container_and_blob(self):
        with self.assertRaises(SystemExit):
            convert_state.main(["--account-url", "https://example.invalid"])


if __name__ == "__main__":
    unittest.main()
