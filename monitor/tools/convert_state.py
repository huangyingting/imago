#!/usr/bin/env python3
"""One-time conversion of the unversioned monitor state to schema version 1.

DELETE this tool, its tests, and .github/workflows/convert-monitor-state.yml
after the single production run. It is not part of the Function package or
the local daemon.

The monitor used to store a bare JSON object of VM key -> VM record and filled
missing fields on every read: VM records from ``DEFAULT_VM_STATE`` and service
records from ``cleared_recovery_state()``. This tool writes that same view as
``{"schema_version": 1, "vms": {...}}``, so the new strict reader sees exactly
what the old monitor saw. Every stored value, including the operator latches
(``permanently_disabled``, ``recovery_lockout`` and the per-service recovery
records), is kept as is. Fields that no code reads are dropped and listed.

The summary names no VM: VMs and services appear as indices, because VM keys
contain subscription and resource-group identifiers.

Exit status: 0 converted, already current, or no state; 1 invalid state or
I/O failure; 75 the state changed while converting (nothing written, rerun).

Function state: .github/workflows/convert-monitor-state.yml runs this tool.
Local daemon state: stop imago-monitor, unified-monitor-gateway and
imago-queue-stop first, run this tool from the new checkout with the daemon's
virtual environment and ``--file <global.state_file>`` (``--dry-run`` first),
then install the new code and start the services again. The original is kept
beside the state with the suffix ``.unversioned-backup``.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import stat
import sys
import tempfile
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, TextIO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from durability import fsync_directory  # noqa: E402
from state_store import (  # noqa: E402
    DEFAULT_VM_STATE,
    STATE_SCHEMA_VERSION,
    StateStoreError,
    cleared_recovery_state,
    state_document,
    validate_state_data,
)

try:
    import fcntl
except ImportError:  # pragma: no cover - the local daemon runs on Linux
    fcntl = None

EXIT_INVALID = 1
EXIT_CONFLICT = 75
BACKUP_SUFFIX = ".unversioned-backup"


class ConversionError(RuntimeError):
    """The state cannot be converted; nothing was written."""


class ConcurrentChangeError(ConversionError):
    """The state changed between reading and writing; nothing was written."""


@dataclass
class ServiceReport:
    filled: list[str]
    dropped: list[str]


@dataclass
class VmReport:
    filled: list[str]
    dropped: list[str]
    latches: list[str]
    services: list[ServiceReport] = field(default_factory=list)
    recovery_used: int = 0
    service_lockouts: int = 0


@dataclass
class Conversion:
    already_current: bool
    document: dict[str, Any] | None
    vms: list[VmReport]


def _convert_service(stored: dict[str, Any]) -> tuple[dict[str, Any], ServiceReport]:
    defaults = cleared_recovery_state()
    converted = {key: stored.get(key, default) for key, default in defaults.items()}
    report = ServiceReport(
        filled=sorted(set(defaults) - set(stored)),
        dropped=sorted(set(stored) - set(defaults)),
    )
    return converted, report


def _convert_vm(stored: dict[str, Any]) -> tuple[dict[str, Any], VmReport]:
    converted = {
        key: copy.deepcopy(stored.get(key, default))
        for key, default in DEFAULT_VM_STATE.items()
    }
    report = VmReport(
        filled=sorted(set(DEFAULT_VM_STATE) - set(stored)),
        dropped=sorted(set(stored) - set(DEFAULT_VM_STATE)),
        latches=[
            name for name in ("permanently_disabled", "recovery_lockout")
            if converted[name] is True
        ],
    )
    services = converted["service_states"]
    if not isinstance(services, dict):
        raise ConversionError("a VM has service_states that is not an object")
    converted_services = {}
    for name in sorted(services):
        if not isinstance(services[name], dict):
            raise ConversionError("a VM has a service state that is not an object")
        service, service_report = _convert_service(services[name])
        converted_services[name] = service
        report.services.append(service_report)
        report.recovery_used += service["cloud_recovery_issued"] is True
        report.service_lockouts += service["recovery_lockout"] is True
    converted["service_states"] = converted_services
    return converted, report


def _validate_masked(document: dict[str, Any], source: str) -> None:
    """Validate with VM keys replaced by indices so errors name no resource."""
    vms = document.get("vms")
    if isinstance(vms, dict):
        document = {**document, "vms": {
            f"#{index}": vms[key] for index, key in enumerate(sorted(vms), 1)
        }}
    validate_state_data(document, source)


def convert(document: Any) -> Conversion:
    """Convert one stored document, or confirm it is already current."""
    if not isinstance(document, dict):
        raise ConversionError("the state document is not a JSON object")
    if "schema_version" in document:
        try:
            _validate_masked(document, "State")
        except StateStoreError as exc:
            raise ConversionError(f"versioned state is not valid: {exc}") from exc
        return Conversion(True, None, [_report_current(vm) for _, vm in sorted(
            document["vms"].items())])
    if any(not isinstance(vm_key, str) or not vm_key for vm_key in document):
        raise ConversionError("the state contains an invalid VM key")
    vms: dict[str, Any] = {}
    reports = []
    for vm_key in sorted(document):
        stored = document[vm_key]
        if not isinstance(stored, dict):
            raise ConversionError("the state contains an invalid VM state entry")
        vms[vm_key], report = _convert_vm(stored)
        reports.append(report)
    converted = state_document(vms)
    try:
        _validate_masked(converted, "Converted state")
    except StateStoreError as exc:
        raise ConversionError(f"the stored values are not valid: {exc}") from exc
    _check_preserved(document, vms)
    return Conversion(False, converted, reports)


def _report_current(vm: dict[str, Any]) -> VmReport:
    services = vm["service_states"].values()
    return VmReport(
        filled=[], dropped=[],
        latches=[name for name in ("permanently_disabled", "recovery_lockout") if vm[name]],
        services=[ServiceReport([], []) for _ in services],
        recovery_used=sum(service["cloud_recovery_issued"] for service in services),
        service_lockouts=sum(service["recovery_lockout"] for service in services),
    )


def _check_preserved(original: dict[str, Any], vms: dict[str, Any]) -> None:
    """Fail unless every stored field the monitor reads kept its exact value."""
    if set(original) != set(vms):
        raise ConversionError("conversion changed the set of VMs")
    for vm_key, stored in original.items():
        for key in set(stored) & set(DEFAULT_VM_STATE) - {"service_states"}:
            if vms[vm_key][key] != stored[key]:
                raise ConversionError("conversion changed a stored VM field")
        for name, service in stored.get("service_states", {}).items():
            converted = vms[vm_key]["service_states"][name]
            for key in set(service) & set(converted):
                if converted[key] != service[key]:
                    raise ConversionError("conversion changed a stored service field")


def serialize(document: dict[str, Any]) -> bytes:
    """Serialize exactly as the state stores do."""
    return json.dumps(document, indent=2, sort_keys=True).encode("utf-8")


class FileTarget:
    """A local daemon state file, converted under the store's own file lock."""

    kind = "local file"

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self.backup_path = self.path + BACKUP_SUFFIX

    @contextmanager
    def session(self) -> Iterator[None]:
        lock_path = f"{self.path}.lock"
        descriptor = os.open(
            lock_path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600,
        )
        with os.fdopen(descriptor, "a+b") as lock_file:
            if not stat.S_ISREG(os.fstat(lock_file.fileno()).st_mode):
                raise ConversionError("the state lock is not a regular file")
            if os.geteuid() == 0:
                # Keep the lock usable by the daemon's account, as the store does.
                owner = os.stat(
                    self.path if os.path.exists(self.path)
                    else os.path.dirname(self.path)
                )
                os.fchown(lock_file.fileno(), owner.st_uid, owner.st_gid)
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def read(self) -> tuple[bytes | None, Any]:
        try:
            with open(self.path, "rb") as handle:
                return handle.read(), None
        except FileNotFoundError:
            return None, None

    def write(self, payload: bytes, _token: Any, original: bytes) -> None:
        current, _ = self.read()
        if current != original:
            raise ConcurrentChangeError("the state file changed while converting")
        _write_backup_file(self.backup_path, original)
        directory = os.path.dirname(self.path)
        owner = os.stat(self.path)
        descriptor, temporary = tempfile.mkstemp(
            dir=directory, prefix=".state-", suffix=".tmp",
        )
        try:
            with os.fdopen(descriptor, "wb") as handle:
                if os.geteuid() == 0:
                    os.fchown(handle.fileno(), owner.st_uid, owner.st_gid)
                os.fchmod(handle.fileno(), stat.S_IMODE(owner.st_mode))
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
            fsync_directory(directory)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)


def _write_backup_file(path: str, original: bytes) -> None:
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        with open(path, "rb") as handle:
            if handle.read() != original:
                raise ConversionError(
                    "a different backup of the unversioned state already exists"
                ) from None
        return
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(original)
        handle.flush()
        os.fsync(handle.fileno())
    fsync_directory(os.path.dirname(path))


class BlobTarget:
    """The Function's state blob, replaced only if its ETag is unchanged."""

    kind = "blob"

    def __init__(self, blob_client: Any, backup_client: Any):
        self.blob_client = blob_client
        self.backup_client = backup_client

    def session(self):
        return nullcontext()

    def read(self) -> tuple[bytes | None, Any]:
        from azure.core.exceptions import ResourceNotFoundError

        try:
            downloader = self.blob_client.download_blob()
        except ResourceNotFoundError:
            return None, None
        return downloader.readall(), downloader.properties.etag

    def write(self, payload: bytes, etag: Any, original: bytes) -> None:
        from azure.core import MatchConditions
        from azure.core.exceptions import ResourceExistsError, ResourceModifiedError
        from azure.storage.blob import ContentSettings

        settings = ContentSettings(content_type="application/json")
        try:
            self.backup_client.upload_blob(
                original, overwrite=False, content_settings=settings,
            )
        except ResourceExistsError:
            if self.backup_client.download_blob().readall() != original:
                raise ConversionError(
                    "a different backup of the unversioned state already exists"
                ) from None
        try:
            self.blob_client.upload_blob(
                payload, overwrite=True, etag=etag,
                match_condition=MatchConditions.IfNotModified,
                content_settings=settings,
            )
        except ResourceModifiedError as exc:
            raise ConcurrentChangeError(
                "the state blob changed while converting"
            ) from exc


def print_summary(conversion: Conversion, target_kind: str, out: TextIO) -> None:
    state = (
        f"schema version {STATE_SCHEMA_VERSION}" if conversion.already_current
        else "unversioned"
    )
    print(f"Source: {target_kind}, {state}", file=out)
    print(f"VMs: {len(conversion.vms)}", file=out)
    for index, vm in enumerate(conversion.vms, 1):
        parts = [
            "filled " + (", ".join(vm.filled) or "none"),
            "dropped " + (", ".join(vm.dropped) or "none"),
            "latches " + (", ".join(vm.latches) or "none"),
            f"services {len(vm.services)} (recovery used {vm.recovery_used}, "
            f"locked out {vm.service_lockouts})",
        ]
        for service_index, service in enumerate(vm.services, 1):
            if service.filled or service.dropped:
                parts.append(
                    f"service #{service_index} filled "
                    f"{', '.join(service.filled) or 'none'}, dropped "
                    f"{', '.join(service.dropped) or 'none'}"
                )
        print(f"VM #{index}: " + "; ".join(parts), file=out)
    print(
        "Totals: "
        f"{sum(bool(vm.filled or vm.dropped or any(s.filled or s.dropped for s in vm.services)) for vm in conversion.vms)} VMs change shape; "
        f"permanently_disabled {sum('permanently_disabled' in vm.latches for vm in conversion.vms)}, "
        f"recovery_lockout {sum('recovery_lockout' in vm.latches for vm in conversion.vms)}, "
        f"services with recovery used {sum(vm.recovery_used for vm in conversion.vms)}, "
        f"service lockouts {sum(vm.service_lockouts for vm in conversion.vms)}",
        file=out,
    )


def run(target: Any, *, dry_run: bool, out: TextIO | None = None) -> int:
    """Convert one target; return the process exit status."""
    out = out or sys.stdout
    try:
        with target.session():
            original, token = target.read()
            if original is None:
                print(
                    f"Source: {target.kind}, absent. The monitor starts it empty "
                    "at the current version; nothing to convert.",
                    file=out,
                )
                return 0
            try:
                document = json.loads(original.decode("utf-8"))
            except (UnicodeError, json.JSONDecodeError) as exc:
                raise ConversionError(f"the state is not JSON: {exc}") from exc
            conversion = convert(document)
            print_summary(conversion, target.kind, out)
            if conversion.already_current:
                print("Already at the current version; nothing to do.", file=out)
                return 0
            if dry_run:
                print("Dry run; nothing written.", file=out)
                return 0
            target.write(serialize(conversion.document), token, original)
            print(
                f"Converted to schema version {STATE_SCHEMA_VERSION}; the original "
                f"is kept beside it with the suffix {BACKUP_SUFFIX}.",
                file=out,
            )
            return 0
    except ConcurrentChangeError as exc:
        print(f"Not converted: {exc}. Nothing was written; rerun.", file=out)
        return EXIT_CONFLICT
    except ConversionError as exc:
        print(f"Not converted: {exc}. Nothing was written.", file=out)
        return EXIT_INVALID
    except Exception as exc:  # noqa: BLE001 - report codes, never resource names
        details = ", ".join(
            f"{name} {value}" for name in ("status_code", "error_code")
            if (value := getattr(exc, name, None)) is not None
        )
        print(
            f"Not converted: {type(exc).__name__}"
            f"{f' ({details})' if details else ''}. Nothing was written.",
            file=out,
        )
        return EXIT_INVALID


def blob_target(account_url: str, container: str, blob: str) -> BlobTarget:
    from azure.identity import DefaultAzureCredential
    from azure.storage.blob import BlobClient

    # The workflow signs in with the Azure CLI; an operator can use az login.
    credential = DefaultAzureCredential(exclude_managed_identity_credential=True)

    def client(name: str) -> BlobClient:
        return BlobClient(
            account_url=account_url, container_name=container,
            blob_name=name, credential=credential,
        )

    return BlobTarget(client(blob), client(blob + BACKUP_SUFFIX))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", help="local daemon state file (global.state_file)")
    source.add_argument("--account-url", help="state storage account Blob endpoint")
    parser.add_argument("--container", help="state container (with --account-url)")
    parser.add_argument("--blob", help="state blob name (with --account-url)")
    parser.add_argument(
        "--dry-run", action="store_true", help="print the summary and write nothing",
    )
    args = parser.parse_args(argv)
    if args.account_url and not (args.container and args.blob):
        parser.error("--account-url needs --container and --blob")
    if args.file and (args.container or args.blob):
        parser.error("--container and --blob apply only to --account-url")
    target = (
        FileTarget(args.file) if args.file
        else blob_target(args.account_url, args.container, args.blob)
    )
    return run(target, dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
