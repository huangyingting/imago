"""Durable one-shot guest command records and the local file backend."""
from __future__ import annotations

import copy
import json
import os
import tempfile
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Protocol

from durability import fsync_directory

try:
    import fcntl
except ImportError:  # pragma: no cover - local service runtime is Linux
    fcntl = None


COMMAND_SCHEMA_VERSION = 2
LEGACY_COMMAND_SCHEMA_VERSION = 1
COMMAND_STATUSES = frozenset(
    {
        "pending",
        "dispatching",
        "succeeded",
        "failed",
        "indeterminate",
        "cancelled",
        "expired",
    }
)
TERMINAL_COMMAND_STATUSES = frozenset(
    {"succeeded", "failed", "indeterminate", "cancelled", "expired"}
)
_COMMAND_ID_LENGTH = 36
_MAX_OUTPUT_LENGTH = 32768
_COMMAND_IDEMPOTENCY_NAMESPACE = uuid.UUID(
    "ada82838-2fc9-4db0-9d88-a48a49360632"
)


def _running_as_root() -> bool:
    get_effective_user_id = getattr(os, "geteuid", None)
    return get_effective_user_id is not None and get_effective_user_id() == 0


class CommandStoreError(RuntimeError):
    """Raised when durable guest command state cannot be read or written."""


class CommandValidationError(CommandStoreError):
    """Raised when a command record or request is invalid."""


class CommandStoreConflictError(CommandStoreError):
    """Raised when a command changed before a conditional update."""


class CommandNotFoundError(CommandStoreError):
    """Raised when a command ID does not exist."""


class CommandStore(Protocol):
    def submit(
        self,
        vm_name: str,
        action: str,
        *,
        vm_resource_id: str,
        service_name: str | None = None,
        reason: str,
        requested_at: str,
        requested_by: str,
        expires_at: str,
        idempotency_key: str | None = None,
    ) -> Dict[str, Any]: ...

    def get(self, command_id: str) -> Dict[str, Any]: ...

    def list(
        self,
        *,
        vm_name: str | None = None,
        statuses: Iterable[str] | None = None,
        limit: int | None = 100,
    ) -> list[Dict[str, Any]]: ...

    def mark_dispatching(
        self, command_id: str, dispatched_at: str
    ) -> Dict[str, Any]: ...

    def complete(
        self,
        command_id: str,
        *,
        status: str,
        completed_at: str,
        exit_code: int | None = None,
        stdout: str = "",
        stderr: str = "",
        stdout_truncated: bool = False,
        stderr_truncated: bool = False,
        error: str | None = None,
    ) -> Dict[str, Any]: ...

    def cancel(self, command_id: str, completed_at: str) -> Dict[str, Any]: ...

    def prune(self, completed_before: str) -> int: ...


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _required_text(
    value: Any,
    field: str,
    *,
    maximum_length: int,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CommandValidationError(f"{field} must be a non-empty string")
    normalized = value.strip()
    if len(normalized) > maximum_length:
        raise CommandValidationError(
            f"{field} must be at most {maximum_length} characters"
        )
    return normalized


def _optional_text(
    value: Any,
    field: str,
    *,
    maximum_length: int,
) -> str | None:
    if value is None:
        return None
    return _required_text(value, field, maximum_length=maximum_length)


def _timestamp(value: Any, field: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    normalized = _required_text(value, field, maximum_length=64)
    try:
        parsed = datetime.fromisoformat(normalized.replace("Z", "+00:00"))
    except ValueError as exc:
        raise CommandValidationError(f"{field} must be an ISO-8601 timestamp") from exc
    if parsed.utcoffset() is None:
        raise CommandValidationError(f"{field} must include a timezone")
    return normalized


def _valid_command_id(command_id: Any) -> str:
    if not isinstance(command_id, str) or len(command_id) != _COMMAND_ID_LENGTH:
        raise CommandValidationError("command_id must be a UUID")
    try:
        parsed = uuid.UUID(command_id)
    except ValueError as exc:
        raise CommandValidationError("command_id must be a UUID") from exc
    if str(parsed) != command_id:
        raise CommandValidationError("command_id must be a canonical UUID")
    return command_id


def validate_command_record(record: Any, source: str) -> Dict[str, Any]:
    if not isinstance(record, dict):
        raise CommandValidationError(f"{source} must contain a JSON object")
    schema_version = record.get("schema_version")
    if schema_version not in {
        LEGACY_COMMAND_SCHEMA_VERSION,
        COMMAND_SCHEMA_VERSION,
    }:
        raise CommandValidationError(
            f"{source}.schema_version must be "
            f"{LEGACY_COMMAND_SCHEMA_VERSION} or {COMMAND_SCHEMA_VERSION}"
        )
    vm_resource_id = (
        None
        if schema_version == LEGACY_COMMAND_SCHEMA_VERSION
        else _required_text(
            record.get("vm_resource_id"),
            f"{source}.vm_resource_id",
            maximum_length=1024,
        )
    )

    status = record.get("status")
    if status not in COMMAND_STATUSES:
        raise CommandValidationError(
            f"{source}.status must be one of {', '.join(sorted(COMMAND_STATUSES))}"
        )

    exit_code = record.get("exit_code")
    if exit_code is not None and (
        isinstance(exit_code, bool) or not isinstance(exit_code, int)
    ):
        raise CommandValidationError(f"{source}.exit_code must be an integer or null")

    dispatched_at = _timestamp(
        record.get("dispatched_at"),
        f"{source}.dispatched_at",
        optional=True,
    )
    completed_at = _timestamp(
        record.get("completed_at"),
        f"{source}.completed_at",
        optional=True,
    )
    stdout = str(record.get("stdout") or "")
    stderr = str(record.get("stderr") or "")
    stdout_truncated = record.get(
        "stdout_truncated", len(stdout) > _MAX_OUTPUT_LENGTH
    )
    stderr_truncated = record.get(
        "stderr_truncated", len(stderr) > _MAX_OUTPUT_LENGTH
    )
    if not isinstance(stdout_truncated, bool) or not isinstance(
        stderr_truncated, bool
    ):
        raise CommandValidationError(
            f"{source}.stdout_truncated and stderr_truncated must be boolean"
        )

    if status == "pending" and (
        dispatched_at is not None or completed_at is not None
    ):
        raise CommandValidationError(
            f"{source} pending command cannot have lifecycle timestamps"
        )
    if status == "dispatching" and (
        dispatched_at is None or completed_at is not None
    ):
        raise CommandValidationError(
            f"{source} dispatching command requires only dispatched_at"
        )
    if status in {"succeeded", "failed", "indeterminate"} and (
        dispatched_at is None or completed_at is None
    ):
        raise CommandValidationError(
            f"{source} executed command requires dispatch and completion timestamps"
        )
    if status in {"cancelled", "expired"} and completed_at is None:
        raise CommandValidationError(
            f"{source} {status} command requires completed_at"
        )
    if status == "succeeded" and exit_code != 0:
        raise CommandValidationError(
            f"{source} succeeded command requires exit_code 0"
        )

    return {
        "schema_version": schema_version,
        "id": _valid_command_id(record.get("id")),
        "vm_name": _required_text(
            record.get("vm_name"), f"{source}.vm_name", maximum_length=200
        ),
        "vm_resource_id": vm_resource_id,
        "action": _required_text(
            record.get("action"), f"{source}.action", maximum_length=100
        ),
        "service_name": _optional_text(
            record.get("service_name"),
            f"{source}.service_name",
            maximum_length=200,
        ),
        "reason": _required_text(
            record.get("reason"), f"{source}.reason", maximum_length=500
        ),
        "requested_at": _timestamp(record.get("requested_at"), f"{source}.requested_at"),
        "requested_by": _required_text(
            record.get("requested_by"),
            f"{source}.requested_by",
            maximum_length=200,
        ),
        "expires_at": _timestamp(record.get("expires_at"), f"{source}.expires_at"),
        "status": status,
        "dispatched_at": dispatched_at,
        "completed_at": completed_at,
        "exit_code": exit_code,
        "stdout": stdout[:_MAX_OUTPUT_LENGTH],
        "stderr": stderr[:_MAX_OUTPUT_LENGTH],
        "stdout_truncated": stdout_truncated or len(stdout) > _MAX_OUTPUT_LENGTH,
        "stderr_truncated": stderr_truncated or len(stderr) > _MAX_OUTPUT_LENGTH,
        "error": _optional_text(
            record.get("error"), f"{source}.error", maximum_length=2000
        ),
        "idempotency_key": _optional_text(
            record.get("idempotency_key"),
            f"{source}.idempotency_key",
            maximum_length=200,
        ),
    }


def new_command_record(
    vm_name: str,
    action: str,
    *,
    vm_resource_id: str,
    service_name: str | None = None,
    reason: str,
    requested_at: str,
    requested_by: str,
    expires_at: str,
    idempotency_key: str | None = None,
) -> Dict[str, Any]:
    normalized_idempotency_key = _optional_text(
        idempotency_key,
        "idempotency_key",
        maximum_length=200,
    )
    return validate_command_record(
        {
            "schema_version": COMMAND_SCHEMA_VERSION,
            "id": str(
                uuid.uuid5(
                    _COMMAND_IDEMPOTENCY_NAMESPACE,
                    normalized_idempotency_key,
                )
                if normalized_idempotency_key is not None
                else uuid.uuid4()
            ),
            "vm_name": vm_name,
            "vm_resource_id": vm_resource_id,
            "action": action,
            "service_name": service_name,
            "reason": reason,
            "requested_at": requested_at,
            "requested_by": requested_by,
            "expires_at": expires_at,
            "status": "pending",
            "dispatched_at": None,
            "completed_at": None,
            "exit_code": None,
            "stdout": "",
            "stderr": "",
            "stdout_truncated": False,
            "stderr_truncated": False,
            "error": None,
            "idempotency_key": normalized_idempotency_key,
        },
        "command",
    )


def _same_idempotent_command(
    existing: Dict[str, Any],
    candidate: Dict[str, Any],
) -> bool:
    return all(
        existing.get(field) == candidate.get(field)
        for field in (
            "id",
            "idempotency_key",
            "vm_name",
            "vm_resource_id",
            "action",
            "service_name",
            "reason",
            "requested_by",
        )
    )


def _updated_record(
    record: Dict[str, Any],
    *,
    expected_status: str,
    status: str,
    dispatched_at: str | None = None,
    completed_at: str | None = None,
    exit_code: int | None = None,
    stdout: str = "",
    stderr: str = "",
    stdout_truncated: bool = False,
    stderr_truncated: bool = False,
    error: str | None = None,
) -> Dict[str, Any]:
    if record["status"] != expected_status:
        raise CommandStoreConflictError(
            f"Command {record['id']} is {record['status']}, expected {expected_status}"
        )
    candidate = {
        **record,
        "status": status,
        "dispatched_at": dispatched_at or record.get("dispatched_at"),
        "completed_at": completed_at,
        "exit_code": exit_code,
        "stdout": stdout,
        "stderr": stderr,
        "stdout_truncated": stdout_truncated or len(stdout) > _MAX_OUTPUT_LENGTH,
        "stderr_truncated": stderr_truncated or len(stderr) > _MAX_OUTPUT_LENGTH,
        "error": error,
    }
    return validate_command_record(candidate, f"command {record['id']}")


class FileCommandStore:
    """Persist each guest command as one atomically replaced JSON file."""

    def __init__(self, directory: str):
        self.directory = os.path.abspath(directory)
        self._lock = threading.Lock()
        existed = os.path.isdir(self.directory)
        try:
            os.makedirs(self.directory, exist_ok=True)
            if not existed and _running_as_root():
                parent = os.stat(os.path.dirname(self.directory))
                os.chown(self.directory, parent.st_uid, parent.st_gid)
        except OSError as exc:
            raise CommandStoreError(
                f"Cannot create command directory {self.directory!r}: {exc}"
            ) from exc

    def _match_directory_owner(self, fd: int) -> None:
        if _running_as_root():
            owner = os.stat(self.directory)
            os.fchown(fd, owner.st_uid, owner.st_gid)

    @contextmanager
    def _locked(self):
        with self._lock:
            lock_path = os.path.join(self.directory, ".command-store.lock")
            try:
                fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o660)
                self._match_directory_owner(fd)
                with os.fdopen(fd, "a+b") as lock_file:
                    if fcntl is not None:
                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                    try:
                        yield
                    finally:
                        if fcntl is not None:
                            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            except OSError as exc:
                raise CommandStoreError(
                    f"Cannot lock command directory: {exc}"
                ) from exc

    def _path(self, command_id: str) -> str:
        return os.path.join(self.directory, f"{_valid_command_id(command_id)}.json")

    def _read(self, command_id: str) -> Dict[str, Any]:
        path = self._path(command_id)
        try:
            with open(path, encoding="utf-8") as source:
                payload = json.load(source)
        except FileNotFoundError as exc:
            raise CommandNotFoundError(f"Unknown command {command_id!r}") from exc
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise CommandStoreError(f"Cannot read command {command_id}: {exc}") from exc
        return validate_command_record(payload, f"Command file {path!r}")

    def _write(self, record: Dict[str, Any], *, create: bool = False) -> None:
        path = self._path(record["id"])
        try:
            payload = json.dumps(record, indent=2, sort_keys=True).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise CommandStoreError(f"Cannot serialize command: {exc}") from exc

        if create:
            try:
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                self._match_directory_owner(fd)
                with os.fdopen(fd, "wb") as output:
                    output.write(payload)
                    output.flush()
                    os.fsync(output.fileno())
                fsync_directory(self.directory)
                return
            except FileExistsError as exc:
                raise CommandStoreConflictError(
                    f"Command {record['id']} already exists"
                ) from exc
            except OSError as exc:
                raise CommandStoreError(f"Cannot create command file: {exc}") from exc

        try:
            fd, temporary = tempfile.mkstemp(
                dir=self.directory, prefix=".command-", suffix=".tmp"
            )
            self._match_directory_owner(fd)
            with os.fdopen(fd, "wb") as output:
                output.write(payload)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, path)
            fsync_directory(self.directory)
        except OSError as exc:
            raise CommandStoreError(f"Cannot update command file: {exc}") from exc
        finally:
            if "temporary" in locals() and os.path.exists(temporary):
                try:
                    os.unlink(temporary)
                except OSError:
                    pass

    def submit(
        self,
        vm_name: str,
        action: str,
        *,
        vm_resource_id: str,
        service_name: str | None = None,
        reason: str,
        requested_at: str,
        requested_by: str,
        expires_at: str,
        idempotency_key: str | None = None,
    ) -> Dict[str, Any]:
        record = new_command_record(
            vm_name,
            action,
            vm_resource_id=vm_resource_id,
            service_name=service_name,
            reason=reason,
            requested_at=requested_at,
            requested_by=requested_by,
            expires_at=expires_at,
            idempotency_key=idempotency_key,
        )
        with self._locked():
            try:
                self._write(record, create=True)
            except CommandStoreConflictError:
                if idempotency_key is None:
                    raise
                existing = self._read(record["id"])
                if not _same_idempotent_command(existing, record):
                    raise CommandStoreConflictError(
                        "Idempotency key was already used for a different command"
                    )
                return copy.deepcopy(existing)
        return copy.deepcopy(record)

    def get(self, command_id: str) -> Dict[str, Any]:
        with self._locked():
            return copy.deepcopy(self._read(command_id))

    def list(
        self,
        *,
        vm_name: str | None = None,
        statuses: Iterable[str] | None = None,
        limit: int | None = 100,
    ) -> list[Dict[str, Any]]:
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0
        ):
            raise CommandValidationError("limit must be a positive integer")
        status_filter = set(statuses) if statuses is not None else None
        if status_filter is not None and not status_filter <= COMMAND_STATUSES:
            raise CommandValidationError("statuses contains an invalid command status")
        records = []
        with self._locked():
            try:
                names = [
                    name
                    for name in os.listdir(self.directory)
                    if name.endswith(".json") and not name.startswith(".")
                ]
            except OSError as exc:
                raise CommandStoreError(
                    f"Cannot list command directory: {exc}"
                ) from exc
            for name in names:
                command_id = name[:-5]
                record = self._read(command_id)
                if vm_name is not None and record["vm_name"] != vm_name:
                    continue
                if status_filter is not None and record["status"] not in status_filter:
                    continue
                records.append(record)
        records.sort(key=lambda item: (item["requested_at"], item["id"]), reverse=True)
        selected = records if limit is None else records[:limit]
        return copy.deepcopy(selected)

    def mark_dispatching(
        self, command_id: str, dispatched_at: str
    ) -> Dict[str, Any]:
        with self._locked():
            record = self._read(command_id)
            updated = _updated_record(
                record,
                expected_status="pending",
                status="dispatching",
                dispatched_at=dispatched_at,
            )
            self._write(updated)
        return copy.deepcopy(updated)

    def complete(
        self,
        command_id: str,
        *,
        status: str,
        completed_at: str,
        exit_code: int | None = None,
        stdout: str = "",
        stderr: str = "",
        stdout_truncated: bool = False,
        stderr_truncated: bool = False,
        error: str | None = None,
    ) -> Dict[str, Any]:
        if status not in {"succeeded", "failed", "indeterminate", "expired"}:
            raise CommandValidationError("invalid command completion status")
        with self._locked():
            record = self._read(command_id)
            expected = "pending" if status == "expired" else "dispatching"
            updated = _updated_record(
                record,
                expected_status=expected,
                status=status,
                completed_at=completed_at,
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
                stdout_truncated=stdout_truncated,
                stderr_truncated=stderr_truncated,
                error=error,
            )
            self._write(updated)
        return copy.deepcopy(updated)

    def cancel(self, command_id: str, completed_at: str) -> Dict[str, Any]:
        with self._locked():
            record = self._read(command_id)
            updated = _updated_record(
                record,
                expected_status="pending",
                status="cancelled",
                completed_at=completed_at,
            )
            self._write(updated)
        return copy.deepcopy(updated)

    def prune(self, completed_before: str) -> int:
        cutoff = parse_timestamp(
            _timestamp(completed_before, "completed_before") or completed_before
        )
        removed = 0
        with self._locked():
            try:
                names = [
                    name
                    for name in os.listdir(self.directory)
                    if name.endswith(".json") and not name.startswith(".")
                ]
            except OSError as exc:
                raise CommandStoreError(
                    f"Cannot list command directory: {exc}"
                ) from exc
            for name in names:
                record = self._read(name[:-5])
                completed_at = record.get("completed_at")
                if (
                    record["status"] in TERMINAL_COMMAND_STATUSES
                    and completed_at is not None
                    and parse_timestamp(completed_at) < cutoff
                ):
                    try:
                        os.unlink(self._path(record["id"]))
                        fsync_directory(self.directory)
                    except OSError as exc:
                        raise CommandStoreError(
                            f"Cannot remove command {record['id']}: {exc}"
                        ) from exc
                    removed += 1
        return removed
