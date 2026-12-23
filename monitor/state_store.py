"""Simple file-backed, lock-protected JSON state store.

The stored document is ``{"schema_version": STATE_SCHEMA_VERSION, "vms":
{...}}``. Readers accept only the current version and complete records: every
VM record has every ``DEFAULT_VM_STATE`` field and every service record has
every ``cleared_recovery_state()`` field. A VM without a record starts from
``DEFAULT_VM_STATE``; a service without a record has no incident.

Tracks per-VM mutable state, keyed by the stable Azure VM key, that must
survive restarts of the monitor process itself:
  - service_states: per-service recovery incidents. Each records whether Azure
    already granted the incident its one reset-and-restart attempt
    (cloud_recovery_issued), when that recovery started (recovery_started_at),
    and whether the service is locked out (recovery_lockout and its reason).
  - recovery_lockout: blocks auto-start after a service recovery also fails.
  - recovery_lockout_reason: operator-facing explanation for the lockout.
  - recovery_reset_token_hash: last applied config reset generation.
  - permanently_disabled: True once imago is confirmed to not be doing real
    work; such a VM is never auto-started again until an operator clears
    the flag.
  - last_power_state: last observed Azure power state, used to detect
    "unexpected" stops (i.e. not ones we caused ourselves).
  - stopped_by_monitor: True when the monitor itself stopped the VM (so a
    subsequent "VM is stopped" observation isn't treated as an unexpected
    shutdown that needs to be raised again).
"""
from __future__ import annotations

import copy
import json
import os
import stat
import tempfile
import threading
from contextlib import contextmanager
from typing import Any, Callable, Dict

from control_store import CONTROL_MODES
from durability import fsync_directory

try:
    import fcntl
except ImportError:  # pragma: no cover - local service runtime is Linux
    fcntl = None


class StateStoreError(RuntimeError):
    """Raised when durable monitor state cannot be loaded or saved."""


def _running_as_root() -> bool:
    get_effective_user_id = getattr(os, "geteuid", None)
    return get_effective_user_id is not None and get_effective_user_id() == 0


STATE_SCHEMA_VERSION = 1

DEFAULT_VM_STATE: Dict[str, Any] = {
    "recovery_lockout": False,
    "recovery_lockout_reason": None,
    "recovery_reset_token_hash": None,
    "permanently_disabled": False,
    "disabled_reason": None,
    "last_power_state": None,
    "stopped_by_monitor": False,
    "start_retry_pending": False,
    "start_retry_attempts": 0,
    "start_retry_last_attempt_at": None,
    "start_retry_error_code": None,
    "start_retry_error_message": None,
    "control_generation_applied": 0,
    "control_mode_applied": "managed",
    "control_applied_at": None,
    "service_states": {},
}


def cleared_recovery_state() -> Dict[str, Any]:
    """Return one service's recovery state without an incident."""
    return {
        "cloud_recovery_issued": False,
        "recovery_started_at": None,
        "recovery_lockout": False,
        "recovery_lockout_reason": None,
    }


VM_STATE_FIELDS = frozenset(DEFAULT_VM_STATE)
SERVICE_STATE_FIELDS = frozenset(cleared_recovery_state())


def cleared_all_recovery_state() -> Dict[str, Any]:
    """Return VM fields that clear every service incident and the lockout."""
    return {
        "recovery_lockout": False,
        "recovery_lockout_reason": None,
        "service_states": {},
    }


def cleared_start_retry_state() -> Dict[str, Any]:
    """Return fields that clear an outstanding VM start intent."""
    return {
        "start_retry_pending": False,
        "start_retry_attempts": 0,
        "start_retry_last_attempt_at": None,
        "start_retry_error_code": None,
        "start_retry_error_message": None,
    }


def state_document(vms: Dict[str, Any]) -> Dict[str, Any]:
    """Return the stored document for a mapping of VM key to VM state."""
    return {"schema_version": STATE_SCHEMA_VERSION, "vms": vms}


def validate_state_data(data: Any, source: str) -> Dict[str, Any]:
    """Validate a stored state document and return its VM states."""
    if not isinstance(data, dict):
        raise StateStoreError(f"{source} must contain a JSON object")
    if data.get("schema_version") != STATE_SCHEMA_VERSION:
        raise StateStoreError(
            f"{source}.schema_version must be {STATE_SCHEMA_VERSION}"
        )
    if set(data) != {"schema_version", "vms"}:
        raise StateStoreError(f"{source} must contain only schema_version and vms")
    vms = data["vms"]
    if not isinstance(vms, dict) or any(
        not isinstance(vm_key, str) or not vm_key or not isinstance(vm_state, dict)
        for vm_key, vm_state in vms.items()
    ):
        raise StateStoreError(f"{source} contains an invalid VM state entry")
    for vm_key, vm_state in vms.items():
        _validate_vm_state(vm_state, f"{source} VM {vm_key!r}")
    return vms


def _require_fields(
    state: Dict[str, Any],
    fields: frozenset[str],
    source: str,
) -> None:
    missing = sorted(fields - set(state))
    if missing:
        raise StateStoreError(f"{source} is missing {', '.join(missing)}")
    unknown = sorted(set(state) - fields)
    if unknown:
        raise StateStoreError(f"{source} has unknown fields {', '.join(unknown)}")


def _validate_bool_fields(
    state: Dict[str, Any],
    fields: tuple[str, ...],
    source: str,
) -> None:
    for field in fields:
        if not isinstance(state[field], bool):
            raise StateStoreError(f"{source}.{field} must be boolean")


def _validate_non_negative_int_fields(
    state: Dict[str, Any],
    fields: tuple[str, ...],
    source: str,
) -> None:
    for field in fields:
        value = state[field]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise StateStoreError(
                f"{source}.{field} must be a non-negative integer"
            )


def _validate_optional_number_fields(
    state: Dict[str, Any],
    fields: tuple[str, ...],
    source: str,
) -> None:
    for field in fields:
        value = state[field]
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, float))
        ):
            raise StateStoreError(f"{source}.{field} must be a number or null")


def _validate_optional_text_fields(
    state: Dict[str, Any],
    fields: tuple[str, ...],
    source: str,
) -> None:
    for field in fields:
        value = state[field]
        if value is not None and not isinstance(value, str):
            raise StateStoreError(f"{source}.{field} must be a string or null")


def _validate_service_state(state: Dict[str, Any], source: str) -> None:
    _require_fields(state, SERVICE_STATE_FIELDS, source)
    _validate_bool_fields(
        state,
        ("cloud_recovery_issued", "recovery_lockout"),
        source,
    )
    _validate_optional_number_fields(state, ("recovery_started_at",), source)
    _validate_optional_text_fields(
        state,
        ("recovery_lockout_reason",),
        source,
    )


def _validate_vm_state(state: Dict[str, Any], source: str) -> None:
    _require_fields(state, VM_STATE_FIELDS, source)
    _validate_bool_fields(
        state,
        (
            "recovery_lockout",
            "permanently_disabled",
            "stopped_by_monitor",
            "start_retry_pending",
        ),
        source,
    )
    _validate_non_negative_int_fields(
        state,
        (
            "start_retry_attempts",
            "control_generation_applied",
        ),
        source,
    )
    _validate_optional_number_fields(
        state,
        (
            "start_retry_last_attempt_at",
            "control_applied_at",
        ),
        source,
    )
    _validate_optional_text_fields(
        state,
        (
            "recovery_lockout_reason",
            "recovery_reset_token_hash",
            "disabled_reason",
            "last_power_state",
            "start_retry_error_code",
            "start_retry_error_message",
        ),
        source,
    )
    if state["control_mode_applied"] not in CONTROL_MODES:
        raise StateStoreError(
            f"{source}.control_mode_applied must be managed, observe, or suspended"
        )
    service_states = state["service_states"]
    if not isinstance(service_states, dict) or any(
        not isinstance(service_name, str)
        or not service_name
        or not isinstance(service_state, dict)
        for service_name, service_state in service_states.items()
    ):
        raise StateStoreError(f"{source} contains invalid service state")
    for service_name, service_state in service_states.items():
        _validate_service_state(
            service_state,
            f"{source} service {service_name!r}",
        )


class BaseStateStore:
    """Shared thread-safe behavior for durable state backends."""

    def __init__(self, data: Dict[str, Any]):
        self._data = data
        self._lock = threading.Lock()

    def _save(self) -> None:
        raise NotImplementedError

    def _serialized(self) -> str:
        return json.dumps(state_document(self._data), indent=2, sort_keys=True)

    def get_vm_state(self, vm_key: str) -> Dict[str, Any]:
        with self._lock:
            return _vm_state(self._data, vm_key)

    def update_vm_state(self, vm_key: str, **kwargs: Any) -> None:
        with self._lock:
            candidate = copy.deepcopy(self._data)
            _apply_update(candidate, vm_key, kwargs)
            self._commit(candidate)

    def mutate_vm_state(
        self,
        vm_key: str,
        mutator: Callable[[Dict[str, Any]], bool],
    ) -> bool:
        """Atomically inspect and conditionally update one VM state."""
        with self._lock:
            candidate = copy.deepcopy(self._data)
            state = _vm_state(candidate, vm_key)
            if not mutator(state):
                return False
            candidate[vm_key] = state
            self._commit(candidate)
            return True

    def _commit(self, candidate: Dict[str, Any]) -> None:
        validate_state_data(state_document(candidate), "Monitor state")
        previous = self._data
        self._data = candidate
        try:
            self._save()
        except BaseException:
            self._data = previous
            raise

    def all(self) -> Dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data)


def _vm_state(vms: Dict[str, Any], vm_key: str) -> Dict[str, Any]:
    """Return a copy of one VM's state, or the initial state of a new VM."""
    return copy.deepcopy(vms.get(vm_key, DEFAULT_VM_STATE))


def _apply_update(
    vms: Dict[str, Any],
    vm_key: str,
    updates: Dict[str, Any],
) -> None:
    vms[vm_key] = {**_vm_state(vms, vm_key), **updates}


class VmStateView:
    """One VM's durable state in a store, addressed by its stable VM key."""

    def __init__(self, store: Any, key: str):
        self.store = store
        self.key = key

    def get(self) -> Dict[str, Any]:
        return self.store.get_vm_state(self.key)

    def update(self, **kwargs: Any) -> None:
        self.store.update_vm_state(self.key, **kwargs)

    def mutate(self, mutator: Callable[[Dict[str, Any]], bool]) -> bool:
        return self.store.mutate_vm_state(self.key, mutator)


class StateStore(BaseStateStore):
    """Thread- and process-safe local JSON state store."""

    def __init__(self, path: str):
        self.path = path
        directory = os.path.dirname(os.path.abspath(path)) or "."
        try:
            os.makedirs(directory, exist_ok=True)
        except OSError as exc:
            raise StateStoreError(
                f"Cannot create state directory {directory!r}: {exc}"
            ) from exc

        self._lock_path = f"{os.path.abspath(path)}.lock"
        data, upgraded = self._read()
        super().__init__(data)
        if upgraded:
            # One release only: write the upgraded state under the file lock.
            with self._lock, self._file_locked():
                current, _ = self._read()
                self._data = current
                self._save()

    def _load(self) -> Dict[str, Any]:
        return self._read()[0]

    def _read(self) -> tuple[Dict[str, Any], bool]:
        if not os.path.exists(self.path):
            return {}, False
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise StateStoreError(
                f"Cannot load state file {self.path!r}: {exc}"
            ) from exc
        # One release only: the caller writes the versioned form back.
        from state_upgrade import upgrade

        data, upgraded = upgrade(data)
        return validate_state_data(data, f"State file {self.path!r}"), upgraded

    def _ownership_source(self) -> os.stat_result:
        try:
            return os.stat(self.path)
        except FileNotFoundError:
            return os.stat(os.path.dirname(os.path.abspath(self.path)) or ".")

    def _preserve_owner(self, descriptor: int) -> None:
        if _running_as_root():
            owner = self._ownership_source()
            os.fchown(descriptor, owner.st_uid, owner.st_gid)

    @contextmanager
    def _file_locked(self):
        try:
            descriptor = os.open(
                self._lock_path,
                os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
            with os.fdopen(descriptor, "a+b") as lock_file:
                if not stat.S_ISREG(os.fstat(lock_file.fileno()).st_mode):
                    raise StateStoreError(
                        f"State lock is not a regular file: {self._lock_path!r}"
                    )
                self._preserve_owner(lock_file.fileno())
                if fcntl is not None:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    if fcntl is not None:
                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        except OSError as exc:
            raise StateStoreError(
                f"Cannot lock state file {self.path!r}: {exc}"
            ) from exc

    def get_vm_state(self, vm_key: str) -> Dict[str, Any]:
        with self._lock, self._file_locked():
            self._data = self._load()
            return _vm_state(self._data, vm_key)

    def update_vm_state(self, vm_key: str, **kwargs: Any) -> None:
        with self._lock, self._file_locked():
            current = self._load()
            _apply_update(current, vm_key, kwargs)
            self._commit(current)

    def mutate_vm_state(
        self,
        vm_key: str,
        mutator: Callable[[Dict[str, Any]], bool],
    ) -> bool:
        with self._lock, self._file_locked():
            current = self._load()
            self._data = current
            state = _vm_state(current, vm_key)
            if not mutator(state):
                return False
            candidate = copy.deepcopy(current)
            candidate[vm_key] = state
            self._commit(candidate)
            return True

    def all(self) -> Dict[str, Any]:
        with self._lock, self._file_locked():
            self._data = self._load()
            return copy.deepcopy(self._data)

    def _save(self) -> None:
        directory = os.path.dirname(os.path.abspath(self.path)) or "."
        try:
            fd, tmp_path = tempfile.mkstemp(
                dir=directory, prefix=".state-", suffix=".tmp"
            )
        except OSError as exc:
            raise StateStoreError(
                f"Cannot create temporary state file in {directory!r}: {exc}"
            ) from exc
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                owner = self._ownership_source()
                if _running_as_root():
                    os.fchown(fh.fileno(), owner.st_uid, owner.st_gid)
                if os.path.exists(self.path):
                    os.fchmod(fh.fileno(), stat.S_IMODE(owner.st_mode))
                fh.write(self._serialized())
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.path)
            fsync_directory(directory)
        except (OSError, TypeError) as exc:
            raise StateStoreError(
                f"Cannot save state file {self.path!r}: {exc}"
            ) from exc
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
