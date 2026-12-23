"""Simple file-backed, lock-protected JSON state store.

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


def validate_state_data(data: Any, source: str) -> Dict[str, Any]:
    if not isinstance(data, dict):
        raise StateStoreError(f"{source} must contain a JSON object")
    if any(
        not isinstance(vm_key, str) or not isinstance(vm_state, dict)
        for vm_key, vm_state in data.items()
    ):
        raise StateStoreError(f"{source} contains an invalid VM state entry")
    for vm_key, vm_state in data.items():
        _validate_vm_state(vm_state, f"{source} VM {vm_key!r}")
        service_states = vm_state.get("service_states", {})
        if not isinstance(service_states, dict) or any(
            not isinstance(service_name, str)
            or not service_name
            or not isinstance(service_state, dict)
            for service_name, service_state in service_states.items()
        ):
            raise StateStoreError(
                f"{source} contains invalid service state for VM {vm_key!r}"
            )
        for service_name, service_state in service_states.items():
            _validate_service_state(
                service_state,
                f"{source} VM {vm_key!r} service {service_name!r}",
            )
    return data


def _validate_bool_fields(
    state: Dict[str, Any],
    fields: tuple[str, ...],
    source: str,
) -> None:
    for field in fields:
        if field in state and not isinstance(state[field], bool):
            raise StateStoreError(f"{source}.{field} must be boolean")


def _validate_non_negative_int_fields(
    state: Dict[str, Any],
    fields: tuple[str, ...],
    source: str,
) -> None:
    for field in fields:
        value = state.get(field)
        if field in state and (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
        ):
            raise StateStoreError(
                f"{source}.{field} must be a non-negative integer"
            )


def _validate_optional_number_fields(
    state: Dict[str, Any],
    fields: tuple[str, ...],
    source: str,
) -> None:
    for field in fields:
        value = state.get(field)
        if field in state and value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, float))
        ):
            raise StateStoreError(f"{source}.{field} must be a number or null")


def _validate_optional_text_fields(
    state: Dict[str, Any],
    fields: tuple[str, ...],
    source: str,
) -> None:
    for field in fields:
        value = state.get(field)
        if field in state and value is not None and not isinstance(value, str):
            raise StateStoreError(f"{source}.{field} must be a string or null")


def _validate_service_state(state: Dict[str, Any], source: str) -> None:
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
    if (
        "control_mode_applied" in state
        and state["control_mode_applied"] not in CONTROL_MODES
    ):
        raise StateStoreError(
            f"{source}.control_mode_applied must be managed, observe, or suspended"
        )


class BaseStateStore:
    """Shared thread-safe behavior for durable state backends."""

    def __init__(self, data: Dict[str, Any]):
        self._data = data
        self._lock = threading.Lock()

    def _save(self) -> None:
        raise NotImplementedError

    def get_vm_state(self, vm_key: str) -> Dict[str, Any]:
        with self._lock:
            state = self._data.setdefault(vm_key, copy.deepcopy(DEFAULT_VM_STATE))
            for key, value in DEFAULT_VM_STATE.items():
                state.setdefault(key, copy.deepcopy(value))
            return copy.deepcopy(state)

    def update_vm_state(self, vm_key: str, **kwargs: Any) -> None:
        with self._lock:
            candidate = copy.deepcopy(self._data)
            state = candidate.setdefault(
                vm_key, copy.deepcopy(DEFAULT_VM_STATE)
            )
            state.update(kwargs)
            validate_state_data(candidate, "Monitor state")
            previous = self._data
            self._data = candidate
            try:
                self._save()
            except BaseException:
                self._data = previous
                raise

    def mutate_vm_state(
        self,
        vm_key: str,
        mutator: Callable[[Dict[str, Any]], bool],
    ) -> bool:
        """Atomically inspect and conditionally update one VM state."""
        with self._lock:
            candidate = copy.deepcopy(self._data)
            state = candidate.setdefault(
                vm_key, copy.deepcopy(DEFAULT_VM_STATE)
            )
            for key, value in DEFAULT_VM_STATE.items():
                state.setdefault(key, copy.deepcopy(value))
            if not mutator(state):
                return False
            validate_state_data(candidate, "Monitor state")
            previous = self._data
            self._data = candidate
            try:
                self._save()
            except BaseException:
                self._data = previous
                raise
            return True

    def all(self) -> Dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data)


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
        data = self._load()
        super().__init__(data)

    def _load(self) -> Dict[str, Any]:
        if not os.path.exists(self.path):
            return {}
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise StateStoreError(
                f"Cannot load state file {self.path!r}: {exc}"
            ) from exc
        return validate_state_data(data, f"State file {self.path!r}")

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
            state = self._data.setdefault(
                vm_key, copy.deepcopy(DEFAULT_VM_STATE)
            )
            for key, value in DEFAULT_VM_STATE.items():
                state.setdefault(key, copy.deepcopy(value))
            return copy.deepcopy(state)

    def update_vm_state(self, vm_key: str, **kwargs: Any) -> None:
        with self._lock, self._file_locked():
            current = self._load()
            state = current.setdefault(
                vm_key, copy.deepcopy(DEFAULT_VM_STATE)
            )
            state.update(kwargs)
            validate_state_data(current, "Monitor state")
            previous = self._data
            self._data = current
            try:
                self._save()
            except BaseException:
                self._data = previous
                raise

    def mutate_vm_state(
        self,
        vm_key: str,
        mutator: Callable[[Dict[str, Any]], bool],
    ) -> bool:
        with self._lock, self._file_locked():
            current = self._load()
            state = current.setdefault(
                vm_key, copy.deepcopy(DEFAULT_VM_STATE)
            )
            for key, value in DEFAULT_VM_STATE.items():
                state.setdefault(key, copy.deepcopy(value))
            if not mutator(state):
                self._data = current
                return False
            validate_state_data(current, "Monitor state")
            previous = self._data
            self._data = current
            try:
                self._save()
            except BaseException:
                self._data = previous
                raise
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
                json.dump(self._data, fh, indent=2, sort_keys=True)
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
