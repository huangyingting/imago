"""Simple file-backed, lock-protected JSON state store.

Tracks per-VM mutable state that must survive restarts of the monitor
process itself:
    - cloud_recovery_issued: whether Azure already granted the current service
        incident its one reset-and-restart attempt.
    - recovery_started_at: Unix timestamp for timeout evaluation after that
        cloud recovery was reserved.
    - recovery_lockout: blocks auto-start after the recovery also fails.
    - recovery_lockout_reason: operator-facing explanation for the lockout.
    - recovery_reset_token_hash: last applied config reset generation.
  - permanently_disabled: True once krea2 is confirmed to not be doing real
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
import tempfile
import threading
from typing import Any, Dict


class StateStoreError(RuntimeError):
    """Raised when durable monitor state cannot be loaded or saved."""


DEFAULT_VM_STATE: Dict[str, Any] = {
    # Retained only to migrate state written by monitor versions before the
    # one-cloud-recovery incident policy.
    "restart_attempts": 0,
    "cloud_recovery_issued": False,
    "recovery_started_at": None,
    "recovery_lockout": False,
    "recovery_lockout_reason": None,
    "recovery_service_name": None,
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
    """Return fields that clear a service-recovery incident atomically."""
    return {
        "restart_attempts": 0,
        "cloud_recovery_issued": False,
        "recovery_started_at": None,
        "recovery_lockout": False,
        "recovery_lockout_reason": None,
        "recovery_service_name": None,
    }


def cleared_all_recovery_state() -> Dict[str, Any]:
    return {
        **cleared_recovery_state(),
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
    return data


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
            state = self._data.setdefault(vm_key, copy.deepcopy(DEFAULT_VM_STATE))
            state.update(kwargs)
            self._save()

    def all(self) -> Dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data)


class StateStore(BaseStateStore):
    """Thread-safe local JSON state store, one monitor process at a time."""

    def __init__(self, path: str):
        self.path = path
        directory = os.path.dirname(os.path.abspath(path)) or "."
        try:
            os.makedirs(directory, exist_ok=True)
        except OSError as exc:
            raise StateStoreError(
                f"Cannot create state directory {directory!r}: {exc}"
            ) from exc

        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise StateStoreError(
                    f"Cannot load state file {path!r}: {exc}"
                ) from exc
            data = validate_state_data(data, f"State file {path!r}")
        else:
            data = {}
        super().__init__(data)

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
                json.dump(self._data, fh, indent=2, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.path)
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
