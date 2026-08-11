"""Simple file-backed, lock-protected JSON state store.

Tracks per-VM mutable state that must survive restarts of the monitor
process itself:
  - restart_attempts: consecutive failed `systemctl restart krea2` attempts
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

import json
import os
import tempfile
import threading
from typing import Any, Dict


class StateStoreError(RuntimeError):
    """Raised when durable monitor state cannot be loaded or saved."""


_DEFAULT_VM_STATE: Dict[str, Any] = {
    "restart_attempts": 0,
    "permanently_disabled": False,
    "disabled_reason": None,
    "last_power_state": None,
    "stopped_by_monitor": False,
}


class StateStore:
    """Thread-safe JSON state store, one process at a time (single monitor)."""

    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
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
                    self._data: Dict[str, Any] = json.load(fh)
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise StateStoreError(
                    f"Cannot load state file {path!r}: {exc}"
                ) from exc
            if not isinstance(self._data, dict):
                raise StateStoreError(
                    f"State file {path!r} must contain a JSON object"
                )
            if any(
                not isinstance(vm_key, str) or not isinstance(vm_state, dict)
                for vm_key, vm_state in self._data.items()
            ):
                raise StateStoreError(
                    f"State file {path!r} contains an invalid VM state entry"
                )
        else:
            self._data = {}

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

    def get_vm_state(self, vm_key: str) -> Dict[str, Any]:
        with self._lock:
            state = self._data.setdefault(vm_key, dict(_DEFAULT_VM_STATE))
            # Backfill any keys added in newer versions.
            for k, v in _DEFAULT_VM_STATE.items():
                state.setdefault(k, v)
            return dict(state)

    def update_vm_state(self, vm_key: str, **kwargs: Any) -> None:
        with self._lock:
            state = self._data.setdefault(vm_key, dict(_DEFAULT_VM_STATE))
            state.update(kwargs)
            self._save()

    def all(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._data)
