"""Process-safe file backend for the shared monitor control model."""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from control_store import BlobControlStore, ControlStoreError, validate_control_data


class FileControlStore(BlobControlStore):
    """Use the same control semantics as Blob storage with a local file lock."""

    def __init__(self, path: str):
        self.path = Path(path)
        self._lock_path = self.path.with_name(self.path.name + ".lock")
        self._lock = threading.Lock()
        self._etag = None
        self._data: dict[str, Any] = {"schema_version": 1, "vms": {}}
        if not self.path.parent.is_dir():
            raise ControlStoreError(
                f"Control directory does not exist: {self.path.parent}"
            )
        with self._file_locked():
            self._data = self._load()

    @contextmanager
    def _file_locked(self) -> Iterator[None]:
        fd = None
        try:
            fd = os.open(self._lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            if os.geteuid() == 0:
                owner = self.path.parent.stat()
                os.fchown(fd, owner.st_uid, owner.st_gid)
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError as exc:
            if fd is not None:
                os.close(fd)
            raise ControlStoreError(f"Cannot lock local controls: {exc}") from exc
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _load(self) -> dict[str, Any]:
        try:
            with self.path.open(encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ControlStoreError(f"Cannot load local controls: {exc}") from exc
        return validate_control_data(data, f"Control file {self.path}")

    def _save(self) -> None:
        temporary = None
        try:
            owner = self.path.stat() if self.path.exists() else self.path.parent.stat()
            fd, temporary = tempfile.mkstemp(
                prefix="." + self.path.name + "-", dir=self.path.parent
            )
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                os.fchmod(f.fileno(), 0o600)
                if os.geteuid() == 0:
                    os.fchown(f.fileno(), owner.st_uid, owner.st_gid)
                json.dump(self._data, f, indent=2, sort_keys=True)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary, self.path)
            directory_fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except (OSError, TypeError, ValueError) as exc:
            raise ControlStoreError(f"Cannot save local controls: {exc}") from exc
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)

    def get_vm_control(self, vm_name: str) -> dict[str, Any]:
        with self._file_locked():
            self._data = self._load()
            return super().get_vm_control(vm_name)

    def all(self) -> dict[str, dict[str, Any]]:
        with self._file_locked():
            self._data = self._load()
            return super().all()

    def bind_vm_key(self, legacy_key: str, stable_key: str) -> None:
        with self._file_locked():
            self._data = self._load()
            super().bind_vm_key(legacy_key, stable_key)

    def set_vm_control(self, vm_name: str, **kwargs: Any) -> dict[str, Any]:
        with self._file_locked():
            self._data = self._load()
            return super().set_vm_control(vm_name, **kwargs)

    def set_service_monitoring(self, vm_name: str, **kwargs: Any) -> dict[str, Any]:
        with self._file_locked():
            self._data = self._load()
            return super().set_service_monitoring(vm_name, **kwargs)

    def set_monitored_services(self, vm_name: str, **kwargs: Any) -> dict[str, Any]:
        with self._file_locked():
            self._data = self._load()
            return super().set_monitored_services(vm_name, **kwargs)
