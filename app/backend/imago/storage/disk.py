"""Local filesystem BlobStore implementation with atomic write-once semantics."""

from __future__ import annotations

import errno
import hashlib
import logging
import mimetypes
import os
import tempfile
import threading
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from .base import (
    DEFAULT_PRESIGN_TTL_SECONDS,
    DEFAULT_WATCH_POLL_SECONDS,
    BlobAlreadyExistsError,
    BlobChange,
    BlobInfo,
    BlobNotFoundError,
    BlobStream,
    as_binary_stream,
    hidden_below,
    normalize_byte_range,
    validate_blob_key,
    validate_prefix,
)

_COPY_CHUNK_BYTES = 512 * 1024
_TEMP_PREFIX = ".blob-upload-"


class _BoundedFileReader:
    """File-like wrapper that reads at most ``remaining`` bytes from an open handle."""

    def __init__(self, handle: BinaryIO, remaining: int) -> None:
        self._handle = handle
        self._remaining = max(0, remaining)

    def read(self, size: int = -1) -> bytes:
        if self._remaining <= 0:
            return b""
        if size is None or size < 0 or size > self._remaining:
            size = self._remaining
        data = self._handle.read(size)
        self._remaining -= len(data)
        return data

    def close(self) -> None:
        self._handle.close()


def _guess_content_type(key: str) -> str:
    ext = Path(key).suffix.lower()
    if ext == ".webp":
        return "image/webp"
    if ext in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    guessed, _ = mimetypes.guess_type(key)
    return guessed or "application/octet-stream"


def _stat_etag(stat: os.stat_result) -> str:
    raw = f"{stat.st_size:x}-{stat.st_mtime_ns:x}-{stat.st_ino:x}".encode("ascii")
    return f'"{hashlib.blake2b(raw, digest_size=12).hexdigest()}"'


def _info_from_stat(key: str, stat: os.stat_result, content_type: str | None = None) -> BlobInfo:
    return BlobInfo(
        key=key,
        size=stat.st_size,
        content_type=content_type or _guess_content_type(key),
        etag=_stat_etag(stat),
        last_modified=datetime.fromtimestamp(stat.st_mtime_ns / 1e9, tz=timezone.utc),
    )


class DiskBlobStore:
    """Filesystem-backed write-once blob store rooted at a single directory."""

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._fallback_lock = threading.Lock()

    @property
    def provider_name(self) -> str:
        return "disk"

    def _target_path(self, key: str) -> Path:
        validated = validate_blob_key(key)
        target = (self.root / validated).resolve()
        try:
            target.relative_to(self.root)
        except ValueError as exc:
            raise ValueError(f"blob key escapes storage root: {key!r}") from exc
        return target

    def put(
        self,
        key: str,
        data: BinaryIO | bytes | bytearray | memoryview,
        content_type: str,
    ) -> BlobInfo:
        validated = validate_blob_key(key)
        target = self._target_path(validated)
        target.parent.mkdir(parents=True, exist_ok=True)

        # Fast-path rejection before streaming bytes to disk.
        if target.exists() or target.is_symlink():
            raise BlobAlreadyExistsError(f"blob already exists: {validated}")

        stream, should_close = as_binary_stream(data)
        fd, temp_name = tempfile.mkstemp(
            prefix=_TEMP_PREFIX,
            suffix=".tmp",
            dir=target.parent,
        )
        temp_path = Path(temp_name)
        try:
            digest = hashlib.sha256()
            size = 0
            with os.fdopen(fd, "wb") as handle:
                while True:
                    chunk = stream.read(_COPY_CHUNK_BYTES)
                    if not chunk:
                        break
                    handle.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temp_path, 0o644)

            # POSIX hard-link commit is atomic and fails with EEXIST if another
            # writer created the target concurrently (true write-once).
            try:
                os.link(temp_path, target)
            except FileExistsError as exc:
                raise BlobAlreadyExistsError(f"blob already exists: {validated}") from exc
            except OSError as exc:
                if exc.errno not in {errno.EPERM, errno.EXDEV, errno.EOPNOTSUPP}:
                    raise
                with self._fallback_lock:
                    if target.exists() or target.is_symlink():
                        raise BlobAlreadyExistsError(f"blob already exists: {validated}") from exc
                    os.replace(temp_path, target)
                    temp_path = None  # type: ignore[assignment]
            stat = target.stat()
            return _info_from_stat(
                validated,
                stat,
                content_type=content_type or _guess_content_type(validated),
            )
        finally:
            if should_close:
                stream.close()
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def open(
        self,
        key: str,
        byte_range: tuple[int, int] | None = None,
    ) -> BlobStream:
        validated = validate_blob_key(key)
        target = self._target_path(validated)
        try:
            handle = target.open("rb")
        except FileNotFoundError as exc:
            raise BlobNotFoundError(f"blob not found: {validated}") from exc
        try:
            stat = os.fstat(handle.fileno())
            info = _info_from_stat(validated, stat)
            resolved = normalize_byte_range(byte_range, info.size)
            if resolved is None:
                return BlobStream(handle, info)
            start, end = resolved
            handle.seek(start)
            bounded = _BoundedFileReader(handle, end - start + 1)
            return BlobStream(bounded, info, start=start, end=end)  # type: ignore[arg-type]
        except BaseException:
            handle.close()
            raise

    def head(self, key: str) -> BlobInfo | None:
        validated = validate_blob_key(key)
        target = self._target_path(validated)
        try:
            stat = target.stat(follow_symlinks=False)
        except FileNotFoundError:
            return None
        if not os.path.isfile(target):
            return None
        return _info_from_stat(validated, stat)

    def delete(self, key: str) -> bool:
        validated = validate_blob_key(key)
        target = self._target_path(validated)
        try:
            target.unlink()
        except FileNotFoundError:
            return False
        self._remove_empty_parents(target)
        return True

    def rename(self, source: str, target: str) -> BlobInfo:
        source_path = self._target_path(validate_blob_key(source))
        validated = validate_blob_key(target)
        target_path = self._target_path(validated)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        # Linking first keeps the move write-once: an existing target fails
        # with EEXIST instead of being replaced.
        try:
            os.link(source_path, target_path)
        except FileExistsError as exc:
            raise BlobAlreadyExistsError(f"blob already exists: {validated}") from exc
        except FileNotFoundError as exc:
            self._remove_empty_parents(target_path)
            raise BlobNotFoundError(f"blob not found: {source}") from exc
        source_path.unlink(missing_ok=True)
        self._remove_empty_parents(source_path)
        return _info_from_stat(validated, target_path.stat())

    def _remove_empty_parents(self, path: Path) -> None:
        parent = path.parent
        while parent != self.root and parent.is_relative_to(self.root):
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent

    def list(self, prefix: str = "") -> Iterator[BlobInfo]:
        validated_prefix = validate_prefix(prefix)
        start_dir = self.root
        if validated_prefix:
            trimmed = validated_prefix.rstrip("/")
            candidate = self.root / trimmed
            if candidate.is_dir():
                start_dir = candidate
            elif candidate.parent.is_dir():
                start_dir = candidate.parent
            else:
                return

        for dirpath, dirnames, filenames in os.walk(start_dir):
            dirnames[:] = sorted(name for name in dirnames if not name.startswith("."))
            for name in sorted(filenames):
                if name.startswith("."):
                    continue
                path = Path(dirpath) / name
                rel = path.relative_to(self.root).as_posix()
                if validated_prefix and not rel.startswith(validated_prefix):
                    continue
                try:
                    stat = path.stat(follow_symlinks=False)
                except OSError:
                    continue
                yield _info_from_stat(rel, stat)

    def watch(
        self,
        prefix: str = "",
        *,
        stop: threading.Event,
        poll_interval: float = DEFAULT_WATCH_POLL_SECONDS,
    ) -> Iterator[list[BlobChange]]:
        """Linux inotify events (through ``watchfiles``) under ``prefix``.

        A directory moved or deleted as a whole is reported once, under its
        own key; a caller treats a deleted key as removing everything below it.
        """
        from watchfiles import Change, watch as watch_files

        # watchfiles logs every batch of changes at INFO: one per render and thumbnail.
        logging.getLogger("watchfiles").setLevel(logging.WARNING)
        validated = validate_prefix(prefix)
        directory = self.root / validated.rstrip("/") if validated else self.root
        directory.mkdir(parents=True, exist_ok=True)
        kinds = {Change.added: "added", Change.modified: "modified", Change.deleted: "deleted"}
        for changes in watch_files(
            directory,
            watch_filter=None,
            stop_event=stop,
            debounce=500,
            rust_timeout=int(max(poll_interval, 1.0) * 1000),
            ignore_permission_denied=True,
        ):
            batch = []
            for change, raw in changes:
                try:
                    key = Path(raw).relative_to(self.root).as_posix()
                except ValueError:
                    continue
                if key.startswith(validated) and not hidden_below(key, validated):
                    batch.append(BlobChange(kinds[change], key))
            if batch:
                yield batch

    def presign_get(
        self,
        key: str,
        *,
        ttl_seconds: int = DEFAULT_PRESIGN_TTL_SECONDS,
        download_name: str | None = None,
        inline: bool = True,
    ) -> str | None:
        validate_blob_key(key)
        return None

    def presign_put(
        self,
        key: str,
        *,
        ttl_seconds: int = DEFAULT_PRESIGN_TTL_SECONDS,
        content_type: str | None = None,
    ) -> str | None:
        validate_blob_key(key)
        return None
