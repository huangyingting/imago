"""Blob storage protocol, value types, key layout, and HTTP Range helpers."""

from __future__ import annotations

import io
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from typing import BinaryIO, Protocol, runtime_checkable

#: Safe immutable object key segments: POSIX relative path without traversal.
_KEY_SEGMENT_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_HTTP_RANGE_PATTERN = re.compile(r"^bytes=(\d*)-(\d*)$")

DEFAULT_PRESIGN_TTL_SECONDS = 300
MAX_PRESIGN_TTL_SECONDS = 3600


class BlobError(OSError):
    """Base error for blob storage operations."""


class BlobNotFoundError(BlobError, FileNotFoundError):
    """Raised when a requested blob key does not exist."""


class BlobAlreadyExistsError(BlobError, FileExistsError):
    """Raised when attempting to write to an existing immutable blob key."""


class InvalidBlobKeyError(ValueError):
    """Raised when a blob key violates the safe relative-key contract."""


class InvalidByteRangeError(ValueError):
    """Raised when an HTTP Range header or byte slice is unsatisfiable or invalid."""


@dataclass(frozen=True, slots=True)
class BlobInfo:
    """Metadata describing a stored immutable blob."""

    key: str
    size: int
    content_type: str
    etag: str
    last_modified: datetime


class BlobStream:
    """Readable context-managed stream for a full or ranged blob read."""

    def __init__(
        self,
        stream: BinaryIO,
        info: BlobInfo,
        *,
        start: int = 0,
        end: int | None = None,
    ) -> None:
        self._stream = stream
        self.info = info
        self.start = start
        self.end = (info.size - 1 if info.size > 0 else -1) if end is None else end

    @property
    def length(self) -> int:
        if self.end < self.start:
            return 0
        return self.end - self.start + 1

    @property
    def is_partial(self) -> bool:
        return self.info.size > 0 and (
            self.start > 0 or self.end < self.info.size - 1
        )

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)

    def read_all(self) -> bytes:
        return self._stream.read()

    def iter_chunks(self, chunk_size: int = 512 * 1024) -> Iterator[bytes]:
        while True:
            chunk = self._stream.read(chunk_size)
            if not chunk:
                break
            yield chunk

    def close(self) -> None:
        self._stream.close()

    def __enter__(self) -> BlobStream:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


@runtime_checkable
class BlobStore(Protocol):
    """Provider-agnostic write-once object store for images, thumbnails, and references."""

    @property
    def provider_name(self) -> str: ...

    def put(
        self,
        key: str,
        data: BinaryIO | bytes | bytearray | memoryview,
        content_type: str,
    ) -> BlobInfo:
        """Atomically store ``data`` under ``key`` without overwriting existing blobs."""
        ...

    def open(
        self,
        key: str,
        byte_range: tuple[int, int] | None = None,
    ) -> BlobStream:
        """Open ``key`` for streaming reads, optionally limited to inclusive ``(start, end)``."""
        ...

    def head(self, key: str) -> BlobInfo | None:
        """Return metadata for ``key`` or ``None`` if absent."""
        ...

    def delete(self, key: str) -> bool:
        """Delete ``key`` if present; return ``True`` when deleted, ``False`` if absent."""
        ...

    def list(self, prefix: str = "") -> Iterator[BlobInfo]:
        """Enumerate blobs under ``prefix`` for background maintenance and sweeping ONLY.

        Gallery listing must never call this method; the control-plane database
        is the sole source of truth for active and trashed images.
        """
        ...

    def presign_get(
        self,
        key: str,
        *,
        ttl_seconds: int = DEFAULT_PRESIGN_TTL_SECONDS,
        download_name: str | None = None,
        inline: bool = True,
    ) -> str | None:
        """Return a short-lived signed download URL, or ``None`` when streaming locally."""
        ...

    def presign_put(
        self,
        key: str,
        *,
        ttl_seconds: int = DEFAULT_PRESIGN_TTL_SECONDS,
        content_type: str | None = None,
    ) -> str | None:
        """Return a short-lived signed upload URL, or ``None`` when unsupported."""
        ...


def validate_blob_key(key: str) -> str:
    """Validate and return a normalized POSIX object key."""
    if not isinstance(key, str) or not key or len(key) > 512:
        raise InvalidBlobKeyError("blob key must be a non-empty string up to 512 characters")
    if key.startswith("/") or key.endswith("/") or "\\" in key or "//" in key:
        raise InvalidBlobKeyError(f"invalid blob key: {key!r}")
    parts = key.split("/")
    for part in parts:
        if part in {".", ".."} or not _KEY_SEGMENT_PATTERN.fullmatch(part):
            raise InvalidBlobKeyError(f"invalid blob key segment {part!r} in {key!r}")
    return key


def validate_prefix(prefix: str) -> str:
    """Validate an optional listing prefix (empty or clean POSIX segments)."""
    if not isinstance(prefix, str):
        raise InvalidBlobKeyError("blob prefix must be a string")
    if not prefix:
        return ""
    trimmed = prefix.rstrip("/")
    if not trimmed:
        raise InvalidBlobKeyError(f"invalid blob prefix: {prefix!r}")
    validate_blob_key(trimmed)
    return prefix


def normalize_byte_range(
    byte_range: tuple[int, int] | None,
    total_size: int,
) -> tuple[int, int] | None:
    """Validate and normalize an inclusive ``(start, end)`` range against ``total_size``."""
    if byte_range is None:
        return None
    start, end = byte_range
    if start < 0 or end < start or total_size <= 0 or start >= total_size:
        raise InvalidByteRangeError(
            f"byte range ({start}, {end}) is unsatisfiable for size {total_size}"
        )
    clamped_end = min(end, total_size - 1)
    return start, clamped_end


def parse_http_range(header_value: str | None, total_size: int) -> tuple[int, int] | None:
    """Parse a single-range HTTP ``Range`` header into an inclusive ``(start, end)`` tuple.

    Returns ``None`` when no ``Range`` header is present. Raises
    :class:`InvalidByteRangeError` when the header is malformed or unsatisfiable.
    """
    if not header_value:
        return None
    raw = header_value.strip()
    if "," in raw:
        raise InvalidByteRangeError("multipart byte ranges are not supported")
    match = _HTTP_RANGE_PATTERN.fullmatch(raw)
    if match is None:
        raise InvalidByteRangeError(f"malformed Range header: {header_value!r}")
    raw_start, raw_end = match.groups()
    if not raw_start and not raw_end:
        raise InvalidByteRangeError("empty byte range")
    if total_size <= 0:
        raise InvalidByteRangeError("cannot serve byte range for empty blob")
    if not raw_start:
        # Suffix range: last N bytes.
        suffix = int(raw_end)
        if suffix <= 0:
            raise InvalidByteRangeError("suffix byte range must be positive")
        start = max(0, total_size - suffix)
        end = total_size - 1
    else:
        start = int(raw_start)
        end = total_size - 1 if not raw_end else min(int(raw_end), total_size - 1)
    if start >= total_size or end < start:
        raise InvalidByteRangeError(
            f"Range {header_value!r} is outside 0..{total_size - 1}"
        )
    return start, end


def as_binary_stream(data: BinaryIO | bytes | bytearray | memoryview) -> tuple[BinaryIO, bool]:
    """Return ``(stream, should_close)`` for bytes-like or file-like input."""
    if isinstance(data, (bytes, bytearray, memoryview)):
        return io.BytesIO(bytes(data)), True
    return data, False


def image_blob_key(workspace_id: str, image_id: str, extension: str, revision: str | None = None) -> str:
    """Canonical immutable blob key for a published image."""
    ext = extension.lower().lstrip(".")
    if ext == "jpeg":
        ext = "jpg"
    suffix = f"-{revision}" if revision else ""
    return validate_blob_key(f"workspaces/{workspace_id}/images/{image_id}{suffix}.{ext}")


def thumbnail_blob_key(
    workspace_id: str,
    image_id: str,
    max_side: int,
    revision: str | None = None,
) -> str:
    """Canonical immutable blob key for a WebP thumbnail."""
    suffix = f"-{revision}" if revision else ""
    return validate_blob_key(
        f"workspaces/{workspace_id}/thumbnails/{image_id}{suffix}-{max_side}.webp"
    )


def reference_blob_key(workspace_id: str, reference_id: str, extension: str = "png") -> str:
    """Canonical immutable blob key for an uploaded reference image."""
    ext = extension.lower().lstrip(".")
    return validate_blob_key(f"workspaces/{workspace_id}/references/{reference_id}.{ext}")
