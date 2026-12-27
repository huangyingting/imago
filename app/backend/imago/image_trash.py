"""The gallery's soft-delete trash backed by the control-plane database and BlobStore.

Deleting an image stamps ``deleted_at`` on its authoritative ``images`` row
while keeping its immutable image and thumbnail blobs in ``BlobStore`` for the
30-day retention window. Restoring clears ``deleted_at``; purging or expiration
permanently removes the database row and deletes the blobs.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .db.catalog import (
    TRASH_RETENTION_DAYS,
    TRASH_RETENTION_NS,
    CatalogImageRow,
    CatalogRepository,
    encode_webp_thumbnail,
)
from .storage.base import BlobNotFoundError

logger = logging.getLogger(__name__)

TRASH_THUMBNAIL_SIDE = 384
#: An entry ID: the image's origin, the deletion time in nanoseconds, and the
#: image ID. Origins are fixed words, so the ID never names a path.
TRASH_ENTRY_ID_PATTERN = re.compile(r"(source|job|idle)-([0-9]{1,20})-([0-9a-f]{32})")


class TrashEntryNotFoundError(FileNotFoundError):
    """No trash entry has this ID."""


class InvalidTrashRequest(ValueError):
    """A malformed trash request."""


@dataclass(frozen=True)
class TrashEntry:
    origin: str
    image_id: str
    relative_path: str
    deleted_at_ns: int
    size: int
    favorite: bool
    blob_key: str
    thumbnail_key: str | None = None
    entry_id_override: str | None = None
    source_fs_path: str | None = None

    @property
    def entry_id(self) -> str:
        if self.entry_id_override:
            return self.entry_id_override
        return f"{self.origin}-{self.deleted_at_ns}-{self.image_id}"

    @property
    def expires_at_ns(self) -> int:
        return self.deleted_at_ns + TRASH_RETENTION_NS

    def as_json(self) -> dict[str, Any]:
        def iso(ns: int) -> str:
            return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).isoformat(timespec="seconds")

        return {
            "id": self.entry_id,
            "image_id": self.image_id,
            "origin": self.origin,
            "path": self.relative_path,
            "size": self.size,
            "favorite": self.favorite,
            "deleted_at": iso(self.deleted_at_ns),
            "expires_at": iso(self.expires_at_ns),
            "urls": {"thumbnail": f"/v1/trash/{self.entry_id}/thumbnail"},
        }


def _entry_from_row(row: CatalogImageRow) -> TrashEntry:
    deleted_ns = row.deleted_at_ns if row.deleted_at_ns is not None else 0
    return TrashEntry(
        origin=row.origin,
        image_id=row.image_id,
        relative_path=row.relative_path,
        deleted_at_ns=deleted_ns,
        size=row.size,
        favorite=row.favorite,
        blob_key=row.blob_key,
        thumbnail_key=row.thumbnail_key,
        entry_id_override=row.trash_entry_id,
        source_fs_path=row.source_fs_path,
    )


def parse_entry_ids(payload: object) -> list[str]:
    """The entry IDs of a ``{"ids": [...]}`` request, deduplicated in order."""
    if not isinstance(payload, dict) or set(payload) != {"ids"}:
        raise InvalidTrashRequest("request body must be a JSON object holding only ids")
    ids = payload["ids"]
    if not isinstance(ids, list) or not ids or len(ids) > 500:
        raise InvalidTrashRequest("ids must be a list of 1 to 500 trash entry IDs")
    if not all(isinstance(value, str) and TRASH_ENTRY_ID_PATTERN.fullmatch(value) for value in ids):
        raise InvalidTrashRequest("ids must be trash entry IDs")
    return list(dict.fromkeys(ids))


class ImageTrash:
    """Soft-delete trash backed by ``images.deleted_at`` in the control-plane DB."""

    def __init__(
        self,
        repository: CatalogRepository,
        output_roots: Mapping[str, Path] | None = None,
    ):
        self._repo = repository
        self._roots = dict(output_roots or {})

    def entries(self, *, workspace_id: str | None = None) -> list[TrashEntry]:
        """Every soft-deleted image, most recently deleted first."""
        return [
            _entry_from_row(row)
            for row in self._repo.list_trash(workspace_id=workspace_id)
        ]

    def get(self, entry_id: str, *, workspace_id: str | None = None) -> TrashEntry:
        if TRASH_ENTRY_ID_PATTERN.fullmatch(entry_id) is None:
            raise InvalidTrashRequest("invalid trash entry ID")
        row = self._repo.get_trash_entry(entry_id, workspace_id=workspace_id)
        if row is None:
            raise TrashEntryNotFoundError(f"trash entry not found: {entry_id}")
        return _entry_from_row(row)

    def _mirror_conflict(self, row: CatalogImageRow) -> bool:
        """Return True if a local output root mirror path is occupied by a new file."""
        root = self._roots.get(row.origin)
        if root is None or not row.source_fs_path:
            return False
        target = root / row.relative_path
        return os.path.lexists(target)

    def _restore_mirror(self, row: CatalogImageRow) -> Path | None:
        """Restore the local output mirror file from BlobStore when applicable."""
        root = self._roots.get(row.origin)
        if root is None or not row.source_fs_path:
            return None
        target = root / row.relative_path
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with self._repo.open_blob(row.blob_key) as stream:
                data = stream.read_all()
            target.write_bytes(data)
            os.utime(target, ns=(row.modified_at_ns, row.modified_at_ns))
            st = target.stat()
            identity = f"{st.st_dev:x}:{st.st_ino:x}:{st.st_size:x}:{st.st_mtime_ns:x}:{st.st_ctime_ns:x}"
            self._repo.update_source_fs_identity(
                row.image_id,
                str(target.resolve()),
                identity,
                workspace_id=row.workspace_id,
            )
            return target
        except OSError as exc:
            logger.warning("could not restore local mirror %s: %s", target, exc)
            return None

    def restore(
        self,
        entry_ids: Iterable[str],
        *,
        workspace_id: str | None = None,
    ) -> tuple[list[tuple[TrashEntry, Path | None]], list[str], list[str]]:
        """Clear ``deleted_at`` on trashed entries and restore local mirrors if any."""
        restored_rows, missing, conflicts = self._repo.restore_trash_entries(
            entry_ids,
            workspace_id=workspace_id,
            conflict_check=self._mirror_conflict,
        )
        restored: list[tuple[TrashEntry, Path | None]] = []
        for row in restored_rows:
            restored_path = self._restore_mirror(row)
            restored.append((_entry_from_row(row), restored_path))
        return restored, missing, conflicts

    def purge(
        self,
        entry_ids: Iterable[str],
        *,
        workspace_id: str | None = None,
    ) -> tuple[list[str], list[str]]:
        """Delete trashed DB rows and their blobs permanently."""
        return self._repo.purge_trash_entries(entry_ids, workspace_id=workspace_id)

    def purge_all(self, *, workspace_id: str | None = None) -> int:
        """Delete every trashed image in the workspace permanently."""
        return self._repo.purge_all_trash(workspace_id=workspace_id)

    def purge_expired(
        self,
        now_ns: int | None = None,
        *,
        workspace_id: str | None = None,
    ) -> int:
        """Delete soft-deleted images past the 30-day retention window."""
        return self._repo.purge_expired_trash(now_ns=now_ns, workspace_id=workspace_id)

    def thumbnail(
        self,
        entry_id: str,
        max_side: int = TRASH_THUMBNAIL_SIDE,
        *,
        workspace_id: str | None = None,
    ) -> bytes:
        """Encode or resize a WebP preview for a trashed image from BlobStore."""
        entry = self.get(entry_id, workspace_id=workspace_id)
        source_key = entry.thumbnail_key or entry.blob_key
        try:
            with self._repo.open_blob(source_key) as stream:
                raw = stream.read_all()
        except BlobNotFoundError:
            if source_key != entry.blob_key:
                try:
                    with self._repo.open_blob(entry.blob_key) as stream:
                        raw = stream.read_all()
                except BlobNotFoundError as exc:
                    raise TrashEntryNotFoundError(
                        f"trash entry blob missing: {entry_id}"
                    ) from exc
            else:
                raise TrashEntryNotFoundError(f"trash entry blob missing: {entry_id}")
        return encode_webp_thumbnail(raw, max_side, quality=80, method=4)
