"""The gallery's trash: deleted images kept in the store for a while.

Deleting an image renames it to ``<area>/.trash/<deleted-ns>-<image id>/<path>``
(docs/architecture/storage.md), so the trash entry describes
itself and nothing else records it. Its thumbnails and favourite marker stay
in place: restoring renames the image back to the same key, so it keeps its ID,
its thumbnails and its mark. Purging, emptying or expiry deletes the entry with
its thumbnails and marker.
"""

from __future__ import annotations

import io
import logging
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageOps

from .image_description import open_image
from .storage import layout
from .storage.base import BlobAlreadyExistsError, BlobNotFoundError

if TYPE_CHECKING:
    from .image_catalog import ImageCatalog

logger = logging.getLogger(__name__)

TRASH_RETENTION_DAYS = 30
TRASH_RETENTION_NS = TRASH_RETENTION_DAYS * 86_400 * 1_000_000_000
TRASH_THUMBNAIL_SIDE = 384
#: An entry ID: the image's origin, the deletion time in nanoseconds and the
#: image ID. Origins are fixed words, so the ID never names a path.
TRASH_ENTRY_ID_PATTERN = re.compile(
    rf"({'|'.join(sorted(layout.ORIGINS))})-([0-9]{{1,20}})-([0-9a-f]{{32}})"
)


class TrashEntryNotFoundError(FileNotFoundError):
    """No trash entry has this ID."""


class InvalidTrashRequest(ValueError):
    """A malformed trash request."""


@dataclass(frozen=True)
class TrashEntry:
    key: str
    area: str
    path: str
    origin: str
    image_id: str
    relative_path: str
    deleted_at_ns: int
    size: int
    favorite: bool

    @property
    def entry_id(self) -> str:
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
    """Trash entries under a catalog workspace's ``.trash/`` directory."""

    def __init__(self, catalog: ImageCatalog):
        self._catalog = catalog

    def _entry(self, area: str, key: str, size: int, favorites: frozenset[str]) -> TrashEntry | None:
        parsed = layout.parse_trash_key(key, area)
        if parsed is None:
            return None
        return TrashEntry(
            key=key,
            area=area,
            path=parsed.image.path,
            origin=parsed.image.origin,
            image_id=parsed.image.image_id,
            relative_path=parsed.image.relative_path,
            deleted_at_ns=parsed.deleted_at_ns,
            size=size,
            favorite=parsed.image.image_id in favorites,
        )

    def entries(self) -> list[TrashEntry]:
        """Every entry, most recently deleted first."""
        favorites = self._catalog.favorites.ids()
        entries = [
            entry
            for area in self._catalog.areas
            for info in self._catalog.blob_store.list(layout.trash_prefix(area))
            if (entry := self._entry(area, info.key, info.size, favorites)) is not None
        ]
        entries.sort(key=lambda entry: (entry.deleted_at_ns, entry.image_id), reverse=True)
        return entries

    def get(self, entry_id: str) -> TrashEntry:
        match = TRASH_ENTRY_ID_PATTERN.fullmatch(entry_id)
        if match is None:
            raise InvalidTrashRequest("invalid trash entry ID")
        origin, deleted_at, image_id = match.groups()
        favorites = self._catalog.favorites.ids()
        for area in self._catalog.areas:
            for info in self._catalog.blob_store.list(f"{layout.trash_prefix(area)}{deleted_at}-{image_id}/"):
                entry = self._entry(area, info.key, info.size, favorites)
                if entry is not None and entry.origin == origin:
                    return entry
        raise TrashEntryNotFoundError(f"trash entry not found: {entry_id}")

    def restore(self, entry_ids: Iterable[str]) -> tuple[list[tuple[TrashEntry, str]], list[str], list[str]]:
        """Move entries back to their keys. Returns the restored entries with
        their keys, the IDs that no longer exist, and the IDs whose key is
        taken again."""
        restored: list[tuple[TrashEntry, str]] = []
        missing: list[str] = []
        conflicts: list[str] = []
        for entry_id in entry_ids:
            try:
                entry = self.get(entry_id)
            except TrashEntryNotFoundError:
                missing.append(entry_id)
                continue
            target = f"{entry.area}{entry.path}"
            try:
                self._catalog.blob_store.rename(entry.key, target)
            except BlobAlreadyExistsError:
                conflicts.append(entry_id)
                continue
            except BlobNotFoundError:
                missing.append(entry_id)
                continue
            restored.append((entry, target))
        if restored:
            self._catalog.register_outputs([target for _entry, target in restored])
        return restored, missing, conflicts

    def _purge_entry(self, entry: TrashEntry) -> None:
        self._catalog.blob_store.delete(entry.key)
        self._catalog.delete_thumbnails(entry.area, entry.image_id)
        self._catalog.favorites.remove(entry.image_id, area=entry.area)

    def purge(self, entry_ids: Iterable[str]) -> tuple[list[str], list[str]]:
        """Delete entries for good. Returns the purged and the missing IDs."""
        purged: list[str] = []
        missing: list[str] = []
        for entry_id in entry_ids:
            try:
                entry = self.get(entry_id)
            except TrashEntryNotFoundError:
                missing.append(entry_id)
                continue
            self._purge_entry(entry)
            purged.append(entry_id)
        return purged, missing

    def purge_all(self) -> int:
        entries = self.entries()
        for entry in entries:
            self._purge_entry(entry)
        return len(entries)

    def purge_expired(self, now_ns: int | None = None) -> int:
        """Delete entries older than the retention period."""
        now_ns = time.time_ns() if now_ns is None else now_ns
        removed = 0
        for entry in self.entries():
            if entry.expires_at_ns <= now_ns:
                try:
                    self._purge_entry(entry)
                except OSError as exc:
                    logger.warning("could not purge expired trash entry %s: %s", entry.key, exc)
                    continue
                removed += 1
        return removed

    def thumbnail(self, entry_id: str, max_side: int = TRASH_THUMBNAIL_SIDE) -> bytes:
        """A WebP preview of a trashed image, rendered from the trashed object."""
        entry = self.get(entry_id)
        with self._catalog.blob_store.open(entry.key) as stream:
            data = stream.read_all()
        with open_image(data) as opened:
            try:
                opened.draft("RGB", (max_side, max_side))
                image = ImageOps.exif_transpose(opened)
            except ValueError as exc:
                raise OSError(f"image cannot be decoded: {exc}") from exc
            image.thumbnail((max_side, max_side), resample=Image.Resampling.LANCZOS)
            if image.mode not in {"RGB", "RGBA"}:
                transparent = "A" in image.getbands() or "transparency" in image.info
                image = image.convert("RGBA" if transparent else "RGB")
            buffer = io.BytesIO()
            image.save(buffer, format="WEBP", quality=80, method=4)
        return buffer.getvalue()
