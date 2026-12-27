"""Images a person marked as worth keeping.

A library that grows by thousands of renders a day is mostly noise, and the
only durable signal about which frames matter is the one a human gives. A
favourite is a zero-byte marker at ``<area>/.favorites/<image id>`` in the blob
store, beside the images it marks, so the store alone holds everything about an image
and a backup of it is complete. The marker of a trashed image stays: restoring
the image restores the mark, and purging it removes the mark.
"""

from __future__ import annotations

import logging
import threading
from datetime import timezone
from typing import TYPE_CHECKING, Any, Iterable

from .storage import layout
from .storage.base import BlobAlreadyExistsError

if TYPE_CHECKING:
    from .image_catalog import ImageCatalog

logger = logging.getLogger(__name__)


class FavoriteStore:
    """Favourite markers of one catalog's workspace, cached in memory."""

    def __init__(self, catalog: ImageCatalog):
        self._catalog = catalog
        self._lock = threading.Lock()
        self._entries: dict[str, str] | None = None

    def reload(self) -> None:
        """Read the markers of every area from the store again."""
        try:
            entries = {
                info.key.rsplit("/", 1)[-1]: info.last_modified.astimezone(timezone.utc).isoformat()
                for area in self._catalog.areas
                for info in self._catalog.blob_store.list(layout.favorite_prefix(area))
            }
        except OSError as exc:
            logger.warning("could not list favorites: %s", exc)
            return
        with self._lock:
            self._entries = entries

    def _loaded(self) -> dict[str, str]:
        with self._lock:
            entries = self._entries
        if entries is None:
            self.reload()
            with self._lock:
                entries = self._entries if self._entries is not None else {}
        return entries

    def ids(self) -> frozenset[str]:
        """Every marked image ID, trashed images included."""
        return frozenset(self._loaded())

    def contains(self, image_id: str) -> bool:
        return image_id in self._loaded()

    def count(self) -> int:
        """Marked images the gallery currently shows."""
        return self._catalog.count_visible(self.ids())

    def _area(self, image_id: str, area: str | None) -> str:
        if area is not None:
            return area
        try:
            return self._catalog.get(image_id, _reconcile=False).area
        except (FileNotFoundError, ValueError):
            entry = next((e for e in self._catalog.trash.entries() if e.image_id == image_id), None)
            return entry.area if entry is not None else self._catalog.areas[0]

    def add(self, image_id: str, relative_path: str = "", *, area: str | None = None) -> bool:
        """Mark an image. Returns ``True`` when it was not already marked."""
        key = layout.favorite_key(self._area(image_id, area), image_id)
        try:
            info = self._catalog.blob_store.put(key, b"", "application/octet-stream")
        except BlobAlreadyExistsError:
            return False
        entries = self._loaded()
        with self._lock:
            self._entries = {**entries, image_id: info.last_modified.astimezone(timezone.utc).isoformat()}
        return True

    def remove(self, image_id: str, *, area: str | None = None) -> bool:
        """Unmark an image. Returns ``True`` when it had been marked."""
        if image_id not in self._loaded():
            return False
        areas = (area,) if area is not None else self._catalog.areas
        removed = any([self._catalog.blob_store.delete(layout.favorite_key(each, image_id)) for each in areas])
        entries = self._loaded()
        with self._lock:
            self._entries = {key: value for key, value in entries.items() if key != image_id}
        return removed

    def discard_many(self, image_ids: Iterable[str]) -> int:
        """Drop the marks of purged images. Returns how many were removed."""
        return sum(1 for image_id in dict.fromkeys(image_ids) if self.remove(image_id))

    def as_json(self) -> dict[str, Any]:
        entries = self._loaded()
        favorites = []
        for image_id, favorited_at in sorted(entries.items(), key=lambda item: item[1], reverse=True):
            try:
                path = self._catalog.get(image_id, _reconcile=False).relative_path
            except (FileNotFoundError, ValueError):
                path = ""
            favorites.append({"id": image_id, "path": path, "favorited_at": favorited_at})
        return {"favorites": favorites, "total": len(favorites)}
