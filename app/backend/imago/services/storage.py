"""Cached storage-usage status service."""

from __future__ import annotations

import threading
import time
from typing import Any

from ..backup import storage_status
from ..image_catalog import ImageCatalog
from ..storage.disk import DiskBlobStore

STORAGE_STATUS_CACHE_SECONDS = 30.0


class StorageStatusService:
    """Caches the disk usage of a disk blob store's root."""

    def __init__(self, catalog: ImageCatalog) -> None:
        self._catalog = catalog
        self._lock = threading.Lock()
        self._cache: tuple[float, list[dict[str, Any]]] | None = None

    def snapshot(
        self,
        *,
        max_age: float = STORAGE_STATUS_CACHE_SECONDS,
        force: bool = False,
    ) -> list[dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            if (
                not force
                and self._cache is not None
                and now - self._cache[0] < max_age
            ):
                return self._cache[1]
        store = self._catalog.blob_store
        # Only a disk store fills a local disk; an object store has no free space to report.
        fresh = storage_status([str(store.root)]) if isinstance(store, DiskBlobStore) else []
        with self._lock:
            self._cache = (time.monotonic(), fresh)
        return fresh
