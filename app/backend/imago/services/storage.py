"""Cached storage-usage status service."""

from __future__ import annotations

import threading
import time
from typing import Any

from ..backup import storage_status
from ..image_catalog import ImageCatalog

STORAGE_STATUS_CACHE_SECONDS = 30.0


class StorageStatusService:
    """Caches filesystem usage snapshots for the catalog's output roots."""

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
        fresh = storage_status(
            [str(root) for root in self._catalog.output_roots.values()]
        )
        with self._lock:
            self._cache = (time.monotonic(), fresh)
        return fresh
