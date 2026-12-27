"""The gallery's image catalog: an in-memory index of the images in the blob store.

The store is the single source of truth (docs/architecture/storage.md). This
module never keeps a record anywhere else: it lists the origin prefixes, reads
each image's header, and keeps the result in memory. The service's own writes,
moves and deletes update the index directly; ``watch()`` events and a periodic
full listing pick up everything else, including files changed by hand.
Thumbnails, favorites and the trash live in the store's reserved dot
directories beside the images.
"""

from __future__ import annotations

import io
import logging
import os
import re
import tempfile
import threading
import time
import zipfile
from collections import deque
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from PIL import Image, ImageOps

from .image_description import open_image
from .limits import ID_PATTERN, MAX_THUMBNAIL_SIDE, THUMBNAIL_SIDES
from .lru import LruCache
from .metadata import manifest_from_image
from .storage import layout
from .storage.base import (
    BlobAlreadyExistsError,
    BlobChange,
    BlobInfo,
    BlobNotFoundError,
    BlobStore,
    BlobStream,
)
from .storage.disk import DiskBlobStore

logger = logging.getLogger(__name__)

IMAGE_ID_PATTERN = re.compile(ID_PATTERN)
DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 200
MAX_IMAGE_SEARCH_LENGTH = 256
MAX_CACHED_MANIFESTS = 128
#: Leading bytes read to index an image before falling back to the whole object.
HEADER_BYTES = 1024 * 1024
MAX_ARCHIVE_BYTES = 1024 * 1024 * 1024

#: Sides rendered as soon as an image is published; others are made on request.
WARM_THUMBNAIL_SIDES = (512, 256)
THUMBNAIL_WARM_WORKERS = 2
THUMBNAIL_ENCODE_WORKERS = 4
THUMBNAIL_WEBP_METHOD = 4
THUMBNAIL_WEBP_QUALITY = 85
#: Without a watcher, reads reuse a listing younger than this.
RECONCILE_INTERVAL_SECONDS = 15.0
#: With a watcher, a full listing still runs this often to catch dropped events.
RESCAN_INTERVAL_SECONDS = 600.0
#: The areas a single-user installation shows: its owner's workspace and the system area.
DEFAULT_AREAS = (layout.workspace_area(layout.OWNER_WORKSPACE_ID), layout.SYSTEM_AREA)


class ImageNotFoundError(FileNotFoundError):
    """Raised when an image ID is absent from the current catalog."""


class InvalidImageRequest(ValueError):
    """Raised when an image API request is malformed."""


class GenerationDataNotFoundError(LookupError):
    """Raised when an image has no embedded imago manifest."""


class InvalidGenerationDataError(ValueError):
    """Raised when embedded imago metadata is invalid or unsupported."""


class ArchiveTooLargeError(ValueError):
    """Raised when a requested image archive would exceed the size ceiling."""


class _ThumbnailBudget:
    """Share decode capacity across HTTP and background workers."""

    def __init__(self, workers: int = THUMBNAIL_ENCODE_WORKERS):
        self._condition = threading.Condition()
        self._workers = workers
        self._active = 0
        self._waiting = [0, 0, 0]
        self._priorities: dict[str, int] = {}
        self._queued: dict[object, int] = {}

    def promote(self, key: str, priority: int) -> None:
        with self._condition:
            self._priorities[key] = min(priority, self._priorities.get(key, priority))
            previous = self._queued.get(key)
            if previous is not None and priority < previous:
                self._waiting[previous] -= 1
                self._waiting[priority] += 1
                self._queued[key] = priority
                self._condition.notify_all()

    def forget(self, key: str) -> None:
        with self._condition:
            self._priorities.pop(key, None)

    @contextmanager
    def acquire(self, priority: int, key: str | None = None):
        ticket = key if key is not None else object()
        with self._condition:
            priority = self._priorities.get(key, priority)
            self._queued[ticket] = priority
            self._waiting[priority] += 1
            self._condition.notify_all()
            try:
                while self._active >= self._workers or any(self._waiting[:self._queued[ticket]]):
                    self._condition.wait()
                self._active += 1
            finally:
                self._waiting[self._queued.pop(ticket)] -= 1
                self._condition.notify_all()
        try:
            yield
        finally:
            with self._condition:
                self._active -= 1
                self._condition.notify_all()


@dataclass(frozen=True)
class ImageRecord:
    """One image in the store, as the index knows it."""

    image_id: str
    origin: str
    relative_path: str
    key: str
    area: str
    width: int
    height: int
    image_format: str
    size: int
    etag: str
    modified_ns: int

    @property
    def revision(self) -> str:
        """Short token that changes whenever the object changes."""
        return layout.revision(self.etag)

    @property
    def blob_key(self) -> str:
        return self.key

    @property
    def image_key(self) -> layout.ImageKey:
        return layout.ImageKey(self.area, self.origin, self.key[len(self.area):])

    @property
    def name(self) -> str:
        return self.relative_path.rsplit("/", 1)[-1]

    @property
    def mtime_ns(self) -> int:
        return self.modified_ns

    def as_json(self, *, favorite: bool | None = None) -> dict[str, Any]:
        seconds, nanoseconds = divmod(self.modified_ns, 1_000_000_000)
        modified = (
            datetime.fromtimestamp(seconds, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
            + f".{nanoseconds:09d}+00:00"
        )
        base = f"/v1/images/{self.image_id}"
        payload: dict[str, Any] = {
            "id": self.image_id,
            "revision": self.revision,
            "origin": self.origin,
            "path": self.relative_path,
            "width": self.width,
            "height": self.height,
            "format": self.image_format.lower(),
            "size": self.size,
            "modified_at": modified,
            "urls": {
                "image": f"{base}?rev={quote(self.revision, safe='')}",
                "thumbnail": f"{base}/thumbnail",
                "generation_data": f"{base}/generation-data",
            },
        }
        if favorite is not None:
            payload["favorite"] = favorite
        return payload


@dataclass
class _Inspection:
    record: ImageRecord
    manifest: dict[str, Any] | None
    error: str | None


ChangeListener = Callable[[list[ImageRecord], list[str]], None]


class ImageCatalog:
    """In-memory index of one workspace's images in a :class:`BlobStore`."""

    def __init__(
        self,
        blob_store: BlobStore,
        *,
        state_dir: str | os.PathLike,
        areas: Iterable[str] = DEFAULT_AREAS,
    ):
        self.blob_store = blob_store
        self.state_dir = Path(state_dir).expanduser().resolve()
        self.areas = tuple(dict.fromkeys(areas))
        for area in self.areas:
            for other in self.areas:
                if area != other and (area.startswith(other) or other.startswith(area)):
                    raise ValueError(f"areas {area!r} and {other!r} overlap")
        # Imported late: the trash and favorites read this catalog's layout.
        from .favorites import FavoriteStore
        from .image_trash import ImageTrash

        self.favorites = FavoriteStore(self)
        self.trash = ImageTrash(self)

        self._lock = threading.RLock()
        self._reconcile_lock = threading.Lock()
        self._records: dict[str, ImageRecord] = {}
        self._ids_by_key: dict[str, str] = {}
        self._search_documents: dict[str, tuple[str, str]] = {}
        self._manifest_cache: LruCache[str, tuple[str, dict[str, Any] | None, str | None]] = LruCache(
            MAX_CACHED_MANIFESTS
        )
        self._unreadable: LruCache[str, str] = LruCache(1024)
        self._thumbnail_keys: set[str] = set()
        self._generation = 0
        self._ordered_records: tuple[ImageRecord, ...] | None = None
        self._gallery_records: tuple[ImageRecord, ...] | None = None
        self._gallery_positions: dict[str, int] = {}
        self._reconciled_at = 0.0
        self._scan_complete = False
        # The service's own writes while a listing runs: a listing leaves the
        # keys touched after it began alone, and an invalidation it raced
        # keeps the next read listing again.
        self._write_seq = 0
        self._touched: dict[str, int] = {}
        self._invalidations = 0
        self._listeners: list[ChangeListener] = []
        self._stop = threading.Event()
        self._watchers: list[threading.Thread] = []
        # Set once start()'s first listing is in: until then reads list for themselves.
        self._listed = threading.Event()

        self._thumbnail_gates: dict[str, tuple[threading.Lock, list[int]]] = {}
        self._gate_lock = threading.Lock()
        self._thumbnail_budget = _ThumbnailBudget()
        self._warm_queue: deque[str] = deque()
        self._backfill_queue: Iterable[str] = iter(())
        self._backfill_pending = False
        self._warming: set[str] = set()
        self._warm_workers = 0
        self._warm_lock = threading.Lock()

    @classmethod
    def on_disk(
        cls,
        media_root: str | os.PathLike,
        state_dir: str | os.PathLike,
        *,
        areas: Iterable[str] = DEFAULT_AREAS,
    ) -> ImageCatalog:
        """A catalog over a disk store rooted at ``media_root`` (media-dir on a
        node); renders below the root are written through the same store."""
        root = Path(media_root).expanduser().resolve()
        store = DiskBlobStore(root)
        from .storage import outputs

        outputs.bind(root, store)
        return cls(store, state_dir=state_dir, areas=areas)

    # ------------------------------------------------------------------ keys

    def parse_key(self, key: str) -> layout.ImageKey | None:
        """The area, origin and path of an image key this catalog shows."""
        for area in self.areas:
            parsed = layout.parse_image_key(key, area)
            if parsed is not None:
                return parsed
        return None

    # ----------------------------------------------------------- inspection

    def _inspect(self, key: str, info: BlobInfo) -> _Inspection | None:
        parsed = self.parse_key(key)
        if parsed is None:
            return None
        header = None
        if info.size > HEADER_BYTES:
            # PNG text chunks and JPEG EXIF precede the pixels, so the header
            # usually holds the size and the manifest; anything else is read whole.
            try:
                with self.blob_store.open(key, byte_range=(0, HEADER_BYTES - 1)) as stream:
                    header = self._read_header(stream.read_all())
            except BlobNotFoundError:
                return None
            except (OSError, ValueError):
                header = None
        if header is None:
            try:
                with self.blob_store.open(key) as stream:
                    data = stream.read_all()
                    info = stream.info
                header = self._read_header(data)
            except BlobNotFoundError:
                return None
            except (OSError, ValueError) as exc:
                # One file Pillow refuses is left out of the gallery, once per version.
                self._skip_unreadable(key, info.etag, exc)
                return None
        width, height, image_format, manifest, error = header
        if error is not None:
            logger.warning("could not index image metadata for %s: %s", key, error)
        if image_format not in {"PNG", "JPEG", "WEBP"} or width < 1 or height < 1:
            return None
        record = ImageRecord(
            image_id=parsed.image_id,
            origin=parsed.origin,
            relative_path=parsed.relative_path,
            key=key,
            area=parsed.area,
            width=width,
            height=height,
            image_format=image_format,
            size=info.size,
            etag=info.etag,
            modified_ns=int(info.last_modified.timestamp() * 1_000_000_000),
        )
        return _Inspection(record, manifest, error)

    @staticmethod
    def _read_header(data: bytes) -> tuple[int, int, str, dict[str, Any] | None, str | None]:
        """Size, format and manifest of an encoded image (or its leading bytes)."""
        with open_image(data) as image:
            width, height = image.size
            image_format = image.format or ""
            if image_format == "WEBP" and not image.info.get("exif") and len(data) == HEADER_BYTES:
                # WebP keeps EXIF after the pixels: a header alone cannot tell.
                raise ValueError("WebP metadata needs the whole file")
            try:
                return width, height, image_format, manifest_from_image(image), None
            except (OSError, ValueError) as exc:
                return width, height, image_format, None, str(exc)

    def _skip_unreadable(self, key: str, etag: str, error: Exception) -> None:
        with self._lock:
            if self._unreadable.get(key) == etag:
                return
            self._unreadable.put(key, etag)
        logger.warning("gallery skips unreadable image %s: %s", key, error)

    # ---------------------------------------------------------------- index

    def _changed_locked(self) -> None:
        self._generation += 1
        self._ordered_records = None
        self._gallery_records = None
        self._gallery_positions = {}

    def _store_locked(self, inspection: _Inspection) -> None:
        record = inspection.record
        previous_id = self._ids_by_key.get(record.key)
        if previous_id is not None and previous_id != record.image_id:
            self._records.pop(previous_id, None)
        self._records[record.image_id] = record
        self._ids_by_key[record.key] = record.image_id
        self._manifest_cache.put(record.image_id, (record.revision, inspection.manifest, inspection.error))
        self._search_documents[record.image_id] = (
            record.revision, self._document_for_record(record, inspection.manifest),
        )

    def _touch_locked(self, key: str) -> None:
        self._write_seq += 1
        self._touched[key] = self._write_seq

    def _drop_locked(self, image_id: str) -> ImageRecord | None:
        record = self._records.pop(image_id, None)
        if record is not None:
            self._ids_by_key.pop(record.key, None)
            self._search_documents.pop(image_id, None)
            self._manifest_cache.pop(image_id, None)
        return record

    def add_listener(self, listener: ChangeListener) -> None:
        """Call ``listener(updated_records, removed_ids)`` after changes found
        by a listing or the watcher (the service's own writes are not reported)."""
        self._listeners.append(listener)

    def _notify(self, updated: list[ImageRecord], removed: list[str]) -> None:
        if not updated and not removed:
            return
        for listener in list(self._listeners):
            try:
                listener(updated, removed)
            except Exception:
                logger.exception("image change listener failed")

    def reconcile(self, *, max_age: float = 0.0) -> None:
        """List every origin prefix and bring the index in line with the store.

        ``max_age`` reuses a listing younger than that many seconds.
        """
        with self._lock:
            if max_age > 0 and self._reconciled_at and time.monotonic() - self._reconciled_at < max_age:
                return
        with self._reconcile_lock:
            with self._lock:
                if max_age > 0 and self._reconciled_at and time.monotonic() - self._reconciled_at < max_age:
                    return
                known = dict(self._records)
                by_key = dict(self._ids_by_key)
                began = self._write_seq
                invalidations = self._invalidations
            complete = True
            seen: dict[str, BlobInfo] = {}
            for prefix in self.areas:
                try:
                    for info in self.blob_store.list(prefix):
                        if self.parse_key(info.key) is not None:
                            seen[info.key] = info
                except OSError as exc:
                    complete = False
                    logger.warning("catalog could not list %s: %s", prefix, exc)
            inspections: list[_Inspection] = []
            for key, info in seen.items():
                current = known.get(by_key.get(key, ""))
                if current is not None and current.etag == info.etag:
                    continue
                inspection = self._inspect(key, info)
                if inspection is not None:
                    inspections.append(inspection)
            removed: list[str] = []
            with self._lock:
                touched = {key for key, seq in self._touched.items() if seq > began}
                inspections = [item for item in inspections if item.record.key not in touched]
                for inspection in inspections:
                    self._store_locked(inspection)
                if complete:
                    for image_id, record in known.items():
                        if (
                            record.key not in seen
                            and record.key not in touched
                            and self._records.get(image_id) is record
                        ):
                            self._drop_locked(image_id)
                            removed.append(image_id)
                if inspections or removed:
                    self._changed_locked()
                fresh = complete and self._invalidations == invalidations
                self._reconciled_at = time.monotonic() if fresh else 0.0
                self._scan_complete = complete
                self._touched = {key: seq for key, seq in self._touched.items() if seq > began}
            self.favorites.reload()
            self._reload_thumbnail_keys()
        self._notify([inspection.record for inspection in inspections], removed)
        visible = [item.record.image_id for item in inspections if self._visible_in_gallery(item.record)]
        if visible:
            self.warm_thumbnails(visible)

    def invalidate(self) -> None:
        """Force the next read to list the store again."""
        with self._lock:
            self._reconciled_at = 0.0
            self._invalidations += 1

    def _watching(self) -> bool:
        return bool(self._watchers) and self._listed.is_set() and not self._stop.is_set()

    def _catch_up(self, max_age: float) -> None:
        """Bring the index up to date for a read without a running watcher:
        wait for start()'s first listing, or list the store."""
        if self._watchers and not self._stop.is_set() and not self._listed.is_set():
            self._listed.wait()
            return
        self.reconcile(max_age=max_age)

    def _fresh(self) -> None:
        if not self._watching():
            self._catch_up(RECONCILE_INTERVAL_SECONDS)

    def refresh_keys(self, keys: Iterable[str]) -> list[ImageRecord]:
        """Read ``keys`` again (written, replaced or removed) and update the index."""
        updated: list[_Inspection] = []
        removed: list[str] = []
        keys = list(dict.fromkeys(keys))
        with self._lock:
            for key in keys:
                self._touch_locked(key)
        for key in keys:
            info = self.blob_store.head(key) if self.parse_key(key) is not None else None
            if info is None:
                with self._lock:
                    image_id = self._ids_by_key.get(key)
                    if image_id is not None and self._drop_locked(image_id) is not None:
                        removed.append(image_id)
                continue
            inspection = self._inspect(key, info)
            if inspection is not None:
                updated.append(inspection)
        with self._lock:
            for inspection in updated:
                self._store_locked(inspection)
            if updated or removed:
                self._changed_locked()
        return [inspection.record for inspection in updated]

    def register_outputs(self, keys: Iterable[str]) -> bool:
        """Publish newly written output keys; ``True`` when every key indexed."""
        keys = [key for key in dict.fromkeys(keys) if key]
        records = self.refresh_keys(keys)
        visible = [record.image_id for record in records if self._visible_in_gallery(record)]
        if visible:
            self.warm_thumbnails(visible)
        return len(records) == len(keys)

    def _apply_changes(self, changes: list[BlobChange]) -> None:
        changed_keys: list[str] = []
        removed: list[str] = []
        for change in changes:
            if change.kind == "deleted":
                with self._lock:
                    doomed = [
                        (key, image_id)
                        for key, image_id in self._ids_by_key.items()
                        if key == change.key or key.startswith(f"{change.key}/")
                    ]
                    for key, image_id in doomed:
                        self._touch_locked(key)
                        self._drop_locked(image_id)
                    doomed = [image_id for _key, image_id in doomed]
                    if doomed:
                        self._changed_locked()
                removed.extend(doomed)
            elif self.parse_key(change.key) is not None:
                changed_keys.append(change.key)
        updated = self.refresh_keys(changed_keys) if changed_keys else []
        self._notify(updated, removed)
        visible = [record.image_id for record in updated if self._visible_in_gallery(record)]
        if visible:
            self.warm_thumbnails(visible)

    def start(self) -> None:
        """Follow the store's changes in the background, starting with a full
        listing that does not hold up the caller: a large library takes a
        while to list, and the service answers requests meanwhile (reads wait
        for the listing rather than missing images)."""
        if self._watchers:
            return
        self._stop.clear()
        self._listed.clear()
        thread = threading.Thread(target=self._first_listing, name="catalog-listing", daemon=True)
        thread.start()
        self._watchers.append(thread)
        for prefix in self.areas:
            thread = threading.Thread(target=self._watch_loop, args=(prefix,), name="catalog-watch", daemon=True)
            thread.start()
            self._watchers.append(thread)
        thread = threading.Thread(target=self._maintenance_loop, name="catalog-maintenance", daemon=True)
        thread.start()
        self._watchers.append(thread)

    def _first_listing(self) -> None:
        started = time.monotonic()
        try:
            self.reconcile()
        except Exception:
            logger.exception("listing the image store failed; reads will list it again")
            self.invalidate()
        finally:
            self._listed.set()
        with self._lock:
            count = len(self._records)
        logger.info("indexed %d images in %.1f s", count, time.monotonic() - started)

    def _watch_loop(self, prefix: str) -> None:
        while not self._stop.is_set():
            try:
                for batch in self.blob_store.watch(prefix, stop=self._stop):
                    self._apply_changes(batch)
            except Exception:
                logger.exception("watching %s failed; relisting", prefix)
                self.invalidate()
                if self._stop.wait(30):
                    return
                self.reconcile()

    def _maintenance_loop(self) -> None:
        while not self._stop.wait(RESCAN_INTERVAL_SECONDS):
            try:
                self.reconcile()
                self.trash.purge_expired()
                self.prune_thumbnails()
            except Exception:
                logger.exception("catalog maintenance failed")

    # --------------------------------------------------------------- order

    @staticmethod
    def _order_key(record: ImageRecord) -> tuple[int, str, str]:
        return (record.modified_ns, record.origin, record.relative_path)

    def _gallery_snapshot(self) -> tuple[ImageRecord, ...]:
        with self._lock:
            if self._gallery_records is not None:
                return self._gallery_records
            generation = self._generation
            records = tuple(self._records.values())
        ordered = tuple(sorted(records, key=self._order_key, reverse=True))
        gallery = tuple(record for record in ordered if self._visible_in_gallery(record))
        positions = {record.image_id: index for index, record in enumerate(gallery)}
        with self._lock:
            if generation == self._generation:
                self._ordered_records = ordered
                self._gallery_records = gallery
                self._gallery_positions = positions
        return gallery

    @staticmethod
    def _visible_in_gallery(record: ImageRecord) -> bool:
        return record.origin in layout.GALLERY_ORIGINS

    # -------------------------------------------------------------- search

    @staticmethod
    def _metadata_search_fields(manifest: dict[str, Any]) -> list[str]:
        fields: list[str] = []
        prompt = manifest.get("prompt")
        if isinstance(prompt, dict):
            for key in ("positive", "rendered_positive", "negative"):
                value = prompt.get(key)
                if isinstance(value, str):
                    fields.append(value)
        models = manifest.get("models")
        if isinstance(models, dict):
            # Every model the manifest names, whichever stage or backend recorded it.
            fields.extend(value for value in models.values() if isinstance(value, str))
            loras = models.get("loras")
            if isinstance(loras, list):
                for lora in loras:
                    if isinstance(lora, dict) and isinstance(lora.get("name"), str):
                        fields.append(lora["name"])
        return fields

    def _document_for_record(self, record: ImageRecord, manifest: dict[str, Any] | None) -> str:
        fields = [
            record.relative_path,
            record.image_format,
            record.origin,
            f"{record.width}x{record.height}",
        ]
        if manifest is not None:
            fields.extend(self._metadata_search_fields(manifest))
        return "\n".join(fields).casefold()

    def search(
        self,
        *,
        limit: int = DEFAULT_PAGE_SIZE,
        cursor: str | None = None,
        query: str | None = None,
        origin: str | None = None,
        favorites: frozenset[str] | None = None,
    ) -> tuple[list[ImageRecord], str | None, int]:
        if not 1 <= limit <= MAX_PAGE_SIZE:
            raise InvalidImageRequest(f"limit must be between 1 and {MAX_PAGE_SIZE}")
        normalized_query = (query or "").strip()
        if len(normalized_query) > MAX_IMAGE_SEARCH_LENGTH:
            raise InvalidImageRequest(f"image search must be at most {MAX_IMAGE_SEARCH_LENGTH} characters")
        if origin and origin not in layout.GALLERY_ORIGINS:
            raise InvalidImageRequest(f"origin must be one of: {', '.join(sorted(layout.GALLERY_ORIGINS))}")
        if cursor is not None and not IMAGE_ID_PATTERN.fullmatch(cursor):
            raise InvalidImageRequest("cursor is invalid")
        terms = tuple(normalized_query.casefold().split())

        self._fresh()
        records: tuple[ImageRecord, ...] | list[ImageRecord] = self._gallery_snapshot()
        if origin:
            records = [record for record in records if record.origin == origin]
        if favorites is not None:
            records = [record for record in records if record.image_id in favorites]
        if terms:
            with self._lock:
                documents = dict(self._search_documents)
            records = [
                record
                for record in records
                if all(term in documents.get(record.image_id, ("", ""))[1] for term in terms)
            ]
        start = 0
        if cursor is not None:
            with self._lock:
                position = self._gallery_positions.get(cursor) if records is self._gallery_records else None
            if position is not None:
                start = position + 1
            else:
                start = next((index + 1 for index, item in enumerate(records) if item.image_id == cursor), -1)
                if start < 0:
                    raise InvalidImageRequest("cursor no longer exists")
        page = list(records[start : start + limit])
        next_cursor = page[-1].image_id if page and start + len(page) < len(records) else None
        return page, next_cursor, len(records)

    def count_visible(self, image_ids: frozenset[str]) -> int:
        """How many of ``image_ids`` the gallery currently shows."""
        self._gallery_snapshot()
        with self._lock:
            positions = self._gallery_positions
            return sum(1 for image_id in image_ids if image_id in positions)

    def get(
        self,
        image_id: str,
        *,
        revision: str | None = None,
        _reconcile: bool = True,
    ) -> ImageRecord:
        if not IMAGE_ID_PATTERN.fullmatch(image_id):
            raise ImageNotFoundError(image_id)
        with self._lock:
            record = self._records.get(image_id)
        if record is None and _reconcile and not self._watching():
            # Without a watcher, a miss lists the store again: the image may
            # have been written since the last listing.
            self._catch_up(0.0)
            with self._lock:
                record = self._records.get(image_id)
        if record is None:
            raise ImageNotFoundError(image_id)
        if revision is not None and record.revision != revision:
            raise ImageNotFoundError(f"image revision no longer exists: {image_id}")
        return record

    def get_many(self, image_ids: Iterable[str]) -> tuple[list[ImageRecord], list[str]]:
        ids = list(dict.fromkeys(image_ids))
        self._fresh()
        found: list[ImageRecord] = []
        missing: list[str] = []
        with self._lock:
            for image_id in ids:
                record = self._records.get(image_id)
                if record is None:
                    missing.append(image_id)
                else:
                    found.append(record)
        return found, missing

    def resolve_key(self, key: str) -> ImageRecord:
        """The record of the image stored at ``key``."""
        if not isinstance(key, str) or not key or len(key) > 1024:
            raise InvalidImageRequest("image key must be a non-empty store key")
        parsed = self.parse_key(key)
        if parsed is None:
            raise ImageNotFoundError(f"image output not found: {key}")
        return self.get(parsed.image_id)

    # ----------------------------------------------------------- contents

    def open_image_blob(self, record: ImageRecord, byte_range: tuple[int, int] | None = None) -> BlobStream:
        """Open ``record``'s version of the image; a file removed or replaced
        behind the service's back is re-read into the index and answers
        not found, so new bytes never go out under the old revision."""
        try:
            stream = self.blob_store.open(record.key, byte_range=byte_range)
        except BlobNotFoundError as exc:
            self.refresh_keys([record.key])
            raise ImageNotFoundError(record.image_id) from exc
        if stream.info.etag != record.etag:
            stream.close()
            self.refresh_keys([record.key])
            raise ImageNotFoundError(f"image revision no longer exists: {record.image_id}")
        return stream

    def read_image_bytes(self, record: ImageRecord) -> bytes:
        with self.open_image_blob(record) as stream:
            return stream.read_all()

    def presign_image_url(
        self,
        record: ImageRecord,
        *,
        ttl_seconds: int = 900,
        download_name: str | None = None,
        inline: bool = True,
    ) -> str | None:
        return self.blob_store.presign_get(
            record.key, ttl_seconds=ttl_seconds, download_name=download_name, inline=inline,
        )

    def presign_thumbnail_url(self, blob_key: str, *, ttl_seconds: int = 900) -> str | None:
        return self.blob_store.presign_get(blob_key, ttl_seconds=ttl_seconds)

    def generation_data(
        self,
        image_id: str,
        *,
        expected_revision: str | None = None,
    ) -> dict[str, Any]:
        record = self.get(image_id, revision=expected_revision)
        with self._lock:
            cached = self._manifest_cache.get(record.image_id)
        if cached is None or cached[0] != record.revision:
            try:
                data = self.read_image_bytes(record)
                with open_image(data) as image:
                    manifest, error = manifest_from_image(image), None
            except ValueError as exc:
                manifest, error = None, str(exc)
            cached = (record.revision, manifest, error)
            with self._lock:
                self._manifest_cache.put(record.image_id, cached)
        _revision, manifest, error = cached
        if error is not None:
            raise InvalidGenerationDataError(error)
        if manifest is None:
            raise GenerationDataNotFoundError(image_id)
        return deepcopy(manifest)

    # ---------------------------------------------------------- thumbnails

    def _reload_thumbnail_keys(self) -> None:
        try:
            keys = {
                info.key for area in self.areas for info in self.blob_store.list(layout.thumbnail_prefix(area))
            }
        except OSError:
            return
        with self._lock:
            self._thumbnail_keys = keys

    def _thumbnail_exists(self, key: str) -> bool:
        with self._lock:
            if key in self._thumbnail_keys:
                return True
        if self.blob_store.head(key) is None:
            return False
        with self._lock:
            self._thumbnail_keys.add(key)
        return True

    @staticmethod
    def _encode_thumbnail(data: bytes, max_side: int) -> bytes:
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
            image.save(buffer, format="WEBP", quality=THUMBNAIL_WEBP_QUALITY, method=THUMBNAIL_WEBP_METHOD)
        return buffer.getvalue()

    @staticmethod
    def thumbnail_key(record: ImageRecord, side: int) -> str:
        return layout.thumbnail_key(record.area, record.image_id, record.revision, side)

    def thumbnail_blob(
        self,
        image_id: str,
        max_side: int,
        *,
        expected_revision: str | None = None,
        _priority: int = 0,
    ) -> tuple[str, ImageRecord, int]:
        """Make sure the WebP thumbnail is in the store; ``(key, record, side)``."""
        if not 1 <= max_side <= MAX_THUMBNAIL_SIDE:
            raise InvalidImageRequest(f"max_side must be between 1 and {MAX_THUMBNAIL_SIDE}")
        # Thumbnails exist only at the fixed sides, so a client cannot fill
        # the store with one object per distinct size.
        side = next(candidate for candidate in THUMBNAIL_SIDES if candidate >= max_side)
        record = self.get(image_id, revision=expected_revision, _reconcile=_priority == 0)
        key = self.thumbnail_key(record, side)
        if self._thumbnail_exists(key):
            return key, record, side
        gate = self._acquire_thumbnail_gate(key, _priority)
        try:
            with gate:
                if self._thumbnail_exists(key):
                    return key, record, side
                larger = next(
                    (
                        candidate_key
                        for candidate in THUMBNAIL_SIDES
                        if candidate > side
                        and self._thumbnail_exists(candidate_key := self.thumbnail_key(record, candidate))
                    ),
                    None,
                )
                with self._thumbnail_budget.acquire(_priority, key):
                    if larger is not None:
                        with self.blob_store.open(larger) as stream:
                            source = stream.read_all()
                    else:
                        source = self.read_image_bytes(record)
                    encoded = self._encode_thumbnail(source, side)
                try:
                    self.blob_store.put(key, encoded, "image/webp")
                except BlobAlreadyExistsError:
                    pass
                with self._lock:
                    self._thumbnail_keys.add(key)
                return key, record, side
        finally:
            self._release_thumbnail_gate(key)

    def _acquire_thumbnail_gate(self, name: str, priority: int = 0) -> threading.Lock:
        with self._gate_lock:
            entry = self._thumbnail_gates.get(name)
            if entry is None:
                entry = (threading.Lock(), [0])
                self._thumbnail_gates[name] = entry
            entry[1][0] += 1
            self._thumbnail_budget.promote(name, priority)
            return entry[0]

    def _release_thumbnail_gate(self, name: str) -> None:
        with self._gate_lock:
            entry = self._thumbnail_gates.get(name)
            if entry is None:
                return
            entry[1][0] -= 1
            if entry[1][0] <= 0:
                self._thumbnail_gates.pop(name, None)
                self._thumbnail_budget.forget(name)

    def warm_thumbnails(self, image_ids: Iterable[str], *, backfill: bool = False) -> None:
        """Render the common thumbnail sides off the request path."""
        with self._warm_lock:
            if backfill:
                self._backfill_queue = iter(image_ids)
                self._backfill_pending = True
            else:
                for image_id in dict.fromkeys(image_ids):
                    if image_id not in self._warming:
                        self._warming.add(image_id)
                        self._warm_queue.append(image_id)
            starting = min(
                THUMBNAIL_WARM_WORKERS - self._warm_workers,
                THUMBNAIL_WARM_WORKERS if self._backfill_pending else len(self._warm_queue),
            )
            self._warm_workers += max(0, starting)
        for _ in range(max(0, starting)):
            threading.Thread(target=self._warm_loop, name="thumbnail-warm", daemon=True).start()

    def _warm_loop(self) -> None:
        while True:
            with self._warm_lock:
                priority = 1
                if self._warm_queue:
                    image_id = self._warm_queue.popleft()
                else:
                    priority = 2
                    image_id = next(self._backfill_queue, None)
                    if image_id is None:
                        self._backfill_pending = False
                        self._warm_workers -= 1
                        return
                    if image_id in self._warming:
                        continue
                    self._warming.add(image_id)
            try:
                for side in WARM_THUMBNAIL_SIDES:
                    self.thumbnail_blob(image_id, side, _priority=priority)
            except (ImageNotFoundError, InvalidImageRequest, OSError) as exc:
                logger.debug("thumbnail warm skipped for %s: %s", image_id, exc)
            except Exception:
                logger.exception("thumbnail warm failed for %s", image_id)
            finally:
                with self._warm_lock:
                    self._warming.discard(image_id)

    def warm_missing_thumbnails(self) -> int:
        """Queue the images whose common thumbnails are not in the store."""
        self._fresh()
        records = self._gallery_snapshot()
        pending = [
            record.image_id
            for record in records
            if not all(self._thumbnail_exists(self.thumbnail_key(record, side)) for side in WARM_THUMBNAIL_SIDES)
        ]
        if pending:
            logger.info("warming %d missing thumbnail sets", len(pending))
            self.warm_thumbnails(pending, backfill=True)
        return len(pending)

    def wait_for_thumbnail_warm(self, timeout: float = 30.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._warm_lock:
                if not self._warming and not self._backfill_pending:
                    return True
            time.sleep(0.01)
        with self._warm_lock:
            return not self._warming and not self._backfill_pending

    def delete_thumbnails(self, area: str, image_id: str) -> int:
        """Delete every thumbnail of ``image_id`` (any revision and side)."""
        prefix = f"{layout.thumbnail_prefix(area)}{image_id[:2]}/"
        removed = 0
        for info in list(self.blob_store.list(prefix)):
            parsed = layout.parse_thumbnail_key(info.key)
            if parsed is not None and parsed[0] == image_id and self.blob_store.delete(info.key):
                removed += 1
                with self._lock:
                    self._thumbnail_keys.discard(info.key)
        return removed

    def prune_thumbnails(self) -> int:
        """Delete thumbnails of images that are neither indexed (at their
        current revision) nor in the trash. Runs only after a complete listing."""
        with self._lock:
            if not self._scan_complete:
                return 0
            current = {record.image_id: record.revision for record in self._records.values()}
        trashed = {entry.image_id for entry in self.trash.entries()}
        removed = 0
        thumbnails = [info for area in self.areas for info in self.blob_store.list(layout.thumbnail_prefix(area))]
        for info in thumbnails:
            parsed = layout.parse_thumbnail_key(info.key)
            if parsed is None:
                continue
            image_id, revision, side = parsed
            if image_id in trashed or (current.get(image_id) == revision and side in THUMBNAIL_SIDES):
                continue
            with self._gate_lock:
                if info.key in self._thumbnail_gates:
                    continue
            if self.blob_store.delete(info.key):
                removed += 1
                with self._lock:
                    self._thumbnail_keys.discard(info.key)
        if removed:
            logger.info("removed %d obsolete thumbnails", removed)
        return removed

    # -------------------------------------------------------------- delete

    def delete(
        self,
        image_id: str,
        *,
        _reconcile: bool = True,
    ) -> ImageRecord:
        """Move an image into the trash; its thumbnails and favorite marker stay
        so a restore brings it back as it was."""
        record = self.get(image_id, _reconcile=_reconcile)
        target = layout.trash_key(time.time_ns(), record.image_key)
        with self._lock:
            self._touch_locked(record.key)
        try:
            self.blob_store.rename(record.key, target)
        except BlobNotFoundError as exc:
            with self._lock:
                self._drop_locked(image_id)
                self._changed_locked()
            raise ImageNotFoundError(image_id) from exc
        with self._lock:
            self._drop_locked(image_id)
            self._changed_locked()
        return record

    def delete_many(
        self,
        image_ids: Iterable[str],
    ) -> tuple[list[str], list[str], list[str]]:
        """Move several images into the trash; one failure does not stop the rest."""
        records, missing = self.get_many(image_ids)
        deleted: list[str] = []
        failed: list[str] = []
        for record in records:
            try:
                self.delete(record.image_id, _reconcile=False)
            except ImageNotFoundError:
                missing.append(record.image_id)
            except OSError:
                logger.exception("bulk image deletion failed for %s", record.image_id)
                failed.append(record.image_id)
            else:
                deleted.append(record.image_id)
        return deleted, missing, failed

    def remove_tree(self, prefix: str) -> int:
        """Delete for good every image under the key ``prefix`` (a comparison
        run's outputs) with its thumbnails and favorite marker."""
        prefix = prefix.rstrip("/") + "/"
        removed = 0
        for info in list(self.blob_store.list(prefix)):
            parsed = self.parse_key(info.key)
            with self._lock:
                self._touch_locked(info.key)
            if self.blob_store.delete(info.key):
                removed += 1
            if parsed is not None:
                self.delete_thumbnails(parsed.area, parsed.image_id)
                self.favorites.remove(parsed.image_id, area=parsed.area)
                with self._lock:
                    if self._drop_locked(parsed.image_id) is not None:
                        self._changed_locked()
        return removed

    def close(self) -> None:
        self._stop.set()
        for thread in self._watchers:
            thread.join(timeout=5)
        self._watchers.clear()
        with self._warm_lock:
            for image_id in self._warm_queue:
                self._warming.discard(image_id)
            self._warm_queue.clear()
            self._backfill_queue = iter(())
            self._backfill_pending = False


def _build_image_archive(
    catalog: ImageCatalog,
    image_ids: Iterable[str],
) -> tuple[Path, int, list[str]]:
    """Pack the requested images from the store into a temporary ZIP file."""
    records, skipped = catalog.get_many(image_ids)
    total = 0
    for record in records:
        total += record.size
        if total > MAX_ARCHIVE_BYTES:
            raise ArchiveTooLargeError(f"the selected images exceed {MAX_ARCHIVE_BYTES} bytes")
    if not records:
        raise ImageNotFoundError("none of the requested images are available")
    handle, raw_path = tempfile.mkstemp(prefix="imago-archive-", suffix=".zip")
    os.close(handle)
    archive = Path(raw_path)
    try:
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as bundle:
            used: set[str] = set()
            for record in records:
                name = f"{record.origin}/{record.relative_path}"
                if name in used:
                    stem = Path(name)
                    name = f"{stem.with_suffix('')}-{record.image_id[:8]}{stem.suffix}"
                used.add(name)
                with catalog.open_image_blob(record) as stream, bundle.open(name, "w") as member:
                    for chunk in stream.iter_chunks():
                        member.write(chunk)
    except BaseException:
        archive.unlink(missing_ok=True)
        raise
    return archive, len(records), skipped
