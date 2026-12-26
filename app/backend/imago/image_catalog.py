"""The gallery's image catalog: records of every published image under the
output roots, their thumbnails, generation manifests and archives."""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import tempfile
import threading
import time
import zipfile
from collections import deque
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cached_property
from hashlib import blake2b
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote

from PIL import Image, ImageOps

from .lru import LruCache
from .image_description import open_image
from .output_paths import comparison_run_id_from_subdir
from .image_catalog_index import GalleryIndex
from .image_trash import ImageTrash
from .limits import ID_PATTERN, MAX_THUMBNAIL_SIDE, THUMBNAIL_SIDES
from .metadata import manifest_from_image, read_generation_manifest
from .state import StatIdentity, atomic_file, stat_identity

logger = logging.getLogger(__name__)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
IMAGE_ID_PATTERN = re.compile(ID_PATTERN)
DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 200

# Sides warmed in the background as soon as an image is published, so gallery
# tiles and the detail preview are served from cache instead of paying for a
# decode of the original.
WARM_THUMBNAIL_SIDES = THUMBNAIL_SIDES
THUMBNAIL_WARM_WORKERS = 2
THUMBNAIL_ENCODE_WORKERS = 4
# WebP effort. 4 encodes a 512px tile in roughly half the time of 6 and costs
# about three percent more bytes, which is the better trade for a gallery that
# renders dozens of tiles at once.
THUMBNAIL_WEBP_METHOD = 4
THUMBNAIL_WEBP_QUALITY = 85
THUMBNAIL_FILE_PATTERN = re.compile(
    r"(?P<image_id>[0-9a-f]{32})-(?P<revision>[0-9a-f]{24})-(?P<side>[1-9][0-9]{0,3})\.webp"
)
#: A thumbnail an interrupted write left behind (``state.atomic_file`` names).
THUMBNAIL_TEMP_PATTERN = re.compile(
    r"\.[0-9a-f]{32}-[0-9a-f]{24}-(?P<side>[1-9][0-9]{0,3})\.webp\.[a-z0-9_]{8}\.tmp\.webp"
)
THUMBNAIL_TEMP_MAX_AGE = 3600
# A full walk stats every file under every root, so repeat reads inside this
# window reuse the previous scan. The service publishes what it writes and
# deletes directly, and a miss always forces a fresh walk, so a newly
# rendered image is never hidden; the walk only finds changes made outside
# the service.
RECONCILE_INTERVAL_SECONDS = 15.0
MAX_IMAGE_SEARCH_LENGTH = 256
MAX_CACHED_MANIFESTS = 128

MAX_ARCHIVE_BYTES = 1024 * 1024 * 1024


class ImageNotFoundError(FileNotFoundError):
    """Raised when an image ID is absent from the current output catalog."""


class InvalidImageRequest(ValueError):
    """Raised when an image API request is malformed."""


class GenerationDataNotFoundError(LookupError):
    """Raised when an image has no embedded imago manifest."""


class InvalidGenerationDataError(ValueError):
    """Raised when embedded imago metadata is invalid or unsupported."""


class _ThumbnailBudget:
    """Share decode capacity across HTTP, label, and background workers."""

    def __init__(self, workers: int = THUMBNAIL_ENCODE_WORKERS):
        self._condition = threading.Condition()
        self._workers = workers
        self._active = 0
        self._waiting = [0, 0, 0]
        self._priorities: dict[str, int] = {}
        self._queued: dict[object, int] = {}

    def promote(self, key: str, priority: int) -> None:
        with self._condition:
            self._priorities[key] = min(
                priority, self._priorities.get(key, priority),
            )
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
                while (
                    self._active >= self._workers
                    or any(self._waiting[:self._queued[ticket]])
                ):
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
    image_id: str
    origin: str
    relative_path: str
    path: Path
    width: int
    height: int
    image_format: str
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int

    @property
    def identity(self) -> StatIdentity:
        """The file version this record describes (``state.stat_identity``)."""
        return (self.device, self.inode, self.size, self.mtime_ns, self.ctime_ns)

    def matches(self, stat: os.stat_result) -> bool:
        """Whether ``stat`` is still the file version this record describes."""
        return self.identity == stat_identity(stat)

    @cached_property
    def revision(self) -> str:
        """Short token that changes whenever the file on disk changes."""
        identity = (
            f"{self.device:x}-{self.inode:x}-{self.mtime_ns:x}-"
            f"{self.ctime_ns:x}-{self.size:x}"
        )
        return blake2b(identity.encode(), digest_size=12).hexdigest()

    def as_json(self, *, favorite: bool | None = None) -> dict[str, Any]:
        seconds, nanoseconds = divmod(self.mtime_ns, 1_000_000_000)
        modified = (
            datetime.fromtimestamp(seconds, tz=timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%S"
            )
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
        # Callers without a favourites store omit the key entirely rather than
        # asserting a default the record cannot know.
        if favorite is not None:
            payload["favorite"] = favorite
        return payload


class ImageCatalog:
    """Filesystem-backed catalog restricted to configured output roots."""

    def __init__(
        self,
        output_dir: str | os.PathLike,
        state_dir: str | os.PathLike,
        job_output_dir: str | os.PathLike | None = None,
        idle_output_dir: str | os.PathLike | None = None,
    ):
        self.output_root = Path(output_dir).expanduser().resolve()
        self.output_roots = {"source": self.output_root}
        for origin, configured_root in (
            ("job", job_output_dir),
            ("idle", idle_output_dir),
        ):
            if configured_root is None:
                continue
            root = Path(configured_root).expanduser().resolve()
            for existing_origin, existing_root in self.output_roots.items():
                if (
                    root == existing_root
                    or root.is_relative_to(existing_root)
                    or existing_root.is_relative_to(root)
                ):
                    raise ValueError(
                        f"{existing_origin} and {origin} output roots must be "
                        "separate, non-overlapping directories"
                    )
            self.output_roots[origin] = root
        self.thumbnail_root = (
            Path(state_dir).expanduser().resolve() / "thumbnails"
        )
        self.trash = ImageTrash(self.output_roots, self._image_id)
        self._records: dict[str, ImageRecord] = {}
        self._lock = threading.RLock()
        self._reconcile_lock = threading.Lock()
        self._generation = 0
        self._mutations: dict[str, int] = {}
        self._invalidations = 0
        self._ordered_records: tuple[ImageRecord, ...] | None = None
        self._ordered_positions: dict[str, int] = {}
        self._gallery_records: tuple[ImageRecord, ...] | None = None
        self._gallery_positions: dict[str, int] = {}
        self._manifest_cache: LruCache[
            str, tuple[str, dict[str, Any] | None, str | None]
        ] = LruCache(MAX_CACHED_MANIFESTS)
        # Encoding must not run under the catalog lock, so each thumbnail gets
        # its own gate: concurrent requests for different images proceed in
        # parallel while requests for the same one wait instead of duplicating
        # the work.
        self._thumbnail_gates: dict[str, tuple[threading.Lock, list[int]]] = {}
        self._gate_lock = threading.Lock()
        self._thumbnail_budget = _ThumbnailBudget()
        # New/replaced records extract metadata from the header already opened
        # for dimensions. Searches then operate on revision-keyed documents.
        self._search_documents: dict[str, tuple[str, str]] = {}
        # Files Pillow refused, by the version refused, so each is logged once.
        self._unreadable: LruCache[Path, StatIdentity] = LruCache(1024)
        try:
            self._index: GalleryIndex | None = GalleryIndex(state_dir)
            for row in self._index.load():
                root = self.output_roots.get(row["origin"])
                relative = Path(row["relative"])
                if root is None or relative.is_absolute() or ".." in relative.parts or not relative.parts:
                    continue
                record = ImageRecord(
                    row["id"], row["origin"], row["relative"], root / relative,
                    row["width"], row["height"], row["format"], row["device"],
                    row["inode"], row["size"], row["mtime"], row["ctime"],
                )
                if record.revision != row["revision"]:
                    continue
                self._records[record.image_id] = record
                if row["document"] is not None:
                    self._search_documents[record.image_id] = (record.revision, row["document"])
        except (OSError, sqlite3.Error) as exc:
            self._index = None
            logger.warning("gallery index unavailable; filesystem reconciliation remains authoritative: %s", exc)
        self._reconciled_at = 0.0
        self._direct_update_at = 0.0
        self._scan_incomplete = False
        self._thumbnail_cleanup_lock = threading.Lock()
        # Tiles are warmed off the request path, so a freshly rendered image is
        # already cached by the time the gallery asks for it. Workers are
        # daemon threads that exit once the queue drains, so no catalog leaves
        # a pool behind for the life of the process.
        self._warm_queue: deque[str] = deque()
        self._backfill_queue: Iterable[str] = iter(())
        self._backfill_pending = False
        self._warming: set[str] = set()
        self._warm_workers = 0
        self._warm_lock = threading.Lock()

    def warm_thumbnails(
        self, image_ids: Iterable[str], *, backfill: bool = False,
    ) -> None:
        """Queue background encoding for images that have no cached tiles.

        Generating a tile on first request costs about 90 ms, which a gallery
        page pays for every visible image at once. Doing it when the image is
        published moves that cost off the read path entirely.
        """
        with self._warm_lock:
            if backfill:
                # Only active backfill items enter the work queue. Published
                # outputs can jump ahead of the rest of this lazy iterator.
                self._backfill_queue = iter(image_ids)
                self._backfill_pending = True
            else:
                for image_id in dict.fromkeys(image_ids):
                    if image_id in self._warming:
                        continue
                    self._warming.add(image_id)
                    self._warm_queue.append(image_id)
            starting = min(
                THUMBNAIL_WARM_WORKERS - self._warm_workers,
                THUMBNAIL_WARM_WORKERS
                if self._backfill_pending else len(self._warm_queue),
            )
            self._warm_workers += max(0, starting)
        for _ in range(max(0, starting)):
            threading.Thread(
                target=self._warm_loop,
                name="thumbnail-warm",
                daemon=True,
            ).start()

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
                # Largest first: the smaller sides then downscale the tile this
                # produced instead of decoding the original again.
                for side in sorted(WARM_THUMBNAIL_SIDES, reverse=True):
                    self.thumbnail(image_id, side, _priority=priority)
            except (ImageNotFoundError, InvalidImageRequest, OSError) as exc:
                logger.debug(
                    "thumbnail warm skipped for %s: %s", image_id, exc
                )
            except Exception:
                logger.exception("thumbnail warm failed for %s", image_id)
            finally:
                with self._warm_lock:
                    self._warming.discard(image_id)

    def warm_missing_thumbnails(self) -> int:
        """Queue every catalogued image that has no cached gallery tile.

        Warming on publish only covers images rendered from now on, so an
        existing library would still pay a decode per tile the first time it
        is scrolled. Returns the number of images queued.
        """
        try:
            self.reconcile(max_age=RECONCILE_INTERVAL_SECONDS)
        except OSError:
            logger.debug("thumbnail backfill skipped: catalog walk failed")
            return 0
        if not self._scan_incomplete:
            try:
                removed = self.prune_thumbnails()
                if removed:
                    logger.info("removed %d orphaned or obsolete thumbnails", removed)
            except OSError:
                logger.exception("thumbnail cache cleanup failed")
        records = self._gallery_snapshot()
        largest = max(WARM_THUMBNAIL_SIDES)
        try:
            with os.scandir(self.thumbnail_root) as entries:
                cached = {entry.name for entry in entries}
        except FileNotFoundError:
            cached = set()
        pending = [
            record.image_id
            for record in records
            if self._thumbnail_path(record, largest).name not in cached
        ]
        if pending:
            logger.info("warming %d missing thumbnail sets", len(pending))
            self.warm_thumbnails(pending, backfill=True)
        return len(pending)

    def wait_for_thumbnail_warm(self, timeout: float = 30.0) -> bool:
        """Block until queued warming finishes. Returns False on timeout.

        The service never waits on warming; this is the synchronization point
        tests use to observe the background warm deterministically."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._warm_lock:
                if not self._warming and not self._backfill_pending:
                    return True
            time.sleep(0.01)
        with self._warm_lock:
            return not self._warming and not self._backfill_pending

    def close(self) -> None:
        """Drop queued warming; running workers finish their current tile."""
        with self._warm_lock:
            for image_id in self._warm_queue:
                self._warming.discard(image_id)
            self._warm_queue.clear()
            self._backfill_queue = iter(())
            self._backfill_pending = False

    def _sync_index(self, records: Iterable[ImageRecord], removed: Iterable[str] = ()) -> None:
        if self._index is None:
            return
        records = tuple(records)
        with self._lock:
            documents = [self._search_documents.get(record.image_id) for record in records]
        rows = []
        for record, document in zip(records, documents):
            rows.append((record.image_id, record.revision, record.origin, record.relative_path,
                         record.width, record.height, record.image_format, record.device,
                         record.inode, record.size, record.mtime_ns, record.ctime_ns,
                         document[1] if document is not None and document[0] == record.revision else None))
        try:
            self._index.update(rows, removed)
        except (OSError, sqlite3.Error) as exc:
            logger.warning("could not update gallery index; filesystem reconciliation remains authoritative: %s", exc)

    @staticmethod
    def _image_id(relative_path: str, origin: str = "source") -> str:
        identity = (
            relative_path
            if origin == "source"
            else f"{origin}\0{relative_path}"
        )
        return blake2b(identity.encode(), digest_size=16).hexdigest()

    @staticmethod
    def _safe_file(file: Path, root: Path) -> Path | None:
        try:
            if file.is_symlink() or not file.is_file():
                return None
            resolved = file.resolve()
            resolved.relative_to(root)
        except (OSError, ValueError):
            return None
        return resolved

    def _record(
        self,
        origin: str,
        root: Path,
        file: Path,
        previous: ImageRecord | None,
        scanned_stat: os.stat_result | None = None,
    ) -> ImageRecord | None:
        if (
            scanned_stat is not None
            and previous is not None
            and previous.path == file
            and previous.matches(scanned_stat)
        ):
            return previous
        safe = self._safe_file(file, root)
        if safe is None:
            return None
        try:
            relative = safe.relative_to(root)
        except ValueError:
            return None
        if any(part.startswith(".") for part in relative.parts):
            return None
        relative_path = relative.as_posix()
        try:
            stat = safe.stat()
        except OSError:
            return None
        if (
            previous is not None
            and previous.origin == origin
            and previous.relative_path == relative_path
            and previous.matches(stat)
        ):
            return previous
        try:
            with open_image(safe) as image:
                width, height = image.size
                image_format = image.format
                try:
                    manifest = manifest_from_image(image)
                    metadata_error = None
                except (OSError, ValueError) as exc:
                    manifest = None
                    metadata_error = str(exc)
                    logger.warning(
                        "could not index image metadata for %s: %s",
                        safe, exc,
                    )
        except OSError as exc:
            # One file Pillow refuses (too many pixels, a huge text chunk,
            # corrupt bytes) is left out of the gallery, once per version.
            self._skip_unreadable(safe, stat, exc)
            return None
        if (
            image_format not in {"PNG", "JPEG", "WEBP"}
            or width < 1
            or height < 1
        ):
            return None
        record = ImageRecord(
            image_id=self._image_id(relative_path, origin),
            origin=origin,
            relative_path=relative_path,
            path=safe,
            width=width,
            height=height,
            image_format=image_format,
            device=stat.st_dev,
            inode=stat.st_ino,
            size=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            ctime_ns=stat.st_ctime_ns,
        )
        try:
            if not record.matches(safe.stat()):
                return None
        except OSError:
            return None
        with self._lock:
            current = self._records.get(record.image_id)
            if current is previous:
                self._cache_manifest(record, manifest, metadata_error)
        return record

    def _skip_unreadable(self, path: Path, stat: os.stat_result, error: OSError) -> None:
        identity = stat_identity(stat)
        with self._lock:
            if self._unreadable.get(path) == identity:
                return
            self._unreadable.put(path, identity)
        logger.warning("gallery skips unreadable image %s: %s", path, error)

    def _image_files(self, root: Path):
        pending = [root]
        while pending:
            directory = pending.pop()
            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        if entry.name.startswith("."):
                            continue
                        file = directory / entry.name
                        if file == self.thumbnail_root:
                            continue
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                pending.append(file)
                            elif (
                                file.suffix.lower() in IMAGE_SUFFIXES
                                and entry.is_file(follow_symlinks=False)
                            ):
                                yield file, entry.stat(follow_symlinks=False)
                        except (FileNotFoundError, NotADirectoryError):
                            continue
                        except PermissionError as exc:
                            self._scan_incomplete = True
                            logger.warning(
                                "catalog skipped inaccessible entry %s: %s",
                                file, exc,
                            )
            except (FileNotFoundError, NotADirectoryError):
                if directory in self.output_roots.values():
                    self._scan_incomplete = True
                continue
            except PermissionError as exc:
                self._scan_incomplete = True
                logger.warning(
                    "catalog skipped inaccessible directory %s: %s",
                    directory, exc,
                )

    def _changed_locked(self, image_id: str | None = None) -> None:
        self._generation += 1
        if image_id is not None:
            self._mutations[image_id] = self._generation
        self._ordered_records = None
        self._ordered_positions = {}
        self._gallery_records = None
        self._gallery_positions = {}

    @staticmethod
    def _order_key(record: ImageRecord) -> tuple[int, str, str]:
        return (record.mtime_ns, record.origin, record.relative_path)

    @classmethod
    def _insert_ordered(cls, ordered: list[ImageRecord], record: ImageRecord) -> None:
        """Insert ``record`` into newest-first ``ordered`` by binary search."""
        key = cls._order_key(record)
        low, high = 0, len(ordered)
        while low < high:
            middle = (low + high) // 2
            if cls._order_key(ordered[middle]) > key:
                low = middle + 1
            else:
                high = middle
        ordered.insert(low, record)

    def _publish_ordered_locked(self, records: list[ImageRecord]) -> None:
        """Record service writes of ``records``. A new output is almost
        always the newest, so it is inserted into the cached order instead
        of re-sorting the whole library on the next read."""
        ordered = self._ordered_records
        gallery = self._gallery_records
        self._changed_locked()
        for record in records:
            self._mutations[record.image_id] = self._generation
        if ordered is None or gallery is None:
            return
        replaced = {record.image_id for record in records}
        merged = [item for item in ordered if item.image_id not in replaced]
        visible = [item for item in gallery if item.image_id not in replaced]
        for record in records:
            self._insert_ordered(merged, record)
            if self._visible_in_gallery(record):
                self._insert_ordered(visible, record)
        self._ordered_records = tuple(merged)
        self._ordered_positions = {record.image_id: index for index, record in enumerate(merged)}
        self._gallery_records = tuple(visible)
        self._gallery_positions = {record.image_id: index for index, record in enumerate(visible)}

    def _ordered_snapshot(self) -> tuple[ImageRecord, ...]:
        with self._lock:
            if self._ordered_records is not None:
                return self._ordered_records
            generation = self._generation
            records = tuple(self._records.values())
        ordered = tuple(sorted(
            records,
            key=self._order_key,
            reverse=True,
        ))
        positions = {record.image_id: index for index, record in enumerate(ordered)}
        gallery = tuple(
            record for record in ordered if self._visible_in_gallery(record)
        )
        gallery_positions = {
            record.image_id: index for index, record in enumerate(gallery)
        }
        with self._lock:
            if generation == self._generation:
                self._ordered_records = ordered
                self._ordered_positions = positions
                self._gallery_records = gallery
                self._gallery_positions = gallery_positions
        return ordered

    def _gallery_snapshot(self) -> tuple[ImageRecord, ...]:
        with self._lock:
            cached = self._gallery_records
        if cached is not None:
            return cached
        ordered = self._ordered_snapshot()
        with self._lock:
            cached = self._gallery_records
        if cached is not None:
            return cached
        return tuple(
            record for record in ordered if self._visible_in_gallery(record)
        )

    @staticmethod
    def _visible_in_gallery(record: ImageRecord) -> bool:
        return not (
            record.origin == "job"
            and comparison_run_id_from_subdir(record.relative_path) is not None
        )

    def _fresh_locked(self, max_age: float) -> bool:
        updated = max(self._reconciled_at, self._direct_update_at)
        return max_age > 0 and updated > 0 and time.monotonic() - updated < max_age

    def reconcile(self, *, max_age: float = 0.0) -> None:
        """Refresh the catalog and discard files removed outside the API.

        `max_age` reuses a scan younger than that many seconds; the default of
        zero always walks the filesystem.
        """
        with self._lock:
            if self._fresh_locked(max_age):
                return
        with self._reconcile_lock:
            with self._lock:
                if self._fresh_locked(max_age):
                    return
                before = dict(self._records)
                generation = self._generation
                invalidations = self._invalidations
            discovered: dict[str, ImageRecord] = {}
            self._scan_incomplete = False
            # Known files are matched by path, so only a new file pays for
            # hashing its image ID.
            before_by_path = {record.path: record for record in before.values()}
            for origin, root in self.output_roots.items():
                for file, stat in self._image_files(root):
                    previous = before_by_path.get(file)
                    if previous is None or previous.origin != origin:
                        previous = before.get(
                            self._image_id(file.relative_to(root).as_posix(), origin)
                        )
                    record = self._record(
                        origin,
                        root,
                        file,
                        previous,
                        stat,
                    )
                    if record is None:
                        continue
                    existing = discovered.get(record.image_id)
                    if (
                        existing is not None
                        and (
                            existing.origin != record.origin
                            or existing.relative_path != record.relative_path
                        )
                    ):
                        logger.error(
                            "image ID collision between %s and %s",
                            existing.path,
                            record.path,
                        )
                        continue
                    discovered[record.image_id] = record
            with self._lock:
                tombstones: set[str] = set()
                if generation != self._generation:
                    # API writes win over a scan that started before them,
                    # including tombstones represented by a removed record.
                    for image_id, changed in self._mutations.items():
                        if changed <= generation:
                            continue
                        current = self._records.get(image_id)
                        if current is None:
                            discovered.pop(image_id, None)
                            tombstones.add(image_id)
                        else:
                            discovered[image_id] = current
                if self._scan_incomplete:
                    # Preserve previously known records when parts of the tree
                    # were temporarily unreadable; wait for a complete scan to
                    # confirm deletions.
                    for image_id, record in before.items():
                        if image_id not in discovered and image_id not in tombstones:
                            discovered[image_id] = record
                obsolete = {
                    image_id
                    for image_id, record in self._records.items()
                    if record is not discovered.get(image_id)
                } | tombstones
                # The tiles of every replaced or removed version go.
                stale_tiles = [
                    record
                    for image_id, record in self._records.items()
                    if image_id in obsolete
                    and (image_id not in discovered or discovered[image_id].revision != record.revision)
                ]
                if self._records != discovered:
                    self._records = discovered
                    self._changed_locked()
                self._reconciled_at = (
                    time.monotonic()
                    if invalidations == self._invalidations and not self._scan_incomplete
                    else 0.0
                )
                self._mutations.clear()
                changed = [record for key, record in discovered.items() if before.get(key) is not record]
                removed_ids = obsolete - set(discovered)
                for image_id in obsolete:
                    current = discovered.get(image_id)
                    for cache in (self._search_documents, self._manifest_cache):
                        cached = cache.get(image_id)
                        if cached is not None and (
                            current is None or cached[0] != current.revision
                        ):
                            cache.pop(image_id, None)
            self._sync_index(changed, removed_ids)
            self._remove_tiles(stale_tiles)

    def invalidate(self) -> None:
        """Force the next listing to walk the filesystem again."""
        with self._lock:
            self._invalidations += 1
            self._generation += 1
            self._reconciled_at = 0.0
            self._direct_update_at = 0.0

    def register_output_paths(self, output_paths: Iterable[str]) -> bool:
        """Publish completed workflow outputs without a full catalog walk.

        The catalog is already authoritative for service writes. Updating the
        handful of completed paths directly keeps the image event's first-page
        refresh fast while periodic reconciliation still catches external
        filesystem changes.
        """
        published: list[str] = []
        indexed: list[ImageRecord] = []
        stale_tiles: list[ImageRecord] = []
        with self._lock:
            had_snapshot = self._reconciled_at > 0.0
            roots = tuple(self.output_roots.items())
        complete = True
        located: list[tuple[str, Path, Path, str]] = []
        for output_path in dict.fromkeys(output_paths):
            try:
                target = Path(output_path).expanduser().resolve()
            except (OSError, RuntimeError, ValueError):
                complete = False
                continue
            location = next(
                ((origin, root) for origin, root in roots if target.is_relative_to(root)), None,
            )
            if location is None:
                complete = False
                continue
            origin, root = location
            located.append((origin, root, target, self._image_id(target.relative_to(root).as_posix(), origin)))
        with self._lock:
            previous = {image_id: self._records.get(image_id) for *_location, image_id in located}
        # Reading the files must not hold the catalog lock.
        built: list[tuple[ImageRecord | None, ImageRecord]] = []
        for origin, root, target, image_id in located:
            record = self._record(origin, root, target, previous[image_id])
            if record is None:
                complete = False
            else:
                built.append((previous[image_id], record))
        with self._lock:
            changed: list[ImageRecord] = []
            for earlier, record in built:
                if earlier is not None and earlier.revision != record.revision:
                    stale_tiles.append(earlier)
                if earlier is not record:
                    changed.append(record)
                self._records[record.image_id] = record
                indexed.append(record)
                if self._visible_in_gallery(record):
                    published.append(record.image_id)
            if changed:
                self._publish_ordered_locked(changed)
            if complete and had_snapshot:
                self._direct_update_at = time.monotonic()
            elif not complete:
                self._invalidations += 1
                self._generation += 1
                self._reconciled_at = 0.0
                self._direct_update_at = 0.0
        # Encoding must never hold the catalog lock.
        self._sync_index(indexed)
        self._remove_tiles(stale_tiles)
        if published:
            self.warm_thumbnails(published)
        return complete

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
            # Every model the manifest names, whichever stage or backend
            # recorded it.
            fields.extend(value for value in models.values() if isinstance(value, str))
            loras = models.get("loras")
            if isinstance(loras, list):
                for lora in loras:
                    if not isinstance(lora, dict):
                        continue
                    name = lora.get("name")
                    if isinstance(name, str):
                        fields.append(name)
        return fields

    def _document_for_record(
        self, record: ImageRecord, manifest: dict[str, Any] | None,
    ) -> str:
        fields = [
            record.relative_path,
            record.image_format,
            record.origin,
            {
                "source": "source",
                "job": "studio",
                "idle": "idle",
            }[record.origin],
            f"{record.width}x{record.height}",
        ]
        if manifest is not None:
            fields.extend(self._metadata_search_fields(manifest))
        return "\n".join(fields).casefold()

    def _cache_manifest(
        self,
        record: ImageRecord,
        manifest: dict[str, Any] | None,
        error: str | None = None,
    ) -> None:
        self._manifest_cache.put(record.image_id, (record.revision, manifest, error))
        self._search_documents[record.image_id] = (
            record.revision, self._document_for_record(record, manifest),
        )

    def _search_document(self, record: ImageRecord, indexed: list[ImageRecord]) -> str:
        """``record``'s search text; a record whose text had to be built is
        added to ``indexed`` for the caller to store in one write."""
        with self._lock:
            cached = self._search_documents.get(record.image_id)
            if cached is not None and cached[0] == record.revision:
                return cached[1]
        # Reading the file holds no shared lock: concurrent searches index
        # different images in parallel, and building a document twice is
        # harmless.
        try:
            manifest = self._manifest_for_record(record)
        except (OSError, ValueError):
            manifest = None
        document = self._document_for_record(record, manifest)
        indexed.append(record)
        return document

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
            raise InvalidImageRequest(
                f"limit must be between 1 and {MAX_PAGE_SIZE}"
            )
        normalized_query = (query or "").strip()
        if len(normalized_query) > MAX_IMAGE_SEARCH_LENGTH:
            raise InvalidImageRequest(
                "image search must be at most "
                f"{MAX_IMAGE_SEARCH_LENGTH} characters"
            )
        if origin not in {None, "", "source", "job", "idle"}:
            raise InvalidImageRequest(
                "origin must be source, job, or idle"
            )
        normalized_origin = origin or None
        terms = tuple(normalized_query.casefold().split())

        self.reconcile(max_age=RECONCILE_INTERVAL_SECONDS)
        records: tuple[ImageRecord, ...] | list[ImageRecord] = (
            self._gallery_snapshot()
        )
        if normalized_origin is not None:
            records = [
                record
                for record in records
                if record.origin == normalized_origin
            ]
        if favorites is not None:
            # Narrowing before the metadata search keeps a favourites query
            # from indexing the whole library to answer it.
            records = [
                record for record in records if record.image_id in favorites
            ]
        if terms:
            matches: list[ImageRecord] = []
            indexed: list[ImageRecord] = []
            for record in records:
                document = self._search_document(record, indexed)
                if all(term in document for term in terms):
                    matches.append(record)
            records = matches
            self._sync_index(indexed)

        start = 0
        if cursor is not None:
            if not IMAGE_ID_PATTERN.fullmatch(cursor):
                raise InvalidImageRequest("cursor is invalid")
            try:
                with self._lock:
                    position = (
                        self._gallery_positions.get(cursor)
                        if records is self._gallery_records else None
                    )
                start = (
                    position + 1 if position is not None else next(
                        index + 1
                        for index, item in enumerate(records)
                        if item.image_id == cursor
                    )
                )
            except StopIteration as exc:
                raise InvalidImageRequest("cursor no longer exists") from exc
        page = list(records[start : start + limit])
        next_cursor = (
            page[-1].image_id
            if page and start + len(page) < len(records)
            else None
        )
        return page, next_cursor, len(records)

    def count_visible(self, image_ids: frozenset[str]) -> int:
        """How many of ``image_ids`` the gallery currently shows."""
        records = self._gallery_snapshot()
        with self._lock:
            positions = self._gallery_positions if records is self._gallery_records else None
        if positions is None:
            positions = {record.image_id: index for index, record in enumerate(records)}
        return sum(1 for image_id in image_ids if image_id in positions)

    def get(
        self, image_id: str, *, revision: str | None = None, _reconcile: bool = True,
    ) -> ImageRecord:
        """The image's current record; with ``revision``, only while the
        image is still that revision (a versioned URL never serves new bytes)."""
        record = self._current(image_id, _reconcile)
        if revision is not None and record.revision != revision:
            raise ImageNotFoundError(f"image revision no longer exists: {image_id}")
        return record

    def _current(self, image_id: str, _reconcile: bool) -> ImageRecord:
        if not IMAGE_ID_PATTERN.fullmatch(image_id):
            raise ImageNotFoundError(image_id)
        reconciled = False
        while True:
            with self._lock:
                record = self._records.get(image_id)
            if record is None:
                if reconciled or not _reconcile:
                    raise ImageNotFoundError(image_id)
                self.reconcile(max_age=1.0)
                reconciled = True
                continue
            safe = self._safe_file(
                record.path,
                self.output_roots[record.origin],
            )
            if safe is not None:
                try:
                    stat = safe.stat()
                except OSError:
                    pass
                else:
                    if record.matches(stat):
                        return record
            if reconciled or not _reconcile:
                raise ImageNotFoundError(image_id)
            self.reconcile()
            reconciled = True

    def get_many(
        self, image_ids: Iterable[str],
    ) -> tuple[list[ImageRecord], list[str]]:
        """Resolve a selection with at most one safety scan for stale IDs."""
        ids = list(dict.fromkeys(image_ids))
        found: dict[str, ImageRecord] = {}
        missing: list[str] = []
        for image_id in ids:
            try:
                found[image_id] = self.get(image_id, _reconcile=False)
            except ImageNotFoundError:
                missing.append(image_id)
        if missing:
            # Bulk requests name IDs; unknown ones must not force a full walk
            # per request.
            self.reconcile(max_age=RECONCILE_INTERVAL_SECONDS)
            found.clear()
            missing.clear()
            for image_id in ids:
                try:
                    found[image_id] = self.get(image_id, _reconcile=False)
                except ImageNotFoundError:
                    missing.append(image_id)
        return [found[image_id] for image_id in ids if image_id in found], missing

    def resolve_output_path(self, output_path: str) -> ImageRecord:
        """Resolve an absolute workflow result path to its catalog record."""
        if not output_path or len(output_path) > 4096:
            raise InvalidImageRequest(
                "image output path must be a non-empty absolute path"
            )
        try:
            candidate = Path(output_path).expanduser()
        except (OSError, RuntimeError, ValueError) as exc:
            raise InvalidImageRequest("image output path is invalid") from exc
        if not candidate.is_absolute():
            raise InvalidImageRequest("image output path must be absolute")
        try:
            target = candidate.resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise InvalidImageRequest("image output path is invalid") from exc

        for origin, root in self.output_roots.items():
            try:
                relative = target.relative_to(root).as_posix()
            except ValueError:
                continue
            # IDs are deterministic from root and relative path. `get` returns
            # a valid cached record immediately and forces a fresh walk on a
            # miss, covering the job-completion event race without scanning
            # every request.
            return self.get(self._image_id(relative, origin))
        raise ImageNotFoundError(f"image output not found: {output_path}")

    def generation_data(
        self, image_id: str, *, expected_revision: str | None = None,
    ) -> dict[str, Any]:
        # Reading the manifest touches the disk, so it happens outside the
        # catalog lock; `get` already validated that the file is unchanged.
        record = self.get(image_id, revision=expected_revision)
        try:
            manifest = self._manifest_for_record(record)
        except ValueError as exc:
            raise InvalidGenerationDataError(str(exc)) from exc
        if manifest is None:
            raise GenerationDataNotFoundError(image_id)
        return deepcopy(manifest)

    def _manifest_for_record(self, record: ImageRecord) -> dict[str, Any] | None:
        with self._lock:
            cached = self._manifest_cache.get(record.image_id)
            if cached is not None and cached[0] == record.revision:
                if cached[2] is not None:
                    raise ValueError(cached[2])
                return cached[1]
        error = None
        try:
            manifest = read_generation_manifest(record.path)
        except ValueError as exc:
            manifest = None
            error = str(exc)
        if not record.matches(record.path.stat()):
            raise ImageNotFoundError("image revision changed while reading metadata")
        with self._lock:
            if self._records.get(record.image_id) is record:
                self._cache_manifest(record, manifest, error)
        if error is not None:
            raise ValueError(error)
        return manifest

    def thumbnail(
        self,
        image_id: str,
        max_side: int,
        *,
        expected_revision: str | None = None,
        _priority: int = 0,
    ) -> Path:
        if not 1 <= max_side <= MAX_THUMBNAIL_SIDE:
            raise InvalidImageRequest(
                f"max_side must be between 1 and {MAX_THUMBNAIL_SIDE}"
            )
        # Tiles exist only at the fixed sides, so a client cannot fill the
        # cache with one file per distinct size.
        max_side = next(side for side in THUMBNAIL_SIDES if side >= max_side)
        record = self.get(image_id, revision=expected_revision, _reconcile=_priority == 0)
        target = self._thumbnail_path(record, max_side)
        if target.is_file() and not target.is_symlink():
            return target

        gate = self._acquire_thumbnail_gate(target.name, _priority)
        try:
            with gate:
                # A racing request may have finished while this one waited.
                if target.is_file() and not target.is_symlink():
                    return target
                self.thumbnail_root.mkdir(parents=True, exist_ok=True)
                source = self._cached_source(record, max_side) or record.path
                with self._thumbnail_budget.acquire(_priority, target.name):
                    self._encode_thumbnail(source, target, max_side)
                try:
                    current = self.get(image_id, _reconcile=_priority == 0)
                except ImageNotFoundError:
                    target.unlink(missing_ok=True)
                    raise
                if current.revision != record.revision:
                    target.unlink(missing_ok=True)
                    if expected_revision is not None:
                        raise ImageNotFoundError(
                            f"image revision no longer exists: {image_id}"
                        )
                    return self.thumbnail(image_id, max_side, _priority=_priority)
        finally:
            self._release_thumbnail_gate(target.name)
        return target

    def _thumbnail_path(self, record: ImageRecord, max_side: int) -> Path:
        return self.thumbnail_root / (
            f"{record.image_id}-{record.revision}-{max_side}.webp"
        )

    def _cached_source(
        self,
        record: ImageRecord,
        max_side: int,
    ) -> Path | None:
        """Find an already-encoded larger tile to downscale from.

        Decoding the 4096px original costs about 70 ms and dominates the work;
        decoding a cached tile costs a few. `thumbnail` never upscales, so a
        cached tile is a faithful source whenever its side is the larger one.
        """
        for side in WARM_THUMBNAIL_SIDES:
            if side <= max_side:
                continue
            candidate = self._thumbnail_path(record, side)
            if candidate.is_file() and not candidate.is_symlink():
                return candidate
        return None

    def _acquire_thumbnail_gate(
        self, name: str, priority: int = 0,
    ) -> threading.Lock:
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
            # The last waiter drops the gate; releasing it earlier would let a
            # queued request wait on a lock nobody else can see.
            if entry[1][0] <= 0:
                self._thumbnail_gates.pop(name, None)
                self._thumbnail_budget.forget(name)

    def _encode_thumbnail(
        self,
        source: Path,
        target: Path,
        max_side: int,
    ) -> None:
        with open_image(source) as opened:
            try:
                # JPEG can be decoded straight to a smaller size by libjpeg,
                # far cheaper than decoding the full frame and resampling it.
                opened.draft("RGB", (max_side, max_side))
                image = ImageOps.exif_transpose(opened)
            except ValueError as exc:
                raise OSError(f"image cannot be decoded: {exc}") from exc
            image.thumbnail(
                (max_side, max_side),
                resample=Image.Resampling.LANCZOS,
            )
            if image.mode not in {"RGB", "RGBA"}:
                # Palette and grey images with transparency keep it.
                transparent = "A" in image.getbands() or "transparency" in image.info
                image = image.convert("RGBA" if transparent else "RGB")
            # Thumbnails rebuild from their image, so the rename need not be durable.
            with atomic_file(Path(target), sync_directory=False) as temporary:
                image.save(
                    temporary,
                    format="WEBP",
                    quality=THUMBNAIL_WEBP_QUALITY,
                    method=THUMBNAIL_WEBP_METHOD,
                )

    def delete(
        self, image_id: str, *, favorite: bool = False, _reconcile: bool = True,
        _cleanup: bool = True, _index_sync: bool = True,
    ) -> ImageRecord:
        """Move an image to the trash; ``favorite`` is remembered so a
        restore marks it again."""
        record = self.get(image_id, _reconcile=_reconcile)
        # Moving must not hold the lock every gallery read takes; the record
        # is only dropped if it still is the version removed.
        try:
            stat = record.path.stat()
            if not record.matches(stat):
                raise FileNotFoundError(record.path)
            self.trash.move_in(
                record.origin, record.relative_path, record.path, image_id,
                favorite=favorite,
            )
        except FileNotFoundError as exc:
            raise ImageNotFoundError(image_id) from exc
        with self._lock:
            if self._records.get(image_id) is record:
                self._records.pop(image_id, None)
                self._search_documents.pop(image_id, None)
                self._manifest_cache.pop(image_id, None)
            self._changed_locked(image_id)
            self._direct_update_at = time.monotonic()
        if _index_sync:
            self._sync_index((), (image_id,))
        if _cleanup:
            self._remove_tiles((record,))
        return record

    def delete_many(
        self,
        image_ids: Iterable[str],
        *,
        favorite_ids: frozenset[str] = frozenset(),
    ) -> tuple[list[str], list[str], list[str]]:
        """Move several images to the trash at once.

        One unreadable file must not abandon the rest of the selection, so
        every ID is reported back as deleted, already missing, or failed.
        """
        deleted: list[ImageRecord] = []
        records, missing = self.get_many(image_ids)
        failed: list[str] = []
        for record in records:
            image_id = record.image_id
            try:
                record = self.delete(
                    image_id, favorite=image_id in favorite_ids,
                    _reconcile=False, _cleanup=False, _index_sync=False,
                )
            except ImageNotFoundError:
                missing.append(image_id)
            except OSError:
                logger.exception("bulk image deletion failed for %s", image_id)
                failed.append(image_id)
            else:
                deleted.append(record)
        deleted_ids = [record.image_id for record in deleted]
        self._sync_index((), deleted_ids)
        self._remove_tiles(deleted)
        return deleted_ids, missing, failed

    def prune_thumbnails(self) -> int:
        """Remove only owned, obsolete tiles after a complete catalog scan."""
        with self._thumbnail_cleanup_lock:
            with self._lock:
                if self._reconciled_at == 0.0 or self._scan_incomplete:
                    return 0
                revisions = {
                    image_id: record.revision
                    for image_id, record in self._records.items()
                }
            try:
                entries = os.scandir(self.thumbnail_root)
            except FileNotFoundError:
                return 0
            removed = 0
            with entries:
                for entry in entries:
                    match = THUMBNAIL_FILE_PATTERN.fullmatch(entry.name)
                    if match is None:
                        temp_match = THUMBNAIL_TEMP_PATTERN.fullmatch(entry.name)
                        if temp_match is None or int(temp_match["side"]) > MAX_THUMBNAIL_SIDE:
                            continue
                        target_name = entry.name[1:].split(".webp.", 1)[0] + ".webp"
                        with self._gate_lock:
                            if target_name in self._thumbnail_gates:
                                continue
                        try:
                            if (
                                entry.is_file(follow_symlinks=False)
                                and time.time() - entry.stat(follow_symlinks=False).st_mtime
                                > THUMBNAIL_TEMP_MAX_AGE
                            ):
                                Path(entry.path).unlink()
                                removed += 1
                        except FileNotFoundError:
                            pass
                        continue
                    if int(match["side"]) > MAX_THUMBNAIL_SIDE:
                        continue
                    image_id = match["image_id"]
                    revision = match["revision"]
                    with self._gate_lock:
                        if entry.name in self._thumbnail_gates:
                            continue
                    with self._lock:
                        current = self._records.get(image_id)
                        if (
                            current is not None
                            and current.revision == revision
                            and int(match["side"]) in THUMBNAIL_SIDES
                        ):
                            continue
                        if current is None and image_id in revisions:
                            continue
                    try:
                        if entry.is_file(follow_symlinks=False):
                            Path(entry.path).unlink()
                            removed += 1
                    except FileNotFoundError:
                        pass
            return removed

    def _remove_tiles(self, records: Iterable[ImageRecord]) -> None:
        """Delete the tiles of these record versions. Tile names are exact,
        so no directory scan is needed; tiles an older release left at other
        sides go at the next startup prune."""
        for record in records:
            for side in THUMBNAIL_SIDES:
                try:
                    self._thumbnail_path(record, side).unlink()
                except FileNotFoundError:
                    pass


class ArchiveTooLargeError(ValueError):
    """Raised when a requested image archive would exceed the size ceiling."""


def _build_image_archive(
    catalog: ImageCatalog,
    image_ids: Iterable[str],
) -> tuple[Path, int, list[str]]:
    """Pack the requested catalog images into a temporary ZIP file.

    The archive is written to disk rather than memory because a curated
    selection can easily reach hundreds of megabytes. Images are already
    compressed, so members are stored rather than deflated. Returns the
    archive path, the number of packed images, and the IDs that were skipped.
    """
    records, skipped = catalog.get_many(image_ids)
    total = 0
    for record in records:
        total += record.size
        if total > MAX_ARCHIVE_BYTES:
            raise ArchiveTooLargeError(
                f"the selected images exceed {MAX_ARCHIVE_BYTES} bytes"
            )
    if not records:
        raise ImageNotFoundError("none of the requested images are available")

    handle, raw_path = tempfile.mkstemp(prefix="imago-archive-", suffix=".zip")
    os.close(handle)
    archive = Path(raw_path)
    try:
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as bundle:
            used: set[str] = set()
            for record in records:
                # Origins share a namespace only inside the archive, so the
                # root keeps two identically named files apart.
                name = f"{record.origin}/{record.relative_path}"
                if name in used:
                    stem = Path(name)
                    name = (
                        f"{stem.with_suffix('')}-{record.image_id[:8]}"
                        f"{stem.suffix}"
                    )
                used.add(name)
                bundle.write(record.path, arcname=name)
    except BaseException:
        archive.unlink(missing_ok=True)
        raise
    return archive, len(records), skipped
