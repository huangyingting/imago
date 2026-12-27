"""The gallery's image catalog backed by SQLAlchemy Core (DB-authoritative) and BlobStore.

All published images are written write-once to ``BlobStore`` (image blob +
primary WebP thumbnail blob) before their ``images`` row is committed to the
control-plane database. Gallery listing, search, pagination, favorites, and
soft-delete trash read exclusively from the database and never call
``BlobStore.list()``.

When local ``output_roots`` ingestion is enabled (default for single-user
``disk`` deployments), ``reconcile()`` and ``register_output_paths()`` ingest
files written under ``output_roots`` into ``BlobStore`` + the database so
local worker renders and direct file drops stay seamlessly visible.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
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

from .db.catalog import (
    PRIMARY_THUMBNAIL_SIDE,
    CatalogImageRow,
    CatalogRepository,
    encode_webp_thumbnail,
    image_id_for_path,
    revision_for_bytes,
)
from .db.engine import ControlPlaneDatabase
from .db.schema import DEFAULT_WORKSPACE_ID
from .image_description import open_image
from .image_trash import ImageTrash
from .limits import ID_PATTERN, MAX_THUMBNAIL_SIDE, THUMBNAIL_SIDES
from .lru import LruCache
from .metadata import manifest_from_image
from .output_paths import comparison_run_id_from_subdir
from .state import StatIdentity, atomic_file, stat_identity
from .storage.base import (
    BlobAlreadyExistsError,
    BlobNotFoundError,
    BlobStore,
    BlobStream,
    thumbnail_blob_key,
)
from .storage.disk import DiskBlobStore

logger = logging.getLogger(__name__)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
IMAGE_ID_PATTERN = re.compile(ID_PATTERN)
DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 200

WARM_THUMBNAIL_SIDES = THUMBNAIL_SIDES
THUMBNAIL_WARM_WORKERS = 2
THUMBNAIL_ENCODE_WORKERS = 4
THUMBNAIL_WEBP_METHOD = 4
THUMBNAIL_WEBP_QUALITY = 85
THUMBNAIL_FILE_PATTERN = re.compile(
    r"(?P<image_id>[0-9a-f]{32})-(?P<revision>[0-9a-f]{24})-(?P<side>[1-9][0-9]{0,3})\.webp"
)
THUMBNAIL_TEMP_PATTERN = re.compile(
    r"\.[0-9a-f]{32}-[0-9a-f]{24}-(?P<side>[1-9][0-9]{0,3})\.webp\.[a-z0-9_]{8}\.tmp\.webp"
)
THUMBNAIL_TEMP_MAX_AGE = 3600
RECONCILE_INTERVAL_SECONDS = 15.0
MAX_IMAGE_SEARCH_LENGTH = 256
MAX_CACHED_MANIFESTS = 128

MAX_ARCHIVE_BYTES = 1024 * 1024 * 1024


class ImageNotFoundError(FileNotFoundError):
    """Raised when an image ID is absent from the current catalog."""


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


def _format_fs_identity(stat: os.stat_result) -> str:
    return (
        f"{stat.st_dev:x}:{stat.st_ino:x}:{stat.st_size:x}:"
        f"{stat.st_mtime_ns:x}:{stat.st_ctime_ns:x}"
    )


def _parse_fs_identity(encoded: str | None) -> StatIdentity:
    if not encoded:
        return (0, 0, 0, 0, 0)
    parts = encoded.split(":")
    if len(parts) != 5:
        return (0, 0, 0, 0, 0)
    try:
        return (
            int(parts[0], 16),
            int(parts[1], 16),
            int(parts[2], 16),
            int(parts[3], 16),
            int(parts[4], 16),
        )
    except ValueError:
        return (0, 0, 0, 0, 0)


def _stat_revision(stat: os.stat_result) -> str:
    identity = (
        f"{stat.st_dev:x}-{stat.st_ino:x}-{stat.st_mtime_ns:x}-"
        f"{stat.st_ctime_ns:x}-{stat.st_size:x}"
    )
    return blake2b(identity.encode(), digest_size=12).hexdigest()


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
    blob_key: str = ""
    thumbnail_key: str | None = None
    revision_override: str | None = None
    workspace_id: str = DEFAULT_WORKSPACE_ID
    source_fs_path: str | None = None
    source_fs_identity: str | None = None

    @property
    def identity(self) -> StatIdentity:
        """The file version this record describes (``state.stat_identity``)."""
        return (self.device, self.inode, self.size, self.mtime_ns, self.ctime_ns)

    def matches(self, stat: os.stat_result) -> bool:
        """Whether ``stat`` is still the file version this record describes."""
        return self.identity == stat_identity(stat)

    @cached_property
    def revision(self) -> str:
        """Short token that changes whenever the image version changes."""
        if self.revision_override:
            return self.revision_override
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
        if favorite is not None:
            payload["favorite"] = favorite
        return payload


class ImageCatalog:
    """DB-authoritative image catalog backed by SQLAlchemy Core and BlobStore."""

    def __init__(
        self,
        output_dir: str | os.PathLike,
        state_dir: str | os.PathLike,
        job_output_dir: str | os.PathLike | None = None,
        idle_output_dir: str | os.PathLike | None = None,
        *,
        db: ControlPlaneDatabase | None = None,
        blob_store: BlobStore | None = None,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
        ingest_output_roots: bool | None = None,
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
        self.state_dir = Path(state_dir).expanduser().resolve()
        self.thumbnail_root = self.state_dir / "thumbnails"
        self.workspace_id = workspace_id
        self._owns_db = db is None
        self.db = db if db is not None else ControlPlaneDatabase(self.state_dir)
        self.blob_store: BlobStore = (
            blob_store
            if blob_store is not None
            else DiskBlobStore(self.state_dir / "blobs")
        )
        self.repo = CatalogRepository(
            self.db,
            self.blob_store,
            default_workspace_id=workspace_id,
        )
        self._ingest_output_roots = (
            isinstance(self.blob_store, DiskBlobStore)
            if ingest_output_roots is None
            else bool(ingest_output_roots)
        )
        self.trash = ImageTrash(
            self.repo,
            self.output_roots if self._ingest_output_roots else None,
        )

        self._lock = threading.RLock()
        self._reconcile_lock = threading.Lock()
        self._reconciled_at = 0.0
        self._direct_update_at = 0.0
        self._scan_incomplete = False
        self._invalidations = 0
        self._manifest_cache: LruCache[
            str, tuple[str, dict[str, Any] | None, str | None]
        ] = LruCache(MAX_CACHED_MANIFESTS)
        self._unreadable: LruCache[Path, StatIdentity] = LruCache(1024)
        self._thumbnail_gates: dict[str, tuple[threading.Lock, list[int]]] = {}
        self._gate_lock = threading.Lock()
        self._thumbnail_budget = _ThumbnailBudget()
        self._thumbnail_cleanup_lock = threading.Lock()

        self._warm_queue: deque[str] = deque()
        self._backfill_queue: Iterable[str] = iter(())
        self._backfill_pending = False
        self._warming: set[str] = set()
        self._warm_workers = 0
        self._warm_lock = threading.Lock()

    def _to_record(self, row: CatalogImageRow) -> ImageRecord:
        dev, ino, _sz, mtime, ctime = _parse_fs_identity(row.source_fs_identity)
        if row.source_fs_path:
            path = Path(row.source_fs_path)
        else:
            root = self.output_roots.get(row.origin, self.output_root)
            path = root / row.relative_path
        return ImageRecord(
            image_id=row.image_id,
            origin=row.origin,
            relative_path=row.relative_path,
            path=path,
            width=row.width,
            height=row.height,
            image_format=row.image_format,
            device=dev,
            inode=ino,
            size=row.size,
            mtime_ns=row.modified_at_ns if mtime == 0 else mtime,
            ctime_ns=ctime,
            blob_key=row.blob_key,
            thumbnail_key=row.thumbnail_key,
            revision_override=row.revision,
            workspace_id=row.workspace_id,
            source_fs_path=row.source_fs_path,
            source_fs_identity=row.source_fs_identity,
        )

    @staticmethod
    def _image_id(relative_path: str, origin: str = "source") -> str:
        return image_id_for_path(relative_path, origin)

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

    def _skip_unreadable(self, path: Path, stat: os.stat_result, error: Exception) -> None:
        identity = stat_identity(stat)
        with self._lock:
            if self._unreadable.get(path) == identity:
                return
            self._unreadable.put(path, identity)
        logger.warning("gallery skips unreadable image %s: %s", path, error)

    def _record(
        self,
        origin: str,
        root: Path,
        file: Path,
        existing_row: CatalogImageRow | None,
        scanned_stat: os.stat_result | None = None,
    ) -> CatalogImageRow | None:
        if (
            scanned_stat is not None
            and existing_row is not None
            and existing_row.deleted_at is None
            and existing_row.source_fs_identity == _format_fs_identity(scanned_stat)
            and existing_row.source_fs_path == str(file)
        ):
            return existing_row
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
            stat = scanned_stat if scanned_stat is not None else safe.stat()
        except OSError:
            return None
        fs_identity = _format_fs_identity(stat)
        if (
            existing_row is not None
            and existing_row.deleted_at is None
            and existing_row.source_fs_identity == fs_identity
            and existing_row.source_fs_path == str(safe)
        ):
            return existing_row
        try:
            with open_image(safe) as image:
                width, height = image.size
                fmt = image.format or ""
                try:
                    manifest = manifest_from_image(image)
                    meta_err = None
                except (OSError, ValueError) as exc:
                    manifest = None
                    meta_err = str(exc)
                    logger.warning("could not index image metadata for %s: %s", safe, exc)
            raw_bytes = safe.read_bytes()
            post_stat = safe.stat()
        except OSError as exc:
            self._skip_unreadable(safe, stat, exc)
            return None
        if fmt not in {"PNG", "JPEG", "WEBP"} or width < 1 or height < 1:
            return None
        if stat_identity(post_stat) != stat_identity(stat):
            return None
        rev = _stat_revision(stat)
        img_id = self._image_id(relative_path, origin)
        try:
            row = self.repo.publish(
                raw_bytes=raw_bytes,
                relative_path=relative_path,
                origin=origin,
                workspace_id=self.workspace_id,
                image_id=img_id,
                revision=rev,
                modified_at_ns=stat.st_mtime_ns,
                source_fs_path=str(safe),
                source_fs_identity=fs_identity,
                generate_thumbnail=False,
                inspected=(width, height, fmt, manifest),
            )
        except (OSError, ValueError) as exc:
            self._skip_unreadable(safe, stat, exc)
            return None
        with self._lock:
            self._manifest_cache.put(img_id, (rev, manifest, meta_err))
        return row

    def publish_bytes(
        self,
        raw_bytes: bytes,
        relative_path: str,
        *,
        origin: str = "job",
        workspace_id: str | None = None,
        owner_user_id: str | None = None,
        job_id: str | None = None,
        image_id: str | None = None,
        generate_thumbnail: bool = True,
    ) -> ImageRecord:
        """Write an image + primary WebP thumbnail to BlobStore, then commit the DB row."""
        row = self.repo.publish(
            raw_bytes=raw_bytes,
            relative_path=relative_path,
            origin=origin,
            workspace_id=workspace_id or self.workspace_id,
            owner_user_id=owner_user_id,
            job_id=job_id,
            image_id=image_id,
            generate_thumbnail=generate_thumbnail,
        )
        with self._lock:
            self._direct_update_at = time.monotonic()
        return self._to_record(row)

    def _image_files(self, root: Path):
        skip_dirs = {self.thumbnail_root, self.state_dir / "blobs"}
        if isinstance(self.blob_store, DiskBlobStore):
            skip_dirs.add(self.blob_store.root)
        pending = [root]
        while pending:
            directory = pending.pop()
            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        if entry.name.startswith("."):
                            continue
                        file = directory / entry.name
                        if file in skip_dirs:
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

    def _fresh_locked(self, max_age: float) -> bool:
        updated = max(self._reconciled_at, self._direct_update_at)
        return max_age > 0 and updated > 0 and time.monotonic() - updated < max_age

    def reconcile(self, *, max_age: float = 0.0) -> None:
        """Ingest external changes under local output_roots into BlobStore + DB.

        In pure blob/DB mode (``ingest_output_roots=False``), this is a no-op;
        the database is already authoritative and ``BlobStore.list()`` is never
        called.
        """
        if not self._ingest_output_roots:
            return
        with self._lock:
            if self._fresh_locked(max_age):
                return
        with self._reconcile_lock:
            with self._lock:
                if self._fresh_locked(max_age):
                    return
                invalidations = self._invalidations
            existing_rows = {
                row.image_id: row
                for row in self.repo.list_all_active(workspace_id=self.workspace_id)
            }
            existing_by_path = {
                row.source_fs_path: row
                for row in existing_rows.values()
                if row.source_fs_path
            }
            seen_ids: set[str] = set()
            stale_records: list[ImageRecord] = []
            self._scan_incomplete = False
            for origin, root in self.output_roots.items():
                for file, stat in self._image_files(root):
                    previous = existing_by_path.get(str(file))
                    if previous is None or previous.origin != origin:
                        img_id = self._image_id(file.relative_to(root).as_posix(), origin)
                        previous = existing_rows.get(img_id)
                    row = self._record(origin, root, file, previous, stat)
                    if row is not None:
                        seen_ids.add(row.image_id)
                        if previous is not None and previous.revision != row.revision:
                            stale_records.append(self._to_record(previous))
            if not self._scan_incomplete:
                # Only remove DB rows that were mirrored from local output_roots
                # and subsequently deleted externally on disk. Direct blob-only
                # rows (source_fs_path is None) are never touched.
                for image_id, row in existing_rows.items():
                    if row.source_fs_path and image_id not in seen_ids:
                        stale_records.append(self._to_record(row))
                        self.repo.hard_delete_row_and_blobs(
                            image_id, workspace_id=self.workspace_id
                        )
                        with self._lock:
                            self._manifest_cache.pop(image_id, None)
            if stale_records:
                self._remove_local_tiles(stale_records)
            with self._lock:
                self._reconciled_at = (
                    time.monotonic()
                    if invalidations == self._invalidations and not self._scan_incomplete
                    else 0.0
                )

    def invalidate(self) -> None:
        """Force the next local reconciliation pass."""
        with self._lock:
            self._invalidations += 1
            self._reconciled_at = 0.0
            self._direct_update_at = 0.0

    def register_output_paths(self, output_paths: Iterable[str]) -> bool:
        """Publish completed local workflow output files into BlobStore + DB."""
        published: list[str] = []
        stale_records: list[ImageRecord] = []
        with self._lock:
            had_snapshot = self._reconciled_at > 0.0
            roots = tuple(self.output_roots.items())
        complete = True
        for output_path in dict.fromkeys(output_paths):
            try:
                target = Path(output_path).expanduser().resolve()
            except (OSError, RuntimeError, ValueError):
                complete = False
                continue
            location = next(
                ((origin, root) for origin, root in roots if target.is_relative_to(root)),
                None,
            )
            if location is None:
                complete = False
                continue
            origin, root = location
            rel = target.relative_to(root).as_posix()
            img_id = self._image_id(rel, origin)
            existing = self.repo.get(img_id, workspace_id=self.workspace_id)
            row = self._record(origin, root, target, existing)
            if row is None:
                complete = False
            else:
                if PRIMARY_THUMBNAIL_SIDE not in row.thumbnail_keys:
                    try:
                        self.repo.ensure_thumbnail_blob(row, PRIMARY_THUMBNAIL_SIDE)
                    except (OSError, ValueError):
                        pass
                if existing is not None and existing.revision != row.revision:
                    stale_records.append(self._to_record(existing))
                if row.visible_in_gallery:
                    published.append(row.image_id)
        if stale_records:
            self._remove_local_tiles(stale_records)
        with self._lock:
            if complete and had_snapshot:
                self._direct_update_at = time.monotonic()
            elif not complete:
                self._invalidations += 1
                self._reconciled_at = 0.0
                self._direct_update_at = 0.0
        if published:
            self.warm_thumbnails(published)
        return complete

    def search(
        self,
        *,
        limit: int = DEFAULT_PAGE_SIZE,
        cursor: str | None = None,
        query: str | None = None,
        origin: str | None = None,
        favorites: frozenset[str] | None = None,
        workspace_id: str | None = None,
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
            raise InvalidImageRequest("origin must be source, job, or idle")
        normalized_origin = origin or None
        if cursor is not None and not IMAGE_ID_PATTERN.fullmatch(cursor):
            raise InvalidImageRequest("cursor is invalid")
        terms = tuple(normalized_query.casefold().split())

        if self._ingest_output_roots:
            self.reconcile(max_age=RECONCILE_INTERVAL_SECONDS)

        try:
            rows, next_cursor, total = self.repo.search(
                workspace_id=workspace_id or self.workspace_id,
                limit=limit,
                cursor=cursor,
                terms=terms,
                origin=normalized_origin,
                favorite_only=favorites is not None,
                favorite_ids=favorites,
            )
        except ValueError as exc:
            raise InvalidImageRequest(str(exc)) from exc
        return [self._to_record(r) for r in rows], next_cursor, total

    def count_visible(
        self,
        image_ids: frozenset[str],
        *,
        workspace_id: str | None = None,
    ) -> int:
        return self.repo.count_visible(
            image_ids, workspace_id=workspace_id or self.workspace_id
        )

    def get(
        self,
        image_id: str,
        *,
        revision: str | None = None,
        _reconcile: bool = True,
        workspace_id: str | None = None,
    ) -> ImageRecord:
        if not IMAGE_ID_PATTERN.fullmatch(image_id):
            raise ImageNotFoundError(image_id)
        ws_id = workspace_id or self.workspace_id
        reconciled = False
        while True:
            row = self.repo.get(image_id, workspace_id=ws_id)
            if row is None:
                if reconciled or not _reconcile or not self._ingest_output_roots:
                    raise ImageNotFoundError(image_id)
                self.reconcile(max_age=1.0)
                reconciled = True
                continue
            record = self._to_record(row)
            if self._ingest_output_roots and row.source_fs_path:
                root = self.output_roots.get(row.origin)
                safe = self._safe_file(Path(row.source_fs_path), root) if root else None
                if safe is not None:
                    try:
                        stat = safe.stat()
                    except OSError:
                        stat = None
                    if stat is not None and _format_fs_identity(stat) == row.source_fs_identity:
                        break
                if reconciled or not _reconcile:
                    raise ImageNotFoundError(image_id)
                self.reconcile()
                reconciled = True
                continue
            break
        if revision is not None and record.revision != revision:
            raise ImageNotFoundError(f"image revision no longer exists: {image_id}")
        return record

    def get_many(
        self,
        image_ids: Iterable[str],
        *,
        workspace_id: str | None = None,
    ) -> tuple[list[ImageRecord], list[str]]:
        ids = list(dict.fromkeys(image_ids))
        found: dict[str, ImageRecord] = {}
        missing: list[str] = []
        for image_id in ids:
            try:
                found[image_id] = self.get(
                    image_id, _reconcile=False, workspace_id=workspace_id
                )
            except ImageNotFoundError:
                missing.append(image_id)
        if missing and self._ingest_output_roots:
            self.reconcile(max_age=RECONCILE_INTERVAL_SECONDS)
            found.clear()
            missing.clear()
            for image_id in ids:
                try:
                    found[image_id] = self.get(
                        image_id, _reconcile=False, workspace_id=workspace_id
                    )
                except ImageNotFoundError:
                    missing.append(image_id)
        return [found[image_id] for image_id in ids if image_id in found], missing

    def resolve_output_path(
        self,
        output_path: str,
        *,
        workspace_id: str | None = None,
    ) -> ImageRecord:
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
            return self.get(
                self._image_id(relative, origin), workspace_id=workspace_id
            )
        raise ImageNotFoundError(f"image output not found: {output_path}")

    def generation_data(
        self,
        image_id: str,
        *,
        expected_revision: str | None = None,
        workspace_id: str | None = None,
    ) -> dict[str, Any]:
        ws_id = workspace_id or self.workspace_id
        record = self.get(image_id, revision=expected_revision, workspace_id=ws_id)
        with self._lock:
            cached = self._manifest_cache.get(record.image_id)
            if cached is not None and cached[0] == record.revision:
                if cached[2] is not None:
                    raise InvalidGenerationDataError(cached[2])
                if cached[1] is None:
                    raise GenerationDataNotFoundError(image_id)
                return deepcopy(cached[1])

        row = self.repo.get(image_id, workspace_id=ws_id, revision=record.revision)
        if row is None:
            raise ImageNotFoundError(image_id)
        if row.generation_data_json is not None:
            try:
                manifest = json.loads(row.generation_data_json)
            except ValueError as exc:
                raise InvalidGenerationDataError(str(exc)) from exc
            with self._lock:
                self._manifest_cache.put(record.image_id, (record.revision, manifest, None))
            return deepcopy(manifest)

        # No valid manifest was stored on publish — re-read from BlobStore once
        # to distinguish missing metadata from invalid embedded metadata.
        error: str | None = None
        manifest = None
        try:
            raw = self.read_image_bytes(record)
            with open_image(io.BytesIO(raw)) as img:
                manifest = manifest_from_image(img)
        except ValueError as exc:
            error = str(exc)
        except BlobNotFoundError as exc:
            raise ImageNotFoundError(image_id) from exc

        with self._lock:
            self._manifest_cache.put(record.image_id, (record.revision, manifest, error))
        if error is not None:
            raise InvalidGenerationDataError(error)
        if manifest is None:
            raise GenerationDataNotFoundError(image_id)
        return deepcopy(manifest)

    def open_image_blob(
        self,
        record: ImageRecord,
        byte_range: tuple[int, int] | None = None,
    ) -> BlobStream:
        return self.blob_store.open(record.blob_key, byte_range=byte_range)

    def read_image_bytes(self, record: ImageRecord) -> bytes:
        with self.blob_store.open(record.blob_key) as stream:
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
            record.blob_key,
            ttl_seconds=ttl_seconds,
            download_name=download_name,
            inline=inline,
        )

    def presign_thumbnail_url(
        self,
        blob_key: str,
        *,
        ttl_seconds: int = 900,
    ) -> str | None:
        return self.blob_store.presign_get(blob_key, ttl_seconds=ttl_seconds)

    def _cached_source(self, record: ImageRecord, max_side: int) -> Path | None:
        for side in WARM_THUMBNAIL_SIDES:
            if side <= max_side:
                continue
            candidate = self._thumbnail_path(record, side)
            if candidate.is_file() and not candidate.is_symlink():
                return candidate
        return None

    def _encode_thumbnail(self, source: Path, target: Path, max_side: int) -> None:
        with open_image(source) as opened:
            try:
                opened.draft("RGB", (max_side, max_side))
                image = ImageOps.exif_transpose(opened)
            except ValueError as exc:
                raise OSError(f"image cannot be decoded: {exc}") from exc
            image.thumbnail((max_side, max_side), resample=Image.Resampling.LANCZOS)
            if image.mode not in {"RGB", "RGBA"}:
                transparent = "A" in image.getbands() or "transparency" in image.info
                image = image.convert("RGBA" if transparent else "RGB")
            with atomic_file(Path(target), sync_directory=False) as temporary:
                image.save(
                    temporary,
                    format="WEBP",
                    quality=THUMBNAIL_WEBP_QUALITY,
                    method=THUMBNAIL_WEBP_METHOD,
                )

    def thumbnail_blob(
        self,
        image_id: str,
        max_side: int,
        *,
        expected_revision: str | None = None,
        _priority: int = 0,
        workspace_id: str | None = None,
    ) -> tuple[str, ImageRecord, int]:
        """Ensure the WebP thumbnail exists in BlobStore and return ``(key, record, side)``."""
        if not 1 <= max_side <= MAX_THUMBNAIL_SIDE:
            raise InvalidImageRequest(
                f"max_side must be between 1 and {MAX_THUMBNAIL_SIDE}"
            )
        canonical_side = next(side for side in THUMBNAIL_SIDES if side >= max_side)
        ws_id = workspace_id or self.workspace_id
        record = self.get(
            image_id,
            revision=expected_revision,
            _reconcile=_priority == 0,
            workspace_id=ws_id,
        )
        row = self.repo.get(image_id, workspace_id=ws_id, revision=record.revision)
        if row is None:
            raise ImageNotFoundError(image_id)
        existing = row.thumbnail_keys.get(canonical_side)
        if existing and self.blob_store.head(existing) is not None:
            return existing, record, canonical_side

        gate_name = f"{record.image_id}-{record.revision}-{canonical_side}.webp"
        gate = self._acquire_thumbnail_gate(gate_name, _priority)
        try:
            with gate:
                row = self.repo.get(image_id, workspace_id=ws_id, revision=record.revision)
                if row is None:
                    raise ImageNotFoundError(image_id)
                existing = row.thumbnail_keys.get(canonical_side)
                if existing and self.blob_store.head(existing) is not None:
                    return existing, record, canonical_side
                with self._thumbnail_budget.acquire(_priority, gate_name):
                    key = self.repo.ensure_thumbnail_blob(row, canonical_side)
                return key, record, canonical_side
        finally:
            self._release_thumbnail_gate(gate_name)

    def thumbnail(
        self,
        image_id: str,
        max_side: int,
        *,
        expected_revision: str | None = None,
        _priority: int = 0,
        workspace_id: str | None = None,
    ) -> Path:
        """Ensure thumbnail exists in both BlobStore and local ``thumbnail_root``."""
        if not 1 <= max_side <= MAX_THUMBNAIL_SIDE:
            raise InvalidImageRequest(
                f"max_side must be between 1 and {MAX_THUMBNAIL_SIDE}"
            )
        canonical_side = next(side for side in THUMBNAIL_SIDES if side >= max_side)
        ws_id = workspace_id or self.workspace_id
        record = self.get(
            image_id,
            revision=expected_revision,
            _reconcile=_priority == 0,
            workspace_id=ws_id,
        )
        target = self._thumbnail_path(record, canonical_side)
        if target.is_file() and not target.is_symlink():
            return target

        gate = self._acquire_thumbnail_gate(target.name, _priority)
        try:
            with gate:
                if target.is_file() and not target.is_symlink():
                    return target
                self.thumbnail_root.mkdir(parents=True, exist_ok=True)
                row = self.repo.get(image_id, workspace_id=ws_id, revision=record.revision)
                if row is None:
                    raise ImageNotFoundError(image_id)
                existing_key = row.thumbnail_keys.get(canonical_side)
                if existing_key and self.blob_store.head(existing_key) is not None:
                    with self.blob_store.open(existing_key) as stream:
                        data = stream.read_all()
                    with atomic_file(target, sync_directory=False) as temp_path:
                        temp_path.write_bytes(data)
                    return target

                cached_larger = self._cached_source(record, canonical_side)
                if cached_larger is not None or (record.source_fs_path and record.path.is_file()):
                    source = cached_larger or record.path
                    with self._thumbnail_budget.acquire(_priority, target.name):
                        self._encode_thumbnail(source, target, canonical_side)
                    try:
                        current = self.get(image_id, _reconcile=_priority == 0, workspace_id=ws_id)
                    except ImageNotFoundError:
                        target.unlink(missing_ok=True)
                        raise
                    if current.revision != record.revision:
                        target.unlink(missing_ok=True)
                        if expected_revision is not None:
                            raise ImageNotFoundError(
                                f"image revision no longer exists: {image_id}"
                            )
                        return self.thumbnail(
                            image_id, canonical_side, _priority=_priority, workspace_id=ws_id
                        )
                    b_key = thumbnail_blob_key(
                        record.workspace_id,
                        record.image_id,
                        canonical_side,
                        revision=record.revision,
                    )
                    try:
                        self.blob_store.put(b_key, target.read_bytes(), "image/webp")
                    except BlobAlreadyExistsError:
                        pass
                    self.repo.record_thumbnail_key(
                        record.image_id, record.revision, canonical_side, b_key
                    )
                    return target

                with self._thumbnail_budget.acquire(_priority, target.name):
                    b_key = self.repo.ensure_thumbnail_blob(row, canonical_side)
                with self.blob_store.open(b_key) as stream:
                    data = stream.read_all()
                with atomic_file(target, sync_directory=False) as temp_path:
                    temp_path.write_bytes(data)
                return target
        finally:
            self._release_thumbnail_gate(target.name)

    def _thumbnail_path(self, record: ImageRecord, max_side: int) -> Path:
        return self.thumbnail_root / (
            f"{record.image_id}-{record.revision}-{max_side}.webp"
        )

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
            if entry[1][0] <= 0:
                self._thumbnail_gates.pop(name, None)
                self._thumbnail_budget.forget(name)

    def warm_thumbnails(
        self, image_ids: Iterable[str], *, backfill: bool = False,
    ) -> None:
        with self._warm_lock:
            if backfill:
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
                for side in sorted(WARM_THUMBNAIL_SIDES, reverse=True):
                    self.thumbnail(image_id, side, _priority=priority)
            except (ImageNotFoundError, InvalidImageRequest, OSError) as exc:
                logger.debug("thumbnail warm skipped for %s: %s", image_id, exc)
            except Exception:
                logger.exception("thumbnail warm failed for %s", image_id)
            finally:
                with self._warm_lock:
                    self._warming.discard(image_id)

    def warm_missing_thumbnails(self) -> int:
        if self._ingest_output_roots:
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
        rows = self.repo.list_all_active(workspace_id=self.workspace_id)
        largest = max(WARM_THUMBNAIL_SIDES)
        try:
            with os.scandir(self.thumbnail_root) as entries:
                cached = {entry.name for entry in entries}
        except FileNotFoundError:
            cached = set()
        pending = [
            row.image_id
            for row in rows
            if row.visible_in_gallery
            and (
                largest not in row.thumbnail_keys
                or self._thumbnail_path(self._to_record(row), largest).name not in cached
            )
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

    def close(self) -> None:
        with self._warm_lock:
            for image_id in self._warm_queue:
                self._warming.discard(image_id)
            self._warm_queue.clear()
            self._backfill_queue = iter(())
            self._backfill_pending = False
        if self._owns_db:
            self.db.close()

    def delete(
        self,
        image_id: str,
        *,
        favorite: bool = False,
        _reconcile: bool = True,
        _cleanup: bool = True,
        _index_sync: bool = True,
        workspace_id: str | None = None,
    ) -> ImageRecord:
        """Soft-delete an image into DB trash; keep blobs until purged or expired."""
        ws_id = workspace_id or self.workspace_id
        record = self.get(image_id, _reconcile=_reconcile, workspace_id=ws_id)
        deleted_row = self.repo.soft_delete(
            image_id, favorite=favorite, workspace_id=ws_id
        )
        if deleted_row is None:
            raise ImageNotFoundError(image_id)
        # Remove local output_roots mirror if present so local reconcile does
        # not re-ingest it; blobs remain safely in BlobStore for restore.
        if self._ingest_output_roots and record.source_fs_path:
            try:
                Path(record.source_fs_path).unlink(missing_ok=True)
            except OSError as exc:
                logger.warning(
                    "could not unlink local mirror %s after soft-delete: %s",
                    record.source_fs_path,
                    exc,
                )
        with self._lock:
            self._manifest_cache.pop(image_id, None)
            self._direct_update_at = time.monotonic()
        if _cleanup:
            self._remove_local_tiles((record,))
        return record

    def delete_many(
        self,
        image_ids: Iterable[str],
        *,
        favorite_ids: frozenset[str] = frozenset(),
        workspace_id: str | None = None,
    ) -> tuple[list[str], list[str], list[str]]:
        deleted: list[ImageRecord] = []
        records, missing = self.get_many(image_ids, workspace_id=workspace_id)
        failed: list[str] = []
        for record in records:
            image_id = record.image_id
            try:
                record = self.delete(
                    image_id,
                    favorite=image_id in favorite_ids,
                    _reconcile=False,
                    _cleanup=False,
                    _index_sync=False,
                    workspace_id=workspace_id,
                )
            except ImageNotFoundError:
                missing.append(image_id)
            except OSError:
                logger.exception("bulk image deletion failed for %s", image_id)
                failed.append(image_id)
            else:
                deleted.append(record)
        self._remove_local_tiles(deleted)
        return [record.image_id for record in deleted], missing, failed

    def prune_thumbnails(self) -> int:
        """Remove obsolete local cached thumbnail files under ``thumbnail_root``."""
        with self._thumbnail_cleanup_lock:
            with self._lock:
                if self._ingest_output_roots and (
                    self._reconciled_at == 0.0 or self._scan_incomplete
                ):
                    return 0
            active_revisions = {
                row.image_id: row.revision
                for row in self.repo.list_all_active(workspace_id=self.workspace_id)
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
                    if (
                        active_revisions.get(image_id) == revision
                        and int(match["side"]) in THUMBNAIL_SIDES
                    ):
                        continue
                    try:
                        if entry.is_file(follow_symlinks=False):
                            Path(entry.path).unlink()
                            removed += 1
                    except FileNotFoundError:
                        pass
            return removed

    def _remove_local_tiles(self, records: Iterable[ImageRecord]) -> None:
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
    *,
    workspace_id: str | None = None,
) -> tuple[Path, int, list[str]]:
    """Pack the requested catalog images from BlobStore into a temporary ZIP file."""
    records, skipped = catalog.get_many(image_ids, workspace_id=workspace_id)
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
                name = f"{record.origin}/{record.relative_path}"
                if name in used:
                    stem = Path(name)
                    name = (
                        f"{stem.with_suffix('')}-{record.image_id[:8]}"
                        f"{stem.suffix}"
                    )
                used.add(name)
                with catalog.open_image_blob(record) as stream:
                    with bundle.open(name, "w") as member:
                        for chunk in stream.iter_chunks():
                            member.write(chunk)
    except BaseException:
        archive.unlink(missing_ok=True)
        raise
    return archive, len(records), skipped
