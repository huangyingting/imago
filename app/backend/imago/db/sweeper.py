"""Background sweeper for expired soft-deleted trash and orphaned blobs.

Because image publishing writes blobs before committing the database row, a
crash or failed transaction can leave an unreferenced blob behind. This
sweeper reconciles storage against the authoritative ``images`` table:

1. Permanently purges soft-deleted rows past the retention window and deletes
   their image and thumbnail blobs.
2. Deletes blobs under ``workspaces/`` that no database record references and
   that are older than the orphan grace period (avoiding races with in-flight
   uploads).
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, select

from ..storage.base import BlobStore
from .engine import ControlPlaneDatabase
from .schema import images

logger = logging.getLogger(__name__)

DEFAULT_TRASH_RETENTION_DAYS = 30
DEFAULT_ORPHAN_GRACE_SECONDS = 3600
DEFAULT_SWEEP_INTERVAL_SECONDS = 900.0


@dataclass(frozen=True, slots=True)
class SweepReport:
    """Summary of one sweeper pass."""

    expired_trash_purged: int
    orphan_blobs_deleted: int
    blobs_scanned: int


def _extract_thumbnail_keys(primary_key: str | None, keys_json: str | None) -> set[str]:
    found: set[str] = set()
    if primary_key:
        found.add(primary_key)
    if keys_json:
        try:
            parsed = json.loads(keys_json)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            for value in parsed.values():
                if isinstance(value, str) and value:
                    found.add(value)
    return found


class BlobSweeper:
    """Reconciles expired trash rows and orphan blobs against the control-plane DB."""

    def __init__(
        self,
        db: ControlPlaneDatabase,
        blob_store: BlobStore,
        *,
        trash_retention_days: int = DEFAULT_TRASH_RETENTION_DAYS,
        orphan_grace_seconds: int = DEFAULT_ORPHAN_GRACE_SECONDS,
        sweep_interval_seconds: float = DEFAULT_SWEEP_INTERVAL_SECONDS,
        prefix: str = "workspaces/",
    ) -> None:
        self._db = db
        self._blob_store = blob_store
        self.trash_retention_days = trash_retention_days
        self.orphan_grace_seconds = orphan_grace_seconds
        self.sweep_interval_seconds = sweep_interval_seconds
        self.prefix = prefix
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def purge_expired_trash(self, *, now: datetime | None = None) -> int:
        """Delete soft-deleted image rows past retention and remove their blobs."""
        current = now or datetime.now(timezone.utc)
        cutoff = current - timedelta(days=self.trash_retention_days)
        with self._db.begin() as conn:
            expired_rows = conn.execute(
                select(
                    images.c.id,
                    images.c.blob_key,
                    images.c.thumbnail_key,
                    images.c.thumbnail_keys_json,
                ).where(
                    images.c.deleted_at.is_not(None),
                    images.c.deleted_at <= cutoff,
                )
            ).all()
            if not expired_rows:
                return 0
            expired_ids = [row.id for row in expired_rows]
            conn.execute(delete(images).where(images.c.id.in_(expired_ids)))

        for row in expired_rows:
            keys = {row.blob_key} | _extract_thumbnail_keys(
                row.thumbnail_key, row.thumbnail_keys_json
            )
            for key in keys:
                try:
                    self._blob_store.delete(key)
                except OSError as exc:
                    logger.warning("sweeper could not delete expired blob %s: %s", key, exc)
        return len(expired_rows)

    def sweep_orphans(self, *, now: datetime | None = None) -> tuple[int, int]:
        """Delete blobs under ``prefix`` unreferenced in DB and older than grace period."""
        current = now or datetime.now(timezone.utc)
        grace_cutoff = current - timedelta(seconds=self.orphan_grace_seconds)

        with self._db.connect() as conn:
            rows = conn.execute(
                select(
                    images.c.blob_key,
                    images.c.thumbnail_key,
                    images.c.thumbnail_keys_json,
                )
            ).all()
        referenced: set[str] = set()
        for row in rows:
            if row.blob_key:
                referenced.add(row.blob_key)
            referenced.update(
                _extract_thumbnail_keys(row.thumbnail_key, row.thumbnail_keys_json)
            )

        scanned = 0
        deleted = 0
        for blob in self._blob_store.list(self.prefix):
            scanned += 1
            if blob.key in referenced:
                continue
            # Only sweep image and thumbnail namespaces owned by the catalog.
            if "/images/" not in blob.key and "/thumbnails/" not in blob.key:
                continue
            if blob.last_modified > grace_cutoff:
                continue
            try:
                if self._blob_store.delete(blob.key):
                    deleted += 1
            except OSError as exc:
                logger.warning("sweeper could not delete orphan blob %s: %s", blob.key, exc)
        return deleted, scanned

    def run_once(self, *, now: datetime | None = None) -> SweepReport:
        """Execute one complete purge + orphan sweep pass."""
        current = now or datetime.now(timezone.utc)
        expired = self.purge_expired_trash(now=current)
        orphans, scanned = self.sweep_orphans(now=current)
        report = SweepReport(
            expired_trash_purged=expired,
            orphan_blobs_deleted=orphans,
            blobs_scanned=scanned,
        )
        if expired or orphans:
            logger.info(
                "blob sweep finished: purged %d expired trash rows, deleted %d orphan blobs (scanned %d)",
                expired,
                orphans,
                scanned,
            )
        return report

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name="imago-blob-sweeper",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def _loop(self) -> None:
        while not self._stop.wait(self.sweep_interval_seconds):
            try:
                self.run_once()
            except Exception:
                logger.exception("periodic blob sweep failed")
