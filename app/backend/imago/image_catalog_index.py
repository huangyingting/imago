"""Disposable, revision-aware SQLite acceleration for the filesystem gallery."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Iterable

from .state import open_sqlite

#: The row layout. The index only accelerates the filesystem scan, so an
#: index at any other version is dropped and rebuilt from the files.
GALLERY_INDEX_VERSION = 1


class GalleryIndex:
    def __init__(self, state_dir: str | Path):
        root = Path(state_dir).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / ".imago-gallery-index.sqlite3"
        db = self._connect()
        try:
            with db:
                if int(db.execute("PRAGMA user_version").fetchone()[0]) != GALLERY_INDEX_VERSION:
                    db.execute("DROP TABLE IF EXISTS images")
                    db.execute(f"PRAGMA user_version={GALLERY_INDEX_VERSION}")
                db.execute("""CREATE TABLE IF NOT EXISTS images (
                    id TEXT PRIMARY KEY, revision TEXT NOT NULL, origin TEXT NOT NULL,
                    relative TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
                    format TEXT NOT NULL, device INTEGER NOT NULL, inode INTEGER NOT NULL,
                    size INTEGER NOT NULL, mtime INTEGER NOT NULL, ctime INTEGER NOT NULL,
                    document TEXT)""")
        finally:
            db.close()

    def _connect(self) -> sqlite3.Connection:
        return open_sqlite(self.path)

    def load(self) -> list[dict[str, Any]]:
        db = self._connect()
        try:
            return [dict(row) for row in db.execute("SELECT * FROM images")]
        finally:
            db.close()

    def update(self, rows: Iterable[tuple], removed: Iterable[str] = ()) -> None:
        rows = tuple(rows)
        removed = tuple(removed)
        if not rows and not removed:
            return
        db = self._connect()
        try:
            with db:
                db.executemany("""INSERT INTO images VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET revision=excluded.revision, origin=excluded.origin,
                    relative=excluded.relative, width=excluded.width, height=excluded.height,
                    format=excluded.format, device=excluded.device, inode=excluded.inode,
                    size=excluded.size, mtime=excluded.mtime, ctime=excluded.ctime,
                    document=excluded.document""", rows)
                db.executemany("DELETE FROM images WHERE id=?", ((key,) for key in removed))
        finally:
            db.close()
