"""Disposable, revision-aware SQLite acceleration for the filesystem gallery."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Iterable


class GalleryIndex:
    def __init__(self, state_dir: str | Path):
        root = Path(state_dir).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / ".krea2pipe-gallery-index.sqlite3"
        db = self._connect()
        try:
            with db:
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("""CREATE TABLE IF NOT EXISTS images (
                    id TEXT PRIMARY KEY, revision TEXT NOT NULL, origin TEXT NOT NULL,
                    relative TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
                    format TEXT NOT NULL, device INTEGER NOT NULL, inode INTEGER NOT NULL,
                    size INTEGER NOT NULL, mtime INTEGER NOT NULL, ctime INTEGER NOT NULL,
                    document TEXT)""")
        finally:
            db.close()

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("PRAGMA synchronous=NORMAL")
        db.row_factory = sqlite3.Row
        return db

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
