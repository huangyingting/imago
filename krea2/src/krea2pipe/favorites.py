"""Images a person marked as worth keeping.

A library that grows by thousands of renders a day is mostly noise, and the
only durable signal about which frames matter is the one a human gives. The
gallery already offers bulk delete for clearing a bad batch; this store is its
counterpart, so the handful of keepers can be pinned and filtered back out
without being rescued from a folder by hand.

Favourites are keyed by catalog image id. Unlike the anatomy labels, that id is
a hash of the origin and the output-relative path, so it survives a restart and
a file rewrite, and it is exactly what the HTTP surface already speaks.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def _now() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


class FavoriteStore:
    """Thread-safe JSON-backed set of favourited catalog image ids."""

    def __init__(
        self,
        state_dir: str | os.PathLike,
        *,
        filename: str = "favorites.json",
    ):
        self.path = Path(state_dir).expanduser().resolve() / filename
        self._lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._entries: dict[str, dict[str, str]] = {}
        self._ids: frozenset[str] | None = None
        self._loaded = False

    def _load_locked(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # A corrupt file must not take the gallery down; the next write
            # replaces it with a well-formed document.
            return
        entries = payload.get("favorites") if isinstance(payload, dict) else None
        if not isinstance(entries, list):
            return
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            image_id = entry.get("id")
            if not isinstance(image_id, str) or not image_id:
                continue
            self._entries[image_id] = {
                "id": image_id,
                "path": (
                    entry["path"] if isinstance(entry.get("path"), str) else ""
                ),
                "favorited_at": (
                    entry["favorited_at"]
                    if isinstance(entry.get("favorited_at"), str)
                    else ""
                ),
            }

    def _write_locked(self, entries: dict[str, dict[str, str]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"favorites": list(entries.values())}
        handle, temporary = tempfile.mkstemp(
            dir=str(self.path.parent),
            prefix=f".{self.path.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                json.dump(payload, file, ensure_ascii=False, separators=(",", ":"))
                file.write("\n")
            os.replace(temporary, self.path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def ids(self) -> frozenset[str]:
        """Every favourited image id."""

        with self._lock:
            self._load_locked()
            if self._ids is None:
                self._ids = frozenset(self._entries)
            return self._ids

    def _publish(self, entries: dict[str, dict[str, str]]) -> None:
        self._write_locked(entries)
        with self._lock:
            self._entries = entries
            self._ids = None

    def contains(self, image_id: str) -> bool:
        with self._lock:
            self._load_locked()
            return image_id in self._entries

    def count(self) -> int:
        with self._lock:
            self._load_locked()
            return len(self._entries)

    def add(self, image_id: str, relative_path: str = "") -> bool:
        """Mark an image. Returns ``True`` when it was not already marked."""

        with self._write_lock:
            with self._lock:
                self._load_locked()
                if image_id in self._entries:
                    return False
                candidate = dict(self._entries)
            candidate[image_id] = {
                "id": image_id,
                "path": relative_path,
                "favorited_at": _now(),
            }
            self._publish(candidate)
            return True

    def remove(self, image_id: str) -> bool:
        """Unmark an image. Returns ``True`` when it had been marked."""

        with self._write_lock:
            with self._lock:
                self._load_locked()
                if image_id not in self._entries:
                    return False
                candidate = dict(self._entries)
            candidate.pop(image_id)
            self._publish(candidate)
            return True

    def discard_many(self, image_ids: Iterable[str]) -> int:
        """Drop marks for deleted images. Returns how many were removed."""

        with self._write_lock:
            with self._lock:
                self._load_locked()
                candidate = dict(self._entries)
            removed = 0
            for image_id in image_ids:
                if candidate.pop(image_id, None) is not None:
                    removed += 1
            if removed:
                self._publish(candidate)
            return removed

    def as_json(self) -> dict[str, Any]:
        with self._lock:
            self._load_locked()
            return {
                "favorites": [
                    dict(entry) for entry in sorted(
                        self._entries.values(),
                        key=lambda entry: entry["favorited_at"],
                        reverse=True,
                    )
                ],
                "total": len(self._entries),
            }
