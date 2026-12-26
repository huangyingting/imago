"""The gallery's trash: deleted images kept for a while before they are gone.

A delete moves the image into a ``.trash`` directory inside its own output
root, so the move is a rename on one filesystem and the catalog walk, which
skips dot-entries, no longer sees it. Each deleted image gets its own entry
directory, named for the deletion time and the image ID, holding the file at
its original output-relative path (and a ``.favorite`` marker when it was a
favorite). The entry therefore describes itself: no separate store records the
trash. Restoring renames the file back, so the image keeps its ID, its
modification time and with it its place in the gallery.
"""

from __future__ import annotations

import io
import logging
import os
import re
import shutil
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from .image_description import open_image

logger = logging.getLogger(__name__)

TRASH_DIRECTORY = ".trash"
FAVORITE_MARKER = ".favorite"
TRASH_RETENTION_DAYS = 30
TRASH_RETENTION_NS = TRASH_RETENTION_DAYS * 86_400 * 1_000_000_000
TRASH_THUMBNAIL_SIDE = 384
#: An entry ID: the image's origin, the deletion time in nanoseconds and the
#: image ID. Origins are fixed words, so the ID never names a path.
TRASH_ENTRY_ID_PATTERN = re.compile(r"(source|job|idle)-([0-9]{1,20})-([0-9a-f]{32})")
_ENTRY_DIRECTORY_PATTERN = re.compile(r"([0-9]{1,20})-([0-9a-f]{32})")


class TrashEntryNotFoundError(FileNotFoundError):
    """No trash entry has this ID."""


class InvalidTrashRequest(ValueError):
    """A malformed trash request."""


@dataclass(frozen=True)
class TrashEntry:
    origin: str
    image_id: str
    relative_path: str
    deleted_at_ns: int
    directory: Path
    size: int
    favorite: bool

    @property
    def entry_id(self) -> str:
        return f"{self.origin}-{self.deleted_at_ns}-{self.image_id}"

    @property
    def path(self) -> Path:
        return self.directory / self.relative_path

    @property
    def expires_at_ns(self) -> int:
        return self.deleted_at_ns + TRASH_RETENTION_NS

    def as_json(self) -> dict[str, Any]:
        def iso(ns: int) -> str:
            return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).isoformat(timespec="seconds")

        return {
            "id": self.entry_id,
            "image_id": self.image_id,
            "origin": self.origin,
            "path": self.relative_path,
            "size": self.size,
            "favorite": self.favorite,
            "deleted_at": iso(self.deleted_at_ns),
            "expires_at": iso(self.expires_at_ns),
            "urls": {"thumbnail": f"/v1/trash/{self.entry_id}/thumbnail"},
        }


def parse_entry_ids(payload: object) -> list[str]:
    """The entry IDs of a ``{"ids": [...]}`` request, deduplicated in order."""
    if not isinstance(payload, dict) or set(payload) != {"ids"}:
        raise InvalidTrashRequest("request body must be a JSON object holding only ids")
    ids = payload["ids"]
    if not isinstance(ids, list) or not ids or len(ids) > 500:
        raise InvalidTrashRequest("ids must be a list of 1 to 500 trash entry IDs")
    if not all(isinstance(value, str) and TRASH_ENTRY_ID_PATTERN.fullmatch(value) for value in ids):
        raise InvalidTrashRequest("ids must be trash entry IDs")
    return list(dict.fromkeys(ids))


class ImageTrash:
    """Trash entries under each output root's ``.trash`` directory."""

    def __init__(
        self,
        output_roots: Mapping[str, Path],
        image_id: Callable[[str, str], str],
    ):
        self._roots = dict(output_roots)
        self._image_id = image_id

    def move_in(self, origin: str, relative_path: str, path: Path, image_id: str, *, favorite: bool) -> None:
        """Move ``path`` into a new trash entry. Raises ``FileNotFoundError``
        when the file is already gone."""
        directory = self._roots[origin] / TRASH_DIRECTORY / f"{time.time_ns()}-{image_id}"
        target = directory / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.rename(path, target)
        except OSError:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        if favorite:
            (directory / FAVORITE_MARKER).touch()

    def _entry(self, origin: str, directory: Path, deleted_at_ns: int, image_id: str) -> TrashEntry | None:
        files: list[Path] = []
        for current, subdirectories, names in os.walk(directory):
            subdirectories[:] = [name for name in subdirectories if not name.startswith(".")]
            files.extend(Path(current) / name for name in names if not name.startswith("."))
        if len(files) != 1:
            return None
        file = files[0]
        relative_path = file.relative_to(directory).as_posix()
        if self._image_id(relative_path, origin) != image_id:
            return None
        try:
            stat = file.stat(follow_symlinks=False)
        except OSError:
            return None
        return TrashEntry(
            origin=origin,
            image_id=image_id,
            relative_path=relative_path,
            deleted_at_ns=deleted_at_ns,
            directory=directory,
            size=stat.st_size,
            favorite=(directory / FAVORITE_MARKER).exists(),
        )

    def _directories(self) -> Iterable[tuple[str, Path, int, str]]:
        for origin, root in self._roots.items():
            try:
                with os.scandir(root / TRASH_DIRECTORY) as entries:
                    found = [
                        (entry.name, Path(entry.path))
                        for entry in entries
                        if entry.is_dir(follow_symlinks=False)
                    ]
            except FileNotFoundError:
                continue
            for name, directory in found:
                match = _ENTRY_DIRECTORY_PATTERN.fullmatch(name)
                if match is not None:
                    yield origin, directory, int(match.group(1)), match.group(2)

    def entries(self) -> list[TrashEntry]:
        """Every readable entry, most recently deleted first."""
        entries = [
            entry
            for origin, directory, deleted_at_ns, image_id in self._directories()
            if (entry := self._entry(origin, directory, deleted_at_ns, image_id)) is not None
        ]
        entries.sort(key=lambda entry: (entry.deleted_at_ns, entry.image_id), reverse=True)
        return entries

    def get(self, entry_id: str) -> TrashEntry:
        match = TRASH_ENTRY_ID_PATTERN.fullmatch(entry_id)
        if match is None:
            raise InvalidTrashRequest("invalid trash entry ID")
        origin, deleted_at, image_id = match.groups()
        root = self._roots.get(origin)
        if root is None:
            raise TrashEntryNotFoundError(f"trash entry not found: {entry_id}")
        directory = root / TRASH_DIRECTORY / f"{deleted_at}-{image_id}"
        entry = (
            self._entry(origin, directory, int(deleted_at), image_id)
            if directory.is_dir() and not directory.is_symlink()
            else None
        )
        if entry is None:
            raise TrashEntryNotFoundError(f"trash entry not found: {entry_id}")
        return entry

    def restore(self, entry_ids: Iterable[str]) -> tuple[list[tuple[TrashEntry, Path]], list[str], list[str]]:
        """Move entries back to their original paths.

        Returns the restored entries with their restored paths, the IDs that
        no longer exist, and the IDs whose original path is taken again.
        """
        restored: list[tuple[TrashEntry, Path]] = []
        missing: list[str] = []
        conflicts: list[str] = []
        for entry_id in entry_ids:
            try:
                entry = self.get(entry_id)
            except TrashEntryNotFoundError:
                missing.append(entry_id)
                continue
            target = self._roots[entry.origin] / entry.relative_path
            if os.path.lexists(target):
                conflicts.append(entry_id)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.rename(entry.path, target)
            except FileNotFoundError:
                missing.append(entry_id)
                continue
            shutil.rmtree(entry.directory, ignore_errors=True)
            restored.append((entry, target))
        return restored, missing, conflicts

    def purge(self, entry_ids: Iterable[str]) -> tuple[list[str], list[str]]:
        """Delete entries for good. Returns the purged and the missing IDs."""
        purged: list[str] = []
        missing: list[str] = []
        for entry_id in entry_ids:
            try:
                entry = self.get(entry_id)
            except TrashEntryNotFoundError:
                missing.append(entry_id)
                continue
            shutil.rmtree(entry.directory)
            purged.append(entry_id)
        return purged, missing

    def purge_all(self) -> int:
        removed = 0
        for _origin, directory, _deleted_at, _image_id in list(self._directories()):
            shutil.rmtree(directory)
            removed += 1
        return removed

    def purge_expired(self, now_ns: int | None = None) -> int:
        """Delete entries older than the retention period; reads only the
        entry directory names, so it is cheap enough to run often."""
        now_ns = time.time_ns() if now_ns is None else now_ns
        removed = 0
        for _origin, directory, deleted_at_ns, _image_id in list(self._directories()):
            if deleted_at_ns + TRASH_RETENTION_NS <= now_ns:
                try:
                    shutil.rmtree(directory)
                except OSError as exc:
                    logger.warning("could not purge expired trash entry %s: %s", directory, exc)
                    continue
                removed += 1
        return removed

    def thumbnail(self, entry_id: str, max_side: int = TRASH_THUMBNAIL_SIDE) -> bytes:
        """A WebP preview of a trashed image. Trash previews are not cached:
        they are rarely viewed and the entry may be purged at any time."""
        entry = self.get(entry_id)
        with open_image(entry.path) as opened:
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
            image.save(buffer, format="WEBP", quality=80, method=4)
        return buffer.getvalue()
