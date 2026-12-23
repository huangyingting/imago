"""Shared helpers for persistent operational state."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

def fsync_directory(path: Path) -> None:
    """Persist directory entry changes after an atomic replace or unlink."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    directory_fd = os.open(path, flags)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


@contextmanager
def atomic_file(path: Path, *, sync_directory: bool = True) -> Iterator[Path]:
    """A sibling temporary path for the block to write ``path``'s new content
    to. When the block exits cleanly the file is fsynced and renamed over
    ``path`` (and, with ``sync_directory``, the rename is made durable too;
    rebuildable caches skip it); on any error the temporary file is removed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=f".tmp{path.suffix}" if path.suffix else ".tmp",
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        yield temporary
        with open(temporary, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        if sync_directory:
            fsync_directory(path.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def atomic_write_text(
    path: Path,
    content: str,
    *,
    mode: int | None = None,
    validate: Callable[[Path], None] | None = None,
    before_replace: Callable[[Path], None] | None = None,
) -> None:
    """Crash-durably replace a text file with a validated sibling temp file."""
    with atomic_file(path) as temporary:
        temporary.write_text(content, encoding="utf-8")
        if mode is not None:
            os.chmod(temporary, mode)
        if validate is not None:
            validate(temporary)
        if before_replace is not None:
            before_replace(temporary)


def resolve_sqlite_state(state_dir: Path, database_name: str) -> Path:
    """Return the canonical SQLite state database path."""
    return state_dir / database_name
