"""Shared helpers for persistent operational state."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from pathlib import Path

def fsync_directory(path: Path) -> None:
    """Persist directory entry changes after an atomic replace or unlink."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    directory_fd = os.open(path, flags)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def atomic_write_text(
    path: Path,
    content: str,
    *,
    mode: int | None = None,
    validate: Callable[[Path], None] | None = None,
    before_replace: Callable[[Path], None] | None = None,
) -> None:
    """Crash-durably replace a text file with a validated sibling temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=f".tmp{path.suffix}" if path.suffix else ".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(temporary, mode)
        if validate is not None:
            validate(temporary)
        if before_replace is not None:
            before_replace(temporary)
        os.replace(temporary, path)
        fsync_directory(path.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def resolve_sqlite_state(state_dir: Path, database_name: str) -> Path:
    """Return the canonical database path; renames belong to migration tooling."""
    return state_dir / database_name
