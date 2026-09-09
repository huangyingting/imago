"""Shared helpers for persistent operational state."""

from __future__ import annotations

import logging
import os
import sqlite3
import tempfile
from collections.abc import Callable
from pathlib import Path

logger = logging.getLogger(__name__)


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


def resolve_sqlite_state(
    state_dir: Path,
    database_name: str,
    legacy_names: tuple[str, ...],
) -> Path:
    """Return the canonical database path, migrating one legacy name."""
    target = state_dir / database_name
    legacy_paths = [
        state_dir / name
        for name in legacy_names
        if (state_dir / name).exists()
    ]
    if target.exists():
        if legacy_paths:
            names = ", ".join(str(path) for path in legacy_paths)
            raise OSError(
                f"both current and legacy SQLite state exist: {target}, {names}"
            )
        return target
    if len(legacy_paths) > 1:
        names = ", ".join(str(path) for path in legacy_paths)
        raise OSError(f"multiple legacy SQLite state files exist: {names}")
    if not legacy_paths:
        return target

    legacy = legacy_paths[0]
    database = sqlite3.connect(legacy, timeout=1)
    try:
        busy, _log_frames, _checkpointed = database.execute(
            "PRAGMA wal_checkpoint(TRUNCATE)"
        ).fetchone()
        if busy:
            raise OSError(
                f"cannot migrate active SQLite state from {legacy}"
            )
    finally:
        database.close()
    for suffix in ("-wal", "-shm"):
        Path(f"{legacy}{suffix}").unlink(missing_ok=True)
    os.replace(legacy, target)
    fsync_directory(state_dir)
    logger.info("migrated SQLite state %s -> %s", legacy, target)
    return target
