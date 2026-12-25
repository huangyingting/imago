"""Shared helpers for persistent operational state."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

StatIdentity = tuple[int, int, int, int, int]


def stat_identity(stat: os.stat_result) -> StatIdentity:
    """What tells one version of a file from another: its device, inode,
    size, modification time and change time. A rewrite, a replace or an
    in-place edit changes at least one of them."""
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def file_identity(path: str | os.PathLike) -> tuple[str, int, int, int, int] | None:
    """What a cache keyed on a file's contents compares: its path, device,
    inode, size and modification time, so a replaced or rewritten file is a
    new key. None when the file cannot be read."""
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return (os.fspath(path), *stat_identity(stat)[:4])


def fsync_directory(path: Path) -> None:
    """Persist directory entry changes after an atomic replace or unlink."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    directory_fd = os.open(path, flags)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


@contextmanager
def atomic_file(
    path: Path, *, sync_directory: bool = True, replace: bool = True,
) -> Iterator[Path]:
    """A sibling temporary path for the block to write ``path``'s new content
    to. When the block exits cleanly the file is fsynced and renamed over
    ``path`` (and, with ``sync_directory``, the rename is made durable too;
    rebuildable caches skip it); on any error the temporary file is removed.

    With ``replace=False`` an existing ``path`` is never overwritten: the
    file is published with a hard link, which fails with ``FileExistsError``
    when another writer got there first, so callers pick another name."""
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
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
            temporary.unlink()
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


def read_json_store(
    path: str | os.PathLike, label: str, *, version: tuple[str, int] | None = None,
) -> dict[str, Any] | None:
    """The JSON object stored at ``path``, or None when there is none.

    A store that cannot be read, is not an object, or whose ``version``
    field is not the given version raises ``OSError``: it is never treated
    as an empty store that the next write would replace.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        payload = json.loads(text)
    except ValueError as exc:
        raise OSError(f"invalid {label} {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise OSError(f"invalid {label} {path}")
    if version is not None and payload.get(version[0]) != version[1]:
        raise OSError(f"invalid {label} {path}: unsupported version")
    return payload


def write_json_store(
    path: str | os.PathLike, payload: dict[str, Any], *, compact: bool = False, mode: int | None = None,
) -> None:
    """Crash-durably replace the JSON store at ``path``."""
    target = Path(path)
    layout: dict[str, Any] = {"separators": (",", ":")} if compact else {"indent": 2}
    atomic_write_text(target, json.dumps(payload, ensure_ascii=False, **layout) + "\n", mode=mode)


def open_sqlite(
    path: str | os.PathLike, *, read_only: bool = False, check_same_thread: bool = True,
) -> sqlite3.Connection:
    """A connection to a state database with rows by name, a 30 s busy wait
    and, when writable, write-ahead logging with normal syncs."""
    target = Path(path)
    db = sqlite3.connect(
        target.resolve().as_uri() + "?mode=ro" if read_only else target,
        uri=read_only, timeout=30, check_same_thread=check_same_thread,
    )
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA busy_timeout=30000")
    if not read_only:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=NORMAL")
    return db
