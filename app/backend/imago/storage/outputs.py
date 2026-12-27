"""Which blob store holds an output directory.

Renders name their destination as a configured output directory
(a workspace area such as ``media-dir/workspaces/owner``, the prompt batch
directory below it, ``media-dir/system/idle``). The service binds
media-dir to its store at startup; an output directory below a bound root is
written through that store at the key prefix of its path below the root. An
unbound directory (a one-shot CLI render, a test) is written through a disk
store rooted at its media-dir, found above its ``workspaces`` or ``system``
directory, so its keys are the ones a catalog over that media-dir reads.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

from .base import BlobStore
from .disk import DiskBlobStore

_lock = threading.Lock()
_bindings: dict[Path, BlobStore] = {}


def bind(root: str | os.PathLike, store: BlobStore) -> None:
    """Write output directories below ``root`` through ``store``."""
    with _lock:
        _bindings[Path(root).expanduser().resolve()] = store


def target(output_dir: str | os.PathLike) -> tuple[BlobStore, str]:
    """The store and key prefix (ending in ``/``) for ``output_dir``."""
    directory = Path(output_dir).expanduser().resolve()
    with _lock:
        bound = sorted(_bindings.items(), key=lambda item: len(item[0].parts), reverse=True)
    for root, store in bound:
        if directory != root and directory.is_relative_to(root):
            return store, f"{directory.relative_to(root).as_posix()}/"
    root = unbound_root(directory)
    return DiskBlobStore(root), f"{directory.relative_to(root).as_posix()}/"


def unbound_root(directory: Path) -> Path:
    """The media-dir of an unbound output directory: the parent of the
    ``workspaces`` or ``system`` directory it is below, else its own parent."""
    for ancestor in (directory, *directory.parents):
        if ancestor.name in {"workspaces", "system"} and ancestor != directory:
            return ancestor.parent
    return directory.parent


def store_for(output_dir: str | os.PathLike) -> BlobStore:
    """The store an output directory's renders are in; their keys are full keys."""
    return target(output_dir)[0]


def read(output_dir: str | os.PathLike, key: str) -> bytes:
    """The bytes of the render at ``key`` in ``output_dir``'s store."""
    with store_for(output_dir).open(key) as stream:
        return stream.read_all()
