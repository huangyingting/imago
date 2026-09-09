"""Small crash-durability helpers shared by local state backends."""
from __future__ import annotations

import os


def fsync_directory(path: str) -> None:
    """Persist directory entry changes such as replace, create, and unlink."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
