"""Durable queue-stop state and the shared distributor lock."""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from durability import fsync_directory  # noqa: E402

STATE_DIR = Path("/var/lib/imago-queue-stop")
STATE_PATH = STATE_DIR / "state.json"
LOCK_PATH = STATE_DIR / "coordination.lock"
ASSIGNMENTS_PATH = STATE_DIR / "assignments" / "last.json"
NAME = re.compile(r"^[A-Z][A-Z0-9-]{0,62}$")


def validate_name(name: Any) -> str:
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ValueError(f"invalid VM name {name!r}")
    return name


def load_state(path: Path = STATE_PATH) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("invalid queue-stop state version")
    for key in ("records", "observations"):
        if not isinstance(data.get(key), dict):
            raise TypeError(f"invalid queue-stop state {key}")
        for name, value in data[key].items():
            validate_name(name)
            if not isinstance(value, dict):
                raise TypeError(f"invalid state for {name}")
    return data


def atomic_json(path: Path, data: Any, *, mode: int = 0o640) -> None:
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + "-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, sort_keys=True, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
            os.fchmod(fh.fileno(), mode)
            if path.exists():
                st = path.stat()
                if os.geteuid() == 0:
                    os.fchown(fh.fileno(), st.st_uid, st.st_gid)
        os.replace(tmp, path)
        fsync_directory(str(path.parent))
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def load_assignments(path: Path = ASSIGNMENTS_PATH) -> dict[str, float]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise TypeError("invalid assignment timestamps")
    for name, timestamp in data.items():
        validate_name(name)
        if (
            isinstance(timestamp, bool)
            or not isinstance(timestamp, (int, float))
            or not math.isfinite(timestamp)
            or timestamp < 0
        ):
            raise ValueError(f"invalid assignment timestamp for {name}")
    return data


@contextmanager
def shared_lock(path: Path = LOCK_PATH, *, blocking: bool = True) -> Iterator[None]:
    fd = os.open(path, os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
    try:
        flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
        fcntl.flock(fd, flags)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
