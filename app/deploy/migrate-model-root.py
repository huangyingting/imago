#!/usr/bin/env python3
"""Move the shared model library on one filesystem and retain a compatibility link."""

from __future__ import annotations

import argparse
import os
import re
import stat
import subprocess
import sys
import tempfile
from pathlib import Path


MODEL_ROOT = re.compile(r'(?m)^(\s*model-root\s*=\s*)(?:"[^"]*"|\x27[^\x27]*\x27)')


def config_root(config: Path | None, root: Path, dry_run: bool) -> None:
    if config is None:
        return
    original = config.read_text(encoding="utf-8")
    updated, matches = MODEL_ROOT.subn(lambda match: f'{match[1]}"{root}"', original)
    if matches != 1:
        raise ValueError(f"expected exactly one model-root in {config}, found {matches}")
    if updated == original or dry_run:
        return
    info = config.stat()
    fd, name = tempfile.mkstemp(prefix=f".{config.name}-", dir=config.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(updated)
            stream.flush()
            os.fsync(stream.fileno())
            if os.geteuid() == 0:
                os.fchown(stream.fileno(), info.st_uid, info.st_gid)
            os.fchmod(stream.fileno(), stat.S_IMODE(info.st_mode))
        os.replace(name, config)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def active_services(services: list[str]) -> list[str]:
    return [name for name in services if subprocess.run(
        ["systemctl", "is-active", "--quiet", name], check=False,
    ).returncode == 0]


def migrate(source: Path, destination: Path, config: Path | None, *, rollback: bool = False,
            dry_run: bool = False) -> None:
    source = source.absolute()
    destination = destination.absolute()
    if source == destination or source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError("model roots must be distinct and cannot overlap")
    if not source.parent.is_dir() or not destination.parent.is_dir():
        raise ValueError("both model root parents must exist")
    if source.parent.stat().st_dev != destination.parent.stat().st_dev:
        raise ValueError("model roots must share a filesystem; copying weights is not supported")
    if rollback:
        if source.is_symlink() and source.resolve() == destination.resolve():
            if not destination.is_dir() or destination.is_symlink():
                raise ValueError("owned model root is not a real directory")
            if not dry_run:
                source.unlink()
                destination.rename(source)
        elif not source.exists() and destination.is_dir() and not destination.is_symlink():
            if not dry_run:
                destination.rename(source)
        elif not source.is_symlink() and source.is_dir() and not destination.exists():
            pass
        else:
            raise ValueError("rollback refused: roots are not in a recognized migrated state")
        config_root(config, source, dry_run)
        return
    if source.is_symlink():
        if source.resolve() != destination.resolve() or not destination.is_dir():
            raise ValueError("legacy model path is a link to a different root")
        config_root(config, destination, dry_run)
        return
    if source.exists() and not source.is_dir():
        raise ValueError("legacy model path is not a directory")
    if destination.exists() and (not destination.is_dir() or destination.is_symlink()):
        raise ValueError("owned model path is not a real directory")
    if source.exists() and destination.exists():
        raise ValueError("both model roots exist; refusing to overwrite either library")
    if not source.exists() and not destination.exists():
        raise ValueError("neither model root exists")
    if not dry_run:
        if source.exists():
            source.rename(destination)
        link = source.parent / f".{source.name}.imago-migrate"
        if link.is_symlink():
            link.unlink()
        if link.exists():
            raise ValueError(f"temporary link path already exists: {link}")
        link.symlink_to(destination, target_is_directory=True)
        os.replace(link, source)
    config_root(config, destination, dry_run)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/data/ComfyUI/models"))
    parser.add_argument("--destination", type=Path, default=Path("/data/imago/models"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--rollback", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--services", default="", help="comma-separated active services to stop and restart")
    args = parser.parse_args()
    active = []
    if args.services and not args.dry_run:
        active = active_services([item for item in args.services.split(",") if item])
        for name in active:
            subprocess.run(["systemctl", "stop", name], check=True)
    try:
        migrate(args.source, args.destination, args.config, rollback=args.rollback, dry_run=args.dry_run)
        print(f"{'would migrate' if args.dry_run else 'migrated'}: {args.source} -> {args.destination}")
    finally:
        for name in reversed(active):
            subprocess.run(["systemctl", "start", name], check=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
