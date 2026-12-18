"""Consistent self-hosted state backups and non-destructive disk warnings."""

from __future__ import annotations

import json
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .state import atomic_write_text

GIB = 1024 ** 3
STATE_FILES = {"recipes.json", "favorites.json", "labels.json", ".krea2pipe-idle-generation.json", ".krea2pipe-theme-progress.json"}
DATABASES = {".krea2pipe-source-queue.sqlite3", ".krea2pipe-submitted-job-queue.sqlite3", ".krea2pipe-idle-job-queue.sqlite3", ".krea2pipe-source.sqlite3", "submitted-jobs.sqlite3"}


def storage_status(paths: Iterable[str | Path], warning_bytes: int = 20 * GIB, critical_bytes: int = 5 * GIB) -> list[dict]:
    result = []
    seen = set()
    for path in paths:
        root = Path(path).expanduser().resolve()
        while not root.exists() and root != root.parent:
            root = root.parent
        stat = shutil.disk_usage(root)
        key = root.stat().st_dev
        if key in seen:
            continue
        seen.add(key)
        result.append({"path": str(root), "total": stat.total, "free": stat.free, "used": stat.used,
                       "level": "critical" if stat.free <= critical_bytes else "warning" if stat.free <= warning_bytes else "ok"})
    return result


def _copy_database(source: Path, target: Path) -> None:
    source_db = sqlite3.connect(f"file:{source}?mode=ro", uri=True, timeout=30)
    target_db = sqlite3.connect(target, timeout=30)
    try:
        source_db.backup(target_db)
    finally:
        target_db.close()
        source_db.close()


def create_backup(config: str | Path, state: str | Path, roots: dict[str, str | Path], destination: str | Path) -> dict:
    from .http_api import ImageCatalog
    from .favorites import FavoriteStore

    config, state, destination = Path(config).expanduser().resolve(), Path(state).expanduser().resolve(), Path(destination).expanduser().resolve()
    if not config.is_file():
        raise ValueError("configuration does not exist")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("backup destination must be empty")
    if destination == state or destination.is_relative_to(state) or destination == config.parent or any(destination.is_relative_to(Path(root).expanduser().resolve()) for root in roots.values()):
        raise ValueError("backup destination must be separate from configuration, state and output roots")
    destination.mkdir(parents=True, exist_ok=True)
    state_backup = destination / "state"
    state_backup.mkdir()
    shutil.copy2(config, destination / "config.toml")
    copied = []
    if state.exists():
        for entry in sorted(state.iterdir()):
            if entry.name in STATE_FILES and entry.is_file():
                shutil.copy2(entry, state_backup / entry.name)
                copied.append(entry.name)
            elif entry.name in DATABASES and entry.is_file():
                _copy_database(entry, state_backup / entry.name)
                copied.append(entry.name)
    favorites = FavoriteStore(state).ids()
    selected = set(favorites)
    images = []
    for origin, value in roots.items():
        root = Path(value).expanduser().resolve()
        if not root.exists():
            continue
        for file in root.rglob("*"):
            if not file.is_file() or file.is_symlink() or file.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                continue
            relative = file.relative_to(root)
            if any(part.startswith(".") for part in relative.parts):
                continue
            image_id = ImageCatalog._image_id(relative.as_posix(), origin)
            if image_id not in selected:
                continue
            target = destination / "images" / origin / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, target)
            images.append({"id": image_id, "origin": origin, "path": relative.as_posix()})
            selected.remove(image_id)
    manifest = {"schema": 1, "created_at": datetime.now(timezone.utc).isoformat(), "config": str(config), "state": str(state), "roots": {key:str(Path(value).expanduser().resolve()) for key,value in roots.items()}, "files": copied, "images": images, "missing_favorites": sorted(selected)}
    atomic_write_text(destination / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def restore_backup(source: str | Path, config: str | Path, state: str | Path, roots: dict[str, str | Path]) -> dict:
    source, config, state = Path(source).expanduser().resolve(), Path(config).expanduser().resolve(), Path(state).expanduser().resolve()
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != 1 or not isinstance(manifest.get("files"), list):
        raise ValueError("unsupported backup manifest")
    for name in manifest["files"]:
        if name not in STATE_FILES | DATABASES or not (source / "state" / name).is_file():
            raise ValueError("backup state is missing or unsupported")
    if not (source / "config.toml").is_file():
        raise ValueError("backup configuration is missing")
    state.mkdir(parents=True, exist_ok=True)
    for name in manifest["files"]:
        if name not in STATE_FILES | DATABASES:
            raise ValueError("backup contains an unsupported state file")
        target = state / name
        temporary = target.with_name(target.name + ".restore")
        shutil.copy2(source / "state" / name, temporary)
        if name in DATABASES:
            for suffix in ("-wal", "-shm", "-journal"):
                Path(f"{target}{suffix}").unlink(missing_ok=True)
        temporary.replace(target)
    config.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / "config.toml", config)
    for image in manifest.get("images", []):
        origin, relative = image["origin"], Path(image["path"])
        if origin not in roots or relative.is_absolute() or ".." in relative.parts:
            raise ValueError("backup contains an invalid image path")
        root = Path(roots[origin]).expanduser().resolve()
        target = root / relative
        if target.is_symlink() or not target.resolve().is_relative_to(root):
            raise ValueError("backup image escapes its configured root")
        if target.exists() and target.read_bytes() != (source / "images" / origin / relative).read_bytes():
            raise ValueError(f"refusing to replace different existing output: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / "images" / origin / relative, target)
    return manifest
