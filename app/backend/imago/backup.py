"""Consistent self-hosted state backups and non-destructive disk warnings."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sqlite3
import stat
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .batch import SOURCE_QUEUE_DATABASE_NAME, THEME_PROGRESS_NAME
from .db.schema import CONTROL_PLANE_DB_NAME
from .identity_references import REFERENCE_DIRECTORY, REFERENCE_ID_PATTERN, reference_id
from .jobs import IDLE_JOB_QUEUE_DATABASE_NAME, SUBMITTED_JOB_QUEUE_DATABASE_NAME
from .state import atomic_write_text, fsync_directory, open_sqlite
from .storage.base import validate_blob_key
from .recipes import RecipeStore
from .render_loops import IDLE_STATE_FILE
from .workflow_templates import WorkflowTemplateStore

logger = logging.getLogger(__name__)

GIB = 1024 ** 3
#: Every JSON state file a store keeps in the state directory, and the
#: databases. Backups copy them, and the service installer snapshots them for
#: its rollback, reading these two sets through the release it installs. Each
#: is named by the store that owns it.
STATE_FILES = {
    RecipeStore.FILENAME,
    IDLE_STATE_FILE,
    THEME_PROGRESS_NAME,
    WorkflowTemplateStore.FILENAME,
}
DATABASES = {
    CONTROL_PLANE_DB_NAME,
    SOURCE_QUEUE_DATABASE_NAME,
    SUBMITTED_JOB_QUEUE_DATABASE_NAME,
    IDLE_JOB_QUEUE_DATABASE_NAME,
}
_TEMPLATE_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_TEMPLATE_PREVIEW_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}\.(?:webp|png|jpe?g)$")


def _private_directory(path: Path, root: Path) -> None:
    relative = path.relative_to(root)
    current = root
    current.mkdir(mode=0o700, parents=True, exist_ok=True)
    current.chmod(0o700)
    for part in relative.parts:
        current /= part
        current.mkdir(mode=0o700, exist_ok=True)
        current.chmod(0o700)


def _copy_private(source: Path, target: Path, root: Path) -> None:
    _private_directory(target.parent, root)
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as output, source.open("rb") as original:
        shutil.copyfileobj(original, output)
        output.flush()
        os.fsync(output.fileno())
    target.chmod(0o600)


def _reference_files(state: Path) -> list[Path]:
    directory = state / REFERENCE_DIRECTORY
    if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
        raise ValueError(f"reference directory must be a real directory: {directory}")
    if not directory.exists():
        return []
    result = []
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() != ".png" or not REFERENCE_ID_PATTERN.fullmatch(path.stem):
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"reference must be a regular file: {path}")
        result.append(path)
    return result


def _template_previews(state: Path) -> list[str]:
    """Every workflow-template preview file, as ``<template id>/<file>``."""
    directory = state / WorkflowTemplateStore.PREVIEW_DIRECTORY
    if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
        raise ValueError(f"template preview directory must be a real directory: {directory}")
    if not directory.exists():
        return []
    result = []
    for template in sorted(directory.iterdir()):
        if not _TEMPLATE_ID_PATTERN.fullmatch(template.name) or template.is_symlink() or not template.is_dir():
            continue
        for path in sorted(template.iterdir()):
            if not _TEMPLATE_PREVIEW_PATTERN.fullmatch(path.name):
                continue
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"template preview must be a regular file: {path}")
            result.append(f"{template.name}/{path.name}")
    return result


def _valid_template_preview(value: object) -> bool:
    if not isinstance(value, str):
        return False
    template, separator, name = value.partition("/")
    return bool(separator) and bool(_TEMPLATE_ID_PATTERN.fullmatch(template)) and bool(
        _TEMPLATE_PREVIEW_PATTERN.fullmatch(name)
    )


def _regular_file(path: Path) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"backup path must be a regular file: {path}")


@dataclass
class _RestoreOperation:
    target: Path
    staged: Path | None
    original: Path | None


def _temporary(target: Path) -> Path:
    fd, name = tempfile.mkstemp(prefix=f".{target.name}.restore-", dir=target.parent)
    os.close(fd)
    return Path(name)


def _restore_parent(path: Path) -> None:
    missing = []
    current = path
    while not current.exists():
        missing.append(current)
        current = current.parent
    for directory in reversed(missing):
        directory.mkdir(mode=0o750)
        if os.geteuid() == 0:
            metadata = current.stat()
            os.chown(directory, metadata.st_uid, metadata.st_gid)
        current = directory


def _stage_restore(source: Path | None, target: Path) -> _RestoreOperation:
    if target.is_symlink():
        raise ValueError(f"restore target must not be a symlink: {target}")
    if target.exists() and not target.is_file():
        raise ValueError(f"restore target must be a regular file: {target}")
    _restore_parent(target.parent)
    staged = _temporary(target) if source is not None else None
    original = _temporary(target) if target.exists() else None
    try:
        if original is not None:
            shutil.copy2(target, original)
        if staged is not None:
            assert source is not None
            with source.open("rb") as incoming, staged.open("wb") as outgoing:
                shutil.copyfileobj(incoming, outgoing)
                outgoing.flush()
                os.fsync(outgoing.fileno())
            metadata = target.stat() if target.exists() else target.parent.stat()
            os.chmod(staged, stat.S_IMODE(metadata.st_mode) if target.exists() else 0o640)
            if os.geteuid() == 0:
                os.chown(staged, metadata.st_uid, metadata.st_gid)
    except BaseException:
        for path in (staged, original):
            if path is not None:
                path.unlink(missing_ok=True)
        raise
    return _RestoreOperation(target, staged, original)


def _restore_operations(operations: list[_RestoreOperation]) -> None:
    applied = []
    try:
        for operation in operations:
            if operation.staged is None:
                operation.target.unlink(missing_ok=True)
            else:
                os.replace(operation.staged, operation.target)
            applied.append(operation)
        for parent in {operation.target.parent for operation in operations}:
            fsync_directory(parent)
    except BaseException as exc:
        failures = []
        for operation in reversed(applied):
            try:
                if operation.original is not None:
                    os.replace(operation.original, operation.target)
                else:
                    operation.target.unlink(missing_ok=True)
            except OSError as rollback_error:
                failures.append(str(rollback_error))
        if failures:
            raise RuntimeError(f"restore failed ({exc}); rollback failed: {'; '.join(failures)}") from exc
        raise
    finally:
        for operation in operations:
            for path in (operation.staged, operation.original):
                if path is not None:
                    path.unlink(missing_ok=True)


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
    target.touch(mode=0o600, exist_ok=False)
    source_db = open_sqlite(source, read_only=True)
    target_db = sqlite3.connect(target, timeout=30)
    try:
        source_db.backup(target_db)
    finally:
        target_db.close()
        source_db.close()


def create_backup(config: str | Path, state: str | Path, media: str | Path, destination: str | Path) -> dict:

    raw_destination = Path(destination).expanduser()
    if raw_destination.is_symlink():
        raise ValueError(f"backup destination must not be a symlink: {raw_destination}")
    config, state, destination = Path(config).expanduser().resolve(), Path(state).expanduser().resolve(), raw_destination.resolve()
    if not config.is_file():
        raise ValueError("configuration does not exist")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("backup destination must be empty")
    media = Path(media).expanduser().resolve()
    if destination == state or destination.is_relative_to(state) or destination == config.parent or destination.is_relative_to(media):
        raise ValueError("backup destination must be separate from configuration, state and media")
    _private_directory(destination, destination)
    state_backup = destination / "state"
    _private_directory(state_backup, destination)
    _copy_private(config, destination / "config.toml", destination)
    copied = []
    if state.exists():
        for entry in sorted(state.iterdir()):
            if entry.name in STATE_FILES and entry.is_file():
                if entry.is_symlink():
                    raise ValueError(f"backup state must not be a symlink: {entry}")
                _copy_private(entry, state_backup / entry.name, destination)
                copied.append(entry.name)
            elif entry.name in DATABASES and entry.is_file():
                if entry.is_symlink():
                    raise ValueError(f"backup database must not be a symlink: {entry}")
                _copy_database(entry, state_backup / entry.name)
                copied.append(entry.name)
    references = _reference_files(state)
    for reference in references:
        _copy_private(reference, state_backup / REFERENCE_DIRECTORY / reference.name, destination)
    previews = _template_previews(state)
    for preview in previews:
        _copy_private(
            state / WorkflowTemplateStore.PREVIEW_DIRECTORY / preview,
            state_backup / WorkflowTemplateStore.PREVIEW_DIRECTORY / preview,
            destination,
        )
    images, missing = _favorite_images(media, destination)
    manifest = {"schema": 2, "created_at": datetime.now(timezone.utc).isoformat(), "config": str(config), "state": str(state), "media": str(media), "files": copied, "references": [path.stem for path in references], "template_previews": previews, "images": images, "missing_favorites": missing}
    atomic_write_text(destination / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def _favorite_images(media: Path, destination: Path) -> tuple[list[dict], list[str]]:
    """Copy the favourited images out of the store into ``destination/images``
    under their store keys (one lookup per favourite, not a walk of the
    library). Returns the copied images and the favourites no longer stored."""
    from .image_catalog import ImageCatalog, ImageNotFoundError

    catalog = ImageCatalog.on_disk(media, destination / ".catalog-state")
    images: list[dict] = []
    try:
        favorites = sorted(catalog.favorites.ids())
        records, missing = catalog.get_many(favorites)
        for record in records:
            try:
                data = catalog.read_image_bytes(record)
            except ImageNotFoundError:
                missing.append(record.image_id)
                continue
            _write_private(data, destination / "images" / record.key, destination)
            images.append({"id": record.image_id, "key": record.key})
    finally:
        catalog.close()
    return images, sorted(missing)


def _write_private(data: bytes, target: Path, root: Path) -> None:
    _private_directory(target.parent, root)
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as output:
        output.write(data)
        output.flush()
        os.fsync(output.fileno())


def restore_backup(source: str | Path, config: str | Path, state: str | Path, media: str | Path) -> dict:
    raw_config, raw_state = Path(config).expanduser(), Path(state).expanduser()
    if raw_config.is_symlink() or raw_state.is_symlink():
        raise ValueError("restore configuration and state must not be symlinks")
    source, config, state = Path(source).expanduser().resolve(), raw_config.resolve(), raw_state.resolve()
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != 2 or not isinstance(manifest.get("files"), list):
        raise ValueError("unsupported backup manifest")
    if any(not isinstance(name, str) for name in manifest["files"]) or len(set(manifest["files"])) != len(manifest["files"]):
        raise ValueError("backup contains duplicate state files")
    for name in manifest["files"]:
        if not isinstance(name, str) or name not in STATE_FILES | DATABASES:
            raise ValueError("backup state is missing or unsupported")
        _regular_file(source / "state" / name)
    _regular_file(source / "config.toml")
    if config.is_symlink():
        raise ValueError(f"restore target must not be a symlink: {config}")
    if state.is_symlink() or (state.exists() and not state.is_dir()):
        raise ValueError(f"restore state must be a real directory: {state}")
    references = manifest.get("references", [])
    if not isinstance(references, list) or any(not isinstance(value, str) or not REFERENCE_ID_PATTERN.fullmatch(value) for value in references):
        raise ValueError("backup contains invalid reference IDs")
    if len(set(references)) != len(references):
        raise ValueError("backup contains duplicate reference IDs")
    previews = manifest.get("template_previews", [])
    if not isinstance(previews, list) or not all(_valid_template_preview(value) for value in previews):
        raise ValueError("backup contains invalid template previews")
    if len(set(previews)) != len(previews):
        raise ValueError("backup contains duplicate template previews")
    images = manifest.get("images", [])
    if not isinstance(images, list):
        raise ValueError("backup contains invalid images")
    operations = []
    for name in manifest["files"]:
        target = state / name
        if name in DATABASES:
            for suffix in ("-wal", "-shm", "-journal"):
                sidecar = Path(f"{target}{suffix}")
                if sidecar.exists() or sidecar.is_symlink():
                    if sidecar.is_symlink() or not sidecar.is_file():
                        raise ValueError(f"restore sidecar must be a regular file: {sidecar}")
                    operations.append((None, sidecar))
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError(f"restore target must be a regular file: {target}")
        operations.append((source / "state" / name, target))
    operations.append((source / "config.toml", config))
    for reference in references:
        original = source / "state" / REFERENCE_DIRECTORY / f"{reference}.png"
        _regular_file(original)
        if reference_id(original.read_bytes()) != reference:
            raise ValueError(f"backup reference hash does not match: {reference}")
        target = state / REFERENCE_DIRECTORY / f"{reference}.png"
        if (state / REFERENCE_DIRECTORY).is_symlink():
            raise ValueError(f"restore reference directory must not be a symlink: {state / REFERENCE_DIRECTORY}")
        if target.is_symlink():
            raise ValueError(f"restore target must not be a symlink: {target}")
        if target.exists():
            _regular_file(target)
            if target.read_bytes() != original.read_bytes():
                raise ValueError(f"refusing to replace different existing reference: {target}")
            continue
        operations.append((original, target))
    preview_root = state / WorkflowTemplateStore.PREVIEW_DIRECTORY
    if previews and preview_root.is_symlink():
        raise ValueError(f"restore template preview directory must not be a symlink: {preview_root}")
    for preview in previews:
        original = source / "state" / WorkflowTemplateStore.PREVIEW_DIRECTORY / preview
        _regular_file(original)
        target = preview_root / preview
        if target.parent.is_symlink() or target.is_symlink():
            raise ValueError(f"restore target must not be a symlink: {target}")
        if target.exists():
            _regular_file(target)
            if target.read_bytes() != original.read_bytes():
                raise ValueError(f"refusing to replace different existing template preview: {target}")
            continue
        operations.append((original, target))
    media = Path(media).expanduser().resolve()
    for image in images:
        if not isinstance(image, dict) or not isinstance(image.get("key"), str):
            raise ValueError("backup contains an invalid image entry")
        try:
            key = validate_blob_key(image["key"])
        except ValueError as exc:
            raise ValueError("backup contains an invalid image path") from exc
        if any(part.startswith(".") for part in key.split("/")):
            raise ValueError("backup contains an invalid image path")
        target = media / key
        if target.is_symlink() or not target.resolve().is_relative_to(media):
            raise ValueError("backup image escapes media-dir")
        original = source / "images" / key
        _regular_file(original)
        if target.exists():
            _regular_file(target)
            if target.read_bytes() != original.read_bytes():
                raise ValueError(f"refusing to replace different existing output: {target}")
            continue
        operations.append((original, target))
    if SOURCE_QUEUE_DATABASE_NAME in manifest["files"]:
        logger.warning(
            "restoring the source index from the backup taken at %s: prompts completed "
            "since then will render again",
            manifest.get("created_at", "an unknown time"),
        )
    staged = []
    try:
        for original, target in operations:
            staged.append(_stage_restore(original, target))
        _restore_operations(staged)
    finally:
        for operation in staged:
            for path in (operation.staged, operation.original):
                if path is not None:
                    path.unlink(missing_ok=True)
    _mark_restored_favorites(images, media, state)
    return manifest


def _mark_restored_favorites(images: list[dict], media: Path, state: Path) -> None:
    """The backed-up images were favourites: mark them again in the store."""
    if not images:
        return
    from .image_catalog import ImageCatalog

    catalog = ImageCatalog.on_disk(media, state)
    try:
        for image in images:
            record = catalog.resolve_key(image["key"])
            catalog.favorites.add(record.image_id, area=record.area)
    finally:
        catalog.close()
