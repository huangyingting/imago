#!/usr/bin/env python3
"""One-time migration from Krea2Pipe to Imago; not imported by the runtime."""

from __future__ import annotations

import argparse
import json
import hashlib
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import tomllib
import zlib
from pathlib import Path


STATE_NAMES = {
    ".krea2pipe-source-queue.sqlite3": ".imago-source-queue.sqlite3",
    ".krea2pipe-source.sqlite3": ".imago-source-queue.sqlite3",
    ".krea2pipe-submitted-job-queue.sqlite3": ".imago-submitted-job-queue.sqlite3",
    "submitted-jobs.sqlite3": ".imago-submitted-job-queue.sqlite3",
    ".krea2pipe-idle-job-queue.sqlite3": ".imago-idle-job-queue.sqlite3",
    ".krea2pipe-idle-generation.json": ".imago-idle-generation.json",
    ".krea2pipe-theme-progress.json": ".imago-theme-progress.json",
    ".krea2pipe-gallery-index.sqlite3": ".imago-gallery-index.sqlite3",
    ".krea2pipe.lock": ".imago.lock",
}

LEGACY_SERVICE = "krea2pipe.service"
TRAINING_SERVICE = "lora-training.service"
QUEUE_TIMER = "krea2-queue-stop.timer"
SYSTEMD_DIRECTORY = Path("/etc/systemd/system")
LEGACY_SERVICE_DRIVER = Path("/usr/local/libexec/krea2pipe-service")
JOB_DATABASES = (".imago-submitted-job-queue.sqlite3", ".imago-idle-job-queue.sqlite3")
JOB_JSON_COLUMNS = {
    "submitted_jobs": ("job_id", ("request_json", "result_json")),
    "comparison_runs": ("run_id", ("run_json",)),
    "comparison_reviews": ("run_id", ("review_json",)),
}


def move(source: Path, target: Path, dry: bool) -> None:
    if source == target or not source.exists():
        return
    if target.exists():
        if source.is_file() and target.is_file() and source.read_bytes() == target.read_bytes():
            if not dry:
                source.unlink()
            return
        raise ValueError(f"migration conflict: both {source} and {target} exist")
    if not dry:
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)


def replace(path: Path, content: bytes, dry: bool) -> None:
    if dry:
        return
    stat = path.stat()
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, stat.st_mode & 0o777)
        os.chown(temporary, stat.st_uid, stat.st_gid)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def manifest(raw: str) -> str | None:
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("schema") != "krea2pipe.generation":
        return None
    data["schema"] = "imago.generation"
    software = data.get("software")
    if isinstance(software, dict) and "krea2pipe" in software:
        software["imago"] = software.pop("krea2pipe")
    base = data.get("base")
    identity = base.get("identity") if isinstance(base, dict) else None
    if isinstance(identity, dict) and identity.get("system_prompt_source") == "krea2pipe":
        identity["system_prompt_source"] = "imago"
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def png(data: bytes) -> bytes | None:
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return None
    result = bytearray(data[:8])
    offset, changed = 8, False
    while offset + 12 <= len(data):
        length = struct.unpack_from(">I", data, offset)[0]
        kind = data[offset + 4:offset + 8]
        body = data[offset + 8:offset + 8 + length]
        if kind in {b"iTXt", b"tEXt", b"zTXt"} and body.startswith(b"krea2pipe\0"):
            prefix, rest = body.split(b"\0", 1)
            if kind == b"iTXt":
                flag, method = rest[:2]
                language, translated, value = rest[2:].split(b"\0", 2)
                text = zlib.decompress(value).decode() if flag else value.decode()
                converted = manifest(text)
                if converted is not None:
                    encoded = zlib.compress(converted.encode()) if flag else converted.encode()
                    body = b"imago\0" + bytes((flag, method)) + language + b"\0" + translated + b"\0" + encoded
                    changed = True
            elif kind == b"tEXt":
                converted = manifest(rest.decode())
                if converted is not None:
                    body = b"imago\0" + converted.encode()
                    changed = True
            else:
                converted = manifest(zlib.decompress(rest[1:]).decode())
                if converted is not None:
                    body = b"imago\0" + rest[:1] + zlib.compress(converted.encode())
                    changed = True
        result.extend(struct.pack(">I", len(body)))
        result.extend(kind)
        result.extend(body)
        result.extend(struct.pack(">I", zlib.crc32(kind + body) & 0xffffffff))
        offset += length + 12
        if kind == b"IEND":
            break
    return bytes(result) if changed else None


def exif(path: Path, dry: bool) -> bool:
    import piexif
    data = path.read_bytes()
    if data.startswith(b"RIFF"):
        if data[8:12] != b"WEBP":
            return False
        offset = 12
        while offset + 8 <= len(data):
            kind = data[offset:offset + 4]
            length = struct.unpack_from("<I", data, offset + 4)[0]
            body = data[offset + 8:offset + 8 + length]
            if kind == b"EXIF":
                parsed = piexif.load(body if body.startswith(b"Exif\0\0") else b"Exif\0\0" + body)
                raw = parsed.get("0th", {}).get(piexif.ImageIFD.ImageDescription)
                if not isinstance(raw, bytes):
                    return False
                converted = manifest(raw.rstrip(b"\0").decode())
                if converted is None:
                    return False
                parsed["0th"][piexif.ImageIFD.ImageDescription] = converted.encode()
                encoded = piexif.dump(parsed)
                if not body.startswith(b"Exif\0\0"):
                    encoded = encoded[6:]
                padded = encoded + (b"\0" if len(encoded) % 2 else b"")
                result = data[:offset + 4] + struct.pack("<I", len(encoded)) + padded + data[offset + 8 + length + (length % 2):]
                result = result[:4] + struct.pack("<I", len(result) - 8) + result[8:]
                replace(path, result, dry)
                return True
            offset += 8 + length + (length % 2)
        return False
    parsed = piexif.load(str(path))
    raw = parsed.get("0th", {}).get(piexif.ImageIFD.ImageDescription)
    if not isinstance(raw, bytes):
        return False
    converted = manifest(raw.rstrip(b"\0").decode())
    if converted is None:
        return False
    parsed["0th"][piexif.ImageIFD.ImageDescription] = converted.encode()
    if not dry:
        fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        os.close(fd)
        try:
            shutil.copy2(path, temporary)
            piexif.insert(piexif.dump(parsed), temporary)
            stat = path.stat()
            os.chmod(temporary, stat.st_mode & 0o777)
            os.chown(temporary, stat.st_uid, stat.st_gid)
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
    return True


def source_identity(patterns: list[str]) -> bytes:
    return hashlib.blake2b(json.dumps({"sources": patterns}, sort_keys=True, ensure_ascii=False).encode(), digest_size=16).digest()


def relocate_path(value: str, mappings: list[tuple[Path, Path]]) -> str:
    for old, new in mappings:
        if value == str(old) or value.startswith(str(old) + "/"):
            return str(new) + value[len(str(old)):]
    return value


def relocate_json(value: object, mappings: list[tuple[Path, Path]], key: str = "") -> object:
    if isinstance(value, str):
        if key in {"path", "paths", "file", "files", "image", "images", "source", "target", "reference", "references", "output", "outputs"} or key.endswith(("_dir", "_root", "_path", "_file", "_image")):
            return relocate_path(value, mappings)
        return value
    if isinstance(value, list):
        return [relocate_json(item, mappings, key) for item in value]
    if isinstance(value, dict):
        return {name: relocate_json(item, mappings, name) for name, item in value.items()}
    return value


def rewrite_config_text(text: str, mappings: list[tuple[Path, Path]]) -> str:
    for old, new in mappings:
        text = re.sub(re.escape(str(old)) + r"(?=$|[^A-Za-z0-9_.-])", lambda _: str(new), text)
    return text.replace("krea2pipe", "imago").replace("Krea2Pipe", "Imago")


def remap_source_pattern(value: str, mappings: list[tuple[Path, Path]]) -> str:
    excluded = value.startswith("!")
    path = value[1:] if excluded else value
    return ("!" if excluded else "") + relocate_path(path, mappings)


def source_tables(db: sqlite3.Connection) -> tuple[str, str]:
    names = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "source_files" not in names:
        raise ValueError("source queue schema is unsupported: source_files is missing")
    prompts = "source_prompts" if "source_prompts" in names else "queue_prompts" if "queue_prompts" in names else ""
    completions = "source_prompt_completions" if "source_prompt_completions" in names else "completed_prompts" if "completed_prompts" in names else ""
    if not prompts or not completions:
        raise ValueError("source queue schema is unsupported: prompt or completion table is missing")
    return prompts, completions


def migrate_job_queues(state: Path, mappings: list[tuple[Path, Path]], dry: bool) -> dict[str, int]:
    counts = {}
    for name in JOB_DATABASES:
        database = state / name
        if not database.exists():
            database = next((state / old for old, new in STATE_NAMES.items() if new == name and (state / old).exists()), database)
        if not database.exists():
            continue
        db = sqlite3.connect(f"file:{database}?mode=ro" if dry else database, uri=dry, timeout=30)
        try:
            if not dry:
                db.execute("BEGIN IMMEDIATE")
            for table, (identifier, columns) in JOB_JSON_COLUMNS.items():
                if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                    continue
                for row in db.execute(f"SELECT {identifier}, {', '.join(columns)} FROM {table}"):
                    changed = []
                    for content in row[1:]:
                        if content is None:
                            changed.append(None)
                            continue
                        parsed = json.loads(content)
                        relocated = relocate_json(parsed, mappings)
                        changed.append(json.dumps(relocated, ensure_ascii=False) if relocated != parsed else content)
                    if tuple(changed) != row[1:]:
                        counts[f"{name}:{table}"] = counts.get(f"{name}:{table}", 0) + 1
                        if not dry:
                            assignment = ", ".join(f"{column}=?" for column in columns)
                            db.execute(f"UPDATE {table} SET {assignment} WHERE {identifier}=?", (*changed, row[0]))
            if not dry:
                db.commit()
        except BaseException:
            if not dry:
                db.rollback()
            raise
        finally:
            db.close()
    return counts


def migrate_source_queue(state: Path, source: Path, target: Path, config: Path, dry: bool, historical: list[str] | None = None, report: bool = True) -> None:
    database = state / ".imago-source-queue.sqlite3"
    if not database.exists():
        database = next((state / old for old, new in STATE_NAMES.items() if new == database.name and (state / old).exists()), database)
    if not database.exists():
        return
    patterns = []
    if config.exists():
        with config.open("rb") as handle:
            patterns = tomllib.load(handle).get("sources", [])
    variants = [str(source / "prompts"), str(source / "prompts" / "**" / "*.txt")]
    new_variants = [str(target / "prompts"), str(target / "prompts" / "**" / "*.txt")]
    if isinstance(patterns, list) and patterns:
        variants.append(tuple(remap_source_pattern(str(value), [(target, source)]) for value in patterns))
        new_variants.append(tuple(remap_source_pattern(str(value), [(source, target)]) for value in patterns))
    for value in historical or []:
        variants.append(value)
        new_variants.append(remap_source_pattern(value, [(source, target)]))
    if historical and len(historical) > 1:
        variants.append(tuple(historical))
        new_variants.append(tuple(remap_source_pattern(value, [(source, target)]) for value in historical))
    mappings = {}
    for old, new in zip(variants, new_variants):
        old = [old] if isinstance(old, str) else list(old)
        new = [new] if isinstance(new, str) else list(new)
        mappings[source_identity(old)] = source_identity(new)
    db = sqlite3.connect(f"file:{database}?mode=ro" if dry else database, uri=dry, timeout=30)
    try:
        with db:
            prompts, _ = source_tables(db)
            existing = {row[0] for row in db.execute("SELECT DISTINCT source_id FROM source_files")}
            for old, new in mappings.items():
                if old not in existing or old == new:
                    continue
                if new in existing:
                    raise ValueError("both source queue identities exist; refusing to overwrite either history")
                if dry and report:
                    print(f"source queue identity: {old.hex()} -> {new.hex()}")
                if dry:
                    continue
                db.execute("UPDATE source_files SET source_id=? WHERE source_id=?", (new, old))
                db.execute(f"UPDATE {prompts} SET source_id=? WHERE source_id=?", (new, old))
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='source_prompt_retries'").fetchone():
                    db.execute("UPDATE source_prompt_retries SET source_id=? WHERE source_id=?", (new, old))
            for old_path, file_id in db.execute("SELECT path,file_id FROM source_files").fetchall():
                if old_path.startswith(str(source) + "/"):
                    if dry:
                        continue
                    db.execute("UPDATE source_files SET path=? WHERE file_id=?", (str(target) + old_path[len(str(source)):], file_id))
            if dry and report:
                old_paths = db.execute("SELECT COUNT(*) FROM source_files WHERE substr(path,1,?)=?", (len(str(source)) + 1, str(source) + "/")).fetchone()[0]
                if old_paths:
                    print(f"source queue paths: {old_paths}")
    finally:
        db.close()


def service_present(name: str) -> bool:
    unit = SYSTEMD_DIRECTORY / name
    exists = unit.exists() or unit.is_symlink()
    if exists:
        return True
    status = subprocess.run(["systemctl", "is-active", "--quiet", name], check=False)
    if status.returncode == 0:
        return True
    if status.returncode not in (3, 4):
        status.check_returncode()
    return False


def stop_service(name: str, dry: bool) -> bool:
    unit = SYSTEMD_DIRECTORY / name
    exists = unit.exists() or unit.is_symlink()
    if exists:
        if dry:
            print(f"service: stop and disable {name}")
            return True
        subprocess.run(["systemctl", "disable", "--now", name], check=True)
        return True
    if service_present(name):
        if dry:
            print(f"service: stop {name}")
        else:
            subprocess.run(["systemctl", "stop", name], check=True)
        return True
    return False


def remove_service(name: str, dry: bool, was_present: bool, driver: Path | None = None) -> None:
    unit = SYSTEMD_DIRECTORY / name
    paths = (unit, driver) if driver is not None else (unit,)
    existing = [path for path in paths if path.exists() or path.is_symlink()]
    if not existing and not was_present:
        return
    if dry:
        for path in existing:
            print(f"service: remove {path}")
        if existing or was_present:
            print("service: reload systemd")
        return
    for path in existing:
        path.unlink()
    subprocess.run(["systemctl", "daemon-reload"], check=True)


def install_training_service(config: Path, python: Path, start: bool, dry: bool) -> None:
    script = Path(__file__).resolve().parents[1] / "training" / "queue_service.py"
    command = [str(python), str(script), "install", "--config", str(config), "--python", str(python)]
    if start:
        command.append("--start")
    if dry:
        print(f"training service: {' '.join(command)}")
    else:
        subprocess.run(command, check=True)


def path_mappings(args, source: Path, target: Path) -> list[tuple[Path, Path]]:
    return sorted([
        (source, target),
        (args.training_source.resolve(), args.training_target.resolve()),
        (args.checkout_source.resolve(), args.checkout_target.resolve()),
        (args.queue_state_source.resolve(), args.queue_state_target.resolve()),
    ], key=lambda item: len(str(item[0])), reverse=True)


def config_path(root: Path) -> Path | None:
    for name in ("imago.toml", "krea2pipe.toml"):
        path = root / name
        if path.exists():
            if path.is_symlink():
                raise ValueError(f"configuration must be a regular file: {path}")
            return path
    return None


def preflight(args, source: Path, target: Path, mappings: list[tuple[Path, Path]]) -> None:
    if source == target:
        raise ValueError("source and target must differ")
    if source.exists() and target.exists():
        raise ValueError(f"both {source} and {target} exist; refusing to merge")
    if not source.exists() and not target.exists():
        raise ValueError(f"neither {source} nor {target} exists")
    for old, new in mappings:
        if old == source:
            continue
        if old.exists() and new.exists():
            raise ValueError(f"both {old} and {new} exist")
    root = source if source.exists() else target
    state = root / "state"
    for old, new in STATE_NAMES.items():
        old_path, new_path = state / old, state / new
        if old_path.exists() and new_path.exists() and old_path != new_path:
            if old_path.is_file() and new_path.is_file() and old_path.read_bytes() == new_path.read_bytes():
                continue
            raise ValueError(f"migration conflict: both {old_path} and {new_path} exist")
    old_config, new_config = root / "krea2pipe.toml", root / "imago.toml"
    if old_config.is_symlink() or new_config.is_symlink():
        raise ValueError("configuration must be a regular file")
    if old_config.exists() and new_config.exists():
        old_text = rewrite_config_text(old_config.read_text(encoding="utf-8"), mappings)
        new_text = rewrite_config_text(new_config.read_text(encoding="utf-8"), mappings)
        if old_text != new_text:
            raise ValueError(f"migration conflict: both {old_config} and {new_config} contain different configuration")
    if args.start_training_service and args.training_config is None:
        raise ValueError("--start-training-service requires --training-config")
    if args.skip_service and args.training_config is not None:
        raise ValueError("--training-config cannot be combined with --skip-service")
    if args.training_config is not None:
        path = args.training_config.resolve()
        old_path = Path(relocate_path(str(path), [(args.training_target.resolve(), args.training_source.resolve())]))
        if not path.is_file() and not old_path.is_file():
            raise ValueError(f"training configuration does not exist: {path}")
    if not args.dry_run and state.exists():
        config = config_path(root)
        migrate_job_queues(state, mappings, True)
        migrate_source_queue(state, source, target, config or target / "imago.toml", True, args.source_patterns, report=False)


def preview(args, source: Path, target: Path, mappings: list[tuple[Path, Path]]) -> None:
    root = source if source.exists() else target
    print(f"data: {source} -> {target}")
    for old, new in mappings:
        if old == source:
            continue
        print(f"path: {old} -> {new}{' (present)' if old.exists() or new.exists() else ''}")
    config = config_path(root)
    if config is not None:
        original = config.read_text(encoding="utf-8")
        changed = rewrite_config_text(original, mappings)
        if changed != original or config.name == "krea2pipe.toml":
            print(f"configuration: {config} -> {target / 'imago.toml'}")
    state = root / "state"
    if state.exists():
        for old, new in STATE_NAMES.items():
            if (state / old).exists():
                print(f"state: {old} -> {new}")
        for name, count in migrate_job_queues(state, mappings, True).items():
            print(f"job queue paths: {name}: {count}")
        migrate_source_queue(state, source, target, config or target / "imago.toml", True, args.source_patterns)
    if not args.skip_images:
        for directory in (root / "media" / "source", root / "media" / "jobs", root / "media" / "idle"):
            if directory.exists():
                count = sum(1 for path in directory.rglob("*") if path.is_file() and not path.is_symlink() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
                print(f"images: {directory}: {count}")
    if args.training_config is not None:
        install_training_service(args.training_config, args.training_python, args.start_training_service, True)


def migrate(args) -> None:
    source, target = args.source.resolve(), args.target.resolve()
    mappings = path_mappings(args, source, target)
    preflight(args, source, target, mappings)
    services = {}
    if not args.skip_service:
        for name in (LEGACY_SERVICE, TRAINING_SERVICE, QUEUE_TIMER):
            services[name] = stop_service(name, args.dry_run)
    if args.dry_run:
        preview(args, source, target, mappings)
        if not args.skip_service:
            for name, present in services.items():
                remove_service(name, True, present, LEGACY_SERVICE_DRIVER if name == LEGACY_SERVICE else None)
        return
    raid_old, raid_new = Path("/dev/md/krea2-data"), Path("/dev/md/imago-data")
    if source == Path("/data/krea2") and raid_old.exists() and not raid_new.exists() and not args.dry_run:
        raid_new.symlink_to(raid_old)
    if source.exists():
        if not args.dry_run:
            source.rename(target)
    for current in (target / "runtime" / "current", target / "current"):
        if current.is_symlink():
            old = os.readlink(current)
            new = old.replace(str(source), str(target))
            if old != new and not args.dry_run:
                current.unlink()
                current.symlink_to(new)
    old_config = target / "krea2pipe.toml"
    new_config = target / "imago.toml"
    if old_config.exists():
        text = old_config.read_text(encoding="utf-8")
        text = rewrite_config_text(text, mappings)
        replace(old_config, text.encode(), args.dry_run)
        move(old_config, new_config, args.dry_run)
    if new_config.exists():
        text = new_config.read_text(encoding="utf-8")
        changed = rewrite_config_text(text, mappings)
        if changed != text:
            replace(new_config, changed.encode(), args.dry_run)
    state = target / "state"
    if state.exists():
        for old, new in STATE_NAMES.items():
            old_path, new_path = state / old, state / new
            if not old_path.exists() or old_path == new_path:
                continue
            if old.endswith(".sqlite3") and not args.dry_run:
                db = sqlite3.connect(old_path, timeout=30)
                try:
                    if db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                        raise RuntimeError(f"SQLite is active: {old_path}")
                finally:
                    db.close()
            move(old_path, new_path, args.dry_run)
        idle_state = state / ".imago-idle-generation.json"
        if idle_state.exists():
            data = json.loads(idle_state.read_text(encoding="utf-8"))
            if data.get("queue_database") == ".krea2pipe-idle-job-queue.sqlite3":
                data["queue_database"] = ".imago-idle-job-queue.sqlite3"
                replace(idle_state, (json.dumps(data, separators=(",", ":")) + "\n").encode(), args.dry_run)
        migrate_source_queue(state, source, target, new_config, args.dry_run, args.source_patterns)
        migrate_job_queues(state, mappings, args.dry_run)
    for old, new in ((args.training_source, args.training_target), (args.checkout_source, args.checkout_target), (args.queue_state_source, args.queue_state_target)):
        if old.exists() and new.exists():
            raise ValueError(f"both {old} and {new} exist")
        if old.exists() and not args.dry_run:
            old.rename(new)
    if args.training_target.exists():
        for path in args.training_target.rglob(".krea2pipe-source.json"):
            move(path, path.with_name(".imago-source.json"), args.dry_run)
        for path in args.training_target.rglob("*.toml"):
            data = path.read_bytes()
            changed = data.replace(b"krea_executable", b"imago_executable").replace(str(args.training_source).encode(), str(args.training_target).encode()).replace(b"krea2pipe", b"imago")
            if changed != data:
                replace(path, changed, args.dry_run)
    prompts = target / "prompts"
    if prompts.exists():
        for path in prompts.rglob("*.txt"):
            data = path.read_bytes()
            changed = re.sub(rb"(?m)^(#\s*)krea2-profile\b", rb"\1imago-profile", data)
            if changed != data:
                replace(path, changed, args.dry_run)
    loras = args.model_root / "loras"
    if loras.exists():
        for path in loras.rglob(".krea2-*.json"):
            move(path, path.with_name(path.name.replace(".krea2-", ".imago-")), args.dry_run)
    if not args.skip_images:
        for root in (target / "media" / "source", target / "media" / "jobs", target / "media" / "idle"):
            if not root.exists():
                continue
            for path in root.rglob("*"):
                if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"} or path.is_symlink():
                    continue
                if path.suffix.lower() == ".png":
                    data = path.read_bytes()
                    converted = png(data)
                    if converted is not None:
                        replace(path, converted, args.dry_run)
                else:
                    try:
                        exif(path, args.dry_run)
                    except (ValueError, KeyError):
                        continue
    if not args.skip_service:
        for name, present in services.items():
            remove_service(name, False, present, LEGACY_SERVICE_DRIVER if name == LEGACY_SERVICE else None)
    if args.training_config is not None:
        install_training_service(args.training_config.resolve(), args.training_python, args.start_training_service, False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/data/krea2"))
    parser.add_argument("--target", type=Path, default=Path("/data/imago"))
    parser.add_argument("--training-source", type=Path, default=Path("/data/krea2-training"))
    parser.add_argument("--training-target", type=Path, default=Path("/data/imago/training"))
    parser.add_argument("--model-root", type=Path, default=Path("/data/ComfyUI/models"))
    parser.add_argument("--checkout-source", type=Path, default=Path("/data/krea2-source"))
    parser.add_argument("--checkout-target", type=Path, default=Path("/data/imago/runtime/source"))
    parser.add_argument("--queue-state-source", type=Path, default=Path("/var/lib/krea2-queue-stop"))
    parser.add_argument("--queue-state-target", type=Path, default=Path("/var/lib/imago-queue-stop"))
    parser.add_argument("--source-pattern", dest="source_patterns", action="append", default=[], help="historical source pattern; repeat for a combined configuration")
    parser.add_argument("--training-config", type=Path, help="install imago-training.service using this migrated queue configuration")
    parser.add_argument("--training-python", type=Path, default=Path("/usr/bin/python3.12") if Path("/usr/bin/python3.12").exists() else Path(sys.executable))
    parser.add_argument("--start-training-service", action="store_true", help="start the training queue after installing it")
    parser.add_argument("--skip-service", action="store_true")
    parser.add_argument("--skip-images", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    migrate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
