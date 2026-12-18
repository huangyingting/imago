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
SYSTEMD_DIRECTORY = Path("/etc/systemd/system")
LEGACY_SERVICE_DRIVER = Path("/usr/local/libexec/krea2pipe-service")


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


def migrate_source_queue(state: Path, source: Path, target: Path, config: Path, dry: bool) -> None:
    database = state / ".imago-source-queue.sqlite3"
    if not database.exists():
        return
    patterns = []
    if config.exists():
        with config.open("rb") as handle:
            patterns = tomllib.load(handle).get("sources", [])
    variants = [str(source / "prompts"), str(source / "prompts" / "**" / "*.txt")]
    new_variants = [str(target / "prompts"), str(target / "prompts" / "**" / "*.txt")]
    if isinstance(patterns, list) and patterns:
        variants.append(tuple(str(value).replace(str(target), str(source)) for value in patterns))
        new_variants.append(tuple(patterns))
    mappings = {}
    for old, new in zip(variants, new_variants):
        old = [old] if isinstance(old, str) else list(old)
        new = [new] if isinstance(new, str) else list(new)
        mappings[source_identity(old)] = source_identity(new)
    if dry:
        print(f"source queue identities: {len(mappings)}")
        return
    db = sqlite3.connect(database, timeout=30)
    try:
        with db:
            existing = {row[0] for row in db.execute("SELECT DISTINCT source_id FROM source_files")}
            for old, new in mappings.items():
                if old not in existing or old == new:
                    continue
                if new in existing:
                    if db.execute("SELECT COUNT(*) FROM source_prompts q JOIN source_prompt_completions c USING(prompt_id) WHERE q.source_id=?", (new,)).fetchone()[0]:
                        raise ValueError("both source queue identities contain completed work")
                    if db.execute("SELECT 1 FROM sqlite_master WHERE name='source_prompt_retries'").fetchone():
                        if db.execute("SELECT 1 FROM source_prompt_retries WHERE source_id=? LIMIT 1", (new,)).fetchone():
                            raise ValueError("both source queue identities contain retry work")
                    db.execute("DELETE FROM source_prompts WHERE source_id=?", (new,))
                    db.execute("DELETE FROM source_files WHERE source_id=?", (new,))
                db.execute("UPDATE source_files SET source_id=? WHERE source_id=?", (new, old))
                db.execute("UPDATE source_prompts SET source_id=? WHERE source_id=?", (new, old))
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='source_prompt_retries'").fetchone():
                    db.execute("UPDATE source_prompt_retries SET source_id=? WHERE source_id=?", (new, old))
            for old_path, file_id in db.execute("SELECT path,file_id FROM source_files").fetchall():
                if old_path.startswith(str(source) + "/"):
                    db.execute("UPDATE source_files SET path=? WHERE file_id=?", (str(target) + old_path[len(str(source)):], file_id))
    finally:
        db.close()


def stop_legacy_service(dry: bool) -> bool:
    unit = SYSTEMD_DIRECTORY / LEGACY_SERVICE
    exists = unit.exists() or unit.is_symlink()
    if exists:
        if dry:
            print(f"service: stop and disable {LEGACY_SERVICE}")
            return True
        subprocess.run(["systemctl", "disable", "--now", LEGACY_SERVICE], check=True)
        return True
    status = subprocess.run(
        ["systemctl", "is-active", "--quiet", LEGACY_SERVICE],
        check=False,
    )
    if status.returncode == 0:
        if dry:
            print(f"service: stop {LEGACY_SERVICE}")
        else:
            subprocess.run(["systemctl", "stop", LEGACY_SERVICE], check=True)
        return True
    if status.returncode not in (3, 4):
        status.check_returncode()
    return False


def remove_legacy_service(dry: bool, was_present: bool) -> None:
    unit = SYSTEMD_DIRECTORY / LEGACY_SERVICE
    paths = (unit, LEGACY_SERVICE_DRIVER)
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


def migrate(args) -> None:
    source, target = args.source.resolve(), args.target.resolve()
    if source == target:
        raise ValueError("source and target must differ")
    if source.exists() and target.exists():
        raise ValueError(f"both {source} and {target} exist; refusing to merge")
    if not source.exists() and not target.exists():
        raise ValueError(f"neither {source} nor {target} exists")
    legacy_service_present = False
    if not args.skip_service:
        legacy_service_present = stop_legacy_service(args.dry_run)
    if args.dry_run:
        print(f"data: {source} -> {target}")
        print(f"training: {args.training_source} -> {args.training_target}")
        if source.exists():
            for old, new in STATE_NAMES.items():
                if (source / "state" / old).exists(): print(f"state: {old} -> {new}")
        if not args.skip_service:
            remove_legacy_service(args.dry_run, legacy_service_present)
        return
    if not args.skip_service and source.exists():
        subprocess.run(["systemctl", "disable", "--now", "lora-training.service"], check=False)
        subprocess.run(["systemctl", "disable", "--now", "krea2-queue-stop.timer"], check=False)
    raid_old, raid_new = Path("/dev/md/krea2-data"), Path("/dev/md/imago-data")
    if source == Path("/data/krea2") and raid_old.exists() and not raid_new.exists() and not args.dry_run:
        raid_new.symlink_to(raid_old)
    if source.exists():
        if not args.dry_run:
            source.rename(target)
    current = target / "current"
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
        text = text.replace(str(args.training_source), str(args.training_target)).replace(str(source), str(target)).replace("krea2pipe", "imago").replace("Krea2Pipe", "Imago")
        replace(old_config, text.encode(), args.dry_run)
        move(old_config, new_config, args.dry_run)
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
        migrate_source_queue(state, source, target, new_config, args.dry_run)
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
        remove_legacy_service(args.dry_run, legacy_service_present)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/data/krea2"))
    parser.add_argument("--target", type=Path, default=Path("/data/imago"))
    parser.add_argument("--training-source", type=Path, default=Path("/data/krea2-training"))
    parser.add_argument("--training-target", type=Path, default=Path("/data/imago-training"))
    parser.add_argument("--model-root", type=Path, default=Path("/data/ComfyUI/models"))
    parser.add_argument("--checkout-source", type=Path, default=Path("/data/krea2-source"))
    parser.add_argument("--checkout-target", type=Path, default=Path("/data/imago-source"))
    parser.add_argument("--queue-state-source", type=Path, default=Path("/var/lib/krea2-queue-stop"))
    parser.add_argument("--queue-state-target", type=Path, default=Path("/var/lib/imago-queue-stop"))
    parser.add_argument("--skip-service", action="store_true")
    parser.add_argument("--skip-images", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    migrate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
