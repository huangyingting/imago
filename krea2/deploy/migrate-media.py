#!/usr/bin/env python3
"""Move an offline installation's output trees into one media root."""

from __future__ import annotations

import argparse
import base64
import json
import os
import sqlite3
import stat
import tomllib
from pathlib import Path


LEGACY_NAMES = {
    "output-dir": "source",
    "job-output-dir": "jobs",
    "idle-output-dir": "idle",
}
DATABASES = (
    ".krea2pipe-submitted-job-queue.sqlite3",
    ".krea2pipe-idle-job-queue.sqlite3",
)
ARCHIVE_TEXT_SUFFIXES = {".csv", ".json", ".jsonl", ".md", ".py", ".toml", ".txt", ".yaml", ".yml"}


def resolved(value: str, home: Path) -> Path:
    if not isinstance(value, str) or not value or any(char in value for char in "\0\r\n"):
        raise ValueError("output paths must be non-empty strings without control characters")
    path = Path(value).expanduser()
    return Path(os.path.abspath(path if path.is_absolute() else home / path))


def plan(
    config: Path, home: Path, approved: Path,
) -> tuple[Path, list[tuple[Path, Path]], Path, bool] | None:
    with config.open("rb") as handle:
        values = tomllib.load(handle)
    configured = "media-dir" in values
    if configured and any(key in values for key in LEGACY_NAMES):
        raise ValueError("media-dir cannot be combined with older output directory settings")
    root = resolved(values["media-dir"] if configured else "media", home)
    state = resolved(values.get("state-dir", "state"), home)
    archive = resolved("evaluations", home)
    if configured:
        if not archive.exists() and not archive.is_symlink():
            return None
        old = [archive]
        destinations = [root / "evaluations" / "archive"]
    else:
        old = [resolved(values.get(key, default), home) for key, default in (
            ("output-dir", "output"),
            ("job-output-dir", "job-output"),
            ("idle-output-dir", "idle-output"),
        )]
        old.extend((resolved("probe-output", home), archive))
        destinations = [root / name for name in (*LEGACY_NAMES.values(), "evaluations")]
        destinations.append(root / "evaluations" / "archive")
    for path in (root, state, *old):
        if not path.is_relative_to(approved) or path == approved:
            raise ValueError(f"media migration path must be below {approved}: {path}")
        if path.parent.resolve() != path.parent:
            raise ValueError(f"media migration path has a symlinked parent: {path}")
    if root == state or root.is_relative_to(state) or state.is_relative_to(root):
        raise ValueError("media and state roots must not overlap")
    for index, path in enumerate(old):
        if root == path or root.is_relative_to(path) or path.is_relative_to(root):
            raise ValueError(f"old output root overlaps the media root: {path}")
        if path == state or path.is_relative_to(state) or state.is_relative_to(path):
            raise ValueError(f"old output root overlaps the state root: {path}")
        if any(
            path == previous or path.is_relative_to(previous) or previous.is_relative_to(path)
            for previous in old[:index]
        ):
            raise ValueError("old output roots must not overlap")
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            raise ValueError(f"old output root must be a real directory: {path}")
    if root.is_symlink() or (root.exists() and not root.is_dir()):
        raise ValueError(f"media root must be a real directory: {root}")
    if not configured and root.exists() and any(root.iterdir()):
        raise ValueError(f"media root must not already contain files: {root}")
    for old_path, new_path in zip(old, destinations, strict=True):
        if new_path.is_symlink() or new_path.exists():
            raise ValueError(f"media destination is not empty: {new_path}")
        if new_path.parent.resolve() != new_path.parent:
            raise ValueError(f"media destination has a symlinked parent: {new_path}")
        ancestor = new_path.parent
        while not ancestor.exists():
            ancestor = ancestor.parent
        if old_path.exists() and old_path.stat().st_dev != ancestor.stat().st_dev:
            raise ValueError(f"cannot atomically migrate across filesystems: {old_path}")
    return root, list(zip(old, destinations, strict=True)), state, configured


def write_atomic(
    path: Path, content: bytes, mode: int, owner: tuple[int, int] | None = None,
) -> None:
    temporary = path.with_name(f".{path.name}.media-migration-{os.getpid()}")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, stat.S_IMODE(mode))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            if owner is not None:
                os.fchown(handle.fileno(), *owner)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, stat.S_IMODE(mode))
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def rewrite_config(config: Path, root: Path) -> None:
    lines = config.read_text().splitlines(keepends=True)
    output = []
    section = ""
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped
        if not section and any(
            stripped.startswith(f"{key} ") or stripped.startswith(f"{key}=")
            for key in LEGACY_NAMES
        ):
            continue
        output.append(line)
    setting = f"media-dir = {json.dumps(str(root))}\n"
    table = next(
        (index for index, line in enumerate(output) if line.lstrip().startswith("[")),
        len(output),
    )
    output.insert(table, setting)
    original = config.stat()
    write_atomic(
        config, "".join(output).encode(), original.st_mode,
        (original.st_uid, original.st_gid),
    )


def relocate(value: object, roots: list[tuple[str, str]]) -> object:
    if isinstance(value, str):
        for old, new in roots:
            if value == old or value.startswith(old + "/"):
                return new + value[len(old):]
        return value
    if isinstance(value, list):
        return [relocate(item, roots) for item in value]
    if isinstance(value, dict):
        return {key: relocate(item, roots) for key, item in value.items()}
    return value


def rewrite_jobs(state: Path, pairs: list[tuple[Path, Path]]) -> None:
    roots = [(str(old), str(new)) for old, new in pairs]
    for name in DATABASES:
        database = state / name
        if not database.exists():
            continue
        with sqlite3.connect(database) as connection:
            for table, key, columns in (
                ("submitted_jobs", "job_id", ("request_json", "result_json")),
                ("comparison_runs", "run_id", ("run_json",)),
                ("comparison_reviews", "run_id", ("review_json",)),
            ):
                exists = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                    (table,),
                ).fetchone()
                if not exists:
                    continue
                for row in connection.execute(
                    f"SELECT {key}, {', '.join(columns)} FROM {table}"
                ).fetchall():
                    changed = []
                    for content in row[1:]:
                        if content is None:
                            changed.append(None)
                        else:
                            parsed = json.loads(content)
                            relocated = relocate(parsed, roots)
                            changed.append(
                                json.dumps(relocated, ensure_ascii=False)
                                if relocated != parsed else content
                            )
                    if tuple(changed) != row[1:]:
                        connection.execute(
                            f"UPDATE {table} SET "
                            + ", ".join(f"{column}=?" for column in columns)
                            + f" WHERE {key}=?",
                            (*changed, row[0]),
                        )


def archive_reports(archive: Path) -> list[tuple[str, str]]:
    if not archive.exists():
        return []
    originals = []
    prefix = str(archive).encode()
    for path in archive.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"archived evaluation contains a symlink: {path}")
        if path.is_file() and path.suffix.lower() in ARCHIVE_TEXT_SUFFIXES:
            content = path.read_bytes()
            if prefix in content:
                originals.append((str(path.relative_to(archive)), base64.b64encode(content).decode()))
    return originals


def rewrite_archive(archive: Path, old: Path, originals: list[tuple[str, str]]) -> None:
    for relative, encoded in originals:
        path = archive / relative
        content = base64.b64decode(encoded)
        info = path.stat()
        write_atomic(
            path, content.replace(str(old).encode(), str(archive).encode()),
            info.st_mode, (info.st_uid, info.st_gid),
        )


def apply(config: Path, home: Path, approved: Path, journal: Path) -> None:
    migration = plan(config, home, approved)
    if migration is None:
        return
    root, pairs, state, configured = migration
    if journal.exists():
        raise ValueError(f"migration journal already exists: {journal}")
    archive = resolved("evaluations", home)
    archive_target = root / "evaluations" / "archive"
    originals = archive_reports(archive)
    record = {
        "root": str(root),
        "root_created": not root.exists(),
        "archive_parent_created": archive.exists() and not archive_target.parent.exists(),
        "archive_reports": originals,
        "rewrite_config": not configured,
        "pairs": [(str(old), str(new)) for old, new in pairs],
    }
    write_atomic(journal, json.dumps(record).encode(), 0o600)
    root.mkdir(mode=0o755, exist_ok=True)
    for old, new in pairs:
        if old.exists():
            new.parent.mkdir(parents=True, exist_ok=True)
            os.replace(old, new)
    if archive_target.exists():
        rewrite_archive(archive_target, archive, originals)
    rewrite_jobs(state, pairs)
    if not configured:
        rewrite_config(config, root)


def rollback(journal: Path) -> None:
    if not journal.exists():
        return
    record = json.loads(journal.read_text())
    root = Path(record["root"])
    archive_target = root / "evaluations" / "archive"
    archive_source = next(
        (Path(old) for old, new in record["pairs"] if Path(new) == archive_target),
        None,
    )
    report_root = archive_target if archive_target.exists() else archive_source
    for relative, encoded in record.get("archive_reports", []):
        if report_root is None:
            raise ValueError("archived evaluation source is missing from the migration journal")
        path = report_root / relative
        if not path.exists():
            raise ValueError(f"archived evaluation report is missing: {path}")
        info = path.stat()
        write_atomic(
            path, base64.b64decode(encoded), info.st_mode, (info.st_uid, info.st_gid),
        )
    for old_text, new_text in reversed(record["pairs"]):
        old, new = Path(old_text), Path(new_text)
        if new.exists():
            if old.exists() or old.is_symlink():
                raise ValueError(f"cannot restore output root over existing path: {old}")
            os.replace(new, old)
    if record.get("archive_parent_created") and archive_target.parent.exists():
        archive_target.parent.rmdir()
    if record.get("root_created", True) and root.exists():
        root.rmdir()
    journal.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "apply", "rollback"))
    parser.add_argument("config", type=Path)
    parser.add_argument("home", type=Path)
    parser.add_argument("approved", type=Path)
    parser.add_argument("journal", type=Path)
    args = parser.parse_args()
    if args.action == "rollback":
        rollback(args.journal)
    elif args.action == "check":
        migration = plan(args.config, args.home, args.approved)
        print("media" if migration is None else "archive" if migration[3] else "legacy")
    else:
        apply(args.config, args.home, args.approved, args.journal)


if __name__ == "__main__":
    main()
