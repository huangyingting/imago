#!/usr/bin/env python3
"""Fetch only the pinned Krea 2 files consumed by character training."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from pipeline import MODEL_SPECS, atomic_json, now, sha256


REPOSITORY = "Comfy-Org/Krea-2"


def identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def load_verified(manifest: Path) -> dict[str, Any]:
    try:
        value = json.loads(manifest.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    models = value.get("models") if isinstance(value, dict) else None
    return models if isinstance(models, dict) else {}


def cached_digest(
    path: Path,
    key: str,
    previous: dict[str, Any],
) -> str | None:
    item = previous.get(key)
    if (
        path.is_file()
        and isinstance(item, dict)
        and item.get("identity") == identity(path)
        and item.get("sha256") == MODEL_SPECS[key]["sha256"]
    ):
        return item["sha256"]
    return None


def validate_file(path: Path, key: str) -> str:
    spec = MODEL_SPECS[key]
    size = path.stat().st_size
    if size != spec["size"]:
        raise RuntimeError(
            f"{key}: expected {spec['size']} bytes, found {size} at {path}"
        )
    digest = sha256(path)
    if digest != spec["sha256"]:
        raise RuntimeError(
            f"{key}: expected SHA-256 {spec['sha256']}, found {digest} at {path}"
        )
    return digest


def fetch(models_dir: Path, manifest: Path, *, dry_run: bool) -> None:
    previous = load_verified(manifest)
    verified: dict[str, Any] = {}
    if not dry_run:
        models_dir.mkdir(parents=True, exist_ok=True)

    for key, spec in MODEL_SPECS.items():
        destination = models_dir / spec["filename"]
        if dry_run:
            print(
                f"[plan] {REPOSITORY}@{spec['revision']}:{spec['remote_path']} "
                f"-> {destination}"
            )
            continue
        digest = cached_digest(destination, key, previous)
        if digest is not None:
            print(f"[skip] {destination.name} (verified)")
        elif destination.is_file():
            print(f"[check] {destination}")
            try:
                digest = validate_file(destination, key)
            except RuntimeError:
                digest = None
        if digest is None:
            from huggingface_hub import hf_hub_download

            print(f"[get] {destination.name}")
            staging = models_dir / ".downloads" / key
            downloaded = Path(
                hf_hub_download(
                    repo_id=REPOSITORY,
                    filename=spec["remote_path"],
                    revision=spec["revision"],
                    local_dir=staging,
                )
            )
            digest = validate_file(downloaded, key)
            os.replace(downloaded, destination)
        verified[key] = {
            "identity": identity(destination),
            "sha256": digest,
            "repository": REPOSITORY,
            "remote_path": spec["remote_path"],
            "revision": spec["revision"],
        }

    if not dry_run:
        atomic_json(
            manifest,
            {
                "schema": 1,
                "verified_at": now(),
                "models": verified,
            },
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    fetch(
        args.models_dir.expanduser().resolve(),
        args.manifest.expanduser().resolve(),
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
