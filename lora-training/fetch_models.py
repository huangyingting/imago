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


def fetch(
    models_dir: Path,
    manifest: Path,
    *,
    keys: list[str] | None = None,
    dry_run: bool,
) -> None:
    verified: dict[str, Any] = {}
    selected = keys or list(MODEL_SPECS)
    unknown = sorted(set(selected) - set(MODEL_SPECS))
    if unknown:
        raise RuntimeError(f"unknown model key(s): {', '.join(unknown)}")
    if not dry_run:
        models_dir.mkdir(parents=True, exist_ok=True)

    for key in selected:
        spec = MODEL_SPECS[key]
        destination = models_dir / spec["filename"]
        if dry_run:
            print(
                f"[plan] {REPOSITORY}@{spec['revision']}:{spec['remote_path']} "
                f"-> {destination}"
            )
            continue
        digest = None
        if destination.is_file():
            print(f"[check] {destination}")
            try:
                digest = validate_file(destination, key)
            except RuntimeError:
                digest = None
            else:
                print(f"[skip] {destination.name} (verified)")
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
    parser.add_argument("--key", action="append", dest="keys")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    fetch(
        args.models_dir.expanduser().resolve(),
        args.manifest.expanduser().resolve(),
        keys=args.keys,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
