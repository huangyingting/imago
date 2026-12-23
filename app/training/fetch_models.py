#!/usr/bin/env python3
"""Fetch the pinned model files a model family's training profile declares."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from pipeline import (
    PipelineError,
    atomic_json,
    check_model_file,
    model_record,
    now,
    training_profile,
)


def fetch(
    models_dir: Path,
    manifest: Path,
    specs: dict[str, dict[str, Any]],
    *,
    keys: list[str] | None = None,
    dry_run: bool,
) -> None:
    verified: dict[str, Any] = {}
    selected = keys or list(specs)
    unknown = sorted(set(selected) - set(specs))
    if unknown:
        raise RuntimeError(f"unknown model key(s): {', '.join(unknown)}")
    if not dry_run:
        models_dir.mkdir(parents=True, exist_ok=True)

    for key in selected:
        spec = specs[key]
        destination = models_dir / spec["filename"]
        if dry_run:
            print(
                f"[plan] {spec['repository']}@{spec['revision']}:{spec['remote_path']} "
                f"-> {destination}"
            )
            continue
        digest = None
        if destination.is_file():
            print(f"[check] {destination}")
            try:
                digest = check_model_file(destination, spec)
            except PipelineError:
                digest = None
            else:
                print(f"[skip] {destination.name} (verified)")
        if digest is None:
            from huggingface_hub import hf_hub_download

            print(f"[get] {destination.name}")
            staging = models_dir / ".downloads" / key
            downloaded = Path(
                hf_hub_download(
                    repo_id=spec["repository"],
                    filename=spec["remote_path"],
                    revision=spec["revision"],
                    local_dir=staging,
                )
            )
            digest = check_model_file(downloaded, spec)
            os.replace(downloaded, destination)
        verified[key] = model_record(destination, spec, digest)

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
    parser.add_argument("--family", required=True)
    parser.add_argument("--key", action="append", dest="keys")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    fetch(
        args.models_dir.expanduser().resolve(),
        args.manifest.expanduser().resolve(),
        training_profile(args.family)["model_specs"],
        keys=args.keys,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
