#!/usr/bin/env python3
"""Install pinned MOSS components in the shared model library."""

import argparse
import errno
import hashlib
import os
import shutil
import tempfile
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download

from krea2pipe.bundles import PROVISIONING_MANIFEST, declared_bundle
from krea2pipe.loaders import DEFAULT_MODEL_ROOT


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            value.update(block)
    return value.hexdigest()


def install(root: Path, variant: str) -> None:
    if variant not in {"sft", "dmd"}:
        raise ValueError(f"Unknown MOSS variant: {variant}")
    manifest = yaml.safe_load(PROVISIONING_MANIFEST.read_text(encoding="utf-8"))
    selected = ["moss-image-sft"] + (["moss-image-sft-dmd"] if variant == "dmd" else [])
    required = {
        str(path.relative_to(root))
        for name in selected for component in declared_bundle(name).components
        for path in component.paths(str(root))
    }
    assets = {asset["destination"]: asset for asset in manifest["comfyui_model_assets"]}
    if missing := required - assets.keys():
        raise ValueError(f"MOSS bundle has no pinned provisioning assets: {sorted(missing)}")
    for asset in manifest["comfyui_model_assets"]:
        if asset["destination"] not in required:
            continue
        destination = root / asset["destination"]
        if destination.exists():
            if destination.stat().st_size != asset["size_bytes"] or digest(destination) != asset["sha256"]:
                raise ValueError(f"Existing MOSS asset does not match its pinned checksum: {destination}")
            continue
        repo, revision_path = asset["url"].removeprefix("https://huggingface.co/").split("/resolve/", 1)
        revision, filename = revision_path.split("/", 1)
        source = Path(hf_hub_download(repo, filename, revision=revision))
        if source.stat().st_size != asset["size_bytes"] or digest(source) != asset["sha256"]:
            raise ValueError(f"MOSS source does not match its pinned checksum: {source}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".moss-install-", dir=destination.parent) as temporary:
            staged = Path(temporary) / "asset"
            try:
                os.link(source, staged)
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                shutil.copyfile(source, staged)
            os.replace(staged, destination)
        print(f"Installed {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--variant", choices=("sft", "dmd"), default="sft")
    args = parser.parse_args()
    install(Path(args.model_root).expanduser().resolve(), args.variant)


if __name__ == "__main__":
    main()
