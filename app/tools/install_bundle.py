#!/usr/bin/env python3
"""Install a declared model bundle's pinned components in the shared model library.

Every component of the bundle is resolved to its pinned asset in
``infra/models.yml``, downloaded from its Hugging Face revision, checked
against the pinned size and SHA-256, and published atomically. Components that
are already installed are verified and kept.

    cd app && .venv/bin/python tools/install_bundle.py --bundle <id> [--model-root DIR]
"""

import argparse
import errno
import hashlib
import os
import shutil
import tempfile
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download

from imago.bundles import PROVISIONING_MANIFEST, declared_bundle, declared_bundles
from imago.loaders import DEFAULT_MODEL_ROOT

ASSET_SECTIONS = ("comfyui_model_assets", "comfyui_lora_assets")
HUB_PREFIX = "https://huggingface.co/"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            value.update(block)
    return value.hexdigest()


def pinned(path: Path, asset: dict) -> bool:
    return path.stat().st_size == asset["size_bytes"] and digest(path) == asset["sha256"]


def install(root: Path, bundle_id: str) -> None:
    bundle = declared_bundle(bundle_id)
    if bundle is None:
        raise ValueError(f"Unknown model bundle: {bundle_id}")
    required = {
        str(path.relative_to(root))
        for component in bundle.components
        for path in component.paths(str(root))
    }
    manifest = yaml.safe_load(PROVISIONING_MANIFEST.read_text(encoding="utf-8"))
    assets = {
        asset["destination"]: asset
        for section in ASSET_SECTIONS for asset in manifest.get(section) or ()
        if asset["destination"] in required
    }
    if missing := required - assets.keys():
        raise ValueError(f"Bundle {bundle_id} has no pinned provisioning assets: {sorted(missing)}")
    if unsupported := sorted(
        destination for destination, asset in assets.items()
        if not asset["url"].startswith(HUB_PREFIX) or "/resolve/" not in asset["url"]
    ):
        raise ValueError(f"Bundle {bundle_id} has assets not pinned to a Hugging Face revision: {unsupported}")
    for destination_name, asset in sorted(assets.items()):
        destination = root / destination_name
        if destination.exists():
            if not pinned(destination, asset):
                raise ValueError(f"Existing asset does not match its pinned checksum: {destination}")
            continue
        repo, revision_path = asset["url"].removeprefix(HUB_PREFIX).split("/resolve/", 1)
        revision, filename = revision_path.split("/", 1)
        source = Path(hf_hub_download(repo, filename, revision=revision))
        if not pinned(source, asset):
            raise ValueError(f"Downloaded source does not match its pinned checksum: {source}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".imago-install-", dir=destination.parent) as temporary:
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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", required=True, choices=[bundle.bundle_id for bundle in declared_bundles()])
    parser.add_argument("--model-root", default=DEFAULT_MODEL_ROOT)
    args = parser.parse_args()
    install(Path(args.model_root).expanduser().resolve(), args.bundle)


if __name__ == "__main__":
    main()
