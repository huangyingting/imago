import errno
import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from krea2pipe.bundles import BundleComponent


@pytest.fixture
def installer(tmp_path, monkeypatch):
    path = Path(__file__).parents[1] / "tools" / "download_moss_image.py"
    spec = importlib.util.spec_from_file_location("download_moss_image", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = tmp_path / "models"
    data = b"pinned model bytes"
    legacy = root / "diffusion_models" / "MOSS-Image-SFT" / "config.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(data)
    assets, declared = [], {}
    for bundle_id, name in (("moss-image-sft", "moss_image_sft"), ("moss-image-sft-dmd", "moss_image_sft_dmd")):
        component = BundleComponent("dit", f"diffusion_models/{name}", files=("config.json",))
        declared[bundle_id] = SimpleNamespace(components=(component,))
        assets.append({
            "destination": component.asset + "/config.json",
            "url": "https://huggingface.co/owner/model/resolve/pinned/config.json",
            "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
        })
    manifest = tmp_path / "models.yml"
    manifest.write_text(yaml.safe_dump({"comfyui_model_assets": assets}))
    monkeypatch.setattr(module, "PROVISIONING_MANIFEST", manifest)
    monkeypatch.setattr(module, "declared_bundle", declared.get)
    monkeypatch.setattr(module, "hf_hub_download", lambda *_a, **_k: pytest.fail("downloaded existing assets"))
    return module, root, legacy


@pytest.mark.parametrize("copy", [False, True])
def test_installer_verifies_reuses_and_atomically_installs_both_variants(installer, monkeypatch, copy):
    module, root, legacy = installer
    if copy:
        def cross_device(*_args):
            raise OSError(errno.EXDEV, "different filesystem")

        monkeypatch.setattr(module.os, "link", cross_device)
    module.install(root, "dmd")
    for name in ("moss_image_sft", "moss_image_sft_dmd"):
        destination = root / "diffusion_models" / name / "config.json"
        assert destination.read_bytes() == legacy.read_bytes()
        assert destination.samefile(legacy) is not copy
    assert not list(root.rglob(".moss-install-*"))
    module.install(root, "dmd")


def test_installer_rejects_wrong_source_checksum_without_publishing(installer):
    module, root, legacy = installer
    legacy.write_bytes(b"incorrect weights")
    with pytest.raises(ValueError, match="source does not match"):
        module.install(root, "sft")
    assert not (root / "diffusion_models" / "moss_image_sft").exists()


def test_installer_rejects_corrupt_existing_destination(installer):
    module, root, _legacy = installer
    destination = root / "diffusion_models" / "moss_image_sft" / "config.json"
    destination.parent.mkdir()
    destination.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Existing MOSS asset"):
        module.install(root, "sft")


def test_installer_rejects_undeclared_manifest_files(installer):
    module, root, _legacy = installer
    module.PROVISIONING_MANIFEST.write_text(yaml.safe_dump({"comfyui_model_assets": []}))
    with pytest.raises(ValueError, match="no pinned provisioning assets"):
        module.install(root, "sft")


def test_installer_links_an_installed_sft_base_without_legacy_downloads(installer):
    module, root, legacy = installer
    module.install(root, "sft")
    sft = root / "diffusion_models/moss_image_sft/config.json"
    legacy.unlink()
    module.install(root, "dmd")
    dmd = root / "diffusion_models/moss_image_sft_dmd/config.json"
    assert sft.samefile(dmd)
