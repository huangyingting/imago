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
    cache = tmp_path / "downloads"
    cache.mkdir()
    (cache / "config.json").write_bytes(data)
    (cache / "lora.safetensors").write_bytes(b"pinned adapter bytes")
    dit = BundleComponent("dit", "diffusion_models/moss_image_sft", files=("config.json",))
    adapter = BundleComponent("adapter", "loras/_internal/dmd.safetensors")
    declared = {
        "moss-image-sft": SimpleNamespace(components=(dit,)),
        "moss-image-sft-dmd": SimpleNamespace(components=(dit, adapter)),
    }
    assets = [
        {
            "destination": destination,
            "url": f"https://huggingface.co/owner/model/resolve/pinned/{filename}",
            "size_bytes": (cache / filename).stat().st_size,
            "sha256": hashlib.sha256((cache / filename).read_bytes()).hexdigest(),
        }
        for destination, filename in (
            (dit.asset + "/config.json", "config.json"),
            (adapter.asset, "lora.safetensors"),
        )
    ]
    manifest = tmp_path / "models.yml"
    manifest.write_text(yaml.safe_dump({"comfyui_model_assets": assets}))
    monkeypatch.setattr(module, "PROVISIONING_MANIFEST", manifest)
    monkeypatch.setattr(module, "declared_bundle", declared.get)
    calls = []

    def download(repo, filename, *, revision):
        calls.append((repo, filename, revision))
        return str(cache / filename)

    monkeypatch.setattr(module, "hf_hub_download", download)
    return module, root, cache, calls


@pytest.mark.parametrize("copy", [False, True])
def test_installer_verifies_reuses_and_atomically_installs_both_variants(installer, monkeypatch, copy):
    module, root, cache, calls = installer
    if copy:
        def cross_device(*_args):
            raise OSError(errno.EXDEV, "different filesystem")

        monkeypatch.setattr(module.os, "link", cross_device)
    module.install(root, "dmd")
    for destination, filename in (
        (root / "diffusion_models/moss_image_sft/config.json", "config.json"),
        (root / "loras/_internal/dmd.safetensors", "lora.safetensors"),
    ):
        assert destination.read_bytes() == (cache / filename).read_bytes()
        assert destination.samefile(cache / filename) is not copy
    assert len(calls) == 2
    assert not list(root.rglob(".moss-install-*"))
    module.install(root, "dmd")
    assert len(calls) == 2
    assert not (root / "diffusion_models/moss_image_sft_dmd").exists()


def test_installer_rejects_wrong_source_checksum_without_publishing(installer):
    module, root, cache, _calls = installer
    (cache / "config.json").write_bytes(b"incorrect weights")
    with pytest.raises(ValueError, match="source does not match"):
        module.install(root, "sft")
    assert not (root / "diffusion_models" / "moss_image_sft").exists()


def test_installer_rejects_corrupt_existing_destination(installer):
    module, root, _cache, _calls = installer
    destination = root / "diffusion_models" / "moss_image_sft" / "config.json"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Existing MOSS asset"):
        module.install(root, "sft")


def test_installer_rejects_undeclared_manifest_files(installer):
    module, root, _cache, _calls = installer
    module.PROVISIONING_MANIFEST.write_text(yaml.safe_dump({"comfyui_model_assets": []}))
    with pytest.raises(ValueError, match="no pinned provisioning assets"):
        module.install(root, "sft")


def test_installer_dmd_downloads_only_adapter_when_sft_is_already_installed(installer):
    module, root, _cache, calls = installer
    module.install(root, "sft")
    sft = root / "diffusion_models/moss_image_sft/config.json"
    assert calls == [("owner/model", "config.json", "pinned")]
    module.install(root, "dmd")
    assert sft.is_file()
    assert calls == [
        ("owner/model", "config.json", "pinned"),
        ("owner/model", "lora.safetensors", "pinned"),
    ]
    assert not (root / "diffusion_models/moss_image_sft_dmd").exists()
