import hashlib
import importlib.util
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from imago.bundles import BundleComponent


@pytest.fixture
def installer(tmp_path, monkeypatch):
    path = Path(__file__).parents[1] / "tools" / "install_bundle.py"
    spec = importlib.util.spec_from_file_location("install_bundle", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = tmp_path / "models"
    cache = tmp_path / "downloads"
    cache.mkdir()
    (cache / "config.json").write_bytes(b"pinned model bytes")
    (cache / "lora.safetensors").write_bytes(b"pinned adapter bytes")
    dit = BundleComponent("dit", "diffusion_models/family/base", files=("config.json",))
    adapter = BundleComponent("adapter", "loras/_internal/family/adapter.safetensors")
    declared = {
        "base": SimpleNamespace(components=(dit,)),
        "adapted": SimpleNamespace(components=(dit, adapter)),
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
    manifest.write_text(yaml.safe_dump({"model_assets": assets}))
    monkeypatch.setattr(module, "PROVISIONING_MANIFEST", manifest)
    monkeypatch.setattr(module, "declared_bundle", declared.get)
    calls = []

    def download(repo, filename, *, revision, local_dir):
        calls.append((repo, filename, revision))
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cache / filename, target)
        return str(target)

    monkeypatch.setattr(module, "hf_hub_download", download)
    return module, root, cache, calls


def test_installer_verifies_reuses_and_atomically_installs_a_bundle(installer, monkeypatch):
    module, root, cache, calls = installer
    downloads = []
    original = module.hf_hub_download

    def download(repo, filename, *, revision, local_dir):
        downloads.append(Path(local_dir))
        return original(repo, filename, revision=revision, local_dir=local_dir)

    monkeypatch.setattr(module, "hf_hub_download", download)
    module.install(root, "adapted")
    for destination, filename in (
        (root / "diffusion_models/family/base/config.json", "config.json"),
        (root / "loras/_internal/family/adapter.safetensors", "lora.safetensors"),
    ):
        assert destination.read_bytes() == (cache / filename).read_bytes()
    assert len(calls) == 2
    # Downloads stay below the model root, so publishing is a rename and the
    # downloaded file does not remain behind.
    assert all(path.is_relative_to(root / module.DOWNLOAD_DIRECTORY) for path in downloads)
    assert not [path for path in (root / module.DOWNLOAD_DIRECTORY).rglob("*") if path.is_file()]
    module.install(root, "adapted")
    assert len(calls) == 2


def test_installer_rejects_unknown_bundles(installer):
    module, root, _cache, _calls = installer
    with pytest.raises(ValueError, match="Unknown model bundle"):
        module.install(root, "missing")


def test_installer_rejects_wrong_source_checksum_without_publishing(installer):
    module, root, cache, _calls = installer
    (cache / "config.json").write_bytes(b"incorrect weights")
    with pytest.raises(ValueError, match="source does not match"):
        module.install(root, "base")
    assert not (root / "diffusion_models" / "family" / "base").exists()


def test_installer_rejects_corrupt_existing_destination(installer):
    module, root, _cache, _calls = installer
    destination = root / "diffusion_models" / "family" / "base" / "config.json"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Existing asset"):
        module.install(root, "base")


def test_installer_rejects_undeclared_and_unpinned_manifest_files(installer):
    module, root, _cache, _calls = installer
    manifest = yaml.safe_load(module.PROVISIONING_MANIFEST.read_text())
    module.PROVISIONING_MANIFEST.write_text(yaml.safe_dump({"model_assets": []}))
    with pytest.raises(ValueError, match="no pinned provisioning assets"):
        module.install(root, "base")
    manifest["model_assets"][0]["url"] = "https://example.com/config.json"
    module.PROVISIONING_MANIFEST.write_text(yaml.safe_dump(manifest))
    with pytest.raises(ValueError, match="not pinned to a Hugging Face revision"):
        module.install(root, "base")


def test_installer_downloads_only_what_another_bundle_has_not_installed(installer):
    module, root, _cache, calls = installer
    module.install(root, "base")
    assert calls == [("owner/model", "config.json", "pinned")]
    module.install(root, "adapted")
    assert calls == [
        ("owner/model", "config.json", "pinned"),
        ("owner/model", "lora.safetensors", "pinned"),
    ]


def test_every_declared_bundle_resolves_to_pinned_hub_assets(tmp_path, monkeypatch):
    path = Path(__file__).parents[1] / "tools" / "install_bundle.py"
    spec = importlib.util.spec_from_file_location("install_bundle", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Downloading(Exception):
        """Stops the install at its first download."""

    def download(repo, filename, *, revision, local_dir):
        raise Downloading(repo)

    monkeypatch.setattr(module, "hf_hub_download", download)
    for bundle in module.declared_bundles():
        with pytest.raises(Downloading):
            module.install(tmp_path / "models", bundle.bundle_id)
