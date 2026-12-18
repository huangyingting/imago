import importlib.util
import os
from pathlib import Path

import pytest

from krea2pipe import loaders


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("model_root_migration", ROOT / "deploy" / "migrate-model-root.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def setup(tmp_path):
    legacy = tmp_path / "legacy" / "models"
    owned = tmp_path / "owned" / "models"
    legacy.parent.mkdir()
    owned.parent.mkdir()
    legacy.mkdir()
    (legacy / "weight").write_bytes(b"weights")
    cfg = tmp_path / "service.toml"
    cfg.write_text(f'model-root = "{legacy}" # existing\nother = 1\n')
    return legacy, owned, cfg


def test_rename_keeps_inode_and_compatibility_link_and_rolls_back(tmp_path):
    legacy, owned, cfg = setup(tmp_path)
    inode = (legacy / "weight").stat().st_ino
    MODULE.migrate(legacy, owned, cfg)
    assert owned.is_dir() and not owned.is_symlink()
    assert legacy.is_symlink() and legacy.resolve() == owned
    assert (owned / "weight").stat().st_ino == inode
    assert f'model-root = "{owned}" # existing' in cfg.read_text()
    MODULE.migrate(legacy, owned, cfg)
    MODULE.migrate(legacy, owned, cfg, rollback=True)
    assert legacy.is_dir() and not legacy.is_symlink() and not owned.exists()
    assert (legacy / "weight").stat().st_ino == inode
    assert f'model-root = "{legacy}"' in cfg.read_text()


def test_interrupted_move_and_dry_run_are_safe(tmp_path):
    legacy, owned, cfg = setup(tmp_path)
    MODULE.migrate(legacy, owned, cfg, dry_run=True)
    assert legacy.is_dir() and not legacy.is_symlink() and not owned.exists()
    legacy.rename(owned)
    MODULE.migrate(legacy, owned, cfg)
    assert legacy.is_symlink() and legacy.resolve() == owned


def test_refuses_to_overwrite_two_independent_roots(tmp_path):
    legacy, owned, cfg = setup(tmp_path)
    owned.mkdir()
    with pytest.raises(ValueError, match="both model roots"):
        MODULE.migrate(legacy, owned, cfg)
    assert (legacy / "weight").exists() and owned.is_dir()


def test_legacy_absolute_asset_paths_retarget_to_owned_root(tmp_path):
    assert loaders.resolve_model("loras", "/data/ComfyUI/models/loras/a.safetensors", str(tmp_path)) == str(tmp_path / "loras" / "a.safetensors")
    assert loaders.resolve_model("vae", "/custom/model.safetensors", str(tmp_path)) == "/custom/model.safetensors"
