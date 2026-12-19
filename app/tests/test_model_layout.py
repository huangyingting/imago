"""Unit tests for canonical family model layout and the migration script."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from imago.model_layout import (
    family_from_model_path,
    filter_decode_vaes,
    parse_checkpoint_display,
    vae_latent_arch,
)
from model_fixtures import write_krea2_checkpoint, write_krea2_lora


def _load_migrator():
    script = Path(__file__).resolve().parents[2] / "infra" / "scripts" / "migrate-model-layout.py"
    spec = importlib.util.spec_from_file_location("migrate_model_layout", script)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_model_layout_helpers():
    assert family_from_model_path("moss_image/moss-moody-mix__v7.2-fp8.safetensors") == "moss_image"
    assert family_from_model_path("unknown/foo.safetensors") is None
    assert family_from_model_path("flat.safetensors") is None

    assert vae_latent_arch("qwen-image-16ch__bf16.safetensors") == "krea2_16ch"
    assert vae_latent_arch("wan2.1-vae__f16.pth") == "krea2_16ch"
    assert vae_latent_arch("flux2-vae__f32.safetensors") == "flux2_32ch"
    assert vae_latent_arch("qwen-image-64ch-rgba__f32.safetensors") == "qwen_image_64ch_rgba"
    assert vae_latent_arch("flux1-ae__f32.safetensors") == "flux1_16ch"

    vaes = [
        "flux1-ae__f32.safetensors",
        "flux2-vae__f32.safetensors",
        "qwen-image-16ch__bf16.safetensors",
        "wan2.1-vae__f16.pth",
    ]
    assert filter_decode_vaes(vaes, "krea2_16ch") == [
        "qwen-image-16ch__bf16.safetensors",
        "wan2.1-vae__f16.pth",
    ]
    assert filter_decode_vaes(vaes, "flux2_32ch") == ["flux2-vae__f32.safetensors"]

    label, badge = parse_checkpoint_display("moss_image/moss-moody-mix__v7.2-fp8.safetensors")
    assert label == "Moody Mix"
    assert badge == "V7.2 · FP8"

    label2, badge2 = parse_checkpoint_display("krea2/krea2-moody-mix__v8-int8_convrot.safetensors")
    assert label2 == "Moody Mix"
    assert badge2 == "V8 · INT8"


def test_migration_script_apply_idempotency_and_verify(tmp_path: Path):
    migrator = _load_migrator()
    root = tmp_path / "models"
    state = tmp_path / "state"
    state.mkdir()

    write_krea2_checkpoint(root / "diffusion_models" / "Moody-Krea-Mix-v8_00001__clean-int8_convrot.safetensors")
    write_krea2_checkpoint(root / "diffusion_models" / "custom_local_krea.safetensors")
    (root / "text_encoders").mkdir(parents=True)
    (root / "text_encoders" / "qwen3vl_4b_bf16.safetensors").write_bytes(b"te")
    (root / "vae").mkdir(parents=True)
    (root / "vae" / "qwen_image_vae.safetensors").write_bytes(b"vae")
    (root / "controlnet").mkdir(parents=True)
    (root / "controlnet" / "krea2-depth-control-lora__21889413.safetensors").write_bytes(b"cn")
    (root / "loras" / "_internal").mkdir(parents=True)
    (root / "loras" / "_internal" / "conradlocke-identity-edit__v1.2.0.safetensors").write_bytes(b"id")
    write_krea2_lora(root / "loras" / "styles" / "v0id-krea2__v1.0.0.safetensors")
    (root / "loras" / "styles" / ".imago-collection.json").write_text(json.dumps({"schema": 1, "id": "styles", "items": []}))
    (root / "loras" / "moss-styles").mkdir(parents=True)
    (root / "loras" / "moss-styles" / "moss-cinematic-photography__v1.0.0.safetensors").write_bytes(b"moss")

    recipes_path = state / "recipes.json"
    recipes_path.write_text(json.dumps({
        "version": 1,
        "recipes": [{
            "id": "r1",
            "name": "KREA2",
            "params": {
                "model": "Moody-Krea-Mix-v8_00001__clean-int8_convrot.safetensors",
                "decode_vae": "qwen_image_vae.safetensors",
                "loras": [{"name": "styles/v0id-krea2__v1.0.0.safetensors", "strength": 0.75, "triggers": []}],
            },
        }],
    }))
    toml_path = tmp_path / "imago.toml"
    toml_path.write_text('dit-model = "Moody-Krea-Mix-v8_00001__clean-int8_convrot.safetensors"\n')

    # Apply + verify
    rc = migrator.main([
        "--model-root", str(root),
        "--imago-config", str(toml_path),
        "--state-dir", str(state),
        "--apply", "--verify",
    ])
    assert rc == 0
    assert (root / "diffusion_models/krea2/krea2-moody-mix__v8-int8_convrot.safetensors").is_file()
    assert (root / "diffusion_models/krea2/custom_local_krea.safetensors").is_file()
    assert (root / "text_encoders/qwen3-vl-4b__bf16.safetensors").is_file()
    assert (root / "vae/qwen-image-16ch__bf16.safetensors").is_file()
    assert (root / "controlnet/krea2/krea2-depth-control-lora__21889413.safetensors").is_file()
    assert (root / "loras/_internal/krea2/conradlocke-identity-edit__v1.2.0.safetensors").is_file()
    assert (root / "loras/krea2/styles/v0id-krea2__v1.0.0.safetensors").is_file()
    assert (root / "loras/moss_image/styles/moss-cinematic-photography__v1.0.0.safetensors").is_file()

    migrated_recipes = json.loads(recipes_path.read_text())
    p = migrated_recipes["recipes"][0]["params"]
    assert p["model"] == "krea2/krea2-moody-mix__v8-int8_convrot.safetensors"
    assert p["decode_vae"] == "qwen-image-16ch__bf16.safetensors"
    assert p["loras"][0]["name"] == "krea2/styles/v0id-krea2__v1.0.0.safetensors"
    assert '"krea2/krea2-moody-mix__v8-int8_convrot.safetensors"' in toml_path.read_text()

    # Re-running is idempotent and still passes --verify
    rc2 = migrator.main([
        "--model-root", str(root),
        "--imago-config", str(toml_path),
        "--state-dir", str(state),
        "--apply", "--verify",
    ])
    assert rc2 == 0
