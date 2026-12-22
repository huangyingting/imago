"""The generated bundle catalog and the generator that builds it."""

from __future__ import annotations

import json

import pytest

from imago.bundles import BUNDLES_PATH, PROVISIONING_MANIFEST, generate, render


def test_shipped_bundle_catalog_matches_the_provisioning_manifest():
    assert BUNDLES_PATH.read_text(encoding="utf-8") == render(
        PROVISIONING_MANIFEST.read_text(encoding="utf-8")
    ), (
        "backend/imago/model_bundles.json is stale; run "
        "`.venv/bin/python -m imago.bundles --write` from app/"
    )


def test_bundle_generator_rejects_unknown_assets_and_missing_roles():
    with pytest.raises(ValueError, match="unknown asset"):
        generate("""
model_bundles:
  - id: missing
    name: Missing
    model: missing
    backend: custom
    family: custom
    required_roles: [dit]
    components:
      - {role: dit, asset: diffusion_models/arbitrary}
""")
    with pytest.raises(ValueError, match="lacks text_encoder"):
        generate("""
comfyui_model_assets:
  - destination: diffusion_models/dit.safetensors
    size_bytes: 1
    sha256: pinned
model_bundles:
  - id: incomplete
    name: Incomplete
    model: incomplete
    backend: custom
    family: custom
    required_roles: [dit, text_encoder]
    components:
      - {role: dit, asset: diffusion_models/dit.safetensors}
""")


def test_catalog_model_ids_are_required_unique_and_independent_of_checkpoint_paths():
    manifest = {
        "comfyui_model_assets": [{
            "destination": "diffusion_models/shared.safetensors",
            "size_bytes": 1, "sha256": "pinned",
        }],
        "model_bundles": [{
            "id": f"variant-{index}", "name": model, "model": model,
            "backend": "custom", "family": "custom", "required_roles": ["dit"],
            "components": [{"role": "dit", "asset": "diffusion_models/shared.safetensors"}],
        } for index, model in enumerate(("base", "adapted"))],
    }
    catalog = generate(json.dumps(manifest))
    assert [bundle["model"] for bundle in catalog["bundles"]] == ["base", "adapted"]
    assert all(
        bundle["components"][0]["asset"] == "diffusion_models/shared.safetensors"
        for bundle in catalog["bundles"]
    )
    manifest["model_bundles"][1]["model"] = "base"
    with pytest.raises(ValueError, match="duplicate model ID"):
        generate(json.dumps(manifest))
    del manifest["model_bundles"][1]["model"]
    with pytest.raises(ValueError, match="non-empty model ID"):
        generate(json.dumps(manifest))


def test_bundle_default_loras_name_declared_lora_assets():
    manifest = {
        "comfyui_model_assets": [{
            "destination": "diffusion_models/base.safetensors", "size_bytes": 1, "sha256": "pinned",
        }],
        "lora_assets": [{
            "destination": "loras/custom/style.safetensors", "size_bytes": 1, "sha256": "pinned",
        }],
        "model_bundles": [{
            "id": "styled", "name": "Styled", "model": "styled", "backend": "custom",
            "family": "custom", "required_roles": ["dit"],
            "components": [{"role": "dit", "asset": "diffusion_models/base.safetensors"}],
            "loras": [{"name": "custom/style.safetensors", "strength": 0.5}],
        }],
    }
    catalog = generate(json.dumps(manifest))
    assert catalog["bundles"][0]["loras"] == [{"name": "custom/style.safetensors", "strength": 0.5}]
    manifest["model_bundles"][0]["loras"][0]["name"] = "custom/missing.safetensors"
    with pytest.raises(ValueError, match="unknown LoRA"):
        generate(json.dumps(manifest))
