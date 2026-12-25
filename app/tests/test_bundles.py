"""The generated bundle catalog and the generator that builds it."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from imago import bundles
from imago.bundles import BUNDLES_PATH, PROVISIONING_MANIFEST, generate, render


@pytest.fixture
def custom_backend(monkeypatch):
    """A ``custom`` backend whose bundles need only a DiT, next to the real ones."""
    real = bundles.descriptor_for
    monkeypatch.setattr(
        bundles, "descriptor_for",
        lambda backend: SimpleNamespace(required_roles=("dit",)) if backend == "custom" else real(backend),
    )


def test_shipped_bundle_catalog_matches_the_provisioning_manifest():
    assert BUNDLES_PATH.read_text(encoding="utf-8") == render(
        PROVISIONING_MANIFEST.read_text(encoding="utf-8")
    ), (
        "backend/imago/model_bundles.json is stale; run "
        "`.venv/bin/python -m imago.bundles --write` from app/"
    )


def test_bundle_generator_rejects_unknown_assets_and_missing_roles(custom_backend):
    with pytest.raises(ValueError, match="unknown asset"):
        generate("""
model_bundles:
  - id: missing
    name: Missing
    model: missing
    backend: custom
    family: custom
    components:
      - {role: dit, asset: diffusion_models/arbitrary}
""")
    # The roles a bundle must name are its backend's.
    with pytest.raises(ValueError, match="lacks text_encoder"):
        generate("""
model_assets:
  - destination: diffusion_models/dit.safetensors
    size_bytes: 1
    sha256: pinned
model_bundles:
  - id: incomplete
    name: Incomplete
    model: incomplete
    backend: krea2
    family: krea2
    components:
      - {role: dit, asset: diffusion_models/dit.safetensors}
""")


def test_catalog_model_ids_are_required_unique_and_independent_of_checkpoint_paths(custom_backend):
    manifest = {
        "model_assets": [{
            "destination": "diffusion_models/shared.safetensors",
            "size_bytes": 1, "sha256": "pinned",
        }],
        "model_bundles": [{
            "id": f"variant-{index}", "name": model, "model": model,
            "backend": "custom", "family": "custom",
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


def test_bundle_default_loras_name_declared_lora_assets(custom_backend):
    manifest = {
        "model_assets": [{
            "destination": "diffusion_models/base.safetensors", "size_bytes": 1, "sha256": "pinned",
        }],
        "lora_assets": [{
            "destination": "loras/custom/style.safetensors", "size_bytes": 1, "sha256": "pinned",
        }],
        "model_bundles": [{
            "id": "styled", "name": "Styled", "model": "styled", "backend": "custom",
            "family": "custom",
            "components": [{"role": "dit", "asset": "diffusion_models/base.safetensors"}],
            "loras": [{"name": "custom/style.safetensors", "strength": 0.5}],
        }],
    }
    catalog = generate(json.dumps(manifest))
    assert catalog["bundles"][0]["loras"] == [{"name": "custom/style.safetensors", "strength": 0.5}]
    manifest["model_bundles"][0]["loras"][0]["name"] = "custom/missing.safetensors"
    with pytest.raises(ValueError, match="unknown LoRA"):
        generate(json.dumps(manifest))


def test_catalog_publishes_the_training_profile_of_each_family_with_a_bundle():
    from imago.backends.registry import registered_descriptors

    catalog = json.loads(BUNDLES_PATH.read_text(encoding="utf-8"))
    bundle_backends = {bundle["backend"] for bundle in catalog["bundles"]}
    trained = {
        descriptor.family: descriptor
        for descriptor in registered_descriptors()
        if descriptor.training is not None and descriptor.backend_id in bundle_backends
    }
    assert trained and set(catalog["training"]) == set(trained)
    for family, descriptor in trained.items():
        published = catalog["training"][family]
        assert published["backend"] == descriptor.backend_id
        assert published["bundle"] == next(
            bundle["id"] for bundle in catalog["bundles"] if bundle["backend"] == descriptor.backend_id
        )
        # Configuration templates reach the trainers in their declared order.
        for trainer, declared in zip(published["trainers"], descriptor.training.trainers, strict=True):
            assert list(trainer["settings"]) == list(declared.settings)
            for name, value in declared.settings.items():
                if isinstance(value, dict):
                    assert list(trainer["settings"][name]) == list(value)


def test_a_family_trains_only_adapters_its_lora_validation_accepts():
    from dataclasses import replace

    from imago.backends.descriptors import BUILTIN_DESCRIPTORS
    from imago.backends.training import TrainedAdapter

    descriptor = next(item for item in BUILTIN_DESCRIPTORS.values() if item.training is not None)
    profile = descriptor.training
    with pytest.raises(ValueError, match="does not load"):
        replace(descriptor, training=replace(profile, adapter=TrainedAdapter("unknown", "x.")))
    with pytest.raises(ValueError, match="more than the DiT"):
        replace(descriptor, training=replace(
            profile, adapter=replace(profile.adapter, targets=("dit", "text_encoder")),
        ))
