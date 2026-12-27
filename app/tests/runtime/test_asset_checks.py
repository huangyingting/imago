import json
import os

import pytest

from model_fixtures import (
    KREA2_SHAPES,
    write_krea2_checkpoint,
    write_krea2_lora,
    write_model_root,
    write_weight_shapes,
)
from imago import asset_checks, loaders
from imago.backends.krea2 import loading as krea2_loading
from imago.comparisons import comparison_options
from imago.jobs import SubmittedJobQueue
from imago.job_requests import InvalidJobRequest
from imago.workflow_config import WorkflowConfig


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
def test_krea2_recognition_uses_headers_not_names_or_weight_data(tmp_path, prefix):
    path = write_weight_shapes(
        tmp_path / "unrelated-name.safetensors",
        {prefix + key: shape for key, shape in KREA2_SHAPES.items()},
    )
    assert krea2_loading.krea2_checkpoint_shapes(path)["first.weight"] == (6144, 64)


@pytest.mark.parametrize("shapes", [
    {"cap_embedder.0.weight": (1, 1)},
    {"txt_in.text_norm.weight": (1,)},
    {"blocks.0.attn.qknorm.qnorm.scale": (128,)},
    {**KREA2_SHAPES, "first.weight": (6144, 32)},
])
def test_foreign_unknown_and_wrong_shapes_are_not_assumed_krea2(tmp_path, shapes):
    path = write_weight_shapes(tmp_path / "krea2.safetensors", shapes)
    with pytest.raises(ValueError, match="Krea2"):
        krea2_loading.krea2_checkpoint_shapes(path)


def test_header_cache_invalidates_replaced_weights_with_same_size_and_mtime(tmp_path):
    path = write_krea2_checkpoint(tmp_path / "model.safetensors")
    assert krea2_loading.krea2_checkpoint_shapes(path)
    original = path.stat()
    replacement = tmp_path / "new.safetensors"
    with replacement.open("wb") as handle:
        handle.truncate(original.st_size)
    os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
    replacement.replace(path)
    with pytest.raises(ValueError, match="unreadable safetensors"):
        krea2_loading.krea2_checkpoint_shapes(path)


def test_catalog_does_not_offer_a_container_the_dit_loader_cannot_read(tmp_path):
    path = write_krea2_checkpoint(tmp_path / "model.pth")
    with pytest.raises(ValueError, match="safetensors container"):
        krea2_loading.krea2_checkpoint_shapes(path)


@pytest.mark.parametrize(("source", "down", "up"), [
    ("diffusion_model.first", ".lora_A.weight", ".lora_B.weight"),
    ("transformer.img_in", ".lora_A.weight", ".lora_B.weight"),
    ("lora_unet_first", ".lora_down.weight", ".lora_up.weight"),
])
def test_recognizes_all_supported_lora_key_layouts(tmp_path, source, down, up):
    path = write_weight_shapes(tmp_path / "adapter.safetensors", {
        source + down: (2, 64),
        source + up: (6144, 2),
        source + ".alpha": (),
    })
    krea2_loading.validate_krea2_lora(path)


def test_recognizes_supported_full_matrix_lokr(tmp_path):
    path = write_weight_shapes(tmp_path / "adapter.safetensors", {
        "diffusion_model.first.lokr_w1": (64, 8),
        "diffusion_model.first.lokr_w2": (96, 8),
    })
    krea2_loading.validate_krea2_lora(path)


@pytest.mark.parametrize("declaration", [
    {"compatibility": {"base_models": ["z_image"]}},
    {"compatibility": {"base_models": []}},
    {"compatibility": {"base_models": "krea2"}},
    {"compatibility": {"format": "dora"}},
    {"compatibility": {"format": []}},
    {"compatibility": {"targets": ["text_encoder"]}},
    {"compatibility": {"targets": ["dit", "text_encoder"]}},
])
def test_explicit_incompatible_or_malformed_metadata_is_rejected(declaration):
    with pytest.raises(ValueError, match="Krea 2|krea2"):
        asset_checks.validate_lora_metadata(declaration, required_family="krea2")


@pytest.mark.parametrize("field", ["families", "backends"])
def test_compatibility_declares_families_only_as_base_models(field):
    with pytest.raises(ValueError, match=f"unknown LoRA compatibility field: {field}"):
        asset_checks.lora_declared_families({"compatibility": {field: ["krea2"]}})


@pytest.mark.parametrize("shapes", [
    {},
    {"diffusion_model.first.lora_A.weight": (1, 64)},
    {"diffusion_model.first.lora_A.weight": (1, 64),
     "diffusion_model.first.lora_B.weight": (4096, 1)},
    {"diffusion_model.first.lora_A.weight": (2, 64),
     "diffusion_model.first.lora_B.weight": (6144, 1)},
    {"transformer.unknown.lora_A.weight": (1, 64),
     "transformer.unknown.lora_B.weight": (6144, 1)},
    {"diffusion_model.first.lora_A.weight": (1, 64),
     "diffusion_model.first.lora_B.weight": (6144, 1),
     "text_encoder.layer.lora_A.weight": (1, 64),
     "text_encoder.layer.lora_B.weight": (6144, 1)},
])
def test_rejects_empty_partial_foreign_and_mixed_adapters(tmp_path, shapes):
    path = write_weight_shapes(tmp_path / "krea2-adapter.safetensors", shapes)
    with pytest.raises(ValueError, match="Krea2|LoRA"):
        krea2_loading.validate_krea2_lora(path)


def _mixed_collection(root):
    directory = root / "loras/krea2/mixed"
    items = []
    for name, metadata in (
        ("compatible", {}),
        ("foreign", {"base_models": ["qwen_image"]}),
        ("wrong-backend", {"base_models": ["z_image"]}),
        ("unknown", {"base_models": ["krea2"]}),
    ):
        filename = name + "__v1.0.0.safetensors"
        write_krea2_lora(directory / filename)
        if name == "unknown":
            write_weight_shapes(directory / filename, {"not_a_lora": (1,)})
        items.append({
            "id": name, "label": name, "path": filename, "version": "1.0.0",
            "description": name, "default_strength": 1, "min_strength": 0,
            "max_strength": 2, "step": 0.05, "compatibility": metadata,
        })
    (directory / loaders.LORA_COLLECTION_MANIFEST).write_text(json.dumps({
        "schema": 1, "id": "mixed", "label": "Mixed", "kind": "style",
        "selection": "multiple", "description": "Mixed architectures", "items": items,
    }))
    return directory


def test_catalog_filters_models_and_loras_and_compare_uses_the_same_rules(tmp_path):
    root = tmp_path / "models"
    write_krea2_checkpoint(root / "diffusion_models/krea2/valid.safetensors")
    write_weight_shapes(root / "diffusion_models/krea2/foreign.safetensors", {"foreign": (1,)})
    _mixed_collection(root)
    assert loaders.installed_bundle_models("krea2", str(root)) == ["krea2/valid.safetensors"]
    collections = loaders.available_supported_lora_collections(str(root))
    assert collections == []

    # Now build a clean krea2 collection with valid + invalid tensor file (valid metadata)
    clean_dir = root / "loras/krea2/clean"
    write_krea2_lora(clean_dir / "good__v1.0.0.safetensors")
    write_weight_shapes(clean_dir / "bad__v1.0.0.safetensors", {"not_a_lora": (1,)})
    (clean_dir / loaders.LORA_COLLECTION_MANIFEST).write_text(json.dumps({
        "schema": 1, "id": "clean", "label": "Clean", "kind": "style",
        "selection": "multiple", "description": "Clean", "items": [
            {"id": "good", "label": "good", "path": "good__v1.0.0.safetensors", "version": "1.0.0",
             "description": "good", "default_strength": 1, "min_strength": 0, "max_strength": 2, "step": 0.05,
             "compatibility": {"base_models": ["krea2"]}},
            {"id": "bad", "label": "bad", "path": "bad__v1.0.0.safetensors", "version": "1.0.0",
             "description": "bad", "default_strength": 1, "min_strength": 0, "max_strength": 2, "step": 0.05,
             "compatibility": {"base_models": ["krea2"]}},
        ],
    }))
    collections = loaders.available_supported_lora_collections(str(root))
    assert [item["id"] for item in collections[0]["items"]] == ["good"]
    options = comparison_options(WorkflowConfig(model_root=str(root)))
    assert options["models"] == ["krea2/valid.safetensors"]
    assert [item["id"] for item in options["loras"]] == [
        "krea2/clean/good__v1.0.0.safetensors",
    ]


@pytest.mark.parametrize("name", ["foreign", "wrong-backend", "unknown"])
def test_manual_api_lora_selection_cannot_bypass_the_catalog(tmp_path, name):
    root = tmp_path / "models"
    write_model_root(root)
    _mixed_collection(root)
    base = WorkflowConfig(model_root=str(root), loras=[])
    with SubmittedJobQueue(tmp_path / "state") as queue:
        with pytest.raises(InvalidJobRequest, match="Krea2|krea2"):
            queue.submit({
                "prompt": "landscape",
                "params": {"loras": [{
                    "name": f"krea2/mixed/{name}__v1.0.0.safetensors",
                    "strength": 0.7, "triggers": [],
                }]},
            }, base)
        assert sum(queue.counts().values()) == 0


def test_manual_api_model_selection_rejects_unknown_architecture(tmp_path):
    root = tmp_path / "models"
    write_weight_shapes(root / "diffusion_models/krea2.safetensors", {"unknown": (1,)})
    with SubmittedJobQueue(tmp_path / "state") as queue:
        with pytest.raises(InvalidJobRequest, match="not a diffusion checkpoint any registered backend recognizes"):
            queue.submit({
                "prompt": "landscape", "params": {"model": "krea2.safetensors"},
            }, WorkflowConfig(model_root=str(root)))
        assert sum(queue.counts().values()) == 0


def test_default_recipe_rejects_incompatible_selection_without_mutation(tmp_path):
    from imago.recipes import InvalidRecipeRequest, RecipeStore

    root = tmp_path / "models"
    write_model_root(root)
    write_weight_shapes(root / "diffusion_models/foreign.safetensors", {"foreign": (1,)})
    config = WorkflowConfig(
        model_root=str(root), loras=[], run_seedvr2=False, run_blend=False,
    )
    store = RecipeStore(tmp_path / "state")
    store.initialize(config, "default")
    original = store.get_default()
    with pytest.raises(InvalidRecipeRequest, match="not a diffusion checkpoint any registered backend recognizes"):
        store.create({
            "name": "Foreign",
            "params": {**original.settings["params"], "model": "foreign.safetensors"},
            "enhancement": original.settings["enhancement"],
            "output": original.settings["output"],
        })
    assert store.get_default().recipe_id == original.recipe_id
