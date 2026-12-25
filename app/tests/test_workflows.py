"""Unit tests for declarative Studio Workflows, Recipe workflow binding, and independent Refine LoRAs."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from imago import composer_options
from imago.job_requests import InvalidJobRequest, JobEnhancement, JobLora
from imago.recipes import InvalidRecipeRequest, RecipeStore
from imago.workflow_config import WorkflowConfig
from imago.workflows import (
    DEFAULT_WORKFLOW_ID,
    WORKFLOW_IDS,
    available_studio_workflows,
    infer_recipe_workflow,
)
from model_fixtures import write_krea2_checkpoint, write_krea2_lora, write_model_root


def test_available_studio_workflows_filters_by_installed_families_and_capabilities():
    model_backends = {
        "krea2/krea2-moody-mix__v8-int8_convrot.safetensors": {
            "family": "krea2",
            "tasks": ["edit", "refine", "structure_control", "style_reference", "text_to_image", "visual_relay"],
            "reference_modes": [{"id": "identity"}, {"id": "style"}, {"id": "structure"}],
        },
        "moss_image/moss-moody-mix__v7.2-fp8.safetensors": {
            "family": "moss_image",
            "tasks": ["refine", "text_to_image"],
            "reference_modes": [],
        },
        "qwen_image/qwen-image-2.1__bf16.safetensors": {
            "family": "qwen_image",
            "tasks": ["edit", "refine", "text_to_image"],
            "reference_modes": [{"id": "instruction"}, {"id": "remove_background"}],
        },
    }
    models = list(model_backends)

    wfs = available_studio_workflows(
        models, model_backends, guidance_available=True
    )
    ids = [w["id"] for w in wfs]
    assert ids == [
        "text-to-image",
        "image-edit",
        "remove-background",
        "visual-guidance",
    ]
    by_id = {w["id"]: w for w in wfs}
    assert by_id["text-to-image"]["models"] == models
    assert by_id["image-edit"]["models"] == ["qwen_image/qwen-image-2.1__bf16.safetensors"]
    assert by_id["remove-background"]["forces_png"] is True
    assert by_id["remove-background"]["prompt_optional"] is True

    # Without identity / guidance models, those workflows are omitted cleanly.
    minimal = available_studio_workflows(
        ["qwen_image/qwen-image-2.1__bf16.safetensors"],
        model_backends,
        guidance_available=False,
    )
    assert [w["id"] for w in minimal] == ["text-to-image", "image-edit", "remove-background"]


def test_recipe_stores_and_infers_workflow(tmp_path: Path):
    model_root = tmp_path / "models"
    write_model_root(model_root)
    base = WorkflowConfig(
        model_root=str(model_root),
        loras=[],
        run_seedvr2=False,
        run_blend=False,
        device="cpu",
        dtype=torch.float32,
    )
    store = RecipeStore(tmp_path / "state")
    store.initialize(base, "default")
    original = store.get_default()
    assert original.workflow == DEFAULT_WORKFLOW_ID
    assert original.as_json()["workflow"] == "text-to-image"

    created = store.create({
        "name": "Edit Preset",
        "description": "Multi-image editing defaults",
        "workflow": "image-edit",
        "params": original.settings["params"],
        "enhancement": original.settings["enhancement"],
        "output": {"subdir": "", "format": "png"},
    })
    assert created.workflow == "image-edit"
    reloaded = RecipeStore(tmp_path / "state")
    assert next(r for r in reloaded.list() if r.recipe_id == created.recipe_id).workflow == "image-edit"

    with pytest.raises(InvalidRecipeRequest, match="unknown recipe workflow"):
        store.create({
            "name": "Bad WF",
            "workflow": "nonexistent-workflow",
            "params": original.settings["params"],
            "enhancement": original.settings["enhancement"],
            "output": {"subdir": "", "format": "png"},
        })

    assert infer_recipe_workflow({"params": {"visual_relay_mode": "fast"}}) == "visual-guidance"
    assert infer_recipe_workflow({"params": {}}) == "text-to-image"
    assert "remove-background" in WORKFLOW_IDS


def test_tiled_redraw_supports_independent_refine_loras_and_validates_against_refine_model(tmp_path: Path):
    model_root = tmp_path / "models"
    write_model_root(model_root)
    write_krea2_checkpoint(model_root / "diffusion_models/krea2/refine-krea.safetensors")
    write_krea2_lora(model_root / "loras/krea2/styles/detail__v1.0.0.safetensors")
    upscaler = model_root / "upscale_models/4x-UltraSharpV2_Lite.pth"
    upscaler.parent.mkdir(parents=True, exist_ok=True)
    upscaler.write_bytes(b"upscaler")

    base = WorkflowConfig(
        model_root=str(model_root),
        loras=[],
        run_seedvr2=False,
        run_blend=False,
        device="cpu",
        dtype=torch.float32,
    )
    enh = JobEnhancement.from_json(
        {
            "preset": "custom",
            "tiled_redraw": {
                "enabled": True,
                "model": "krea2/refine-krea.safetensors",
                "loras": [
                    {
                        "name": "krea2/styles/detail__v1.0.0.safetensors",
                        "strength": 0.65,
                        "triggers": [],
                    }
                ],
                "upscale_model": "4x-UltraSharpV2_Lite.pth",
                "upscale_by": 2.0,
                "steps": 2,
                "sampler": "euler",
                "scheduler": "simple",
                "denoise": 0.15,
                "traversal": "checkerboard",
                "seed": 42,
            },
        },
        base,
    )
    assert enh.tiled_redraw.loras == (
        JobLora("krea2/styles/detail__v1.0.0.safetensors", 0.65, ()),
    )
    serialized = enh.as_json()
    assert serialized["tiled_redraw"]["loras"] == [
        {
            "name": "krea2/styles/detail__v1.0.0.safetensors",
            "strength": 0.65,
            "triggers": [],
        }
    ]
    applied = enh.apply(base, validate_resources=True)
    assert applied.tiled_redraw_loras == (("krea2/styles/detail__v1.0.0.safetensors", 0.65),)

    # Reject LoRAs when the chosen refine model family does not support LoRAs (z_image).
    z_root = model_root / "diffusion_models/z_image/z-image-turbo__bf16.safetensors"
    z_root.parent.mkdir(parents=True, exist_ok=True)
    z_root.write_bytes(b"z")
    for rel in (
        "text_encoders/qwen3-4b__bf16.safetensors",
        "text_encoders/qwen3-4b.tokenizer.json",
        "vae/flux1-ae__f32.safetensors",
    ):
        p = model_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"stub")

    bad_enh = JobEnhancement.from_json(
        {
            "preset": "custom",
            "tiled_redraw": {
                "enabled": True,
                "model": "z_image/z-image-turbo__bf16.safetensors",
                "loras": [
                    {
                        "name": "krea2/styles/detail__v1.0.0.safetensors",
                        "strength": 0.5,
                        "triggers": [],
                    }
                ],
                "upscale_model": "4x-UltraSharpV2_Lite.pth",
                "upscale_by": 1.5,
                "steps": 4,
                "sampler": "euler",
                "scheduler": "simple",
                "denoise": 0.25,
                "traversal": "checkerboard",
                "seed": 42,
            },
        },
        base,
    )
    with pytest.raises(InvalidJobRequest, match="does not support LoRAs"):
        bad_enh.apply(base, validate_resources=True)


def test_http_options_publishes_workflows(tmp_path: Path):
    model_root = tmp_path / "models"
    write_model_root(model_root)
    cfg = WorkflowConfig(model_root=str(model_root), loras=[])
    opts = composer_options.build_composer_options(cfg)
    assert "workflows" in opts
    assert any(w["id"] == "text-to-image" for w in opts["workflows"])


def test_http_options_offer_redraw_sampling_the_redraw_models_take(tmp_path: Path):
    model_root = tmp_path / "models"
    write_model_root(model_root)
    opts = composer_options.build_composer_options(WorkflowConfig(model_root=str(model_root), loras=[]))
    enhancement = opts["enhancement"]
    backends = composer_options.expand_model_backends(opts)
    assert enhancement["refinement_models"]
    for key in ("samplers", "schedulers"):
        # Each redraw model's own list is published with the model.
        assert enhancement[key] == sorted(
            {name for model in enhancement["refinement_models"] for name in backends[model][key]}
        )
