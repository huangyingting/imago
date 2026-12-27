"""Production preflight and resource-error tests."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from model_fixtures import write_krea2_checkpoint, write_krea2_lora

from dataclasses import replace

from imago.backends.krea2 import assets as krea2_assets
from imago import validation, workflow
from imago.backends.krea2_contract import bundled_asset
from imago.profiles import CONFIG_SCHEMA
from imago.storage.disk import DiskBlobStore
from imago.cli import _configure_logging
from imago.loaders import LoraCatalogEntry
from imago.workflow_config import WorkflowConfig


def _minimal_model_root(tmp_path):
    files = (
        ("diffusion_models", "dit.safetensors"),
        ("text_encoders", "text.safetensors"),
        ("vae", "vae.safetensors"),
    )
    for directory, name in files:
        path = tmp_path / directory / name
        path.parent.mkdir(parents=True)
        if directory == "diffusion_models":
            write_krea2_checkpoint(path)
        else:
            path.touch()
    return WorkflowConfig(prompt_adherence_strength=0.0, 
        model_root=str(tmp_path),
        dit_model_name="dit.safetensors",
        text_encoder_model_name="text.safetensors",
        vae_name="vae.safetensors",
        loras=[],
        run_tiled_redraw=False,
        run_color_match=False,
        run_seedvr2=False,
        run_blend=False,
        save=False,
        device="cpu",
    )


def test_preflight_accepts_a_complete_minimal_configuration(tmp_path):
    validation.preflight(_minimal_model_root(tmp_path))


@pytest.mark.parametrize(
    ("black", "white", "message"),
    [
        (-0.1, 99.5, "black"),
        (5.1, 99.5, "black"),
        (0.5, 94.9, "white"),
        (0.5, 100.1, "white"),
    ],
)
def test_validation_rejects_destructive_tonal_balance_percentiles(
    tmp_path,
    black,
    white,
    message,
):
    cfg = _minimal_model_root(tmp_path)
    cfg.tonal_balance_black_percentile = black
    cfg.tonal_balance_white_percentile = white

    with pytest.raises(ValueError, match=message):
        validation.validate_settings(cfg)


@pytest.mark.parametrize("strength", [-0.1, 1.1, float("inf")])
def test_validation_rejects_invalid_final_cleanup_strength(tmp_path, strength):
    cfg = _minimal_model_root(tmp_path)
    cfg.final_cleanup_strength = strength

    with pytest.raises(ValueError, match="final-cleanup-strength"):
        validation.validate_settings(cfg)


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("restoration_mode", "unknown", "restoration-mode"),
        ("restoration_strength", -0.1, "restoration-strength"),
        ("restoration_strength", 1.1, "restoration-strength"),
    ],
)
def test_validation_rejects_invalid_restoration_settings(
    tmp_path,
    name,
    value,
    message,
):
    cfg = _minimal_model_root(tmp_path)
    setattr(cfg, name, value)

    with pytest.raises(ValueError, match=message):
        validation.validate_settings(cfg)


def test_preflight_requires_selected_neural_restoration_model(tmp_path):
    cfg = _minimal_model_root(tmp_path)
    cfg.restoration_mode = "scunet-real-psnr"

    with pytest.raises(
        FileNotFoundError,
        match=r"scunet-real-psnr restoration model not found: "
        r".*restoration_models/scunet_color_real_psnr.pth",
    ):
        validation.preflight(cfg)


def test_preflight_smart_sharpen_requires_no_checkpoint(tmp_path):
    cfg = _minimal_model_root(tmp_path)
    cfg.restoration_mode = "smart-sharpen"

    validation.preflight(cfg)


def test_preflight_reports_the_missing_model_and_resolved_path(tmp_path):
    cfg = _minimal_model_root(tmp_path)
    (tmp_path / "vae" / "vae.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match=r"image VAE not found: .*vae/vae.safetensors"):
        validation.preflight(cfg)


def test_preflight_rejects_output_path_escape_before_inference(tmp_path):
    cfg = _minimal_model_root(tmp_path / "models")
    cfg.save = True
    cfg.state_dir = str(tmp_path / "state")
    cfg.output_dir = str(tmp_path / "output")
    cfg.subdir = "../outside"
    with pytest.raises(ValueError, match="escapes its output root"):
        validation.preflight(cfg)


def test_preflight_creates_and_probes_the_resolved_output_destination(
    tmp_path, monkeypatch
):
    cfg = _minimal_model_root(tmp_path / "models")
    cfg.save = True
    cfg.state_dir = str(tmp_path / "state")
    cfg.output_dir = str(tmp_path / "output")
    cfg.subdir = "renders"
    cfg.filename = "daily/%width/image"
    probed = []
    original_put = DiskBlobStore.put

    def record_probe(store, key, *args, **kwargs):
        probed.append((store.root, key))
        return original_put(store, key, *args, **kwargs)

    monkeypatch.setattr(DiskBlobStore, "put", record_probe)

    validation.preflight(cfg)

    assert (tmp_path / "state").is_dir()
    width, _height = cfg.resolve_size()
    # The probe is a non-image object at the destination's key prefix in the
    # output directory's store, deleted again so no catalog lists it.
    ((root, key),) = probed
    assert root == tmp_path.resolve()
    assert key.startswith(f"output/renders/daily/{width}/imago-write-check-")
    assert key.endswith(".tmp")
    assert not (root / key).exists()


def test_service_preflight_leaves_no_probe_in_the_workspace_area(tmp_path):
    cfg = _minimal_model_root(tmp_path / "models")
    cfg.save = True
    cfg.service_mode = True
    cfg.state_dir = str(tmp_path / "state")
    workspace = tmp_path / "media" / "workspaces" / "owner"
    cfg.job_output_dir = str(workspace)
    cfg.output_dir = str(workspace / "batch" / "prompts")

    validation.preflight(cfg)

    assert (tmp_path / "state").is_dir()
    assert not [path for path in (tmp_path / "media").rglob("*") if path.is_file()]


def test_service_accepts_the_prompt_batch_directory_inside_the_workspace_area():
    # The node's prompt directory is the owner workspace's batch/prompts batch.
    validation.validate_settings(
        WorkflowConfig(
            service_mode=True,
            output_dir="media/workspaces/owner/batch/prompts",
            job_output_dir="media/workspaces/owner",
        )
    )


def test_mcp_service_requires_single_image_batches():
    with pytest.raises(
        ValueError,
        match="MCP service mode requires batch-size=1",
    ):
        validation.validate_settings(
            WorkflowConfig(
                service_mode=True,
                mcp_enabled=True,
                batch_size=2,
            )
        )
    validation.validate_settings(
        WorkflowConfig(
            service_mode=True,
            mcp_enabled=False,
            batch_size=2,
        )
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"batch_size": 0}, "batch-size must be between 1 and 8"),
        # Every path (CLI, TOML, recipes, restored snapshots) shares the
        # bounds the HTTP API publishes.
        ({"batch_size": 500}, "batch-size must be between 1 and 8"),
        ({"steps": 10_000}, "steps must be between 1 and 100"),
        ({"tiled_redraw_steps": 5000, "run_tiled_redraw": True}, "tiled-redraw-steps must be between 1 and 100"),
        ({"negative_guidance_steps": 101}, "negative-guidance-steps must be between 1 and 100"),
        ({"loras": [(f"lora-{index}.safetensors", 0.5) for index in range(17)]}, "at most 16 adapters"),
        ({"loras": [("a.safetensors", 10.5)]}, "LoRA 1 strength must be between -10 and 10"),
        ({"tiled_redraw_loras": (("a.safetensors", float("nan")),)}, "refine LoRA 1 strength must be between"),
        ({"tiled_redraw_loras": [("a.safetensors", 1.0)]}, "refine LoRAs must be a tuple"),
        ({"snapback": "no"}, "snapback must be true or false"),
        ({"magic_prompt": 1}, "magic-prompt must be true or false"),
        ({"reference_source_size": "x"}, "reference-source-size must be true or false"),
        ({"draft": None}, "draft must be true or false"),
        ({"width": 1024, "height": None}, "width and height must be configured together"),
        ({"width": 1025, "height": 1024}, "dimensions must be multiples of 8"),
        ({"quality": 101}, "quality must be between 1 and 100"),
        (
            {"tiled_redraw_denoise": 1.1, "run_tiled_redraw": True},
            "tiled-redraw-denoise must be between 0 and 1",
        ),
        (
            {"seed_variance_percent": 0},
            "seed-variance-percent must be greater than 0",
        ),
        (
            {"prompt_adherence_strength": 2.1},
            "prompt-adherence-strength must be between 0 and 2",
        ),
        (
            {"prompt_adherence_text_scale": 0.1},
            "prompt-adherence-text-scale must be between 0.25 and 4",
        ),
        (
            {"negative_guidance_strength": 1.1},
            "negative-guidance-strength must be between 0 and 1",
        ),
        (
            {"negative_guidance_steps": 0},
            "negative-guidance-steps must be between 1 and 100",
        ),
    ],
)
def test_settings_reject_invalid_values(changes, message):
    cfg = WorkflowConfig(**changes)
    with pytest.raises(ValueError, match=message):
        validation.validate_settings(cfg)


def _references(mode: str, *roles: str, **updates) -> WorkflowConfig:
    """A config using one of Krea 2's reference modes, then ``updates``."""
    cfg = WorkflowConfig(width=1408, height=1408, run_seedvr2=False, run_blend=False)
    cfg = cfg.with_references(mode, tuple((role, f"{role}.png", "") for role in roles))
    settings = {name: updates.pop(name) for name in dict(cfg.model_settings) if name in updates}
    return replace(cfg, **updates).with_settings(**settings)


def test_identity_mode_requires_its_subject_and_supported_stages():
    with pytest.raises(ValueError, match="exactly 1 'subject'"):
        validation.validate_settings(_references("identity", "scene"))
    with pytest.raises(ValueError, match="Identity Edit requires run-tiled-redraw=False"):
        validation.validate_settings(
            _references("identity", "subject", run_tiled_redraw=True)
        )


def test_a_reference_mode_takes_only_the_roles_it_declares():
    with pytest.raises(ValueError, match="does not take 'source' images"):
        validation.validate_settings(_references("identity", "subject", "source"))
    with pytest.raises(ValueError, match="does not offer the 'instruction' reference mode"):
        validation.validate_settings(_references("identity", "subject", reference_mode="instruction"))


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"batch_size": 2}, "batch-size=1"),
        ({"cfg": 2.0}, "CFG 1"),
        ({"prompt_adherence_strength": 0.5}, "prompt-adherence-strength=0.0"),
        ({"run_tiled_redraw": True}, "run-tiled-redraw=False"),
    ],
)
def test_visual_relay_rejects_unvalidated_combinations(updates, message):
    cfg = WorkflowConfig(**{
        "prompt_adherence_strength": 0.0,
        "visual_relay_mode": "fast",
        "run_seedvr2": False,
        "run_blend": False,
        **updates,
    })

    with pytest.raises(ValueError, match=message):
        validation.validate_settings(cfg)


def test_visual_relay_rejects_uploaded_references():
    with pytest.raises(ValueError, match="cannot be combined with uploaded references"):
        validation.validate_settings(_references("identity", "subject", visual_relay_mode="fast"))


def test_visual_relay_fidelity_is_an_atomic_identity_clean_reference_mode():
    cfg = WorkflowConfig(prompt_adherence_strength=0.0, 
        visual_relay_mode="fidelity",
        run_seedvr2=False,
        run_blend=False,
    ).with_settings(visual_relay_clean_reference_boost=0)

    with pytest.raises(ValueError, match="positive clean-reference boost"):
        validation.validate_settings(cfg)


def test_visual_relay_limits_direct_target_to_four_megapixels():
    cfg = WorkflowConfig(prompt_adherence_strength=0.0, 
        visual_relay_mode="fast",
        width=4096,
        height=4096,
        run_seedvr2=False,
        run_blend=False,
    )

    with pytest.raises(ValueError, match="4,300,000 pixels"):
        validation.validate_settings(cfg)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"batch_size": 2}, "batch-size=1"),
        ({"cfg": 2.0}, "CFG 1"),
        ({"visual_relay_mode": "fast"}, "visual relay"),
        (
            {
                "negative_guidance_strength": 0.2,
                "negative_prompt": "blur",
            },
            "negative-guidance-strength=0.0",
        ),
        ({"seed_variance_strength": 0.2}, "seed-variance-strength=0.0"),
        ({"prompt_adherence_strength": 0.2}, "prompt-adherence-strength=0.0"),
        ({"run_tiled_redraw": True}, "run-tiled-redraw=False"),
    ],
)
def test_structure_control_rejects_unsupported_combinations(updates, message):
    with pytest.raises(ValueError, match=message):
        validation.validate_settings(_references("structure", "structure", **updates))


@pytest.mark.parametrize("strength", [0, -0.1, 2.1])
def test_structure_control_rejects_out_of_range_strength(strength):
    with pytest.raises(ValueError, match="strength must be between 0.01 and 2"):
        validation.validate_settings(
            _references("structure", "structure", reference_strength=strength)
        )


def test_structure_control_rejects_unknown_variant():
    with pytest.raises(ValueError, match="variant must be one of: fast, fidelity"):
        validation.validate_settings(
            _references("structure", "structure", reference_variant="quality")
        )


def test_structure_control_fidelity_requires_clean_reference_boost():
    cfg = _references(
        "structure", "structure",
        reference_variant="fidelity", visual_relay_clean_reference_boost=0,
    )

    with pytest.raises(ValueError, match="positive clean-reference boost"):
        validation.validate_settings(cfg)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"workflow": "fast"}, "workflow=standard"),
        ({"steps": 9}, "steps=8"),
        ({"cfg": 2.0}, "cfg=1.0"),
        ({"batch_size": 2}, "batch-size=1"),
        (
            {"loras": [("creative.safetensors", 1.0)]},
            "explicitly compatible",
        ),
        ({"visual_relay_mode": "fast"}, "visual relay"),
        (
            {
                "negative_guidance_strength": 0.2,
                "negative_prompt": "blur",
            },
            "negative-guidance-strength=0.0",
        ),
        ({"seed_variance_strength": 0.2}, "seed-variance-strength=0.0"),
        ({"prompt_adherence_strength": 0.2}, "prompt-adherence-strength=0.0"),
        ({"run_tiled_redraw": True}, "run-tiled-redraw=False"),
    ],
)
def test_style_reference_rejects_unsupported_combinations(
    updates,
    message,
):
    with pytest.raises(ValueError, match=message):
        validation.validate_settings(_references("style", "style", **updates))


def test_style_reference_takes_one_or_two_images():
    with pytest.raises(ValueError, match="at most 2 'style'"):
        validation.validate_settings(_references("style", "style", "style", "style"))


def test_style_reference_accepts_one_catalogued_character(monkeypatch):
    character = "characters/portrait__v1.0.0.safetensors"
    monkeypatch.setattr(
        WorkflowConfig,
        "resolve_lora_catalog",
        lambda _cfg: {
            character: LoraCatalogEntry("character", False),
        },
    )
    cfg = WorkflowConfig(
        loras=[(character, 0.8)],
        run_seedvr2=False,
        run_blend=False,
    ).with_references("style", (("style", "style.png", ""),))

    validation.validate_settings(cfg)


def test_style_reference_rejects_two_catalogued_characters(monkeypatch):
    characters = (
        "characters/alice__v1.0.0.safetensors",
        "characters/bob__v1.0.0.safetensors",
    )
    monkeypatch.setattr(
        WorkflowConfig,
        "resolve_lora_catalog",
        lambda _cfg: {
            name: LoraCatalogEntry("character", False)
            for name in characters
        },
    )
    cfg = WorkflowConfig(
        loras=[(name, 0.8) for name in characters],
        run_seedvr2=False,
        run_blend=False,
    ).with_references("style", (("style", "style.png", ""),))

    with pytest.raises(ValueError, match="at most one"):
        validation.validate_settings(cfg)


def test_style_reference_accepts_explicitly_compatible_loras(monkeypatch):
    loras = (
        "human-controls/loraholic-hair__v1.0.0.safetensors",
        "image-controls/loraholic-brightness__v1.0.0.safetensors",
        "styles/loraholic-candid__v0.1.0.safetensors",
    )
    monkeypatch.setattr(
        WorkflowConfig,
        "resolve_lora_catalog",
        lambda _cfg: {
            name: LoraCatalogEntry(
                "style" if name.startswith("styles/") else "control",
                True,
            )
            for name in loras
        },
    )
    cfg = WorkflowConfig(
        loras=[(name, 1.0) for name in loras],
        run_seedvr2=False,
        run_blend=False,
    ).with_references("style", (("style", "style.png", ""),))

    validation.validate_settings(cfg)


def test_style_reference_policy_normalizes_inherited_generation_settings():
    cfg = WorkflowConfig(prompt_adherence_strength=0.0, 
        loras=[("creative.safetensors", 0.8)],
        workflow="fast",
        dit_model_name="krea2/moodyKrea2Mix_v50BF16.safetensors",
        sampler_name="er_sde",
        scheduler="beta",
        run_tiled_redraw=True,
        run_color_match=True,
    ).with_references("style", (("style", "style.png", ""),))

    validation.validate_settings(cfg)

    assert cfg.loras == []
    assert cfg.workflow == "standard"
    assert cfg.dit_model_name == "krea2/moodyKrea2Mix_v50BF16.safetensors"
    assert cfg.sampler_name == "er_sde"
    assert cfg.scheduler == "beta"
    assert cfg.steps == 8
    assert cfg.run_tiled_redraw is False
    assert cfg.run_color_match is False


def test_structure_control_limits_direct_target_to_four_megapixels():
    cfg = _references("structure", "structure", width=4096, height=4096)

    with pytest.raises(ValueError, match="4,300,000 pixels"):
        validation.validate_settings(cfg)


def test_depth_control_accepts_all_krea2_precisions_and_rejects_non_krea2(tmp_path):
    bf16 = tmp_path / "bf16.safetensors"
    int8 = tmp_path / "int8.safetensors"
    fp8 = tmp_path / "fp8.safetensors"
    non_krea = tmp_path / "other.safetensors"
    save_file(
        {
            "model.diffusion_model.first.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
            "model.diffusion_model.blocks.0.attn.wq.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
        },
        bf16,
    )
    save_file(
        {
            "model.diffusion_model.first.weight": torch.zeros(4, 4, dtype=torch.float32),
            "model.diffusion_model.blocks.0.attn.wq.weight": torch.zeros(4, 4, dtype=torch.int8),
        },
        int8,
    )
    save_file(
        {
            "model.diffusion_model.first.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
            "model.diffusion_model.blocks.0.attn.wq.weight": torch.zeros(4, 4, dtype=torch.float8_e4m3fn),
        },
        fp8,
    )
    save_file({"transformer.proj.weight": torch.zeros(4, 4)}, non_krea)

    krea2_assets._validate_depth_control_dit_weights(bf16)
    krea2_assets._validate_depth_control_dit_weights(int8)
    krea2_assets._validate_depth_control_dit_weights(fp8)
    with pytest.raises(ValueError, match="Krea 2 DiT checkpoint"):
        krea2_assets._validate_depth_control_dit_weights(non_krea)


def test_enhancement_stage_dependencies_are_explicit():
    with pytest.raises(ValueError, match="ColorMatch requires tiled redraw"):
        validation.validate_settings(
            WorkflowConfig(run_tiled_redraw=False, run_color_match=True)
        )
    with pytest.raises(ValueError, match="blend requires SeedVR2"):
        validation.validate_settings(
            WorkflowConfig(run_seedvr2=False, run_blend=True)
        )


def test_settings_reject_config_schema_v1():
    with pytest.raises(ValueError, match=f"config-schema must be {CONFIG_SCHEMA}"):
        validation.validate_settings(WorkflowConfig(config_schema=1))


def _edit_preflight_config(tmp_path):
    cfg = _minimal_model_root(tmp_path)
    source = tmp_path / "source.png"
    source.touch()
    lora = tmp_path / "loras" / bundled_asset("identity")
    lora.parent.mkdir(parents=True)
    write_krea2_lora(lora)
    cfg = replace(cfg, width=1408, height=1408).with_references(
        "identity", (("subject", str(source), ""),),
    )
    return cfg, tmp_path / "text_encoders" / "text.safetensors"


def test_edit_preflight_requires_vision_weights_and_identity_lora(tmp_path):
    cfg, text_encoder = _edit_preflight_config(tmp_path)
    save_file(
        {"model.language_model.embed_tokens.weight": torch.zeros(1)},
        text_encoder,
    )

    with pytest.raises(ValueError, match="with vision weights"):
        validation.preflight(cfg)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_edit_preflight_accepts_compute_dtype_vision_weights(tmp_path, dtype):
    cfg, text_encoder = _edit_preflight_config(tmp_path)
    save_file(
        {"model.visual.layer.weight": torch.zeros(1, dtype=dtype)},
        text_encoder,
    )

    validation.preflight(cfg)


def _int8_visual_state():
    marker = torch.tensor(
        list(json.dumps({
            "format": "int8_tensorwise",
            "convrot": True,
            "convrot_groupsize": 4,
        }).encode()),
        dtype=torch.uint8,
    )
    prefix = "model.visual.blocks.0.attn.qkv"
    return {
        f"{prefix}.weight": torch.ones(4, 4, dtype=torch.int8),
        f"{prefix}.weight_scale": torch.ones(4, 1),
        f"{prefix}.comfy_quant": marker,
    }


def _fp8_visual_state():
    prefix = "model.visual.blocks.1.attn.qkv"
    return {
        f"{prefix}.weight": torch.ones(
            4,
            4,
            dtype=torch.float8_e4m3fn,
        ),
        f"{prefix}.weight_scale": torch.tensor(0.125),
    }


@pytest.mark.parametrize("kind", ["int8", "fp8", "mixed"])
def test_edit_preflight_rejects_quantized_vision_weights(tmp_path, kind):
    if kind != "int8" and not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("PyTorch build has no float8 dtype")
    cfg, text_encoder = _edit_preflight_config(tmp_path)
    state = _int8_visual_state() if kind != "fp8" else {}
    if kind != "int8":
        state.update(_fp8_visual_state())
    save_file(state, text_encoder)

    with pytest.raises(
        ValueError,
        match=(
            "grounded editing currently requires compute-dtype "
            "Qwen vision weights"
        ),
    ):
        validation.preflight(cfg)


def test_cuda_device_fails_before_model_loading_when_cuda_is_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(validation.DeviceConfigurationError, match="CUDA is unavailable"):
        validation.validate_device("cuda")


def test_negative_guidance_accepts_prompt_style_negative_append_without_manual_negative():
    # A prompt style with a negative_append satisfies early negative guidance
    # even when the user leaves negative_prompt empty.
    cfg = WorkflowConfig(
        negative_prompt="",
        prompt_style="director-wong-kar-wai",
        negative_guidance_strength=0.15,
        negative_guidance_steps=5,
        run_seedvr2=False,
        run_blend=False,
    )
    validation.validate_settings(cfg)

    with pytest.raises(ValueError, match="requires a negative prompt"):
        validation.validate_settings(
            replace(cfg, prompt_style="off")
        )


def test_stage_oom_has_actionable_batch_and_resolution_context():
    cfg = WorkflowConfig(batch_size=4, run_seedvr2=False, device="cpu")
    with pytest.raises(
        workflow.PipelineOutOfMemoryError,
        match=r"base_sample.*batch-size=4.*base-resolution=1024x768.*reduce batch-size",
    ):
        with workflow._stage({}, "base_sample", cfg, 1024, 768):
            raise torch.cuda.OutOfMemoryError("allocation failed")


def test_file_logging_records_context_and_filters_by_level(tmp_path):
    path = tmp_path / "logs" / "app.log"
    root = logging.getLogger()
    try:
        _configure_logging("INFO", False, str(path))
        logger = logging.getLogger("imago.test")
        logger.debug("hidden detail")
        logger.warning("actionable warning")
        for handler in root.handlers:
            handler.flush()
        text = path.read_text()
        assert "WARNING [imago.test] actionable warning" in text
        assert "hidden detail" not in text
    finally:
        for handler in root.handlers:
            handler.close()
        root.handlers.clear()


def test_capability_probes_ignore_the_current_recipes_features(tmp_path):
    """A recipe with prompt adherence, a batch and tiled redraw on still offers
    visual relay: the user turns those off when they pick it."""
    from imago import depth_estimation

    config = WorkflowConfig(model_root=str(tmp_path), width=1_024, height=1_024)
    write_krea2_checkpoint(tmp_path / "diffusion_models" / config.dit_model_name)
    control_model = tmp_path / "controlnet" / bundled_asset("depth_control")
    control_model.parent.mkdir(parents=True)
    control_model.touch()
    depth_model = tmp_path / "depth_anything" / bundled_asset("depth_estimator")
    depth_model.mkdir(parents=True)
    for name in depth_estimation.DEPTH_MODEL_FILES:
        (depth_model / name).touch()
    text_encoder = tmp_path / "text_encoders" / config.text_encoder_model_name
    text_encoder.parent.mkdir(parents=True)
    save_file({"model.visual.layer.weight": torch.zeros(1, dtype=torch.bfloat16)}, text_encoder)
    recipe = replace(
        config, prompt_adherence_strength=0.5, prompt_adherence_text_scale=1.5,
        batch_size=2, run_tiled_redraw=True, loras=[("missing.safetensors", 1.0)],
    )

    with pytest.raises(ValueError, match="requires batch-size=1"):
        validation.validate_reference_models(replace(recipe, visual_relay_mode="fast"))
    assert validation.visual_relay_available(recipe, config.dit_model_name, "fast")
    assert not validation.visual_relay_available(recipe, config.dit_model_name, "fidelity")
