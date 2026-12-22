"""Production preflight and resource-error tests."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from model_fixtures import write_krea2_checkpoint, write_krea2_lora

from imago import validation, workflow
from imago.cli import _configure_logging
from imago.loaders import LoraCatalogEntry
from imago.workflow import WorkflowConfig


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
    return WorkflowConfig(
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
    with pytest.raises(ValueError, match="escapes output-dir"):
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
    original = validation.tempfile.NamedTemporaryFile

    def record_probe(*args, **kwargs):
        probed.append(Path(kwargs["dir"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(validation.tempfile, "NamedTemporaryFile", record_probe)

    validation.preflight(cfg)

    assert (tmp_path / "state").is_dir()
    width, _height = cfg.resolve_size()
    destination = tmp_path / "output" / "renders" / "daily" / str(width)
    assert destination.is_dir()
    assert probed[-1] == destination


def test_service_preflight_creates_separate_job_output_root(tmp_path):
    cfg = _minimal_model_root(tmp_path / "models")
    cfg.save = True
    cfg.service_mode = True
    cfg.state_dir = str(tmp_path / "state")
    cfg.output_dir = str(tmp_path / "source-output")
    cfg.job_output_dir = str(tmp_path / "job-output")

    validation.preflight(cfg)

    assert (tmp_path / "source-output").is_dir()
    assert (tmp_path / "job-output").is_dir()


@pytest.mark.parametrize(
    ("source", "jobs"),
    [
        ("output", "output"),
        ("output", "output/jobs"),
        ("output/source", "output"),
    ],
)
def test_service_rejects_overlapping_output_roots(source, jobs):
    with pytest.raises(ValueError, match="separate, non-overlapping"):
        validation.validate_settings(
            WorkflowConfig(
                service_mode=True,
                output_dir=source,
                job_output_dir=jobs,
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
        ({"batch_size": 0}, "batch-size must be greater than zero"),
        ({"width": 1024, "height": None}, "width and height must be configured together"),
        ({"width": 1025, "height": 1024}, "width and height must be multiples of 8"),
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
            "negative-guidance-steps must be greater than zero",
        ),
    ],
)
def test_settings_reject_invalid_values(changes, message):
    cfg = WorkflowConfig(**changes)
    with pytest.raises(ValueError, match=message):
        validation.validate_settings(cfg)


def test_edit_settings_require_subject_image_and_supported_stages():
    with pytest.raises(
        ValueError,
        match="edit-scene-image requires edit-subject-image",
    ):
        validation.validate_settings(
            WorkflowConfig(edit_scene_image="scene.jpg")
        )
    with pytest.raises(
        ValueError,
        match="tiled redraw is not supported",
    ):
        validation.validate_settings(
            WorkflowConfig(
                edit_subject_image="subject.jpg",
                run_tiled_redraw=True,
            )
        )


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"batch_size": 2}, "batch-size=1"),
        ({"cfg": 2.0}, "cfg=1"),
        ({"prompt_adherence_strength": 0.5}, "prompt adherence"),
        ({"run_tiled_redraw": True}, "does not support tiled redraw"),
        ({"edit_subject_image": "subject.png"}, "uploaded Identity Edit"),
    ],
)
def test_visual_relay_rejects_unvalidated_combinations(updates, message):
    cfg = WorkflowConfig(
        visual_relay_mode="fast",
        run_seedvr2=False,
        run_blend=False,
        **updates,
    )

    with pytest.raises(ValueError, match=message):
        validation.validate_settings(cfg)


def test_visual_relay_fidelity_is_an_atomic_identity_clean_reference_mode():
    cfg = WorkflowConfig(
        visual_relay_mode="fidelity",
        visual_relay_clean_reference_boost=0,
        run_seedvr2=False,
        run_blend=False,
    )

    with pytest.raises(ValueError, match="positive clean-reference boost"):
        validation.validate_settings(cfg)


def test_visual_relay_limits_direct_target_to_four_megapixels():
    cfg = WorkflowConfig(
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
        ({"cfg": 2.0}, "cfg=1"),
        ({"visual_relay_mode": "fast"}, "visual relay"),
        ({"edit_subject_image": "subject.png"}, "Identity Edit"),
        (
            {
                "negative_guidance_strength": 0.2,
                "negative_prompt": "blur",
            },
            "negative-conditioning",
        ),
        ({"seed_variance_strength": 0.2}, "seed variance"),
        ({"prompt_adherence_strength": 0.2}, "prompt adherence"),
        ({"anatomy_review": True}, "anatomy review"),
        ({"run_tiled_redraw": True}, "tiled redraw"),
    ],
)
def test_structure_control_rejects_unsupported_combinations(updates, message):
    cfg = WorkflowConfig(
        structure_control_image="reference.png",
        run_seedvr2=False,
        run_blend=False,
        **updates,
    )

    with pytest.raises(ValueError, match=message):
        validation.validate_settings(cfg)


@pytest.mark.parametrize("strength", [0, -0.1, 2.1])
def test_structure_control_rejects_out_of_range_strength(strength):
    with pytest.raises(ValueError, match="greater than 0 and at most 2"):
        validation.validate_settings(
            WorkflowConfig(structure_control_strength=strength)
        )


def test_structure_control_rejects_unknown_mode():
    with pytest.raises(ValueError, match="fast or fidelity"):
        validation.validate_settings(
            WorkflowConfig(structure_control_mode="quality")
        )


def test_structure_control_fidelity_requires_clean_reference_boost():
    cfg = WorkflowConfig(
        structure_control_image="reference.png",
        structure_control_mode="fidelity",
        visual_relay_clean_reference_boost=0,
        run_seedvr2=False,
        run_blend=False,
    )

    with pytest.raises(ValueError, match="positive clean-reference boost"):
        validation.validate_settings(cfg)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        (
            {"style_reference_images": ("one.png", "two.png", "three.png")},
            "one or two",
        ),
        ({"performance_mode": "fast"}, "Standard performance"),
        ({"variation_mode": "explore"}, "Stable variation"),
        ({"steps": 9}, "exactly 8 steps"),
        ({"cfg": 2.0}, "CFG 1"),
        ({"batch_size": 2}, "batch-size=1"),
        (
            {"loras": [("creative.safetensors", 1.0)]},
            "explicitly compatible",
        ),
        ({"visual_relay_mode": "fast"}, "visual relay"),
        ({"edit_subject_image": "subject.png"}, "Identity Edit"),
        ({"structure_control_image": "depth.png"}, "structure control"),
        (
            {
                "negative_guidance_strength": 0.2,
                "negative_prompt": "blur",
            },
            "negative-conditioning",
        ),
        ({"seed_variance_strength": 0.2}, "seed variance"),
        ({"prompt_adherence_strength": 0.2}, "prompt adherence"),
        ({"anatomy_review": True}, "anatomy review"),
        ({"run_tiled_redraw": True}, "tiled redraw"),
    ],
)
def test_style_reference_rejects_unsupported_combinations(
    updates,
    message,
):
    values = {
        "style_reference_images": ("style.png",),
        "steps": 8,
        "cfg": 1.0,
        "loras": [],
        "run_seedvr2": False,
        "run_blend": False,
        **updates,
    }

    with pytest.raises(ValueError, match=message):
        validation.validate_settings(WorkflowConfig(**values))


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
        style_reference_images=("style.png",),
        steps=8,
        cfg=1.0,
        loras=[(character, 0.8)],
        run_seedvr2=False,
        run_blend=False,
    )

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
        style_reference_images=("style.png",),
        steps=8,
        cfg=1.0,
        loras=[(name, 0.8) for name in characters],
        run_seedvr2=False,
        run_blend=False,
    )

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
        style_reference_images=("style.png",),
        steps=8,
        cfg=1.0,
        loras=[(name, 1.0) for name in loras],
        run_seedvr2=False,
        run_blend=False,
    )

    validation.validate_settings(cfg)


def test_style_reference_policy_normalizes_inherited_generation_settings():
    cfg = WorkflowConfig(
        loras=[("creative.safetensors", 0.8)],
        performance_mode="fast",
        variation_mode="stable",
        dit_model_name="krea2/moodyKrea2Mix_v50BF16.safetensors",
        sampler_name="er_sde",
        scheduler="beta",
        run_tiled_redraw=True,
        run_color_match=True,
        anatomy_review=True,
    ).with_style_references(("style.png",))

    validation.validate_settings(cfg)

    assert cfg.loras == []
    assert cfg.performance_mode == "standard"
    assert cfg.variation_mode == "stable"
    assert cfg.dit_model_name == "krea2/moodyKrea2Mix_v50BF16.safetensors"
    assert cfg.sampler_name == "er_sde"
    assert cfg.scheduler == "beta"
    assert cfg.steps == 8
    assert cfg.run_tiled_redraw is False
    assert cfg.run_color_match is False
    assert cfg.anatomy_review is False


def test_structure_control_limits_direct_target_to_four_megapixels():
    cfg = WorkflowConfig(
        structure_control_image="reference.png",
        width=4096,
        height=4096,
        run_seedvr2=False,
        run_blend=False,
    )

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

    validation._validate_depth_control_dit_weights(bf16)
    validation._validate_depth_control_dit_weights(int8)
    validation._validate_depth_control_dit_weights(fp8)
    with pytest.raises(ValueError, match="Krea 2 DiT checkpoint"):
        validation._validate_depth_control_dit_weights(non_krea)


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
    with pytest.raises(ValueError, match="config-schema must be 3"):
        validation.validate_settings(WorkflowConfig(config_schema=1))


def _edit_preflight_config(tmp_path):
    cfg = _minimal_model_root(tmp_path)
    source = tmp_path / "source.png"
    source.touch()
    cfg.edit_subject_image = str(source)
    cfg.edit_lora_name = "identity.safetensors"
    lora = tmp_path / "loras" / cfg.edit_lora_name
    lora.parent.mkdir()
    write_krea2_lora(lora)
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
