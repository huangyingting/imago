"""The model contract: a backend declares capabilities and presets; generic
code (jobs, planning, validation, Studio workflows) only reads them."""

from __future__ import annotations

from dataclasses import replace

import pytest

from imago import planning
from imago.backends import registry
from imago.backends.base import BackendDescriptor, CapabilityContract
from imago.backends.moss_image_contract import DESCRIPTOR as MOSS
from imago.backends.z_image_contract import DESCRIPTOR as Z_IMAGE
from imago.job_requests import (
    InvalidJobRequest,
    JobEnhancement,
    JobParameters,
    reference_mode_prompt,
)
from imago.validation import validate_settings
from imago.workflow_config import WorkflowConfig
from imago.workflows import available_studio_workflows
from model_fixtures import TEST_RENDER_COMPILER

KREA = "krea2/krea2-moody-mix__v7.0-bf16.safetensors"
MOSS_MODEL = "moss_image_sft"
Z_MODEL = "z_image/z-image-turbo__bf16.safetensors"
QWEN_MODEL = "qwen_image/qwen-image-2.1__bf16.safetensors"
IDEOGRAM_MODEL = "ideogram46/ideogram_4.6_bf16.safetensors"


def _refine(model, *, source=KREA, request=None, canvas=(1024, 1024), configured=None):
    base = WorkflowConfig(prompt_adherence_strength=0.0, dit_model_name=model, **(configured or {}))
    return JobEnhancement.from_json(
        {"tiled_redraw": {"enabled": True}, **(request or {})},
        base, source_model=source, canvas=canvas,
    )


def test_refine_reusing_another_backends_main_model_takes_that_models_preset():
    enhancement = _refine(MOSS_MODEL)
    redraw, preset = enhancement.tiled_redraw, MOSS.refine_defaults
    assert redraw.model is None
    assert (redraw.steps, redraw.sampler, redraw.scheduler, redraw.denoise, redraw.cfg) == (
        preset.steps, preset.sampler, preset.scheduler, preset.denoise, preset.cfg,
    )
    assert redraw.upscale_by == preset.upscale_by
    assert enhancement.color_match.enabled is preset.color_match


def test_refine_keeps_configured_values_made_for_the_same_backend():
    configured = {"tiled_redraw_steps": 3, "tiled_redraw_denoise": 0.15}
    redraw = _refine(KREA, configured=configured).tiled_redraw
    assert (redraw.steps, redraw.denoise) == (3, 0.15)


def test_refine_scale_follows_the_presets_large_canvas_rule():
    small = _refine(KREA, request={"tiled_redraw": {"enabled": True, "model": Z_MODEL}})
    large = _refine(
        KREA, request={"tiled_redraw": {"enabled": True, "model": Z_MODEL}}, canvas=(2048, 2048),
    )
    assert small.tiled_redraw.upscale_by == Z_IMAGE.refine_defaults.upscale_by
    assert large.tiled_redraw.upscale_by == Z_IMAGE.refine_defaults.large_canvas_upscale_by


def test_explicit_refine_settings_still_win_over_the_preset():
    redraw = _refine(MOSS_MODEL, request={"tiled_redraw": {"enabled": True, "steps": 7, "cfg": 1.5}}).tiled_redraw
    assert (redraw.steps, redraw.cfg) == (7, 1.5)


def _refine_config(refine_model, **overrides):
    values = dict(
        dit_model_name=KREA, loras=[], run_seedvr2=False, run_blend=False,
        run_tiled_redraw=True, tiled_redraw_model_name=refine_model,
        tiled_redraw_steps=9, tiled_redraw_denoise=0.35,
        tiled_redraw_sampler_name="euler", tiled_redraw_scheduler="simple",
    )
    values.update(overrides)
    return WorkflowConfig(**values)


def test_refine_settings_are_validated_against_the_refine_backend():
    validate_settings(_refine_config(Z_MODEL))
    validate_settings(_refine_config(
        Z_MODEL, tiled_redraw_cfg=1.35, tiled_redraw_sampler_name="er_sde",
        tiled_redraw_scheduler="beta",
    ))
    with pytest.raises(ValueError, match="refine does not support sampler 'dpmpp_2m'"):
        validate_settings(_refine_config(Z_MODEL, tiled_redraw_sampler_name="dpmpp_2m"))
    with pytest.raises(ValueError, match="refine does not support scheduler 'ddim_uniform'"):
        validate_settings(_refine_config(Z_MODEL, tiled_redraw_scheduler="ddim_uniform"))
    validate_settings(_refine_config(
        MOSS_MODEL, tiled_redraw_cfg=2.5, tiled_redraw_sampler_name="er_sde",
        tiled_redraw_scheduler="beta",
    ))
    # Refine CFG follows the model's guidance modes: Qwen-Image takes CFG.
    validate_settings(_refine_config(QWEN_MODEL, tiled_redraw_cfg=2.0))


def test_refine_capability_belongs_to_the_backend_that_redraws():
    with pytest.raises(ValueError, match="finish.tiled-redraw.*moss_image_dmd"):
        planning.resolve_execution_plan(_refine_config("moss_image_sft_dmd"))


def test_model_workflows_are_generic_job_parameters():
    base = WorkflowConfig()
    with pytest.raises(InvalidJobRequest, match="does not support workflow 'fast'"):
        JobParameters(model=QWEN_MODEL, workflow="fast").apply_recipe(base, "a poster")
    fast = JobParameters(model=MOSS_MODEL, workflow="fast").apply_recipe(base, "a poster")
    assert fast.workflow == "fast"
    assert (fast.steps, fast.scheduler) == (12, "simple")
    assert JobParameters.effective_json(fast)["workflow"] == "fast"
    assert JobParameters.effective_json(base)["workflow"] == "standard"
    qwen = JobParameters(model=QWEN_MODEL).apply_recipe(base, "a poster")
    assert "workflow" not in JobParameters.effective_json(qwen)
    with pytest.raises(InvalidJobRequest, match="unknown job parameter: moss_workflow"):
        JobParameters.from_json({"moss_workflow": "fast"})


def test_reference_mode_prompts_come_from_the_selected_models_descriptor():
    base = WorkflowConfig(prompt_adherence_strength=0.0, dit_model_name=QWEN_MODEL)
    assert reference_mode_prompt({}, "remove_background", base) == (
        registry.descriptor_for("qwen_image").reference_mode("remove_background").default_prompt
    )
    assert reference_mode_prompt({"model": KREA}, "remove_background", base) is None


def test_studio_workflows_follow_declared_tasks_and_edit_modes():
    backends = {
        "a": {"family": "alpha", "tasks": ["text_to_image"], "reference_modes": []},
        "b": {"family": "beta", "tasks": ["text_to_image", "edit"], "reference_modes": [{"id": "instruction"}]},
    }
    found = {
        item["id"]: item
        for item in available_studio_workflows(
            list(backends), backends, guidance_available=True,
        )
    }
    assert set(found) == {"text-to-image", "image-edit"}
    assert found["image-edit"]["models"] == ["b"]
    assert found["image-edit"]["allowed_families"] == ["beta"]


@pytest.fixture
def new_family(monkeypatch):
    registry.registered_backends()
    for name in ("_FACTORIES", "_INSTANCES", "_DESCRIPTORS"):
        monkeypatch.setattr(registry, name, dict(getattr(registry, name)))
    descriptor = BackendDescriptor(
        backend_id="newmodel", family="newmodel", display_name="New Model",
        tasks=frozenset({"text_to_image"}), guidance_modes=("none",),
        latent_channels=4, latent_downsample=8,
        samplers=("euler",), schedulers=("simple",),
        capabilities=(
            CapabilityContract("conditioning.text", 1, "conditioning", "Text"),
            CapabilityContract("denoise.standard", 1, "denoise", "Denoise"),
            CapabilityContract("guidance.none", 1, "guidance", "No CFG"),
        ),
        render_compiler=TEST_RENDER_COMPILER,
        translations={"zh-CN": {"New Model": "新模型"}},
    )
    registry.register_backend("newmodel", lambda: None, descriptor=descriptor)
    return descriptor


def test_a_new_backend_publishes_itself_from_its_descriptor(new_family):
    from imago.composer_options import model_backend_payload

    payload = model_backend_payload("newmodel/model.safetensors", "newmodel")
    assert payload["id"] == "newmodel"
    assert payload["samplers"] == ["euler"] and payload["schedulers"] == ["simple"]
    assert payload["translations"] == {"zh-CN": {"New Model": "新模型"}}


def test_a_new_backend_needs_only_its_descriptor(new_family):
    cfg = WorkflowConfig(prompt_adherence_strength=0.0, 
        dit_model_name="newmodel/model.safetensors", loras=[],
        sampler_name="euler", scheduler="simple", steps=4,
        run_seedvr2=True, run_blend=True, run_dlss5=True,
    )
    plan = planning.resolve_execution_plan(cfg)
    assert plan.render.foundation.backend_id == "newmodel"
    assert [stage.stage_id for stage in plan.finish] == ["seedvr2", "blend", "dlss5"]
    with pytest.raises(ValueError, match="New Model does not support LoRAs"):
        planning.resolve_execution_plan(WorkflowConfig(prompt_adherence_strength=0.0, 
            dit_model_name="newmodel/model.safetensors", loras=[("x.safetensors", 1.0)],
            sampler_name="euler", scheduler="simple",
        ))
    with pytest.raises(ValueError, match="New Model sampler must be one of: euler"):
        planning.resolve_execution_plan(WorkflowConfig(prompt_adherence_strength=0.0, 
            dit_model_name="newmodel/model.safetensors", loras=[],
            sampler_name="er_sde", scheduler="simple",
        ))
    # Refining with another backend's model works without any new-model code.
    refined = planning.resolve_execution_plan(WorkflowConfig(prompt_adherence_strength=0.0, 
        dit_model_name="newmodel/model.safetensors", loras=[],
        sampler_name="euler", scheduler="simple",
        run_tiled_redraw=True, tiled_redraw_model_name=Z_MODEL,
    ))
    assert next(s for s in refined.finish if s.stage_id == "tiled-redraw").backend_id == "z_image"


def test_a_backends_own_scheduler_validates_only_for_that_backend():
    # MOSS's own scheduler is not one of the shared sampler's schedules.
    validate_settings(WorkflowConfig(prompt_adherence_strength=0.0, 
        dit_model_name=MOSS_MODEL, loras=[], sampler_name="euler", scheduler="moss", cfg=MOSS.default_cfg,
        run_seedvr2=False, run_blend=False,
    ))
    with pytest.raises(ValueError, match="scheduler must be one of: simple"):
        validate_settings(WorkflowConfig(prompt_adherence_strength=0.0, 
            dit_model_name=Z_MODEL, loras=[], sampler_name="euler", scheduler="moss",
            run_seedvr2=False, run_blend=False,
        ))


def test_feature_settings_cover_every_feature_and_toggle():
    from imago.backends.base import BACKEND_TOGGLES, FEATURE_SETTINGS, FEATURES

    assert FEATURES <= FEATURE_SETTINGS.keys()
    for descriptor in registry.registered_descriptors():
        assert set(descriptor.backend_params) <= set(BACKEND_TOGGLES)
    # A model turns off exactly what it does not take.
    assert Z_IMAGE.settings_it_lacks()["vae_degrid"] is True
    assert "decode_vae_name" not in MOSS.settings_it_lacks()
    assert MOSS.settings_it_lacks()["prompt_adherence_strength"] == 0.0
    with pytest.raises(ValueError, match="unknown backend toggles"):
        BackendDescriptor(
            backend_id="bare", family="bare", display_name="Bare",
            tasks=frozenset({"text_to_image"}), guidance_modes=("none",),
            latent_channels=4, latent_downsample=8, samplers=("euler",), schedulers=("simple",),
            backend_params=("upside_down",),
        )


def test_a_model_switch_turns_off_what_the_new_model_lacks():
    krea = WorkflowConfig(
        dit_model_name=KREA, loras=[], seed_variance_strength=20.0, prompt_adherence_strength=1.0,
        run_seedvr2=False, run_blend=False,
    )
    moss = JobParameters(model=MOSS_MODEL).apply_recipe(krea, "a poster")
    # Every model takes seed variance; only Krea 2 takes prompt adherence.
    assert (moss.seed_variance_strength, moss.prompt_adherence_strength) == (20.0, 0.0)
    ideogram = JobParameters(model=IDEOGRAM_MODEL).apply_recipe(krea, "a poster")
    assert ideogram.magic_prompt is False
    with_magic_prompt = replace(ideogram, magic_prompt=True)
    validate_settings(with_magic_prompt)
    assert JobParameters(model=KREA).apply_recipe(with_magic_prompt, "a poster").magic_prompt is False


def test_a_redraw_on_another_model_drops_toggles_it_does_not_take(monkeypatch):
    from imago import tiled_redraw, workflow

    redrawn = []

    def cached_pipeline(cfg, _plan):
        redrawn.append(cfg)
        raise LookupError("stop")

    monkeypatch.setattr(workflow, "_cached_pipeline", cached_pipeline)
    cfg = WorkflowConfig(prompt_adherence_strength=0.0, 
        dit_model_name=IDEOGRAM_MODEL, loras=[], magic_prompt=True, tiled_redraw_model_name=KREA,
        run_seedvr2=False, run_blend=False,
    )
    params = tiled_redraw.TiledRedrawParams(
        upscale_by=1.0, steps=8, denoise=0.3, seed=1, order="linear", sampler_name="euler", scheduler="simple",
    )
    with pytest.raises(LookupError):
        workflow._redraw(cfg, None, "a poster", None, params, 1024, 1024)
    assert redrawn[0].dit_model_name == KREA and redrawn[0].magic_prompt is False


def test_a_backend_declares_its_samplers_and_schedulers():
    with pytest.raises(ValueError, match="must declare its samplers and schedulers"):
        BackendDescriptor(
            backend_id="bare", family="bare", display_name="Bare",
            tasks=frozenset({"text_to_image"}), guidance_modes=("none",),
            latent_channels=4, latent_downsample=8, samplers=("euler",),
        )


def test_finishing_stage_frees_diffusion_runtimes_and_retries_after_oom(monkeypatch):
    """A cross-model refine leaves two diffusion runtimes resident; SeedVR2 and
    the other post-diffusion stages then retry once after releasing them."""
    import torch

    from imago import performance, workflow

    released, calls = [], []
    monkeypatch.setattr(workflow, "_release_diffusion_runtimes", lambda: released.append(True))
    monkeypatch.setattr(workflow, "_admit_finishing", lambda *_args, **_kwargs: None)

    def run():
        calls.append(True)
        if len(calls) == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return "finished"

    cfg = WorkflowConfig(device="cpu")
    image = torch.zeros(1, 8, 8, 3)
    assert workflow._finish_stage(performance.StageTimings(), "seedvr2", cfg, 8, 8, image, run) == "finished"
    assert released == [True]
    assert len(calls) == 2


def test_finishing_admission_evicts_only_what_its_estimate_needs():
    """A finishing stage reserves its measured working set up front; resident
    models are evicted least recently used first, only as far as needed, and
    the active render backend stays active."""
    from imago.memory_admission import GIB, admit_finishing
    from imago.residency import ComponentKey, MemoryReservation, ResidencyManager

    clock = iter(range(100))
    manager = ResidencyManager(budget_bytes=40 * GIB, clock=lambda: next(clock))
    released = []
    for owner, size in (("refine", 15 * GIB), ("render", 15 * GIB)):
        key = ComponentKey(owner, "dit", f"{owner}.safetensors")
        manager.register(key, lambda key=key: released.append(key.owner), lambda size=size: size)
    manager.activate("render", MemoryReservation("render", "render:test", 0, 0, keep_foreign=True))
    assert released == []
    admit_finishing(manager, MemoryReservation(
        "finish:seedvr2", "finish:seedvr2:test", 0, 16 * GIB, keep_foreign=True,
    ))
    assert released == ["refine"]
    assert manager.status()["active_backend"] == "render"


def test_one_stage_table_names_each_finishing_stages_models_and_advice():
    """Residency owners, memory admission and out-of-memory advice of every
    finishing stage come from the workflow's one stage table."""
    from imago import workflow

    cfg = WorkflowConfig(
        device="cpu", run_tiled_redraw=True, run_model_upscale=True, run_seedvr2=True, run_blend=True,
        run_final_cleanup=True, run_dlss5=True, dlss5_position="final",
    )
    stages = dict(workflow._job_stages(planning.resolve_execution_plan(cfg)))
    foundation = planning.resolve_execution_plan(cfg).render.foundation.backend_id
    assert stages["tiled-redraw"] == {foundation, workflow.UPSCALER_OWNER}
    assert stages["seedvr2"] == {workflow.SEEDVR2_OWNER}
    assert stages["blend"] == stages["model-upscale"] == {workflow.UPSCALER_OWNER}
    assert stages["dlss5"] == {workflow.dlss5.OWNER}
    assert stages["cleanup"] == frozenset()
    assert "seedvr2-resolution" in workflow._oom_message("seedvr2", cfg, 8, 8)
    assert workflow._oom_message("blend", cfg, 8, 8).endswith("you can also disable the blend stage")
    assert workflow._oom_message("sampling", cfg, 8, 8).endswith(workflow._OOM_ADVICE)
