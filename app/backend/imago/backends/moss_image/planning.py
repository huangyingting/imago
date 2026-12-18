"""Native MOSS sampling contracts, independent of finishing and storage IO."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...bundles import template_bundle
from ...moss_profiles import moss_profile
from ..render_planning import CompiledRender

if TYPE_CHECKING:
    from ...workflow import WorkflowConfig


def validate_settings(cfg: WorkflowConfig, *, dmd: bool) -> None:
    external_refiner = bool(getattr(cfg, "tiled_redraw_model_name", None))
    unsupported = {
        "LoRAs": any(strength for _, strength in cfg.loras),
        "Identity Edit": cfg.edit_enabled,
        "Style Reference": cfg.style_reference_enabled,
        "structure control": cfg.structure_control_enabled,
        "visual relay": cfg.visual_relay_mode != "off",
        "Fast performance": cfg.performance_mode != "standard",
        "Explore variation": cfg.variation_mode != "stable",
        "tiled redraw": cfg.run_tiled_redraw and not external_refiner,
        "anatomy review": cfg.anatomy_review,
        "seed variance": bool(cfg.seed_variance_strength),
        "prompt adherence": bool(cfg.prompt_adherence_strength) or cfg.prompt_adherence_text_scale != 1,
        "negative-conditioning guidance": bool(cfg.negative_guidance_strength),
        "separate decode VAE": cfg.decode_vae_name is not None,
        "packed FP8 DiT backends": cfg.fp8_backend not in {"auto", "convert"},
    }
    for feature, enabled in unsupported.items():
        if enabled:
            raise ValueError(f"MOSS-Image-SFT does not support {feature}")
    profile = moss_profile(cfg.dit_model_name, cfg.moss_workflow)
    if (
        cfg.sampler_name != profile.sampler
        or cfg.scheduler != profile.scheduler
        or profile.fixed_steps and cfg.steps != profile.steps
    ):
        steps = f"{profile.steps} steps, " if profile.fixed_steps else ""
        raise ValueError(
            f"{profile.label} requires {steps}sampler={profile.sampler} "
            f"and scheduler={profile.scheduler}"
        )
    if dmd:
        if cfg.steps != 8 or cfg.cfg != 1:
            raise ValueError("MOSS DMD requires 8 steps and CFG 1 (no CFG)")
        if cfg.negative_prompt:
            raise ValueError("MOSS DMD does not support negative prompts")
    width, height = cfg.resolve_size()
    if width % profile.multiple or height % profile.multiple:
        raise ValueError(
            f"{profile.label} dimensions must be multiples of {profile.multiple}"
        )


def _compile(cfg: WorkflowConfig, *, dmd: bool) -> CompiledRender:
    from ...planning import AdapterPlan, DenoisePassPlan, DenoisePhase, DenoiseProgram, GuidancePlan

    validate_settings(cfg, dmd=dmd)
    adapters = ()
    passes = ()
    two_pass = cfg.moss_workflow == "two-pass"
    profile = moss_profile(cfg.dit_model_name, cfg.moss_workflow)
    if two_pass:
        width, height = cfg.resolve_size()
        passes = (
            DenoisePassPlan(
                "coarse", width // 2, height // 2, "er_sde", "simple",
                16, 0, 12, force_full_denoise=False,
            ),
            DenoisePassPlan(
                "refine", width, height, "er_sde", "beta", 25, 9, 25, seed_offset=88,
            ),
        )
    if dmd:
        bundle = template_bundle("moss_image_dmd")
        if bundle is None:
            raise ValueError("MOSS DMD requires a declared component bundle")
        adapters = (
            AdapterPlan(
                adapter_id="distillation.moss-image-dmd",
                model=bundle.component("adapter").name,
                strength=1.0,
                role="distillation",
                lifecycle="runtime-unmerged",
            ),
        )
    return CompiledRender(
        strategy="moss-two-pass" if two_pass else "single-pass",
        conditioning="text",
        roles=(),
        denoise=DenoiseProgram(
            "moss-image-dmd-8" if dmd else profile.program_id,
            1,
            profile.sampler,
            profile.scheduler,
            cfg.steps,
            cfg.cfg,
            (DenoisePhase(0, cfg.steps),),
            guidance=GuidancePlan("none" if cfg.cfg == 1 else "cfg", cfg.cfg),
            passes=passes,
        ),
        static_adapters=adapters,
    )


def compile_render(cfg: WorkflowConfig) -> CompiledRender:
    return _compile(cfg, dmd=False)


def compile_dmd_render(cfg: WorkflowConfig) -> CompiledRender:
    return _compile(cfg, dmd=True)
