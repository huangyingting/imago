"""Native MOSS sampling contracts, independent of finishing and storage IO."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...bundles import template_bundle
from ...moss_profiles import moss_profile
from ..render_planning import CompiledRender

if TYPE_CHECKING:
    from ...workflow import WorkflowConfig


from ...model_layout import vae_latent_arch


def _is_supported_flux2_vae(name: str | None) -> bool:
    return name is None or vae_latent_arch(name) == "flux2_32ch"


def _two_pass_coarse_size(width: int, height: int) -> tuple[int, int]:
    """Compute 16-aligned coarse dimensions for 1.5x V5 latent upscaling."""
    coarse_w = max(16, round((width / 1.5) / 16.0) * 16)
    coarse_h = max(16, round((height / 1.5) / 16.0) * 16)
    return min(width, coarse_w), min(height, coarse_h)


def validate_settings(cfg: WorkflowConfig, *, dmd: bool) -> None:
    from ..descriptors import MOSS_IMAGE_DESCRIPTOR

    external_refiner = bool(getattr(cfg, "tiled_redraw_model_name", None))
    unsupported = {
        "LoRAs": dmd and any(strength for _, strength in cfg.loras),
        "Identity Edit": cfg.edit_enabled,
        "Style Reference": cfg.style_reference_enabled,
        "structure control": cfg.structure_control_enabled,
        "visual relay": cfg.visual_relay_mode != "off",
        "Fast performance": cfg.performance_mode != "standard",
        "Explore variation": cfg.variation_mode != "stable",
        "tiled redraw": dmd and cfg.run_tiled_redraw and not external_refiner,
        "anatomy review": cfg.anatomy_review,
        "seed variance": bool(cfg.seed_variance_strength),
        "prompt adherence": bool(cfg.prompt_adherence_strength) or cfg.prompt_adherence_text_scale != 1,
        "negative-conditioning guidance": bool(cfg.negative_guidance_strength),
        "separate decode VAE": not _is_supported_flux2_vae(cfg.decode_vae_name),
        "packed FP8 DiT backends": cfg.fp8_backend not in {"auto", "convert"},
    }
    for feature, enabled in unsupported.items():
        if enabled:
            raise ValueError(f"MOSS-Image-SFT does not support {feature}")
    profile = moss_profile(cfg.dit_model_name, cfg.moss_workflow)
    if dmd:
        if cfg.sampler_name != "euler" or cfg.scheduler != "moss":
            raise ValueError("MOSS DMD requires sampler=euler and scheduler=moss")
        if cfg.steps != 8 or cfg.cfg != 1:
            raise ValueError("MOSS DMD requires 8 steps and CFG 1 (no CFG)")
        if cfg.negative_prompt:
            raise ValueError("MOSS DMD does not support negative prompts")
    elif cfg.moss_workflow == "two-pass":
        if (
            cfg.sampler_name != profile.sampler
            or cfg.scheduler != profile.scheduler
            or cfg.steps != profile.steps
        ):
            raise ValueError(
                f"{profile.label} requires {profile.steps} steps, "
                f"sampler={profile.sampler} and scheduler={profile.scheduler}"
            )
    else:
        if cfg.sampler_name not in MOSS_IMAGE_DESCRIPTOR.samplers:
            allowed = ", ".join(MOSS_IMAGE_DESCRIPTOR.samplers)
            raise ValueError(f"MOSS-Image-SFT sampler must be one of: {allowed}")
        if cfg.scheduler not in MOSS_IMAGE_DESCRIPTOR.schedulers:
            allowed = ", ".join(MOSS_IMAGE_DESCRIPTOR.schedulers)
            raise ValueError(f"MOSS-Image-SFT scheduler must be one of: {allowed}")
    width, height = cfg.resolve_size()
    multiple = 32 if cfg.moss_workflow == "two-pass" else 16
    if width % multiple or height % multiple:
        raise ValueError(
            f"{profile.label} dimensions must be multiples of {multiple}"
        )


def _compile(cfg: WorkflowConfig, *, dmd: bool) -> CompiledRender:
    from ...planning import AdapterPlan, DenoisePassPlan, DenoisePhase, DenoiseProgram, GuidancePlan

    validate_settings(cfg, dmd=dmd)
    adapters: list[AdapterPlan] = []
    passes = ()
    two_pass = cfg.moss_workflow == "two-pass"
    fast_dmd = cfg.moss_workflow == "fast" and not dmd
    profile = moss_profile(cfg.dit_model_name, cfg.moss_workflow)
    if two_pass:
        width, height = cfg.resolve_size()
        coarse_w, coarse_h = _two_pass_coarse_size(width, height)
        passes = (
            DenoisePassPlan(
                "coarse", coarse_w, coarse_h, "er_sde", "simple",
                18, 0, 15, force_full_denoise=False,
            ),
            DenoisePassPlan(
                "refine", width, height, "er_sde", "simple", 25, 5, 25, seed_offset=0,
            ),
        )
    if dmd or fast_dmd:
        bundle = template_bundle("moss_image_dmd")
        if bundle is None:
            raise ValueError("MOSS DMD requires a declared component bundle")
        adapters.append(
            AdapterPlan(
                adapter_id="distillation.moss-image-dmd",
                model=bundle.component("adapter").name,
                strength=1.0 if dmd else 0.5,
                role="distillation",
                lifecycle="runtime-unmerged",
            )
        )
    if not dmd:
        for index, (name, strength) in enumerate(cfg.resolve_loras(), start=1):
            if strength:
                adapters.append(
                    AdapterPlan(
                        adapter_id=f"user.moss-lora.{index}",
                        model=name,
                        strength=float(strength),
                        role="user",
                        lifecycle="runtime-unmerged",
                    )
                )
    sampler = "euler" if dmd else (profile.sampler if two_pass else cfg.sampler_name)
    scheduler = "moss" if dmd else (profile.scheduler if two_pass else cfg.scheduler)
    return CompiledRender(
        strategy="moss-two-pass" if two_pass else "single-pass",
        conditioning="text",
        roles=(),
        denoise=DenoiseProgram(
            "moss-image-dmd-8" if dmd else profile.program_id,
            1,
            sampler,
            scheduler,
            cfg.steps,
            cfg.cfg,
            (DenoisePhase(0, cfg.steps),),
            guidance=GuidancePlan("none" if cfg.cfg == 1 else "cfg", cfg.cfg),
            passes=passes,
        ),
        static_adapters=tuple(adapters),
    )


def compile_render(cfg: WorkflowConfig) -> CompiledRender:
    return _compile(cfg, dmd=False)


def compile_dmd_render(cfg: WorkflowConfig) -> CompiledRender:
    return _compile(cfg, dmd=True)
