"""Native MOSS sampling contracts, independent of finishing and storage IO."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...bundles import template_bundle
from ..moss_image_contract import moss_profile
from ..render_planning import CompiledRender

if TYPE_CHECKING:
    from ...workflow import WorkflowConfig


def validate_settings(cfg: WorkflowConfig, *, dmd: bool) -> None:
    """MOSS-specific limits beyond what the descriptor declares."""
    if cfg.fp8_backend not in {"auto", "convert"}:
        raise ValueError("MOSS-Image-SFT does not support packed FP8 DiT backends")
    if dmd and cfg.negative_prompt:
        raise ValueError("MOSS DMD does not support negative prompts")


def _compile(cfg: WorkflowConfig, *, dmd: bool) -> CompiledRender:
    from ...planning import AdapterPlan, DenoisePhase, DenoiseProgram, GuidancePlan

    validate_settings(cfg, dmd=dmd)
    adapters: list[AdapterPlan] = []
    fast_dmd = cfg.workflow == "fast" and not dmd
    profile = moss_profile(cfg.dit_model_name, cfg.workflow)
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
    sampler = "euler" if dmd else cfg.sampler_name
    scheduler = "moss" if dmd else cfg.scheduler
    return CompiledRender(
        strategy="single-pass",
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
        ),
        static_adapters=tuple(adapters),
    )


def compile_render(cfg: WorkflowConfig) -> CompiledRender:
    return _compile(cfg, dmd=False)


def compile_dmd_render(cfg: WorkflowConfig) -> CompiledRender:
    return _compile(cfg, dmd=True)
