"""Native MOSS sampling contracts, independent of finishing and storage IO."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...bundles import required_template_bundle
from ..moss_image_contract import (
    DMD_ADAPTER_STRENGTH,
    DMD_DESCRIPTOR,
    DMD_PROGRAM_ID,
    DMD_SAMPLER,
    DMD_SCHEDULER,
    FAST_DMD_ADAPTER_STRENGTH,
    moss_profile,
)
from ..render_planning import CompiledRender, single_pass

if TYPE_CHECKING:
    from ...workflow import WorkflowConfig


def validate_settings(cfg: WorkflowConfig, *, dmd: bool) -> None:
    """MOSS-specific limits beyond what the descriptor declares."""
    if cfg.fp8_backend not in {"auto", "convert"}:
        raise ValueError("MOSS-Image-SFT does not support packed FP8 DiT backends")
    if dmd and cfg.negative_prompt:
        raise ValueError("MOSS DMD does not support negative prompts")


def _compile(cfg: WorkflowConfig, *, dmd: bool) -> CompiledRender:
    from ...planning import AdapterPlan

    validate_settings(cfg, dmd=dmd)
    adapters: list[AdapterPlan] = []
    fast_dmd = cfg.workflow == "fast" and not dmd
    profile = moss_profile(cfg.dit_model_name, cfg.workflow)
    if dmd or fast_dmd:
        bundle = required_template_bundle(DMD_DESCRIPTOR.backend_id)
        adapters.append(
            AdapterPlan(
                adapter_id="distillation.moss-image-dmd",
                model=bundle.component("adapter").name,
                strength=DMD_ADAPTER_STRENGTH if dmd else FAST_DMD_ADAPTER_STRENGTH,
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
    return single_pass(
        cfg, DMD_PROGRAM_ID if dmd else profile.program_id,
        sampler=DMD_SAMPLER if dmd else None, scheduler=DMD_SCHEDULER if dmd else None,
        adapters=tuple(adapters),
    )


def compile_render(cfg: WorkflowConfig) -> CompiledRender:
    return _compile(cfg, dmd=False)


def compile_dmd_render(cfg: WorkflowConfig) -> CompiledRender:
    return _compile(cfg, dmd=True)
