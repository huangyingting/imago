"""Pure model-owned render compilers; no runtime loading or finishing policy."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..planning import AdapterPlan, DenoiseProgram, SupportsPlanning


@dataclass(frozen=True)
class CompiledRender:
    strategy: str
    conditioning: str
    roles: tuple[str, ...]
    denoise: DenoiseProgram
    static_adapters: tuple[AdapterPlan, ...] = ()
    runtime_adapters: tuple[AdapterPlan, ...] = ()


def selected_adapters(cfg: SupportsPlanning) -> tuple[AdapterPlan, ...]:
    from ..planning import AdapterPlan

    result = []
    edit_name = getattr(cfg, "edit_lora_name", None)
    catalog = cfg.resolve_lora_catalog()
    for name, strength in cfg.resolve_loras():
        entry = catalog.get(name)
        if name == edit_name:
            role = "protocol"
        elif entry is not None and entry.kind == "character":
            role = "character"
        elif entry is not None and entry.style_reference_compatible:
            role = entry.kind
        else:
            role = "creative"
        result.append(AdapterPlan(
            adapter_id=f"{role}.{name}",
            model=name,
            strength=float(strength),
            role=role,
            lifecycle="static-merge",
        ))
    return tuple(result)


def compile_standard_render(cfg: SupportsPlanning) -> CompiledRender:
    """An explicit text-only compiler for backends with configured sampling."""
    from ..planning import DenoisePhase, DenoiseProgram, GuidancePlan

    unsupported = {
        "Fast performance": cfg.performance_mode != "standard",
        "Explore variation": cfg.variation_mode != "stable",
        "Identity Edit": cfg.edit_enabled,
        "Style Reference": cfg.style_reference_enabled,
        "visual relay": cfg.visual_relay_mode != "off",
        "structure control": cfg.structure_control_enabled,
        "Krea2 negative guidance": bool(getattr(cfg, "negative_guidance_strength", 0)),
    }
    for feature, enabled in unsupported.items():
        if enabled:
            raise ValueError(f"this render compiler does not implement {feature}")
    editing = bool(getattr(cfg, "edit_source_image", None))
    return CompiledRender(
        "single-pass", "edit" if editing else "text", ("source", "mask") if editing and getattr(cfg, "edit_mask_image", None) else (("source",) if editing else ()),
        DenoiseProgram(
            "configured", 1, cfg.sampler_name, cfg.scheduler, cfg.steps, cfg.cfg,
            (DenoisePhase(0, cfg.steps),),
            guidance=GuidancePlan("cfg" if cfg.cfg != 1 else "none", cfg.cfg),
        ),
        selected_adapters(cfg),
    )


def compile_krea2_render(cfg: SupportsPlanning) -> CompiledRender:
    """Keep Krea2's conditioning, adapters and special schedules unchanged."""
    from ..planning import GuidancePlan

    if cfg.style_reference_enabled:
        strategy, conditioning = "single-pass", "style-reference"
        roles = tuple(
            f"style-reference-{index}"
            for index in range(1, len(cfg.style_reference_images) + 1)
        )
    elif cfg.visual_relay_mode != "off":
        strategy, conditioning, roles = "visual-relay", "relay", ("generated-source",)
    elif cfg.structure_control_enabled:
        strategy, conditioning, roles = "structure-control", "structure", ("structure",)
    elif cfg.edit_enabled:
        strategy, conditioning = "single-pass", "identity"
        roles = ("scene", "subject") if getattr(cfg, "edit_scene_image", None) else ("subject",)
    else:
        strategy, conditioning, roles = "single-pass", "text", ()
    denoise, static, runtime = _krea2_denoise_program(
        cfg, strategy, conditioning, selected_adapters(cfg),
    )
    if strategy != "single-pass" or conditioning == "style-reference":
        guidance = GuidancePlan("none", 1.0)
    elif getattr(cfg, "negative_guidance_strength", 0):
        guidance = GuidancePlan(
            "krea2_negative",
            denoise.cfg,
            cfg.negative_guidance_strength,
            min(cfg.negative_guidance_steps, denoise.steps),
        )
    else:
        guidance = GuidancePlan("cfg" if denoise.cfg != 1 else "none", denoise.cfg)
    return CompiledRender(
        strategy, conditioning, roles, replace(denoise, guidance=guidance),
        static, runtime,
    )


def _krea2_denoise_program(
    cfg: SupportsPlanning,
    strategy: str,
    conditioning: str,
    selected: tuple[AdapterPlan, ...],
) -> tuple[DenoiseProgram, tuple[AdapterPlan, ...], tuple[AdapterPlan, ...]]:
    from ..planning import (
        AdapterPlan, DenoisePhase, DenoiseProgram, DISTILL_ADAPTER,
        SDA_ADAPTER, SDA_ADAPTER_ID, STYLE_REFERENCE_ADAPTER,
        STYLE_REFERENCE_ADAPTER_ID,
    )

    if conditioning == "style-reference":
        character_adapters = tuple(item for item in selected if item.role == "character")
        if len(character_adapters) > 1 or any(
            item.role not in {"character", "control", "style"} for item in selected
        ):
            raise ValueError(
                "Style Reference supports at most one catalogued character "
                "and only explicitly compatible LoRAs"
            )
        adapter = AdapterPlan(
            STYLE_REFERENCE_ADAPTER_ID, STYLE_REFERENCE_ADAPTER, 1.0,
            "protocol", "static-merge",
        )
        return (
            DenoiseProgram(
                "style-reference-8", 1, cfg.sampler_name, cfg.scheduler, 8, 1.0,
                (DenoisePhase(0, 8),),
            ),
            (*selected, adapter), (),
        )
    if cfg.performance_mode == "fast" and cfg.variation_mode == "explore":
        raise ValueError("Explore variation requires Standard performance")
    if cfg.performance_mode == "fast":
        if strategy != "single-pass":
            raise ValueError("Fast performance supports direct single-pass generation only")
        if conditioning != "text":
            raise ValueError("Fast performance supports text conditioning only")
        if cfg.run_tiled_redraw:
            raise ValueError("Fast performance does not support tiled redraw")
        adapter = AdapterPlan(
            "distillation.fast-4", DISTILL_ADAPTER, 1.0, "protocol", "static-merge",
        )
        return (
            DenoiseProgram(
                "fast-4", 1, "euler", "simple", 4, 1.0, (DenoisePhase(0, 4),),
            ),
            (*selected, adapter), (),
        )
    if cfg.variation_mode == "explore":
        if strategy != "single-pass":
            raise ValueError("Explore variation supports direct single-pass generation only")
        if conditioning != "text":
            raise ValueError("Explore variation supports text conditioning only")
        if cfg.run_tiled_redraw:
            raise ValueError("Explore variation does not support tiled redraw")
        if selected:
            raise ValueError("Explore variation cannot be combined with creative or protocol LoRAs")
        adapter = AdapterPlan(
            SDA_ADAPTER_ID, SDA_ADAPTER, 1.0, "scheduled", "runtime-gated",
        )
        return (
            DenoiseProgram(
                "explore-8", 1, "euler", "simple", 8, 1.0,
                (DenoisePhase(0, 2, (SDA_ADAPTER_ID,)), DenoisePhase(2, 8)),
            ),
            (), (adapter,),
        )
    return (
        DenoiseProgram(
            "configured", 1, cfg.sampler_name, cfg.scheduler, cfg.steps, cfg.cfg,
            (DenoisePhase(0, cfg.steps),),
        ),
        selected, (),
    )
