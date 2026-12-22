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
    edit_name = cfg.edit_lora_name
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

    editing = bool(cfg.edit_source_image)
    return CompiledRender(
        "single-pass", "edit" if editing else "text", ("source", "mask") if editing and cfg.edit_mask_image else (("source",) if editing else ()),
        DenoiseProgram(
            "configured", 1, cfg.sampler_name, cfg.scheduler, cfg.steps, cfg.cfg,
            (DenoisePhase(0, cfg.steps),),
            guidance=GuidancePlan("cfg" if cfg.cfg != 1 else "none", cfg.cfg),
        ),
        selected_adapters(cfg),
    )
