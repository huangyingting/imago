"""Pure model-owned render compilers; no runtime loading or finishing policy."""

from __future__ import annotations

from dataclasses import dataclass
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


def reference_roles(cfg: SupportsPlanning) -> tuple[str, ...]:
    """The conditioning role of each reference image, in the order the
    reference mode declares them; roles taking several images are numbered."""
    mode = cfg.reference_spec()
    if mode is None:
        return ()
    roles: list[str] = []
    for role in mode.roles:
        count = len(cfg.reference_paths(role.role))
        roles.extend(
            role.role if role.max == 1 else f"{role.role}-{index}"
            for index in range(1, count + 1)
        )
    return tuple(roles)


def selected_adapters(cfg: SupportsPlanning) -> tuple[AdapterPlan, ...]:
    from ..planning import AdapterPlan

    result = []
    catalog = cfg.resolve_lora_catalog()
    for name, strength in cfg.resolve_loras():
        entry = catalog.get(name)
        if entry is not None and entry.kind == "character":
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


def single_pass(
    cfg: SupportsPlanning,
    program_id: str,
    *,
    cfg_scale: float | None = None,
    sampler: str | None = None,
    scheduler: str | None = None,
    adapters: tuple[AdapterPlan, ...] = (),
) -> CompiledRender:
    """One denoise program over every step: edit conditioning when the
    request has references, else text; CFG guidance whenever the scale is
    not 1. ``cfg_scale``, ``sampler`` and ``scheduler`` default to the
    request's."""
    from ..planning import DenoisePhase, DenoiseProgram, GuidancePlan

    roles = reference_roles(cfg)
    scale = cfg.cfg if cfg_scale is None else cfg_scale
    return CompiledRender(
        "single-pass", "edit" if roles else "text", roles,
        DenoiseProgram(
            program_id, 1, sampler or cfg.sampler_name, scheduler or cfg.scheduler, cfg.steps, scale,
            (DenoisePhase(0, cfg.steps),),
            guidance=GuidancePlan("cfg" if scale != 1 else "none", scale),
        ),
        adapters,
    )


def compile_standard_render(cfg: SupportsPlanning) -> CompiledRender:
    """An explicit text-only compiler for backends with configured sampling."""
    return single_pass(cfg, "configured", adapters=selected_adapters(cfg))
