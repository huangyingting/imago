"""Pure model-owned render compilers; no runtime loading or finishing policy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..planning import SupportsPlanning


@dataclass(frozen=True)
class AdapterPlan:
    """One adapter with an explicit semantic role and loading lifecycle."""

    adapter_id: str
    model: str
    strength: float
    role: str
    lifecycle: str

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.adapter_id,
            "model": self.model,
            "strength": self.strength,
            "role": self.role,
            "lifecycle": self.lifecycle,
        }


def request_adapters(cfg: Any, lifecycle: str) -> tuple[AdapterPlan, ...]:
    """The request's LoRAs as adapters loaded by ``lifecycle``, each with the
    role its catalogue entry gives it: ``character``, its kind when it is
    style-reference compatible, else ``creative``."""
    catalog = cfg.resolve_lora_catalog()
    adapters = []
    for name, strength in cfg.resolve_loras():
        entry = catalog.get(name)
        if entry is not None and entry.kind == "character":
            role = "character"
        elif entry is not None and entry.style_reference_compatible:
            role = entry.kind
        else:
            role = "creative"
        adapters.append(AdapterPlan(f"{role}.{name}", name, float(strength), role, lifecycle))
    return tuple(adapters)


@dataclass(frozen=True)
class DenoisePhase:
    """Half-open step range on one shared denoise schedule."""

    start_step: int
    end_step: int
    active_runtime_adapters: tuple[str, ...] = ()

    def as_json(self) -> dict[str, Any]:
        return {
            "start_step": self.start_step,
            "end_step": self.end_step,
            "active_runtime_adapters": list(self.active_runtime_adapters),
        }


@dataclass(frozen=True)
class RuntimeAdapterWindow:
    """Half-open step range in which one runtime-gated adapter is active."""

    adapter_id: str
    start_step: int
    end_step: int


@dataclass(frozen=True)
class GuidancePlan:
    """The denoiser's positive/negative prediction composition."""

    mode: str = "none"
    scale: float = 1.0
    negative_strength: float = 0.0
    negative_steps: int = 0
    #: Share of the steps CFG applies to (the model's ``cfg_cutoff``).
    cutoff: float = 1.0

    def __post_init__(self) -> None:
        if not self.mode:
            raise ValueError("guidance mode is required")

    @property
    def uses_negative(self) -> bool:
        """Whether the denoiser reads a negative prediction."""
        return self.mode != "none"

    def as_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"mode": self.mode, "scale": self.scale}
        if self.cutoff < 1:
            payload["cutoff"] = self.cutoff
        if self.negative_strength:
            payload.update(
                negative_strength=self.negative_strength,
                negative_steps=self.negative_steps,
            )
        return payload


def guidance_plan(
    scale: float, *, cutoff: float = 1.0, negative_strength: float = 0.0, negative_steps: int = 0,
) -> GuidancePlan:
    """CFG at ``scale`` over the first ``cutoff`` share of the steps (none at
    scale 1), or, given a ``negative_strength``, negative-conditioning
    guidance over the first ``negative_steps``."""
    if negative_strength:
        return GuidancePlan("early_negative", scale, negative_strength, negative_steps)
    if scale != 1:
        return GuidancePlan("cfg", scale, cutoff=cutoff)
    return GuidancePlan("none", 1.0)


@dataclass(frozen=True)
class DenoiseProgram:
    """One immutable schedule split into contiguous adapter phases."""

    program_id: str
    revision: int
    sampler: str
    scheduler: str
    steps: int
    cfg: float
    phases: tuple[DenoisePhase, ...]
    guidance: GuidancePlan = field(default_factory=GuidancePlan)

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.program_id,
            "revision": self.revision,
            "sampler": self.sampler,
            "scheduler": self.scheduler,
            "steps": self.steps,
            "cfg": self.cfg,
            "guidance": self.guidance.as_json(),
            "phases": [phase.as_json() for phase in self.phases],
        }


def adapter_windows(program: DenoiseProgram) -> tuple[RuntimeAdapterWindow, ...]:
    """The step window of every runtime adapter the program's phases activate."""
    return tuple(
        RuntimeAdapterWindow(adapter_id, phase.start_step, phase.end_step)
        for phase in program.phases
        for adapter_id in phase.active_runtime_adapters
    )


@dataclass(frozen=True)
class CompiledRender:
    strategy: str
    conditioning: str
    roles: tuple[str, ...]
    denoise: DenoiseProgram
    static_adapters: tuple[AdapterPlan, ...] = ()
    runtime_adapters: tuple[AdapterPlan, ...] = ()
    #: The denoise capability the program satisfies, when it is not
    #: ``denoise.<program id>``.
    denoise_capability: str = ""

    def denoise_capability_id(self) -> str:
        return self.denoise_capability or f"denoise.{self.denoise.program_id}"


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
    request has references, else text; the request's negative-conditioning
    guidance, else CFG whenever the scale is not 1. ``cfg_scale``,
    ``sampler`` and ``scheduler`` default to the request's."""
    roles = reference_roles(cfg)
    scale = cfg.cfg if cfg_scale is None else cfg_scale
    return CompiledRender(
        "single-pass", "edit" if roles else "text", roles,
        DenoiseProgram(
            program_id, 1, sampler or cfg.sampler_name, scheduler or cfg.scheduler, cfg.steps, scale,
            (DenoisePhase(0, cfg.steps),),
            guidance=guidance_plan(
                scale,
                negative_strength=cfg.negative_guidance_strength,
                negative_steps=min(cfg.negative_guidance_steps, cfg.steps),
            ),
        ),
        adapters,
    )
