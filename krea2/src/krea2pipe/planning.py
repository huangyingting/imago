"""Semantic generation intent and immutable execution plans.

The public request describes what the caller wants.  The resolver compiles that
intent and the versioned deployment policy into one concrete plan before any
model is loaded.  Executors consume the plan without choosing models, schedules,
or fallbacks at runtime.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Protocol

from .loaders import LoraCatalogEntry
from .moss import MODEL_NAME, is_moss_dmd_model, is_moss_model, validate_moss_settings


PLAN_SCHEMA = 1
PERFORMANCE_MODES = frozenset({"standard", "fast"})
VARIATION_MODES = frozenset({"stable", "explore"})
DISTILL_ADAPTER = (
    "_internal/krea2-turbo-distill-4step__v1.0.0.safetensors"
)
SDA_ADAPTER = "_internal/krea2-turbo-sda__v1.0.0.safetensors"
SDA_ADAPTER_ID = "diversity.sda"
STYLE_REFERENCE_ADAPTER = (
    "_internal/ostris-krea2-style-reference__v1.0.0.safetensors"
)
STYLE_REFERENCE_ADAPTER_ID = "protocol.style-reference"


class SupportsPlanning(Protocol):
    pipeline_profile: str
    profile_revision: int
    enhancement_preset: str
    enhancement_revision: int
    dit_model_name: str
    text_encoder_model_name: str
    vae_name: str
    decode_vae_name: str | None
    dtype: Any
    fp8_backend: str
    int8_backend: str
    performance_mode: str
    variation_mode: str
    sampler_name: str
    scheduler: str
    steps: int
    cfg: float
    seed: int
    batch_size: int
    visual_relay_mode: str
    edit_enabled: bool
    structure_control_enabled: bool
    style_reference_enabled: bool
    style_reference_images: tuple[str, ...]
    run_tiled_redraw: bool
    run_color_match: bool
    run_seedvr2: bool
    run_blend: bool
    run_final_cleanup: bool
    restoration_mode: str
    run_tonal_balance: bool
    run_model_upscale: bool
    run_dlss5: bool
    dlss5_position: str
    anatomy_review: bool
    extension: str
    quality: int

    def resolve_size(self) -> tuple[int, int]: ...

    def resolve_loras(self) -> list[tuple[str, float]]: ...

    def resolve_lora_catalog(self) -> dict[str, LoraCatalogEntry]: ...


@dataclass(frozen=True)
class CapabilityContract:
    """One explicitly registered capability and its composition slot."""

    capability_id: str
    revision: int
    slot: str
    description: str
    allowed_conditioning: tuple[str, ...] = ()
    exact_sampler: str | None = None
    exact_scheduler: str | None = None
    exact_steps: int | None = None
    allows_creative_adapters: bool = True
    required_assets: tuple[str, ...] = ()

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.capability_id,
            "revision": self.revision,
            "slot": self.slot,
            "description": self.description,
            "allowed_conditioning": list(self.allowed_conditioning),
            "exact_sampler": self.exact_sampler,
            "exact_scheduler": self.exact_scheduler,
            "exact_steps": self.exact_steps,
            "allows_creative_adapters": self.allows_creative_adapters,
            "required_assets": list(self.required_assets),
        }


CAPABILITIES = {
    item.capability_id: item
    for item in (
        CapabilityContract(
            "conditioning.text",
            1,
            "conditioning",
            "Text-only Qwen conditioning",
        ),
        CapabilityContract(
            "conditioning.identity",
            1,
            "conditioning",
            "Conrad Locke clean-latent Identity Edit conditioning",
        ),
        CapabilityContract(
            "conditioning.structure",
            1,
            "conditioning",
            "Uploaded structural control",
        ),
        CapabilityContract(
            "conditioning.style-reference",
            1,
            "conditioning",
            "Ostris clean-latent style-reference conditioning",
            allows_creative_adapters=False,
            required_assets=(STYLE_REFERENCE_ADAPTER,),
        ),
        CapabilityContract(
            "render.visual-relay",
            1,
            "render",
            "Two-pass generated-reference visual translation",
        ),
        CapabilityContract(
            "denoise.moss-image",
            1,
            "denoise",
            "MOSS flow Euler, shift 5, negative-branch block-22 skipping",
            allowed_conditioning=("text",),
            exact_sampler="euler",
            exact_scheduler="moss",
            allows_creative_adapters=False,
        ),
        CapabilityContract(
            "denoise.moss-image-dmd-8",
            1,
            "denoise",
            "Eight-step MOSS Euler/shift-5 with managed distillation LoRA, no CFG",
            allowed_conditioning=("text",),
            exact_sampler="euler",
            exact_scheduler="moss",
            exact_steps=8,
            allows_creative_adapters=False,
        ),
        CapabilityContract(
            "denoise.standard",
            1,
            "denoise",
            "Configured single-schedule denoising",
        ),
        CapabilityContract(
            "denoise.fast-4",
            1,
            "denoise",
            "Four-step distilled Euler/simple denoising",
            allowed_conditioning=("text",),
            exact_sampler="euler",
            exact_scheduler="simple",
            exact_steps=4,
            required_assets=(DISTILL_ADAPTER,),
        ),
        CapabilityContract(
            "denoise.explore-8",
            1,
            "denoise",
            "Eight-step Euler/simple denoising with SDA on steps zero and one",
            allowed_conditioning=("text",),
            exact_sampler="euler",
            exact_scheduler="simple",
            exact_steps=8,
            allows_creative_adapters=False,
            required_assets=(SDA_ADAPTER,),
        ),
        CapabilityContract(
            "denoise.style-reference-8",
            1,
            "denoise",
            "Eight-step Ostris Style Reference denoising",
            allowed_conditioning=("style-reference",),
            exact_steps=8,
            allows_creative_adapters=False,
            required_assets=(STYLE_REFERENCE_ADAPTER,),
        ),
        CapabilityContract(
            "review.anatomy",
            1,
            "review",
            "Qwen anatomy review before expensive finishing",
        ),
        *(
            CapabilityContract(
                f"finish.{name}",
                1,
                "finish",
                description,
            )
            for name, description in (
                ("tiled-redraw", "Tiled latent redraw"),
                ("color-match", "Base-to-redraw color matching"),
                ("model-upscale", "Direct model upscale to the output size"),
                ("seedvr2", "SeedVR2 neural upscaling"),
                ("blend", "Conventional detail blend"),
                ("cleanup", "Edge-aware final cleanup"),
                ("restoration", "Selectable same-resolution restoration"),
                ("tonal-balance", "Neutral final tonal balance"),
                ("dlss5", "DLSS5NR same-resolution enhancement"),
            )
        ),
    )
}


@dataclass(frozen=True)
class GenerationIntent:
    """Small semantic request resolved independently of implementation details."""

    width: int
    height: int
    seed: int
    batch_size: int
    performance: str = "standard"
    variation: str = "stable"
    reference_roles: tuple[str, ...] = ()

    def as_json(self) -> dict[str, Any]:
        return {
            "canvas": {"width": self.width, "height": self.height},
            "seed": str(self.seed),
            "batch_size": self.batch_size,
            "performance": self.performance,
            "variation": self.variation,
            "reference_roles": list(self.reference_roles),
        }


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
class DenoiseProgram:
    """One immutable schedule split into contiguous adapter phases."""

    program_id: str
    revision: int
    sampler: str
    scheduler: str
    steps: int
    cfg: float
    phases: tuple[DenoisePhase, ...]

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.program_id,
            "revision": self.revision,
            "sampler": self.sampler,
            "scheduler": self.scheduler,
            "steps": self.steps,
            "cfg": self.cfg,
            "phases": [phase.as_json() for phase in self.phases],
        }


@dataclass(frozen=True)
class ConditioningPlan:
    protocol: str
    revision: int = 1
    reference_roles: tuple[str, ...] = ()

    def as_json(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "revision": self.revision,
            "reference_roles": list(self.reference_roles),
        }


@dataclass(frozen=True)
class FoundationPlan:
    model: str
    text_encoder: str
    vae: str
    decode_vae: str
    dtype: str
    fp8_backend: str
    int8_backend: str
    static_adapters: tuple[AdapterPlan, ...] = ()
    runtime_adapters: tuple[AdapterPlan, ...] = ()

    def as_json(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "text_encoder": self.text_encoder,
            "vae": self.vae,
            "decode_vae": self.decode_vae,
            "dtype": self.dtype,
            "fp8_backend": self.fp8_backend,
            "int8_backend": self.int8_backend,
            "static_adapters": [
                adapter.as_json() for adapter in self.static_adapters
            ],
            "runtime_adapters": [
                adapter.as_json() for adapter in self.runtime_adapters
            ],
        }


@dataclass(frozen=True)
class RenderPlan:
    strategy: str
    foundation: FoundationPlan
    conditioning: ConditioningPlan
    denoise: DenoiseProgram

    def as_json(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "foundation": self.foundation.as_json(),
            "conditioning": self.conditioning.as_json(),
            "denoise": self.denoise.as_json(),
        }


@dataclass(frozen=True)
class FinishStagePlan:
    stage_id: str
    revision: int = 1

    def as_json(self) -> dict[str, Any]:
        return {"id": self.stage_id, "revision": self.revision}


@dataclass(frozen=True)
class ReviewGatePlan:
    gate_id: str
    revision: int = 1

    def as_json(self) -> dict[str, Any]:
        return {"id": self.gate_id, "revision": self.revision}


@dataclass(frozen=True)
class DeliveryPlan:
    extension: str
    quality: int
    artifacts: tuple[str, ...] = ("base", "preview", "final")

    def as_json(self) -> dict[str, Any]:
        return {
            "extension": self.extension,
            "quality": self.quality,
            "artifacts": list(self.artifacts),
        }


@dataclass(frozen=True)
class ExecutionPlan:
    """Fully resolved and validated instructions for one generation."""

    intent: GenerationIntent
    render: RenderPlan
    finish: tuple[FinishStagePlan, ...]
    reviews: tuple[ReviewGatePlan, ...]
    delivery: DeliveryPlan
    policy_id: str
    policy_revision: int
    enhancement_id: str
    enhancement_revision: int
    capability_ids: tuple[str, ...]
    schema: int = PLAN_SCHEMA
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        payload = self.as_json(include_fingerprint=False)
        canonical = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        object.__setattr__(
            self,
            "fingerprint",
            hashlib.sha256(canonical).hexdigest(),
        )

    def as_json(self, *, include_fingerprint: bool = True) -> dict[str, Any]:
        payload = {
            "schema": self.schema,
            "intent": self.intent.as_json(),
            "policy": {
                "id": self.policy_id,
                "revision": self.policy_revision,
            },
            "enhancement": {
                "id": self.enhancement_id,
                "revision": self.enhancement_revision,
            },
            "capabilities": [
                {
                    "id": capability_id,
                    "revision": CAPABILITIES[capability_id].revision,
                }
                for capability_id in self.capability_ids
            ],
            "render": self.render.as_json(),
            "finish": [stage.as_json() for stage in self.finish],
            "reviews": [gate.as_json() for gate in self.reviews],
            "delivery": self.delivery.as_json(),
        }
        if include_fingerprint:
            payload["fingerprint"] = self.fingerprint
        return payload


def _conditioning(cfg: SupportsPlanning) -> tuple[str, str, tuple[str, ...]]:
    if cfg.style_reference_enabled:
        roles = tuple(
            f"style-reference-{index}"
            for index in range(1, len(cfg.style_reference_images) + 1)
        )
        return "single-pass", "style-reference", roles
    if cfg.visual_relay_mode != "off":
        return "visual-relay", "relay", ("generated-source",)
    if cfg.structure_control_enabled:
        return "structure-control", "structure", ("structure",)
    if cfg.edit_enabled:
        roles = ("scene", "subject") if getattr(cfg, "edit_scene_image", None) else ("subject",)
        return "single-pass", "identity", roles
    return "single-pass", "text", ()


def _selected_adapters(cfg: SupportsPlanning) -> tuple[AdapterPlan, ...]:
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
        result.append(
            AdapterPlan(
                adapter_id=f"{role}.{name}",
                model=name,
                strength=float(strength),
                role=role,
                lifecycle="static-merge",
            )
        )
    return tuple(result)


def _denoise_program(
    cfg: SupportsPlanning,
    strategy: str,
    conditioning: str,
    selected: tuple[AdapterPlan, ...],
) -> tuple[DenoiseProgram, tuple[AdapterPlan, ...], tuple[AdapterPlan, ...]]:
    if conditioning == "style-reference":
        character_adapters = tuple(
            item for item in selected if item.role == "character"
        )
        if len(character_adapters) > 1 or any(
            item.role not in {"character", "control", "style"}
            for item in selected
        ):
            raise ValueError(
                "Style Reference supports at most one catalogued character "
                "and only explicitly compatible LoRAs"
            )
        adapter = AdapterPlan(
            STYLE_REFERENCE_ADAPTER_ID,
            STYLE_REFERENCE_ADAPTER,
            1.0,
            "protocol",
            "static-merge",
        )
        return (
            DenoiseProgram(
                "style-reference-8",
                1,
                cfg.sampler_name,
                cfg.scheduler,
                8,
                1.0,
                (DenoisePhase(0, 8),),
            ),
            (*selected, adapter),
            (),
        )
    if cfg.performance_mode == "fast" and cfg.variation_mode == "explore":
        raise ValueError("Explore variation requires Standard performance")
    if cfg.performance_mode == "fast":
        if strategy != "single-pass":
            raise ValueError(
                "Fast performance supports direct single-pass generation only"
            )
        if conditioning != "text":
            raise ValueError("Fast performance supports text conditioning only")
        if cfg.run_tiled_redraw:
            raise ValueError(
                "Fast performance does not support tiled redraw"
            )
        adapter = AdapterPlan(
            "distillation.fast-4",
            DISTILL_ADAPTER,
            1.0,
            "protocol",
            "static-merge",
        )
        return (
            DenoiseProgram(
                "fast-4",
                1,
                "euler",
                "simple",
                4,
                1.0,
                (DenoisePhase(0, 4),),
            ),
            (*selected, adapter),
            (),
        )
    if cfg.variation_mode == "explore":
        if strategy != "single-pass":
            raise ValueError(
                "Explore variation supports direct single-pass generation only"
            )
        if conditioning != "text":
            raise ValueError("Explore variation supports text conditioning only")
        if cfg.run_tiled_redraw:
            raise ValueError(
                "Explore variation does not support tiled redraw"
            )
        if selected:
            raise ValueError(
                "Explore variation cannot be combined with creative or protocol LoRAs"
            )
        adapter = AdapterPlan(
            SDA_ADAPTER_ID,
            SDA_ADAPTER,
            1.0,
            "scheduled",
            "runtime-gated",
        )
        return (
            DenoiseProgram(
                "explore-8",
                1,
                "euler",
                "simple",
                8,
                1.0,
                (
                    DenoisePhase(0, 2, (SDA_ADAPTER_ID,)),
                    DenoisePhase(2, 8),
                ),
            ),
            (),
            (adapter,),
        )
    return (
        DenoiseProgram(
            "configured",
            1,
            cfg.sampler_name,
            cfg.scheduler,
            cfg.steps,
            cfg.cfg,
            (DenoisePhase(0, cfg.steps),),
        ),
        selected,
        (),
    )


def _finish(cfg: SupportsPlanning) -> tuple[FinishStagePlan, ...]:
    enabled = (
        ("dlss5", cfg.run_dlss5 and cfg.dlss5_position == "before-upscale"),
        ("tiled-redraw", cfg.run_tiled_redraw),
        ("color-match", cfg.run_color_match),
        ("model-upscale", cfg.run_model_upscale),
        ("seedvr2", cfg.run_seedvr2),
        ("blend", cfg.run_blend),
        ("cleanup", cfg.run_final_cleanup),
        ("restoration", cfg.restoration_mode != "off"),
        ("tonal-balance", cfg.run_tonal_balance),
        ("dlss5", cfg.run_dlss5 and cfg.dlss5_position == "final"),
    )
    return tuple(
        FinishStagePlan(stage_id)
        for stage_id, is_enabled in enabled
        if is_enabled
    )


def validate_execution_plan(plan: ExecutionPlan) -> None:
    """Validate global composition invariants after policy resolution."""

    if plan.intent.performance not in PERFORMANCE_MODES:
        raise ValueError(
            f"unsupported performance mode {plan.intent.performance!r}"
        )
    if plan.intent.variation not in VARIATION_MODES:
        raise ValueError(
            f"unsupported variation mode {plan.intent.variation!r}"
        )
    if not plan.render.denoise.phases:
        raise ValueError("denoise program must contain at least one phase")
    expected_start = 0
    active_adapters = {
        adapter.adapter_id
        for adapter in plan.render.foundation.runtime_adapters
    }
    for phase in plan.render.denoise.phases:
        if phase.start_step != expected_start:
            raise ValueError("denoise phases must be contiguous and start at zero")
        if phase.end_step <= phase.start_step:
            raise ValueError("denoise phases must contain at least one step")
        unknown = set(phase.active_runtime_adapters) - active_adapters
        if unknown:
            raise ValueError(
                "denoise phase references unknown runtime adapter "
                f"{sorted(unknown)[0]!r}"
            )
        expected_start = phase.end_step
    if expected_start != plan.render.denoise.steps:
        raise ValueError("denoise phases must cover the complete schedule")

    slots: dict[str, str] = {}
    for capability_id in plan.capability_ids:
        contract = CAPABILITIES.get(capability_id)
        if contract is None:
            raise ValueError(f"unknown capability {capability_id!r}")
        if contract.slot in {"conditioning", "denoise", "render"}:
            previous = slots.setdefault(contract.slot, capability_id)
            if previous != capability_id:
                raise ValueError(
                    f"capabilities {previous!r} and {capability_id!r} "
                    f"both occupy {contract.slot!r}"
                )
        if (
            contract.allowed_conditioning
            and plan.render.conditioning.protocol
            not in contract.allowed_conditioning
        ):
            raise ValueError(
                f"capability {capability_id!r} does not support "
                f"{plan.render.conditioning.protocol!r} conditioning"
            )
        denoise = plan.render.denoise
        for expected, actual, label in (
            (contract.exact_sampler, denoise.sampler, "sampler"),
            (contract.exact_scheduler, denoise.scheduler, "scheduler"),
            (contract.exact_steps, denoise.steps, "steps"),
        ):
            if expected is not None and actual != expected:
                raise ValueError(
                    f"capability {capability_id!r} requires {label}={expected!r}"
                )
        if not contract.allows_creative_adapters and any(
            adapter.role == "creative"
            for adapter in plan.render.foundation.static_adapters
        ):
            raise ValueError(
                f"capability {capability_id!r} does not allow creative adapters"
            )


def resolve_execution_plan(cfg: SupportsPlanning) -> ExecutionPlan:
    """Compile a validated immutable plan from one workflow snapshot."""

    if cfg.performance_mode not in PERFORMANCE_MODES:
        choices = ", ".join(sorted(PERFORMANCE_MODES))
        raise ValueError(f"performance-mode must be one of: {choices}")
    if cfg.variation_mode not in VARIATION_MODES:
        choices = ", ".join(sorted(VARIATION_MODES))
        raise ValueError(f"variation-mode must be one of: {choices}")

    strategy, conditioning, roles = _conditioning(cfg)
    moss = is_moss_model(cfg.dit_model_name)
    dmd = is_moss_dmd_model(cfg.dit_model_name)
    component_model = MODEL_NAME if dmd else cfg.dit_model_name
    if moss:
        validate_moss_settings(cfg)
        denoise = DenoiseProgram(
            "moss-image-dmd-8" if dmd else "moss-image",
            1, "euler", "moss", cfg.steps, cfg.cfg,
            (DenoisePhase(0, cfg.steps),),
        )
        static_adapters, runtime_adapters = (), ()
    else:
        selected = _selected_adapters(cfg)
        denoise, static_adapters, runtime_adapters = _denoise_program(
            cfg, strategy, conditioning, selected,
        )
    width, height = cfg.resolve_size()
    capability_ids = [
        (
            "render.visual-relay"
            if strategy == "visual-relay"
            else f"conditioning.{conditioning}"
        ),
        f"denoise.{denoise.program_id}"
        if denoise.program_id != "configured"
        else "denoise.standard",
    ]
    finish = _finish(cfg)
    capability_ids.extend(f"finish.{stage.stage_id}" for stage in finish)
    reviews = (
        (ReviewGatePlan("anatomy"),)
        if cfg.anatomy_review
        else ()
    )
    capability_ids.extend(f"review.{gate.gate_id}" for gate in reviews)
    plan = ExecutionPlan(
        intent=GenerationIntent(
            width,
            height,
            cfg.seed,
            cfg.batch_size,
            cfg.performance_mode,
            cfg.variation_mode,
            roles,
        ),
        render=RenderPlan(
            strategy,
            FoundationPlan(
                model=cfg.dit_model_name,
                text_encoder=f"{component_model}/text_encoder" if moss else cfg.text_encoder_model_name,
                vae=f"{component_model}/vae" if moss else cfg.vae_name,
                decode_vae=f"{component_model}/vae" if moss else cfg.decode_vae_name or cfg.vae_name,
                dtype=str(cfg.dtype).removeprefix("torch."),
                fp8_backend=cfg.fp8_backend,
                int8_backend=cfg.int8_backend,
                static_adapters=static_adapters,
                runtime_adapters=runtime_adapters,
            ),
            ConditioningPlan(conditioning, reference_roles=roles),
            denoise,
        ),
        finish=finish,
        reviews=reviews,
        delivery=DeliveryPlan(cfg.extension, cfg.quality),
        policy_id=cfg.pipeline_profile,
        policy_revision=cfg.profile_revision,
        enhancement_id=cfg.enhancement_preset,
        enhancement_revision=cfg.enhancement_revision,
        capability_ids=tuple(capability_ids),
    )
    validate_execution_plan(plan)
    return plan
