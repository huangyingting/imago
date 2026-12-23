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

from .backends.base import FEATURE_SETTINGS, BackendDescriptor, CapabilityContract, ReferenceMode
from .backends.render_planning import CompiledRender
from .loaders import LoraCatalogEntry
from .stages import (
    FINISH_SPECS, PRODUCT_SPECS, RENDER_SPECS, RENDER_STAGES, StageGraph, finish_graph, program_graph, render_graph,
)


PLAN_SCHEMA = 4
PROGRAM_SCHEMA = 2
ACCELERATION_MODES = frozenset({"standard", "turbo"})


class SupportsPlanning(Protocol):
    model_root: str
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
    acceleration_mode: str
    workflow: str
    sampler_name: str
    scheduler: str
    steps: int
    cfg: float
    seed: int
    batch_size: int
    visual_relay_mode: str
    reference_mode: str | None
    references: tuple[tuple[str, str, str], ...]
    reference_strength: float
    reference_variant: str
    reference_resolution: int | None
    reference_source_size: bool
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
    loras: list[tuple[str, float]]
    seed_variance_strength: float
    prompt_adherence_strength: float
    prompt_adherence_text_scale: float
    negative_guidance_strength: float
    negative_prompt: str
    extension: str
    quality: int

    def resolve_size(self) -> tuple[int, int]: ...

    def resolve_loras(self) -> list[tuple[str, float]]: ...

    def resolve_lora_catalog(self) -> dict[str, LoraCatalogEntry]: ...

    def reference_spec(self) -> ReferenceMode | None: ...

    def reference_paths(self, role: str) -> tuple[str, ...]: ...


#: The names the Studio shows for the finishing stages a plan lists.
FINISH_STAGE_LABELS = {
    "tiled-redraw": "Tiled redraw",
    "model-upscale": "Model upscale",
    "seedvr2": "SeedVR2",
    "blend": "Blend",
    "cleanup": "Cleanup",
    "restoration": "Restore",
    "tonal-balance": "Tonal balance",
    "dlss5": "DLSS 5",
}

#: Model-independent finishing stages every backend's plan may use.
SHARED_FINISH_CAPABILITIES = {
    item.capability_id: item for item in (
        CapabilityContract(f"finish.{name}", 1, "finish", description)
        for name, description in (
            ("model-upscale", "Direct model upscale to the output size"),
            ("seedvr2", "SeedVR2 neural upscaling"),
            ("blend", "Conventional detail blend"),
            ("cleanup", "Edge-aware final cleanup"),
            ("restoration", "Selectable same-resolution restoration"),
            ("tonal-balance", "Neutral final tonal balance"),
            ("dlss5", "DLSS5NR same-resolution enhancement"),
        )
    )
}


def capabilities_for(backend_id: str) -> dict[str, CapabilityContract]:
    """The capability contracts ``backend_id`` declares, plus shared finishing."""
    from .backends.registry import descriptor_for

    descriptor = descriptor_for(backend_id)
    if not descriptor.capabilities:
        raise ValueError(
            f"no capability contracts registered for backend {backend_id!r}"
        )
    return {
        **SHARED_FINISH_CAPABILITIES,
        **{contract.capability_id: contract for contract in descriptor.capabilities},
    }


def _compile_for_backend(backend_id: str, cfg: SupportsPlanning) -> CompiledRender:
    from .backends.registry import descriptor_for

    return descriptor_for(backend_id).compiler()(cfg)


@dataclass(frozen=True)
class GenerationIntent:
    """Small semantic request resolved independently of implementation details."""

    width: int
    height: int
    seed: int
    batch_size: int
    workflow: str = "standard"
    reference_roles: tuple[str, ...] = ()
    task: str = "text_to_image"

    def as_json(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "canvas": {"width": self.width, "height": self.height},
            "seed": str(self.seed),
            "batch_size": self.batch_size,
            "workflow": self.workflow,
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
class GuidancePlan:
    """The denoiser's positive/negative prediction composition."""

    mode: str = "none"
    scale: float = 1.0
    negative_strength: float = 0.0
    negative_steps: int = 0

    def __post_init__(self) -> None:
        if not self.mode:
            raise ValueError("guidance mode is required")

    def as_json(self) -> dict[str, Any]:
        payload = {"mode": self.mode, "scale": self.scale}
        if self.negative_strength:
            payload.update(
                negative_strength=self.negative_strength,
                negative_steps=self.negative_steps,
            )
        return payload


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
    backend_id: str
    bundle_id: str
    static_adapters: tuple[AdapterPlan, ...] = ()
    runtime_adapters: tuple[AdapterPlan, ...] = ()
    acceleration_mode: str = "standard"

    def as_json(self) -> dict[str, Any]:
        payload = {
            "backend": self.backend_id,
            "bundle": self.bundle_id,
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
            "acceleration_mode": self.acceleration_mode,
        }
        return payload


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
    position: str | None = None
    model: str | None = None
    backend_id: str | None = None

    def as_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"id": self.stage_id, "revision": self.revision}
        if self.model is not None:
            payload["model"] = self.model
        if self.backend_id is not None:
            payload["backend_id"] = self.backend_id
        return payload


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
    delivery: DeliveryPlan
    policy_id: str
    policy_revision: int
    enhancement_id: str
    enhancement_revision: int
    capability_ids: tuple[str, ...]
    schema: int = PLAN_SCHEMA
    fingerprint: str = field(init=False)

    @property
    def program_graph(self) -> StageGraph:
        return program_graph(self.render_graph, self.finish_graph)

    @property
    def finish_graph(self) -> StageGraph:
        return finish_graph(self.finish)

    @property
    def render_graph(self) -> StageGraph:
        return render_graph(RENDER_STAGES, self.intent.reference_roles)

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
            "program_version": PROGRAM_SCHEMA,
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
                    "revision": _capability_revision(
                        self.render.foundation.backend_id, capability_id,
                    ),
                }
                for capability_id in self.capability_ids
            ],
            "render": self.render.as_json(),
            "render_graph": self.render_graph.as_json(),
            "program_graph": self.program_graph.as_json(),
            "finish": [stage.as_json() for stage in self.finish],
            "finish_graph": self.finish_graph.as_json(),
            "delivery": self.delivery.as_json(),
        }
        if include_fingerprint:
            payload["fingerprint"] = self.fingerprint
        return payload


def _capability_revision(backend_id: str, capability_id: str) -> int | None:
    try:
        contract = capabilities_for(backend_id).get(capability_id)
    except ValueError:
        contract = SHARED_FINISH_CAPABILITIES.get(capability_id)
    return contract.revision if contract is not None else None


def guidance_capability_id(mode: str) -> str:
    return f"guidance.{mode.replace('_', '-')}"


def _foundation(cfg: SupportsPlanning, compiled: CompiledRender, backend_id: str) -> FoundationPlan:
    from .backends.registry import descriptor_for
    from .bundles import bundle_id_for_model, declared_bundle, template_bundle

    model = cfg.dit_model_name
    text_encoder, vae = cfg.text_encoder_model_name, cfg.vae_name
    decode_vae = cfg.decode_vae_name or vae
    bundle_id = getattr(cfg, "bundle_id", None) or bundle_id_for_model(model) or backend_id
    bundle = declared_bundle(bundle_id)
    if bundle is not None and bundle.backend != backend_id:
        raise ValueError(
            f"model bundle {bundle_id!r} belongs to {bundle.backend!r}, not {backend_id!r}"
        )
    if bundle is not None:
        model = bundle.model
    # Backends whose components follow the service configuration keep the
    # configured text encoder and VAE; others take their bundle's.
    if descriptor_for(backend_id).local_finetune_assets == "template":
        bundle = bundle or template_bundle(backend_id)
        if bundle is not None:
            names = {component.role: component.name for component in bundle.components}
            text_encoder = names.get("text_encoder", text_encoder)
            vae = names.get("vae", vae)
            decode_vae = cfg.decode_vae_name or names.get("decode_vae", vae)
    return FoundationPlan(
        model=model,
        text_encoder=text_encoder,
        vae=vae,
        decode_vae=decode_vae,
        dtype=str(cfg.dtype).removeprefix("torch."),
        fp8_backend=cfg.fp8_backend,
        int8_backend=cfg.int8_backend,
        static_adapters=compiled.static_adapters,
        runtime_adapters=compiled.runtime_adapters,
        backend_id=backend_id,
        bundle_id=bundle_id,
        acceleration_mode=cfg.acceleration_mode,
    )


def _finish(cfg: SupportsPlanning) -> tuple[FinishStagePlan, ...]:
    from .bundles import backend_for_model

    redraw_model = cfg.tiled_redraw_model_name
    redraw_backend = (
        backend_for_model(cfg.model_root, redraw_model)
        if redraw_model
        else None
    )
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
        FinishStagePlan(
            stage_id,
            position=cfg.dlss5_position if stage_id == "dlss5" else None,
            model=redraw_model if stage_id == "tiled-redraw" and redraw_model else None,
            backend_id=redraw_backend if stage_id == "tiled-redraw" and redraw_model else None,
        )
        for stage_id, is_enabled in enabled
        if is_enabled
    )


def validate_execution_plan(plan: ExecutionPlan) -> None:
    """Validate global composition invariants after policy resolution."""

    if plan.render.foundation.acceleration_mode not in ACCELERATION_MODES:
        raise ValueError(
            f"unsupported acceleration mode {plan.render.foundation.acceleration_mode!r}"
        )
    plan.finish_graph.validate()
    plan.render_graph.validate(RENDER_SPECS)
    plan.program_graph.validate({**RENDER_SPECS, **FINISH_SPECS, **PRODUCT_SPECS})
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

    guidance_id = guidance_capability_id(plan.render.denoise.guidance.mode)
    if guidance_id not in plan.capability_ids:
        raise ValueError(
            f"plan guidance {plan.render.denoise.guidance.mode!r} is not declared as a capability"
        )
    backend_id = plan.render.foundation.backend_id
    contracts = capabilities_for(backend_id)
    # The backend that redraws owns the refine capabilities: a named refine
    # model's backend, otherwise the render's own.
    redraw_stage = next((s for s in plan.finish if s.stage_id == "tiled-redraw"), None)
    redraw_backend_id = (
        redraw_stage.backend_id
        if redraw_stage is not None and redraw_stage.backend_id is not None
        else backend_id
    )
    redraw_contracts = capabilities_for(redraw_backend_id)
    slots: dict[str, str] = {}
    for capability_id in plan.capability_ids:
        refine = capability_id in {"finish.tiled-redraw", "finish.color-match"}
        owner = redraw_backend_id if refine else backend_id
        contract = (redraw_contracts if refine else contracts).get(capability_id)
        if contract is None:
            raise ValueError(
                f"capability {capability_id!r} is not registered for backend {owner!r}"
            )
        if contract.slot in {"conditioning", "denoise", "render", "guidance"}:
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




def reject_unread_negative_weights(descriptor: BackendDescriptor, negative_prompt: str) -> None:
    """Reject ``(concept:weight)`` negatives for a model that would encode
    the syntax as literal text (``BackendDescriptor.weighted_negative_prompt``)."""
    from .negative_prompt import has_weighted_concepts

    if not descriptor.weighted_negative_prompt and has_weighted_concepts(negative_prompt):
        raise ValueError(
            f"{descriptor.display_name} does not read weighted negative concepts such as "
            "(concept:1.5); remove the weights from the negative prompt"
        )


def validate_backend_request(cfg: SupportsPlanning, descriptor: BackendDescriptor) -> None:
    """Reject settings the selected backend does not declare it supports."""
    from .model_layout import vae_latent_arch

    name = descriptor.display_name
    for feature, settings in FEATURE_SETTINGS.items():
        if settings.in_use(cfg) and not descriptor.takes(feature):
            raise ValueError(f"{name} does not support {settings.label}")
    if cfg.cfg != 1 or cfg.negative_guidance_strength:
        # The negative prompt is encoded only for guidance.
        reject_unread_negative_weights(descriptor, cfg.negative_prompt)
    if cfg.visual_relay_mode != "off" and not descriptor.supports("visual_relay"):
        raise ValueError(f"{name} does not support visual relay")
    _validate_references(cfg, descriptor)
    if cfg.decode_vae_name is not None and vae_latent_arch(cfg.decode_vae_name) not in {
        None, descriptor.latent_arch,
    }:
        raise ValueError(
            f"{name} cannot use separate decode VAE {cfg.decode_vae_name!r}: "
            "it does not decode this model's latents"
        )
    if cfg.sampler_name not in descriptor.samplers:
        raise ValueError(
            f"{name} sampler must be one of: {', '.join(descriptor.samplers)} "
            f"(got {cfg.sampler_name!r})"
        )
    if cfg.scheduler not in descriptor.schedulers:
        raise ValueError(
            f"{name} scheduler must be one of: {', '.join(descriptor.schedulers)} "
            f"(got {cfg.scheduler!r})"
        )
    if descriptor.guidance_modes == ("none",) and cfg.cfg != 1:
        raise ValueError(f"{name} requires CFG 1 (no CFG)")
    if descriptor.minimum_cfg is not None and cfg.cfg < descriptor.minimum_cfg:
        raise ValueError(f"{name} requires CFG >= {descriptor.minimum_cfg:g}")
    task, label = _requested_task(cfg)
    if task in descriptor.cfg_free_tasks and cfg.cfg != 1:
        raise ValueError(f"{name} {label} requires CFG 1")
    _validate_canvas(cfg, descriptor)


def _requested_task(cfg: SupportsPlanning) -> tuple[str | None, str]:
    """The task beyond text to image the request performs, and its label:
    visual relay or the selected reference mode's task."""
    if cfg.visual_relay_mode != "off":
        return "visual_relay", "visual relay"
    mode = cfg.reference_spec()
    return (mode.task, mode.label) if mode is not None else (None, "")


def _validate_references(cfg: SupportsPlanning, descriptor: BackendDescriptor) -> None:
    """The reference mode, its images by role and its options, as the
    selected model declares them."""
    name = descriptor.display_name
    if cfg.reference_mode is None:
        if cfg.references:
            raise ValueError("reference images require a reference mode")
        return
    mode = descriptor.reference_mode(cfg.reference_mode)
    if mode is None:
        offered = ", ".join(item.id for item in descriptor.reference_modes) or "none"
        raise ValueError(
            f"{name} does not offer the {cfg.reference_mode!r} reference mode (offers: {offered})"
        )
    unknown = sorted({role for role, _path, _id in cfg.references} - {item.role for item in mode.roles})
    if unknown:
        raise ValueError(f"{mode.label} does not take {unknown[0]!r} images")
    for role in mode.roles:
        count = len(cfg.reference_paths(role.role))
        if not role.min <= count <= role.max:
            bound = f"exactly {role.min}" if role.min == role.max else (
                f"at most {role.max}" if count > role.max else f"at least {role.min}"
            )
            raise ValueError(f"{mode.label} takes {bound} {role.role!r} image(s) (got {count})")
    if mode.strength is None:
        if cfg.reference_strength != 1.0:
            raise ValueError(f"{mode.label} does not take a strength")
    elif not mode.strength[0] <= cfg.reference_strength <= mode.strength[1]:
        low, high = mode.strength
        raise ValueError(f"{mode.label} strength must be between {low:g} and {high:g}")
    if cfg.reference_variant not in (mode.variants or ("",)):
        choices = ", ".join(mode.variants) or "none"
        raise ValueError(f"{mode.label} variant must be one of: {choices}")
    if not mode.source_canvas and (cfg.reference_resolution is not None or cfg.reference_source_size):
        raise ValueError(f"{mode.label} renders at the requested size")


def _validate_canvas(cfg: SupportsPlanning, descriptor: BackendDescriptor) -> None:
    """The canvas the backend's resolution policy allows."""
    name, policy = descriptor.display_name, descriptor.resolution
    width, height = cfg.resolve_size()
    if width % policy.multiple or height % policy.multiple:
        raise ValueError(f"{name} dimensions must be multiples of {policy.multiple}")
    if min(width, height) < policy.min_dimension:
        raise ValueError(
            f"{name} dimensions must be at least {policy.min_dimension}px (got {width}x{height})"
        )
    if max(width, height) > policy.max_dimension:
        raise ValueError(
            f"{name} dimensions must be at most {policy.max_dimension}px (got {width}x{height})"
        )
    if width * height > policy.max_pixels:
        raise ValueError(f"{name} canvas must not exceed {policy.max_pixels:,} pixels (got {width}x{height})")
    if policy.max_aspect is not None and max(width, height) / min(width, height) > policy.max_aspect:
        raise ValueError(f"{name} aspect ratio must be at most {policy.max_aspect:g}:1 (got {width}x{height})")
    task, label = _requested_task(cfg)
    limit = policy.task_max_pixels.get(task) if task else None
    if limit is not None and width * height > limit:
        raise ValueError(
            f"{name} {label} canvas must not exceed {limit:,} pixels; "
            "enlarge it in finishing instead"
        )


def resolve_execution_plan(cfg: SupportsPlanning) -> ExecutionPlan:
    """Compile a validated immutable plan from one workflow snapshot."""
    from .backends.registry import descriptor_for
    from .bundles import backend_for_model

    backend_id = getattr(cfg, "backend_id", None) or backend_for_model(
        cfg.model_root, cfg.dit_model_name,
    )
    descriptor = descriptor_for(backend_id)
    if cfg.workflow not in descriptor.workflow_ids():
        choices = ", ".join(descriptor.workflow_ids())
        raise ValueError(
            f"{descriptor.display_name} does not offer the {cfg.workflow!r} workflow; "
            f"choose one of: {choices}"
        )
    validate_backend_request(cfg, descriptor)
    capabilities_for(backend_id)
    compiled = _compile_for_backend(backend_id, cfg)
    strategy, conditioning, roles = compiled.strategy, compiled.conditioning, compiled.roles
    denoise = compiled.denoise
    width, height = cfg.resolve_size()
    capability_ids = [
        (
            "render.visual-relay"
            if strategy == "visual-relay"
            else f"conditioning.{conditioning}"
        ),
        compiled.denoise_capability_id(),
        guidance_capability_id(denoise.guidance.mode),
    ]
    finish = _finish(cfg)
    capability_ids.extend(f"finish.{stage.stage_id}" for stage in finish)
    plan = ExecutionPlan(
        intent=GenerationIntent(
            width,
            height,
            cfg.seed,
            cfg.batch_size,
            cfg.workflow,
            roles,
            mode.task if (mode := cfg.reference_spec()) is not None else "text_to_image",
        ),
        render=RenderPlan(
            strategy,
            _foundation(cfg, compiled, backend_id),
            ConditioningPlan(conditioning, reference_roles=roles),
            denoise,
        ),
        finish=finish,
        delivery=DeliveryPlan(cfg.extension, cfg.quality),
        policy_id=cfg.pipeline_profile,
        policy_revision=cfg.profile_revision,
        enhancement_id=cfg.enhancement_preset,
        enhancement_revision=cfg.enhancement_revision,
        capability_ids=tuple(capability_ids),
    )
    validate_execution_plan(plan)
    return plan
