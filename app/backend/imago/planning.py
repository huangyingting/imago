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
from typing import Any, Callable, Protocol

from .backends.render_planning import (
    CompiledRender,
    compile_krea2_render,
    compile_standard_render,
)
from .loaders import LoraCatalogEntry
from .stages import FINISH_SPECS, PRODUCT_SPECS, RENDER_SPECS, StageGraph, finish_graph, program_graph, render_graph


PLAN_SCHEMA = 2
PROGRAM_SCHEMA = 2
DEFAULT_BACKEND_ID = "krea2"
DEFAULT_BUNDLE_ID = "krea2"
GUIDANCE_MODES = frozenset({"none", "cfg", "true_cfg", "krea2_negative"})
PERFORMANCE_MODES = frozenset({"standard", "fast"})
ACCELERATION_MODES = frozenset({"standard", "turbo"})
VARIATION_MODES = frozenset({"stable", "explore"})
DISTILL_ADAPTER = (
    "_internal/krea2/krea2-turbo-distill-4step__v1.1.0.safetensors"
)
SDA_ADAPTER = "_internal/krea2/krea2-turbo-sda__v1.0.0.safetensors"
SDA_ADAPTER_ID = "diversity.sda"
STYLE_REFERENCE_ADAPTER = (
    "_internal/krea2/ostris-krea2-style-reference__v1.0.0.safetensors"
)
STYLE_REFERENCE_ADAPTER_ID = "protocol.style-reference"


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

KREA2_CAPABILITIES = {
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
                f"guidance.{name}", 1, "guidance", description,
            )
            for name, description in (
                ("none", "Positive prediction only"),
                ("cfg", "Classifier-free guidance"),
                ("krea2-negative", "Weighted-negative guidance on early steps"),
            )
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
            )
        ),
        *SHARED_FINISH_CAPABILITIES.values(),
    )
}

CAPABILITIES = KREA2_CAPABILITIES
MOSS_IMAGE_CAPABILITIES = {
    "conditioning.text": CapabilityContract(
        "conditioning.text", 1, "conditioning",
        "Literal Qwen3.5 text and JSON layout conditioning",
    ),
    "denoise.moss-image": CapabilityContract(
        "denoise.moss-image", 1, "denoise",
        "MOSS universal FlowMatch sampling with full-model CFG",
        allowed_conditioning=("text",),
        allows_creative_adapters=True,
    ),
    "denoise.moss-image-fast-dmd": CapabilityContract(
        "denoise.moss-image-fast-dmd", 1, "denoise",
        "MOSS 12-step semi-distilled sampling with built-in DMD LoRA at 0.5 strength",
        allowed_conditioning=("text",),
        allows_creative_adapters=True,
    ),
    "denoise.moss-image-moody-v2": CapabilityContract(
        "denoise.moss-image-moody-v2", 1, "denoise",
        "Moody MOSS V2 Euler/beta sampling with full-model CFG",
        allowed_conditioning=("text",),
        exact_sampler="euler", exact_scheduler="beta", exact_steps=25,
        allows_creative_adapters=True,
    ),
    "denoise.moss-image-pornmaster-v2": CapabilityContract(
        "denoise.moss-image-pornmaster-v2", 1, "denoise",
        "PornMaster MOSS V2 ER-SDE/simple with early negative layer-22 skipping",
        allowed_conditioning=("text",),
        exact_sampler="er_sde", exact_scheduler="simple", exact_steps=25,
        allows_creative_adapters=True,
    ),
    "denoise.moss-image-two-pass": CapabilityContract(
        "denoise.moss-image-two-pass", 1, "denoise",
        "MOSS V5 ER-SDE coarse generation and 1.5x latent refinement",
        allowed_conditioning=("text",),
        exact_sampler="er_sde", exact_scheduler="simple", exact_steps=25,
        allows_creative_adapters=True,
    ),
    "finish.tiled-redraw": KREA2_CAPABILITIES["finish.tiled-redraw"],
    "finish.color-match": KREA2_CAPABILITIES["finish.color-match"],
    **SHARED_FINISH_CAPABILITIES,
    **{
        key: KREA2_CAPABILITIES[key]
        for key in ("guidance.none", "guidance.cfg")
    },
}
MOSS_IMAGE_DMD_CAPABILITIES = {
    **{
        key: contract for key, contract in MOSS_IMAGE_CAPABILITIES.items()
        if key not in {
            "guidance.cfg",
            "finish.tiled-redraw",
            "finish.color-match",
            "denoise.moss-image",
            "denoise.moss-image-fast-dmd",
            "denoise.moss-image-moody-v2",
            "denoise.moss-image-pornmaster-v2",
            "denoise.moss-image-two-pass",
        }
    },
    "denoise.moss-image-dmd-8": CapabilityContract(
        "denoise.moss-image-dmd-8", 1, "denoise",
        "Managed eight-step MOSS DMD with no CFG",
        allowed_conditioning=("text",),
        exact_sampler="euler", exact_scheduler="moss", exact_steps=8,
        allows_creative_adapters=False,
    ),
}
Z_IMAGE_CAPABILITIES = {
    "conditioning.text": CapabilityContract(
        "conditioning.text", 1, "conditioning",
        "Qwen3 4B text conditioning",
    ),
    "denoise.z-image-turbo": CapabilityContract(
        "denoise.z-image-turbo", 1, "denoise",
        "Z-Image Turbo FlowMatch Euler sampling with no CFG",
        allowed_conditioning=("text",),
        exact_sampler="euler", exact_scheduler="simple",
        allows_creative_adapters=False,
    ),
    "guidance.none": KREA2_CAPABILITIES["guidance.none"],
    "finish.tiled-redraw": KREA2_CAPABILITIES["finish.tiled-redraw"],
    "finish.color-match": KREA2_CAPABILITIES["finish.color-match"],
    **SHARED_FINISH_CAPABILITIES,
}
QWEN_IMAGE_CAPABILITIES = {
    "conditioning.text": CapabilityContract(
        "conditioning.text", 1, "conditioning",
        "Qwen3-VL 8B text conditioning for Qwen Image 2.1",
    ),
    "conditioning.edit": CapabilityContract(
        "conditioning.edit", 1, "conditioning",
        "Qwen3-VL 8B multi-image instruction editing with reference VAE latents",
    ),
    "denoise.qwen-image-2.1": CapabilityContract(
        "denoise.qwen-image-2.1", 1, "denoise",
        "Qwen Image 2.1 FlowMatch sampling with Prefix KV Cache",
        allowed_conditioning=("text", "edit"),
        allows_creative_adapters=False,
    ),
    "guidance.none": KREA2_CAPABILITIES["guidance.none"],
    "guidance.cfg": KREA2_CAPABILITIES["guidance.cfg"],
    "finish.tiled-redraw": KREA2_CAPABILITIES["finish.tiled-redraw"],
    "finish.color-match": KREA2_CAPABILITIES["finish.color-match"],
    **SHARED_FINISH_CAPABILITIES,
}


def _compile_moss_render(cfg: SupportsPlanning) -> CompiledRender:
    from .backends.moss_image.planning import compile_render

    return compile_render(cfg)


def _compile_moss_dmd_render(cfg: SupportsPlanning) -> CompiledRender:
    from .backends.moss_image.planning import compile_dmd_render

    return compile_dmd_render(cfg)


def _compile_z_image_render(cfg: SupportsPlanning) -> CompiledRender:
    from .backends.z_image import compile_render

    return compile_render(cfg)


def _compile_qwen_image_render(cfg: SupportsPlanning) -> CompiledRender:
    from .backends.qwen_image import compile_render

    return compile_render(cfg)


_CAPABILITY_TABLES: dict[str, dict[str, CapabilityContract]] = {
    "krea2": KREA2_CAPABILITIES,
    "moss_image": MOSS_IMAGE_CAPABILITIES,
    "moss_image_dmd": MOSS_IMAGE_DMD_CAPABILITIES,
    "z_image": Z_IMAGE_CAPABILITIES,
    "qwen_image": QWEN_IMAGE_CAPABILITIES,
}
_RENDER_PLANNERS: dict[str, Callable[[SupportsPlanning], CompiledRender]] = {
    "krea2": compile_krea2_render,
    "moss_image": _compile_moss_render,
    "moss_image_dmd": _compile_moss_dmd_render,
    "z_image": _compile_z_image_render,
    "qwen_image": _compile_qwen_image_render,
}


def register_capabilities(
    backend_id: str,
    contracts: tuple[CapabilityContract, ...] | list[CapabilityContract],
    *,
    replace: bool = False,
    render_planner: Callable[[SupportsPlanning], CompiledRender] = compile_standard_render,
) -> None:
    """Register a backend's contracts and pure render compiler together."""
    if backend_id in _CAPABILITY_TABLES and not replace:
        raise ValueError(f"capabilities for backend {backend_id!r} are already registered")
    table = {}
    for contract in contracts:
        if contract.capability_id in table:
            raise ValueError(
                f"duplicate capability {contract.capability_id!r} for backend {backend_id!r}"
            )
        table[contract.capability_id] = contract
    _CAPABILITY_TABLES[backend_id] = table
    _RENDER_PLANNERS[backend_id] = render_planner


def unregister_capabilities(backend_id: str) -> None:
    if backend_id == DEFAULT_BACKEND_ID:
        raise ValueError("the default backend's capabilities are permanent")
    _CAPABILITY_TABLES.pop(backend_id, None)
    _RENDER_PLANNERS.pop(backend_id, None)


def capabilities_for(backend_id: str) -> dict[str, CapabilityContract]:
    table = _CAPABILITY_TABLES.get(backend_id)
    if table is None:
        from .backends.registry import UnknownBackend, get_backend

        try:
            backend = get_backend(backend_id)
        except UnknownBackend:
            backend = None
        if backend is not None and hasattr(backend, "capabilities"):
            table = backend.capabilities()
    if table is None:
        raise ValueError(
            f"no capability contracts registered for backend {backend_id!r}"
        )
    return {**SHARED_FINISH_CAPABILITIES, **table}


def _compile_for_backend(backend_id: str, cfg: SupportsPlanning) -> CompiledRender:
    planner = _RENDER_PLANNERS.get(backend_id)
    if planner is not None:
        return planner(cfg)
    from .backends.registry import get_backend

    return get_backend(backend_id).compile_render(cfg)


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
    task: str = "text_to_image"

    def as_json(self) -> dict[str, Any]:
        return {
            "task": self.task,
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
class GuidancePlan:
    """The denoiser's positive/negative prediction composition."""

    mode: str = "none"
    scale: float = 1.0
    negative_strength: float = 0.0
    negative_steps: int = 0

    def __post_init__(self) -> None:
        if self.mode not in GUIDANCE_MODES:
            raise ValueError(f"unknown guidance mode {self.mode!r}")

    def as_json(self) -> dict[str, Any]:
        payload = {"mode": self.mode, "scale": self.scale}
        if self.mode == "krea2_negative":
            payload.update(
                negative_strength=self.negative_strength,
                negative_steps=self.negative_steps,
            )
        return payload


@dataclass(frozen=True)
class DenoisePassPlan:
    """An explicitly sized, independently noised partial denoising pass."""

    pass_id: str
    width: int
    height: int
    sampler: str
    scheduler: str
    steps: int
    start_step: int
    end_step: int
    seed_offset: int = 0
    force_full_denoise: bool = True

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.pass_id, "width": self.width, "height": self.height,
            "sampler": self.sampler, "scheduler": self.scheduler,
            "steps": self.steps, "start_step": self.start_step,
            "end_step": self.end_step, "seed_offset": self.seed_offset,
            "force_full_denoise": self.force_full_denoise,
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
    guidance: GuidancePlan = field(default_factory=GuidancePlan)
    passes: tuple[DenoisePassPlan, ...] = ()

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
            **({"passes": [item.as_json() for item in self.passes]} if self.passes else {}),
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
    backend_id: str = DEFAULT_BACKEND_ID
    bundle_id: str = DEFAULT_BUNDLE_ID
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
        }
        if self.acceleration_mode != "standard":
            payload["acceleration_mode"] = self.acceleration_mode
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

    @property
    def program_graph(self) -> StageGraph:
        return program_graph(self.render_graph, self.finish_graph, tuple(gate.gate_id for gate in self.reviews))

    @property
    def finish_graph(self) -> StageGraph:
        return finish_graph(self.finish)

    @property
    def render_graph(self) -> StageGraph:
        from .backends.registry import UnknownBackend, descriptor_for
        try:
            stages = descriptor_for(self.render.foundation.backend_id).render_stages
        except UnknownBackend:
            stages = ("conditioning", "sample")
        return render_graph(stages, self.intent.reference_roles)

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
            "reviews": [gate.as_json() for gate in self.reviews],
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
    from .bundles import bundle_id_for_model, declared_bundle, template_bundle

    bundle_id = getattr(cfg, "bundle_id", None)
    model = cfg.dit_model_name
    text_encoder, vae = cfg.text_encoder_model_name, cfg.vae_name
    decode_vae = cfg.decode_vae_name or vae
    if backend_id == DEFAULT_BACKEND_ID:
        bundle_id = bundle_id or bundle_id_for_model(model) or DEFAULT_BUNDLE_ID
    else:
        bundle_id = bundle_id or bundle_id_for_model(cfg.dit_model_name) or backend_id
        bundle = declared_bundle(bundle_id)
        if bundle is not None and bundle.backend != backend_id:
            raise ValueError(
                f"model bundle {bundle_id!r} belongs to {bundle.backend!r}, not {backend_id!r}"
            )
        if bundle is not None:
            model = bundle.model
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
        acceleration_mode=getattr(cfg, "acceleration_mode", "standard"),
    )


def _finish(cfg: SupportsPlanning) -> tuple[FinishStagePlan, ...]:
    from .bundles import backend_for_model

    redraw_model = getattr(cfg, "tiled_redraw_model_name", None)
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

    if plan.intent.performance not in PERFORMANCE_MODES:
        raise ValueError(
            f"unsupported performance mode {plan.intent.performance!r}"
        )
    if plan.render.foundation.acceleration_mode not in ACCELERATION_MODES:
        raise ValueError(
            f"unsupported acceleration mode {plan.render.foundation.acceleration_mode!r}"
        )
    if plan.intent.variation not in VARIATION_MODES:
        raise ValueError(
            f"unsupported variation mode {plan.intent.variation!r}"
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
    redraw_stage = next((s for s in plan.finish if s.stage_id == "tiled-redraw"), None)
    redraw_contracts = (
        capabilities_for(redraw_stage.backend_id)
        if redraw_stage is not None and redraw_stage.backend_id is not None
        else None
    )
    slots: dict[str, str] = {}
    for capability_id in plan.capability_ids:
        contract = contracts.get(capability_id)
        if (
            contract is None
            and capability_id in {"finish.tiled-redraw", "finish.color-match"}
            and redraw_contracts is not None
        ):
            contract = redraw_contracts.get(capability_id)
        if contract is None:
            raise ValueError(
                f"capability {capability_id!r} is not registered for backend {backend_id!r}"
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


def resolve_execution_plan(cfg: SupportsPlanning) -> ExecutionPlan:
    """Compile a validated immutable plan from one workflow snapshot."""
    from .backends.registry import descriptor_for
    from .bundles import backend_for_model

    if cfg.performance_mode not in PERFORMANCE_MODES:
        choices = ", ".join(sorted(PERFORMANCE_MODES))
        raise ValueError(f"performance-mode must be one of: {choices}")
    if cfg.variation_mode not in VARIATION_MODES:
        choices = ", ".join(sorted(VARIATION_MODES))
        raise ValueError(f"variation-mode must be one of: {choices}")

    backend_id = getattr(cfg, "backend_id", None) or backend_for_model(
        cfg.model_root, cfg.dit_model_name,
    )
    from .moss_profiles import MOSS_WORKFLOWS

    moss_workflow = getattr(cfg, "moss_workflow", "standard")
    if moss_workflow not in MOSS_WORKFLOWS:
        choices = ", ".join(MOSS_WORKFLOWS)
        raise ValueError(f"moss-workflow must be one of: {choices}")
    if (
        moss_workflow != "standard"
        and descriptor_for(backend_id).composer.workflow_param != "moss_workflow"
    ):
        raise ValueError(f"MOSS {moss_workflow} workflow requires a MOSS SFT model or finetune")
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
        f"denoise.{denoise.program_id}"
        if denoise.program_id != "configured"
        else "denoise.standard",
        guidance_capability_id(denoise.guidance.mode),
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
            "edit" if getattr(cfg, "edit_source_image", None) else "text_to_image",
        ),
        render=RenderPlan(
            strategy,
            _foundation(cfg, compiled, backend_id),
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
