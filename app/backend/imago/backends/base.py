"""Backend-neutral contracts shared by every model family."""

from __future__ import annotations

import threading
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Protocol, runtime_checkable

from torch import Tensor

if TYPE_CHECKING:
    from ..planning import ExecutionPlan
    from ..workflow import WorkflowConfig
    from ..tiled_redraw import TiledRedrawParams
    from ..residency import MemoryReservation
    from .configuration import RuntimeEnvironment

#: ``stage(name)`` returns a context manager that records one timed stage.
StageTimer = Callable[[str], AbstractContextManager[None]]

TASKS = frozenset({
    "text_to_image",
    "edit",
    "style_reference",
    "visual_relay",
    "structure_control",
    "refine",
})
GUIDANCE_MODES = frozenset({"none", "cfg", "true_cfg", "krea2_negative"})


@dataclass(frozen=True)
class ResolutionPolicy:
    """Canvas constraints for a model family's native renderer."""

    multiple: int = 8
    max_dimension: int = 4_096
    max_pixels: int = 16_777_216
    presets: tuple[tuple[int, int], ...] = ()
    task_max_pixels: Mapping[str, int] = field(default_factory=dict)
    preset_long_side: Mapping[str, int] = field(default_factory=dict)

    def as_json(self) -> dict[str, Any]:
        return {
            "multiple": self.multiple,
            "max_dimension": self.max_dimension,
            "max_pixels": self.max_pixels,
            "presets": [list(item) for item in self.presets],
            "task_max_pixels": dict(self.task_max_pixels),
            "preset_long_side": dict(self.preset_long_side),
        }


@dataclass(frozen=True)
class LicensePolicy:
    """Weights licence facts shared by descriptors and model bundles."""

    license_id: str | None = None
    commercial_use: bool | None = None
    url: str | None = None
    terms: str | None = None

    def as_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.license_id,
            "commercial_use": self.commercial_use,
            "url": self.url,
        }
        if self.terms is not None:
            payload["terms"] = self.terms
        return payload


@dataclass(frozen=True)
class WorkflowOption:
    id: str
    label: str
    description: str = ""
    steps: int | None = None
    sampler: str | None = None
    scheduler: str | None = None
    fixed_steps: bool = False

    def as_json(self) -> dict[str, Any]:
        return {"id": self.id, "label": self.label, "description": self.description,
                "steps": self.steps, "sampler": self.sampler, "scheduler": self.scheduler,
                "fixed_steps": self.fixed_steps}


@dataclass(frozen=True)
class ComposerPolicy:
    steps_min: int = 1
    steps_max: int = 100
    fixed_steps: int | None = None
    workflow_param: str | None = None
    workflow_label: str = "Workflow"
    workflow_hint: str = ""
    workflows: tuple[WorkflowOption, ...] = ()
    steps_hint: str = ""
    steps_hints: Mapping[str, str] = field(default_factory=dict)

    def as_json(self) -> dict[str, Any]:
        return {"steps_min": self.steps_min, "steps_max": self.steps_max,
                "fixed_steps": self.fixed_steps, "workflow_param": self.workflow_param,
                "workflow_label": self.workflow_label, "workflow_hint": self.workflow_hint,
                "workflows": [option.as_json() for option in self.workflows],
                "steps_hint": self.steps_hint, "steps_hints": dict(self.steps_hints)}


@dataclass(frozen=True)
class RefineDefaults:
    """Recommended second-stage refinement parameters for one model backend."""

    steps: int
    denoise: float
    sampler: str
    scheduler: str
    upscale_by: float = 2.0
    large_canvas_upscale_by: float = 1.0
    large_canvas_threshold: int = 1536
    color_match: bool = True
    default_cfg: float | None = None

    def as_json(self) -> dict[str, Any]:
        payload = {
            "steps": self.steps,
            "denoise": self.denoise,
            "sampler": self.sampler,
            "scheduler": self.scheduler,
            "upscale_by": self.upscale_by,
            "large_canvas_upscale_by": self.large_canvas_upscale_by,
            "large_canvas_threshold": self.large_canvas_threshold,
            "color_match": self.color_match,
        }
        if self.default_cfg is not None:
            payload["default_cfg"] = self.default_cfg
        return payload


@dataclass(frozen=True)
class BackendDescriptor:
    """Static facts a planner, validator, or client may rely on."""

    backend_id: str
    family: str
    display_name: str
    tasks: frozenset[str]
    guidance_modes: tuple[str, ...]
    latent_channels: int
    latent_downsample: int
    latent_arch: str = ""
    max_references: Mapping[str, int] = field(default_factory=dict)
    lora_formats: tuple[str, ...] = ()
    output_alpha: bool = False
    schema_version: int = 1
    variant: str = ""
    version: str = "1"
    resolution: ResolutionPolicy = field(default_factory=ResolutionPolicy)
    backend_params: tuple[str, ...] = ()
    samplers: tuple[str, ...] = ()
    schedulers: tuple[str, ...] = ()
    default_sampler: str | None = None
    default_scheduler: str | None = None
    default_steps: int | None = None
    default_cfg: float | None = None
    minimum_cfg: float | None = None
    lora_families: tuple[str, ...] = ()
    license: LicensePolicy = field(default_factory=LicensePolicy)
    composer: ComposerPolicy = field(default_factory=ComposerPolicy)
    edit_modes: tuple[str, ...] = ()
    edit_mask: bool = False
    edit_preserve_unedited: bool = False
    required_roles: tuple[str, ...] = ("dit",)
    render_stages: tuple[str, ...] = ("conditioning", "sample")
    refine_defaults: RefineDefaults | None = None
    #: Negative prompt applied when a job switches to this backend without one.
    default_negative_prompt: str = ""
    #: ``(model, workflow) -> profile`` with ``profile_id``/``steps``/``cfg``/
    #: ``sampler``/``scheduler`` for backends whose checkpoints carry their own
    #: sampling defaults; ``None`` uses the descriptor defaults above.
    sampling_profile: Callable[[str | None, str], Any] | None = field(
        default=None, compare=False, repr=False,
    )
    #: Workflows ``sampling_profile`` accepts; their profiles' denoise
    #: programs are the capabilities a checkpoint of this backend offers.
    sampling_workflows: tuple[str, ...] = ("standard",)
    #: Pin the resolved decode VAE in recipes and effective job parameters
    #: even when the request did not choose one explicitly.
    records_decode_vae: bool = False
    #: Adapter roles the backend manages itself (validated as bundle assets,
    #: not as user LoRAs).
    builtin_adapter_roles: tuple[str, ...] = ()
    #: Where an undeclared local checkpoint gets its other components:
    #: ``"configured"`` (the service's text encoder / VAE settings) or
    #: ``"template"`` (the family's first declared bundle).
    local_finetune_assets: str = "template"
    #: Whether undeclared local checkpoints of this family may resolve here.
    #: Variants that need a specific adapter (e.g. 8-step DMD) opt out.
    local_finetunes: bool = True

    def __post_init__(self) -> None:
        unknown_tasks = set(self.tasks) - TASKS
        if unknown_tasks:
            raise ValueError(f"unknown backend tasks: {sorted(unknown_tasks)}")
        unknown_guidance = set(self.guidance_modes) - GUIDANCE_MODES
        if unknown_guidance:
            raise ValueError(
                f"unknown guidance modes: {sorted(unknown_guidance)}"
            )
        if not self.backend_id or not self.family:
            raise ValueError("backend_id and family are required")
        if self.local_finetune_assets not in {"configured", "template"}:
            raise ValueError("local_finetune_assets must be 'configured' or 'template'")

    def supports(self, task: str) -> bool:
        return task in self.tasks

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.backend_id,
            "family": self.family,
            "display_name": self.display_name,
            "variant": self.variant,
            "version": self.version,
            "schema_version": self.schema_version,
            "tasks": sorted(self.tasks),
            "guidance_modes": list(self.guidance_modes),
            "latent": {
                "channels": self.latent_channels,
                "downsample": self.latent_downsample,
                "arch": self.latent_arch,
            },
            "latent_arch": self.latent_arch,
            "max_references": dict(self.max_references),
            "resolution": self.resolution.as_json(),
            "lora_formats": list(self.lora_formats),
            "lora_families": list(self.lora_families),
            "backend_params": list(self.backend_params),
            "samplers": list(self.samplers),
            "schedulers": list(self.schedulers),
            "default_sampler": self.default_sampler,
            "default_scheduler": self.default_scheduler,
            "default_steps": self.default_steps,
            "default_cfg": self.default_cfg,
            "minimum_cfg": self.minimum_cfg,
            "license": self.license.as_json(),
            "output_alpha": self.output_alpha,
            "composer": self.composer.as_json(),
            "edit_modes": list(self.edit_modes),
            "edit_mask": self.edit_mask,
            "edit_preserve_unedited": self.edit_preserve_unedited,
            "required_roles": list(self.required_roles),
            "render_stages": list(self.render_stages),
            "refine_defaults": (
                self.refine_defaults.as_json()
                if self.refine_defaults is not None
                else None
            ),
            "default_negative_prompt": self.default_negative_prompt,
        }


@dataclass(frozen=True)
class RenderInputs:
    batch_size: int = 1
    seed: int = 0
    negative_prompt: str = ""
    workflow: str = "standard"
    conditioning: str = "text"
    steps: int = 8
    guidance_scale: float = 1.0
    sampler: str = "er_sde"
    scheduler: str = "simple"
    negative_guidance_strength: float = 0.0
    negative_guidance_steps: int = 0
    prompt_adherence_strength: float = 0.0
    prompt_adherence_text_scale: float = 1.0
    seed_variance_strength: float = 0.0
    seed_variance_percent: float = 50.0
    seed_variance_distribution: str = "uniform"
    seed_variance_granularity: str = "values"
    seed_variance_mask_percent: float = 0.0
    seed_variance_mask_starts_at: str = "beginning"
    edit_grounding_px: int = 768
    edit_system_prompt: str = ""
    edit_subject_boost: float = 1.0
    edit_scene_boost: float = 1.0
    tiled_redraw_cfg: float = 1.0
    edit_mode: str | None = None
    edit_strength: float = 1.0
    edit_resolution: int | None = None
    edit_use_source_size: bool = False
    vae_degrid: bool = True
    magic_prompt: bool = False

    @classmethod
    def from_config(cls, cfg: WorkflowConfig) -> RenderInputs:
        values = {name: getattr(cfg, name) for name in cls.__dataclass_fields__
                  if name != "conditioning" and hasattr(cfg, name)}
        if values.get("workflow", "standard") == "standard" and cfg.moss_workflow != "standard":
            values["workflow"] = cfg.moss_workflow
        for target, source in (("guidance_scale", "cfg"), ("sampler", "sampler_name")):
            if hasattr(cfg, source):
                values[target] = getattr(cfg, source)
        return cls(**values)


@dataclass(frozen=True)
class RenderRequest:
    """Typed single-pass inputs."""

    plan: ExecutionPlan
    prompt: str
    width: int
    height: int
    references: tuple[Tensor, ...] = ()
    reference_keys: tuple[str, ...] = ()
    subject_mask: Tensor | None = None
    edit_mask: Tensor | None = None
    inputs: RenderInputs = field(default_factory=RenderInputs)


@dataclass(frozen=True)
class RedrawRequest:
    """Typed refinement/redraw input shared across every model backend."""

    image: Tensor
    conditioning: Any
    negative: Any
    upscale_model: Any
    params: TiledRedrawParams
    prompt: str = ""
    negative_guidance_strength: float = 0.0
    negative_guidance_steps: int = 5
    vae_degrid: bool = True
    upscale_degrid: bool = True


@runtime_checkable
class ModelRuntime(Protocol):
    """Uniform runtime contract shared by every model family."""

    def encode_prompt(self, prompt: str) -> Any:
        """Encode a literal text prompt into backend-specific conditioning."""

    def component_bytes(self, role: str) -> int:
        """Return currently resident byte footprint of ``role``."""

    def release_component(self, role: str) -> None:
        """Evict a single resident component (``dit``, ``text_encoder``, ``vae``)."""

    def release(self) -> None:
        """Release all weights and caches held by this runtime."""


@runtime_checkable
class RenderSession(Protocol):
    """Encoded conditioning that can render several seeds without re-encoding."""

    runtime: Any
    conditioning: Any
    negative_conditioning: Any
    rendered_prompt: str

    def sample(self, seed: int) -> Tensor:
        """Return a BHWC float image in ``[0, 1]``."""


@runtime_checkable
class ModelBackend(Protocol):
    """One model family's unified runtime and planning adapter."""

    descriptor: BackendDescriptor

    def capabilities(self) -> dict[str, Any]:
        """Return capability contracts owned by this backend."""

    def compile_render(self, cfg: Any) -> Any:
        """Compile ``cfg`` into a backend-owned ``CompiledRender``."""

    def validate_assets(self, model_root: str, bundle: Any) -> None:
        """Verify that every required file for ``bundle`` is installed."""

    def validate_lora(
        self,
        name: str,
        model_root: str,
        *,
        model_path: str | Path | None = None,
    ) -> Path:
        """Validate a LoRA reference against this backend's compatibility rules."""

    def installed_models(self, model_root: str) -> list[str]:
        """List complete, compatible checkpoints this backend can render."""

    def edit_canvas_dimensions(
        self,
        width: int,
        height: int,
        resolution: int | None,
    ) -> tuple[int, int] | None:
        """Output canvas for an edit that keeps the source size, or ``None``
        when the backend renders edits at the requested size."""

    def runtime(self, cfg: Any, plan: ExecutionPlan | None = None) -> Any:
        """Return the cached resident runtime for ``plan``'s foundation."""

    def conditioning_runtime(self, cfg: Any) -> Any:
        """Return a runtime for text/VLM work without evicting the active DiT."""

    def isolated_runtime(self, cfg: Any, plan: ExecutionPlan) -> Any:
        """Return an uncached runtime for multi-pass strategies."""

    def prepare_render(
        self,
        runtime: Any,
        request: RenderRequest,
        *,
        stage: StageTimer,
        say: Callable[[str], None],
    ) -> RenderSession:
        """Encode conditioning and references for ``request``."""

    def release(self) -> None:
        """Drop every resident component owned by this backend."""


@runtime_checkable
class RenderStages(Protocol):
    def sample_latent(self, seed: int) -> Tensor: ...
    def decode(self, latent: Tensor) -> Tensor: ...


@runtime_checkable
class RedrawBackend(Protocol):
    def redraw(self, runtime: Any, request: RedrawRequest) -> Tensor: ...


@runtime_checkable
class MemoryPlanningBackend(Protocol):
    """Optional native working-set estimate used before loading a runtime."""

    def memory_reservation(
        self,
        environment: RuntimeEnvironment,
        cfg: Any,
        plan: ExecutionPlan,
    ) -> MemoryReservation | None: ...


def import_model_libraries() -> None:
    """Finish importing transformers on the calling thread.

    Its top-level module initializes lazily and is not safe to import from two
    threads at once: the loser sees a partially initialized ``transformers``
    and fails with "cannot import name ... (most likely due to a circular
    import)". Call this before starting threads that may load models.
    """
    import transformers  # noqa: F401


def prefetch(fn: Callable[[], object]) -> Callable[[], None]:
    """Run ``fn`` on a worker and return a waiter that re-raises its failure."""
    import_model_libraries()
    failure: list[BaseException] = []

    def run() -> None:
        try:
            fn()
        except BaseException as exc:
            failure.append(exc)

    thread = threading.Thread(target=run, name="imago-prefetch", daemon=True)
    thread.start()

    def wait() -> None:
        thread.join()
        if failure:
            raise failure[0]

    return wait
