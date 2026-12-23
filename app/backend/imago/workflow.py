"""Standalone image generation and modular upscaling workflow."""

from __future__ import annotations

import gc
import io
import logging
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, Sequence

import torch
from torch import Tensor
from PIL import Image, ImageOps

from .limits import MAX_PROMPT_LENGTH
from .model_layout import SEEDVR2_DIR
from .lru import LruCache, tensor_version
from . import (
    accel,
    blend,
    color_match,
    dlss5,
    enhancers,
    depth_estimation,
    final_cleanup,
    image_description,
    image_ops,
    image_output,
    loaders,
    metadata,
    performance,
    resolution,
    restoration,
    sampling,
    tonal_balance,
    tiled_redraw,
    upscale,
)
from .image_ops import image_dimensions
from .backends import RenderRequest, instantiated_backends, resolve_backend
from .backends.base import (
    EDIT_GROUNDING_PX,
    BackendDescriptor,
    ModelBackend,
    RedrawRequest,
    RefineRuntime,
    RenderInputs,
    progress_label,
    redraw_features_off,
)
from .backends.configuration import RuntimeEnvironment
from . import memory_admission
from .memory_admission import admit_render
from .planning import (
    ExecutionPlan,
    resolve_execution_plan,
)
from .defaults import PIPELINE_DEFAULTS
from .profiles import (
    CONFIG_SCHEMA,
    DEFAULT_ENHANCEMENT_PRESET,
    DEFAULT_PROFILE,
    DEFAULT_PROFILE_REVISION,
)
from .components import COMPONENTS, Component
from .residency import HOST_TIER, RESIDENCY, MemoryAdmissionError, device_budget
from .seedvr2 import SeedVR2Config
from .validation import preflight

if TYPE_CHECKING:
    from .backends.base import ReferenceMode

logger = logging.getLogger(__name__)

#: Prompt used when no direct prompt or batch source is given.
DEFAULT_PROMPT = (
    "A moody cinematic portrait of a red fox in a misty pine forest at dawn, "
    "volumetric god rays, shallow depth of field, 85mm lens, rich film grain"
)


@dataclass(frozen=True)
class LoraTriggerBucket:
    """Ordered automatic prompt triggers owned by one LoRA."""

    name: str
    triggers: tuple[str, ...] = ()


def assemble_effective_prompt(
    user_prompt: str,
    buckets: tuple[LoraTriggerBucket, ...],
) -> str:
    """Prepend stable-deduplicated automatic triggers to the user prompt."""

    prompt = user_prompt.strip()
    seen: set[str] = set()
    triggers: list[str] = []
    for bucket in buckets:
        for trigger in bucket.triggers:
            if trigger not in seen:
                seen.add(trigger)
                triggers.append(trigger)
    parts = [*triggers]
    if prompt:
        parts.append(prompt)
    effective = ", ".join(parts)
    if len(effective) > MAX_PROMPT_LENGTH:
        raise ValueError(
            f"effective prompt must be at most {MAX_PROMPT_LENGTH} characters"
        )
    return effective


def _default_component(role: str) -> str:
    from .bundles import default_bundle

    bundle = default_bundle()
    return bundle.model if role == "dit" else bundle.component(role).name


def _default_expansion_instructions() -> str:
    """The expanding model's declared instructions ("" when none can expand)."""
    from .backends.registry import expansion_prompt

    declared = expansion_prompt()
    return declared.text if declared is not None else ""


def _default_sampling(key: str) -> Any:
    """The default bundle's own sampling preset value for ``key``."""
    from .backends.registry import descriptor_for
    from .bundles import default_bundle

    bundle = default_bundle()
    return descriptor_for(bundle.backend).sampling_preset()[key]


def _default_refine(key: str) -> Any:
    """The default bundle's refine preset value for ``key``."""
    from .backends.registry import descriptor_for
    from .bundles import default_bundle

    return getattr(descriptor_for(default_bundle().backend).refine_defaults, key)


@dataclass
class WorkflowConfig:
    """Configuration for every standalone pipeline stage."""

    # --- profile provenance ---
    config_schema: int = CONFIG_SCHEMA
    pipeline_profile: str = DEFAULT_PROFILE
    profile_revision: int = DEFAULT_PROFILE_REVISION
    enhancement_preset: str = DEFAULT_ENHANCEMENT_PRESET
    enhancement_revision: int = 1
    default_recipe_id: str = "default"

    # --- prompt ---
    prompt: Optional[str] = None
    draft: bool = False
    promote_job_id: str | None = None
    promote_image: str | None = None
    job_id: str | None = None
    negative_prompt: str = ""
    prompt_style: str = PIPELINE_DEFAULTS["prompt_style"]
    prompt_prefix: str = PIPELINE_DEFAULTS["prompt_prefix"]
    prompt_theme: Optional[str] = None
    prompt_index: Optional[int] = None
    prompt_seed: Optional[int] = None
    # The vision-language model's declared expansion instructions.
    theme_system_prompt: str = field(default_factory=_default_expansion_instructions)

    # --- models ---
    model_root: str = loaders.DEFAULT_MODEL_ROOT
    # The declared default bundle (infra/models.yml) supplies every default model.
    dit_model_name: str = field(default_factory=lambda: _default_component("dit"))
    text_encoder_model_name: str = field(default_factory=lambda: _default_component("text_encoder"))
    vae_name: str = field(default_factory=lambda: _default_component("vae"))
    decode_vae_name: str | None = None
    vae_degrid: bool = True
    magic_prompt: bool = False
    snapback: bool = True
    # A model's default LoRAs are its bundle's (bundles.default_loras), applied
    # by the profile or config that selects it, never to another model.
    loras: list[tuple[str, float]] = field(default_factory=list)
    lora_trigger_buckets: tuple[LoraTriggerBucket, ...] = ()
    upscale_model_name: str = PIPELINE_DEFAULTS["upscale_model_name"]
    blend_upscale_model_name: str = PIPELINE_DEFAULTS["blend_upscale_model_name"]
    blend_refiner_model_name: str | None = PIPELINE_DEFAULTS["blend_refiner_model_name"]
    model_upscale_name: str = PIPELINE_DEFAULTS["model_upscale_name"]
    model_upscale_resolution: int = PIPELINE_DEFAULTS["model_upscale_resolution"]
    run_model_upscale: bool = PIPELINE_DEFAULTS["run_model_upscale"]
    run_dlss5: bool = PIPELINE_DEFAULTS["run_dlss5"]
    dlss5_position: str = PIPELINE_DEFAULTS["dlss5_position"]
    dlss5_intensity: float = PIPELINE_DEFAULTS["dlss5_intensity"]
    dlss5_style: int = PIPELINE_DEFAULTS["dlss5_style"]
    dlss5_tone: float = PIPELINE_DEFAULTS["dlss5_tone"]
    dlss5_structure: float = PIPELINE_DEFAULTS["dlss5_structure"]
    dlss5_skin: float = PIPELINE_DEFAULTS["dlss5_skin"]
    dlss5_auto_mask: bool = PIPELINE_DEFAULTS["dlss5_auto_mask"]
    dlss5_seed: int | Literal["generation"] = PIPELINE_DEFAULTS["dlss5_seed"]

    # --- visual relay ---
    visual_relay_mode: str = PIPELINE_DEFAULTS["visual_relay_mode"]
    visual_relay_source_prefix: str = PIPELINE_DEFAULTS["visual_relay_source_prefix"]
    visual_relay_target_prefix: str = PIPELINE_DEFAULTS["visual_relay_target_prefix"]
    visual_relay_source_longest_side: int = PIPELINE_DEFAULTS["visual_relay_source_longest_side"]
    visual_relay_grounding_px: int = PIPELINE_DEFAULTS["visual_relay_grounding_px"]
    visual_relay_grounding_system_prompt: str = PIPELINE_DEFAULTS["visual_relay_grounding_system_prompt"]
    visual_relay_depth_strength: float = PIPELINE_DEFAULTS["visual_relay_depth_strength"]
    visual_relay_clean_reference_boost: float = PIPELINE_DEFAULTS["visual_relay_clean_reference_boost"]

    # --- reference images ---
    #: One of the selected model's reference modes, or ``None``.
    reference_mode: str | None = None
    #: ``(role, path, id)`` per image, in order within each role.
    references: tuple[tuple[str, str, str], ...] = ()
    reference_strength: float = 1.0
    reference_variant: str = ""
    #: Resolution references are encoded at (source-canvas modes).
    reference_resolution: int | None = None
    #: Render at the source image's size (source-canvas modes).
    reference_source_size: bool = False

    # --- resolution ---
    aspect_ratio: str = PIPELINE_DEFAULTS["aspect_ratio"]
    megapixels: float = PIPELINE_DEFAULTS["megapixels"]
    multiple_of: int = PIPELINE_DEFAULTS["multiple_of"]
    batch_size: int = 1
    width: Optional[int] = None
    height: Optional[int] = None

    # --- base sampling ---
    seed: int = 1099257494857840
    acceleration_mode: str = PIPELINE_DEFAULTS["acceleration_mode"]
    workflow: str = PIPELINE_DEFAULTS["workflow"]
    # Sampling and refine defaults are the default model's own presets.
    steps: int = field(default_factory=lambda: _default_sampling("steps"))
    cfg: float = field(default_factory=lambda: _default_sampling("cfg"))
    sampler_name: str = field(default_factory=lambda: _default_sampling("sampler"))
    scheduler: str = field(default_factory=lambda: _default_sampling("scheduler"))

    # --- conditioning enhancers ---
    seed_variance_strength: float = PIPELINE_DEFAULTS["seed_variance_strength"]
    seed_variance_percent: float = PIPELINE_DEFAULTS["seed_variance_percent"]
    seed_variance_distribution: str = PIPELINE_DEFAULTS["seed_variance_distribution"]
    seed_variance_granularity: str = PIPELINE_DEFAULTS["seed_variance_granularity"]
    seed_variance_mask_percent: float = PIPELINE_DEFAULTS["seed_variance_mask_percent"]
    seed_variance_mask_starts_at: str = PIPELINE_DEFAULTS["seed_variance_mask_starts_at"]
    prompt_adherence_strength: float = PIPELINE_DEFAULTS["prompt_adherence_strength"]
    prompt_adherence_text_scale: float = PIPELINE_DEFAULTS["prompt_adherence_text_scale"]
    negative_guidance_strength: float = PIPELINE_DEFAULTS["negative_guidance_strength"]
    negative_guidance_steps: int = PIPELINE_DEFAULTS["negative_guidance_steps"]

    # --- grounded edit ---
    edit_subject_boost: float = PIPELINE_DEFAULTS["edit_subject_boost"]
    edit_scene_boost: float = PIPELINE_DEFAULTS["edit_scene_boost"]
    edit_grounding_px: int = EDIT_GROUNDING_PX
    edit_system_prompt: str = PIPELINE_DEFAULTS["edit_system_prompt"]
    # None prepends the reference mode's own prefix; "" prepends none.
    edit_prompt_prefix: str | None = None

    # --- tiled diffusion upscale ---
    tiled_redraw_model_name: str | None = None
    tiled_redraw_loras: tuple[tuple[str, float], ...] = ()
    tiled_redraw_seed: int = 82616517812345
    tiled_redraw_steps: int = field(default_factory=lambda: _default_refine("steps"))
    tiled_redraw_cfg: float = field(default_factory=lambda: _default_refine("cfg"))
    tiled_redraw_sampler_name: str = field(default_factory=lambda: _default_refine("sampler"))
    tiled_redraw_scheduler: str = field(default_factory=lambda: _default_refine("scheduler"))
    tiled_redraw_denoise: float = field(default_factory=lambda: _default_refine("denoise"))
    tiled_redraw_upscale_by: float = field(default_factory=lambda: _default_refine("upscale_by"))
    tiled_redraw_traversal: str = PIPELINE_DEFAULTS["tiled_redraw_traversal"]

    # --- color match ---
    color_match_method: str = PIPELINE_DEFAULTS["color_match_method"]
    color_match_strength: float = PIPELINE_DEFAULTS["color_match_strength"]
    run_color_match: bool = PIPELINE_DEFAULTS["run_color_match"]

    # --- SeedVR2 ---
    seedvr2: SeedVR2Config = field(default_factory=SeedVR2Config)

    # --- final blend ---
    blend_factor: float = PIPELINE_DEFAULTS["blend_factor"]
    blend_mode: str = PIPELINE_DEFAULTS["blend_mode"]

    # --- edge-aware final cleanup ---
    run_final_cleanup: bool = False
    final_cleanup_strength: float = final_cleanup.DEFAULT_STRENGTH

    # --- selectable final restoration ---
    restoration_mode: str = restoration.DEFAULT_MODE
    restoration_strength: float = restoration.DEFAULT_STRENGTH

    # --- final tonal balance ---
    run_tonal_balance: bool = False
    tonal_balance_black_percentile: float = (
        tonal_balance.DEFAULT_BLACK_PERCENTILE
    )
    tonal_balance_white_percentile: float = (
        tonal_balance.DEFAULT_WHITE_PERCENTILE
    )
    tonal_balance_neutral_strength: float = (
        tonal_balance.DEFAULT_NEUTRAL_STRENGTH
    )

    # --- image output ---
    state_dir: str = "state"
    output_dir: str = "media/source"
    job_output_dir: str = "media/jobs"
    filename: str = "%time"
    subdir: str = "%hostname"
    extension: str = "jpg"
    quality: int = 100
    time_format: str = "%Y-%m-%d-%H%M%S"
    save_intermediates: bool = False

    # --- local HTTP service ---
    service_mode: bool = False
    api_host: str = "127.0.0.1"
    api_port: int = 8787
    mcp_enabled: bool = True
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8790

    # --- stage toggles / runtime ---
    run_tiled_redraw: bool = PIPELINE_DEFAULTS["run_tiled_redraw"]
    # On, as in the default enhancement preset; the profiles' shared
    # enhancement values leave them off for each preset to enable.
    run_seedvr2: bool = True
    run_blend: bool = True
    save: bool = True
    device: str = "cuda"
    dtype: torch.dtype = torch.bfloat16
    fp8_backend: str = PIPELINE_DEFAULTS["fp8_backend"]
    int8_backend: str = PIPELINE_DEFAULTS["int8_backend"]

    def resolve_user_prompt(self) -> str:
        return (
            self.prompt if self.prompt is not None else DEFAULT_PROMPT
        ).strip()

    def resolve_edit_prompt_prefix(self) -> str:
        """The prefix the selected reference mode prepends ("" for none)."""
        mode = self.reference_spec()
        if mode is None or not mode.prompt_prefix:
            return ""
        prefix = mode.prompt_prefix if self.edit_prompt_prefix is None else self.edit_prompt_prefix
        return prefix.strip()

    def apply_edit_prompt_prefix(self, prompt: str) -> str:
        prefix = self.resolve_edit_prompt_prefix()
        if (
            not prefix
            or prompt.lstrip().casefold().startswith(prefix.casefold())
        ):
            return prompt
        separator = "" if prefix.endswith((".", "!", "?", ":", ";")) else "."
        return f"{prefix}{separator} {prompt.lstrip()}".rstrip()

    def resolve_effective_prompt(self) -> str:
        from .prompt_styles import apply_prompt_prefix

        effective = assemble_effective_prompt(
            self.resolve_user_prompt(),
            self.resolve_lora_trigger_buckets(),
        )
        mode = self.reference_spec()
        # A mode that supplies its own prompt is an operation, not a style.
        if mode is None or not mode.default_prompt:
            effective = apply_prompt_prefix(
                effective,
                self.prompt_style,
                self.prompt_prefix,
            )
        effective = self.apply_edit_prompt_prefix(effective)
        if len(effective) > MAX_PROMPT_LENGTH:
            raise ValueError(
                f"effective prompt must be at most "
                f"{MAX_PROMPT_LENGTH} characters"
            )
        return effective

    def resolve_size(self) -> tuple[int, int]:
        if self.width and self.height:
            return self.width, self.height
        return resolution.resolve_dimensions(
            self.aspect_ratio,
            self.megapixels,
            self.multiple_of,
        )

    def resolve_loras(self) -> list[tuple[str, float]]:
        return [
            (name, strength)
            for name, strength in self.loras
            if strength
        ]

    def resolve_lora_catalog(self) -> dict[str, loaders.LoraCatalogEntry]:
        """Return trusted catalog contracts for configured LoRAs."""

        selected = {name for name, _strength in self.resolve_loras()}
        return loaders.lora_catalog_entries(selected, self.model_root)

    def resolve_lora_trigger_buckets(self) -> tuple[LoraTriggerBucket, ...]:
        by_name = {
            bucket.name: bucket
            for bucket in self.lora_trigger_buckets
        }
        return tuple(
            by_name.get(name, LoraTriggerBucket(name))
            for name, _strength in self.resolve_loras()
        )

    def resolve_lora_entries(
        self,
    ) -> list[tuple[str, float, tuple[str, ...]]]:
        buckets = {
            bucket.name: bucket.triggers
            for bucket in self.resolve_lora_trigger_buckets()
        }
        return [
            (name, strength, buckets.get(name, ()))
            for name, strength in self.resolve_loras()
        ]

    def reference_spec(self) -> ReferenceMode | None:
        """The selected model's declaration of ``reference_mode``."""
        if self.reference_mode is None:
            return None
        from .backends.registry import descriptor_for
        from .bundles import backend_for_model

        mode = descriptor_for(
            backend_for_model(self.model_root, self.dit_model_name)
        ).reference_mode(self.reference_mode)
        if mode is None:
            raise ValueError(
                f"model {self.dit_model_name!r} does not offer the "
                f"{self.reference_mode!r} reference mode"
            )
        return mode

    def reference_paths(self, role: str) -> tuple[str, ...]:
        return tuple(path for name, path, _id in self.references if name == role)

    def with_references(
        self,
        mode_id: str,
        references: Sequence[tuple[str, str | os.PathLike, str]],
        *,
        strength: float | None = None,
        variant: str | None = None,
        resolution: int | None = None,
        source_size: bool = False,
    ) -> WorkflowConfig:
        """Apply one of the model's reference modes to a render snapshot:
        the images by role and the settings and LoRAs the mode fixes."""
        selected = replace(self, reference_mode=mode_id)
        mode = selected.reference_spec()
        changes: dict[str, Any] = dict(mode.settings)
        if mode.keeps_lora is not None:
            catalog = self.resolve_lora_catalog()
            kept = {name for name, _strength in self.loras if mode.keeps_lora(catalog.get(name))}
            changes["loras"] = [(name, strength) for name, strength in self.loras if name in kept]
            changes["lora_trigger_buckets"] = tuple(
                bucket for bucket in self.lora_trigger_buckets if bucket.name in kept
            )
        return replace(
            selected,
            **changes,
            references=tuple(
                (role, os.fspath(path), reference_id)
                for role, path, reference_id in references
            ),
            reference_strength=1.0 if strength is None else float(strength),
            reference_variant=variant or (mode.variants[0] if mode.variants else ""),
            reference_resolution=resolution,
            reference_source_size=source_size,
        )

    def without_references(self) -> WorkflowConfig:
        """The configuration without per-job uploaded images."""
        return replace(
            self,
            reference_mode=None,
            references=(),
            reference_strength=1.0,
            reference_variant="",
            reference_resolution=None,
            reference_source_size=False,
        )

    def resolve_seedvr2(self) -> SeedVR2Config:
        model_dir = self.seedvr2.model_dir or os.path.join(
            self.model_root, SEEDVR2_DIR
        )
        return replace(
            self.seedvr2,
            model_dir=model_dir,
            device=self.device,
            dtype=str(self.dtype).removeprefix("torch."),
            acceleration_mode=self.acceleration_mode,
        )

    def resolve_dlss5_seed(self) -> int:
        seed = dlss5.parse_seed(self.dlss5_seed)
        return self.seed if seed == "generation" else seed


@dataclass(frozen=True)
class LoadedInput:
    """Decoded input tensor paired with the exact bytes used to identify it."""

    tensor: Tensor
    identifier: dict[str, str]


@dataclass
class WorkflowResult:
    image: Tensor
    prompt: str
    width: int
    height: int
    paths: list[str] = field(default_factory=list)
    stages: dict[str, Tensor] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    seed: int = 0
    output_future: Future[None] | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class _WorkflowOutput:
    result: WorkflowResult
    config: WorkflowConfig
    plan: ExecutionPlan
    #: Provenance of each reference image, by conditioning role.
    reference_ids: dict[str, dict[str, str]]
    rendered_prompt: str


class PipelineOutOfMemoryError(RuntimeError):
    """A CUDA allocation failure annotated with the active pipeline stage."""


#: Every way a render finds the GPU without the memory it needs: refused at
#: admission (another process may hold it), or out of memory while running.
GPU_MEMORY_ERRORS: tuple[type[BaseException], ...] = (
    PipelineOutOfMemoryError, torch.cuda.OutOfMemoryError, MemoryAdmissionError,
)


class WorkflowCancelled(RuntimeError):
    """A foreground job was cancelled at a safe stage boundary."""


_CANCEL_REQUESTED: ContextVar[Callable[[], bool] | None] = ContextVar("workflow_cancel_requested", default=None)
#: The running job's stages with the model owners each uses, and the stage
#: reached; residency keeps what the remaining stages need.
_JOB_STAGES: ContextVar[dict[str, Any] | None] = ContextVar("workflow_job_stages", default=None)


def _check_cancelled() -> None:
    callback = _CANCEL_REQUESTED.get()
    if callback is not None and callback():
        raise WorkflowCancelled("cancelled by user")


class _Timer:
    def __init__(self, sink: dict[str, float], name: str, device: torch.device | None = None, **tags):
        self.sink, self.name, self.tags = sink, name, tags
        self.cuda = performance.CudaSpan(device) if device is not None else None
        self.scope = sink.stage(name) if isinstance(sink, performance.StageTimings) else None

    def __enter__(self):
        self.t0 = time.perf_counter()
        if self.scope is not None:
            self.scope.__enter__()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.cuda is not None:
            try:
                cuda_elapsed = self.cuda.finish()
            except RuntimeError as exc:
                if exc_type is None:
                    raise
                logger.debug("could not synchronize %s timing: %s", self.name, exc)
            else:
                if cuda_elapsed is not None:
                    performance.add_timing(self.sink, self.name, cuda_elapsed, cuda=True)
                    performance.PERFORMANCE.record("stage", self.name, cuda_elapsed, clock="cuda", **self.tags)
        elapsed = time.perf_counter() - self.t0
        if self.scope is not None:
            performance.add_timing(self.sink, self.name, elapsed)
            self.scope.__exit__(exc_type, exc_value, traceback)
        else:
            performance.add_timing(self.sink, self.name, elapsed)
        performance.PERFORMANCE.record("stage", self.name, elapsed, clock="wall", **self.tags)
        if exc_type is None:
            logger.info("%s: %.1fs", self.name, elapsed)
        else:
            logger.warning("%s failed after %.1fs: %s", self.name, elapsed, str(exc_value))
        return False


def _oom_message(stage: str, cfg: WorkflowConfig, width: int, height: int) -> str:
    current = f"batch-size={cfg.batch_size}, base-resolution={width}x{height}"
    if stage == "seedvr2":
        advice = (
            "reduce batch-size, seedvr2-resolution, or seedvr2-max-resolution; "
            "a smaller SeedVR2 VAE tile can also reduce peak memory"
        )
    elif stage == "dlss5":
        advice = (
            "reduce the DLSS input resolution or disable DLSS 5; "
            "DLSS5NR processes each image as one full field"
        )
    elif stage in {"tiled_redraw", "blend", "model_upscale"}:
        advice = (
            "reduce batch-size, the base resolution/megapixels, or the upscale factor; "
            f"you can also disable the {stage} stage"
        )
    else:
        advice = "reduce batch-size or the base resolution/megapixels"
    return f"CUDA out of memory during {stage} ({current}); {advice}"


@contextmanager
def _stage(timings: dict[str, float], name: str, cfg: WorkflowConfig,
           width: int, height: int):
    _check_cancelled()
    device = torch.device(cfg.device)
    track_cuda = device.type == "cuda" and torch.cuda.is_available()
    nested = isinstance(timings, performance.StageTimings) and bool(timings._stack)
    if track_cuda and not nested:
        torch.cuda.reset_peak_memory_stats(device)
    try:
        with _Timer(timings, name, device, model=cfg.dit_model_name, width=width, height=height, batch=cfg.batch_size):
            yield
        if track_cuda and not nested:
            peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            logger.info("%s peak CUDA memory: %.2f GiB", name, peak_gib)
    except torch.cuda.OutOfMemoryError as exc:
        memory = ""
        if track_cuda:
            allocated = torch.cuda.memory_allocated(device) / (1024 ** 3)
            reserved = torch.cuda.memory_reserved(device) / (1024 ** 3)
            memory = f" (allocated={allocated:.2f} GiB, reserved={reserved:.2f} GiB)"
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise PipelineOutOfMemoryError(
            _oom_message(name, cfg, width, height) + memory
        ) from exc


#: Loaded models are kept for the lifetime of the process, so a second
#: ``run_workflow`` call in the same process skips all checkpoint loading.
#: Diffusion runtimes are owned by their backend (see ``backends``).
_INPUT_CACHE: LruCache[tuple, tuple[int | None, LoadedInput]] = LruCache(
    8, max_bytes=512 * 1024**2, size_of=lambda entry: entry[1].tensor.nbytes,
)
_OUTPUT_LOCK = threading.Lock()


class OutputWriter:
    """One in-flight CPU save; a new inference overlaps the preceding save."""

    def __init__(self):
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="imago-output")
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._pending: Future[None] | None = None
        self._sources: set[bytes] = set()
        self._closed = False

    @property
    def pending_sources(self) -> frozenset[bytes]:
        with self._lock:
            return frozenset(self._sources)

    def reserve_source(self, identifier: bytes) -> None:
        with self._lock:
            self._sources.add(identifier)

    def release_source(self, identifier: bytes) -> None:
        with self._condition:
            if identifier in self._sources:
                self._sources.discard(identifier)
                self._condition.notify_all()

    def submit(self, output: _WorkflowOutput) -> Future[None]:
        with self._lock:
            if self._closed:
                raise RuntimeError("output writer is closed")
            previous = self._pending
        if previous is not None:
            previous.exception()
        with self._lock:
            if self._closed:
                raise RuntimeError("output writer is closed")
            future = self._pool.submit(_save_workflow, output)
            self._pending = future
        return future

    def wait(self) -> None:
        with self._condition:
            future = self._pending
            sources = frozenset(self._sources)
        if future is not None:
            future.result()
        if sources:
            with self._condition:
                self._condition.wait_for(lambda: not (self._sources & sources))

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> None:
        with self._lock:
            self._closed = True
        self._pool.shutdown(wait=True)


class _InferenceCoordinator:
    """Serialize GPU work while prioritizing waiting interactive requests."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._active = False
        self._interactive_waiters = 0

    @contextmanager
    def acquire(self, *, interactive: bool = False):
        with self._condition:
            if interactive:
                self._interactive_waiters += 1
            try:
                while self._active or (
                    not interactive and self._interactive_waiters > 0
                ):
                    self._condition.wait()
                self._active = True
            finally:
                if interactive:
                    self._interactive_waiters -= 1
        try:
            yield
        finally:
            with self._condition:
                self._active = False
                self._condition.notify_all()


_INFERENCE_COORDINATOR = _InferenceCoordinator()


def _cached_pipeline(
    cfg: WorkflowConfig,
    plan: ExecutionPlan | None = None,
):
    """Return the resident runtime of the backend that executes ``plan``."""
    plan = plan or resolve_execution_plan(cfg)
    backend = resolve_backend(plan)
    runtime = backend.runtime(cfg, plan)
    _admit_runtime(backend, cfg, plan, runtime)
    return runtime


def _isolated_pipeline(cfg: WorkflowConfig, plan: ExecutionPlan):
    backend = resolve_backend(plan)
    runtime = backend.isolated_runtime(cfg, plan)
    _admit_runtime(backend, cfg, plan, runtime)
    return runtime


def _admit_runtime(
    backend: ModelBackend, cfg: WorkflowConfig, plan: ExecutionPlan, runtime: Any,
) -> None:
    """Admit ``runtime``'s exact components before any of them loads (runtimes
    load lazily, so creating one first costs nothing)."""
    environment = RuntimeEnvironment.from_config(cfg)
    previous = RESIDENCY.status()["active_backend"]
    started = time.perf_counter()
    components = tuple(runtime.components.values())
    try:
        admit_render(RESIDENCY, backend, environment, cfg, plan, components=components)
    except MemoryAdmissionError as exc:
        logger.warning(
            "GPU admission requires releasing completed enhancement caches: %s", exc,
        )
        _release_finished_enhancement_models()
        dlss5.release_model()
        admit_render(RESIDENCY, backend, environment, cfg, plan, components=components)
    if previous is not None and previous != backend.descriptor.backend_id:
        performance.PERFORMANCE.record(
            "model_switch", "backend", time.perf_counter() - started,
            previous=previous, model=backend.descriptor.backend_id,
        )


def _conditioning_pipeline(cfg: WorkflowConfig):
    """The vision-language runtime for descriptions and prompt expansion; it
    must not evict the active diffusion model."""
    from .backends.registry import get_backend, vision_language_descriptor

    provider = vision_language_descriptor()
    if provider is None:
        raise RuntimeError("no registered backend provides a vision-language runtime")
    return get_backend(provider.backend_id).conditioning_runtime(cfg)


UPSCALER_OWNER = "finish:upscaler"
RESTORATION_OWNER = "finish:restoration"


def _image_model_modules(model: Any) -> tuple[torch.nn.Module, ...]:
    """Spandrel descriptors wrap the module that holds the weights."""
    inner = getattr(model, "model", model)
    return (inner,) if isinstance(inner, torch.nn.Module) else ()


def _upscaler_component(model_name: str, device: str, model_root: str) -> Component:
    path = Path(loaders.resolve_model("upscale_models", model_name, model_root))
    return Component(UPSCALER_OWNER, "upscaler", (path,), (), device)


def _restorer_component(model_name: str, device: str, model_root: str) -> Component:
    path = Path(loaders.resolve_model("restoration_models", model_name, model_root))
    return Component(RESTORATION_OWNER, "restorer", (path,), (), device)


def _cached_upscale_model(model_name: str, device: str, model_root: str):
    return COMPONENTS.get(
        _upscaler_component(model_name, device, model_root),
        lambda: loaders.load_upscale_model(model_name, device, model_root),
        modules=_image_model_modules,
    )


def _cached_restoration_model(model_name: str, device: str, model_root: str):
    return COMPONENTS.get(
        _restorer_component(model_name, device, model_root),
        lambda: loaders.load_restoration_model(model_name, device, model_root),
        modules=_image_model_modules,
    )


#: The residency owner of each shared auxiliary model kind a render strategy
#: may declare (``BackendDescriptor.strategy_auxiliary_models``).
AUXILIARY_OWNERS = {"depth": depth_estimation.DEPTH_OWNER}


def _job_stages(plan: ExecutionPlan) -> list[tuple[str, frozenset[str]]]:
    """``(stage, owners)`` in execution order, the render first."""
    from .backends.registry import descriptor_for
    from .seedvr2 import OWNER as SEEDVR2_OWNER

    foundation = plan.render.foundation.backend_id
    auxiliary = descriptor_for(foundation).strategy_auxiliary_models.get(plan.render.strategy, ())
    render = {foundation, *(AUXILIARY_OWNERS[kind] for kind in auxiliary)}
    finishing = {
        "model-upscale": {UPSCALER_OWNER}, "seedvr2": {SEEDVR2_OWNER}, "blend": {UPSCALER_OWNER},
        "restoration": {RESTORATION_OWNER}, "dlss5": {dlss5.OWNER},
    }
    stages = [("render", frozenset(render))]
    for stage in plan.finish:
        owners = (
            {stage.backend_id or foundation, UPSCALER_OWNER} if stage.stage_id == "tiled-redraw"
            else finishing.get(stage.stage_id, set())
        )
        stages.append((stage.stage_id, frozenset(owners)))
    return stages


#: GPU memory a prefetch leaves free for whatever starts next.
PREFETCH_HEADROOM_BYTES = 2 * 1024**3


def _prefetch_for_next_job(
    used: list[Component], next_owners: frozenset[str] | None, device: str,
) -> None:
    """Bring back, in the background, components this job used (or those of
    them the queued next job uses) that were parked, into free GPU memory
    only. It runs while this job's outputs are saved and the next job is set
    up; anything unneeded leaves again cheaply under pressure."""
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        return
    wanted = [c for c in used if next_owners is None or c.owner in next_owners]
    if not any(HOST_TIER.parked_size(c) is not None for c in wanted):
        return

    def restore() -> None:
        try:
            with _INFERENCE_COORDINATOR.acquire():
                free = device_budget(device) - torch.cuda.memory_allocated(device)
                restored = COMPONENTS.prefetch(wanted, int(free) - PREFETCH_HEADROOM_BYTES)
                if restored:
                    logger.info("prefetched %s for the next job", ", ".join(f"{c.owner}:{c.role}" for c in restored))
        except Exception:
            logger.exception("prefetch for the next job failed")

    threading.Thread(target=restore, name="imago-prefetch", daemon=True).start()


def job_owners(cfg: WorkflowConfig) -> frozenset[str] | None:
    """Every model owner a render of ``cfg`` uses, or None if it cannot plan."""
    try:
        stages = _job_stages(resolve_execution_plan(cfg))
    except Exception:  # an invalid queued job fails when it runs, not here
        return None
    return frozenset().union(*(owners for _stage, owners in stages))


def _begin_job(cfg: WorkflowConfig, plan: ExecutionPlan) -> None:
    state = _JOB_STAGES.get()
    if state is None:
        return
    state["stages"], state["position"] = _job_stages(plan), 0
    RESIDENCY.plan_job(frozenset().union(*(owners for _stage, owners in state["stages"])))


def _advance_job(stage_id: str) -> None:
    """Tell residency that ``stage_id`` starts: earlier stages' models are
    now only as valuable as the next job makes them."""
    state = _JOB_STAGES.get()
    if state is None:
        return
    stages = state["stages"]
    for index in range(state["position"], len(stages)):
        if stages[index][0] == stage_id:
            state["position"] = index
            RESIDENCY.advance_job(frozenset().union(*(owners for _stage, owners in stages[index:])))
            return


def _release_cached_models() -> None:
    """Every model leaves the GPU (parked in host memory when it fits)."""
    RESIDENCY.release_all()
    for backend in instantiated_backends():
        backend.release()
    _INPUT_CACHE.clear()
    from .seedvr2 import release_upscaler

    release_upscaler()
    depth_estimation.release_depth_model()
    dlss5.release_model()
    gc.collect()
    torch.cuda.empty_cache()


def _release_finished_enhancement_models() -> None:
    """Move completed enhancement models off the GPU without evicting the base
    pipeline. DLSS is released separately by its caller."""
    for component in COMPONENTS.loaded():
        if component.owner.startswith("finish:") and component.owner != dlss5.OWNER:
            COMPONENTS.evict(component)
    gc.collect()
    torch.cuda.empty_cache()


def expand_theme(config: WorkflowConfig, theme: str, seed: int) -> str:
    """Expand one theme with the resident vision-language conditioning model."""
    from .backends.registry import require_expansion_prompt

    require_expansion_prompt()
    preflight(config)
    with _INFERENCE_COORDINATOR.acquire():
        return _conditioning_pipeline(config).expand_theme(
            theme,
            seed,
            config.theme_system_prompt,
        )


def _load_description_image(
    data: bytes,
    content_type: str,
) -> tuple[Tensor, int, int]:
    if content_type not in image_description.SUPPORTED_CONTENT_TYPES:
        raise image_description.InvalidImageDescription(
            "image must be PNG, JPEG, or WebP"
        )
    if not data:
        raise image_description.InvalidImageDescription(
            "image upload must not be empty"
        )
    if len(data) > image_description.MAX_UPLOAD_BYTES:
        raise image_description.InvalidImageDescription(
            f"image upload must be at most "
            f"{image_description.MAX_UPLOAD_BYTES // (1024 * 1024)} MB"
        )
    try:
        with Image.open(io.BytesIO(data)) as opened:
            expected_format = image_description.SUPPORTED_CONTENT_TYPES[content_type]
            if opened.format != expected_format:
                raise image_description.InvalidImageDescription(
                    f"image bytes do not match {content_type}"
                )
            if getattr(opened, "n_frames", 1) != 1:
                raise image_description.InvalidImageDescription(
                    "animated images are not supported"
                )
            width, height = opened.size
            if width < 1 or height < 1:
                raise image_description.InvalidImageDescription(
                    "image dimensions must be positive"
                )
            if width * height > image_description.MAX_IMAGE_PIXELS:
                raise image_description.InvalidImageDescription(
                    "image must contain at most "
                    f"{image_description.MAX_IMAGE_PIXELS:,} pixels"
                )
            opened.load()
            converted = ImageOps.exif_transpose(opened).convert("RGB")
    except image_description.InvalidImageDescription:
        raise
    except (Image.DecompressionBombError, OSError, ValueError) as exc:
        raise image_description.InvalidImageDescription(
            "image is corrupt or unsupported"
        ) from exc
    width, height = converted.size
    return image_ops.pil_to_tensor(converted), width, height


def describe_image(
    config: WorkflowConfig,
    data: bytes,
    content_type: str,
) -> image_description.ImageDescription:
    """Describe an uploaded image as a reusable generation prompt."""
    image, width, height = _load_description_image(data, content_type)
    with _INFERENCE_COORDINATOR.acquire(interactive=True):
        description = _conditioning_pipeline(config).analyze_images(
            [image],
            image_description.INSTRUCTION,
            grounding_px=image_description.GROUNDING_PX,
            max_new_tokens=image_description.MAX_NEW_TOKENS,
            temperature=0.0,
            system_prompt=image_description.SYSTEM_PROMPT,
        )
    return image_description.ImageDescription(
        description=description,
        width=width,
        height=height,
        model=config.text_encoder_model_name,
    )


def _input_snapshot(path: Path) -> tuple:
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _load_input(path: str, mode: str) -> LoadedInput:
    source = Path(path).expanduser().absolute()
    snapshot = _input_snapshot(source)
    key = (str(source), mode, snapshot)
    entry = _INPUT_CACHE.get(key)
    if (
        entry is not None and entry[0] is not None
        and entry[0] == tensor_version(entry[1].tensor)
    ):
        return entry[1]
    data = source.read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        transposed = ImageOps.exif_transpose(image)
        if mode == "RGBA":
            tensor = image_ops.pil_to_tensor(transposed, keep_alpha=True)
        else:
            tensor = image_ops.pil_to_tensor(transposed.convert(mode))
    if mode == "L":
        tensor = tensor[..., 0]
    loaded = LoadedInput(tensor, metadata.input_id(path, data))
    try:
        unchanged = _input_snapshot(source) == snapshot
    except OSError:
        unchanged = False
    if unchanged:
        for old_key in list(_INPUT_CACHE):
            if old_key[:2] == key[:2]:
                _INPUT_CACHE.pop(old_key)
        _INPUT_CACHE.put(key, (tensor_version(tensor), loaded))
    return loaded


def _load_input_image(path: str, *, keep_alpha: bool = False) -> LoadedInput:
    return _load_input(path, "RGBA" if keep_alpha else "RGB")


def _load_input_mask(path: str) -> LoadedInput:
    return _load_input(path, "L")


def _run_dlss5(
    cfg: WorkflowConfig,
    image: Tensor,
    stages: dict[str, Tensor],
    timings: dict[str, float],
    say: Callable[[str], None],
    width: int,
    height: int,
    *,
    position: str,
) -> Tensor:
    if not cfg.run_dlss5 or cfg.dlss5_position != position:
        return image
    label = "before upscaling" if position == "before-upscale" else "final enhancement"
    say(f"DLSS 5 {label} @ {cfg.dlss5_intensity:g}")

    def enhance() -> Tensor:
        return dlss5.enhance(
            image,
            model_root=cfg.model_root,
            device=cfg.device,
            intensity=cfg.dlss5_intensity,
            style=cfg.dlss5_style,
            tone=cfg.dlss5_tone,
            structure=cfg.dlss5_structure,
            skin=cfg.dlss5_skin,
            auto_mask=cfg.dlss5_auto_mask,
            seed=cfg.resolve_dlss5_seed(),
        )

    # A redraw may still need the render's own runtime after an early DLSS.
    protected = (
        (RESIDENCY.status()["active_backend"],)
        if position == "before-upscale" and RESIDENCY.status()["active_backend"]
        else ()
    )
    retry_dlss = False
    try:
        with _stage(timings, "dlss5", cfg, width, height):
            _admit_finishing(cfg, "dlss5", image, protected_owners=protected)
            image = enhance()
    except (PipelineOutOfMemoryError, MemoryAdmissionError):
        retry_dlss = True
        logger.warning(
            "DLSS 5 exhausted CUDA memory with enhancement models "
            "resident; releasing completed enhancement caches and retrying"
        )
    if retry_dlss:
        # Release the failed traceback before reclaiming memory and retrying.
        _release_finished_enhancement_models()
        with _stage(timings, "dlss5", cfg, width, height):
            image = enhance()
    stages["dlss5"] = image
    return image


def _release_diffusion_runtimes() -> None:
    """Drop every resident diffusion runtime; finishing models stay cached."""
    RESIDENCY.release_all()
    for backend in instantiated_backends():
        backend.release()
    gc.collect()
    torch.cuda.empty_cache()


def _admit_finishing(
    cfg: WorkflowConfig,
    stage: str,
    image: Tensor,
    *,
    protected_owners: tuple[str, ...] = (),
) -> None:
    """Make room for ``stage`` on ``image`` before it runs: its weights unless
    resident, plus its measured working set (see ``memory_admission``).
    Resident components are evicted, least recently used first, only as far
    as the estimate requires."""
    _advance_job(stage.replace("_", "-"))
    environment = RuntimeEnvironment.from_config(cfg)
    if not memory_admission.uses_cuda(environment):
        return
    pixels = int(image.shape[1]) * int(image.shape[2])
    if stage == "seedvr2":
        from .seedvr2 import OWNER as SEEDVR2_OWNER
        from .seedvr2 import upscaler_component, weight_paths

        seedvr2 = cfg.resolve_seedvr2()
        dit, vae = weight_paths(seedvr2)
        owner, assets = SEEDVR2_OWNER, (("dit", dit), ("vae", vae))
        components = (upscaler_component(seedvr2),)
        tile_pixels = (seedvr2.vae_tile or 1088) ** 2
        activation = int(memory_admission.SEEDVR2_WORKING_BYTES * max(
            1.0, tile_pixels / memory_admission.SEEDVR2_REFERENCE_TILE_PIXELS,
        ))
        signature = (seedvr2.dit_model, seedvr2.vae_model, seedvr2.vae_tile)
    elif stage == "dlss5":
        weights, _config = dlss5.require_models(cfg.model_root)
        owner, assets = dlss5.OWNER, (("model", Path(weights)),)
        components = (dlss5.model_component(cfg.model_root, cfg.device),)
        activation = pixels * memory_admission.DLSS5_BYTES_PER_PIXEL
        signature = (int(image.shape[1]), int(image.shape[2]))
    elif stage in {"model_upscale", "blend"}:
        names = (
            (cfg.model_upscale_name,) if stage == "model_upscale"
            else tuple(name for name in (cfg.blend_upscale_model_name, cfg.blend_refiner_model_name) if name)
        )
        owner = UPSCALER_OWNER
        assets = tuple(
            ("upscaler", Path(loaders.resolve_model("upscale_models", name, cfg.model_root)))
            for name in names
        )
        components = tuple(_upscaler_component(name, cfg.device, cfg.model_root) for name in names)
        activation = memory_admission.UPSCALER_WORKING_BYTES
        signature = names
    elif stage == "restoration":
        name = restoration.required_model_name(cfg.restoration_mode)
        owner = RESTORATION_OWNER
        assets = (
            (("restorer", Path(loaders.resolve_model("restoration_models", name, cfg.model_root))),)
            if name else ()
        )
        components = (_restorer_component(name, cfg.device, cfg.model_root),) if name else ()
        activation = memory_admission.RESTORATION_WORKING_BYTES
        signature = (cfg.restoration_mode,)
    else:
        return
    memory_admission.admit_finishing(RESIDENCY, memory_admission.finishing_reservation(
        stage, environment, owner=owner, assets=assets,
        components=tuple(component.key for component in components), activation_bytes=activation,
        signature=signature, protected_owners=protected_owners,
    ))


def _finish_stage(
    timings: dict[str, float],
    name: str,
    cfg: WorkflowConfig,
    width: int,
    height: int,
    image: Tensor,
    run: Callable[[], Tensor],
) -> Tensor:
    """Run one post-diffusion stage after admitting its estimated memory.

    Sampling is over by now, so any resident diffusion runtime may make room.
    An estimate that still proves short releases them all and retries once;
    the observed peak then corrects that stage's next estimate.
    """
    environment = RuntimeEnvironment.from_config(cfg)
    try:
        with _stage(timings, name, cfg, width, height):
            _admit_finishing(cfg, name, image)
            with memory_admission.observe_memory(RESIDENCY, environment):
                return run()
    except (PipelineOutOfMemoryError, MemoryAdmissionError):
        logger.warning(
            "%s did not fit beside the resident diffusion models; "
            "releasing them and retrying", name,
        )
    # Retried outside the handler so the failed attempt's tensors are freed.
    _release_diffusion_runtimes()
    with _stage(timings, name, cfg, width, height):
        return run()


def _run_nondiffusion_enhancements(
    cfg: WorkflowConfig,
    plan: ExecutionPlan,
    image: Tensor,
    stages: dict[str, Tensor],
    timings: dict[str, float],
    say: Callable[[str], None],
    width: int,
    height: int,
) -> Tensor:
    """Run the shared post-diffusion stages for direct and relay generation."""
    finish_ids = {stage.stage_id for stage in plan.finish}
    if "seedvr2" not in finish_ids:
        say(progress_label(5, "SeedVR2 skipped"))
    if "blend" not in finish_ids or cfg.blend_factor == 0:
        say(progress_label(6, "blend skipped"))
    if "cleanup" not in finish_ids:
        say(progress_label(7, "edge-aware final cleanup skipped"))
    if "tonal-balance" not in finish_ids:
        say(progress_label(8, "neutral tonal balance skipped"))

    values = {("input", "base"): image}
    render_output = plan.render_graph.outputs.get("image")
    if render_output is not None:
        values[(f"render:{render_output.node}", render_output.port)] = image
    for node in plan.program_graph.ordered():
        if not node.node_id.startswith("finish:"):
            continue
        def value(port: str = "image") -> Tensor:
            ref = node.inputs[port]
            return values[(ref.node, ref.port)]

        if node.stage_id == "model-upscale":
            say(f"Model upscale -> {cfg.model_upscale_resolution}px longest side")
            image = _finish_stage(
                timings, "model_upscale", cfg, width, height, value(),
                lambda: upscale.upscale_to_resolution(
                    _cached_upscale_model(cfg.model_upscale_name, cfg.device, cfg.model_root),
                    value(), cfg.model_upscale_resolution, device=cfg.device,
                ),
            )
            stages["model_upscale"] = image
        elif node.stage_id == "seedvr2":
            say(progress_label(5, f"SeedVR2 -> {cfg.seedvr2.resolution}px"))
            from .seedvr2 import seedvr2_upscale

            image = _finish_stage(
                timings, "seedvr2", cfg, width, height, value(),
                lambda: seedvr2_upscale(value(), cfg.resolve_seedvr2()),
            )
            stages["seedvr2"] = image
        elif node.stage_id == "blend" and cfg.blend_factor != 0:
            base, seed_out = value("base"), value("seedvr2")
            target_width, target_height, _ = image_dimensions(seed_out)
            refinement = " + 1x refinement" if cfg.blend_refiner_model_name else ""
            say(progress_label(6, f"model upscale + lanczos to {target_width}x{target_height}{refinement} + blend {cfg.blend_factor}"))
            image = _finish_stage(
                timings, "blend", cfg, width, height, seed_out,
                lambda: blend.upscale_and_blend(
                    _cached_upscale_model(cfg.blend_upscale_model_name, cfg.device, cfg.model_root),
                    base, seed_out, cfg.blend_factor, cfg.blend_mode,
                    _cached_upscale_model(cfg.blend_refiner_model_name, cfg.device, cfg.model_root)
                    if cfg.blend_refiner_model_name else None,
                    device=cfg.device,
                ),
            )
            stages["blend"] = image
        elif node.stage_id == "cleanup":
            say(progress_label(7, f"edge-aware final cleanup @ {cfg.final_cleanup_strength:g}"))
            with _stage(timings, "final_cleanup", cfg, width, height):
                image = final_cleanup.finish(value().to(cfg.device), cfg.final_cleanup_strength)
            stages["final_cleanup"] = image
        elif node.stage_id == "restoration":
            say(f"Restoration {cfg.restoration_mode} @ {cfg.restoration_strength:g}")
            model_name = restoration.required_model_name(cfg.restoration_mode)
            image = _finish_stage(
                timings, "restoration", cfg, width, height, value(),
                lambda: restoration.apply(
                    value(), cfg.restoration_mode, cfg.restoration_strength,
                    model=_cached_restoration_model(model_name, cfg.device, cfg.model_root)
                    if model_name is not None else None, device=cfg.device,
                ),
            )
            stages["restoration"] = image
        elif node.stage_id == "tonal-balance":
            say(progress_label(8, "neutral tonal balance " f"{cfg.tonal_balance_black_percentile:g}–{cfg.tonal_balance_white_percentile:g} percentiles"))
            with _stage(timings, "tonal_balance", cfg, width, height):
                image = tonal_balance.finish(
                    value(), cfg.tonal_balance_black_percentile,
                    cfg.tonal_balance_white_percentile, cfg.tonal_balance_neutral_strength,
                )
            stages["tonal_balance"] = image
        elif node.stage_id == "dlss5" and node.node_id == "finish:dlss5-final":
            image = _run_dlss5(cfg, value(), stages, timings, say, width, height, position="final")
        values[(node.node_id, "image")] = image
    return image


def _run_multipass(
    cfg: WorkflowConfig,
    plan: ExecutionPlan,
    say: Callable[[str], None],
    timings: dict[str, float],
    width: int,
    height: int,
    inputs: _WorkflowInputs,
) -> _WorkflowOutput:
    """Run the backend's multi-pass render strategy on an isolated runtime,
    then the normal non-diffusion finish."""
    backend = resolve_backend(plan)
    runtime = _isolated_pipeline(cfg, plan)
    torch.cuda.empty_cache()
    refs = _resolve_render_references(cfg, inputs)
    prompt = cfg.resolve_effective_prompt()
    try:
        with _stage(timings, plan.render.strategy.replace("-", "_"), cfg, width, height):
            rendered = backend.render_multipass(
                runtime,
                RenderRequest(
                    plan=plan, prompt=prompt, width=width, height=height,
                    references=refs.tensors, reference_keys=refs.cache_keys, masks=refs.masks,
                    inputs=RenderInputs.from_config(cfg, plan.render.conditioning.protocol),
                ),
                cfg=cfg,
                say=say,
            )
    finally:
        gc.collect()
        torch.cuda.empty_cache()

    base = rendered.image
    stages = {**rendered.stages, "base": base}
    image = _run_dlss5(
        cfg, base, stages, timings, say, width, height, position="before-upscale",
    )
    stages["tiled_redraw"] = stages["color_match"] = image
    say(progress_label(3, "Tiled redraw skipped"))
    say(progress_label(4, "ColorMatch skipped"))
    final = _run_nondiffusion_enhancements(
        cfg,
        plan,
        image,
        stages,
        timings,
        say,
        width,
        height,
    )
    final, stages = _images_to_cpu(final, stages)
    out_width, out_height, _ = image_dimensions(final)
    return _WorkflowOutput(
        WorkflowResult(
            image=final,
            prompt=prompt,
            width=out_width,
            height=out_height,
            stages=stages,
            timings=timings,
            seed=cfg.seed,
        ),
        cfg,
        plan,
        refs.ids,
        rendered.rendered_prompt,
    )


def run_workflow(config: WorkflowConfig | None = None,
                 progress: Callable[[str], None] | None = None, *,
                 output_writer: OutputWriter | None = None,
                 cancel_requested: Callable[[], bool] | None = None,
                 begin_finalizing: Callable[[], bool] | None = None) -> WorkflowResult:
    """Execute one GPU workflow without racing other resident-model tasks."""
    cfg = config or WorkflowConfig()
    preflight(cfg)
    inputs = _load_references(cfg)
    token = _CANCEL_REQUESTED.set(cancel_requested)
    job = _JOB_STAGES.set({"stages": [], "position": 0})
    try:
        with _INFERENCE_COORDINATOR.acquire():
            mark = COMPONENTS.mark()
            try:
                output = _run_workflow(cfg, progress, inputs=inputs)
            except GPU_MEMORY_ERRORS:
                _release_cached_models()
                raise
            else:
                # A service saves outputs in the background; the GPU is free meanwhile.
                if output_writer is not None:
                    _prefetch_for_next_job(COMPONENTS.used_since(mark), RESIDENCY.next_job_owners(), cfg.device)
            finally:
                RESIDENCY.end_job()
                HOST_TIER.trim()
        _check_cancelled()
        if begin_finalizing is not None and not begin_finalizing():
            raise WorkflowCancelled("job cancelled")
    finally:
        _JOB_STAGES.reset(job)
        _CANCEL_REQUESTED.reset(token)
    result = output.result
    if cfg.save and output_writer is not None:
        result.output_future = output_writer.submit(output)
    else:
        _save_workflow(output)
    say = progress or (lambda msg: logger.info("%s", msg))
    status = "rendered" if cfg.save and output_writer is not None else "done"
    suffix = "; saving output" if cfg.save and output_writer is not None else ""
    say(f"{status}: {result.width}x{result.height} in {performance.elapsed_total(result.timings):.1f}s{suffix}")
    return result


#: The finishing stages a redraw pass skips: it renders one frame.
_REDRAW_STAGES_OFF = {
    "run_tiled_redraw": False,
    "run_color_match": False,
    "run_model_upscale": False,
    "run_seedvr2": False,
    "run_blend": False,
    "run_dlss5": False,
    "run_final_cleanup": False,
    "run_tonal_balance": False,
}


def redraw_settings(
    descriptor: BackendDescriptor, model_name: str, loras: Sequence[Any] = (),
) -> dict[str, Any]:
    """The configuration a redraw pass on ``model_name`` starts from: none of
    the base render's generation features or toggles (but those it keeps), no
    toggle the model does not take, no visual relay or finishing stage, and
    the standard workflow."""
    return {
        **redraw_features_off(),
        **descriptor.settings_it_lacks(),
        "dit_model_name": model_name,
        "loras": list(loras),
        "visual_relay_mode": "off",
        "workflow": "standard",
        **_REDRAW_STAGES_OFF,
    }



def _redraw(
    cfg: WorkflowConfig,
    image: Tensor,
    rendered_prompt: str,
    upscale_model: Any,
    params: tiled_redraw.TiledRedrawParams,
    width: int,
    height: int,
    *,
    base: tuple[Any, Any] | None = None,
) -> Tensor:
    """Redraw ``image`` the same way on every model. ``base`` is the render's
    ``(backend, runtime)``, reused when the refine model and LoRAs are its own;
    otherwise the refine model gets its own runtime."""
    from .backends.refine_tiling import redraw
    from .backends.registry import descriptor_for
    from .bundles import backend_for_model

    refine_model = cfg.tiled_redraw_model_name or cfg.dit_model_name
    refine_loras = [(name, strength) for name, strength in cfg.tiled_redraw_loras if strength]
    reuse = base is not None and refine_model == cfg.dit_model_name and not refine_loras
    if reuse:
        backend, runtime = base
        descriptor = backend.descriptor
        negative_prompt = cfg.negative_prompt
        negative_guidance = cfg.negative_guidance_strength
    else:
        descriptor = descriptor_for(backend_for_model(cfg.model_root, refine_model))
        multiple = descriptor.resolution.multiple
        # The job's negative prompt, else the refine model's own default.
        negative_prompt = cfg.negative_prompt or descriptor.default_negative_prompt
        negative_guidance = 0.0
        settings = redraw_settings(descriptor, refine_model, refine_loras)
        settings.update(
            width=max(multiple, (width // multiple) * multiple),
            height=max(multiple, (height // multiple) * multiple),
            steps=cfg.tiled_redraw_steps,
            cfg=float(params.cfg),
            sampler_name=params.sampler_name,
            scheduler=params.scheduler,
            negative_prompt=negative_prompt,
        )
        refine_cfg = replace(cfg.without_references(), **settings)
        refine_plan = resolve_execution_plan(refine_cfg)
        runtime = _cached_pipeline(refine_cfg, refine_plan)
    if not isinstance(runtime, RefineRuntime):
        raise ValueError(f"backend {descriptor.backend_id!r} does not implement tiled redraw")
    _advance_job("tiled-redraw")
    conditioning = runtime.encode_prompt(rendered_prompt)
    negative = (
        runtime.encode_negative(negative_prompt)
        if float(params.cfg) != 1.0 or negative_guidance
        else None
    )
    return redraw(
        descriptor.refine_tiling,
        runtime,
        RedrawRequest(
            image=image,
            conditioning=conditioning,
            negative=negative,
            upscale_model=upscale_model,
            params=params,
            negative_guidance_strength=negative_guidance,
            negative_guidance_steps=max(1, cfg.negative_guidance_steps),
            vae_degrid=cfg.vae_degrid,
        ),
    )


# ``(role, id, image)`` for each configured reference, in configured order.
_WorkflowInputs = tuple[tuple[str, str, LoadedInput], ...]


def _load_references(cfg: WorkflowConfig) -> _WorkflowInputs:
    """Read every reference image before waiting for the GPU."""
    mode = cfg.reference_spec()
    if mode is None:
        return ()
    from .backends.registry import descriptor_for
    from .bundles import backend_for_model

    keep_alpha = descriptor_for(backend_for_model(cfg.model_root, cfg.dit_model_name)).output_alpha
    return tuple(
        (
            role,
            reference_id,
            _load_input_mask(path)
            if mode.role(role) is not None and mode.role(role).mask
            else _load_input_image(path, keep_alpha=keep_alpha),
        )
        for role, path, reference_id in cfg.references
    )


def _tiled_redraw_params(cfg: WorkflowConfig) -> tiled_redraw.TiledRedrawParams:
    """The tiled-redraw stage settings."""
    return tiled_redraw.TiledRedrawParams(
        upscale_by=cfg.tiled_redraw_upscale_by,
        seed=cfg.tiled_redraw_seed,
        steps=cfg.tiled_redraw_steps,
        cfg=cfg.tiled_redraw_cfg,
        sampler_name=cfg.tiled_redraw_sampler_name,
        scheduler=cfg.tiled_redraw_scheduler,
        denoise=cfg.tiled_redraw_denoise,
        order=cfg.tiled_redraw_traversal,
    )


def _run_promotion(
    cfg: WorkflowConfig,
    plan: ExecutionPlan,
    say: Callable[[str], None],
    timings: dict[str, float],
    width: int,
    height: int,
    inputs: _WorkflowInputs,
) -> _WorkflowOutput:
    """Finish a saved draft base without re-sampling it. Only a cross-model
    refine may redraw it; same-model redraw needs the original conditioning."""
    finish_ids = {stage.stage_id for stage in plan.finish}
    if (cfg.run_tiled_redraw or cfg.run_color_match) and not (
        cfg.run_tiled_redraw and cfg.tiled_redraw_model_name
    ):
        raise ValueError("promotion cannot rerun tiled redraw or color matching")
    with _stage(timings, "load_base", cfg, width, height):
        with Image.open(cfg.promote_image) as source:
            # Drafts of alpha-capable models are saved as RGBA PNGs.
            base = image_ops.pil_to_tensor(source, keep_alpha=True)
    if image_dimensions(base)[:2] != (width, height):
        raise ValueError("draft base dimensions do not match the original job")
    stages = {"base": base}
    rendered_prompt = cfg.resolve_effective_prompt()
    finishing_input = _run_dlss5(cfg, base, stages, timings, say, width, height, position="before-upscale")
    # RGB-only finishing stages run without alpha; it is re-attached at the end.
    finishing_input, base_alpha = _split_alpha(finishing_input)
    if "tiled-redraw" in finish_ids and cfg.tiled_redraw_model_name:
        say(progress_label(3, f"Cross-model refine ({cfg.tiled_redraw_model_name})"))
        with _stage(timings, "tiled_redraw", cfg, width, height):
            upscale_model = _cached_upscale_model(
                cfg.upscale_model_name, cfg.device, cfg.model_root
            )
            params = _tiled_redraw_params(cfg)
            upscaled = _redraw(
                cfg,
                finishing_input,
                rendered_prompt,
                upscale_model,
                params,
                width,
                height,
            )
            gc.collect()
            torch.cuda.empty_cache()
        stages["tiled_redraw"] = upscaled
        if "color-match" in finish_ids:
            say(progress_label(4, f"ColorMatch {cfg.color_match_method} @ {cfg.color_match_strength}"))
            with _stage(timings, "color_match", cfg, width, height):
                matched = color_match.color_match(
                    finishing_input, upscaled, cfg.color_match_method, cfg.color_match_strength
                )
        else:
            matched = upscaled
        stages["color_match"] = matched
        finishing_input = matched
    final = _run_nondiffusion_enhancements(cfg, plan, finishing_input, stages, timings, say, width, height)
    if base_alpha is not None:
        final = _reattach_alpha(final, base_alpha)
    out_w, out_h, _ = image_dimensions(final)
    # The draft's inputs were reloaded, so the final's manifest records the
    # same reference provenance as an unpromoted render.
    refs = _resolve_render_references(cfg, inputs)
    return _WorkflowOutput(WorkflowResult(final.cpu(), prompt=rendered_prompt, width=out_w, height=out_h, stages={key: value.cpu() for key,value in stages.items()}, timings=timings, seed=cfg.seed), cfg, plan, refs.ids, rendered_prompt)


def _run_workflow(config: WorkflowConfig | None = None,
                  progress: Callable[[str], None] | None = None, *,
                  inputs: _WorkflowInputs,
                  ) -> _WorkflowOutput:
    """Execute the pipeline and return the final image plus intermediates."""
    cfg = config or WorkflowConfig()
    plan = resolve_execution_plan(cfg)
    _begin_job(cfg, plan)
    denoise = plan.render.denoise
    cfg = replace(
        cfg,
        dit_model_name=plan.render.foundation.model,
        steps=denoise.steps,
        sampler_name=denoise.sampler,
        scheduler=denoise.scheduler,
        cfg=denoise.cfg,
    )
    accel.tune_backends()
    say = progress or (lambda msg: logger.info("%s", msg))
    timings: dict[str, float] = performance.StageTimings()
    stages: dict[str, Tensor] = {}
    finish_ids = {stage.stage_id for stage in plan.finish}

    width, height = cfg.resolve_size()
    say(f"base resolution: {width}x{height}")
    if cfg.promote_image:
        return _run_promotion(cfg, plan, say, timings, width, height, inputs)
    if plan.render.strategy != "single-pass":
        return _run_multipass(cfg, plan, say, timings, width, height, inputs)

    backend = resolve_backend(plan)
    pipe = _cached_pipeline(cfg, plan)
    refs = _resolve_render_references(cfg, inputs)

    prompt = cfg.resolve_effective_prompt()
    say(f"prompt: {prompt[:80]}{'...' if len(prompt) > 80 else ''}")
    request = RenderRequest(
        plan=plan,
        prompt=prompt,
        width=width,
        height=height,
        references=refs.tensors,
        reference_keys=refs.cache_keys,
        masks=refs.masks,
        inputs=RenderInputs.from_config(cfg, plan.render.conditioning.protocol),
    )
    session = backend.prepare_render(
        pipe,
        request,
        stage=lambda name: _stage(timings, name, cfg, width, height),
        say=say,
    )
    # Seed variance perturbs every model's conditioning the same way.
    session.conditioning = enhancers.vary_conditioning(session.conditioning, request.inputs)
    rendered_prompt = session.rendered_prompt

    def _sample_base(seed: int) -> Tensor:
        with _stage(timings, "sampling", cfg, width, height):
            latent = session.sample_latent(seed)
        with _stage(timings, "decode", cfg, width, height):
            return session.decode(latent)

    seed = cfg.seed
    say(progress_label(2, f"sampling {plan.render.denoise.steps} steps @ {width}x{height} (seed {seed})"))
    with _stage(timings, "base_sample", cfg, width, height):
        base = _sample_base(seed)
    stages["base"] = base
    finishing_input = _run_dlss5(
        cfg, base, stages, timings, say, width, height, position="before-upscale",
    )

    # Split off alpha channel before RGB-only finishing stages (tiled redraw,
    # ColorMatch, upscalers, SeedVR2) and re-attach after resizing at the end.
    finishing_rgb, base_alpha = _split_alpha(finishing_input)

    if "tiled-redraw" in finish_ids:
        upscaled = _run_tiled_redraw(
            cfg,
            backend,
            pipe,
            session,
            finishing_rgb,
            say,
            timings,
            width,
            height,
        )
    else:
        say(progress_label(3, "Tiled redraw skipped"))
        upscaled = finishing_rgb
    stages["tiled_redraw"] = upscaled

    if "color-match" in finish_ids:
        say(progress_label(4, f"ColorMatch {cfg.color_match_method} @ {cfg.color_match_strength}"))
        with _stage(timings, "color_match", cfg, width, height):
            matched = color_match.color_match(
                finishing_rgb, upscaled, cfg.color_match_method, cfg.color_match_strength
            )
    else:
        say(progress_label(4, "ColorMatch skipped"))
        matched = upscaled
    stages["color_match"] = matched

    # Release temporary diffusion allocations; resident weights stay cached.
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    matched_rgb = matched
    if base_alpha is None:
        matched_rgb, base_alpha = _split_alpha(matched)

    final = _run_nondiffusion_enhancements(
        cfg,
        plan,
        matched_rgb,
        stages,
        timings,
        say,
        width,
        height,
    )
    if base_alpha is not None:
        final = _reattach_alpha(final, base_alpha)
    final, stages = _images_to_cpu(final, stages)
    out_w, out_h, _ = image_dimensions(final)
    return _WorkflowOutput(
        WorkflowResult(
            image=final, prompt=prompt, width=out_w, height=out_h,
            stages=stages, timings=timings, seed=seed,
        ),
        cfg, plan, refs.ids, rendered_prompt,
    )


@dataclass(frozen=True)
class _RenderReferences:
    """Reference images in the order the reference mode declares their
    roles, its masks by role, and the provenance of each for the manifest."""

    tensors: tuple[Tensor, ...]
    cache_keys: tuple[str, ...]
    masks: dict[str, Tensor]
    ids: dict[str, dict[str, str]]


def _resolve_render_references(
    cfg: WorkflowConfig,
    inputs: _WorkflowInputs,
) -> _RenderReferences:
    mode = cfg.reference_spec()
    tensors: list[Tensor] = []
    keys: list[str] = []
    masks: dict[str, Tensor] = {}
    ids: dict[str, dict[str, str]] = {}
    for role in mode.roles if mode is not None else ():
        loaded = [(reference_id, item) for name, reference_id, item in inputs if name == role.role]
        for index, (reference_id, item) in enumerate(loaded, start=1):
            label = role.role if role.max == 1 else f"{role.role}-{index}"
            ids[label] = {**item.identifier, **({"id": reference_id} if reference_id else {})}
            if role.mask:
                masks[role.role] = item.tensor
            else:
                tensors.append(item.tensor)
                keys.append(item.identifier["sha256"])
    return _RenderReferences(tuple(tensors), tuple(keys), masks, ids)


def _run_tiled_redraw(
    cfg: WorkflowConfig,
    backend: Any,
    pipe: Any,
    session: Any,
    finishing_rgb: Tensor,
    say: Callable[[str], None],
    timings: dict[str, float],
    width: int,
    height: int,
) -> Tensor:
    """Upscale and redraw the base, with the render's own conditioning or,
    for another checkpoint or LoRA stack, an independent refine pass."""
    params = _tiled_redraw_params(cfg)
    say(progress_label(
        3,
        f"Redraw x{cfg.tiled_redraw_upscale_by} "
        f"({cfg.tiled_redraw_traversal}, seed {cfg.tiled_redraw_seed})",
    ))
    with _stage(timings, "tiled_redraw", cfg, width, height):
        upscale_model = _cached_upscale_model(
            cfg.upscale_model_name, cfg.device, cfg.model_root
        )
        upscaled = _redraw(
            cfg,
            finishing_rgb,
            session.rendered_prompt,
            upscale_model,
            params,
            width,
            height,
            base=(backend, pipe),
        )
        gc.collect()
        torch.cuda.empty_cache()
    return upscaled


def _split_alpha(image: Tensor) -> tuple[Tensor, Tensor | None]:
    """RGB view of a BHWC image plus its alpha on the CPU, if it has one."""
    if image.ndim == 4 and image.shape[-1] == 4:
        return image[..., :3].contiguous(), image[..., 3:4].detach().cpu()
    return image, None


def _reattach_alpha(final: Tensor, alpha: Tensor) -> Tensor:
    alpha = alpha.to(device=final.device, dtype=final.dtype)
    if alpha.shape[1:3] != final.shape[1:3]:
        alpha = image_ops.resize_bhwc(alpha, "lanczos", final.shape[2], final.shape[1])
    return torch.cat([final[..., :3], alpha.clamp(0.0, 1.0)], dim=-1)


def _images_to_cpu(
    final: Tensor,
    stages: dict[str, Tensor],
) -> tuple[Tensor, dict[str, Tensor]]:
    """Copy result images to the CPU once each; stages often alias one tensor."""
    cpu_images = {}
    for img in (final, *stages.values()):
        if id(img) not in cpu_images:
            cpu_images[id(img)] = img.cpu()
    return (
        cpu_images[id(final)],
        {name: cpu_images[id(img)] for name, img in stages.items()},
    )


def _image_alias_key(image: Tensor) -> tuple:
    return (image.device, image.dtype, image.data_ptr(), tuple(image.shape), image.stride())


def _save_workflow(output: _WorkflowOutput) -> None:
    cfg, result = output.config, output.result
    if not cfg.save:
        return
    # The plan's program is what sampled, whatever the request asked for,
    # and the base render's size is what it sampled at: an edit can take
    # its source photo's size.
    denoise = output.plan.render.denoise
    base = result.stages.get("base")
    width, height = image_dimensions(base)[:2] if base is not None else cfg.resolve_size()
    # Serialize filename allocation through publication, outside GPU ownership.
    with _OUTPUT_LOCK, _Timer(result.timings, "save", model=cfg.dit_model_name, width=width, height=height, batch=cfg.batch_size):
        # Each image records the seed it was rendered from (see sampling.item_seed).
        meta = [
            image_output.build_a1111_parameters(
                result.prompt, cfg.negative_prompt, denoise.steps, denoise.sampler, denoise.cfg,
                sampling.item_seed(cfg.seed, index), width, height, cfg.dit_model_name,
            )
            for index in range(result.image.shape[0])
        ]
        manifest = metadata.build_generation_manifest(
            cfg, result.prompt, width, height,
            execution_plan=output.plan,
            reference_ids=output.reference_ids,
            rendered_prompt=output.rendered_prompt,
        )
        result.paths = image_output.save_image_batch(
            result.image, cfg.output_dir, cfg.filename, cfg.subdir, cfg.extension,
            cfg.quality, cfg.time_format, metadata=meta, generation_manifest=manifest,
            image_stage="base" if cfg.draft else "final",
        )
        if cfg.save_intermediates:
            saved = {_image_alias_key(result.image)}
            for name, img in result.stages.items():
                key = _image_alias_key(img)
                if key in saved:
                    continue
                saved.add(key)
                image_output.save_image_batch(
                    img, cfg.output_dir, f"{cfg.filename}_{name}", cfg.subdir,
                    "png", cfg.quality, cfg.time_format, metadata=meta,
                    generation_manifest=manifest, image_stage=name,
                )
