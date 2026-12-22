"""Standalone Krea 2 generation and modular upscaling workflow."""

from __future__ import annotations

import gc
import io
import logging
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Literal, Optional

import torch
from torch import Tensor
from PIL import Image, ImageOps

from . import (
    accel,
    anatomy_review as anatomy,
    blend,
    color_match,
    dlss5,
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
    visual_relay,
)
from .anatomy_review import (
    DEFAULT_INSTRUCTION as ANATOMY_REVIEW_INSTRUCTION,
    AnatomyReviewRejected,
    AnatomyReviewSettings,
    AnatomyVerdict,
)
from .image_ops import image_dimensions
from .backends import RenderRequest, instantiated_backends, resolve_backend
from .backends.base import (
    ModelBackend,
    RedrawBackend,
    RedrawRequest,
    RenderInputs,
    RenderStages,
    prefetch as _prefetch,
)
from .backends.configuration import RuntimeEnvironment
from . import memory_admission
from .memory_admission import admit_render
from .planning import (
    ExecutionPlan,
    resolve_execution_plan,
)
from .profiles import (
    CONFIG_SCHEMA,
    DEFAULT_ENHANCEMENT_PRESET,
    DEFAULT_PROFILE,
    DEFAULT_PROFILE_REVISION,
    identity_edit_values,
)
from .prompting import EXPANSION_SYSTEM_PROMPT
from .components import COMPONENTS, Component
from .residency import HOST_TIER, RESIDENCY, MemoryAdmissionError, device_budget
from .seedvr2 import SeedVR2Config
from .validation import preflight

logger = logging.getLogger(__name__)

#: Prompt used when no direct prompt or batch source is given.
MAX_PROMPT_LENGTH = 32_768
DEFAULT_PROMPT = (
    "A moody cinematic portrait of a red fox in a misty pine forest at dawn, "
    "volumetric god rays, shallow depth of field, 85mm lens, rich film grain"
)
DEFAULT_EDIT_PROMPT_PREFIX = (
    "Use only the reference person's facial identity for the main female character"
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
    prompt_style: str = "off"
    prompt_prefix: str = ""
    prompt_theme: Optional[str] = None
    prompt_index: Optional[int] = None
    prompt_seed: Optional[int] = None
    theme_system_prompt: str = EXPANSION_SYSTEM_PROMPT

    # --- models ---
    model_root: str = loaders.DEFAULT_MODEL_ROOT
    # The declared default bundle (infra/models.yml) supplies every default model.
    dit_model_name: str = field(default_factory=lambda: _default_component("dit"))
    text_encoder_model_name: str = field(default_factory=lambda: _default_component("text_encoder"))
    vae_name: str = field(default_factory=lambda: _default_component("vae"))
    decode_vae_name: str | None = None
    vae_degrid: bool = True
    magic_prompt: bool = False
    loras: list[tuple[str, float]] = field(
        default_factory=lambda: [
            (
                "krea2/styles/krea2-atmospheric-photography__v1.0.0.safetensors",
                0.5,
            ),
        ]
    )
    lora_trigger_buckets: tuple[LoraTriggerBucket, ...] = ()
    upscale_model_name: str = "4x-UltraSharpV2_Lite.pth"
    blend_upscale_model_name: str = "4x-UltraSharpV2_Lite.pth"
    blend_refiner_model_name: str | None = None
    model_upscale_name: str = "4x-UltraSharpV2_Lite.pth"
    model_upscale_resolution: int = 4096
    run_model_upscale: bool = False
    run_dlss5: bool = False
    dlss5_position: str = "final"
    dlss5_intensity: float = 0.5
    dlss5_style: int = 0
    dlss5_tone: float = 1.5
    dlss5_structure: float = 1.0
    dlss5_skin: float = -1.0
    dlss5_auto_mask: bool = True
    dlss5_seed: int | Literal["generation"] = 0

    # --- visual relay ---
    visual_relay_mode: str = "off"
    visual_relay_control_name: str = (
        "krea2/krea2-depth-control-lora__21889413.safetensors"
    )
    visual_relay_depth_model_name: str = (
        "Depth-Anything-V2-Large-hf__7581137e"
    )
    visual_relay_source_prefix: str = visual_relay.DEFAULT_SOURCE_PREFIX
    visual_relay_target_prefix: str = visual_relay.DEFAULT_TARGET_PREFIX
    visual_relay_source_longest_side: int = 1024
    visual_relay_grounding_px: int = 1024
    visual_relay_grounding_system_prompt: str = (
        visual_relay.DEFAULT_GROUNDING_SYSTEM_PROMPT
    )
    visual_relay_depth_strength: float = 1.0
    visual_relay_clean_reference_boost: float = 0.5

    # --- uploaded structure control ---
    structure_control_image: str | None = None
    structure_control_type: str = "depth"
    structure_control_mode: str = "fast"
    structure_control_strength: float = 1.0

    # --- style reference ---
    style_reference_images: tuple[str, ...] = ()
    style_reference_ids: tuple[str, ...] = ()

    # --- resolution ---
    aspect_ratio: str = "1:1"
    megapixels: float = 4.0
    multiple_of: int = 32
    batch_size: int = 1
    width: Optional[int] = None
    height: Optional[int] = None

    # --- base sampling ---
    seed: int = 1099257494857840
    performance_mode: str = "standard"
    acceleration_mode: str = "standard"
    variation_mode: str = "stable"
    workflow: str = "standard"
    steps: int = 8
    cfg: float = 1.0
    sampler_name: str = "er_sde"
    scheduler: str = "simple"

    # --- conditioning enhancers ---
    seed_variance_strength: float = 0.0
    seed_variance_percent: float = 50.0
    seed_variance_distribution: str = "uniform"
    seed_variance_granularity: str = "values"
    seed_variance_mask_percent: float = 0.0
    seed_variance_mask_starts_at: str = "beginning"
    prompt_adherence_strength: float = 0.0
    prompt_adherence_text_scale: float = 1.0
    negative_guidance_strength: float = 0.0
    negative_guidance_steps: int = 5

    # --- identity edit ---
    edit_subject_image: str | None = None
    edit_scene_image: str | None = None
    edit_lora_name: str = (
        "_internal/krea2/conradlocke-identity-edit__v2.0.0.safetensors"
    )
    edit_lora_strength: float = 1.0
    edit_subject_boost: float = 1.0
    edit_scene_boost: float = 1.0
    edit_subject_boost_mask: str | None = None
    edit_grounding_px: int = 768
    edit_system_prompt: str = ""
    edit_prompt_prefix: str = DEFAULT_EDIT_PROMPT_PREFIX
    edit_source_image: str | None = None
    edit_reference_images: tuple[str, ...] = ()
    edit_mask_image: str | None = None
    edit_mode: str | None = None
    edit_strength: float = 1.0
    edit_resolution: int | None = None
    edit_use_source_size: bool = False

    # --- tiled diffusion upscale ---
    tiled_redraw_model_name: str | None = None
    tiled_redraw_loras: tuple[tuple[str, float], ...] = ()
    tiled_redraw_seed: int = 82616517812345
    tiled_redraw_steps: int = 2
    tiled_redraw_cfg: float = 1.0
    tiled_redraw_sampler_name: str = "euler"
    tiled_redraw_scheduler: str = "simple"
    tiled_redraw_denoise: float = 0.1
    tiled_redraw_upscale_by: float = 2.0
    tiled_redraw_traversal: str = "checkerboard"
    tiled_redraw_mask_blur: int = 64
    tiled_redraw_tile_padding: int = 96
    tiled_redraw_force_uniform_tiles: bool = True

    # --- anatomy review ---
    anatomy_review: bool = False
    anatomy_review_attempts: int = 3
    anatomy_review_on_reject: str = "abort"
    anatomy_review_grounding_px: int = 768
    anatomy_review_max_new_tokens: int = 128
    anatomy_review_instruction: str = ANATOMY_REVIEW_INSTRUCTION
    anatomy_review_head_match: bool = True

    # --- color match ---
    color_match_method: str = "hm-mkl-hm"
    color_match_strength: float = 0.22
    run_color_match: bool = False

    # --- SeedVR2 ---
    seedvr2: SeedVR2Config = field(default_factory=SeedVR2Config)

    # --- final blend ---
    blend_factor: float = 0.4
    blend_mode: str = "normal"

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
    run_tiled_redraw: bool = False
    run_seedvr2: bool = True
    run_blend: bool = True
    save: bool = True
    device: str = "cuda"
    dtype: torch.dtype = torch.bfloat16
    fp8_backend: str = "auto"
    int8_backend: str = "auto"

    def resolve_user_prompt(self) -> str:
        return (
            self.prompt if self.prompt is not None else DEFAULT_PROMPT
        ).strip()

    def apply_edit_prompt_prefix(self, prompt: str) -> str:
        prefix = self.edit_prompt_prefix.strip()
        if (
            not self.edit_enabled
            or not prefix
            or prompt.lstrip().casefold().startswith(prefix.casefold())
        ):
            return prompt
        separator = "" if prefix.endswith((".", "!", "?", ":", ";")) else "."
        return f"{prefix}{separator} {prompt.lstrip()}".rstrip()

    def resolve_prompt(self) -> str:
        return self.apply_edit_prompt_prefix(self.resolve_user_prompt())

    def resolve_effective_prompt(self) -> str:
        from .prompt_styles import apply_prompt_prefix

        effective = assemble_effective_prompt(
            self.resolve_user_prompt(),
            self.resolve_lora_trigger_buckets(),
        )
        if self.edit_mode != "remove_background":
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
        resolved = [
            (name, strength)
            for name, strength in self.loras
            if strength
        ]
        if self.edit_enabled and self.edit_lora_strength:
            resolved = [
                (name, strength)
                for name, strength in resolved
                if name != self.edit_lora_name
            ]
            resolved.append(
                (self.edit_lora_name, self.edit_lora_strength)
            )
        return resolved

    def resolve_lora_kinds(self) -> dict[str, str]:
        """Return manifest-owned semantic kinds for configured LoRAs."""

        return {
            name: entry.kind
            for name, entry in self.resolve_lora_catalog().items()
        }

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
            if name != self.edit_lora_name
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

    @property
    def edit_enabled(self) -> bool:
        return self.edit_subject_image is not None

    @property
    def structure_control_enabled(self) -> bool:
        return self.structure_control_image is not None

    @property
    def style_reference_enabled(self) -> bool:
        return bool(self.style_reference_images)

    def with_identity_references(
        self,
        subject: str | os.PathLike,
        scene: str | os.PathLike | None = None,
    ) -> WorkflowConfig:
        """Apply the supported Identity Edit layer to one render snapshot."""

        edit = identity_edit_values()
        return replace(
            self,
            sampler_name=edit["sampler"],
            scheduler=edit["scheduler"],
            loras=[],
            lora_trigger_buckets=(),
            edit_subject_image=os.fspath(subject),
            edit_scene_image=os.fspath(scene) if scene is not None else None,
        )

    def without_identity_references(self) -> WorkflowConfig:
        """Return the service configuration without per-job uploaded inputs."""
        return replace(
            self,
            edit_subject_image=None,
            edit_scene_image=None,
            edit_subject_boost_mask=None,
            edit_source_image=None,
            edit_reference_images=(),
            edit_mask_image=None,
            edit_mode=None,
            edit_resolution=None,
            edit_use_source_size=False,
            structure_control_image=None,
            style_reference_images=(),
            style_reference_ids=(),
        )

    def with_style_references(
        self,
        images: tuple[str | os.PathLike, ...],
        reference_ids: tuple[str, ...] = (),
    ) -> WorkflowConfig:
        """Apply the validated Ostris Style Reference policy to one render."""

        catalog = self.resolve_lora_catalog()
        compatible_names = {
            name
            for name, entry in catalog.items()
            if (
                entry.kind == "character"
                or entry.style_reference_compatible
            )
        }
        return replace(
            self,
            loras=[
                (name, strength)
                for name, strength in self.loras
                if name in compatible_names
            ],
            lora_trigger_buckets=tuple(
                bucket
                for bucket in self.lora_trigger_buckets
                if bucket.name in compatible_names
            ),
            style_reference_images=tuple(os.fspath(image) for image in images),
            style_reference_ids=reference_ids,
            performance_mode="standard",
            variation_mode="stable",
            steps=8,
            cfg=1.0,
            batch_size=1,
            visual_relay_mode="off",
            structure_control_image=None,
            edit_subject_image=None,
            edit_scene_image=None,
            edit_subject_boost_mask=None,
            seed_variance_strength=0.0,
            prompt_adherence_strength=0.0,
            prompt_adherence_text_scale=1.0,
            negative_guidance_strength=0.0,
            anatomy_review=False,
            run_tiled_redraw=False,
            run_color_match=False,
        )

    def with_structure_control(
        self,
        image: str | os.PathLike,
        control_type: str,
        mode: str,
        strength: float,
    ) -> WorkflowConfig:
        """Apply one uploaded structural reference to a render snapshot."""

        return replace(
            self,
            structure_control_image=os.fspath(image),
            structure_control_type=control_type,
            structure_control_mode=mode,
            structure_control_strength=float(strength),
        )

    def resolve_anatomy_review(self) -> AnatomyReviewSettings:
        """Resolve the review switch into validated settings."""
        return AnatomyReviewSettings(
            attempts=self.anatomy_review_attempts,
            on_reject=self.anatomy_review_on_reject,
            grounding_px=self.anatomy_review_grounding_px,
            max_new_tokens=self.anatomy_review_max_new_tokens,
            instruction=self.anatomy_review_instruction,
            head_match=self.anatomy_review_head_match,
        )

    def resolve_seedvr2(self) -> SeedVR2Config:
        model_dir = self.seedvr2.model_dir or os.path.join(
            self.model_root, "SEEDVR2"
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
    base_image: Tensor
    prompt: str
    width: int
    height: int
    paths: list[str] = field(default_factory=list)
    stages: dict[str, Tensor] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    seed: int = 0
    anatomy_verdicts: list[AnatomyVerdict] = field(default_factory=list)
    output_future: Future[None] | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class _WorkflowOutput:
    result: WorkflowResult
    config: WorkflowConfig
    plan: ExecutionPlan
    # None means no reference image was reloaded; manifests then identify
    # references from their configured paths.
    reference_ids: dict[str, dict[str, str]] | None
    edit_mask_id: dict[str, str] | None
    rendered_prompt: str


class PipelineOutOfMemoryError(RuntimeError):
    """A CUDA allocation failure annotated with the active pipeline stage."""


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
_INPUT_CACHE: OrderedDict[tuple, tuple[int | None, LoadedInput]] = OrderedDict()
_INPUT_CACHE_LOCK = threading.Lock()
_INPUT_CACHE_MAX_BYTES = 512 * 1024**2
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
    def pending_source(self) -> bytes | None:
        with self._lock:
            return next(iter(self._sources), None)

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
    components = tuple(c.key for c in getattr(runtime, "components", {}).values())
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
    from .backends.registry import get_backend, registered_descriptors

    provider = next(
        (descriptor for descriptor in registered_descriptors() if descriptor.vision_language),
        None,
    )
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


def _job_stages(cfg: WorkflowConfig, plan: ExecutionPlan) -> list[tuple[str, frozenset[str]]]:
    """``(stage, owners)`` in execution order, the render first."""
    from .backends.registry import registered_descriptors
    from .seedvr2 import OWNER as SEEDVR2_OWNER

    foundation = plan.render.foundation.backend_id
    render = {foundation}
    if cfg.visual_relay_mode != "off" or plan.render.strategy == "structure-control":
        render.add(visual_relay.DEPTH_OWNER)
    if cfg.anatomy_review:
        render.update(d.backend_id for d in registered_descriptors() if d.vision_language)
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
        stages = _job_stages(cfg, resolve_execution_plan(cfg))
    except Exception:  # an invalid queued job fails when it runs, not here
        return None
    return frozenset().union(*(owners for _stage, owners in stages))


def _begin_job(cfg: WorkflowConfig, plan: ExecutionPlan) -> None:
    state = _JOB_STAGES.get()
    if state is None:
        return
    state["stages"], state["position"] = _job_stages(cfg, plan), 0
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
    with _INPUT_CACHE_LOCK:
        _INPUT_CACHE.clear()
    from .seedvr2 import release_upscaler

    release_upscaler()
    visual_relay.release_depth_model()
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


def release_models() -> None:
    """Drop every cached model and free the VRAM they hold."""
    with _INFERENCE_COORDINATOR.acquire():
        _release_cached_models()


def expand_theme(config: WorkflowConfig, theme: str, seed: int) -> str:
    """Expand one theme using the cached Qwen model."""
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


def _tensor_version(tensor: Tensor) -> int | None:
    try:
        return tensor._version
    except RuntimeError:
        return None


def _input_snapshot(path: Path) -> tuple:
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _load_input(path: str, mode: str) -> LoadedInput:
    source = Path(path).expanduser().absolute()
    snapshot = _input_snapshot(source)
    key = (str(source), mode, snapshot)
    with _INPUT_CACHE_LOCK:
        entry = _INPUT_CACHE.get(key)
        if (
            entry is not None and entry[0] is not None
            and entry[0] == _tensor_version(entry[1].tensor)
        ):
            _INPUT_CACHE.move_to_end(key)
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
        with _INPUT_CACHE_LOCK:
            for old_key in list(_INPUT_CACHE):
                if old_key[:2] == key[:2]:
                    del _INPUT_CACHE[old_key]
            _INPUT_CACHE[key] = (_tensor_version(tensor), loaded)
            size = sum(item.tensor.nbytes for _, item in _INPUT_CACHE.values())
            while _INPUT_CACHE and (
                len(_INPUT_CACHE) > 8 or size > _INPUT_CACHE_MAX_BYTES
            ):
                _, (_, removed) = _INPUT_CACHE.popitem(last=False)
                size -= removed.tensor.nbytes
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
        say("[5/8] SeedVR2 skipped")
    if "blend" not in finish_ids or cfg.blend_factor == 0:
        say("[6/8] blend skipped")
    if "cleanup" not in finish_ids:
        say("[7/8] edge-aware final cleanup skipped")
    if "tonal-balance" not in finish_ids:
        say("[8/8] neutral tonal balance skipped")

    values = {("input", "base"): image}
    render_output = plan.render_graph.outputs.get("image")
    if render_output is not None:
        values[(f"render:{render_output.node}", render_output.port)] = image
    for gate in plan.reviews:
        values[(f"review:{gate.gate_id}", "image")] = image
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
                    **({} if cfg.seedvr2.degrid else {"degrid": False}),
                ),
            )
            stages["model_upscale"] = image
        elif node.stage_id == "seedvr2":
            say(f"[5/8] SeedVR2 -> {cfg.seedvr2.resolution}px")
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
            say(f"[6/8] model upscale + lanczos to {target_width}x{target_height}{refinement} + blend {cfg.blend_factor}")
            image = _finish_stage(
                timings, "blend", cfg, width, height, seed_out,
                lambda: blend.upscale_and_blend(
                    _cached_upscale_model(cfg.blend_upscale_model_name, cfg.device, cfg.model_root),
                    base, seed_out, cfg.blend_factor, cfg.blend_mode,
                    _cached_upscale_model(cfg.blend_refiner_model_name, cfg.device, cfg.model_root)
                    if cfg.blend_refiner_model_name else None,
                    device=cfg.device,
                    **({} if cfg.seedvr2.degrid else {"degrid": False}),
                ),
            )
            stages["blend"] = image
        elif node.stage_id == "cleanup":
            say(f"[7/8] edge-aware final cleanup @ {cfg.final_cleanup_strength:g}")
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
            say("[8/8] neutral tonal balance " f"{cfg.tonal_balance_black_percentile:g}–{cfg.tonal_balance_white_percentile:g} percentiles")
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


def _run_visual_relay_workflow(
    cfg: WorkflowConfig,
    plan: ExecutionPlan,
    say: Callable[[str], None],
    timings: dict[str, float],
    width: int,
    height: int,
) -> _WorkflowOutput:
    """Run an isolated relay DiT, then reuse the normal non-diffusion finish."""
    pipe = _isolated_pipeline(cfg, plan)
    torch.cuda.empty_cache()
    prompt = cfg.resolve_effective_prompt()
    control_path = loaders.require_model(
        "controlnet",
        cfg.visual_relay_control_name,
        cfg.model_root,
        "visual relay depth ControlNet-LoRA",
    )
    depth_path = visual_relay.validate_depth_model(
        cfg.model_root,
        cfg.visual_relay_depth_model_name,
    )
    identity_path = (
        loaders.require_model(
            "loras",
            cfg.edit_lora_name,
            cfg.model_root,
            "visual relay Identity Edit adapter",
        )
        if cfg.visual_relay_mode == "fidelity"
        else None
    )

    try:
        with _stage(timings, "visual_relay", cfg, width, height):
            relay = visual_relay.run(
                pipe,
                prompt=prompt,
                width=width,
                height=height,
                seed=cfg.seed,
                steps=cfg.steps,
                sampler=cfg.sampler_name,
                scheduler=cfg.scheduler,
                mode=cfg.visual_relay_mode,
                source_prefix=cfg.visual_relay_source_prefix,
                target_prefix=cfg.visual_relay_target_prefix,
                source_longest_side=cfg.visual_relay_source_longest_side,
                grounding_px=cfg.visual_relay_grounding_px,
                grounding_system_prompt=(
                    cfg.visual_relay_grounding_system_prompt
                ),
                depth_model=depth_path,
                control_model=control_path,
                depth_strength=cfg.visual_relay_depth_strength,
                identity_lora=identity_path,
                clean_reference_boost=(
                    cfg.visual_relay_clean_reference_boost
                ),
                progress=say,
                degrid=cfg.vae_degrid,
            )
    finally:
        pipe.release_dit()
        gc.collect()
        torch.cuda.empty_cache()

    base = relay.image
    stages = {
        "relay_source": relay.source,
        "relay_depth": relay.depth,
        "base": base,
    }
    image = _run_dlss5(
        cfg, base, stages, timings, say, width, height, position="before-upscale",
    )
    stages["tiled_redraw"] = stages["color_match"] = image
    say("[3/8] Tiled redraw skipped")
    say("[4/8] ColorMatch skipped")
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
    cpu_images: dict[int, Tensor] = {}
    for image in (final, base, *stages.values()):
        if id(image) not in cpu_images:
            cpu_images[id(image)] = image.cpu()
    final = cpu_images[id(final)]
    base = cpu_images[id(base)]
    stages = {
        name: cpu_images[id(image)]
        for name, image in stages.items()
    }
    out_width, out_height, _ = image_dimensions(final)
    return _WorkflowOutput(
        WorkflowResult(
            image=final,
            base_image=base,
            prompt=prompt,
            width=out_width,
            height=out_height,
            stages=stages,
            timings=timings,
            seed=cfg.seed,
        ),
        cfg,
        plan,
        {},
        None,
        relay.target_prompt,
    )


def _run_structure_control_workflow(
    cfg: WorkflowConfig,
    plan: ExecutionPlan,
    say: Callable[[str], None],
    timings: dict[str, float],
    width: int,
    height: int,
) -> _WorkflowOutput:
    """Generate from an uploaded image through the pinned depth adapter."""
    source = _load_input_image(cfg.structure_control_image)
    pipe = _isolated_pipeline(cfg, plan)
    torch.cuda.empty_cache()
    prompt = cfg.resolve_effective_prompt()
    control_path = loaders.require_model(
        "controlnet",
        cfg.visual_relay_control_name,
        cfg.model_root,
        "structure depth ControlNet-LoRA",
    )
    depth_path = visual_relay.validate_depth_model(
        cfg.model_root,
        cfg.visual_relay_depth_model_name,
    )
    identity_path = (
        loaders.require_model(
            "loras",
            cfg.edit_lora_name,
            cfg.model_root,
            "structure control Identity Edit adapter",
        )
        if cfg.structure_control_mode == "fidelity"
        else None
    )

    try:
        with _stage(timings, "structure_control", cfg, width, height):
            controlled = visual_relay.run_from_image(
                pipe,
                source=source.tensor,
                prompt=prompt,
                width=width,
                height=height,
                seed=cfg.seed,
                steps=cfg.steps,
                sampler=cfg.sampler_name,
                scheduler=cfg.scheduler,
                grounding_px=cfg.visual_relay_grounding_px,
                grounding_system_prompt=(
                    cfg.visual_relay_grounding_system_prompt
                ),
                depth_model=depth_path,
                control_model=control_path,
                mode=cfg.structure_control_mode,
                depth_strength=cfg.structure_control_strength,
                identity_lora=identity_path,
                clean_reference_boost=(
                    cfg.visual_relay_clean_reference_boost
                ),
                clean_reference_longest_side=(
                    cfg.visual_relay_source_longest_side
                ),
                progress=say,
                degrid=cfg.vae_degrid,
            )
    finally:
        pipe.release_dit()
        gc.collect()
        torch.cuda.empty_cache()

    base = controlled.image
    stages = {
        "control_source": controlled.source,
        "control_depth": controlled.control,
        "base": base,
    }
    image = _run_dlss5(
        cfg, base, stages, timings, say, width, height, position="before-upscale",
    )
    stages["tiled_redraw"] = stages["color_match"] = image
    say("[3/8] Tiled redraw skipped")
    say("[4/8] ColorMatch skipped")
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
    cpu_images: dict[int, Tensor] = {}
    for image in (final, base, *stages.values()):
        if id(image) not in cpu_images:
            cpu_images[id(image)] = image.cpu()
    final = cpu_images[id(final)]
    base = cpu_images[id(base)]
    stages = {
        name: cpu_images[id(image)]
        for name, image in stages.items()
    }
    out_width, out_height, _ = image_dimensions(final)
    return _WorkflowOutput(
        WorkflowResult(
            image=final,
            base_image=base,
            prompt=prompt,
            width=out_width,
            height=out_height,
            stages=stages,
            timings=timings,
            seed=cfg.seed,
        ),
        cfg,
        plan,
        {},
        None,
        prompt,
    )


def run_workflow(config: WorkflowConfig | None = None,
                 progress: Callable[[str], None] | None = None, *,
                 output_writer: OutputWriter | None = None,
                 cancel_requested: Callable[[], bool] | None = None,
                 begin_finalizing: Callable[[], bool] | None = None) -> WorkflowResult:
    """Execute one GPU workflow without racing other resident-model tasks."""
    cfg = config or WorkflowConfig()
    if cfg.edit_enabled:
        cfg = cfg.with_identity_references(
            cfg.edit_subject_image,
            cfg.edit_scene_image,
        )
    preflight(cfg)
    keep_alpha = False
    try:
        from .backends.registry import descriptor_for
        from .bundles import backend_for_model

        keep_alpha = bool(
            descriptor_for(backend_for_model(cfg.model_root, cfg.dit_model_name)).output_alpha
        )
    except Exception:
        keep_alpha = False
    def _load_ref(path: str) -> LoadedInput:
        return _load_input_image(path, keep_alpha=True) if keep_alpha else _load_input_image(path)

    inputs = (
        _load_ref(cfg.edit_source_image or cfg.edit_subject_image)
        if cfg.edit_source_image or cfg.edit_subject_image
        else None,
        _load_input_image(cfg.edit_scene_image) if cfg.edit_scene_image else None,
        _load_input_mask(cfg.edit_mask_image or cfg.edit_subject_boost_mask)
        if cfg.edit_mask_image or (cfg.edit_enabled and cfg.edit_subject_boost_mask) else None,
        tuple(
            _load_input_image(image)
            for image in cfg.style_reference_images
        ),
        tuple(
            _load_ref(image)
            for image in cfg.edit_reference_images
        ),
    )
    token = _CANCEL_REQUESTED.set(cancel_requested)
    job = _JOB_STAGES.set({"stages": [], "position": 0})
    try:
        with _INFERENCE_COORDINATOR.acquire():
            mark = COMPONENTS.mark()
            try:
                output = _run_workflow(cfg, progress, inputs=inputs)
            except (PipelineOutOfMemoryError, torch.cuda.OutOfMemoryError):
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


def _run_cross_model_redraw(
    cfg: WorkflowConfig,
    finishing_input: Tensor,
    rendered_prompt: str,
    upscale_model: Any,
    params: tiled_redraw.TiledRedrawParams,
    width: int,
    height: int,
) -> Tensor:
    from .backends.registry import descriptor_for
    from .bundles import backend_for_model

    redraw_model = cfg.tiled_redraw_model_name or cfg.dit_model_name
    refine_backend_id = backend_for_model(cfg.model_root, redraw_model)
    refine_desc = descriptor_for(refine_backend_id)
    refine_loras = [
        (name, strength) for name, strength in cfg.tiled_redraw_loras if strength
    ]
    # Validation already holds the refine settings to the refine model's
    # samplers, schedulers and CFG support.
    refine_cfg_scale = float(params.cfg)
    # The job's negative prompt, else the refine model's own default.
    refine_negative_prompt = cfg.negative_prompt or refine_desc.default_negative_prompt
    refine_cfg = replace(
        cfg,
        dit_model_name=redraw_model,
        loras=refine_loras,
        edit_source_image=None,
        edit_reference_images=(),
        edit_subject_image=None,
        edit_scene_image=None,
        edit_subject_boost_mask=None,
        edit_mask_image=None,
        edit_mode=None,
        edit_resolution=None,
        edit_use_source_size=False,
        style_reference_images=(),
        structure_control_image=None,
        visual_relay_mode="off",
        performance_mode="standard",
        variation_mode="stable",
        workflow="standard",
        anatomy_review=False,
        run_tiled_redraw=False,
        run_color_match=False,
        run_model_upscale=False,
        run_seedvr2=False,
        run_blend=False,
        run_dlss5=False,
        negative_guidance_strength=0.0,
        seed_variance_strength=0.0,
        prompt_adherence_strength=0.0,
        prompt_adherence_text_scale=1.0,
        decode_vae_name=None,
        width=max(refine_desc.resolution.multiple, (width // refine_desc.resolution.multiple) * refine_desc.resolution.multiple),
        height=max(refine_desc.resolution.multiple, (height // refine_desc.resolution.multiple) * refine_desc.resolution.multiple),
        steps=cfg.tiled_redraw_steps,
        cfg=refine_cfg_scale,
        sampler_name=params.sampler_name,
        scheduler=params.scheduler,
        negative_prompt=refine_negative_prompt,
    )
    refine_plan = resolve_execution_plan(refine_cfg)
    refine_backend = resolve_backend(refine_plan)
    if not isinstance(refine_backend, RedrawBackend):
        raise ValueError(
            f"backend {refine_backend.descriptor.backend_id!r} does not implement tiled redraw"
        )
    _advance_job("tiled-redraw")
    refine_pipe = _cached_pipeline(refine_cfg, refine_plan)
    refine_cond = refine_pipe.encode_prompt(rendered_prompt)
    refine_neg = (
        refine_pipe.encode_prompt(refine_negative_prompt)
        if refine_cfg_scale != 1.0
        else None
    )
    try:
        return refine_backend.redraw(
            refine_pipe,
            RedrawRequest(
                image=finishing_input,
                conditioning=refine_cond,
                negative=refine_neg,
                upscale_model=upscale_model,
                params=params,
                prompt=rendered_prompt,
                negative_guidance_strength=0.0,
                negative_guidance_steps=max(1, cfg.negative_guidance_steps),
                vae_degrid=cfg.vae_degrid,
                upscale_degrid=cfg.seedvr2.degrid,
            ),
        )
    finally:
        del refine_pipe, refine_cond, refine_neg


# Loaded subject, scene, and mask inputs, then optional style references and
# source-edit references.
_WorkflowInputs = (
    tuple[LoadedInput | None, LoadedInput | None, LoadedInput | None]
    | tuple[
        LoadedInput | None,
        LoadedInput | None,
        LoadedInput | None,
        tuple[LoadedInput, ...],
    ]
    | tuple[
        LoadedInput | None,
        LoadedInput | None,
        LoadedInput | None,
        tuple[LoadedInput, ...],
        tuple[LoadedInput, ...],
    ]
)


def _tiled_redraw_params(
    cfg: WorkflowConfig,
    width: int,
    height: int,
) -> tiled_redraw.TiledRedrawParams:
    """Tiled-redraw settings for a ``width`` x ``height`` input."""
    return tiled_redraw.TiledRedrawParams(
        upscale_by=cfg.tiled_redraw_upscale_by,
        seed=cfg.tiled_redraw_seed,
        steps=cfg.tiled_redraw_steps,
        cfg=cfg.tiled_redraw_cfg,
        sampler_name=cfg.tiled_redraw_sampler_name,
        scheduler=cfg.tiled_redraw_scheduler,
        denoise=cfg.tiled_redraw_denoise,
        order=cfg.tiled_redraw_traversal,
        tile_width=tiled_redraw.calculate_tile_dimension(
            width,
            cfg.tiled_redraw_upscale_by,
            cfg.tiled_redraw_tile_padding,
        ),
        tile_height=tiled_redraw.calculate_tile_dimension(
            height,
            cfg.tiled_redraw_upscale_by,
            cfg.tiled_redraw_tile_padding,
        ),
        mask_blur=cfg.tiled_redraw_mask_blur,
        tile_padding=cfg.tiled_redraw_tile_padding,
        force_uniform_tiles=cfg.tiled_redraw_force_uniform_tiles,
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
        say(f"[3/8] Cross-model refine ({cfg.tiled_redraw_model_name})")
        with _stage(timings, "tiled_redraw", cfg, width, height):
            upscale_model = _cached_upscale_model(
                cfg.upscale_model_name, cfg.device, cfg.model_root
            )
            params = _tiled_redraw_params(cfg, width, height)
            upscaled = _run_cross_model_redraw(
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
            say(f"[4/8] ColorMatch {cfg.color_match_method} @ {cfg.color_match_strength}")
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
    return _WorkflowOutput(WorkflowResult(final.cpu(), base.cpu(), prompt=rendered_prompt, width=out_w, height=out_h, stages={key: value.cpu() for key,value in stages.items()}, timings=timings, seed=cfg.seed), cfg, plan, refs.ids, refs.edit_mask_id, rendered_prompt)


def _run_workflow(config: WorkflowConfig | None = None,
                  progress: Callable[[str], None] | None = None, *,
                  inputs: _WorkflowInputs,
                  ) -> _WorkflowOutput:
    """Execute the pipeline and return the final image plus intermediates."""
    cfg = config or WorkflowConfig()
    if cfg.edit_enabled:
        cfg = cfg.with_identity_references(
            cfg.edit_subject_image,
            cfg.edit_scene_image,
        )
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
    if plan.render.strategy == "structure-control":
        return _run_structure_control_workflow(
            cfg,
            plan,
            say,
            timings,
            width,
            height,
        )
    if plan.render.strategy == "visual-relay":
        return _run_visual_relay_workflow(
            cfg,
            plan,
            say,
            timings,
            width,
            height,
        )

    backend = resolve_backend(plan)
    pipe = _cached_pipeline(cfg, plan)
    refs = _resolve_render_references(cfg, inputs)

    prompt = cfg.resolve_effective_prompt()
    say(f"prompt: {prompt[:80]}{'...' if len(prompt) > 80 else ''}")
    session = backend.prepare_render(
        pipe,
        RenderRequest(
            plan=plan,
            prompt=prompt,
            width=width,
            height=height,
            references=refs.tensors,
            reference_keys=refs.cache_keys,
            subject_mask=refs.subject_mask,
            edit_mask=refs.edit_mask,
            inputs=replace(RenderInputs.from_config(cfg), conditioning=plan.render.conditioning.protocol),
        ),
        stage=lambda name: _stage(timings, name, cfg, width, height),
        say=say,
    )
    rendered_prompt = session.rendered_prompt
    render_stages = {node.stage_id for node in plan.program_graph.nodes if node.node_id.startswith("render:")}
    def _sample_base(seed: int) -> Tensor:
        if {"sampling", "decode"} <= render_stages and isinstance(session, RenderStages) and getattr(session, "split_stages", True):
            with _stage(timings, "sampling", cfg, width, height):
                latent = session.sample_latent(seed)
            with _stage(timings, "decode", cfg, width, height):
                return session.decode(latent)
        if {"sampling", "decode"} <= render_stages and getattr(session, "split_stages", True) and not isinstance(session, RenderStages):
            raise ValueError(f"backend {backend.descriptor.backend_id!r} does not implement declared render stages")
        return session.sample(seed)

    base, seed, verdicts = _sample_reviewed_base(
        cfg, plan, pipe, _sample_base, say, timings, width, height,
    )
    cfg = replace(cfg, seed=seed)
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
        say("[3/8] Tiled redraw skipped")
        upscaled = finishing_rgb
    stages["tiled_redraw"] = upscaled

    if "color-match" in finish_ids:
        say(f"[4/8] ColorMatch {cfg.color_match_method} @ {cfg.color_match_strength}")
        with _stage(timings, "color_match", cfg, width, height):
            matched = color_match.color_match(
                finishing_rgb, upscaled, cfg.color_match_method, cfg.color_match_strength
            )
    else:
        say("[4/8] ColorMatch skipped")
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
    final, base, stages = _images_to_cpu(final, base, stages)
    out_w, out_h, _ = image_dimensions(final)
    return _WorkflowOutput(
        WorkflowResult(
            image=final, base_image=base, prompt=prompt, width=out_w, height=out_h,
            stages=stages, timings=timings, seed=seed,
            anatomy_verdicts=verdicts,
        ),
        cfg, plan, refs.ids, refs.edit_mask_id, rendered_prompt,
    )


@dataclass(frozen=True)
class _RenderReferences:
    """Reference images in the order the backend conditions on them, with
    their provenance IDs for the manifest."""

    tensors: tuple[Tensor, ...]
    cache_keys: tuple[str, ...]
    ids: dict[str, Any]
    subject_mask: Tensor | None
    edit_mask: Tensor | None
    edit_mask_id: dict[str, str] | None


def _resolve_render_references(
    cfg: WorkflowConfig,
    inputs: _WorkflowInputs,
) -> _RenderReferences:
    loaded_subject, loaded_scene, loaded_mask = inputs[:3]
    loaded_style_references = inputs[3] if len(inputs) >= 4 else ()
    loaded_edit_references = inputs[4] if len(inputs) >= 5 else ()
    if cfg.style_reference_enabled:
        loaded_references = list(loaded_style_references)
    elif cfg.edit_source_image:
        loaded_references = [
            reference
            for reference in (loaded_subject, *loaded_edit_references)
            if reference is not None
        ]
    else:
        loaded_references = [
            reference
            for reference in (loaded_scene, loaded_subject)
            if reference is not None
        ]
    references = [reference.tensor for reference in loaded_references]
    if cfg.edit_source_image:
        reference_ids = {"source": {**loaded_subject.identifier, "id": Path(cfg.edit_source_image).stem}} if loaded_subject is not None else {}
        for idx, (ref_path, ref_loaded) in enumerate(zip(cfg.edit_reference_images, loaded_edit_references), start=2):
            reference_ids[f"reference-{idx}"] = {**ref_loaded.identifier, "id": Path(ref_path).stem}
        if loaded_mask is not None:
            reference_ids["mask"] = {**loaded_mask.identifier, "id": Path(cfg.edit_mask_image).stem}
    elif cfg.style_reference_enabled:
        reference_ids = {
            f"style-reference-{index}": {
                **reference.identifier,
                **(
                    {"id": cfg.style_reference_ids[index - 1]}
                    if cfg.style_reference_ids
                    else {}
                ),
            }
            for index, reference in enumerate(
                loaded_style_references,
                start=1,
            )
        }
    else:
        reference_ids = {
            role: reference.identifier
            for role, reference in (
                ("scene", loaded_scene),
                ("subject", loaded_subject),
            )
            if reference is not None
        }
    reference_cache_keys = tuple(
        reference.identifier["sha256"] for reference in loaded_references
    )
    edit_mask_id: dict[str, str] | None = None
    subject_mask = None
    if cfg.edit_enabled and cfg.edit_subject_boost_mask:
        subject_mask = loaded_mask.tensor
        edit_mask_id = loaded_mask.identifier
    return _RenderReferences(
        tensors=tuple(references),
        cache_keys=reference_cache_keys,
        ids=reference_ids,
        subject_mask=subject_mask,
        edit_mask=(
            loaded_mask.tensor
            if cfg.edit_mask_image and loaded_mask is not None
            else None
        ),
        edit_mask_id=edit_mask_id,
    )


def _sample_reviewed_base(
    cfg: WorkflowConfig,
    plan: ExecutionPlan,
    pipe: Any,
    sample_base: Callable[[int], Tensor],
    say: Callable[[str], None],
    timings: dict[str, float],
    width: int,
    height: int,
) -> tuple[Tensor, int, list[AnatomyVerdict]]:
    """Sample the base image, resampling with retry seeds while the anatomy
    gate (when planned) flags it. Returns the kept image, its seed, and every
    verdict."""
    review = (
        cfg.resolve_anatomy_review()
        if any(gate.gate_id == "anatomy" for gate in plan.reviews)
        else None
    )
    attempts = review.attempts if review else 1
    verdicts: list[AnatomyVerdict] = []
    seed = cfg.seed

    for attempt in range(1, attempts + 1):
        # Retries reuse the prepared conditioning: only the noise seed
        # differs, so a rejected render costs one sampling pass, not a re-encode.
        seed = anatomy.retry_seed(cfg.seed, attempt - 1)
        suffix = f" (retry {attempt}/{attempts})" if attempt > 1 else ""
        say(
            f"[2/8] sampling {cfg.steps} steps @ {width}x{height} "
            f"(seed {seed}){suffix}"
        )
        with _stage(timings, "base_sample", cfg, width, height):
            base = sample_base(seed)
        if review is None:
            break

        with _stage(timings, "anatomy_review", cfg, width, height):
            verdict = anatomy.review_image(
                pipe, base, review, attempt=attempt, seed=seed
            )
        verdicts.append(verdict)
        if not verdict.flagged:
            say(f"[2/8] anatomy review passed on attempt {attempt}/{attempts}")
            break
        say(
            f"[2/8] anatomy review flagged attempt {attempt}/{attempts}: "
            f"{verdict.analysis.splitlines()[-1]}"
        )
    else:
        # Every attempt was flagged. Stopping here is the whole point of the
        # gate: the stages below cost far more than the base sample they follow.
        if review.on_reject == "abort":
            raise AnatomyReviewRejected(verdicts)
        say(f"[2/8] anatomy review kept the last of {attempts} flagged attempts")
    return base, seed, verdicts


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
    """Upscale and redraw the base in tiles, with the render's own conditioning
    or, for another checkpoint or LoRA stack, an independent refine pass."""
    bw, bh, _ = image_dimensions(finishing_rgb)
    params = _tiled_redraw_params(cfg, bw, bh)
    say(
        f"[3/8] Tiled redraw x{cfg.tiled_redraw_upscale_by} "
        f"(tiles {params.tile_width}x{params.tile_height}, {cfg.tiled_redraw_traversal}, "
        f"seed {cfg.tiled_redraw_seed})"
    )
    with _stage(timings, "tiled_redraw", cfg, width, height):
        upscale_model = _cached_upscale_model(
            cfg.upscale_model_name, cfg.device, cfg.model_root
        )
        redraw_model = cfg.tiled_redraw_model_name
        use_independent_refine = bool(
            (redraw_model and redraw_model != cfg.dit_model_name)
            or any(strength for _, strength in cfg.tiled_redraw_loras)
        )
        if use_independent_refine:
            upscaled = _run_cross_model_redraw(
                cfg,
                finishing_rgb,
                session.rendered_prompt,
                upscale_model,
                params,
                width,
                height,
            )
        else:
            if not isinstance(backend, RedrawBackend):
                raise ValueError(f"backend {backend.descriptor.backend_id!r} does not implement tiled redraw")
            upscaled = backend.redraw(
                pipe,
                RedrawRequest(
                    image=finishing_rgb,
                    conditioning=session.conditioning,
                    negative=session.negative_conditioning,
                    upscale_model=upscale_model,
                    params=params,
                    prompt=session.rendered_prompt,
                    negative_guidance_strength=cfg.negative_guidance_strength,
                    negative_guidance_steps=cfg.negative_guidance_steps,
                    vae_degrid=cfg.vae_degrid,
                    upscale_degrid=cfg.seedvr2.degrid,
                ),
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
    base: Tensor,
    stages: dict[str, Tensor],
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Copy result images to the CPU once each; stages often alias one tensor."""
    cpu_images = {}
    for img in (final, base, *stages.values()):
        if id(img) not in cpu_images:
            cpu_images[id(img)] = img.cpu()
    return (
        cpu_images[id(final)],
        cpu_images[id(base)],
        {name: cpu_images[id(img)] for name, img in stages.items()},
    )


def _image_alias_key(image: Tensor) -> tuple:
    return (image.device, image.dtype, image.data_ptr(), tuple(image.shape), image.stride())


def _save_workflow(output: _WorkflowOutput) -> None:
    cfg, result = output.config, output.result
    if not cfg.save:
        return
    width, height = cfg.resolve_size()
    # Serialize filename allocation through publication, outside GPU ownership.
    with _OUTPUT_LOCK, _Timer(result.timings, "save", model=cfg.dit_model_name, width=width, height=height, batch=cfg.batch_size):
        # Each image records the seed it was rendered from (see sampling.item_seed).
        meta = [
            image_output.build_a1111_parameters(
                result.prompt, cfg.negative_prompt, cfg.steps, cfg.sampler_name, cfg.cfg,
                sampling.item_seed(cfg.seed, index), width, height, cfg.dit_model_name,
            )
            for index in range(result.image.shape[0])
        ]
        manifest = metadata.build_generation_manifest(
            cfg, result.prompt, width, height,
            execution_plan=output.plan,
            edit_reference_ids=output.reference_ids,
            edit_mask_id=output.edit_mask_id,
            rendered_prompt=output.rendered_prompt,
            anatomy_verdicts=result.anatomy_verdicts,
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
