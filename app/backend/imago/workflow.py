"""Standalone image generation and modular upscaling workflow."""

from __future__ import annotations

import gc
import io
import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
from . import cuda_capture
from torch import Tensor
from PIL import Image, ImageOps

from .lru import LruCache, tensor_version
from . import (
    accel,
    blend,
    color_match,
    depth_estimation,
    dlss5,
    enhancers,
    final_cleanup,
    image_description,
    image_ops,
    image_output,
    loaders,
    memory_admission,
    metadata,
    performance,
    restoration,
    sampling,
    snapback,
    tiled_redraw,
    tonal_balance,
    upscale,
)
from .image_ops import image_dimensions
from .backends.base import (
    BackendDescriptor,
    ModelBackend,
    RedrawRequest,
    RefineRuntime,
    RenderInputs,
    RenderRequest,
    progress_label,
    redraw_features_off,
)
from .backends.registry import (
    descriptor_for,
    get_backend,
    instantiated_backends,
    require_expansion_prompt,
    resolve_backend,
    vision_language_descriptor,
)
from .backends.configuration import RuntimeEnvironment
from .memory_admission import admit_render
from .stages import StageNode
from .planning import (
    ExecutionPlan,
    resolve_execution_plan,
)
from .components import COMPONENTS, Component
from .seedvr2 import OWNER as SEEDVR2_OWNER
from .residency import HOST_TIER, RESIDENCY, MemoryAdmissionError, device_budget
from .validation import preflight
from .workflow_config import (
    WorkflowConfig,
)
from .bundles import backend_for_model, required_template_bundle
from .backends.refine_tiling import redraw
from .backends.render_planning import guidance_plan

logger = logging.getLogger(__name__)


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


#: A render that ran out of GPU memory while running.
RENDER_OOM_ERRORS: tuple[type[BaseException], ...] = (PipelineOutOfMemoryError, torch.cuda.OutOfMemoryError)
#: Every way a render finds the GPU without the memory it needs: refused at
#: admission (another process may hold it), or out of memory while running.
GPU_MEMORY_ERRORS: tuple[type[BaseException], ...] = (*RENDER_OOM_ERRORS, MemoryAdmissionError)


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


#: What an out-of-memory error advises unless its stage advises otherwise.
_OOM_ADVICE = "reduce batch-size or the base resolution/megapixels"


def _oom_message(stage: str, cfg: WorkflowConfig, width: int, height: int) -> str:
    current = f"batch-size={cfg.batch_size}, base-resolution={width}x{height}"
    finisher = next((finisher for finisher in _FINISHERS.values() if finisher.name == stage), None)
    advice = finisher.oom_advice if finisher is not None else _OOM_ADVICE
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
            cuda_capture.empty_cache()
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
    plan: ExecutionPlan,
    *,
    reference_sizes: Sequence[tuple[int, int]] = (),
):
    """Return the resident runtime of the backend that executes ``plan``,
    admitted with its references at ``reference_sizes`` (see
    :func:`_admit_runtime`)."""
    backend = resolve_backend(plan)
    runtime = backend.runtime(cfg, plan)
    _admit_runtime(backend, cfg, plan, runtime, reference_sizes)
    return runtime


def _isolated_pipeline(cfg: WorkflowConfig, plan: ExecutionPlan, reference_sizes: Sequence[tuple[int, int]]):
    backend = resolve_backend(plan)
    runtime = backend.isolated_runtime(cfg, plan)
    _admit_runtime(backend, cfg, plan, runtime, reference_sizes)
    return runtime


def _admit_runtime(
    backend: ModelBackend, cfg: WorkflowConfig, plan: ExecutionPlan, runtime: Any,
    reference_sizes: Sequence[tuple[int, int]],
) -> None:
    """Admit ``runtime``'s exact components before any of them loads (runtimes
    load lazily, so creating one first costs nothing). ``reference_sizes``
    are the decoded ``(width, height)`` of the request's reference images,
    masks excepted, which size their encodings."""
    environment = RuntimeEnvironment.from_config(cfg)
    previous = RESIDENCY.status()["active_backend"]
    started = time.perf_counter()
    components = tuple(runtime.components.values())

    def admit() -> None:
        admit_render(
            RESIDENCY, backend, environment, cfg, plan, components=components, reference_sizes=reference_sizes,
        )

    try:
        admit()
    except MemoryAdmissionError as exc:
        logger.warning(
            "GPU admission requires releasing completed enhancement caches: %s", exc,
        )
        _release_finished_enhancement_models()
        dlss5.release_model()
        admit()
    if previous is not None and previous != backend.descriptor.backend_id:
        performance.PERFORMANCE.record(
            "model_switch", "backend", time.perf_counter() - started,
            previous=previous, model=backend.descriptor.backend_id,
        )


def _conditioning_pipeline(cfg: WorkflowConfig):
    """The vision-language runtime that describes images and expands themes
    without evicting the active diffusion model: the active model's runtime
    when that model is a vision-language one (its encoder is already
    resident), else the first vision-language model's current runtime or one
    for its declared bundle, which loads only the parts the work touches."""

    active = RESIDENCY.status()["active_backend"]
    if active is not None and descriptor_for(active).vision_language:
        runtime = get_backend(active).runtimes.current()
        if runtime is not None:
            return runtime
    provider = vision_language_descriptor()
    if provider is None:
        raise RuntimeError("no registered backend provides a vision-language runtime")
    backend = get_backend(provider.backend_id)
    current = backend.runtimes.current()
    if current is not None:
        return current
    model = required_template_bundle(provider.backend_id).model
    return backend.new_runtime(backend.models_for(replace(cfg.without_references(), **redraw_settings(provider, model))))


UPSCALER_OWNER = "finish:upscaler"
RESTORATION_OWNER = "finish:restoration"
FILTER_OWNER = "finish:filters"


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
    foundation = plan.render.foundation.backend_id
    auxiliary = descriptor_for(foundation).strategy_auxiliary_models.get(plan.render.strategy, ())
    render = {foundation, *(AUXILIARY_OWNERS[kind] for kind in auxiliary)}
    stages = [("render", frozenset(render))]
    for stage in plan.finish:
        finisher = _FINISHERS.get(stage.stage_id)
        owners = finisher.owners if finisher is not None else frozenset()
        if finisher is not None and finisher.diffusion:
            owners |= {stage.backend_id or foundation}
        stages.append((stage.stage_id, owners))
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
    _release_diffusion_runtimes()
    _INPUT_CACHE.clear()
    from .seedvr2 import release_upscaler

    release_upscaler()
    depth_estimation.release_depth_model()
    dlss5.release_model()
    gc.collect()
    cuda_capture.empty_cache()


def _release_finished_enhancement_models() -> None:
    """Move completed enhancement models off the GPU without evicting the base
    pipeline. DLSS is released separately by its caller."""
    for component in COMPONENTS.loaded():
        if component.owner.startswith("finish:") and component.owner != dlss5.OWNER:
            COMPONENTS.evict(component)
    gc.collect()
    cuda_capture.empty_cache()


def expand_theme(config: WorkflowConfig, theme: str, seed: int) -> str:
    """Expand one theme with the resident vision-language conditioning model."""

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
        runtime = _conditioning_pipeline(config)
        description = runtime.analyze_images(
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
        model=runtime.components["text_encoder"].assets[0].name,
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
            seed=cfg.resolve_dlss5_seed(),
            **cfg.dlss5_controls(),
        )

    # A redraw may still need the render's own runtime after an early DLSS.
    active = RESIDENCY.status()["active_backend"] if position == "before-upscale" else None
    # Out of memory beside the enhancement models, DLSS retries once without them.
    image = _finish_stage(
        timings, "dlss5", cfg, width, height, image, enhance,
        protected_owners=(active,) if active else (), on_retry=_release_finished_enhancement_models,
    )
    stages["dlss5"] = image
    return image


def _release_diffusion_runtimes() -> None:
    """Drop every resident diffusion runtime; finishing models stay cached."""
    RESIDENCY.release_all()
    for backend in instantiated_backends():
        backend.release()
    gc.collect()
    cuda_capture.empty_cache()


def _admit_finishing(
    cfg: WorkflowConfig,
    stage_id: str,
    image: Tensor,
    *,
    protected_owners: tuple[str, ...] = (),
) -> None:
    """Make room for the plan's stage ``stage_id`` on ``image`` before it
    runs: its weights unless resident, plus its measured working set (see
    ``memory_admission``). Resident components are evicted, least recently
    used first, only as far as the estimate requires."""
    _advance_job(stage_id)
    environment = RuntimeEnvironment.from_config(cfg)
    if not memory_admission.uses_cuda(environment):
        return
    finisher = _FINISHERS[stage_id]
    if finisher.admission is None:
        return
    need = finisher.admission(cfg, image)
    memory_admission.admit_finishing(RESIDENCY, memory_admission.finishing_reservation(
        finisher.name, environment, owner=need.owner, assets=need.assets,
        components=tuple(component.key for component in need.components), activation_bytes=need.activation,
        signature=need.signature, protected_owners=protected_owners,
    ))


def _finish_stage(
    timings: dict[str, float],
    stage_id: str,
    cfg: WorkflowConfig,
    width: int,
    height: int,
    image: Tensor,
    run: Callable[[], Tensor],
    *,
    protected_owners: tuple[str, ...] = (),
    on_retry: Callable[[], None] | None = None,
) -> Tensor:
    """Run the plan's post-diffusion stage ``stage_id`` after admitting its
    estimated memory (``protected_owners`` keep their models meanwhile).

    Sampling is over by now, so any resident diffusion runtime may make room.
    An estimate that still proves short makes room with ``on_retry`` (by
    default, releasing every diffusion runtime) and retries once; the
    observed peak then corrects that stage's next estimate.
    """
    name = _FINISHERS[stage_id].name
    environment = RuntimeEnvironment.from_config(cfg)
    try:
        with _stage(timings, name, cfg, width, height):
            _admit_finishing(cfg, stage_id, image, protected_owners=protected_owners)
            with memory_admission.observe_memory(RESIDENCY, environment):
                return run()
    except (PipelineOutOfMemoryError, MemoryAdmissionError):
        logger.warning("%s did not fit beside the resident models; making room and retrying", name)
    # Retried outside the handler so the failed attempt's tensors are freed.
    (on_retry or _release_diffusion_runtimes)()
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
    for stage_id, finisher in _FINISHERS.items():
        if finisher.skipped is not None and stage_id not in finish_ids:
            say(finisher.skipped)

    values = {("input", "base"): image}
    render_output = plan.render_graph.outputs.get("image")
    if render_output is not None:
        values[(f"render:{render_output.node}", render_output.port)] = image
    for node in plan.program_graph.ordered():
        if not node.node_id.startswith("finish:"):
            continue
        def value(port: str = "image", node: StageNode = node) -> Tensor:
            ref = node.inputs[port]
            return values[(ref.node, ref.port)]

        finisher = _FINISHERS.get(node.stage_id)
        if node.node_id == "finish:dlss5-final":
            image = _run_dlss5(cfg, value(), stages, timings, say, width, height, position="final")
        elif finisher is not None and finisher.run is not None:
            say(finisher.describe(cfg, value))
            image = _finish_stage(
                timings, node.stage_id, cfg, width, height, value(finisher.sized_by),
                lambda: finisher.run(cfg, value),
            )
            stages[finisher.name] = image
        values[(node.node_id, "image")] = image
    return image


#: A finishing stage's tensors by input port ("image" unless it names one).
_Inputs = Callable[..., Tensor]


@dataclass(frozen=True)
class _Admission:
    """What a finishing stage needs on the GPU before it runs: ``owner``'s
    model files (``assets``) and ``components``, plus a working set of
    ``activation`` bytes; ``signature`` names the estimate."""

    owner: str
    assets: tuple[tuple[str, Path], ...]
    components: tuple[Component, ...]
    activation: int
    signature: tuple[Any, ...]


@dataclass(frozen=True)
class _Finisher:
    """One post-diffusion stage of the plan. ``name`` keys its timing, its
    stage output and its memory admission. ``owners`` are the residency
    owners of the models it uses (``diffusion``: plus the backend that runs
    it); ``admission`` sizes what it needs on the input on ``sized_by``;
    ``oom_advice`` is what its out-of-memory error suggests; ``skipped`` is
    announced when the plan leaves it out. Stages that run elsewhere (DLSS,
    the tiled redraw) have no ``describe`` or ``run``."""

    name: str
    describe: Callable[[WorkflowConfig, _Inputs], str] | None = None
    run: Callable[[WorkflowConfig, _Inputs], Tensor] | None = None
    owners: frozenset[str] = frozenset()
    diffusion: bool = False
    admission: Callable[[WorkflowConfig, Tensor], _Admission] | None = None
    oom_advice: str = _OOM_ADVICE
    sized_by: str = "image"
    skipped: str | None = None


def _seedvr2_admission(cfg: WorkflowConfig, image: Tensor) -> _Admission:
    from .seedvr2 import upscaler_component, weight_paths

    seedvr2 = cfg.resolve_seedvr2()
    dit, vae = weight_paths(seedvr2)
    # An untiled VAE decodes the whole output: the shorter side at the
    # resolution, the longer one capped at the maximum.
    height, width = int(image.shape[1]), int(image.shape[2])
    scale = seedvr2.resolution / min(height, width)
    if seedvr2.max_resolution:
        scale = min(scale, seedvr2.max_resolution / max(height, width))
    tile_pixels = seedvr2.vae_tile ** 2 if seedvr2.vae_tile else int(height * width * scale * scale)
    activation = int(memory_admission.SEEDVR2_WORKING_BYTES * max(
        1.0, tile_pixels / memory_admission.SEEDVR2_REFERENCE_TILE_PIXELS,
    ))
    return _Admission(
        SEEDVR2_OWNER, (("dit", dit), ("vae", vae)), (upscaler_component(seedvr2),), activation,
        (seedvr2.dit_model, seedvr2.vae_model, seedvr2.vae_tile),
    )


def _dlss5_admission(cfg: WorkflowConfig, image: Tensor) -> _Admission:
    weights, _config = dlss5.require_models(cfg.model_root)
    return _Admission(
        dlss5.OWNER, (("model", Path(weights)),), (dlss5.model_component(cfg.model_root, cfg.device),),
        int(image.shape[1]) * int(image.shape[2]) * memory_admission.DLSS5_BYTES_PER_PIXEL,
        (int(image.shape[1]), int(image.shape[2])),
    )


def _upscalers_admission(cfg: WorkflowConfig, names: tuple[str, ...]) -> _Admission:
    return _Admission(
        UPSCALER_OWNER,
        tuple(("upscaler", Path(loaders.resolve_model("upscale_models", name, cfg.model_root))) for name in names),
        tuple(_upscaler_component(name, cfg.device, cfg.model_root) for name in names),
        memory_admission.UPSCALER_WORKING_BYTES, names,
    )


def _restoration_admission(cfg: WorkflowConfig, _image: Tensor) -> _Admission:
    name = restoration.required_model_name(cfg.restoration_mode)
    return _Admission(
        RESTORATION_OWNER,
        (("restorer", Path(loaders.resolve_model("restoration_models", name, cfg.model_root))),) if name else (),
        (_restorer_component(name, cfg.device, cfg.model_root),) if name else (),
        memory_admission.RESTORATION_WORKING_BYTES, (cfg.restoration_mode,),
    )


def _filter_admission(name: str) -> Callable[[WorkflowConfig, Tensor], _Admission]:
    """A model-free filter's working set, which scales with its pixels."""

    def admission(_cfg: WorkflowConfig, image: Tensor) -> _Admission:
        batch, height, width = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        return _Admission(
            FILTER_OWNER, (), (), batch * height * width * memory_admission.FILTER_BYTES_PER_PIXEL[name],
            (batch, height, width),
        )

    return admission


def _upscaling_oom_advice(name: str) -> str:
    return (
        "reduce batch-size, the base resolution/megapixels, or the upscale factor; "
        f"you can also disable the {name} stage"
    )


def _seedvr2(cfg: WorkflowConfig, value: _Inputs) -> Tensor:
    from .seedvr2 import seedvr2_upscale

    return seedvr2_upscale(value(), cfg.resolve_seedvr2())


def _describe_blend(cfg: WorkflowConfig, value: _Inputs) -> str:
    target_width, target_height, _ = image_dimensions(value("seedvr2"))
    refinement = " + 1x refinement" if cfg.blend_refiner_model_name else ""
    return progress_label(
        6, f"model upscale + lanczos to {target_width}x{target_height}{refinement} + blend {cfg.blend_factor}",
    )


def _restore(cfg: WorkflowConfig, value: _Inputs) -> Tensor:
    model_name = restoration.required_model_name(cfg.restoration_mode)
    return restoration.apply(
        value(), cfg.restoration_mode, cfg.restoration_strength,
        model=_cached_restoration_model(model_name, cfg.device, cfg.model_root)
        if model_name is not None else None, device=cfg.device,
    )


#: The plan's post-diffusion stages by stage ID: everything the workflow,
#: residency and memory admission know about each.
_FINISHERS: dict[str, _Finisher] = {
    "tiled-redraw": _Finisher(
        "tiled_redraw", owners=frozenset({UPSCALER_OWNER}), diffusion=True,
        oom_advice=_upscaling_oom_advice("tiled_redraw"),
    ),
    "dlss5": _Finisher(
        "dlss5", owners=frozenset({dlss5.OWNER}), admission=_dlss5_admission,
        oom_advice=(
            "reduce the DLSS input resolution or disable DLSS 5; "
            "DLSS5NR processes each image as one full field"
        ),
    ),
    "model-upscale": _Finisher(
        "model_upscale",
        lambda cfg, _value: f"Model upscale -> {cfg.model_upscale_resolution}px longest side",
        lambda cfg, value: upscale.upscale_to_resolution(
            _cached_upscale_model(cfg.model_upscale_name, cfg.device, cfg.model_root),
            value(), cfg.model_upscale_resolution, device=cfg.device,
        ),
        owners=frozenset({UPSCALER_OWNER}),
        admission=lambda cfg, _image: _upscalers_admission(cfg, (cfg.model_upscale_name,)),
        oom_advice=_upscaling_oom_advice("model_upscale"),
    ),
    "seedvr2": _Finisher(
        "seedvr2",
        lambda cfg, _value: progress_label(5, f"SeedVR2 -> {cfg.seedvr2.resolution}px"),
        _seedvr2, owners=frozenset({SEEDVR2_OWNER}), admission=_seedvr2_admission,
        oom_advice=(
            "reduce batch-size, seedvr2-resolution, or seedvr2-max-resolution; "
            "a smaller SeedVR2 VAE tile can also reduce peak memory"
        ),
        skipped=progress_label(5, "SeedVR2 skipped"),
    ),
    "blend": _Finisher(
        "blend", _describe_blend,
        lambda cfg, value: blend.upscale_and_blend(
            _cached_upscale_model(cfg.blend_upscale_model_name, cfg.device, cfg.model_root),
            value("base"), value("seedvr2"), cfg.blend_factor, cfg.blend_mode,
            _cached_upscale_model(cfg.blend_refiner_model_name, cfg.device, cfg.model_root)
            if cfg.blend_refiner_model_name else None,
            device=cfg.device,
        ),
        owners=frozenset({UPSCALER_OWNER}),
        admission=lambda cfg, _image: _upscalers_admission(cfg, tuple(
            name for name in (cfg.blend_upscale_model_name, cfg.blend_refiner_model_name) if name
        )),
        oom_advice=_upscaling_oom_advice("blend"),
        sized_by="seedvr2", skipped=progress_label(6, "blend skipped"),
    ),
    "cleanup": _Finisher(
        "final_cleanup",
        lambda cfg, _value: progress_label(7, f"edge-aware final cleanup @ {cfg.final_cleanup_strength:g}"),
        lambda cfg, value: final_cleanup.finish(value().to(cfg.device), cfg.final_cleanup_strength),
        admission=_filter_admission("final_cleanup"),
        skipped=progress_label(7, "edge-aware final cleanup skipped"),
    ),
    "restoration": _Finisher(
        "restoration",
        lambda cfg, _value: f"Restoration {cfg.restoration_mode} @ {cfg.restoration_strength:g}",
        _restore, owners=frozenset({RESTORATION_OWNER}), admission=_restoration_admission,
    ),
    "tonal-balance": _Finisher(
        "tonal_balance",
        lambda cfg, _value: progress_label(
            8, "neutral tonal balance "
            f"{cfg.tonal_balance_black_percentile:g}–{cfg.tonal_balance_white_percentile:g} percentiles",
        ),
        lambda cfg, value: tonal_balance.finish(
            value().to(cfg.device), cfg.tonal_balance_black_percentile,
            cfg.tonal_balance_white_percentile, cfg.tonal_balance_neutral_strength,
        ),
        admission=_filter_admission("tonal_balance"),
        skipped=progress_label(8, "neutral tonal balance skipped"),
    ),
}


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
    refs = _resolve_render_references(cfg, inputs)
    runtime = _isolated_pipeline(cfg, plan, refs.sizes)
    cuda_capture.empty_cache()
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
        # The isolated DiT serves only multi-pass renders like this one.
        runtime.evict("dit")
        gc.collect()
        cuda_capture.empty_cache()

    base = rendered.image
    stages = {**rendered.stages, "base": base}
    image = _run_dlss5(
        cfg, base, stages, timings, say, width, height, position="before-upscale",
    )
    stages["tiled_redraw"] = stages["color_match"] = image
    say(progress_label(3, "Tiled redraw skipped"))
    say(progress_label(4, "ColorMatch skipped"))
    return _finished_output(
        cfg, plan, image, None, stages, timings, say, width, height,
        prompt=prompt, rendered_prompt=rendered.rendered_prompt, reference_ids=refs.ids,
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


def refine_runtime(
    cfg: WorkflowConfig,
    descriptor: BackendDescriptor,
    model_name: str,
    settings: Mapping[str, Any],
    loras: Sequence[Any] = (),
) -> tuple[WorkflowConfig, RefineRuntime]:
    """The configuration and cached runtime of a redraw on ``model_name``:
    ``cfg`` without references, as :func:`redraw_settings` starts a redraw,
    with ``settings`` (canvas, sampling, negative prompt)."""
    refine_cfg = replace(cfg.without_references(), **{**redraw_settings(descriptor, model_name, loras), **settings})
    runtime = _cached_pipeline(refine_cfg, resolve_execution_plan(refine_cfg))
    if not isinstance(runtime, RefineRuntime):
        raise ValueError(f"backend {descriptor.backend_id!r} does not redraw")
    return refine_cfg, runtime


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

    refine_model = cfg.tiled_redraw_model_name or cfg.dit_model_name
    refine_loras = [(name, strength) for name, strength in cfg.tiled_redraw_loras if strength]
    reuse = base is not None and refine_model == cfg.dit_model_name and not refine_loras
    if reuse:
        backend, runtime = base
        descriptor = backend.descriptor
        negative_guidance = cfg.negative_guidance_strength
        negative_prompt = cfg.resolve_effective_negative_prompt(
            cfg.negative_prompt,
            cfg_scale=float(params.cfg),
            negative_guidance_strength=negative_guidance,
        )
    else:
        descriptor = descriptor_for(backend_for_model(cfg.model_root, refine_model))
        multiple = descriptor.resolution.multiple
        # The job's negative prompt, else the refine model's own default.
        negative_guidance = 0.0
        negative_prompt = cfg.resolve_effective_negative_prompt(
            cfg.negative_prompt or descriptor.default_negative_prompt,
            cfg_scale=float(params.cfg),
            negative_guidance_strength=negative_guidance,
        )
        _, runtime = refine_runtime(cfg, descriptor, refine_model, {
            "width": max(multiple, (width // multiple) * multiple),
            "height": max(multiple, (height // multiple) * multiple),
            "steps": cfg.tiled_redraw_steps,
            "cfg": float(params.cfg),
            "sampler_name": params.sampler_name,
            "scheduler": params.scheduler,
            "negative_prompt": negative_prompt,
        }, refine_loras)
    if not isinstance(runtime, RefineRuntime):
        raise ValueError(f"backend {descriptor.backend_id!r} does not implement tiled redraw")
    _advance_job("tiled-redraw")
    guidance = guidance_plan(
        float(params.cfg), cutoff=descriptor.cfg_cutoff,
        negative_strength=negative_guidance, negative_steps=max(1, cfg.negative_guidance_steps),
    )
    conditioning = runtime.encode_prompt(rendered_prompt)
    negative = runtime.encode_negative(negative_prompt) if guidance.uses_negative else None
    return redraw(
        descriptor.refine_tiling,
        runtime,
        RedrawRequest(
            image=image,
            conditioning=conditioning,
            negative=negative,
            upscale_model=upscale_model,
            params=params,
            guidance=guidance,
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


def _color_match_stage(
    cfg: WorkflowConfig,
    finish_ids: set[str],
    source: Tensor,
    redrawn: Tensor,
    timings: dict[str, float],
    say: Callable[[str], None],
    width: int,
    height: int,
) -> Tensor:
    """``redrawn`` matched to ``source``'s colors when the plan runs ColorMatch."""
    if "color-match" not in finish_ids:
        say(progress_label(4, "ColorMatch skipped"))
        return redrawn
    say(progress_label(4, f"ColorMatch {cfg.color_match_method} @ {cfg.color_match_strength}"))
    with _stage(timings, "color_match", cfg, width, height):
        return color_match.color_match(source, redrawn, cfg.color_match_method, cfg.color_match_strength)


def _finished_output(
    cfg: WorkflowConfig,
    plan: ExecutionPlan,
    image: Tensor,
    base_alpha: Tensor | None,
    stages: dict[str, Tensor],
    timings: dict[str, float],
    say: Callable[[str], None],
    width: int,
    height: int,
    *,
    prompt: str,
    rendered_prompt: str,
    reference_ids: Any,
) -> _WorkflowOutput:
    """Run the non-diffusion finish on ``image``, re-attach ``base_alpha``,
    and return the result with its stages on the CPU."""
    final = _run_nondiffusion_enhancements(cfg, plan, image, stages, timings, say, width, height)
    if base_alpha is not None:
        final = _reattach_alpha(final, base_alpha)
    final, stages = _images_to_cpu(final, stages)
    out_width, out_height, _ = image_dimensions(final)
    return _WorkflowOutput(
        WorkflowResult(
            image=final, prompt=prompt, width=out_width, height=out_height,
            stages=stages, timings=timings, seed=cfg.seed,
        ),
        cfg, plan, reference_ids, rendered_prompt,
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
    # The prompt the draft's model rendered (a Magic Prompt expansion, say),
    # as the draft recorded it; a redraw conditions on it like a render's.
    draft_prompt = (metadata.read_generation_manifest(cfg.promote_image) or {}).get("prompt", {})
    rendered_prompt = draft_prompt.get("rendered_positive") or cfg.resolve_effective_prompt()
    finishing_input = _run_dlss5(cfg, base, stages, timings, say, width, height, position="before-upscale")
    # RGB-only finishing stages run without alpha; it is re-attached at the end.
    finishing_input, base_alpha = _split_alpha(finishing_input)
    if "tiled-redraw" in finish_ids and cfg.tiled_redraw_model_name:
        upscaled = _run_tiled_redraw(cfg, finishing_input, rendered_prompt, say, timings, width, height)
        stages["tiled_redraw"] = upscaled
        matched = _color_match_stage(cfg, finish_ids, finishing_input, upscaled, timings, say, width, height)
        stages["color_match"] = matched
        finishing_input = matched
    # The draft's inputs were reloaded, so the final's manifest records the
    # same reference provenance as an unpromoted render.
    refs = _resolve_render_references(cfg, inputs)
    return _finished_output(
        cfg, plan, finishing_input, base_alpha, stages, timings, say, width, height,
        prompt=cfg.resolve_effective_prompt(), rendered_prompt=rendered_prompt, reference_ids=refs.ids,
    )


def _run_workflow(cfg: WorkflowConfig,
                  progress: Callable[[str], None] | None = None, *,
                  inputs: _WorkflowInputs,
                  ) -> _WorkflowOutput:
    """Execute the pipeline and return the final image plus intermediates."""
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
    refs = _resolve_render_references(cfg, inputs)
    pipe = _cached_pipeline(cfg, plan, reference_sizes=refs.sizes)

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
    guidance = plan.render.denoise.guidance
    if guidance.mode == "early_negative":
        say(
            f"negative-conditioning guidance: {guidance.negative_strength:g} "
            f"for the first {guidance.negative_steps} steps"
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
    if cfg.edit_mask_path and refs.tensors:
        base = snapback.masked_composite(refs.tensors[0], base, cfg.edit_mask_path)
    stages["base"] = base
    finishing_input = _run_dlss5(
        cfg, base, stages, timings, say, width, height, position="before-upscale",
    )

    # Split off alpha channel before RGB-only finishing stages (tiled redraw,
    # ColorMatch, upscalers, SeedVR2) and re-attach after resizing at the end.
    finishing_rgb, base_alpha = _split_alpha(finishing_input)

    if "tiled-redraw" in finish_ids:
        upscaled = _run_tiled_redraw(
            cfg, finishing_rgb, session.rendered_prompt, say, timings, width, height, base=(backend, pipe),
        )
    else:
        say(progress_label(3, "Tiled redraw skipped"))
        upscaled = finishing_rgb
    stages["tiled_redraw"] = upscaled

    matched = _color_match_stage(cfg, finish_ids, finishing_rgb, upscaled, timings, say, width, height)
    stages["color_match"] = matched

    # Release temporary diffusion allocations; resident weights stay cached.
    del pipe
    gc.collect()
    cuda_capture.empty_cache()

    # The redraw and ColorMatch keep the channels they are given, so an
    # image without alpha has none here either.
    return _finished_output(
        cfg, plan, matched, base_alpha, stages, timings, say, width, height,
        prompt=prompt, rendered_prompt=rendered_prompt, reference_ids=refs.ids,
    )


@dataclass(frozen=True)
class _RenderReferences:
    """Reference images in the order the reference mode declares their
    roles, its masks by role, and the provenance of each for the manifest."""

    tensors: tuple[Tensor, ...]
    cache_keys: tuple[str, ...]
    masks: dict[str, Tensor]
    ids: dict[str, dict[str, str]]

    @property
    def sizes(self) -> tuple[tuple[int, int], ...]:
        """Each reference image's ``(width, height)``, for memory admission."""
        return tuple((int(tensor.shape[2]), int(tensor.shape[1])) for tensor in self.tensors)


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
    finishing_rgb: Tensor,
    rendered_prompt: str,
    say: Callable[[str], None],
    timings: dict[str, float],
    width: int,
    height: int,
    *,
    base: tuple[Any, Any] | None = None,
) -> Tensor:
    """Upscale and redraw the base: with the render's own runtime (``base``,
    the backend and its runtime) or, for another checkpoint or LoRA stack or
    a promoted draft, an independent refine pass."""
    params = _tiled_redraw_params(cfg)
    refiner = f" with {cfg.tiled_redraw_model_name}" if cfg.tiled_redraw_model_name else ""
    say(progress_label(
        3,
        f"Redraw x{cfg.tiled_redraw_upscale_by} "
        f"({cfg.tiled_redraw_traversal}, seed {cfg.tiled_redraw_seed}){refiner}",
    ))
    with _stage(timings, "tiled_redraw", cfg, width, height):
        upscale_model = _cached_upscale_model(
            cfg.upscale_model_name, cfg.device, cfg.model_root
        )
        upscaled = _redraw(
            cfg,
            finishing_rgb,
            rendered_prompt,
            upscale_model,
            params,
            width,
            height,
            base=base,
        )
        gc.collect()
        cuda_capture.empty_cache()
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
