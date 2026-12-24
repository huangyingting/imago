"""The render loops the service runs: submitted and idle jobs, prompt
files and themes, with the idle-generation scheduler."""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from functools import cache
from pathlib import Path

from . import batch, job_requests, jobs, performance
from .cli_options import build_config_parser, parse_lora_config
from .config import config_options
from .deployment import (
    DEPLOYMENT_JOURNAL_ENV,
    DEPLOYMENT_MARKER_ENV,
    deployment_marker_phase,
    deployment_transaction_abandoned,
    deployment_transaction_active,
)
from .runtime_status import RuntimeStatus
from .idle_prompt import TemplatePromptGenerator, load_bundled_generator
from .planning import resolve_execution_plan
from .profiles import get_profile
from .residency import RESIDENCY, MemoryAdmissionError
from .state import atomic_write_text
from .validation import DeviceConfigurationError, preflight, prepare_writable_directory
from .limits import MAX_SEED, MAX_SEEDVR2_SEED
from .workflow import (
    GPU_MEMORY_ERRORS,
    RENDER_OOM_ERRORS,
    WorkflowCancelled,
    expand_theme,
    job_owners,
    run_workflow,
)
from .workflow_config import WorkflowConfig

DEFAULT_THEME_PROMPT_COUNT = 0
SERVICE_READINESS_RETRY_SECONDS = 5.0
IDLE_FAILURE_RETRY_SECONDS = 60.0
IDLE_CANCEL_RETRY_SECONDS = 300.0
IDLE_MAX_RETRY_SECONDS = 3600.0
IDLE_STATE_FILE = ".imago-idle-generation.json"
#: How long the service's own sources wait before retrying a render the GPU
#: had no memory for, e.g. while another process holds it.
GPU_BUSY_RETRY_SECONDS = 60.0

logger = logging.getLogger(__name__)


def _shutdown_requested(stop_event: threading.Event | None) -> bool:
    if stop_event is not None and stop_event.is_set():
        return True
    marker = os.environ.get(DEPLOYMENT_MARKER_ENV)
    if marker and deployment_marker_phase(Path(marker)) in {
        "drain",
        "malformed",
    }:
        return True
    journal = os.environ.get(DEPLOYMENT_JOURNAL_ENV)
    return bool(
        journal
        and deployment_transaction_abandoned(Path(journal))
    )


def await_render_readiness(
    cfg: WorkflowConfig,
    runtime: RuntimeStatus,
    stop_event: threading.Event,
    idle_output_dir: str | None = None,
) -> bool:
    last_error = None
    while not _shutdown_requested(stop_event):
        try:
            preflight(generation_config_snapshot(cfg))
            if idle_output_dir is not None:
                prepare_writable_directory(idle_output_dir, "idle-output-dir")
        except (DeviceConfigurationError, OSError, ValueError) as exc:
            message = str(exc)
            runtime.readiness_failed(exc)
            if message != last_error:
                logger.error("rendering readiness failed: %s", message)
                last_error = message
            if stop_event.wait(SERVICE_READINESS_RETRY_SECONDS):
                return False
            continue
        runtime.ready()
        return True
    return False


def wait_for_deployment_start(stop_event: threading.Event) -> None:
    marker = os.environ.get(DEPLOYMENT_MARKER_ENV)
    journal = os.environ.get(DEPLOYMENT_JOURNAL_ENV)
    if not marker and not journal:
        return
    marker_path = Path(marker) if marker else None
    journal_path = Path(journal) if journal else None
    while (
        (
            deployment_marker_phase(marker_path) == "starting"
            or deployment_transaction_active(journal_path)
        )
        and not stop_event.wait(0.1)
    ):
        if (
            journal_path is not None
            and deployment_transaction_abandoned(journal_path)
        ):
            raise OSError(
                f"deployment transaction requires recovery: {journal_path}"
            )


class IdleJobScheduler:
    """Submit one bundled wildcard job whenever every foreground lane is idle."""

    def __init__(
        self,
        prompt_seed: int,
        state_dir: str | os.PathLike,
        output_dir: str | os.PathLike = "media/idle",
    ) -> None:
        self._generator: TemplatePromptGenerator = load_bundled_generator(prompt_seed)
        self._state_path = Path(state_dir).expanduser() / IDLE_STATE_FILE
        self._output_dir = os.fspath(Path(output_dir).expanduser())
        self._last_job_id: str | None = None
        self._last_job_sequence: int | None = None
        self._terminal_job_id: str | None = None
        self._consecutive_failures = 0
        self._next_eligible_at = 0.0
        self._adopted_existing = False
        self._load_state()

    @property
    def output_dir(self) -> str:
        return self._output_dir

    def _load_state(self) -> None:
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"cannot read idle generation state {self._state_path}: {exc}"
            ) from exc
        if not isinstance(raw, dict):
            raise ValueError(
                f"invalid idle generation state in {self._state_path}"
            )
        expected = {
            "schema",
            "queue_database",
            "last_job_id",
            "last_job_sequence",
            "terminal_job_id",
            "consecutive_failures",
            "next_eligible_at",
        }
        if set(raw) != expected:
            raise ValueError(
                f"invalid idle generation state in {self._state_path}"
            )
        last_job_id = raw["last_job_id"]
        last_job_sequence = raw["last_job_sequence"]
        terminal_job_id = raw["terminal_job_id"]
        failures = raw["consecutive_failures"]
        next_eligible_at = raw["next_eligible_at"]
        if (
            raw["schema"] != 2
            or raw["queue_database"] != jobs.IDLE_JOB_QUEUE_DATABASE_NAME
            or (
                last_job_id is not None
                and (
                    not isinstance(last_job_id, str)
                    or jobs.JOB_ID_PATTERN.fullmatch(last_job_id) is None
                )
            )
            or (
                terminal_job_id is not None
                and (
                    not isinstance(terminal_job_id, str)
                    or jobs.JOB_ID_PATTERN.fullmatch(terminal_job_id) is None
                )
            )
            or (last_job_id is None) != (last_job_sequence is None)
            or (
                last_job_sequence is not None
                and (
                    isinstance(last_job_sequence, bool)
                    or not isinstance(last_job_sequence, int)
                    or last_job_sequence < 1
                )
            )
            or isinstance(failures, bool)
            or not isinstance(failures, int)
            or failures < 0
            or isinstance(next_eligible_at, bool)
            or not isinstance(next_eligible_at, (int, float))
            or not math.isfinite(next_eligible_at)
            or next_eligible_at < 0
        ):
            raise ValueError(
                f"invalid idle generation state in {self._state_path}"
            )
        self._last_job_id = last_job_id
        self._last_job_sequence = last_job_sequence
        self._terminal_job_id = terminal_job_id
        self._consecutive_failures = failures
        self._next_eligible_at = float(next_eligible_at)

    def _save_state(self) -> None:
        atomic_write_text(
            self._state_path,
            json.dumps(
                {
                    "schema": 2,
                    "queue_database": jobs.IDLE_JOB_QUEUE_DATABASE_NAME,
                    "last_job_id": self._last_job_id,
                    "last_job_sequence": self._last_job_sequence,
                    "terminal_job_id": self._terminal_job_id,
                    "consecutive_failures": self._consecutive_failures,
                    "next_eligible_at": self._next_eligible_at,
                },
                ensure_ascii=True,
                separators=(",", ":"),
            )
            + "\n",
            mode=0o600,
        )

    def adopt_existing(
        self,
        idle_queue: jobs.IdleJobQueue,
    ) -> None:
        """Reconcile persisted scheduler state with the durable idle queue."""

        if self._adopted_existing:
            return
        self._adopted_existing = True
        latest = idle_queue.latest_with_output_subdir("")
        if latest is None:
            return
        if (
            latest.state in {"queued", "running"}
            and latest.job_id != self._last_job_id
        ) or (
            self._last_job_sequence is None
            or latest.sequence > self._last_job_sequence
        ):
            self._last_job_id = latest.job_id
            self._last_job_sequence = latest.sequence
            self._save_state()

    def _last_job_finished(
        self,
        idle_queue: jobs.IdleJobQueue,
        now: float,
    ) -> bool:
        if self._last_job_id is None:
            return True
        try:
            job = idle_queue.get(self._last_job_id)
        except jobs.JobNotFoundError:
            if self._terminal_job_id != self._last_job_id:
                self._terminal_job_id = self._last_job_id
                self._next_eligible_at = now + IDLE_CANCEL_RETRY_SECONDS
                self._save_state()
                logger.info(
                    "idle generation paused for %.0fs after its queued job was cancelled",
                    IDLE_CANCEL_RETRY_SECONDS,
                )
            return now >= self._next_eligible_at
        if job.state in {"queued", "running"}:
            return False
        if self._terminal_job_id == job.job_id:
            return now >= self._next_eligible_at
        self._terminal_job_id = job.job_id
        if job.state == "failed":
            finished_at = (
                job.finished_at / 1000
                if job.finished_at is not None
                else now
            )
            self._back_off(finished_at, f"job {job.job_id} failed: {job.error or 'unknown error'}")
            return now >= self._next_eligible_at
        self._consecutive_failures = 0
        self._next_eligible_at = 0.0
        self._save_state()
        return True

    def _back_off(self, since: float, reason: str) -> None:
        """Wait longer after each consecutive failure before the next idle job."""
        self._consecutive_failures += 1
        delay = min(
            IDLE_FAILURE_RETRY_SECONDS
            * (2 ** min(self._consecutive_failures - 1, 6)),
            IDLE_MAX_RETRY_SECONDS,
        )
        self._next_eligible_at = since + delay
        self._save_state()
        logger.warning("idle generation backing off for %.0fs after %s", delay, reason)

    def submit_next(
        self,
        cfg: WorkflowConfig,
        idle_queue: jobs.IdleJobQueue,
    ) -> bool:
        """Atomically append one random prompt if the idle lane is empty."""

        now = time.time()
        self.adopt_existing(idle_queue)
        if now < self._next_eligible_at:
            return False
        if not self._last_job_finished(idle_queue, now):
            return False
        if idle_queue.has_queued():
            return False
        prompt = next(self._generator.generate(1))
        image_seed = self._generator.random.getrandbits(64)
        try:
            submitted = idle_queue.submit_if_idle(
                {
                    "prompt": prompt,
                    "params": {"seed": image_seed},
                    "output": {"subdir": ""},
                },
                generation_config_snapshot(cfg),
            )
        except job_requests.InvalidJobRequest as exc:
            # Settings that no longer make a valid job pause idle generation
            # like a failed job; they must not stop the service.
            self._back_off(now, f"its request was rejected: {exc}")
            return False
        if submitted is None:
            return False
        self._last_job_id = submitted.job_id
        self._last_job_sequence = submitted.sequence
        self._next_eligible_at = 0.0
        self._save_state()
        logger.info(
            "queued idle wildcard job %s with seed %d",
            submitted.job_id,
            image_seed,
        )
        return True


def render(
    cfg: WorkflowConfig,
    runtime: RuntimeStatus | None = None,
):
    def report(message: str) -> None:
        print(message, flush=True)
        if runtime is not None:
            runtime.progress(message)

    writer = getattr(runtime, "output_writer", None)
    current = runtime.snapshot().get("current") if runtime is not None else None
    job_id = current.get("job_id") if isinstance(current, dict) else None
    cancel_requested = (
        (lambda: runtime.cancel_requested(job_id))
        if runtime is not None and job_id
        else None
    )
    begin_finalizing = (
        (lambda: runtime.begin_finalizing(job_id))
        if runtime is not None and job_id
        else None
    )
    if runtime is not None and writer is not None:
        width, height = cfg.resolve_size()
        model = resolve_execution_plan(cfg).render.foundation.model
        runtime.set_eta(performance.PERFORMANCE.estimate(model, width, height, cfg.batch_size, draft=cfg.draft, finishing_only=bool(cfg.promote_image)))
        result = run_workflow(cfg, progress=report, output_writer=writer,
                              cancel_requested=cancel_requested,
                              begin_finalizing=begin_finalizing)
    elif cancel_requested is not None:
        result = run_workflow(cfg, progress=report, cancel_requested=cancel_requested,
                              begin_finalizing=begin_finalizing)
    else:
        result = run_workflow(cfg, progress=report)
    for path in result.paths:
        print(path)
    if not result.paths and getattr(result, "output_future", None) is None:
        print(f"{result.width}x{result.height} image produced (saving disabled)")
    return result


def _after_render(result, on_saved, on_error) -> None:
    future = getattr(result, "output_future", None)
    if future is None:
        on_saved()
        return

    def finished(completed):
        try:
            completed.result()
            for path in getattr(result, "paths", []):
                print(path, flush=True)
            on_saved()
        except BaseException as exc:
            try:
                on_error(exc)
            except BaseException:
                logger.exception("could not report output failure")

    future.add_done_callback(finished)


def _render_token(runtime) -> int | None:
    if runtime is not None and getattr(runtime, "output_writer", None) is not None:
        return runtime.current_token()
    return None


def _finish_runtime(runtime, paths, token) -> None:
    if runtime is not None:
        if token is None:
            runtime.complete(paths)
        else:
            runtime.finish_output(paths, token)


def _fail_runtime(runtime, error, token) -> None:
    if runtime is not None:
        if token is None:
            runtime.job_failed(error)
        else:
            runtime.fail_output(error, token)


def _retry_source_oom(queue, runtime, prompt, exc, token) -> None:
    """Schedule a source prompt that ran out of CUDA memory for a retry, or
    record it failed once its retries are spent; the render and its save
    report it alike."""
    retry = queue.retry_oom(prompt, str(exc))
    _fail_runtime(runtime, exc, token)
    if runtime is not None:
        update_source_status(queue, runtime)
    logger.warning(
        "source prompt %s:%d ran out of CUDA memory (%s): %s",
        prompt.file, prompt.line, "retry scheduled" if retry else "retries exhausted", exc,
    )


def _pending_source_ids(writer) -> frozenset[bytes]:
    return writer.pending_sources if writer else frozenset()


def _next_source_prompt(queue, runtime):
    writer = getattr(runtime, "output_writer", None)
    pending = _pending_source_ids(writer)
    if not pending:
        return queue.next_pending()
    prompt = queue.next_pending(exclude=pending)
    if prompt is None:
        try:
            writer.wait()
        except BaseException:
            logger.exception("previous source output could not be saved")
        remaining = _pending_source_ids(writer)
        return queue.next_pending(exclude=remaining) if remaining else queue.next_pending()
    return prompt


def _wait_for_gpu_memory(
    exc: MemoryAdmissionError,
    runtime: RuntimeStatus | None,
    stop_event: threading.Event | None,
    what: str,
) -> bool:
    """Wait out a render the GPU had no memory for: the service keeps the
    work pending and retries it after :data:`GPU_BUSY_RETRY_SECONDS`; a
    one-shot run fails. True when the service is stopping meanwhile."""
    if runtime is None or stop_event is None:
        raise exc
    runtime.job_failed(exc)
    logger.warning("%s waits %.0f s for GPU memory: %s", what, GPU_BUSY_RETRY_SECONDS, exc)
    return stop_event.wait(GPU_BUSY_RETRY_SECONDS)


def _next_job_owners(submitted_jobs: jobs.SubmittedJobQueue, base: WorkflowConfig) -> frozenset[str] | None:
    """What the next queued job will load, for residency to keep; ``None``
    when nothing is queued or the next job cannot be read (it then fails on
    its own turn, not the running job's)."""
    try:
        queued = submitted_jobs.peek_next()
        return job_owners(queued.render_config(base)) if queued is not None else None
    except Exception:
        logger.warning("cannot plan residency for the next queued job", exc_info=True)
        return None


def _render_next_submitted(
    cfg: WorkflowConfig,
    submitted_jobs: jobs.SubmittedJobQueue,
    runtime: RuntimeStatus | None = None,
    stop_event: threading.Event | None = None,
    source: str = "submitted",
    job_output_dir: str | os.PathLike | None = None,
    claim_guard: Callable[[], bool] | None = None,
    claimed_callback: Callable[[], None] | None = None,
) -> bool:
    """Render the oldest prompt from a persistent job queue, if available."""
    if _shutdown_requested(stop_event):
        return False
    with jobs.JOB_DISPATCH_LOCK:
        if claim_guard is not None and not claim_guard():
            return False
        job = submitted_jobs.claim_next()
    if job is None:
        return False
    if job.started_at is not None:
        performance.PERFORMANCE.record(
            "queue_wait", source, max(0, job.started_at - job.created_at) / 1000,
        )
    if claimed_callback is not None:
        claimed_callback()
    print(
        f"=== [{source} job {job.job_id}] {job.prompt[:70]}",
        flush=True,
    )
    if runtime is not None:
        runtime.begin(
            {
                "source": source,
                "job_id": job.job_id,
                "prompt": job.prompt[:500],
            }
        )
    token = _render_token(runtime)

    def failed(exc):
        if isinstance(exc, WorkflowCancelled):
            submitted_jobs.cancel_running(job.job_id)
            if runtime is not None:
                runtime.cancelled()
            logger.info("%s job %s cancelled at stage boundary", source, job.job_id)
            return
        submitted_jobs.fail(job.job_id, exc)
        _fail_runtime(runtime, exc, token)
        if isinstance(exc, GPU_MEMORY_ERRORS):
            logger.error("%s job %s did not get the GPU memory it needs: %s", source, job.job_id, exc)
        else:
            logger.exception("%s job %s failed", source, job.job_id)

    try:
        render_base = (
            replace(cfg, job_output_dir=os.fspath(job_output_dir))
            if job_output_dir is not None
            else cfg
        )
        render_cfg = job.render_config(render_base)
        RESIDENCY.plan_next_job(_next_job_owners(submitted_jobs, render_base))
        result = (
            render(render_cfg, runtime)
            if runtime is not None
            else render(render_cfg)
        )

        def saved():
            if not result.paths:
                raise RuntimeError(f"no output was saved for {source} job {job.job_id}")
            submitted_jobs.complete(job.job_id, result.paths, getattr(result, "timings", None))
            _finish_runtime(runtime, result.paths, token)
            logger.info("%s job %s succeeded", source, job.job_id)

        _after_render(result, saved, failed)
    except Exception as exc:
        failed(exc)
    return True


def update_idle_status(
    idle_queue: jobs.IdleJobQueue | None,
    runtime: RuntimeStatus | None,
) -> None:
    if idle_queue is not None and runtime is not None:
        runtime.set_idle_queue(**idle_queue.counts())


def _render_next_idle(
    cfg: WorkflowConfig,
    idle_queue: jobs.IdleJobQueue,
    idle_output_dir: str | os.PathLike,
    submitted_jobs: jobs.SubmittedJobQueue,
    runtime: RuntimeStatus | None = None,
    stop_event: threading.Event | None = None,
) -> bool:
    try:
        return _render_next_submitted(
            cfg,
            idle_queue,
            runtime,
            stop_event,
            source="idle",
            job_output_dir=idle_output_dir,
            claim_guard=lambda: not submitted_jobs.has_queued(),
            claimed_callback=lambda: update_idle_status(idle_queue, runtime),
        )
    finally:
        update_idle_status(idle_queue, runtime)


def _idle_step(cfg, idle_queue, idle_scheduler, submitted_jobs, runtime, stop_event) -> bool:
    """Render the next idle job, else queue the next idle prompt; True when
    either happened."""
    if _render_next_idle(cfg, idle_queue, idle_scheduler.output_dir, submitted_jobs, runtime, stop_event):
        return True
    if idle_scheduler.submit_next(cfg, idle_queue):
        update_idle_status(idle_queue, runtime)
        return True
    return False


def generation_config_snapshot(cfg: WorkflowConfig) -> WorkflowConfig:
    """Copy generation settings without racing a live defaults update."""
    lock = getattr(cfg, "_generation_defaults_lock", None)
    context = lock if lock is not None else nullcontext()
    with context:
        snapshot = replace(
            cfg,
            loras=[list(entry) for entry in cfg.loras],
        )
        revision = getattr(cfg, "_generation_recipe_revision", None)
        if revision is not None:
            snapshot._generation_recipe_revision = revision
        return snapshot


@cache
def _profile_config_destinations() -> dict[str, str]:
    return config_options(build_config_parser())


def _apply_source_profile(
    cfg: WorkflowConfig,
    prompt: batch.Prompt,
) -> WorkflowConfig:
    """Replace recipe generation values with a file-selected service profile."""
    if prompt.profile_name is None:
        return cfg
    profile = get_profile(prompt.profile_name, prompt.profile_revision)
    destinations = _profile_config_destinations()
    seedvr_destinations = {
        "seedvr2_model": "dit_model",
        "seedvr2_fp8_backend": "fp8_backend",
        "seedvr2_resolution": "resolution",
        "seedvr2_max_resolution": "max_resolution",
        "seedvr2_color_correction": "color_correction",
    }
    updates: dict[str, object] = {}
    seedvr_updates: dict[str, object] = {}
    for key, value in profile.values.items():
        destination = destinations[key]
        if destination == "loras":
            parsed = parse_lora_config(value)
            if parsed is None:
                raise RuntimeError(f"profile {profile.name!r} has no LoRA definition")
            updates["loras"], updates["lora_trigger_buckets"] = parsed
        elif destination in seedvr_destinations:
            seedvr_updates[seedvr_destinations[destination]] = value
        else:
            updates[destination] = value
    return replace(
        cfg.without_references(),
        **updates,
        pipeline_profile=profile.name,
        profile_revision=profile.revision,
        enhancement_preset=profile.enhancement_preset,
        enhancement_revision=profile.enhancement_revision,
        width=None,
        height=None,
        seedvr2=replace(cfg.seedvr2, **seedvr_updates),
    )


def _render_pending(
    cfg: WorkflowConfig,
    queue: batch.SourceQueue,
    announce_empty: bool = False,
    max_prompts: int | None = None,
    runtime: RuntimeStatus | None = None,
    stop_event: threading.Event | None = None,
) -> int:
    """Render pending prompts directly from the durable source index."""
    pending: int | None = None
    if announce_empty:
        total, done, pending = queue.counts()
        failed = queue.failure_count()
        print(
            f"{total} prompts, {done} rendered, {failed} rejected, "
            f"{pending} to go",
            flush=True,
        )
        if runtime is not None:
            queue_status = {
                "total": total,
                "completed": done,
                "pending": pending,
            }
            if failed:
                queue_status["failed"] = failed
            runtime.set_queue(
                **queue_status,
            )
    rendered = 0
    while (
        not _shutdown_requested(stop_event)
        and (prompt := _next_source_prompt(queue, runtime)) is not None
    ):
        if _shutdown_requested(stop_event):
            break
        queued_at = getattr(prompt, "queued_at", None)
        if queued_at is not None:
            performance.PERFORMANCE.record("queue_wait", "source", max(0, time.time() - queued_at))
        queue_status = (
            f"{pending - rendered} pending"
            if pending is not None
            else "source queue"
        )
        profile_status = (
            f" [{prompt.profile_reference}]"
            if prompt.profile_reference is not None
            else ""
        )
        print(
            f"=== [{queue_status}] "
            f"{prompt.file.name}:{prompt.line}{profile_status} "
            f"{prompt.text[:70]}",
            flush=True,
        )
        # Stable per-line seeds make a resumed run reproduce the same image.
        # Models and compiled graphs are cached process-wide, so everything
        # after the first image skips loading and compilation.
        offset = prompt.seed_offset
        current_cfg = _apply_source_profile(
            generation_config_snapshot(cfg),
            prompt,
        )
        render_cfg = replace(_offset_seeds(current_cfg, offset), prompt=prompt.text)
        try:
            render_cfg.resolve_effective_prompt()
        except ValueError as exc:
            queue.reject(prompt, str(exc))
            if pending is not None:
                pending -= 1
            logger.error(
                "source prompt %s:%d rejected: %s",
                prompt.file,
                prompt.line,
                exc,
            )
            if runtime is not None:
                runtime.job_failed(exc)
                update_source_status(queue, runtime)
            continue
        rendered += 1
        if runtime is not None:
            current = {
                "source": "file",
                "file": str(prompt.file),
                "line": prompt.line,
                "prompt": prompt.text[:500],
            }
            if prompt.profile_reference is not None:
                current["profile"] = prompt.profile_reference
            runtime.begin(current)
        token = _render_token(runtime)
        writer = getattr(runtime, "output_writer", None)
        try:
            result = (
                render(render_cfg, runtime)
                if runtime is not None
                else render(render_cfg)
            )
            if writer is not None and getattr(result, "output_future", None) is not None:
                writer.reserve_source(prompt.identifier)

            def saved(prompt=prompt, result=result, token=token, writer=writer):
                try:
                    if not result.paths:
                        raise RuntimeError(f"no output was saved for {prompt.file}:{prompt.line}")
                    queue.mark(prompt)
                    _finish_runtime(runtime, result.paths, token)
                    if runtime is not None:
                        runtime.decrement_pending()
                finally:
                    if writer is not None:
                        writer.release_source(prompt.identifier)

            def failed(exc, prompt=prompt, writer=writer, token=token):
                if writer is not None:
                    writer.release_source(prompt.identifier)
                if isinstance(exc, RENDER_OOM_ERRORS):
                    _retry_source_oom(queue, runtime, prompt, exc, token)
                else:
                    if runtime is not None:
                        runtime.fail(exc)
                    if stop_event is not None:
                        stop_event.set()
                    logger.exception("source prompt %s:%d could not be saved", prompt.file, prompt.line)

            _after_render(result, saved, failed)
        except MemoryAdmissionError as exc:
            # Not rendered: the prompt stays pending for the retry.
            rendered -= 1
            if _wait_for_gpu_memory(exc, runtime, stop_event, f"source prompt {prompt.file}:{prompt.line}"):
                break
            continue
        except RENDER_OOM_ERRORS as exc:
            _retry_source_oom(queue, runtime, prompt, exc, None)
            if max_prompts is not None and rendered >= max_prompts:
                break
            continue
        except BaseException as exc:
            if runtime is not None:
                runtime.fail(exc)
            raise
        if max_prompts is not None and rendered >= max_prompts:
            break
    return rendered


def run_source_queue(
    cfg: WorkflowConfig,
    source_spec: batch.SourceSpec,
    reconcile_interval: float,
    runtime: RuntimeStatus | None = None,
    submitted_jobs: jobs.SubmittedJobQueue | None = None,
    stop_event: threading.Event | None = None,
    prepared_queue: batch.SourceQueue | None = None,
    idle_scheduler: IdleJobScheduler | None = None,
    idle_queue: jobs.IdleJobQueue | None = None,
) -> int:
    """Run an event-driven source queue with periodic full reconciliation."""
    queue_context = (
        nullcontext(prepared_queue)
        if prepared_queue is not None
        else batch.SourceQueue(source_spec, cfg.state_dir)
    )
    with queue_context as queue:
        if reconcile_interval == 0:
            _reconcile_source_with_priority(
                cfg,
                queue,
                submitted_jobs,
                runtime,
                stop_event,
            )
            while not _shutdown_requested(stop_event):
                _render_pending(
                    cfg,
                    queue,
                    announce_empty=True,
                    runtime=runtime,
                    stop_event=stop_event,
                )
                delay = queue.next_retry_delay()
                if delay is None:
                    break
                if stop_event is None:
                    time.sleep(delay)
                elif stop_event.wait(delay):
                    break
            return 0

        try:
            with batch.SourceWatcher(source_spec) as watcher:
                if submitted_jobs is not None:
                    submitted_jobs.set_wake_callback(watcher.wake)
                try:
                    _reconcile_source_with_priority(
                        cfg,
                        queue,
                        submitted_jobs,
                        runtime,
                        stop_event,
                    )
                    last_reconcile = time.monotonic()
                    announce = True
                    while not _shutdown_requested(stop_event):
                        if (
                            submitted_jobs is not None
                            and _render_next_submitted(
                                cfg,
                                submitted_jobs,
                                runtime,
                                stop_event,
                            )
                        ):
                            announce = False
                            continue
                        if isinstance(runtime, RuntimeStatus) and runtime.source_paused:
                            watcher.wait(0.5)
                            continue
                        options = {"announce_empty": announce, "max_prompts": 1}
                        if runtime is not None:
                            options["runtime"] = runtime
                        if stop_event is not None:
                            options["stop_event"] = stop_event
                        rendered = _render_pending(cfg, queue, **options)
                        if _shutdown_requested(stop_event):
                            break
                        announce = False
                        if (
                            not rendered
                            and submitted_jobs is not None
                            and idle_scheduler is not None
                            and idle_queue is not None
                            and queue.next_retry_delay() is None
                        ):
                            changed_paths = watcher.wait(0)
                            if changed_paths:
                                queue.update_paths(changed_paths)
                                update_source_status(queue, runtime)
                                continue
                            if submitted_jobs.has_queued():
                                continue
                            if (
                                time.monotonic() - last_reconcile
                                >= reconcile_interval
                            ):
                                _reconcile_source_with_priority(
                                    cfg,
                                    queue,
                                    submitted_jobs,
                                    runtime,
                                    stop_event,
                                )
                                update_source_status(queue, runtime)
                                last_reconcile = time.monotonic()
                                continue
                            if _idle_step(cfg, idle_queue, idle_scheduler, submitted_jobs, runtime, stop_event):
                                continue
                        remaining = max(
                            0.1,
                            reconcile_interval
                            - (time.monotonic() - last_reconcile),
                        )
                        retry_delay = queue.next_retry_delay()
                        wait_seconds = min(remaining, retry_delay) if retry_delay is not None else remaining
                        if stop_event is not None:
                            wait_seconds = min(wait_seconds, 1.0)
                        changed_paths = watcher.wait(
                            0 if rendered else wait_seconds
                        )
                        if changed_paths:
                            queue.update_paths(changed_paths)
                            update_source_status(queue, runtime)
                        if (
                            time.monotonic() - last_reconcile
                            >= reconcile_interval
                        ):
                            _reconcile_source_with_priority(
                                cfg,
                                queue,
                                submitted_jobs,
                                runtime,
                                stop_event,
                            )
                            update_source_status(queue, runtime)
                            last_reconcile = time.monotonic()
                finally:
                    if submitted_jobs is not None:
                        submitted_jobs.set_wake_callback(None)
        except batch.SourceWatchError as exc:
            logger.warning(
                "filesystem events unavailable (%s); using %.0fs reconciliation fallback",
                exc,
                reconcile_interval,
            )
            _run_reconciliation_fallback(
                cfg,
                queue,
                reconcile_interval,
                runtime,
                submitted_jobs,
                stop_event,
                idle_scheduler,
                idle_queue,
            )


def update_source_status(
    queue: batch.SourceQueue,
    runtime: RuntimeStatus | None,
) -> None:
    if runtime is None:
        return
    total, completed, pending = queue.counts()
    queue_status = {
        "total": total,
        "completed": completed,
        "pending": pending,
    }
    failure_count = getattr(queue, "failure_count", None)
    failed = failure_count() if failure_count is not None else 0
    if failed:
        queue_status["failed"] = failed
    runtime.set_queue(**queue_status)


def _reconcile_source_with_priority(
    cfg: WorkflowConfig,
    queue: batch.SourceQueue,
    submitted_jobs: jobs.SubmittedJobQueue | None,
    runtime: RuntimeStatus | None,
    stop_event: threading.Event | None = None,
) -> None:
    while not _shutdown_requested(stop_event):
        while submitted_jobs is not None and _render_next_submitted(
            cfg,
            submitted_jobs,
            runtime,
            stop_event,
        ):
            pass
        if _shutdown_requested(stop_event):
            return
        if submitted_jobs is None:
            if stop_event is None:
                queue.reconcile()
            else:
                queue.reconcile(lambda: _shutdown_requested(stop_event))
            return
        if queue.reconcile(
            lambda: submitted_jobs.has_queued()
            or _shutdown_requested(stop_event)
        ) is not None:
            return


def _run_reconciliation_fallback(
    cfg: WorkflowConfig,
    queue: batch.SourceQueue,
    reconcile_interval: float,
    runtime: RuntimeStatus | None = None,
    submitted_jobs: jobs.SubmittedJobQueue | None = None,
    stop_event: threading.Event | None = None,
    idle_scheduler: IdleJobScheduler | None = None,
    idle_queue: jobs.IdleJobQueue | None = None,
) -> None:
    """Keep reconciliation periodic when filesystem events are unavailable."""
    _reconcile_source_with_priority(
        cfg,
        queue,
        submitted_jobs,
        runtime,
        stop_event,
    )
    last_reconcile = time.monotonic()
    announce = True
    while not _shutdown_requested(stop_event):
        if submitted_jobs is not None and _render_next_submitted(
            cfg,
            submitted_jobs,
            runtime,
            stop_event,
        ):
            announce = False
            continue
        if isinstance(runtime, RuntimeStatus) and runtime.source_paused:
            if submitted_jobs is not None:
                submitted_jobs.wait(0.5)
            else:
                time.sleep(0.5)
            continue
        options = {"announce_empty": announce, "max_prompts": 1}
        if runtime is not None:
            options["runtime"] = runtime
        if stop_event is not None:
            options["stop_event"] = stop_event
        rendered = _render_pending(cfg, queue, **options)
        if _shutdown_requested(stop_event):
            break
        announce = False
        now = time.monotonic()
        if now - last_reconcile >= reconcile_interval:
            _reconcile_source_with_priority(
                cfg,
                queue,
                submitted_jobs,
                runtime,
                stop_event,
            )
            update_source_status(queue, runtime)
            last_reconcile = time.monotonic()
        elif not rendered:
            if (
                submitted_jobs is not None
                and idle_scheduler is not None
                and idle_queue is not None
                and not submitted_jobs.has_queued()
                and queue.next_retry_delay() is None
            ):
                if _idle_step(cfg, idle_queue, idle_scheduler, submitted_jobs, runtime, stop_event):
                    continue
            delay = reconcile_interval - (now - last_reconcile)
            retry_delay = queue.next_retry_delay()
            if retry_delay is not None:
                delay = min(delay, retry_delay)
            wait_seconds = min(delay, 1.0) if stop_event is not None else delay
            if submitted_jobs is not None and submitted_jobs.wait(wait_seconds):
                continue
            if submitted_jobs is None:
                if stop_event is None:
                    time.sleep(wait_seconds)
                else:
                    stop_event.wait(wait_seconds)
            if _shutdown_requested(stop_event):
                break
            if wait_seconds < delay:
                continue
            _reconcile_source_with_priority(
                cfg,
                queue,
                submitted_jobs,
                runtime,
                stop_event,
            )
            update_source_status(queue, runtime)
            last_reconcile = time.monotonic()


def _offset_seeds(cfg: WorkflowConfig, offset: int) -> WorkflowConfig:
    """``cfg`` with its base, tiled-redraw and SeedVR2 seeds advanced by
    ``offset``, wrapping within each seed's range."""
    return replace(
        cfg,
        seed=(cfg.seed + offset) & MAX_SEED,
        tiled_redraw_seed=(cfg.tiled_redraw_seed + offset) & MAX_SEED,
        seedvr2=replace(cfg.seedvr2, seed=(cfg.seedvr2.seed + offset) & MAX_SEEDVR2_SEED),
    )


def _theme_progress(cfg: WorkflowConfig, theme: str) -> batch.ThemeProgress:
    """``theme``'s durable progress under ``cfg``'s recipe and seeds."""
    return batch.ThemeProgress(
        cfg.state_dir,
        theme,
        {"base": cfg.seed, "tiled_redraw": cfg.tiled_redraw_seed, "seedvr2": cfg.seedvr2.seed},
        cfg.theme_system_prompt,
        generation_revision=getattr(cfg, "_generation_recipe_revision", None),
    )


def render_theme(
    cfg: WorkflowConfig,
    theme: str,
    prompt_count: int,
    runtime: RuntimeStatus | None = None,
    submitted_jobs: jobs.SubmittedJobQueue | None = None,
    stop_event: threading.Event | None = None,
) -> int:
    target_count = None if prompt_count == 0 else prompt_count
    initial_cfg = generation_config_snapshot(cfg)
    progress = _theme_progress(initial_cfg, theme)
    generation_revision = getattr(initial_cfg, "_generation_recipe_revision", None)
    seeds = progress.seeds
    index = progress.next_index
    print(f"theme queue: {index} completed, target {target_count or 'unbounded'}", flush=True)
    if runtime is not None:
        runtime.set_queue(completed=index, target=target_count)
    rendered = 0
    while not _shutdown_requested(stop_event):
        current_cfg = generation_config_snapshot(cfg)
        current_revision = getattr(current_cfg, "_generation_recipe_revision", None)
        if current_revision != generation_revision:
            # The recipe changed: its seeds and progress start afresh.
            progress = _theme_progress(current_cfg, theme)
            generation_revision = current_revision
            seeds = progress.seeds
            index = progress.next_index
            if runtime is not None:
                runtime.set_queue(completed=index, target=target_count)
        if prompt_count != 0 and index >= prompt_count:
            break
        if submitted_jobs is not None and _render_next_submitted(
            cfg,
            submitted_jobs,
            runtime,
            stop_event,
        ):
            continue
        theme_cfg = replace(
            current_cfg,
            seed=seeds["base"],
            tiled_redraw_seed=seeds["tiled_redraw"],
            seedvr2=replace(current_cfg.seedvr2, seed=seeds["seedvr2"]),
        )
        prompt_seed = (theme_cfg.seed + index) & MAX_SEED
        if runtime is not None:
            runtime.begin(
                {
                    "source": "theme",
                    "theme": theme,
                    "index": index,
                    "prompt_seed": prompt_seed,
                },
                stage="expanding prompt",
            )
        print(f"=== [theme {index}] expanding prompt (seed {prompt_seed})", flush=True)
        try:
            prompt = expand_theme(theme_cfg, theme, prompt_seed)
        except MemoryAdmissionError as exc:
            if _wait_for_gpu_memory(exc, runtime, stop_event, f"theme prompt {index}"):
                break
            continue
        except BaseException as exc:
            if runtime is not None:
                runtime.fail(exc)
            raise
        if runtime is not None:
            runtime.set_prompt(prompt)
        print(f"expanded prompt: {prompt}", flush=True)
        render_cfg = replace(
            _offset_seeds(theme_cfg, index),
            prompt=prompt,
            prompt_theme=theme,
            prompt_index=index,
            prompt_seed=prompt_seed,
        )
        try:
            result = (
                render(render_cfg, runtime)
                if runtime is not None
                else render(render_cfg)
            )
            if getattr(result, "output_future", None) is not None:
                result.output_future.result()
            if not result.paths:
                raise RuntimeError(f"no output was saved for theme prompt {index}")
            progress.mark_completed(index)
        except MemoryAdmissionError as exc:
            if _wait_for_gpu_memory(exc, runtime, stop_event, f"theme prompt {index}"):
                break
            continue
        except BaseException as exc:
            if runtime is not None:
                runtime.fail(exc)
            raise
        index += 1
        rendered += 1
        if runtime is not None:
            runtime.complete(result.paths)
            runtime.set_queue(completed=index, target=target_count)
    return rendered


def run_submitted_idle(
    cfg: WorkflowConfig,
    submitted_jobs: jobs.SubmittedJobQueue,
    runtime: RuntimeStatus,
    stop_event: threading.Event | None = None,
    idle_scheduler: IdleJobScheduler | None = None,
    idle_queue: jobs.IdleJobQueue | None = None,
) -> None:
    """Keep a finite service available for future submitted prompts."""
    while not _shutdown_requested(stop_event):
        if _render_next_submitted(
            cfg,
            submitted_jobs,
            runtime,
            stop_event,
        ):
            continue
        if (
            idle_scheduler is not None
            and idle_queue is not None
            and not submitted_jobs.has_queued()
        ):
            if _idle_step(cfg, idle_queue, idle_scheduler, submitted_jobs, runtime, stop_event):
                continue
        submitted_jobs.wait(1.0 if stop_event is not None else 3600)


