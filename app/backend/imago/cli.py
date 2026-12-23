"""Command-line front end for the standalone image-generation pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import signal
import sqlite3
import sys
import threading
import time
import urllib.request
from collections.abc import Callable
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from functools import cache
from logging.handlers import RotatingFileHandler
from pathlib import Path

import torch

from . import batch, job_requests, jobs, performance
from .backends.base import import_model_libraries
from .config import (
    DEFAULT_SOURCE_RECONCILE_INTERVAL,
    apply_pipeline_profile,
    config_options,
    load_config,
    prune_recipe_generation_settings,
    render_effective_config,
    write_config_template,
)
from .deployment import (
    DEPLOYMENT_JOURNAL_ENV,
    DEPLOYMENT_MARKER_ENV,
    deployment_marker_phase,
    deployment_transaction_abandoned,
    deployment_transaction_active,
)
from .http_api import HttpApiServer
from .image_catalog import ImageCatalog
from .runtime_status import RuntimeStatus
from .idle_prompt import TemplatePromptGenerator, load_bundled_generator
from .mcp_server import McpHttpServer, loopback_http_url
from .profiles import (
    DEFAULT_PROFILE,
    get_profile,
    latest_revision,
    profile_names,
    resolve_profile,
)
from .seedvr2 import FP8_BACKENDS
from .recipes import RecipeStore, InvalidRecipeRequest
from .residency import RESIDENCY, MemoryAdmissionError
from .state import atomic_write_text
from .validation import (
    DeviceConfigurationError,
    preflight,
    prepare_writable_directory,
)
from .limits import MAX_SEED, MAX_SEEDVR2_SEED
from .workflow import (
    OutputWriter,
    GPU_MEMORY_ERRORS,
    PipelineOutOfMemoryError,
    WorkflowCancelled,
    describe_image,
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
from .cli_options import (
    parse_lora_config,
    require_choice,
    resolve_seed,
    build_config_parser,
    config_from_args,
    parse_args,
)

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


def _await_render_readiness(
    cfg: WorkflowConfig,
    runtime: RuntimeStatus,
    stop_event: threading.Event,
    idle_output_dir: str | None = None,
) -> bool:
    last_error = None
    while not _shutdown_requested(stop_event):
        try:
            preflight(_generation_config_snapshot(cfg))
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


def _wait_for_deployment_start(stop_event: threading.Event) -> None:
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
            self._consecutive_failures += 1
            delay = min(
                IDLE_FAILURE_RETRY_SECONDS
                * (2 ** min(self._consecutive_failures - 1, 6)),
                IDLE_MAX_RETRY_SECONDS,
            )
            finished_at = (
                job.finished_at / 1000
                if job.finished_at is not None
                else now
            )
            self._next_eligible_at = finished_at + delay
            self._save_state()
            logger.warning(
                "idle generation backing off for %.0fs after job %s failed: %s",
                delay,
                job.job_id,
                job.error or "unknown error",
            )
            return now >= self._next_eligible_at
        self._consecutive_failures = 0
        self._next_eligible_at = 0.0
        self._save_state()
        return True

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
        submitted = idle_queue.submit_if_idle(
            {
                "prompt": prompt,
                "params": {"seed": image_seed},
                "output": {"subdir": ""},
            },
            _generation_config_snapshot(cfg),
        )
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


def _render(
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
        from .planning import resolve_execution_plan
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
        queued = submitted_jobs.peek_next()
        RESIDENCY.plan_next_job(
            job_owners(queued.render_config(render_base)) if queued is not None else None
        )
        result = (
            _render(render_cfg, runtime)
            if runtime is not None
            else _render(render_cfg)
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


def _update_idle_status(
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
            claimed_callback=lambda: _update_idle_status(idle_queue, runtime),
        )
    finally:
        _update_idle_status(idle_queue, runtime)


def _generation_config_snapshot(cfg: WorkflowConfig) -> WorkflowConfig:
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
            _generation_config_snapshot(cfg),
            prompt,
        )
        render_cfg = replace(
            current_cfg,
            prompt=prompt.text,
            seed=(current_cfg.seed + offset) & MAX_SEED,
            tiled_redraw_seed=(
                current_cfg.tiled_redraw_seed + offset
            ) & MAX_SEED,
            seedvr2=replace(
                current_cfg.seedvr2,
                seed=(current_cfg.seedvr2.seed + offset) & MAX_SEEDVR2_SEED,
            ),
        )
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
                _update_source_status(queue, runtime)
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
                _render(render_cfg, runtime)
                if runtime is not None
                else _render(render_cfg)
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
                if isinstance(exc, (PipelineOutOfMemoryError, torch.cuda.OutOfMemoryError)):
                    retry = queue.retry_oom(prompt, str(exc))
                    _fail_runtime(runtime, exc, token)
                    if runtime is not None:
                        _update_source_status(queue, runtime)
                    logger.warning("source prompt %s:%d ran out of CUDA memory (%s): %s", prompt.file, prompt.line, "retry scheduled" if retry else "retries exhausted", exc)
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
        except (PipelineOutOfMemoryError, torch.cuda.OutOfMemoryError) as exc:
            retry = queue.retry_oom(prompt, str(exc))
            if runtime is not None:
                runtime.job_failed(exc)
                _update_source_status(queue, runtime)
            logger.warning(
                "source prompt %s:%d ran out of CUDA memory (%s): %s",
                prompt.file,
                prompt.line,
                "retry scheduled" if retry else "retries exhausted",
                exc,
            )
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


def _run_source_queue(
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
                                _update_source_status(queue, runtime)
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
                                _update_source_status(queue, runtime)
                                last_reconcile = time.monotonic()
                                continue
                            if _render_next_idle(
                                cfg,
                                idle_queue,
                                idle_scheduler.output_dir,
                                submitted_jobs,
                                runtime,
                                stop_event,
                            ):
                                continue
                            if idle_scheduler.submit_next(cfg, idle_queue):
                                _update_idle_status(idle_queue, runtime)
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
                            _update_source_status(queue, runtime)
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
                            _update_source_status(queue, runtime)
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


def _update_source_status(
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
            _update_source_status(queue, runtime)
            last_reconcile = time.monotonic()
        elif not rendered:
            if (
                submitted_jobs is not None
                and idle_scheduler is not None
                and idle_queue is not None
                and not submitted_jobs.has_queued()
                and queue.next_retry_delay() is None
            ):
                if _render_next_idle(
                    cfg,
                    idle_queue,
                    idle_scheduler.output_dir,
                    submitted_jobs,
                    runtime,
                    stop_event,
                ):
                    continue
                if idle_scheduler.submit_next(cfg, idle_queue):
                    _update_idle_status(idle_queue, runtime)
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
            _update_source_status(queue, runtime)
            last_reconcile = time.monotonic()


def _render_theme(
    cfg: WorkflowConfig,
    theme: str,
    prompt_count: int,
    runtime: RuntimeStatus | None = None,
    submitted_jobs: jobs.SubmittedJobQueue | None = None,
    stop_event: threading.Event | None = None,
) -> int:
    initial_cfg = _generation_config_snapshot(cfg)
    progress = batch.ThemeProgress(
        initial_cfg.state_dir,
        theme,
        {
            "base": initial_cfg.seed,
            "tiled_redraw": initial_cfg.tiled_redraw_seed,
            "seedvr2": initial_cfg.seedvr2.seed,
        },
        initial_cfg.theme_system_prompt,
        generation_revision=getattr(
            initial_cfg,
            "_generation_recipe_revision",
            None,
        ),
    )
    generation_revision = getattr(
        initial_cfg,
        "_generation_recipe_revision",
        None,
    )
    seeds = progress.seeds
    index = progress.next_index
    target = "unbounded" if prompt_count == 0 else str(prompt_count)
    print(f"theme queue: {index} completed, target {target}", flush=True)
    if runtime is not None:
        runtime.set_queue(
            completed=index,
            target=None if prompt_count == 0 else prompt_count,
        )
    rendered = 0
    while not _shutdown_requested(stop_event):
        current_cfg = _generation_config_snapshot(cfg)
        current_revision = getattr(
            current_cfg,
            "_generation_recipe_revision",
            None,
        )
        if current_revision != generation_revision:
            progress = batch.ThemeProgress(
                current_cfg.state_dir,
                theme,
                {
                    "base": current_cfg.seed,
                    "tiled_redraw": current_cfg.tiled_redraw_seed,
                    "seedvr2": current_cfg.seedvr2.seed,
                },
                current_cfg.theme_system_prompt,
                generation_revision=current_revision,
            )
            generation_revision = current_revision
            seeds = progress.seeds
            index = progress.next_index
            if runtime is not None:
                runtime.set_queue(
                    completed=index,
                    target=None if prompt_count == 0 else prompt_count,
                )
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
            theme_cfg,
            prompt=prompt,
            prompt_theme=theme,
            prompt_index=index,
            prompt_seed=prompt_seed,
            seed=(theme_cfg.seed + index) & MAX_SEED,
            tiled_redraw_seed=(theme_cfg.tiled_redraw_seed + index) & MAX_SEED,
            seedvr2=replace(
                theme_cfg.seedvr2,
                seed=(theme_cfg.seedvr2.seed + index) & MAX_SEEDVR2_SEED,
            ),
        )
        try:
            result = (
                _render(render_cfg, runtime)
                if runtime is not None
                else _render(render_cfg)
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
            runtime.set_queue(
                completed=index,
                target=None if prompt_count == 0 else prompt_count,
            )
    return rendered


def _run_submitted_idle(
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
            if _render_next_idle(
                cfg,
                idle_queue,
                idle_scheduler.output_dir,
                submitted_jobs,
                runtime,
                stop_event,
            ):
                continue
            if idle_scheduler.submit_next(cfg, idle_queue):
                _update_idle_status(idle_queue, runtime)
                continue
        submitted_jobs.wait(1.0 if stop_event is not None else 3600)


def _configure_logging(level_name: str, verbose: bool, log_file: str | None) -> None:
    if not isinstance(level_name, str) or level_name not in {
        "DEBUG", "INFO", "WARNING", "ERROR"
    }:
        raise SystemExit("log-level must be DEBUG, INFO, WARNING, or ERROR")
    if not isinstance(verbose, bool):
        raise SystemExit("verbose must be true or false")
    if log_file is not None and (not isinstance(log_file, str) or not log_file):
        raise SystemExit("log-file must be a non-empty path")
    level = logging.DEBUG if verbose else getattr(logging, level_name)
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        path = Path(log_file).expanduser()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            handlers.append(
                RotatingFileHandler(
                    path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
                )
            )
        except OSError as exc:
            raise SystemExit(f"cannot initialize log-file {path}: {exc}") from exc
    for handler in handlers:
        handler.setFormatter(formatter)
    root = logging.getLogger()
    for handler in root.handlers:
        handler.close()
    root.handlers.clear()
    root.setLevel(level)
    for handler in handlers:
        root.addHandler(handler)
    logging.captureWarnings(True)


def _resolve_input_mode(args: argparse.Namespace) -> str:
    """Validate input-only settings and return prompt, source, or theme."""
    if args.prompt is not None:
        if not isinstance(args.prompt, str) or not args.prompt.strip():
            raise SystemExit("--prompt must be a non-empty string")
        args.prompt = args.prompt.strip()
        return "prompt"

    mode = require_choice(args.prompt_mode, {"source", "theme"}, "prompt-mode")
    if mode == "source":
        if isinstance(args.sources, str):
            args.sources = [args.sources]
        if (
            not isinstance(args.sources, (list, tuple))
            or not args.sources
            or any(not isinstance(item, str) or not item.strip() for item in args.sources)
        ):
            raise SystemExit(
                "prompt-mode is 'source', but sources is not a non-empty path array"
            )
        args.sources = [item.strip() for item in args.sources]
    else:
        value = args.theme
        if not isinstance(value, str) or not value.strip():
            raise SystemExit(
                "prompt-mode is 'theme', but theme is not a non-empty string"
            )
        args.theme = value.strip()

    if mode == "source":
        if args.reconcile_interval is None:
            args.reconcile_interval = DEFAULT_SOURCE_RECONCILE_INTERVAL
        if (
            isinstance(args.reconcile_interval, bool)
            or not isinstance(args.reconcile_interval, (int, float))
            or not math.isfinite(args.reconcile_interval)
        ):
            raise SystemExit("reconcile-interval must be a finite number of seconds")
        if args.reconcile_interval < 0:
            raise SystemExit("reconcile-interval must be zero or greater")
    else:
        if args.prompt_count is None:
            args.prompt_count = DEFAULT_THEME_PROMPT_COUNT
        if isinstance(args.prompt_count, bool) or not isinstance(args.prompt_count, int):
            raise SystemExit("prompt-count must be an integer")
        if args.prompt_count < 0:
            raise SystemExit("prompt-count must be zero or greater")
        from .backends.registry import require_expansion_prompt

        try:
            require_expansion_prompt()
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        if (
            not isinstance(args.theme_system_prompt, str)
            or not args.theme_system_prompt.strip()
        ):
            raise SystemExit("theme-system-prompt must be a non-empty string")
        args.theme_system_prompt = args.theme_system_prompt.strip()
    return mode


def _idle_prompt_seed_from_args(
    args: argparse.Namespace,
    mode: str,
) -> int | None:
    if not isinstance(args.idle_generation, bool):
        raise SystemExit("idle-generation must be true or false")
    if not args.idle_generation:
        return None
    if mode == "prompt":
        return None
    if not args.service_mode:
        raise SystemExit("idle-generation requires service-mode")
    if mode == "theme" and (
        args.prompt_count is None or args.prompt_count == 0
    ):
        raise SystemExit(
            "idle-generation with theme mode requires a positive prompt-count"
        )
    return resolve_seed(args.idle_prompt_seed, "idle-prompt-seed")


def _idle_output_dir_from_args(
    args: argparse.Namespace,
    cfg: WorkflowConfig,
) -> str:
    value = args.idle_output_dir
    if not isinstance(value, str) or not value.strip():
        raise SystemExit("media-dir/idle must be a non-empty directory")
    value = value.strip()
    if not (cfg.service_mode or args.idle_generation):
        return value
    roots = {
        "media-dir/source": Path(cfg.output_dir).expanduser().resolve(),
        "media-dir/jobs": Path(cfg.job_output_dir).expanduser().resolve(),
        "media-dir/idle": Path(value).expanduser().resolve(),
    }
    pairs = (
        ("media-dir/source", "media-dir/idle"),
        ("media-dir/jobs", "media-dir/idle"),
    )
    for first_name, second_name in pairs:
        first = roots[first_name]
        second = roots[second_name]
        if (
            first == second
            or first.is_relative_to(second)
            or second.is_relative_to(first)
        ):
            raise SystemExit(
                f"{first_name} and {second_name} must be separate, "
                "non-overlapping directories"
            )
    return value


def _idle_scheduler_from_args(
    args: argparse.Namespace,
    mode: str,
    idle_output_dir: str | None = None,
) -> IdleJobScheduler | None:
    prompt_seed = _idle_prompt_seed_from_args(args, mode)
    if prompt_seed is None:
        return None
    return IdleJobScheduler(
        prompt_seed,
        args.state_dir,
        idle_output_dir or args.idle_output_dir,
    )


def _source_spec(args: argparse.Namespace) -> batch.SourceSpec:
    try:
        return batch.SourceSpec(args.sources)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


def _reset_status(
    cfg: WorkflowConfig,
    mode: str,
    args: argparse.Namespace,
    source_spec: batch.SourceSpec | None,
) -> int:
    if mode == "source":
        if source_spec is None:
            raise RuntimeError("source mode requires a resolved source specification")
        with batch.SourceQueue(
            source_spec,
            cfg.state_dir,
        ) as queue:
            queue.reconcile()
            reset = queue.reset()
    else:
        progress = batch.ThemeProgress(
            cfg.state_dir,
            args.theme,
            {
                "base": cfg.seed,
                "tiled_redraw": cfg.tiled_redraw_seed,
                "seedvr2": cfg.seedvr2.seed,
            },
            cfg.theme_system_prompt,
        )
        reset = progress.reset_all_revisions()
    print(f"reset {reset} completed {mode} prompts")
    return 0


def _run_backup_command(args: argparse.Namespace) -> int:
    """Create or restore a backup of the config, state, and media roots."""
    from .backup import create_backup, restore_backup
    if not args.config:
        raise SystemExit("backup operations require --config FILE")
    if args.restore_backup and (
        not Path(args.config).exists()
        or getattr(args, "_restore_config_unreadable", False)
    ):
        manifest = json.loads((Path(args.restore_backup) / "manifest.json").read_text(encoding="utf-8"))
        state = manifest["state"]
        roots = manifest["roots"]
    else:
        cfg = config_from_args(args)
        state = cfg.state_dir
        roots = {"source": cfg.output_dir, "job": cfg.job_output_dir, "idle": args.idle_output_dir}
    if args.backup:
        print(json.dumps(create_backup(args.config, state, roots, args.backup), ensure_ascii=False, indent=2))
    else:
        with batch.OutputLock(state):
            print(json.dumps(restore_backup(args.restore_backup, args.config, state, roots), ensure_ascii=False, indent=2))
    return 0


def _print_profiles() -> int:
    for name in profile_names():
        profile = get_profile(name)
        default = " (default)" if name == DEFAULT_PROFILE else ""
        print(f"{name}@{profile.revision}{default}: {profile.description}")
    return 0


def _print_profile(name: str) -> int:
    try:
        profile = get_profile(name)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(
        json.dumps(
            {
                "name": profile.name,
                "revision": profile.revision,
                "description": profile.description,
                "settings": resolve_profile(
                    profile.name,
                    profile.revision,
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _run_profile_update(args: argparse.Namespace) -> int:
    """Apply or upgrade a packaged pipeline profile in the config file,
    restoring it if the merged result is invalid."""
    if not args.config:
        raise SystemExit("profile updates require --config FILE")
    profile_name = args.apply_profile
    configured_profile = None
    configured_revision = None
    if args.upgrade_profile:
        configured = load_config(
            args.config,
            config_options(build_config_parser()),
        )
        profile_name = configured.get("pipeline_profile")
        configured_profile = profile_name
        configured_revision = configured.get("profile_revision")
        if args.upgrade_profile and not profile_name:
            raise SystemExit(
                "--upgrade-profile requires a config that already selects a profile"
            )
    profile_name = profile_name or DEFAULT_PROFILE
    revision = (
        latest_revision(profile_name)
        if args.apply_profile or args.upgrade_profile
        else configured_revision
    )
    if args.upgrade_profile:
        if (
            configured_profile == profile_name
            and configured_revision == revision
        ):
            print(f"{profile_name}@{revision} is already the latest revision")
            return 0
        else:
            current = resolve_profile(
                configured_profile,
                configured_revision,
            )
            target = resolve_profile(
                profile_name,
                revision,
            )
            print(
                f"upgrading {configured_profile}@{configured_revision} "
                f"to {profile_name}@{revision}:"
            )
            for key in sorted(current.keys() | target.keys()):
                before = current.get(key)
                after = target.get(key)
                if before != after:
                    print(
                        f"  {key}: "
                        f"{json.dumps(before, ensure_ascii=False)} -> "
                        f"{json.dumps(after, ensure_ascii=False)}"
                    )
    result = apply_pipeline_profile(
        args.config,
        config_options(build_config_parser()),
        profile_name=profile_name,
        revision=revision,
        keep_overrides=(
            args.keep_pipeline_overrides
            or bool(args.upgrade_profile)
        ),
    )
    # Validate the merged value types and cross-setting invariants before
    # reporting success. Filesystem/model preflight remains a service concern.
    try:
        merged = parse_args(["--config", str(result.path)])
        config_from_args(merged)
    except (SystemExit, ValueError):
        shutil.copy2(result.backup, result.path)
        raise
    print(
        f"applied {result.profile}@{result.revision} to {result.path}"
    )
    print(f"backup: {result.backup}")
    if result.removed_pipeline_keys:
        print(
            "  replaced pipeline keys: "
            + ", ".join(result.removed_pipeline_keys)
        )
    return 0


def _install_shutdown_handlers(
    stack: ExitStack,
    stop_event: threading.Event,
) -> None:
    """The first SIGINT/SIGTERM requests a graceful stop; a second interrupts.
    The previous handlers are restored when ``stack`` closes."""
    def request_shutdown(
        _signum: int,
        _frame: object,
    ) -> None:
        if stop_event.is_set():
            raise KeyboardInterrupt
        stop_event.set()

    for shutdown_signal in (signal.SIGINT, signal.SIGTERM):
        previous = signal.signal(shutdown_signal, request_shutdown)
        stack.callback(signal.signal, shutdown_signal, previous)


def _open_startup_recipes(
    args: argparse.Namespace,
    cfg: WorkflowConfig,
    mode: str,
) -> tuple[RecipeStore, WorkflowConfig]:
    """Open the recipe store and resolve the startup configuration through
    the default recipe, pruning generation settings it now owns."""
    recipes = RecipeStore(
        cfg.state_dir,
        default_recipe_id=cfg.default_recipe_id,
        initial_config=cfg,
    )
    try:
        recipes.initialize(
            cfg,
            cfg.default_recipe_id,
            bootstrap_seed=args.seed,
        )
        cfg = recipes.resolve_default(
            cfg,
            prompt=cfg.prompt if mode == "prompt" else None,
        )
        prune_recipe_generation_settings(
            args.config,
            config_options(build_config_parser()),
            cfg.default_recipe_id,
        )
    except (InvalidRecipeRequest, OSError, ValueError) as exc:
        raise SystemExit(
            f"startup recipe unavailable: {exc}"
        ) from exc
    return recipes, cfg


def _open_service_queues(
    stack: ExitStack,
    cfg: WorkflowConfig,
    runtime: RuntimeStatus,
    idle_scheduler: IdleJobScheduler | None,
) -> tuple[jobs.SubmittedJobQueue, jobs.IdleJobQueue]:
    """Open the persistent job queues, requeueing work a previous process
    left running."""
    submitted_jobs = stack.enter_context(
        jobs.SubmittedJobQueue(cfg.state_dir)
    )
    recovered = submitted_jobs.recover_running()
    if recovered:
        logger.warning(
            "requeued %d interrupted submitted job(s)",
            recovered,
        )
    idle_queue = stack.enter_context(
        jobs.IdleJobQueue(cfg.state_dir)
    )
    recovered_idle = idle_queue.recover_running()
    if recovered_idle:
        logger.warning(
            "requeued %d interrupted idle job(s)",
            recovered_idle,
        )
    if idle_scheduler is not None:
        idle_scheduler.adopt_existing(idle_queue)
        _update_idle_status(idle_queue, runtime)
    return submitted_jobs, idle_queue


def _start_service_endpoints(
    stack: ExitStack,
    args: argparse.Namespace,
    cfg: WorkflowConfig,
    runtime: RuntimeStatus,
    submitted_jobs: jobs.SubmittedJobQueue,
    recipes: RecipeStore | None,
    idle_output_dir: str,
    stop_event: threading.Event,
) -> None:
    """Serve the HTTP API and, when enabled, the MCP endpoint."""
    stack.enter_context(
        HttpApiServer(
            cfg.api_host,
            cfg.api_port,
            ImageCatalog(
                cfg.output_dir,
                cfg.state_dir,
                cfg.job_output_dir,
                idle_output_dir,
            ),
            runtime,
            submitted_jobs,
            cfg,
            image_describer=lambda data, content_type: describe_image(
                _generation_config_snapshot(cfg),
                data,
                content_type,
            ),
            recipes=recipes,
            config_path=args.config,
            config_valid=config_options(build_config_parser()),
        )
    )
    if cfg.mcp_enabled:
        stack.enter_context(
            McpHttpServer(
                cfg.mcp_host,
                cfg.mcp_port,
                api_base_url=loopback_http_url(
                    cfg.api_host,
                    cfg.api_port,
                ),
                failure_callback=stop_event.set,
            )
        )


def _await_service_start(
    stack: ExitStack,
    cfg: WorkflowConfig,
    runtime: RuntimeStatus,
    submitted_jobs: jobs.SubmittedJobQueue,
    idle_queue: jobs.IdleJobQueue,
    idle_scheduler: IdleJobScheduler | None,
    idle_output_dir: str,
    stop_event: threading.Event,
) -> bool:
    """Wait until models can render and the deployment lets this release
    start; ``False`` when a shutdown was requested first."""
    runtime.output_writer = stack.enter_context(OutputWriter())
    journal = os.environ.get(DEPLOYMENT_JOURNAL_ENV)
    if (
        journal
        and deployment_transaction_abandoned(Path(journal))
    ):
        raise OSError(
            f"deployment transaction requires recovery: {journal}"
        )
    if not _await_render_readiness(cfg, runtime, stop_event, idle_output_dir):
        return False
    _wait_for_deployment_start(stop_event)
    if idle_scheduler is not None:
        _update_idle_status(idle_queue, runtime)
    return True


def _log_startup(cfg: WorkflowConfig) -> None:
    from .backup import storage_status
    for storage in storage_status([cfg.output_dir, cfg.job_output_dir]):
        if storage["level"] != "ok":
            logger.warning("disk space %s: %.1f GiB free on %s", storage["level"], storage["free"] / 1024**3, storage["path"])
    logger.info(
        "starting device=%s batch-size=%d model-root=%s "
        "state-dir=%s media-dir/source=%s",
        cfg.device,
        cfg.batch_size,
        cfg.model_root,
        cfg.state_dir,
        cfg.output_dir if cfg.save else "(saving disabled)",
    )


def _source_service_idle(base_url: str) -> tuple[str, bool]:
    """Return the running source service's instance ID and whether its source
    queue, submitted jobs, and current render are all idle."""
    def get(path: str) -> dict:
        with urllib.request.urlopen(base_url + path, timeout=8) as response:
            value = json.load(response)
        if not isinstance(value, dict):
            raise ValueError(f"{path} did not return an object")
        return value

    status = get("/v1/status")
    counts = get("/v1/jobs?limit=1").get("counts")
    if status.get("mode") != "source" or status.get("ready") is not True:
        raise ValueError("the source service is not ready")
    instance_id = status.get("instance_id")
    if not isinstance(instance_id, str) or not instance_id:
        raise ValueError("the service reported no instance ID")
    queue = status.get("queue")
    if not isinstance(queue, dict) or not isinstance(counts, dict):
        raise ValueError("the service reported no queue counts")
    values = (queue.get("pending"), counts.get("queued"), counts.get("running"))
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError("the service reported an invalid queue count")
    current = status.get("current") or {}
    return instance_id, not any(values) and current.get("source") not in ("file", "submitted")


def _check_source_drained(args: argparse.Namespace) -> int:
    """Report whether the running source service is drained.

    The service status and job counts are read before and after a read-only
    check of the source index, so work that arrives meanwhile is not missed."""
    if _resolve_input_mode(args) != "source":
        raise SystemExit("--check-source-drained requires prompt-mode 'source'")
    try:
        base_url = loopback_http_url(args.api_host, args.api_port)
        instance_id, empty = _source_service_idle(base_url)
        if empty:
            with batch.SourceQueue(
                _source_spec(args), args.state_dir, read_only=True
            ) as queue:
                empty = queue.drained()
        if empty:
            after, empty = _source_service_idle(base_url)
            if after != instance_id:
                raise ValueError("the service restarted during the check")
    except (OSError, ValueError, sqlite3.DatabaseError, batch.SourceQueueSchemaError) as exc:
        raise SystemExit(f"source drain check failed: {exc}") from exc
    print(json.dumps({"empty": empty, "instance_id": instance_id}))
    return 0


def _show_effective_config(args: argparse.Namespace) -> int:
    """Print the merged configuration after the checks a run would apply."""
    cfg = config_from_args(args)
    validation_args = argparse.Namespace(**vars(args))
    validation_mode = _resolve_input_mode(validation_args)
    _idle_prompt_seed_from_args(validation_args, validation_mode)
    _idle_output_dir_from_args(validation_args, cfg)
    print(render_effective_config(args, build_config_parser()), end="")
    return 0


def _check_run_mode(
    args: argparse.Namespace,
    cfg: WorkflowConfig,
    mode: str,
) -> None:
    if not args.reset_status and mode == "source" and not cfg.save:
        raise SystemExit("batch mode requires saving so completed lines can be resumed safely")
    if not args.reset_status and mode == "theme" and not cfg.save:
        raise SystemExit("theme mode requires saving so generation can resume safely")
    if (
        cfg.service_mode
        and not args.reset_status
        and mode == "source"
        and args.reconcile_interval == 0
    ):
        raise SystemExit(
            "service-mode source processing requires reconcile-interval greater than zero"
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.backup or args.restore_backup:
        return _run_backup_command(args)
    if args.list_profiles:
        return _print_profiles()
    if args.show_profile:
        return _print_profile(args.show_profile)
    if args.apply_profile or args.upgrade_profile:
        return _run_profile_update(args)
    if args.keep_pipeline_overrides:
        raise SystemExit(
            "--keep-pipeline-overrides requires a profile update"
        )
    if args.generate_config:
        if args.config:
            raise SystemExit("--config cannot be combined with --generate-config")
        path = write_config_template(args.generate_config, build_config_parser())
        print(f"wrote {path}")
        return 0
    if not args.config:
        raise SystemExit(
            "generation requires --config FILE; create one with --generate-config"
        )
    if args.show_effective_config:
        return _show_effective_config(args)
    if args.check_source_drained:
        return _check_source_drained(args)
    _configure_logging(args.log_level, args.verbose, args.log_file)
    mode = _resolve_input_mode(args)
    source_spec = _source_spec(args) if mode == "source" else None
    cfg = config_from_args(args)
    idle_output_dir = _idle_output_dir_from_args(args, cfg)
    idle_scheduler = _idle_scheduler_from_args(
        args,
        mode,
        idle_output_dir,
    )
    recipes: RecipeStore | None = None
    _check_run_mode(args, cfg, mode)
    lock = (
        batch.OutputLock(cfg.state_dir)
        if cfg.save or args.reset_status
        else nullcontext()
    )
    runtime = (
        RuntimeStatus(mode)
        if cfg.service_mode and not args.reset_status and mode != "prompt"
        else None
    )
    stop_event = threading.Event()
    try:
        with ExitStack() as stack:
            if runtime is not None:
                _install_shutdown_handlers(stack, stop_event)
            stack.enter_context(lock)
            if not args.reset_status:
                recipes, cfg = _open_startup_recipes(args, cfg, mode)
            prepared_source_queue: batch.SourceQueue | None = None
            if runtime is not None and mode == "source":
                if source_spec is None:
                    raise RuntimeError(
                        "source mode requires a resolved source specification"
                    )
                prepared_source_queue = stack.enter_context(
                    batch.SourceQueue(source_spec, cfg.state_dir)
                )
                if prepared_source_queue.reconcile(
                    lambda: stop_event.is_set()
                ) is None:
                    runtime.stopping()
                    return 130
                _update_source_status(prepared_source_queue, runtime)

            submitted_jobs: jobs.SubmittedJobQueue | None = None
            idle_queue: jobs.IdleJobQueue | None = None
            if runtime is not None:
                submitted_jobs, idle_queue = _open_service_queues(
                    stack,
                    cfg,
                    runtime,
                    idle_scheduler,
                )
                # Before the HTTP, warm-up, and render threads can race into it.
                import_model_libraries()
                _start_service_endpoints(
                    stack,
                    args,
                    cfg,
                    runtime,
                    submitted_jobs,
                    recipes,
                    idle_output_dir,
                    stop_event,
                )
                if not _await_service_start(
                    stack,
                    cfg,
                    runtime,
                    submitted_jobs,
                    idle_queue,
                    idle_scheduler,
                    idle_output_dir,
                    stop_event,
                ):
                    runtime.stopping()
                    return 130
            _log_startup(cfg)
            if args.reset_status:
                return _reset_status(cfg, mode, args, source_spec)
            if mode == "prompt":
                _render(cfg)
                return 0
            if mode == "theme":
                if runtime is None:
                    _render_theme(cfg, args.theme, args.prompt_count)
                else:
                    if submitted_jobs is None:
                        raise RuntimeError(
                            "service mode requires a submitted-job queue"
                        )
                    _render_theme(
                        cfg,
                        args.theme,
                        args.prompt_count,
                        runtime,
                        submitted_jobs,
                        stop_event,
                    )
                    _run_submitted_idle(
                        cfg,
                        submitted_jobs,
                        runtime,
                        stop_event,
                        idle_scheduler,
                        idle_queue,
                    )
                    runtime.stopping()
                return 0

            if source_spec is None:
                raise RuntimeError("source mode requires a resolved source specification")
            result = (
                _run_source_queue(
                    cfg,
                    source_spec,
                    args.reconcile_interval,
                    runtime,
                    submitted_jobs,
                    stop_event,
                    prepared_source_queue,
                    idle_scheduler,
                    idle_queue,
                )
                if runtime is not None
                else _run_source_queue(
                    cfg,
                    source_spec,
                    args.reconcile_interval,
                )
            )
            if runtime is not None:
                if submitted_jobs is None:
                    raise RuntimeError(
                        "service mode requires a submitted-job queue"
                    )
                _run_submitted_idle(
                    cfg,
                    submitted_jobs,
                    runtime,
                    stop_event,
                    idle_scheduler,
                    idle_queue,
                )
                runtime.stopping()
            return result
    except KeyboardInterrupt:
        logger.warning("interrupted; the active prompt remains pending for the next run")
        return 130
    except (PipelineOutOfMemoryError, MemoryAdmissionError) as exc:
        logger.error("%s", exc, exc_info=logger.isEnabledFor(logging.DEBUG))
        return 1
    except torch.cuda.OutOfMemoryError:
        logger.error(
            "CUDA out of memory outside a tracked stage; reduce batch-size or resolution",
            exc_info=logger.isEnabledFor(logging.DEBUG),
        )
        return 1
    except (
        batch.AlreadyRunningError,
        batch.SourceWatchError,
        batch.ThemeProgressError,
        job_requests.SubmittedJobSchemaError,
        DeviceConfigurationError,
        OSError,
        sqlite3.DatabaseError,
        ValueError,
    ) as exc:
        logger.error("%s", exc, exc_info=logger.isEnabledFor(logging.DEBUG))
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
