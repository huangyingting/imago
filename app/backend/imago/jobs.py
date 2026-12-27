"""Durable FIFO queue for prompts submitted to the local service."""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from .storage import outputs as storage_outputs
from .lru import LruCache
from .image_output import ALPHA_OUTPUT_FORMAT
from .planning import (
    PROGRAM_SCHEMA,
    resolve_execution_plan,
)
from .limits import (
    BASE_ONLY_PRESET,
    ID_RE,
    MAX_PROMPT_LENGTH,
)
from .state import open_sqlite
from .validation import (
    expected_output_size,
)
from .workflow_config import WorkflowConfig

from .job_requests import (
    InvalidJobRequest,
    JobEnhancement,
    JobParameters,
    JobReferences,
    SubmittedJobSchemaError,
    reference_mode_prompt,
    resolve_enhancement,
    restore_config,
    snapshot_config,
    job_output_subdir,
    normalize_job_output,
    validate_lora_trigger_policy,
)

logger = logging.getLogger(__name__)

SUBMITTED_JOB_QUEUE_DATABASE_NAME = (
    ".imago-submitted-job-queue.sqlite3"
)
IDLE_JOB_QUEUE_DATABASE_NAME = ".imago-idle-job-queue.sqlite3"
JOB_DISPATCH_LOCK = threading.RLock()
MAX_ERROR_CHARS = 4_000
FINISHED_JOB_STATES = frozenset({"succeeded", "failed", "cancelled"})
FINISHED_JOB_JSON_CACHE_SIZE = 512
#: Jobs whose planned program and effective settings stay cached; both
#: derive only from a job's immutable configuration snapshot.
DERIVED_JOB_JSON_CACHE_SIZE = 1_024
MAX_JOB_ATTEMPTS = 3
JOB_REQUEST_SCHEMA_VERSION = 25
JOB_REQUEST_FIELDS = frozenset(
    {
        "prompt",
        "params",
        "enhancement",
        "references",
        "output",
        "draft",
        "promote",
    }
)


#: A job's ``program`` and ``effective`` JSON by its ID, output folder and
#: configuration snapshot: restoring, validating and planning the snapshot
#: costs far more than serializing the rest of a job.
_DERIVED_JSON: LruCache[tuple[str, str, str], dict[str, Any]] = LruCache(DERIVED_JOB_JSON_CACHE_SIZE)


class JobNotFoundError(LookupError):
    """Raised when a submitted job ID does not exist."""


class JobNotCancellableError(RuntimeError):
    """Raised when a submitted job has left the queue and cannot be cancelled."""


@dataclass(frozen=True)
class SubmittedJob:
    """Immutable snapshot of one submitted prompt and its execution state."""

    job_id: str
    sequence: int
    prompt: str
    parameters: JobParameters
    enhancement: JobEnhancement | None
    references: JobReferences | None
    output_subdir: str
    output_format: str | None
    config_snapshot: dict[str, Any] | None
    state: str
    attempts: int
    created_at: int
    started_at: int | None
    finished_at: int | None
    result_paths: tuple[str, ...]
    error: str | None
    timings: dict[str, float] | None = None

    @staticmethod
    def _timestamp(value: int | None) -> str | None:
        if value is None:
            return None
        return datetime.fromtimestamp(
            value / 1_000,
            tz=timezone.utc,
        ).isoformat()

    def as_json(self) -> dict[str, Any]:
        request: dict[str, Any] = {"prompt": self.prompt}
        params = self.parameters.as_json()
        if params:
            request["params"] = params
        if self.enhancement is not None:
            request["enhancement"] = self.enhancement.as_json()
        if self.references is not None:
            request["references"] = self.references.as_json()
        if self.output_subdir or self.output_format:
            request["output"] = {"subdir": self.output_subdir}
            if self.output_format:
                request["output"]["format"] = self.output_format
        response = {
            "id": self.job_id,
            "draft": bool(self.config_snapshot and self.config_snapshot.get("draft")),
            "promote_job_id": self.config_snapshot.get("promote_job_id") if self.config_snapshot else None,
            "state": self.state,
            "request": request,
            "attempts": self.attempts,
            "created_at": self._timestamp(self.created_at),
            "started_at": self._timestamp(self.started_at),
            "finished_at": self._timestamp(self.finished_at),
            "result": (
                {"paths": list(self.result_paths), **({"timings": self.timings} if self.timings else {})}
                if self.state == "succeeded"
                else None
            ),
            "error": self.error,
            "url": f"/v1/jobs/{self.job_id}",
        }
        if self.config_snapshot is not None:
            if self.config_snapshot.get("draft"):
                request["draft"] = True
            if self.config_snapshot.get("promote_job_id"):
                request["promote"] = self.config_snapshot["promote_job_id"]
            response.update(self._derived_json())
        return response

    def _derived_json(self) -> dict[str, Any]:
        """The ``program`` and ``effective`` sections, planned once per
        configuration snapshot."""
        key = (
            self.job_id,
            self.output_subdir,
            json.dumps(self.config_snapshot, sort_keys=True, separators=(",", ":")),
        )
        cached = _DERIVED_JSON.get(key)
        if cached is not None:
            return copy.deepcopy(cached)
        cfg = restore_config(self.config_snapshot)
        output_width, output_height = expected_output_size(cfg)
        plan = resolve_execution_plan(cfg)
        mode = cfg.reference_spec()
        derived = {
            "program": {
                "version": PROGRAM_SCHEMA, "fingerprint": plan.fingerprint,
                "backend": plan.render.foundation.backend_id, "bundle": plan.render.foundation.bundle_id,
                "stages": [node.stage_id for node in plan.program_graph.ordered()],
            },
            "effective": {
                "params": JobParameters.effective_json(cfg, plan),
                # The reference mode as the model declares it: its task and roles.
                **({"references": mode.as_json()} if mode is not None else {}),
                "enhancement": JobEnhancement.from_config(cfg).as_json(),
                "output": {
                    "subdir": self.output_subdir,
                    "format": cfg.extension,
                    "width": output_width,
                    "height": output_height,
                },
            },
        }
        _DERIVED_JSON.put(key, copy.deepcopy(derived))
        return derived

    def render_config(self, base: WorkflowConfig) -> WorkflowConfig:
        """Return the immutable submitted render config; a job submitted to an
        unconfigured service applies its parameters to ``base``."""
        if self.config_snapshot is not None:
            snapshot = restore_config(self.config_snapshot)
            return replace(
                snapshot,
                prompt=self.prompt,
                job_id=self.job_id,
                model_root=base.model_root,
                state_dir=base.state_dir,
                output_dir=base.job_output_dir,
                job_output_dir=base.job_output_dir,
                filename=base.filename,
                subdir=self.output_subdir,
                extension=self.output_format or base.extension,
                quality=base.quality,
                time_format=base.time_format,
                save_intermediates=base.save_intermediates,
                save=base.save,
                service_mode=False,
                api_host=base.api_host,
                api_port=base.api_port,
                device=base.device,
                seedvr2=replace(
                    snapshot.seedvr2,
                    model_dir=base.seedvr2.model_dir,
                    embeds_dir=base.seedvr2.embeds_dir,
                    device=base.device,
                ),
            )
        return self.parameters.apply(
            base,
            self.prompt,
            self.output_subdir,
        )


def _check_promotable(job: SubmittedJob) -> None:
    if job.state != "succeeded" or not job.config_snapshot or not job.config_snapshot.get("draft"):
        raise InvalidJobRequest("promotion requires a succeeded draft job")


def promotion_request(
    job: SubmittedJob, *, subdir: str | None = None, enhancement: object = None,
) -> dict[str, Any]:
    """The job request that promotes draft ``job``: its prompt and seed, into
    output ``subdir`` and finished with ``enhancement`` when given. Raises
    :class:`InvalidJobRequest` unless ``job`` is a succeeded draft."""
    _check_promotable(job)
    request: dict[str, Any] = {
        "prompt": job.prompt,
        "promote": job.job_id,
        "params": {"seed": job.config_snapshot["seed"]},
    }
    if subdir is not None:
        request["output"] = {"subdir": subdir}
    if enhancement is not None:
        request["enhancement"] = enhancement
    return request


@dataclass(frozen=True)
class _PreparedSubmission:
    prompt: str
    parameters: JobParameters
    enhancement: JobEnhancement | None
    references: JobReferences | None
    output_subdir: str
    output_format: str | None
    config_snapshot: dict[str, Any] | None
    request_json: str


#: The queued job that runs next: the oldest by submission sequence.
_NEXT_QUEUED_SQL = "SELECT * FROM submitted_jobs WHERE state = 'queued' ORDER BY sequence LIMIT 1"


class SubmittedJobQueue:
    """Thread-safe persistent queue shared by HTTP request and worker threads."""

    #: Jobs write below a workspace area, in the directory of their feature.
    _OUTPUTS_IN_WORKSPACE = True

    _SCHEMA_VERSION = 2
    _STATES = {"queued", "running", "succeeded", "failed"}
    _DATABASE_NAME = SUBMITTED_JOB_QUEUE_DATABASE_NAME

    def __init__(self, state_dir: str | os.PathLike):
        state = Path(state_dir).expanduser()
        state.mkdir(parents=True, exist_ok=True)
        self.path = state / self._DATABASE_NAME
        self._lock = threading.RLock()
        # Finished rows never change, but loading one restores and validates
        # its config snapshot, and serializing it also re-plans it; keep the
        # job and its JSON keyed by the row.
        self._finished_json: LruCache[tuple[Any, ...], dict[str, Any]] = LruCache(FINISHED_JOB_JSON_CACHE_SIZE)
        self._finished_jobs: LruCache[tuple[Any, ...], SubmittedJob] = LruCache(FINISHED_JOB_JSON_CACHE_SIZE)
        self._available = threading.Event()
        self._wake_callback: Callable[[], None] | None = None
        self._change_callback: Callable[[str, "SubmittedJob"], None] | None = None
        self._db = open_sqlite(self.path, check_same_thread=False)
        self._counts_cache: dict[str, int] | None = None
        self._counts_version: tuple[int, int] | None = None
        try:
            self._initialize()
            self._sync_available_locked()
        except BaseException:
            self._db.close()
            raise

    def __enter__(self) -> SubmittedJobQueue:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._wake_callback = None
            self._change_callback = None
            self._db.close()

    @staticmethod
    def _now() -> int:
        return time.time_ns() // 1_000_000

    @staticmethod
    def _normalize_prompt(prompt: object) -> str:
        if not isinstance(prompt, str):
            raise InvalidJobRequest("prompt must be a string")
        normalized = prompt.strip()
        if not normalized:
            raise InvalidJobRequest("prompt must not be empty")
        try:
            normalized.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise InvalidJobRequest(
                "prompt must contain valid Unicode"
            ) from exc
        if len(normalized) > MAX_PROMPT_LENGTH:
            raise InvalidJobRequest(
                f"prompt must be at most {MAX_PROMPT_LENGTH} characters"
            )
        return normalized

    def _initialize(self) -> None:
        version = int(self._db.execute("PRAGMA user_version").fetchone()[0])
        tables = {
            row["name"]
            for row in self._db.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        # A queue that never held a job carries nothing to read, so one of any
        # version is (re)initialized; one with jobs must be the current version.
        holds_jobs = "submitted_jobs" in tables and self._db.execute(
            "SELECT 1 FROM submitted_jobs LIMIT 1"
        ).fetchone() is not None
        if holds_jobs and version != self._SCHEMA_VERSION:
            raise SubmittedJobSchemaError(
                f"unsupported submitted-job schema {version} in {self.path}; "
                f"expected {self._SCHEMA_VERSION}"
            )
        self._db.execute("BEGIN")
        try:
            self._db.execute(
                """
                CREATE TABLE IF NOT EXISTS submitted_jobs (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL UNIQUE,
                    request_json TEXT NOT NULL,
                    state TEXT NOT NULL CHECK (
                        state IN ('queued', 'running', 'succeeded', 'failed')
                    ),
                    attempts INTEGER NOT NULL DEFAULT 0,
                    created_at INTEGER NOT NULL,
                    started_at INTEGER,
                    finished_at INTEGER,
                    result_json TEXT,
                    error TEXT
                )
                """
            )
            self._db.execute(
                """
                CREATE INDEX IF NOT EXISTS submitted_jobs_pending
                ON submitted_jobs (state, sequence)
                """
            )
            self._db.execute(f"PRAGMA user_version={self._SCHEMA_VERSION}")
            self._db.commit()
        except BaseException:
            self._db.rollback()
            raise

    def _sync_available_locked(self) -> bool:
        queued = (
            self._db.execute(
                "SELECT 1 FROM submitted_jobs WHERE state = 'queued' LIMIT 1"
            ).fetchone()
            is not None
        )
        if queued:
            self._available.set()
        else:
            self._available.clear()
        return queued

    def _notify_worker(self) -> None:
        with self._lock:
            callback = self._wake_callback
        if callback is None:
            return
        try:
            callback()
        except Exception:
            logger.exception("submitted-job worker wake callback failed")

    def set_wake_callback(
        self,
        callback: Callable[[], None] | None,
    ) -> None:
        with self._lock:
            self._wake_callback = callback
            should_wake = callback is not None and self._sync_available_locked()
        if should_wake:
            self._notify_worker()

    def set_change_callback(
        self,
        callback: Callable[[str, "SubmittedJob"], None] | None,
    ) -> None:
        """Observe queue transitions so the API can push live updates."""

        with self._lock:
            self._change_callback = callback

    def _notify_change(self, event: str, job: "SubmittedJob") -> None:
        with self._lock:
            callback = self._change_callback
        if callback is None:
            return
        try:
            callback(event, job)
        except Exception:
            logger.exception("submitted-job change callback failed")

    def wait(self, timeout: float | None = None) -> bool:
        """Wait until at least one queued job may be available."""
        return self._available.wait(timeout)

    def has_queued(self) -> bool:
        """Return whether a queued job is currently known to be available."""

        return self._available.is_set()

    def active_reference_ids(self) -> set[str]:
        """Return uploaded reference IDs queued or running jobs still require."""

        with self._lock:
            rows = self._db.execute(
                """
                SELECT request_json
                FROM submitted_jobs
                WHERE state IN ('queued', 'running')
                """
            ).fetchall()
        reference_ids: set[str] = set()
        for row in rows:
            request = json.loads(row["request_json"])
            images = (request.get("references") or {}).get("images")
            if isinstance(images, dict):
                reference_ids.update(
                    reference_id
                    for ids in images.values() if isinstance(ids, list)
                    for reference_id in ids if isinstance(reference_id, str)
                )
        return reference_ids

    def submit(
        self,
        request: object,
        base_config: WorkflowConfig | None = None,
        identity_resolver: Callable[[str], os.PathLike] | None = None,
        default_output: tuple[str, str | None] | None = None,
    ) -> SubmittedJob:
        return self.submit_many(
            [request],
            base_config,
            identity_resolver,
            default_output,
        )[0]

    def preview(
        self, request: object, base_config: WorkflowConfig,
        identity_resolver: Callable[[str], os.PathLike] | None = None,
        default_output: tuple[str, str | None] | None = None,
    ) -> dict[str, Any]:
        prepared = self._prepare_submission(request, base_config, identity_resolver, default_output, False, False)
        cfg = restore_config(prepared.config_snapshot)
        plan = resolve_execution_plan(cfg)
        return {"valid": True, "request": json.loads(prepared.request_json), "plan": plan.as_json()}

    def submit_if_idle(
        self,
        request: object,
        base_config: WorkflowConfig | None = None,
        identity_resolver: Callable[[str], os.PathLike] | None = None,
        default_output: tuple[str, str | None] | None = None,
        *,
        allow_reserved_output: bool = False,
    ) -> SubmittedJob | None:
        """Submit one job only if no queued or running job already exists.

        The job is prepared before the dispatch lock is taken, so preparing
        it never delays the foreground queue's claims."""

        if self._has_active():
            return None
        prepared = self._prepare_many(
            [request], base_config, identity_resolver, default_output,
            allow_reserved_output, False,
        )
        with JOB_DISPATCH_LOCK, self._lock:
            if self._has_active():
                return None
            return self._insert_prepared(prepared, None)[0]

    def _has_active(self) -> bool:
        with self._lock:
            return self._db.execute(
                "SELECT 1 FROM submitted_jobs WHERE state IN ('queued', 'running') LIMIT 1"
            ).fetchone() is not None

    def _promotion(
        self,
        promote: str,
        prompt: str,
        parameters: JobParameters,
        base_config: WorkflowConfig,
        raw_enhancement: object,
        output_subdir: str,
    ) -> tuple[WorkflowConfig, JobEnhancement]:
        """The configuration and enhancement that finish draft ``promote``'s
        base image: the draft's own settings, its prompt and seed unchanged."""
        original = self.get(promote)
        _check_promotable(original)
        if original.prompt != prompt or len(original.result_paths) != 1:
            raise InvalidJobRequest("promotion requires the original draft prompt and one base image")
        if set(parameters.as_json()) - {"seed"} or (parameters.seed is not None and parameters.seed != original.config_snapshot.get("seed")):
            raise InvalidJobRequest("promotion preserves the draft model and settings; only its original seed may be supplied")
        key = original.result_paths[0]
        store, area = storage_outputs.target(base_config.job_output_dir)
        if not key.startswith(area) or store.head(key) is None:
            raise InvalidJobRequest("draft base image is unavailable")
        render_config = replace(
            restore_config(original.config_snapshot), prompt=prompt, subdir=output_subdir,
            promote_job_id=promote, promote_image=key, draft=False,
        )
        enhancement_base = (
            replace(base_config, run_tiled_redraw=False, run_color_match=False)
            if raw_enhancement is None
            else base_config
        )
        enhancement = resolve_enhancement(raw_enhancement, enhancement_base, render_config)
        # Tiled redraw and color matching rework the base pixels; only a
        # tiled redraw with its own model (and the color match after it)
        # finishes a promoted base.
        redraws_with_own_model = enhancement.tiled_redraw.enabled and enhancement.tiled_redraw.model
        if (enhancement.tiled_redraw.enabled and not redraws_with_own_model) or (
            enhancement.color_match.enabled and not redraws_with_own_model
        ):
            raise InvalidJobRequest("promotion cannot rerun tiled redraw or color matching")
        return render_config, enhancement

    def _prepare_submission(
        self,
        request: object,
        base_config: WorkflowConfig | None,
        identity_resolver: Callable[[str], os.PathLike] | None,
        default_output: tuple[str, str | None] | None,
        allow_reserved_output: bool,
        allow_comparison_trigger_omissions: bool,
    ) -> _PreparedSubmission:
        payload = request if isinstance(request, dict) else {"prompt": request}
        allowed_fields = set(JOB_REQUEST_FIELDS)
        if allow_comparison_trigger_omissions:
            allowed_fields.add("_comparison_required_trigger_omissions")
        unknown = set(payload) - allowed_fields
        if unknown:
            raise InvalidJobRequest(
                f"unknown request field: {sorted(unknown)[0]}"
            )
        raw_trigger_omissions = payload.get(
            "_comparison_required_trigger_omissions",
            [],
        )
        if (
            not isinstance(raw_trigger_omissions, list)
            or any(
                not isinstance(name, str) or not name
                for name in raw_trigger_omissions
            )
            or len(set(raw_trigger_omissions)) != len(raw_trigger_omissions)
        ):
            raise InvalidJobRequest(
                "comparison trigger-policy exemptions must be unique LoRA names"
            )
        references = JobReferences.from_json(payload.get("references"))
        raw_prompt = payload.get("prompt")
        if (
            references is not None
            and (raw_prompt is None or (isinstance(raw_prompt, str) and not raw_prompt.strip()))
        ):
            raw_prompt = reference_mode_prompt(payload.get("params"), references.mode, base_config) or raw_prompt
        normalized = self._normalize_prompt(raw_prompt)
        draft = payload.get("draft", False)
        if not isinstance(draft, bool):
            raise InvalidJobRequest("draft must be true or false")
        promote = payload.get("promote")
        if promote is not None and (not isinstance(promote, str) or not ID_RE.fullmatch(promote)):
            raise InvalidJobRequest("promote must be a job ID")
        if draft and promote is not None:
            raise InvalidJobRequest("draft and promote are mutually exclusive")
        if draft and payload.get("enhancement") is not None:
            raise InvalidJobRequest("draft cannot include enhancement; promote it after selection")
        parameters = JobParameters.from_json(payload.get("params"))
        raw_output = payload.get("output")
        if default_output is not None and (raw_output is None or isinstance(raw_output, dict)):
            inherited_subdir, inherited_format = default_output
            raw_output = {"subdir": inherited_subdir, "format": inherited_format, **(raw_output or {})}
        client_subdir, output_format = normalize_job_output(
            raw_output,
            allow_reserved_output=allow_reserved_output,
        )
        # The client named at most a folder of its Create images; the job
        # writes below the workspace area in the directory of its feature.
        output_subdir = job_output_subdir(client_subdir) if self._OUTPUTS_IN_WORKSPACE else client_subdir
        config_snapshot = None
        enhancement = None
        if base_config is not None:
            raw_enhancement = payload.get("enhancement")
            render_config = parameters.apply(
                base_config,
                normalized,
                output_subdir,
            )
            # An empty Refine model in the request means the job's main
            # model, not the recipe's.
            enhancement = resolve_enhancement(
                {"preset": BASE_ONLY_PRESET, "revision": 1} if draft else raw_enhancement,
                base_config,
                render_config,
            )
            if promote is not None:
                render_config, enhancement = self._promotion(
                    promote, normalized, parameters, base_config, raw_enhancement, output_subdir,
                )
            if draft:
                if render_config.batch_size != 1:
                    raise InvalidJobRequest("draft requires batch-size=1 so one base can be promoted")
                render_config = replace(render_config, draft=True, run_final_cleanup=False, restoration_mode="off", run_tonal_balance=False)
            if output_format is not None:
                render_config = replace(
                    render_config,
                    extension=output_format,
                )
            render_config = enhancement.apply(
                render_config,
                validate_resources=payload.get("enhancement") is not None,
            )
            if references is not None:
                if identity_resolver is None:
                    raise InvalidJobRequest("reference images are unavailable in this service")
                before = render_config
                render_config = references.apply(render_config, identity_resolver)
                if render_config.reference_spec().alpha_output:
                    # The worker renders with output_format over the snapshot
                    # extension; keep the alpha result's forced PNG.
                    output_format = ALPHA_OUTPUT_FORMAT
                if JobEnhancement.from_config(render_config) != JobEnhancement.from_config(before):
                    # The mode fixed finishing settings; record what runs.
                    enhancement = JobEnhancement.from_config(render_config)
            if parameters.loras is not None or raw_trigger_omissions:
                # A request without LoRAs of its own keeps the base's stack,
                # whose trigger choices (disabled triggers included) were
                # checked when the base was resolved.
                validate_lora_trigger_policy(
                    render_config,
                    allow_missing_required={
                        *raw_trigger_omissions,
                        *(
                            entry.name
                            for entry in parameters.loras or ()
                            if entry.trigger_disabled
                        ),
                    },
                )
            try:
                render_config.resolve_effective_prompt()
            except ValueError as exc:
                raise InvalidJobRequest(str(exc)) from exc
            config_snapshot = snapshot_config(render_config)
        elif (
            draft or promote is not None or parameters.as_json()
            or payload.get("enhancement") is not None
            or references is not None
            or client_subdir
            or output_format is not None
        ):
            raise InvalidJobRequest(
                "job parameters require a configured service"
            )
        request_json = json.dumps(
            {
                "schema_version": JOB_REQUEST_SCHEMA_VERSION,
                "prompt": normalized,
                "draft": draft,
                **({"promote": promote} if promote is not None else {}),
                "params": parameters.as_json(),
                "enhancement": (
                    enhancement.as_json()
                    if enhancement is not None
                    else None
                ),
                **({"references": references.as_json()} if references is not None else {}),
                "output": {
                    "subdir": output_subdir,
                    "format": output_format,
                },
                "config": config_snapshot,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return _PreparedSubmission(
            prompt=normalized,
            parameters=parameters,
            enhancement=enhancement,
            references=references,
            output_subdir=output_subdir,
            output_format=output_format,
            config_snapshot=config_snapshot,
            request_json=request_json,
        )

    def submit_many(
        self,
        requests: Iterable[object],
        base_config: WorkflowConfig | None = None,
        identity_resolver: Callable[[str], os.PathLike] | None = None,
        default_output: tuple[str, str | None] | None = None,
        before_commit: Callable[
            [Sequence[SubmittedJob], sqlite3.Connection],
            None,
        ]
        | None = None,
        allow_reserved_output: bool = False,
        allow_comparison_trigger_omissions: bool = False,
    ) -> list[SubmittedJob]:
        """Validate and enqueue a batch atomically in the supplied order.

        ``before_commit`` can persist related state through the supplied
        connection. If it fails, the whole transaction rolls back.
        """

        prepared = self._prepare_many(
            requests, base_config, identity_resolver, default_output,
            allow_reserved_output, allow_comparison_trigger_omissions,
        )
        return self._insert_prepared(prepared, before_commit)

    def submit_batch(
        self,
        requests: Sequence[object],
        base_config: WorkflowConfig | None = None,
        identity_resolver: Callable[[str], os.PathLike] | None = None,
        default_output: tuple[str, str | None] | None = None,
        *,
        allow_partial: bool = False,
    ) -> tuple[list[SubmittedJob], list[dict[str, Any]]]:
        """Validate and enqueue a batch of Studio job requests in one SQLite
        transaction. When ``allow_partial`` is true, invalid items are
        collected with their 0-based index while valid items still enqueue."""
        if not requests:
            raise InvalidJobRequest("at least one job request is required")
        if not allow_partial:
            jobs = self.submit_many(
                requests,
                base_config=base_config,
                identity_resolver=identity_resolver,
                default_output=default_output,
            )
            return jobs, []
        prepared: list[_PreparedSubmission] = []
        errors: list[dict[str, Any]] = []
        for index, item in enumerate(requests):
            try:
                prepared.append(
                    self._prepare_submission(
                        item,
                        base_config,
                        identity_resolver,
                        default_output,
                        allow_reserved_output=False,
                        allow_comparison_trigger_omissions=False,
                    )
                )
            except InvalidJobRequest as exc:
                errors.append(
                    {
                        "index": index,
                        "code": "invalid_job",
                        "message": str(exc),
                    }
                )
        jobs = self._insert_prepared(prepared, None) if prepared else []
        return jobs, errors

    def _prepare_many(
        self,
        requests: Iterable[object],
        base_config: WorkflowConfig | None,
        identity_resolver: Callable[[str], os.PathLike] | None,
        default_output: tuple[str, str | None] | None,
        allow_reserved_output: bool,
        allow_comparison_trigger_omissions: bool,
    ) -> list[_PreparedSubmission]:
        candidates = list(requests)
        if not candidates:
            raise InvalidJobRequest("at least one job request is required")
        return [
            self._prepare_submission(
                request,
                base_config,
                identity_resolver,
                default_output,
                allow_reserved_output,
                allow_comparison_trigger_omissions,
            )
            for request in candidates
        ]

    def _insert_prepared(
        self,
        prepared: Sequence[_PreparedSubmission],
        before_commit: Callable[[Sequence[SubmittedJob], sqlite3.Connection], None] | None,
    ) -> list[SubmittedJob]:
        """Enqueue prepared jobs in one transaction, which ``before_commit``
        may extend; if it raises, the whole transaction rolls back."""
        created_at = self._now()
        jobs: list[SubmittedJob] = []
        with JOB_DISPATCH_LOCK, self._lock, self._db:
            for item in prepared:
                job_id = uuid.uuid4().hex
                cursor = self._db.execute(
                    """
                    INSERT INTO submitted_jobs(
                        job_id, request_json, state, created_at
                    ) VALUES (?, ?, 'queued', ?)
                    """,
                    (job_id, item.request_json, created_at),
                )
                jobs.append(
                    SubmittedJob(
                        job_id=job_id,
                        sequence=int(cursor.lastrowid),
                        prompt=item.prompt,
                        parameters=item.parameters,
                        enhancement=item.enhancement,
                        references=item.references,
                        output_subdir=item.output_subdir,
                        output_format=item.output_format,
                        config_snapshot=item.config_snapshot,
                        state="queued",
                        attempts=0,
                        created_at=created_at,
                        started_at=None,
                        finished_at=None,
                        result_paths=(),
                        error=None,
                    )
                )
            if before_commit is not None:
                before_commit(jobs, self._db)
            self._available.set()
        self._counts_changed(len(jobs), queued=len(jobs))
        for job in jobs:
            self._notify_change("queued", job)
        self._notify_worker()
        return jobs

    def get(self, job_id: str) -> SubmittedJob:
        if not isinstance(job_id, str) or not ID_RE.fullmatch(job_id):
            raise JobNotFoundError("submitted job not found")
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM submitted_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if row is None:
            raise JobNotFoundError("submitted job not found")
        return self._load(row)

    def get_many(self, job_ids: Iterable[str]) -> dict[str, SubmittedJob]:
        """The jobs among ``job_ids`` that still exist, by ID, read in one
        query per few hundred IDs."""
        return {row["job_id"]: self._load(row) for row in self._rows(job_ids, "*")}

    def get_many_json(self, job_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        """Like :meth:`get_many`, serialized, reusing finished-job JSON."""
        return {row["job_id"]: self._row_json(row) for row in self._rows(job_ids, "*")}

    def states(self, job_ids: Iterable[str]) -> dict[str, str]:
        """The state of each of ``job_ids`` that still exists, by ID, without
        loading the jobs."""
        return {row["job_id"]: row["state"] for row in self._rows(job_ids, "job_id, state")}

    def _rows(self, job_ids: Iterable[str], columns: str) -> list[sqlite3.Row]:
        wanted = list(dict.fromkeys(
            job_id for job_id in job_ids if isinstance(job_id, str) and ID_RE.fullmatch(job_id)
        ))
        rows: list[sqlite3.Row] = []
        with self._lock:
            for start in range(0, len(wanted), 500):
                chunk = wanted[start : start + 500]
                rows.extend(self._db.execute(
                    f"SELECT {columns} FROM submitted_jobs WHERE job_id IN ({','.join('?' * len(chunk))})", chunk,
                ).fetchall())
        return rows

    def _load(self, row: sqlite3.Row) -> SubmittedJob:
        """``row``'s job; a finished row, which never changes, loads once."""
        if row["state"] not in FINISHED_JOB_STATES:
            return self._record(row)
        key = tuple(row)
        job = self._finished_jobs.get(key)
        if job is None:
            job = self._finished_jobs.put(key, self._record(row))
        return job

    def _recent_rows(
        self,
        *,
        limit: int,
        cursor: str | None,
    ) -> tuple[list[sqlite3.Row], str | None]:
        if not 1 <= limit <= 200:
            raise InvalidJobRequest("limit must be between 1 and 200")
        cursor_sequence: int | None = None
        with self._lock:
            if cursor is not None:
                if not ID_RE.fullmatch(cursor):
                    raise InvalidJobRequest("cursor is invalid")
                cursor_row = self._db.execute(
                    "SELECT sequence FROM submitted_jobs WHERE job_id = ?",
                    (cursor,),
                ).fetchone()
                if cursor_row is None:
                    raise InvalidJobRequest("cursor no longer exists")
                cursor_sequence = int(cursor_row["sequence"])
            if cursor_sequence is None:
                rows = self._db.execute(
                    """
                    SELECT * FROM submitted_jobs
                    ORDER BY sequence DESC
                    LIMIT ?
                    """,
                    (limit + 1,),
                ).fetchall()
            else:
                rows = self._db.execute(
                    """
                    SELECT * FROM submitted_jobs
                    WHERE sequence < ?
                    ORDER BY sequence DESC
                    LIMIT ?
                    """,
                    (cursor_sequence, limit + 1),
                ).fetchall()
        has_more = len(rows) > limit
        page = rows[:limit]
        next_cursor = page[-1]["job_id"] if has_more and page else None
        return page, next_cursor

    def list_recent(
        self,
        *,
        limit: int = 50,
        cursor: str | None = None,
    ) -> tuple[list[SubmittedJob], str | None]:
        """Return newest jobs first with a stable opaque cursor."""
        rows, next_cursor = self._recent_rows(limit=limit, cursor=cursor)
        return [self._load(row) for row in rows], next_cursor

    def list_recent_json(
        self,
        *,
        limit: int = 50,
        cursor: str | None = None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Like :meth:`list_recent`, serialized, reusing finished-job JSON."""
        rows, next_cursor = self._recent_rows(limit=limit, cursor=cursor)
        return [self._row_json(row) for row in rows], next_cursor

    def _row_json(self, row: sqlite3.Row) -> dict[str, Any]:
        if row["state"] not in FINISHED_JOB_STATES:
            return self._record(row).as_json()
        key = tuple(row)
        cached = self._finished_json.get(key)
        if cached is not None:
            return copy.deepcopy(cached)
        payload = self._load(row).as_json()
        self._finished_json.put(key, copy.deepcopy(payload))
        return payload

    def cancel(self, job_id: str) -> SubmittedJob:
        """Drop a still-queued job from the backlog and return its snapshot.

        Only queued work can be cancelled. A running job already owns the
        GPU, and a finished job is history worth keeping, so both are
        refused rather than silently ignored.
        """
        with self._lock:
            job = self.get(job_id)
            if job.state != "queued":
                raise JobNotCancellableError(
                    f"submitted job {job_id} is {job.state}"
                )
            with self._db:
                cursor = self._db.execute(
                    """
                    DELETE FROM submitted_jobs
                    WHERE job_id = ? AND state = 'queued'
                    """,
                    (job_id,),
                )
            if cursor.rowcount != 1:
                raise JobNotCancellableError(
                    f"submitted job {job_id} is no longer queued"
                )
            self._sync_available_locked()
        self._counts_changed(1, queued=-1)
        cancelled = replace(job, state="cancelled")
        self._notify_change("cancelled", cancelled)
        return cancelled

    def request_cancel(self, job_id: str) -> bool:
        with self._lock:
            row = self._db.execute("SELECT request_json FROM submitted_jobs WHERE job_id=? AND state='running'", (job_id,)).fetchone()
            if row is None:
                return False
            request = json.loads(row["request_json"])
            request["_cancel_requested"] = True
            with self._db:
                self._db.execute("UPDATE submitted_jobs SET request_json=? WHERE job_id=? AND state='running'", (json.dumps(request, ensure_ascii=False), job_id))
        return True

    def cancel_running(self, job_id: str) -> SubmittedJob:
        with self._lock:
            job = self.get(job_id)
            if job.state != "running":
                raise JobNotCancellableError(f"submitted job {job_id} is {job.state}")
            with self._db:
                self._db.execute("DELETE FROM submitted_jobs WHERE job_id=? AND state='running'", (job_id,))
            self._sync_available_locked()
        self._counts_changed(1, running=-1)
        cancelled = replace(job, state="cancelled")
        self._notify_change("cancelled", cancelled)
        return cancelled

    def cancel_queued_jobs(self) -> tuple[SubmittedJob, ...]:
        """Clear the backlog and return immutable snapshots of dropped jobs.

        Running work is left alone: the queue only owns what has not yet
        been claimed.
        """

        with self._lock, self._db:
            rows = self._db.execute(
                "SELECT * FROM submitted_jobs WHERE state = 'queued'"
            ).fetchall()
            self._db.execute(
                "DELETE FROM submitted_jobs WHERE state = 'queued'"
            )
            self._sync_available_locked()
        jobs = tuple(self._record(row) for row in rows)
        removed = len(jobs)
        self._counts_changed(removed, queued=-removed)
        return jobs

    def active_job_ids(self) -> set[str]:
        """Return IDs of jobs that still own or await execution."""

        with self._lock:
            rows = self._db.execute(
                """
                SELECT job_id
                FROM submitted_jobs
                WHERE state IN ('queued', 'running')
                """
            ).fetchall()
        return {str(row["job_id"]) for row in rows}

    def latest_with_output_subdir(
        self,
        output_subdir: str,
    ) -> SubmittedJob | None:
        """Return the newest job routed to an exact output subdirectory."""

        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM submitted_jobs ORDER BY sequence DESC"
            )
            for row in rows:
                job = self._record(row)
                if job.output_subdir == output_subdir:
                    return job
        return None

    def peek_next(self) -> SubmittedJob | None:
        """The job ``claim_next`` would return, without claiming it."""
        with self._lock:
            row = self._db.execute(_NEXT_QUEUED_SQL).fetchone()
        return None if row is None else self._record(row)

    def claim_next(self) -> SubmittedJob | None:
        with JOB_DISPATCH_LOCK, self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            unloadable = 0
            try:
                while True:
                    row = self._db.execute(_NEXT_QUEUED_SQL).fetchone()
                    if row is None:
                        self._available.clear()
                        self._db.commit()
                        if unloadable:
                            self._counts_changed(unloadable, queued=-unloadable, failed=unloadable)
                        return None
                    try:
                        queued = self._record(row)
                        break
                    except Exception as exc:
                        # A stored job this release cannot load fails rather
                        # than stop the queue behind it.
                        self._db.execute(
                            "UPDATE submitted_jobs SET state = 'failed', finished_at = ?, error = ? "
                            "WHERE sequence = ? AND state = 'queued'",
                            (self._now(), f"job cannot be loaded: {exc}"[:MAX_ERROR_CHARS], row["sequence"]),
                        )
                        unloadable += 1
                started_at = self._now()
                cursor = self._db.execute(
                    """
                    UPDATE submitted_jobs
                    SET state = 'running',
                        attempts = attempts + 1,
                        started_at = ?,
                        finished_at = NULL,
                        result_json = NULL,
                        error = NULL
                    WHERE sequence = ? AND state = 'queued'
                    """,
                    (started_at, row["sequence"]),
                )
                if cursor.rowcount != 1:
                    raise RuntimeError(
                        f"submitted job {row['job_id']} is no longer queued"
                    )
                self._sync_available_locked()
                self._db.commit()
            except BaseException:
                self._db.rollback()
                raise
        self._counts_changed(1 + unloadable, queued=-1 - unloadable, running=1, failed=unloadable)
        claimed = replace(
            queued,
            state="running",
            attempts=queued.attempts + 1,
            started_at=started_at,
            finished_at=None,
            result_paths=(),
            timings=None,
            error=None,
        )
        self._notify_change("running", claimed)
        return claimed

    def complete(
        self,
        job_id: str,
        result_paths: Sequence[str | os.PathLike],
        timings: Mapping[str, float] | None = None,
    ) -> SubmittedJob:
        paths = [os.fspath(path) for path in result_paths]
        if not paths:
            raise ValueError("a successful submitted job requires an output path")
        if timings is not None and (not isinstance(timings, Mapping) or any(
            not isinstance(name, str) or not name or isinstance(value, bool)
            or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
            for name, value in timings.items()
        )):
            raise ValueError("job timings must be finite non-negative stage durations")
        return self._finish(
            job_id,
            state="succeeded",
            result_json=json.dumps(
                {"paths": paths, **({"timings": dict(timings)} if timings else {})},
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            error=None,
        )

    def fail(self, job_id: str, error: BaseException | str) -> SubmittedJob:
        message = str(error).strip() or type(error).__name__
        return self._finish(
            job_id,
            state="failed",
            result_json=None,
            error=message[:MAX_ERROR_CHARS],
        )

    def _finish(
        self,
        job_id: str,
        *,
        state: str,
        result_json: str | None,
        error: str | None,
    ) -> SubmittedJob:
        if state not in {"succeeded", "failed"}:
            raise ValueError(f"invalid finished state: {state}")
        with self._lock, self._db:
            cursor = self._db.execute(
                """
                UPDATE submitted_jobs
                SET state = ?,
                    finished_at = ?,
                    result_json = ?,
                    error = ?
                WHERE job_id = ? AND state = 'running'
                """,
                (state, self._now(), result_json, error, job_id),
            )
            if cursor.rowcount != 1:
                raise RuntimeError(
                    f"submitted job {job_id} is not running"
                )
        self._counts_changed(1, running=-1, **{state: 1})
        finished = self.get(job_id)
        self._notify_change(state, finished)
        return finished

    def recover_running(self) -> int:
        """Requeue interrupted work except durable cancellation requests.

        A job interrupted on each of ``MAX_JOB_ATTEMPTS`` claims most likely
        takes the process down itself; failing it breaks the restart loop.
        """
        cancelled = []
        with self._lock, self._db:
            for row in self._db.execute("SELECT * FROM submitted_jobs WHERE state='running'").fetchall():
                if json.loads(row["request_json"]).get("_cancel_requested"):
                    cancelled.append(self._record(row))
                    self._db.execute("DELETE FROM submitted_jobs WHERE job_id=?", (row["job_id"],))
            exhausted = [
                str(row["job_id"])
                for row in self._db.execute(
                    "SELECT job_id FROM submitted_jobs WHERE state='running' AND attempts >= ?",
                    (MAX_JOB_ATTEMPTS,),
                ).fetchall()
            ]
            if exhausted:
                self._db.execute(
                    """
                    UPDATE submitted_jobs
                    SET state = 'failed',
                        finished_at = ?,
                        result_json = NULL,
                        error = ?
                    WHERE state = 'running' AND attempts >= ?
                    """,
                    (
                        self._now(),
                        f"interrupted on {MAX_JOB_ATTEMPTS} attempts; not retried",
                        MAX_JOB_ATTEMPTS,
                    ),
                )
            cursor = self._db.execute(
                """
                UPDATE submitted_jobs
                SET state = 'queued',
                    started_at = NULL,
                    finished_at = NULL,
                    result_json = NULL,
                    error = NULL
                WHERE state = 'running'
                """
            )
            queued = self._sync_available_locked()
            recovered = max(cursor.rowcount, 0)
        interrupted = recovered + len(cancelled) + len(exhausted)
        self._counts_changed(
            interrupted, running=-interrupted, queued=recovered, failed=len(exhausted),
        )
        for job in cancelled:
            self._notify_change("cancelled", replace(job, state="cancelled"))
        for job_id in exhausted:
            logger.error("submitted job %s failed after repeated interruptions", job_id)
            self._notify_change("failed", self.get(job_id))
        if queued:
            self._notify_worker()
        return recovered

    def _counts_changed(self, rows: int, **changes: int) -> None:
        """Advance a warm count snapshot only after its write has committed."""
        with self._lock:
            if (
                self._counts_cache is not None
                and self._counts_version is not None
                and self._db.total_changes == self._counts_version[0] + rows
            ):
                for state, delta in changes.items():
                    self._counts_cache[state] += delta
                self._counts_version = (
                    self._db.total_changes, self._counts_version[1],
                )
            else:
                self._counts_cache = None

    def counts(self) -> dict[str, int]:
        with self._lock:
            version = (
                self._db.total_changes,
                int(self._db.execute("PRAGMA data_version").fetchone()[0]),
            )
            if self._counts_cache is not None and self._counts_version == version:
                return dict(self._counts_cache)
            rows = self._db.execute(
                """
                SELECT state, COUNT(*) AS count
                FROM submitted_jobs
                GROUP BY state
                """
            ).fetchall()
            counts = {state: 0 for state in self._STATES}
            counts.update({row["state"]: int(row["count"]) for row in rows})
            self._counts_cache = counts
            self._counts_version = version
            return dict(counts)

    @staticmethod
    def _record(row: sqlite3.Row) -> SubmittedJob:
        request = json.loads(row["request_json"])
        if not isinstance(request, dict):
            raise SubmittedJobSchemaError("invalid submitted-job request")
        unknown = set(request) - JOB_REQUEST_FIELDS - {"schema_version", "config", "_cancel_requested"}
        if unknown:
            raise SubmittedJobSchemaError(
                f"unknown submitted-job request field: {sorted(unknown)[0]}"
            )
        schema_version = request.get("schema_version")
        if schema_version != JOB_REQUEST_SCHEMA_VERSION:
            raise SubmittedJobSchemaError(
                f"unsupported submitted-job request schema {schema_version}"
            )
        raw_parameters = request.get("params")
        parameters = JobParameters.from_json(raw_parameters)
        # A job stores its enhancement exactly when it stores a configuration.
        config_snapshot = request.get("config")
        enhancement = (
            JobEnhancement.from_json(request["enhancement"], restore_config(config_snapshot))
            if config_snapshot is not None
            else None
        )
        references = JobReferences.from_json(request.get("references"))
        output_subdir, output_format = normalize_job_output(
            request.get("output"),
            allow_reserved_output=True,
        )
        result = (
            json.loads(row["result_json"])
            if row["result_json"] is not None
            else None
        )
        return SubmittedJob(
            job_id=row["job_id"],
            sequence=int(row["sequence"]),
            prompt=request["prompt"],
            parameters=parameters,
            enhancement=enhancement,
            references=references,
            output_subdir=output_subdir,
            output_format=output_format,
            config_snapshot=config_snapshot,
            state=row["state"],
            attempts=int(row["attempts"]),
            created_at=int(row["created_at"]),
            started_at=(
                int(row["started_at"])
                if row["started_at"] is not None
                else None
            ),
            finished_at=(
                int(row["finished_at"])
                if row["finished_at"] is not None
                else None
            ),
            result_paths=(
                tuple(result["paths"])
                if result is not None
                else ()
            ),
            error=row["error"],
            timings=(dict(result["timings"]) if result is not None and isinstance(result.get("timings"), dict) else None),
        )


class IdleJobQueue(SubmittedJobQueue):
    """Persistent queue reserved for lowest-priority generated work."""

    _DATABASE_NAME = IDLE_JOB_QUEUE_DATABASE_NAME
    # Idle renders go straight into the system area's idle directory.
    _OUTPUTS_IN_WORKSPACE = False
