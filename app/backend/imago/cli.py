"""Command-line front end for the standalone Krea 2 pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import secrets
import shutil
import signal
import sqlite3
import sys
import threading
import time
from collections.abc import Callable, Collection
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from functools import cache
from logging.handlers import RotatingFileHandler
from pathlib import Path

import torch

from . import (
    batch,
    blend,
    color_match,
    dlss5,
    enhancers,
    jobs,
    loaders,
    performance,
    restoration,
    sampling,
)
from .anatomy_review import ON_REJECT_ACTIONS as ANATOMY_ON_REJECT_ACTIONS
from .backends.registry import registered_descriptors
from .config import (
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
from .http_api import (
    HttpApiServer,
    ImageCatalog,
    RuntimeStatus,
)
from .idle_prompt import TemplatePromptGenerator, load_bundled_generator
from .int8 import INT8_BACKENDS
from .labels import LabelStore
from .marlin import WEIGHT_ONLY_FP8_BACKENDS
from .mcp_server import McpHttpServer, loopback_http_url
from .output_paths import IDLE_OUTPUT_DIRECTORY
from .planning import ACCELERATION_MODES, PERFORMANCE_MODES, VARIATION_MODES
from .prompting import EXPANSION_SYSTEM_PROMPT
from .profiles import (
    DEFAULT_PROFILE,
    get_profile,
    identity_edit_values,
    latest_revision,
    profile_names,
    resolve_profile,
)
from .seedvr2 import FP8_BACKENDS, SeedVR2Config
from .recipes import RecipeStore, InvalidRecipeRequest
from .state import atomic_write_text
from .validation import (
    DeviceConfigurationError, preflight, prepare_writable_directory, validate_settings,
)
from .workflow import (
    AnatomyReviewRejected,
    LoraTriggerBucket,
    OutputWriter,
    PipelineOutOfMemoryError,
    WorkflowConfig,
    WorkflowCancelled,
    describe_image,
    expand_theme,
    run_workflow,
)

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
MAX_SEED = (1 << 64) - 1
MAX_SEEDVR2 = (1 << 32) - 1
DEFAULT_SOURCE_RECONCILE_INTERVAL = 300.0
DEFAULT_THEME_PROMPT_COUNT = 0
SERVICE_READINESS_RETRY_SECONDS = 5.0
IDLE_FAILURE_RETRY_SECONDS = 60.0
IDLE_CANCEL_RETRY_SECONDS = 300.0
IDLE_MAX_RETRY_SECONDS = 3600.0
IDLE_STATE_FILE = ".imago-idle-generation.json"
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


def _seed_value(value: object) -> int | str:
    if isinstance(value, str) and value.strip().lower() == "random":
        return "random"
    if isinstance(value, bool):
        raise ValueError("must be an integer or 'random'")
    try:
        seed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("must be an integer or 'random'") from exc
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"must be between 0 and {MAX_SEED}")
    return seed


def _seed_argument(value: str) -> int | str:
    try:
        return _seed_value(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _resolve_seed(value: object, option: str, max_seed: int = MAX_SEED) -> int:
    try:
        parsed = _seed_value(value)
    except ValueError as exc:
        raise SystemExit(f"{option}: {exc}") from exc
    if parsed == "random":
        return secrets.randbits(max_seed.bit_length())
    if parsed > max_seed:
        raise SystemExit(f"{option}: must be between 0 and {max_seed}")
    return parsed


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
        self._legacy_queue_state = False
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
        schema = raw.get("schema")
        expected = {
            "schema",
            "last_job_id",
            "last_job_sequence",
            "terminal_job_id",
            "consecutive_failures",
            "next_eligible_at",
        }
        if schema == 2:
            expected.add("queue_database")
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
            schema not in {1, 2}
            or (
                schema == 2
                and raw["queue_database"]
                != jobs.IDLE_JOB_QUEUE_DATABASE_NAME
            )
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
        self._legacy_queue_state = schema == 1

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
        if self._legacy_queue_state:
            self._legacy_queue_state = False
            if latest is None:
                self._last_job_id = None
                self._last_job_sequence = None
                self._terminal_job_id = None
                self._save_state()
                return
            self._last_job_id = latest.job_id
            self._last_job_sequence = latest.sequence
            self._terminal_job_id = None
            self._save_state()
            return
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


def _migrate_legacy_idle_jobs(
    submitted_jobs: jobs.SubmittedJobQueue,
    idle_queue: jobs.IdleJobQueue,
) -> int:
    """Move queued jobs from the former reserved submitted-job subdirectory."""

    migrated = 0
    for legacy in submitted_jobs.queued_with_output_subdir(
        IDLE_OUTPUT_DIRECTORY
    ):
        if submitted_jobs.transfer_queued_to(
            idle_queue,
            legacy.job_id,
            output_subdir="",
        ) is not None:
            migrated += 1
    if migrated:
        logger.info(
            "migrated %d legacy idle job(s) into the dedicated queue",
            migrated,
        )
    return migrated


def _parse_lora_config(
    value: object,
) -> tuple[list[tuple[str, float]], tuple[LoraTriggerBucket, ...]] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise SystemExit("loras: expected an array of { name, strength } entries")
    result: list[tuple[str, float]] = []
    buckets: list[LoraTriggerBucket] = []
    for index, item in enumerate(value, start=1):
        if isinstance(item, dict):
            extra = set(item) - {"name", "strength", "triggers"}
            if extra or "name" not in item or "strength" not in item:
                raise SystemExit(
                    f"loras[{index}]: expected 'name', 'strength', and "
                    "optional 'triggers'"
                )
            name, strength = item["name"], item["strength"]
            raw_triggers = item.get("triggers", [])
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            name, strength = item
            raw_triggers = []
        else:
            raise SystemExit(f"loras[{index}]: expected {{ name, strength }}")
        if not isinstance(name, str) or not name.strip():
            raise SystemExit(f"loras[{index}].name: expected a non-empty string")
        if isinstance(strength, bool):
            raise SystemExit(f"loras[{index}].strength: expected a number")
        try:
            numeric_strength = float(strength)
        except (TypeError, ValueError) as exc:
            raise SystemExit(f"loras[{index}].strength: expected a number") from exc
        if not math.isfinite(numeric_strength):
            raise SystemExit(f"loras[{index}].strength: expected a finite number")
        if not isinstance(raw_triggers, list):
            raise SystemExit(f"loras[{index}].triggers: expected an array")
        triggers: list[str] = []
        seen: set[str] = set()
        for trigger_index, raw_trigger in enumerate(raw_triggers, start=1):
            if not isinstance(raw_trigger, str) or not raw_trigger.strip():
                raise SystemExit(
                    f"loras[{index}].triggers[{trigger_index}]: expected a "
                    "non-empty string"
                )
            trigger = raw_trigger.strip()
            if len(trigger) > jobs.MAX_PROMPT_CHARS:
                raise SystemExit(
                    f"loras[{index}].triggers[{trigger_index}]: must be at "
                    f"most {jobs.MAX_PROMPT_CHARS} characters"
                )
            if trigger in seen:
                raise SystemExit(
                    f"loras[{index}].triggers: duplicate trigger {trigger!r}"
                )
            seen.add(trigger)
            triggers.append(trigger)
        result.append((name, numeric_strength))
        buckets.append(LoraTriggerBucket(name, tuple(triggers)))
    return result, tuple(buckets)


def _parse_loras(value: object) -> list[tuple[str, float]] | None:
    parsed = _parse_lora_config(value)
    return parsed[0] if parsed is not None else None


class _AppendLoRA(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if not getattr(namespace, "_cli_loras", False):
            setattr(namespace, self.dest, [])
            namespace._cli_loras = True
        getattr(namespace, self.dest).append(values)


def _require_choice(value: str, choices: Collection[str], option: str) -> str:
    if not isinstance(value, str) or value not in choices:
        allowed = ", ".join(sorted(choices))
        raise SystemExit(f"{option}: unsupported value {value!r}; choose one of: {allowed}")
    return value


def _unit_float(value: object, option: str) -> float:
    if isinstance(value, bool):
        raise SystemExit(f"{option}: expected a number from 0 to 1")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"{option}: expected a number from 0 to 1") from exc
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise SystemExit(f"{option}: expected a number from 0 to 1")
    return number


def _add_pipeline_profile_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--config-schema", type=int, default=d.config_schema,
                   help="configuration schema version; must be 3")
    g.add_argument("--pipeline-profile", default=d.pipeline_profile,
                   help="versioned packaged profile controlling pixel-affecting settings")
    g.add_argument("--profile-revision", type=int, default=d.profile_revision,
                   help="pinned packaged profile revision")
    g.add_argument(
        "--default-recipe-id",
        default=d.default_recipe_id,
        help="stable internal ID of the immutable Original recipe",
    )
    g.add_argument("--identity-edit", action="store_true",
                   help="enable the Identity Edit layer; requires edit-subject-image")


def _add_input_mode_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--prompt-mode", default="source",
                   help="Select source or theme mode; ignored by CLI --prompt")
    g.add_argument("--sources", default=None, metavar="PATHS",
                   help="SOURCE MODE: Git-style include and !exclude glob list")
    g.add_argument("--reconcile-interval", default=None, metavar="SECONDS",
                   help="SOURCE MODE ONLY: full-scan safety interval; omitted uses 300 "
                        "seconds, while 0 processes the current queue and exits")
    g.add_argument("--theme", default=None,
                   help="THEME MODE: use resident Qwen to expand this theme into prompts")
    g.add_argument("--theme-system-prompt", default=EXPANSION_SYSTEM_PROMPT,
                   help="THEME MODE ONLY: Qwen system instructions used to expand themes")
    g.add_argument("--prompt-count", default=None,
                   help="THEME MODE ONLY: prompt limit; omitted or 0 runs continuously")
    g.add_argument(
        "--negative-prompt",
        default=d.negative_prompt,
        help="weighted concepts for negative conditioning",
    )


def _add_idle_generation_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument(
        "--idle-generation",
        action="store_true",
        help="generate bundled wildcard prompts only while every work queue is empty",
    )
    g.add_argument(
        "--idle-prompt-seed",
        type=_seed_argument,
        default="random",
        help="integer seed or 'random' for the reproducible wildcard prompt sequence",
    )


def _add_resolution_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--aspect-ratio", default=d.aspect_ratio,
                   help="1:1, 2:3, 3:2, 3:4, 4:3, 9:16, 16:9, or 21:9")
    g.add_argument("--megapixels", type=float, default=d.megapixels,
                   help="approximate base-image area before tiled redraw and SeedVR2 upscaling")
    g.add_argument("--multiple-of", type=int, default=d.multiple_of,
                   help="round computed width and height to this model-safe multiple")
    g.add_argument("--width", type=int, default=None,
                   help="exact base width override; set height as well")
    g.add_argument("--height", type=int, default=None,
                   help="exact base height override; set width as well")
    g.add_argument("--batch-size", type=int, default=d.batch_size,
                   help="number of independent images generated for each prompt")


def _add_sampling_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--seed", type=_seed_argument, default="random",
                   help="integer seed or 'random' (chosen once at startup)")
    g.add_argument(
        "--performance-mode",
        default=d.performance_mode,
        choices=sorted(PERFORMANCE_MODES),
        help="semantic performance intent: standard or fast",
    )
    g.add_argument(
        "--acceleration-mode",
        default=d.acceleration_mode,
        choices=sorted(ACCELERATION_MODES),
        help="compute acceleration mode: standard (lossless) or turbo (INT8 ConvRot + INT8 attention)",
    )
    g.add_argument(
        "--variation-mode",
        default=d.variation_mode,
        choices=sorted(VARIATION_MODES),
        help="semantic variation intent: stable or explore",
    )
    g.add_argument("--steps", type=int, default=d.steps,
                   help="base diffusion steps (Krea 2: 8; MOSS-Image-SFT: 50)")
    g.add_argument("--moss-workflow", default=d.moss_workflow,
                   choices=("standard", "fast", "two-pass"),
                   help="MOSS SFT workflow: universal 25-step standard, 12-step semi-distilled fast, or experimental two-pass")
    g.add_argument("--prompt-style", default=d.prompt_style,
                   help="optional style prefix preset (off, custom, or a curated preset id)")
    g.add_argument("--prompt-prefix", default=d.prompt_prefix,
                   help="custom style prompt prefix used when --prompt-style=custom")
    g.add_argument("--cfg", type=float, default=d.cfg,
                   help="base guidance scale; 1 matches Krea 2 and skips standard "
                        "negative-conditioning evaluation")
    g.add_argument("--sampler", dest="sampler_name", default=d.sampler_name,
                   choices=sorted(sampling.SAMPLERS),
                   help="base sampler; all native finalist samplers are supported")
    g.add_argument("--scheduler", default=d.scheduler,
                   choices=sorted({name for backend in registered_descriptors() for name in backend.schedulers}),
                   help="base scheduler: beta, normal, sgm_uniform, simple, or moss (MOSS only)")


def _add_conditioning_enhancers_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--seed-variance-strength", type=float,
                   default=d.seed_variance_strength,
                   help="conditioning-noise strength as a multiple of its measured standard "
                        "deviation; 0 disables it")
    g.add_argument("--seed-variance-percent", type=float,
                   default=d.seed_variance_percent,
                   help="percentage of conditioning values or tokens to perturb")
    g.add_argument("--seed-variance-distribution",
                   default=d.seed_variance_distribution,
                   choices=sorted(enhancers.SEED_VARIANCE_DISTRIBUTIONS),
                   help="uniform or variance-matched gaussian conditioning noise")
    g.add_argument("--seed-variance-granularity",
                   default=d.seed_variance_granularity,
                   choices=sorted(enhancers.SEED_VARIANCE_GRANULARITIES),
                   help="perturb independent values or whole token vectors")
    g.add_argument("--seed-variance-mask-percent", type=float,
                   default=d.seed_variance_mask_percent,
                   help="percentage of real tokens protected from perturbation")
    g.add_argument("--seed-variance-mask-starts-at",
                   default=d.seed_variance_mask_starts_at,
                   choices=sorted(enhancers.SEED_VARIANCE_MASK_POSITIONS),
                   help="protect tokens at the beginning or end of the prompt")
    g.add_argument("--prompt-adherence-strength", type=float,
                   default=d.prompt_adherence_strength,
                   help="Krea 2 text-fusion enhancement from 0 (off) to 2")
    g.add_argument("--prompt-adherence-text-scale", type=float,
                   default=d.prompt_adherence_text_scale,
                   help="post-fusion text scale from 0.25 to 4")
    g.add_argument(
        "--negative-guidance-strength",
        type=float,
        default=d.negative_guidance_strength,
        help="negative-conditioning guidance strength; 0 disables",
    )
    g.add_argument(
        "--negative-guidance-steps",
        type=int,
        default=d.negative_guidance_steps,
        help="number of initial sampling steps that evaluate negative conditioning",
    )


def _add_identity_edit_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument(
        "--edit-subject-image",
        default=d.edit_subject_image,
        help="subject reference for identity editing; omitted disables edit mode",
    )
    g.add_argument(
        "--edit-scene-image",
        default=d.edit_scene_image,
        help="optional scene reference used before the subject reference",
    )
    g.add_argument("--edit-lora", dest="edit_lora_name",
                   default=d.edit_lora_name,
                   help="identity-edit adapter under model-root/loras")
    g.add_argument("--edit-lora-strength", type=float,
                   default=d.edit_lora_strength,
                   help="identity-edit adapter strength")
    g.add_argument(
        "--edit-subject-boost",
        type=float,
        default=d.edit_subject_boost,
        help="target-to-subject-reference attention multiplier",
    )
    g.add_argument(
        "--edit-scene-boost",
        type=float,
        default=d.edit_scene_boost,
        help="target-to-scene-reference multiplier in two-reference edits",
    )
    g.add_argument(
        "--edit-subject-boost-mask",
        default=d.edit_subject_boost_mask,
        help="optional grayscale region mask for the subject reference",
    )
    g.add_argument("--edit-grounding-px", type=int,
                   default=d.edit_grounding_px,
                   help="Qwen grounding longest-side cap; 0 keeps native resolution")
    g.add_argument("--edit-system-prompt", default=d.edit_system_prompt,
                   help="optional Qwen image-grounding system prompt override")
    g.add_argument("--edit-prompt-prefix", default=d.edit_prompt_prefix,
                   help="text prepended once to prompts while edit mode is enabled")


def _add_visual_relay_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument(
        "--visual-relay-mode",
        default=d.visual_relay_mode,
        choices=("off", "fast", "fidelity"),
        help="two-stage visual translation; fidelity adds Identity clean-latent",
    )
    g.add_argument(
        "--visual-relay-control",
        dest="visual_relay_control_name",
        default=d.visual_relay_control_name,
        help="Krea 2 depth ControlNet-LoRA under model-root/controlnet",
    )
    g.add_argument(
        "--visual-relay-depth-model",
        dest="visual_relay_depth_model_name",
        default=d.visual_relay_depth_model_name,
        help="Depth Anything snapshot directory under model-root/depth_anything",
    )
    g.add_argument(
        "--visual-relay-source-prefix",
        default=d.visual_relay_source_prefix,
        help="source-medium instructions prepended to the single user prompt",
    )
    g.add_argument(
        "--visual-relay-target-prefix",
        default=d.visual_relay_target_prefix,
        help="target-medium instructions prepended to the same user prompt",
    )
    g.add_argument(
        "--visual-relay-source-longest-side",
        type=int,
        default=d.visual_relay_source_longest_side,
        help="maximum source-intermediate side length",
    )
    g.add_argument(
        "--visual-relay-grounding-px",
        type=int,
        default=d.visual_relay_grounding_px,
        help="Qwen grounding longest-side cap for the source intermediate",
    )
    g.add_argument(
        "--visual-relay-grounding-system-prompt",
        default=d.visual_relay_grounding_system_prompt,
        help="Qwen system instruction for target-medium grounding",
    )
    g.add_argument(
        "--visual-relay-depth-strength",
        type=float,
        default=d.visual_relay_depth_strength,
        help="depth ControlNet-LoRA strength",
    )
    g.add_argument(
        "--visual-relay-clean-reference-boost",
        type=float,
        default=d.visual_relay_clean_reference_boost,
        help="fidelity-mode attention multiplier for the clean source latent",
    )


def _add_models_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--model-root", default=d.model_root,
                   help="absolute root containing diffusion_models, text_encoders, "
                        "vae, loras, upscale_models, and SEEDVR2")
    g.add_argument(
        "--dit-model",
        dest="dit_model_name",
        default=d.dit_model_name,
        help="Krea 2 checkpoint under model-root/diffusion_models",
    )
    g.add_argument(
        "--text-encoder-model",
        dest="text_encoder_model_name",
        default=d.text_encoder_model_name,
        help="Qwen text encoder under model-root/text_encoders",
    )
    g.add_argument("--vae", dest="vae_name", default=d.vae_name,
                   help="Qwen Image VAE used for encoding under model-root/vae")
    g.add_argument(
        "--decode-vae",
        dest="decode_vae_name",
        default=d.decode_vae_name,
        help="VAE used for final image decoding under model-root/vae",
    )
    g.add_argument(
        "--vae-degrid",
        action=argparse.BooleanOptionalAction,
        default=d.vae_degrid,
        help="suppress the faint 2px Nyquist grid left by Wan/Qwen-Image VAE decodes",
    )
    g.add_argument("--fp8-backend", default=d.fp8_backend,
                   choices=WEIGHT_ONLY_FP8_BACKENDS,
                   help="Krea2 DiT/Qwen weight-only FP8 execution: auto uses "
                        "native FP8 on supported GPUs and compute-dtype "
                        "conversion elsewhere")
    g.add_argument("--int8-backend", default=d.int8_backend,
                   choices=INT8_BACKENDS,
                   help="INT8 ConvRot execution: auto uses optimized W8A8 kernels "
                        "when supported and compute-dtype conversion elsewhere")
    g.add_argument(
        "--add-lora", dest="loras", action=_AppendLoRA, nargs=2,
        metavar=("FILE", "STRENGTH"), default=None,
        help="LoRAs under model-root/loras; add entries with individual strengths",
    )
    g.add_argument("--upscale-model", dest="upscale_model_name",
                   default=d.upscale_model_name,
                   help="model under model-root/upscale_models used by tiled redraw")


def _add_tiled_redraw_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--tiled-redraw-upscale-by", type=float, default=d.tiled_redraw_upscale_by,
                   help="tiled redraw output scale relative to the base image")
    g.add_argument("--tiled-redraw-seed", type=_seed_argument, default="random",
                   help="integer seed or 'random' (chosen once at startup)")
    g.add_argument("--tiled-redraw-steps", type=int, default=d.tiled_redraw_steps,
                   help="diffusion steps per redraw tile")
    g.add_argument("--tiled-redraw-sampler", dest="tiled_redraw_sampler_name",
                   default=d.tiled_redraw_sampler_name, choices=sorted(sampling.SAMPLERS),
                   help="upscale sampler; all native finalist samplers are supported")
    g.add_argument("--tiled-redraw-scheduler", default=d.tiled_redraw_scheduler,
                   choices=sorted(sampling.SCHEDULERS),
                   help="upscale scheduler: beta, normal, sgm_uniform, or simple")
    g.add_argument("--tiled-redraw-denoise", type=float, default=d.tiled_redraw_denoise,
                   help="tile denoise strength from 0 to 1; higher values alter more detail")
    g.add_argument(
        "--tiled-redraw-traversal",
        default=d.tiled_redraw_traversal,
        choices=["checkerboard", "linear", "disabled"],
        help="tile traversal order; disabled performs only the initial whole-image upscale",
    )


def _add_colormatch_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--no-color-match", dest="run_color_match", action="store_false",
                   default=d.run_color_match,
                   help="skip the standalone ColorMatch stage")
    g.add_argument("--color-match-method", default=d.color_match_method,
                   choices=color_match.METHODS,
                   help="color transfer: default, hm, reinhard, mvgd, mkl, "
                        "hm-mvgd-hm, or hm-mkl-hm")
    g.add_argument("--color-match-strength", type=float, default=d.color_match_strength,
                   help="transfer strength from 0 (off) to 1 (full)")


def _add_seedvr2_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--seedvr2-resolution", type=int, default=d.seedvr2.resolution,
                   help="target short-edge pixels; aspect ratio is preserved")
    g.add_argument("--seedvr2-max-resolution", type=int, default=d.seedvr2.max_resolution,
                   help="long-edge pixel cap used to limit VRAM")
    g.add_argument("--seedvr2-seed", type=_seed_argument, default="random",
                   help="32-bit integer seed or 'random' (chosen once at startup)")
    g.add_argument("--seedvr2-model", default=d.seedvr2.dit_model,
                   help="SeedVR2 DiT checkpoint under model-root/SEEDVR2")
    g.add_argument("--seedvr2-fp8-backend", default=d.seedvr2.fp8_backend,
                   choices=FP8_BACKENDS,
                   help="mixed-FP8 execution: auto selects native FP8 on CUDA "
                        "capability 8.9+, otherwise conversion when memory safely "
                        "fits it and Marlin as the lower-memory fallback")
    g.add_argument("--seedvr2-color-correction", default=d.seedvr2.color_correction,
                   choices=["none", "wavelet", "adain", "lab"],
                   help="SeedVR2-internal correction: none, wavelet, adain, or lab")
    g.add_argument("--seedvr2-degrid", action=argparse.BooleanOptionalAction,
                   default=d.seedvr2.degrid,
                   help="suppress residual 2px Nyquist micro-grid on SeedVR2 / spatial upscaler outputs")


def _add_upscale_blend_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--no-blend", dest="run_blend", action="store_false",
                   default=d.run_blend,
                   help="skip the separate model-upscale/Lanczos/blend stage")
    g.add_argument("--blend-upscale-model", dest="blend_upscale_model_name",
                   default=d.blend_upscale_model_name,
                   help="model under model-root/upscale_models used only by final blend")
    g.add_argument("--blend-refiner-model", dest="blend_refiner_model_name",
                   default=d.blend_refiner_model_name,
                   help="optional 1x model applied to the resized blend reference; "
                        "use an empty string to disable")
    g.add_argument("--blend-factor", type=float, default=d.blend_factor,
                   help="blend strength from 0 to 1")
    g.add_argument("--blend-mode", default=d.blend_mode, choices=blend.MODES,
                   help="normal, multiply, screen, overlay, soft_light, or difference")


def _add_model_upscale_and_dlss_5_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--run-model-upscale", action="store_true",
                   default=d.run_model_upscale,
                   help="direct model upscale without diffusion redraw or SeedVR2")
    g.add_argument("--model-upscale-model", dest="model_upscale_name",
                   default=d.model_upscale_name,
                   help="direct upscaler under model-root/upscale_models")
    g.add_argument("--model-upscale-resolution", type=int,
                   default=d.model_upscale_resolution,
                   help="direct upscale output longest side (64 to 4096)")
    g.add_argument("--run-dlss5", action="store_true", default=d.run_dlss5,
                   help="apply DLSS5NR same-resolution enhancement")
    g.add_argument("--dlss5-position", choices=dlss5.POSITIONS, default=d.dlss5_position,
                   help="run DLSS5NR before upscaling or after all processing (default: final)")
    g.add_argument("--dlss5-intensity", type=float, default=d.dlss5_intensity,
                   help="DLSS5NR residual strength from 0 to 2")
    g.add_argument("--dlss5-style", type=int, choices=(0, 1, 2), default=d.dlss5_style,
                   help="DLSS5NR learned style index (0, 1, or 2)")
    g.add_argument("--dlss5-tone", type=float, default=d.dlss5_tone,
                   help="DLSS5NR tone conditioning from 0 to 2; bright-natural uses 1.5")
    g.add_argument("--dlss5-structure", type=float, default=d.dlss5_structure,
                   help="DLSS5NR structure conditioning from 0 to 2")
    g.add_argument("--dlss5-skin", type=float, default=d.dlss5_skin,
                   help="DLSS5NR skin response from -1 (automatic) to 2; not exposure")
    g.add_argument("--dlss5-auto-mask", action=argparse.BooleanOptionalAction,
                   default=d.dlss5_auto_mask, help="automatic DLSS5NR mask conditioning")
    g.add_argument("--dlss5-seed", default=d.dlss5_seed,
                   help="DLSS5NR uint32 seed; 'generation' follows the generation seed")


def _add_output_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument(
        "--final-cleanup",
        dest="run_final_cleanup",
        action="store_true",
        default=d.run_final_cleanup,
        help="suppress low-contrast artifacts while protecting structural edges",
    )
    g.add_argument(
        "--final-cleanup-strength",
        type=float,
        default=d.final_cleanup_strength,
        help="edge-aware cleanup strength from 0 to 1",
    )
    g.add_argument(
        "--restoration-mode",
        choices=restoration.MODES,
        default=d.restoration_mode,
        help="same-resolution restoration mode",
    )
    g.add_argument(
        "--restoration-strength",
        type=float,
        default=d.restoration_strength,
        help="restoration blend strength from 0 to 1",
    )
    g.add_argument(
        "--tonal-balance",
        dest="run_tonal_balance",
        action="store_true",
        default=d.run_tonal_balance,
        help="expand tonal range and correct a conservative global color cast",
    )
    g.add_argument(
        "--tonal-balance-black-percentile",
        type=float,
        default=d.tonal_balance_black_percentile,
        help="per-image perceptual percentile mapped to black (0 to 5)",
    )
    g.add_argument(
        "--tonal-balance-white-percentile",
        type=float,
        default=d.tonal_balance_white_percentile,
        help="per-image perceptual percentile mapped to white (95 to 100)",
    )
    g.add_argument(
        "--tonal-balance-neutral-strength",
        type=float,
        default=d.tonal_balance_neutral_strength,
        help="neutral color-cast correction strength from 0 to 1",
    )
    g.add_argument("--state-dir", default=d.state_dir,
                   help="persistent queue, progress, and process-lock directory")
    g.add_argument("--media-dir", default="media",
                   help="single media root; source, jobs, idle, and evaluations use separate subdirectories")
    g.add_argument("--filename", default=d.filename,
                   help="filename template; supports %%time, %%date, %%width, %%height, %%counter")
    g.add_argument("--subdir", default=d.subdir,
                   help="subdirectory below media-dir/source; supports %%hostname; empty writes to the source root")
    g.add_argument("--extension", default=d.extension,
                   choices=["png", "jpg", "jpeg", "webp"],
                   help="output image format: png, jpg, jpeg, or webp")
    g.add_argument("--quality", type=int, default=d.quality,
                   help="JPEG/WebP quality from 1 to 100")
    g.add_argument("--save-intermediates", action="store_true",
                   help="also write the base / tiled redraw / ColorMatch / SeedVR2 stages")
    g.add_argument("--no-save", dest="save", action="store_false",
                   help="do not write files; incompatible with resumable batch/service mode")


def _add_http_service_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--service-mode", action="store_true",
                   help="serve the loopback monitoring and image-management API")
    g.add_argument("--api-host", default=d.api_host,
                   help="loopback IP address used by the HTTP API")
    g.add_argument("--api-port", type=int, default=d.api_port,
                   help="TCP port used by the HTTP API")
    g.add_argument(
        "--no-mcp",
        dest="mcp_enabled",
        action="store_false",
        default=d.mcp_enabled,
        help="disable the first-party Streamable HTTP MCP endpoint",
    )
    g.add_argument(
        "--mcp-host",
        default=d.mcp_host,
        help="loopback IP address used by the MCP endpoint",
    )
    g.add_argument(
        "--mcp-port",
        type=int,
        default=d.mcp_port,
        help="TCP port used by the Streamable HTTP MCP endpoint",
    )
    g.add_argument(
        # Compatibility tombstone for the pre-inline-image MCP prototype.
        "--mcp-public-base-url",
        default=None,
        help=argparse.SUPPRESS,
    )


def _add_anatomy_review_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--anatomy-review", action="store_true",
                   help="review the base render with the vision model and "
                        "retry or abort when anatomy is clearly broken")
    g.add_argument("--anatomy-review-attempts", type=int,
                   default=d.anatomy_review_attempts,
                   help="base renders to try before giving up; 1 gates without "
                        "retrying")
    g.add_argument("--anatomy-review-on-reject",
                   default=d.anatomy_review_on_reject,
                   choices=sorted(ANATOMY_ON_REJECT_ACTIONS),
                   help="what to do once every attempt was flagged")
    g.add_argument("--anatomy-review-grounding-px", type=int,
                   default=d.anatomy_review_grounding_px,
                   help="longest edge the reviewed image is resized to")
    g.add_argument("--anatomy-review-max-new-tokens", type=int,
                   default=d.anatomy_review_max_new_tokens,
                   help="token budget for each review pass")
    g.add_argument("--anatomy-review-instruction",
                   default=d.anatomy_review_instruction,
                   help="instruction sent to the vision model for each review")
    g.add_argument("--no-anatomy-review-head-match",
                   dest="anatomy_review_head_match", action="store_false",
                   default=d.anatomy_review_head_match,
                   help="skip the multi-view vote that catches a head grossly "
                        "mismatched to its body")


def _add_stages_runtime_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--no-tiled-redraw", dest="run_tiled_redraw", action="store_false",
                   default=d.run_tiled_redraw,
                   help="skip tiled redraw")
    g.add_argument("--no-seedvr2", dest="run_seedvr2", action="store_false",
                   default=d.run_seedvr2,
                   help="skip the SeedVR2 upscaler (and the blend)")
    g.add_argument("--device", default=d.device,
                   help="PyTorch device; use cuda for the supported production path")
    g.add_argument("--dtype", default="bfloat16", choices=sorted(DTYPES),
                   help="model compute precision; keep bfloat16 unless debugging "
                        "or using hardware without bfloat16 support")
    g.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                   help="minimum severity written to the console and log file")
    g.add_argument("--log-file", default=None,
                   help="optional rotating log file (10 MiB, five backups)")
    g.add_argument("--verbose", "-v", action="store_true",
                   help="enable DEBUG logging, overriding log-level")


# Settings sections in the order --help, the generated TOML template, and
# the effective-config report list them.
_CONFIG_OPTION_GROUPS: tuple[
    tuple[str, Callable[[argparse._ArgumentGroup, WorkflowConfig], None]], ...
] = (
    ("pipeline profile", _add_pipeline_profile_options),
    ("input mode", _add_input_mode_options),
    ("idle generation", _add_idle_generation_options),
    ("resolution", _add_resolution_options),
    ("sampling", _add_sampling_options),
    ("conditioning enhancers", _add_conditioning_enhancers_options),
    ("Identity edit", _add_identity_edit_options),
    ("visual relay", _add_visual_relay_options),
    ("models", _add_models_options),
    ("Tiled redraw", _add_tiled_redraw_options),
    ("ColorMatch", _add_colormatch_options),
    ("SeedVR2", _add_seedvr2_options),
    ("Upscale blend", _add_upscale_blend_options),
    ("Model upscale and DLSS 5", _add_model_upscale_and_dlss_5_options),
    ("output", _add_output_options),
    ("HTTP service", _add_http_service_options),
    ("anatomy review", _add_anatomy_review_options),
    ("stages / runtime", _add_stages_runtime_options),
)


def build_config_parser() -> argparse.ArgumentParser:
    """Build the internal parser that defines TOML settings and defaults."""
    p = argparse.ArgumentParser(
        prog="imago",
        add_help=False,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    d = WorkflowConfig()
    for title, add_options in _CONFIG_OPTION_GROUPS:
        add_options(p.add_argument_group(title), d)
    return p


def build_parser() -> argparse.ArgumentParser:
    """Build the public command-line interface."""
    p = argparse.ArgumentParser(
        prog="imago",
        description="Standalone Krea 2 image-generation and upscaling pipeline.",
    )
    p.add_argument(
        "--config",
        "-c",
        default=None,
        metavar="FILE",
        help="TOML generation configuration",
    )
    action = p.add_mutually_exclusive_group()
    action.add_argument(
        "--generate-config",
        nargs="?",
        const="imago.toml",
        default=None,
        metavar="FILE",
        help="write a complete default TOML config and exit "
             "(default file: imago.toml)",
    )
    action.add_argument(
        "--prompt",
        "-p",
        default=None,
        help="generate this prompt once, ignoring the configured source or theme",
    )
    action.add_argument("--backup", metavar="DIR", help="back up configuration, durable state, and favorited originals")
    action.add_argument("--restore-backup", metavar="DIR", help="restore a backup while the service is stopped")
    action.add_argument(
        "--reset-status",
        action="store_true",
        help="clear completion state for the configured source or theme and exit",
    )
    action.add_argument(
        "--list-profiles",
        action="store_true",
        help="list packaged pipeline profiles and exit",
    )
    action.add_argument(
        "--show-profile",
        metavar="NAME",
        help="show the latest packaged revision of a pipeline profile and exit",
    )
    action.add_argument(
        "--show-effective-config",
        action="store_true",
        help="print the fully merged configuration and exit",
    )
    action.add_argument(
        "--apply-profile",
        metavar="NAME",
        help="atomically apply the latest profile revision to --config and exit",
    )
    action.add_argument(
        "--upgrade-profile",
        action="store_true",
        help="upgrade the configured profile to its latest revision and exit",
    )
    p.add_argument(
        "--negative-prompt",
        default=argparse.SUPPRESS,
        help="override the configured global negative prompt",
    )
    identity = p.add_mutually_exclusive_group()
    identity.add_argument(
        "--identity-reference",
        metavar="FILE",
        help="enable Identity Edit with this subject reference while applying a profile",
    )
    identity.add_argument(
        "--enable-identity-edit",
        action="store_true",
        help="enable Identity Edit using the configured edit-subject-image",
    )
    identity.add_argument(
        "--disable-identity-edit",
        action="store_true",
        help="disable Identity Edit while preserving configured reference paths",
    )
    p.add_argument(
        "--keep-pipeline-overrides",
        action="store_true",
        help="retain [pipeline-overrides] while applying or upgrading a profile",
    )
    return p


def _resolve_media_dir(args: argparse.Namespace) -> None:
    if not isinstance(args.media_dir, str) or not args.media_dir.strip():
        raise SystemExit("media-dir must be a non-empty directory")
    if any(character in args.media_dir for character in "\0\r\n"):
        raise SystemExit("media-dir contains an invalid character")
    media = Path(args.media_dir).expanduser()
    media_root = media.resolve()
    if media_root == Path(media_root.anchor):
        raise SystemExit("media-dir must not be the filesystem root")
    state_root = Path(args.state_dir).expanduser().resolve()
    if (
        media_root == state_root
        or media_root.is_relative_to(state_root)
        or state_root.is_relative_to(media_root)
    ):
        raise SystemExit("media-dir and state-dir must not overlap")
    args.output_dir = os.fspath(media / "source")
    args.job_output_dir = os.fspath(media / "jobs")
    args.idle_output_dir = os.fspath(media / "idle")
    args.probe_output_dir = os.fspath(media / "evaluations")


def config_from_args(args: argparse.Namespace) -> WorkflowConfig:
    _resolve_media_dir(args)
    defaults = WorkflowConfig()
    profile = get_profile(args.pipeline_profile, args.profile_revision)
    if args.identity_edit and not args.edit_subject_image:
        raise SystemExit("identity-edit requires edit-subject-image")
    try:
        model_root = loaders.normalize_model_root(args.model_root)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    parsed_loras = _parse_lora_config(args.loras)
    if parsed_loras is None:
        loras = list(defaults.loras)
        lora_trigger_buckets = defaults.lora_trigger_buckets
    else:
        loras, lora_trigger_buckets = parsed_loras
    sampler_name = _require_choice(args.sampler_name, sampling.SAMPLERS, "sampler")
    scheduler = _require_choice(
        args.scheduler,
        {name for backend in registered_descriptors() for name in backend.schedulers},
        "scheduler",
    )
    tiled_redraw_sampler = _require_choice(
        args.tiled_redraw_sampler_name, sampling.SAMPLERS, "tiled-redraw-sampler"
    )
    tiled_redraw_scheduler = _require_choice(
        args.tiled_redraw_scheduler, sampling.SCHEDULERS, "tiled-redraw-scheduler"
    )
    color_method = _require_choice(
        args.color_match_method, color_match.METHODS, "color-match-method"
    )
    color_strength = _unit_float(args.color_match_strength, "color-match-strength")
    blend_mode = _require_choice(args.blend_mode, blend.MODES, "blend-mode")
    blend_factor = _unit_float(args.blend_factor, "blend-factor")
    final_cleanup_strength = _unit_float(
        args.final_cleanup_strength,
        "final-cleanup-strength",
    )
    restoration_strength = _unit_float(
        args.restoration_strength,
        "restoration-strength",
    )
    dtype_name = _require_choice(args.dtype, DTYPES, "dtype")
    seedvr2 = SeedVR2Config(
        dit_model=args.seedvr2_model,
        fp8_backend=args.seedvr2_fp8_backend,
        model_dir=os.path.join(model_root, "SEEDVR2"),
        seed=_resolve_seed(args.seedvr2_seed, "seedvr2-seed", MAX_SEEDVR2),
        resolution=args.seedvr2_resolution,
        max_resolution=args.seedvr2_max_resolution,
        color_correction=args.seedvr2_color_correction,
        degrid=args.seedvr2_degrid,
        device=args.device,
        dtype=dtype_name,
    )
    cfg = WorkflowConfig(
        config_schema=args.config_schema,
        pipeline_profile=args.pipeline_profile,
        profile_revision=args.profile_revision,
        enhancement_preset=profile.enhancement_preset,
        enhancement_revision=profile.enhancement_revision,
        default_recipe_id=args.default_recipe_id,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        prompt_style=args.prompt_style,
        prompt_prefix=args.prompt_prefix,
        theme_system_prompt=args.theme_system_prompt,
        model_root=model_root,
        dit_model_name=args.dit_model_name,
        text_encoder_model_name=args.text_encoder_model_name,
        vae_name=args.vae_name,
        decode_vae_name=args.decode_vae_name,
        vae_degrid=args.vae_degrid,
        fp8_backend=args.fp8_backend,
        int8_backend=args.int8_backend,
        loras=loras,
        lora_trigger_buckets=lora_trigger_buckets,
        upscale_model_name=args.upscale_model_name,
        blend_upscale_model_name=args.blend_upscale_model_name,
        blend_refiner_model_name=args.blend_refiner_model_name or None,
        aspect_ratio=args.aspect_ratio,
        megapixels=args.megapixels,
        multiple_of=args.multiple_of,
        batch_size=args.batch_size,
        width=args.width,
        height=args.height,
        seed=_resolve_seed(args.seed, "seed"),
        performance_mode=args.performance_mode,
        acceleration_mode=args.acceleration_mode,
        variation_mode=args.variation_mode,
        moss_workflow=args.moss_workflow,
        steps=args.steps,
        cfg=args.cfg,
        sampler_name=sampler_name,
        scheduler=scheduler,
        seed_variance_strength=args.seed_variance_strength,
        seed_variance_percent=args.seed_variance_percent,
        seed_variance_distribution=args.seed_variance_distribution,
        seed_variance_granularity=args.seed_variance_granularity,
        seed_variance_mask_percent=args.seed_variance_mask_percent,
        seed_variance_mask_starts_at=args.seed_variance_mask_starts_at,
        prompt_adherence_strength=args.prompt_adherence_strength,
        prompt_adherence_text_scale=args.prompt_adherence_text_scale,
        negative_guidance_strength=args.negative_guidance_strength,
        negative_guidance_steps=args.negative_guidance_steps,
        edit_subject_image=(
            args.edit_subject_image if args.identity_edit else None
        ),
        edit_scene_image=(
            args.edit_scene_image if args.identity_edit else None
        ),
        edit_lora_name=args.edit_lora_name,
        edit_lora_strength=args.edit_lora_strength,
        edit_subject_boost=args.edit_subject_boost,
        edit_scene_boost=args.edit_scene_boost,
        edit_subject_boost_mask=args.edit_subject_boost_mask,
        edit_grounding_px=args.edit_grounding_px,
        edit_system_prompt=args.edit_system_prompt,
        edit_prompt_prefix=args.edit_prompt_prefix,
        visual_relay_mode=args.visual_relay_mode,
        visual_relay_control_name=args.visual_relay_control_name,
        visual_relay_depth_model_name=args.visual_relay_depth_model_name,
        visual_relay_source_prefix=args.visual_relay_source_prefix,
        visual_relay_target_prefix=args.visual_relay_target_prefix,
        visual_relay_source_longest_side=args.visual_relay_source_longest_side,
        visual_relay_grounding_px=args.visual_relay_grounding_px,
        visual_relay_grounding_system_prompt=(
            args.visual_relay_grounding_system_prompt
        ),
        visual_relay_depth_strength=args.visual_relay_depth_strength,
        visual_relay_clean_reference_boost=(
            args.visual_relay_clean_reference_boost
        ),
        tiled_redraw_seed=_resolve_seed(args.tiled_redraw_seed, "tiled-redraw-seed"),
        tiled_redraw_steps=args.tiled_redraw_steps,
        tiled_redraw_sampler_name=tiled_redraw_sampler,
        tiled_redraw_scheduler=tiled_redraw_scheduler,
        tiled_redraw_denoise=args.tiled_redraw_denoise,
        tiled_redraw_upscale_by=args.tiled_redraw_upscale_by,
        tiled_redraw_traversal=args.tiled_redraw_traversal,
        color_match_method=color_method,
        color_match_strength=color_strength,
        run_color_match=args.run_color_match,
        seedvr2=seedvr2,
        blend_factor=blend_factor,
        blend_mode=blend_mode,
        run_final_cleanup=args.run_final_cleanup,
        run_model_upscale=args.run_model_upscale,
        model_upscale_name=args.model_upscale_name,
        model_upscale_resolution=args.model_upscale_resolution,
        run_dlss5=args.run_dlss5,
        dlss5_position=args.dlss5_position,
        dlss5_intensity=args.dlss5_intensity,
        dlss5_style=args.dlss5_style,
        dlss5_tone=args.dlss5_tone,
        dlss5_structure=args.dlss5_structure,
        dlss5_skin=args.dlss5_skin,
        dlss5_auto_mask=args.dlss5_auto_mask,
        dlss5_seed=dlss5.parse_seed(args.dlss5_seed),
        final_cleanup_strength=final_cleanup_strength,
        restoration_mode=args.restoration_mode,
        restoration_strength=restoration_strength,
        run_tonal_balance=args.run_tonal_balance,
        tonal_balance_black_percentile=args.tonal_balance_black_percentile,
        tonal_balance_white_percentile=args.tonal_balance_white_percentile,
        tonal_balance_neutral_strength=args.tonal_balance_neutral_strength,
        state_dir=args.state_dir,
        output_dir=args.output_dir,
        job_output_dir=args.job_output_dir,
        filename=args.filename,
        subdir=args.subdir,
        extension=args.extension,
        quality=args.quality,
        save_intermediates=args.save_intermediates,
        service_mode=args.service_mode,
        api_host=args.api_host,
        api_port=args.api_port,
        mcp_enabled=args.mcp_enabled,
        mcp_host=args.mcp_host,
        mcp_port=args.mcp_port,
        anatomy_review=args.anatomy_review,
        anatomy_review_attempts=args.anatomy_review_attempts,
        anatomy_review_on_reject=args.anatomy_review_on_reject,
        anatomy_review_grounding_px=args.anatomy_review_grounding_px,
        anatomy_review_max_new_tokens=args.anatomy_review_max_new_tokens,
        anatomy_review_instruction=args.anatomy_review_instruction,
        anatomy_review_head_match=args.anatomy_review_head_match,
        run_tiled_redraw=args.run_tiled_redraw,
        run_seedvr2=args.run_seedvr2,
        run_blend=args.run_blend,
        save=args.save,
        device=args.device,
        dtype=DTYPES[dtype_name],
    )
    try:
        validate_settings(cfg)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    return cfg


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the small public CLI and merge it over the TOML-backed defaults."""
    cli_args = build_parser().parse_args(argv)
    if (
        cli_args.list_profiles
        or cli_args.show_profile
        or cli_args.apply_profile
        or cli_args.upgrade_profile
        or cli_args.identity_reference
        or cli_args.enable_identity_edit
        or cli_args.disable_identity_edit
    ):
        return cli_args
    settings_parser = build_config_parser()
    if cli_args.config and not cli_args.generate_config:
        if cli_args.restore_backup:
            if Path(cli_args.config).exists():
                try:
                    configured = load_config(
                        cli_args.config,
                        config_options(settings_parser),
                    )
                    settings_parser.set_defaults(**configured)
                except (OSError, ValueError, SystemExit):
                    cli_args._restore_config_unreadable = True
        else:
            configured = load_config(
                cli_args.config,
                config_options(settings_parser),
            )
            settings_parser.set_defaults(**configured)
    args = settings_parser.parse_args([])
    vars(args).update(vars(cli_args))
    _resolve_media_dir(args)
    return args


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
    if writer is None:
        return frozenset()
    sources = getattr(writer, "pending_sources", None)
    if sources is not None:
        return frozenset(sources)
    single = getattr(writer, "pending_source", None)
    return frozenset((single,)) if single is not None else frozenset()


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
        if isinstance(exc, (PipelineOutOfMemoryError, torch.cuda.OutOfMemoryError)):
            logger.error("%s job %s ran out of CUDA memory: %s", source, job.job_id, exc)
        elif isinstance(exc, AnatomyReviewRejected):
            logger.info("%s job %s rejected: %s", source, job.job_id, exc)
        else:
            logger.exception("%s job %s failed", source, job.job_id)

    try:
        render_base = (
            replace(cfg, job_output_dir=os.fspath(job_output_dir))
            if job_output_dir is not None
            else cfg
        )
        render_cfg = job.render_config(render_base)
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
        snapshot._generation_recipe_uses_random_seed = getattr(
            cfg,
            "_generation_recipe_uses_random_seed",
            False,
        )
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
            parsed = _parse_lora_config(value)
            if parsed is None:
                raise RuntimeError(f"profile {profile.name!r} has no LoRA definition")
            updates["loras"], updates["lora_trigger_buckets"] = parsed
        elif destination in seedvr_destinations:
            seedvr_updates[seedvr_destinations[destination]] = value
        else:
            updates[destination] = value
    return replace(
        cfg.without_identity_references(),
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
                seed=(current_cfg.seedvr2.seed + offset) & MAX_SEEDVR2,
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
                elif isinstance(exc, AnatomyReviewRejected):
                    queue.reject(prompt, str(exc))
                    _fail_runtime(runtime, exc, token)
                    if runtime is not None:
                        _update_source_status(queue, runtime)
                    logger.info("source prompt %s:%d rejected: %s", prompt.file, prompt.line, exc)
                else:
                    if runtime is not None:
                        runtime.fail(exc)
                    if stop_event is not None:
                        stop_event.set()
                    logger.exception("source prompt %s:%d could not be saved", prompt.file, prompt.line)

            _after_render(result, saved, failed)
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
        except AnatomyReviewRejected as exc:
            queue.reject(prompt, str(exc))
            if runtime is not None:
                runtime.job_failed(exc)
                _update_source_status(queue, runtime)
            logger.info(
                "source prompt %s:%d rejected: %s",
                prompt.file,
                prompt.line,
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
        migrate_revisionless=getattr(
            initial_cfg,
            "_generation_recipe_uses_random_seed",
            False,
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
                seed=(theme_cfg.seedvr2.seed + index) & MAX_SEEDVR2,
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

    mode = _require_choice(args.prompt_mode, {"source", "theme"}, "prompt-mode")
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
    return _resolve_seed(args.idle_prompt_seed, "idle-prompt-seed")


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
        roots = manifest.get("roots", {})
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
                "identity_edit_layer": identity_edit_values(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _run_profile_update(args: argparse.Namespace, identity_update: bool) -> int:
    """Apply or upgrade a packaged pipeline profile (and the Identity Edit
    layer) in the config file, restoring it if the merged result is invalid."""
    if not args.config:
        raise SystemExit("profile updates require --config FILE")
    profile_name = args.apply_profile
    configured_profile = None
    configured_revision = None
    if args.upgrade_profile or identity_update and not args.apply_profile:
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
            if not identity_update:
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
        identity_reference=args.identity_reference,
        enable_identity_edit=args.enable_identity_edit,
        disable_identity_edit=args.disable_identity_edit,
        keep_overrides=(
            args.keep_pipeline_overrides
            or bool(args.upgrade_profile)
            or identity_update and not args.apply_profile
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
        f"applied {result.profile}@{result.revision} "
        f"(identity-edit={'on' if result.identity_edit else 'off'}) "
        f"to {result.path}"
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
            labels=LabelStore(cfg.state_dir),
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
    _migrate_legacy_idle_jobs(submitted_jobs, idle_queue)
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
    identity_update = bool(
        args.identity_reference
        or args.enable_identity_edit
        or args.disable_identity_edit
    )
    if args.apply_profile or args.upgrade_profile or identity_update:
        return _run_profile_update(args, identity_update)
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
    except PipelineOutOfMemoryError as exc:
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
        jobs.SubmittedJobSchemaError,
        DeviceConfigurationError,
        OSError,
        sqlite3.DatabaseError,
        ValueError,
    ) as exc:
        logger.error("%s", exc, exc_info=logger.isEnabledFor(logging.DEBUG))
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
