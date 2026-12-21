"""Durable FIFO queue for prompts submitted to the local service."""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import re
import secrets
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import torch
from safetensors import SafetensorError

from . import dlss5 as dlss5_runtime, loaders, restoration, visual_relay
from .identity_references import InvalidIdentityReference
from .output_paths import COMPARISON_OUTPUT_DIRECTORY, IDLE_OUTPUT_DIRECTORY
from .planning import (
    ACCELERATION_MODES,
    PROGRAM_SCHEMA,
    PERFORMANCE_MODES,
    VARIATION_MODES,
    resolve_execution_plan,
)
from .profiles import (
    enhancement_preset_names,
    get_enhancement_preset,
    resolve_enhancement_preset,
)
from .resolution import expected_output_dimensions
from .seedvr2 import SeedVR2Config
from .state import resolve_sqlite_state
from .validation import (
    validate_enhancement_models,
    validate_identity_edit_models,
    validate_settings,
    validate_style_reference_models,
    validate_structure_control_models,
    validate_visual_relay_models,
)
from .workflow import (
    MAX_PROMPT_LENGTH,
    LoraTriggerBucket,
    WorkflowConfig,
)

logger = logging.getLogger(__name__)

SUBMITTED_JOB_QUEUE_DATABASE_NAME = (
    ".imago-submitted-job-queue.sqlite3"
)
IDLE_JOB_QUEUE_DATABASE_NAME = ".imago-idle-job-queue.sqlite3"
JOB_DISPATCH_LOCK = threading.RLock()
JOB_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
MAX_PROMPT_CHARS = MAX_PROMPT_LENGTH
MAX_ERROR_CHARS = 4_000
FINISHED_JOB_STATES = frozenset({"succeeded", "failed", "cancelled"})
FINISHED_JOB_JSON_CACHE_SIZE = 512
MAX_JOB_ATTEMPTS = 3
MAX_JOB_DIMENSION = 4_096
MAX_JOB_PIXELS = 16_777_216
MAX_JOB_STEPS = 100
MAX_JOB_SUBDIR_CHARS = 1_024
MAX_JOB_LORAS = 16
MAX_JOB_LORA_STRENGTH = 10.0
MAX_IDENTITY_PIXELS = 2_000_000
JOB_REQUEST_SCHEMA_VERSION = 16
JOB_REQUEST_FIELDS = frozenset(
    {
        "prompt",
        "params",
        "enhancement",
        "identity",
        "control",
        "style_reference",
        "edit",
        "output",
        "draft",
        "promote",
    }
)
JOB_PARAMETER_NAMES = frozenset(
    {
        "seed",
        "performance_mode",
        "acceleration_mode",
        "variation_mode",
        "moss_workflow",
        "workflow",
        "width",
        "height",
        "steps",
        "model",
        "decode_vae",
        "vae_degrid",
        "negative_prompt",
        "negative_guidance_strength",
        "negative_guidance_steps",
        "cfg",
        "sampler",
        "scheduler",
        "anatomy_review",
        "visual_relay_mode",
        "visual_relay_source_prefix",
        "visual_relay_target_prefix",
        "final_cleanup",
        "final_cleanup_strength",
        "restoration_mode",
        "restoration_strength",
        "tonal_balance",
        "prompt_style",
        "prompt_prefix",
        "loras",
    }
)
_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def _uses_legacy_snapshot_semantics(
    schema_version: int | None,
) -> bool:
    return schema_version not in {
        11,
        12,
        13,
        14,
        15,
        JOB_REQUEST_SCHEMA_VERSION,
    }


class InvalidJobRequest(ValueError):
    """Raised when a submitted job request is invalid."""


class JobNotFoundError(LookupError):
    """Raised when a submitted job ID does not exist."""


class JobNotCancellableError(RuntimeError):
    """Raised when a submitted job has left the queue and cannot be cancelled."""


class SubmittedJobSchemaError(RuntimeError):
    """Raised when durable submitted-job state has an unsupported schema."""


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidJobRequest(f"params.{name} must be an integer")
    return value


def _number(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise InvalidJobRequest(f"params.{name} must be a finite number")
    return float(value)


def _boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise InvalidJobRequest(f"{name} must be a boolean")
    return value


def _text(
    value: object,
    name: str,
    *,
    allow_empty: bool = False,
) -> str:
    if not isinstance(value, str):
        raise InvalidJobRequest(f"{name} must be a string")
    normalized = value.strip()
    if not normalized and not allow_empty:
        raise InvalidJobRequest(f"{name} must not be empty")
    try:
        normalized.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise InvalidJobRequest(f"{name} must contain valid Unicode") from exc
    return normalized


def _model_id(
    value: object,
    name: str = "params.model",
    *,
    allow_subdirectories: bool = False,
    max_parts: int | None = None,
) -> str:
    model = _text(value, name)
    parts = model.split("/")
    limit = max_parts if max_parts is not None else (3 if allow_subdirectories else 2)
    if (
        len(model) > 255
        or model in {".", ".."}
        or "\\" in model
        or Path(model).is_absolute()
        or any(part in {"", ".", ".."} for part in parts)
        or len(parts) > limit
    ):
        raise InvalidJobRequest(f"{name} must be a model ID, not a path")
    return model


@dataclass(frozen=True)
class JobLora:
    """One submitted LoRA and its ordered automatic prompt triggers."""

    name: str
    strength: float
    triggers: tuple[str, ...]
    trigger_disabled: bool = False

    def as_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "strength": self.strength,
            "triggers": list(self.triggers),
        }
        if self.trigger_disabled:
            payload["trigger_disabled"] = True
        return payload


def _loras(value: object) -> tuple[JobLora, ...]:
    if not isinstance(value, list):
        raise InvalidJobRequest("params.loras must be an array")
    if len(value) > MAX_JOB_LORAS:
        raise InvalidJobRequest(
            f"params.loras must hold at most {MAX_JOB_LORAS} adapters"
        )
    stack: list[JobLora] = []
    seen: set[str] = set()
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise InvalidJobRequest(
                f"params.loras[{index}] must be a JSON object"
            )
        unknown = set(item) - {
            "name",
            "strength",
            "triggers",
            "trigger_disabled",
        }
        if unknown:
            raise InvalidJobRequest(
                f"unknown params.loras[{index}] field: {sorted(unknown)[0]}"
            )
        if not {"name", "strength", "triggers"} <= set(item):
            raise InvalidJobRequest(
                f"params.loras[{index}] requires a name, strength, and triggers"
            )
        name = _model_id(
            item["name"],
            f"params.loras[{index}].name",
            allow_subdirectories=True,
        )
        if name in seen:
            raise InvalidJobRequest(
                f"params.loras[{index}].name is listed more than once"
            )
        seen.add(name)
        strength = _number(
            item["strength"], f"loras[{index}].strength"
        )
        if abs(strength) > MAX_JOB_LORA_STRENGTH:
            raise InvalidJobRequest(
                f"params.loras[{index}].strength must be between "
                f"-{MAX_JOB_LORA_STRENGTH} and {MAX_JOB_LORA_STRENGTH}"
            )
        raw_triggers = item["triggers"]
        if not isinstance(raw_triggers, list):
            raise InvalidJobRequest(
                f"params.loras[{index}].triggers must be an array"
            )
        triggers: list[str] = []
        seen_triggers: set[str] = set()
        for trigger_index, raw_trigger in enumerate(raw_triggers):
            trigger = _text(
                raw_trigger,
                f"params.loras[{index}].triggers[{trigger_index}]",
            )
            if len(trigger) > MAX_PROMPT_CHARS:
                raise InvalidJobRequest(
                    f"params.loras[{index}].triggers[{trigger_index}] must be "
                    f"at most {MAX_PROMPT_CHARS} characters"
                )
            if trigger in seen_triggers:
                raise InvalidJobRequest(
                    f"params.loras[{index}].triggers contains duplicate "
                    f"trigger {trigger!r}"
                )
            seen_triggers.add(trigger)
            triggers.append(trigger)
        trigger_disabled = item.get("trigger_disabled", False)
        if not isinstance(trigger_disabled, bool):
            raise InvalidJobRequest(
                f"params.loras[{index}].trigger_disabled must be a boolean"
            )
        if trigger_disabled and triggers:
            raise InvalidJobRequest(
                f"params.loras[{index}] cannot disable automatic triggers "
                "and select a trigger"
            )
        stack.append(
            JobLora(name, strength, tuple(triggers), trigger_disabled)
        )
    return tuple(stack)


def validate_lora_trigger_policy(
    cfg: WorkflowConfig,
    *,
    allow_missing_required: Collection[str] = (),
) -> None:
    """Validate frozen trigger choices against the currently published catalog."""

    allowed_missing = set(allow_missing_required)
    published = {
        item["path"]: item
        for collection in loaders.available_lora_collections(cfg.model_root)
        for item in collection["items"]
    }
    buckets = {
        bucket.name: bucket.triggers
        for bucket in cfg.lora_trigger_buckets
    }
    for name, _strength in cfg.loras:
        triggers = buckets.get(name, ())
        item = published.get(name)
        trigger_words = item.get("trigger_words") if item is not None else None
        if triggers and not trigger_words:
            raise InvalidJobRequest(
                f"params.loras trigger selection for {name!r} has no "
                "published trigger metadata"
            )
        if trigger_words:
            allowed = set(trigger_words)
            for trigger in triggers:
                if trigger not in allowed:
                    raise InvalidJobRequest(
                        f"params.loras trigger {trigger!r} is not published "
                        f"for {name!r}"
                    )
        policy = item.get("trigger_policy", "optional") if item else "optional"
        if (
            policy == "required_one"
            and len(triggers) != 1
            and name not in allowed_missing
        ):
            raise InvalidJobRequest(
                f"params.loras entry {name!r} requires exactly one trigger"
            )
        if name in allowed_missing:
            if policy != "required_one" or triggers:
                raise InvalidJobRequest(
                    "trigger-policy omission must identify a "
                    "required LoRA without an automatic trigger"
                )
            allowed_missing.remove(name)
    if allowed_missing:
        raise InvalidJobRequest(
            "trigger-policy omission references an inactive LoRA"
        )


def normalize_job_output(
    value: object,
    *,
    allow_reserved_output: bool = False,
) -> tuple[str, str | None]:
    if value is None:
        return "", None
    if not isinstance(value, dict):
        raise InvalidJobRequest("output must be a JSON object")
    unknown = set(value) - {"subdir", "format"}
    if unknown:
        raise InvalidJobRequest(
            f"unknown output field: {sorted(unknown)[0]}"
        )
    raw = value.get("subdir", "")
    subdir = _text(raw, "output.subdir", allow_empty=True)
    if len(subdir) > MAX_JOB_SUBDIR_CHARS:
        raise InvalidJobRequest(
            f"output.subdir must be at most {MAX_JOB_SUBDIR_CHARS} characters"
        )
    if "\0" in subdir or "\\" in subdir or Path(subdir).is_absolute():
        raise InvalidJobRequest("output.subdir must be a relative path")
    parts = Path(subdir).parts
    if any(part == ".." for part in parts):
        raise InvalidJobRequest("output.subdir must not contain '..'")
    if any(part.startswith(".") for part in parts):
        raise InvalidJobRequest(
            "output.subdir must not contain hidden path components"
        )
    normalized_subdir = Path(*parts).as_posix() if parts else ""
    reserved_directories = {
        COMPARISON_OUTPUT_DIRECTORY: "evaluations",
        IDLE_OUTPUT_DIRECTORY: "idle generation",
    }
    if parts and parts[0] in reserved_directories and not allow_reserved_output:
        reserved = parts[0]
        raise InvalidJobRequest(
            f"output.subdir directory {reserved!r} is reserved for "
            f"{reserved_directories[reserved]}"
        )
    raw_format = value.get("format")
    if raw_format is None:
        return normalized_subdir, None
    output_format = _text(raw_format, "output.format").lower()
    if output_format not in {"png", "jpg", "jpeg", "webp"}:
        raise InvalidJobRequest(
            "output.format must be png, jpg, jpeg, or webp"
        )
    if output_format == "jpeg":
        output_format = "jpg"
    return normalized_subdir, output_format


def _stage(
    value: object,
    name: str,
    fields: frozenset[str],
) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise InvalidJobRequest(f"enhancement.{name} must be a JSON object")
    unknown = set(value) - fields
    if unknown:
        raise InvalidJobRequest(
            f"unknown enhancement.{name} field: {sorted(unknown)[0]}"
        )
    return value


def _seed(value: object, name: str, maximum: int) -> int:
    if isinstance(value, str) and value.isdecimal():
        value = int(value)
    seed = _integer(value, name)
    if not 0 <= seed <= maximum:
        raise InvalidJobRequest(
            f"{name} must be an unsigned "
            f"{maximum.bit_length()}-bit integer"
        )
    return seed


def _apply_enhancement_values(
    cfg: WorkflowConfig,
    values: dict[str, Any],
    *,
    preset: str,
    revision: int,
) -> WorkflowConfig:
    """Apply a flat packaged enhancement layer to a workflow snapshot."""
    seedvr2 = replace(
        cfg.seedvr2,
        dit_model=values["seedvr2-model"],
        resolution=values["seedvr2-resolution"],
        max_resolution=values["seedvr2-max-resolution"],
        fp8_backend=values["seedvr2-fp8-backend"],
        color_correction=values["seedvr2-color-correction"],
    )
    return replace(
        cfg,
        enhancement_preset=preset,
        enhancement_revision=revision,
        upscale_model_name=values["upscale-model"],
        tiled_redraw_upscale_by=values["tiled-redraw-upscale-by"],
        tiled_redraw_steps=values["tiled-redraw-steps"],
        tiled_redraw_sampler_name=values["tiled-redraw-sampler"],
        tiled_redraw_scheduler=values["tiled-redraw-scheduler"],
        tiled_redraw_denoise=values["tiled-redraw-denoise"],
        tiled_redraw_traversal=values["tiled-redraw-traversal"],
        run_tiled_redraw=values["run-tiled-redraw"],
        run_color_match=values["run-color-match"],
        color_match_method=values["color-match-method"],
        color_match_strength=values["color-match-strength"],
        run_seedvr2=values["run-seedvr2"],
        seedvr2=seedvr2,
        run_blend=values["run-blend"],
        blend_upscale_model_name=values["blend-upscale-model"],
        blend_refiner_model_name=values["blend-refiner-model"] or None,
        blend_factor=values["blend-factor"],
        blend_mode=values["blend-mode"],
        run_model_upscale=values["run-model-upscale"],
        model_upscale_name=values["model-upscale-model"],
        model_upscale_resolution=values["model-upscale-resolution"],
        run_dlss5=values["run-dlss5"],
        dlss5_position=values["dlss5-position"],
        dlss5_intensity=values["dlss5-intensity"],
        dlss5_style=values["dlss5-style"],
        dlss5_tone=values["dlss5-tone"],
        dlss5_structure=values["dlss5-structure"],
        dlss5_skin=values["dlss5-skin"],
        dlss5_auto_mask=values["dlss5-auto-mask"],
        dlss5_seed=values["dlss5-seed"],
    )


def _refine_defaults(model_root: str, model: object) -> Any:
    """``RefineDefaults`` published by ``model``'s backend, if any."""
    from .backends.registry import descriptor_for
    from .bundles import BundleError, backend_for_model

    if not isinstance(model, str):
        return None
    try:
        return descriptor_for(backend_for_model(model_root, model)).refine_defaults
    except (BundleError, ValueError):
        return None


@dataclass(frozen=True)
class JobTiledRedraw:
    enabled: bool
    upscale_model: str
    upscale_by: float
    steps: int
    sampler: str
    scheduler: str
    denoise: float
    traversal: str
    seed: int
    model: str | None = None
    loras: tuple[JobLora, ...] = ()

    def as_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["seed"] = str(self.seed)
        if self.loras:
            payload["loras"] = [lora.as_json() for lora in self.loras]
        else:
            payload.pop("loras", None)
        return payload


@dataclass(frozen=True)
class JobColorMatch:
    enabled: bool
    method: str
    strength: float

    def as_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class JobSeedVR2:
    enabled: bool
    model: str
    resolution: int
    max_resolution: int
    color_correction: str
    seed: int
    degrid: bool = True

    def as_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class JobBlend:
    enabled: bool
    upscale_model: str
    refiner_model: str | None
    factor: float
    mode: str

    def as_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class JobModelUpscale:
    enabled: bool = False
    model: str = "4x-UltraSharpV2_Lite.pth"
    resolution: int = 4096

    def as_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class JobDLSS5:
    enabled: bool = False
    position: str = "final"
    intensity: float = 0.5
    style: int = 0
    tone: float = 1.5
    structure: float = 1.0
    skin: float = -1.0
    auto_mask: bool = True
    seed: int | Literal["generation"] = 0

    def as_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class JobEnhancement:
    """Processing type and independently editable parameters for a job."""

    # The wire field is named preset; its value identifies the processing type.
    preset: str
    revision: int | None
    tiled_redraw: JobTiledRedraw
    color_match: JobColorMatch
    seedvr2: JobSeedVR2
    blend: JobBlend
    model_upscale: JobModelUpscale = JobModelUpscale()
    dlss5: JobDLSS5 = JobDLSS5()

    @classmethod
    def _from_config(cls, cfg: WorkflowConfig) -> JobEnhancement:
        return cls(
            preset=cfg.enhancement_preset,
            revision=cfg.enhancement_revision,
            model_upscale=JobModelUpscale(
                cfg.run_model_upscale,
                cfg.model_upscale_name,
                cfg.model_upscale_resolution,
            ),
            dlss5=JobDLSS5(
                enabled=cfg.run_dlss5,
                position=cfg.dlss5_position,
                intensity=cfg.dlss5_intensity,
                style=cfg.dlss5_style,
                tone=cfg.dlss5_tone,
                structure=cfg.dlss5_structure,
                skin=cfg.dlss5_skin,
                auto_mask=cfg.dlss5_auto_mask,
                seed=cfg.dlss5_seed,
            ),
            tiled_redraw=JobTiledRedraw(
                enabled=cfg.run_tiled_redraw,
                model=cfg.tiled_redraw_model_name,
                loras=tuple(
                    JobLora(name, strength, ())
                    for name, strength in cfg.tiled_redraw_loras
                ),
                upscale_model=cfg.upscale_model_name,
                upscale_by=cfg.tiled_redraw_upscale_by,
                steps=cfg.tiled_redraw_steps,
                sampler=cfg.tiled_redraw_sampler_name,
                scheduler=cfg.tiled_redraw_scheduler,
                denoise=cfg.tiled_redraw_denoise,
                traversal=cfg.tiled_redraw_traversal,
                seed=cfg.tiled_redraw_seed,
            ),
            color_match=JobColorMatch(
                enabled=cfg.run_color_match,
                method=cfg.color_match_method,
                strength=cfg.color_match_strength,
            ),
            seedvr2=JobSeedVR2(
                enabled=cfg.run_seedvr2,
                model=cfg.seedvr2.dit_model,
                resolution=cfg.seedvr2.resolution,
                max_resolution=cfg.seedvr2.max_resolution,
                color_correction=cfg.seedvr2.color_correction,
                seed=cfg.seedvr2.seed,
                degrid=cfg.seedvr2.degrid,
            ),
            blend=JobBlend(
                enabled=cfg.run_blend,
                upscale_model=cfg.blend_upscale_model_name,
                refiner_model=cfg.blend_refiner_model_name,
                factor=cfg.blend_factor,
                mode=cfg.blend_mode,
            ),
        )

    @classmethod
    def from_config(cls, cfg: WorkflowConfig) -> JobEnhancement:
        value = cls._from_config(cfg)
        matched = value.matching_type(value.preset, value.revision)
        return replace(
            value,
            preset=matched[0] if matched else "custom",
            revision=matched[1] if matched else None,
        )

    @classmethod
    def from_json(
        cls,
        value: object,
        base: WorkflowConfig,
    ) -> JobEnhancement:
        if value is None:
            return cls.from_config(base)
        if not isinstance(value, dict):
            raise InvalidJobRequest("enhancement must be a JSON object")
        unknown = set(value) - {
            "preset",
            "revision",
            "tiled_redraw",
            "color_match",
            "seedvr2",
            "blend",
            "model_upscale",
            "dlss5",
        }
        if unknown:
            raise InvalidJobRequest(
                f"unknown enhancement field: {sorted(unknown)[0]}"
            )

        preset = value.get("preset", "custom")
        if not isinstance(preset, str) or not preset:
            raise InvalidJobRequest("enhancement.preset must be a string")
        revision_raw = value.get("revision")
        revision: int | None = None
        configured = base
        if preset != "custom":
            revision = (
                _integer(revision_raw, "enhancement.revision")
                if revision_raw is not None
                else None
            )
            try:
                packaged = get_enhancement_preset(preset, revision)
            except ValueError as exc:
                raise InvalidJobRequest(str(exc)) from exc
            revision = packaged.revision
            configured = _apply_enhancement_values(
                base,
                resolve_enhancement_preset(preset, revision),
                preset=preset,
                revision=revision,
            )
        elif revision_raw is not None:
            raise InvalidJobRequest(
                "enhancement.revision must be omitted for custom settings"
            )

        tiled = _stage(
            value.get("tiled_redraw"),
            "tiled_redraw",
            frozenset(
                {
                    "enabled",
                    "model",
                    "loras",
                    "upscale_model",
                    "upscale_by",
                    "steps",
                    "sampler",
                    "scheduler",
                    "denoise",
                    "traversal",
                    "seed",
                }
            ),
        )
        color = _stage(
            value.get("color_match"),
            "color_match",
            frozenset({"enabled", "method", "strength"}),
        )
        seedvr2 = _stage(
            value.get("seedvr2"),
            "seedvr2",
            frozenset(
                {
                    "enabled",
                    "model",
                    "resolution",
                    "max_resolution",
                    "color_correction",
                    "seed",
                    "degrid",
                }
            ),
        )
        blend = _stage(
            value.get("blend"),
            "blend",
            frozenset(
                {
                    "enabled",
                    "upscale_model",
                    "refiner_model",
                    "factor",
                    "mode",
                }
            ),
        )

        model_upscale = _stage(
            value.get("model_upscale"),
            "model_upscale",
            frozenset({"enabled", "model", "resolution"}),
        )
        dlss5 = _stage(
            value.get("dlss5"),
            "dlss5",
            frozenset({
                "enabled", "position", "intensity", "style", "tone", "structure",
                "skin", "auto_mask", "seed",
            }),
        )

        current = cls.from_config(configured)
        # A newly named refine model brings its own published refine presets
        # for whatever the request leaves out.
        redraw_defaults = (
            _refine_defaults(base.model_root, tiled["model"])
            if tiled.get("model") and tiled["model"] != current.tiled_redraw.model
            else None
        )
        normalized = cls(
            preset=preset,
            revision=revision,
            model_upscale=JobModelUpscale(
                enabled=(
                    _boolean(
                        model_upscale["enabled"],
                        "enhancement.model_upscale.enabled",
                    )
                    if "enabled" in model_upscale
                    else current.model_upscale.enabled
                ),
                model=(
                    _model_id(
                        model_upscale["model"],
                        "enhancement.model_upscale.model",
                    )
                    if "model" in model_upscale else current.model_upscale.model
                ),
                resolution=(
                    _integer(
                        model_upscale["resolution"],
                        "enhancement.model_upscale.resolution",
                    )
                    if "resolution" in model_upscale
                    else current.model_upscale.resolution
                ),
            ),
            dlss5=JobDLSS5(
                position=(
                    _text(dlss5["position"], "enhancement.dlss5.position")
                    if "position" in dlss5 else current.dlss5.position
                ),
                enabled=(
                    _boolean(dlss5["enabled"], "enhancement.dlss5.enabled")
                    if "enabled" in dlss5 else current.dlss5.enabled
                ),
                intensity=(
                    _number(dlss5["intensity"], "enhancement.dlss5.intensity")
                    if "intensity" in dlss5 else current.dlss5.intensity
                ),
                style=(
                    _integer(dlss5["style"], "enhancement.dlss5.style")
                    if "style" in dlss5 else current.dlss5.style
                ),
                tone=(
                    _number(dlss5["tone"], "enhancement.dlss5.tone")
                    if "tone" in dlss5 else current.dlss5.tone
                ),
                structure=(
                    _number(dlss5["structure"], "enhancement.dlss5.structure")
                    if "structure" in dlss5 else current.dlss5.structure
                ),
                skin=(
                    _number(dlss5["skin"], "enhancement.dlss5.skin")
                    if "skin" in dlss5 else current.dlss5.skin
                ),
                auto_mask=(
                    _boolean(dlss5["auto_mask"], "enhancement.dlss5.auto_mask")
                    if "auto_mask" in dlss5 else current.dlss5.auto_mask
                ),
                seed=(
                    (
                        "generation" if dlss5["seed"] == "generation" else
                        _seed(dlss5["seed"], "enhancement.dlss5.seed", 2**32 - 1)
                    )
                    if "seed" in dlss5 else current.dlss5.seed
                ),
            ),
            tiled_redraw=JobTiledRedraw(
                enabled=(
                    _boolean(tiled["enabled"], "enhancement.tiled_redraw.enabled")
                    if "enabled" in tiled else current.tiled_redraw.enabled
                ),
                model=(
                    current.tiled_redraw.model
                    if "model" not in tiled
                    else (
                        None
                        if tiled["model"] is None or tiled["model"] == ""
                        else _model_id(
                            tiled["model"],
                            "enhancement.tiled_redraw.model",
                        )
                    )
                ),
                loras=(
                    _loras(tiled["loras"])
                    if "loras" in tiled
                    else current.tiled_redraw.loras
                ),
                upscale_model=(
                    _model_id(
                        tiled["upscale_model"],
                        "enhancement.tiled_redraw.upscale_model",
                    )
                    if "upscale_model" in tiled
                    else current.tiled_redraw.upscale_model
                ),
                upscale_by=(
                    _number(
                        tiled["upscale_by"],
                        "enhancement.tiled_redraw.upscale_by",
                    )
                    if "upscale_by" in tiled
                    else current.tiled_redraw.upscale_by
                ),
                steps=(
                    _integer(
                        tiled["steps"],
                        "enhancement.tiled_redraw.steps",
                    )
                    if "steps" in tiled
                    else redraw_defaults.steps
                    if redraw_defaults is not None
                    else current.tiled_redraw.steps
                ),
                sampler=(
                    _text(
                        tiled["sampler"],
                        "enhancement.tiled_redraw.sampler",
                    )
                    if "sampler" in tiled
                    else redraw_defaults.sampler
                    if redraw_defaults is not None
                    else current.tiled_redraw.sampler
                ),
                scheduler=(
                    _text(
                        tiled["scheduler"],
                        "enhancement.tiled_redraw.scheduler",
                    )
                    if "scheduler" in tiled
                    else redraw_defaults.scheduler
                    if redraw_defaults is not None
                    else current.tiled_redraw.scheduler
                ),
                denoise=(
                    _number(
                        tiled["denoise"],
                        "enhancement.tiled_redraw.denoise",
                    )
                    if "denoise" in tiled
                    else redraw_defaults.denoise
                    if redraw_defaults is not None
                    else current.tiled_redraw.denoise
                ),
                traversal=(
                    _text(
                        tiled["traversal"],
                        "enhancement.tiled_redraw.traversal",
                    )
                    if "traversal" in tiled else current.tiled_redraw.traversal
                ),
                seed=(
                    (
                        secrets.randbits(64)
                        if isinstance(tiled["seed"], str)
                        and tiled["seed"].strip().casefold() == "random"
                        else _seed(
                            tiled["seed"],
                            "enhancement.tiled_redraw.seed",
                            (1 << 64) - 1,
                        )
                    )
                    if "seed" in tiled else current.tiled_redraw.seed
                ),
            ),
            color_match=JobColorMatch(
                enabled=(
                    _boolean(color["enabled"], "enhancement.color_match.enabled")
                    if "enabled" in color else current.color_match.enabled
                ),
                method=(
                    _text(color["method"], "enhancement.color_match.method")
                    if "method" in color else current.color_match.method
                ),
                strength=(
                    _number(
                        color["strength"],
                        "enhancement.color_match.strength",
                    )
                    if "strength" in color else current.color_match.strength
                ),
            ),
            seedvr2=JobSeedVR2(
                enabled=(
                    _boolean(seedvr2["enabled"], "enhancement.seedvr2.enabled")
                    if "enabled" in seedvr2 else current.seedvr2.enabled
                ),
                model=(
                    _model_id(seedvr2["model"], "enhancement.seedvr2.model")
                    if "model" in seedvr2 else current.seedvr2.model
                ),
                resolution=(
                    _integer(
                        seedvr2["resolution"],
                        "enhancement.seedvr2.resolution",
                    )
                    if "resolution" in seedvr2 else current.seedvr2.resolution
                ),
                max_resolution=(
                    _integer(
                        seedvr2["max_resolution"],
                        "enhancement.seedvr2.max_resolution",
                    )
                    if "max_resolution" in seedvr2
                    else current.seedvr2.max_resolution
                ),
                color_correction=(
                    _text(
                        seedvr2["color_correction"],
                        "enhancement.seedvr2.color_correction",
                    )
                    if "color_correction" in seedvr2
                    else current.seedvr2.color_correction
                ),
                seed=(
                    _seed(
                        seedvr2["seed"],
                        "enhancement.seedvr2.seed",
                        (1 << 32) - 1,
                    )
                    if "seed" in seedvr2 else current.seedvr2.seed
                ),
                degrid=(
                    _boolean(
                        seedvr2["degrid"],
                        "enhancement.seedvr2.degrid",
                    )
                    if "degrid" in seedvr2 else current.seedvr2.degrid
                ),
            ),
            blend=JobBlend(
                enabled=(
                    _boolean(blend["enabled"], "enhancement.blend.enabled")
                    if "enabled" in blend else current.blend.enabled
                ),
                upscale_model=(
                    _model_id(
                        blend["upscale_model"],
                        "enhancement.blend.upscale_model",
                    )
                    if "upscale_model" in blend
                    else current.blend.upscale_model
                ),
                refiner_model=(
                    current.blend.refiner_model
                    if "refiner_model" not in blend
                    else (
                        None
                        if blend["refiner_model"] is None
                        else _model_id(
                            blend["refiner_model"],
                            "enhancement.blend.refiner_model",
                        )
                    )
                ),
                factor=(
                    _number(blend["factor"], "enhancement.blend.factor")
                    if "factor" in blend else current.blend.factor
                ),
                mode=(
                    _text(blend["mode"], "enhancement.blend.mode")
                    if "mode" in blend else current.blend.mode
                ),
            ),
        )
        matched = normalized.matching_type(preset, revision)
        return replace(
            normalized,
            preset=matched[0] if matched else "custom",
            revision=matched[1] if matched else None,
        )

    def _processing_type(self) -> tuple[bool, bool, bool, bool]:
        return (
            self.model_upscale.enabled,
            self.tiled_redraw.enabled,
            self.seedvr2.enabled,
            self.blend.enabled,
        )

    def matching_type(
        self, preferred: str | None = None, revision: int | None = None,
    ) -> tuple[str, int] | None:
        names = enhancement_preset_names()
        if preferred is not None and preferred in names:
            preset = get_enhancement_preset(preferred, revision or None)
            if self._from_config(_apply_enhancement_values(
                WorkflowConfig(), resolve_enhancement_preset(preferred, preset.revision),
                preset=preferred, revision=preset.revision,
            ))._processing_type() == self._processing_type():
                return preferred, preset.revision
        for name in names:
            preset = get_enhancement_preset(name)
            defaults = _apply_enhancement_values(
                WorkflowConfig(), resolve_enhancement_preset(name, preset.revision),
                preset=name, revision=preset.revision,
            )
            if self._from_config(defaults)._processing_type() == self._processing_type():
                return name, preset.revision
        return None

    def _stage_json(self) -> dict[str, Any]:
        return {
            "model_upscale": self.model_upscale.as_json(),
            "dlss5": self.dlss5.as_json(),
            "tiled_redraw": self.tiled_redraw.as_json(),
            "color_match": self.color_match.as_json(),
            "seedvr2": self.seedvr2.as_json(),
            "blend": self.blend.as_json(),
        }

    def as_json(self) -> dict[str, Any]:
        return {
            "preset": self.preset,
            **({"revision": self.revision} if self.revision is not None else {}),
            **self._stage_json(),
        }

    def as_profile_values(self) -> dict[str, Any]:
        """Return TOML-facing overrides for UI-managed enhancement defaults."""
        return {
            "run-model-upscale": self.model_upscale.enabled,
            "model-upscale-model": self.model_upscale.model,
            "model-upscale-resolution": self.model_upscale.resolution,
            "run-dlss5": self.dlss5.enabled,
            "dlss5-position": self.dlss5.position,
            "dlss5-intensity": self.dlss5.intensity,
            "dlss5-style": self.dlss5.style,
            "dlss5-tone": self.dlss5.tone,
            "dlss5-structure": self.dlss5.structure,
            "dlss5-skin": self.dlss5.skin,
            "dlss5-auto-mask": self.dlss5.auto_mask,
            "dlss5-seed": self.dlss5.seed,
            "run-tiled-redraw": self.tiled_redraw.enabled,
            "upscale-model": self.tiled_redraw.upscale_model,
            "tiled-redraw-upscale-by": self.tiled_redraw.upscale_by,
            "tiled-redraw-model": self.tiled_redraw.model or "",
            "tiled-redraw-steps": self.tiled_redraw.steps,
            "tiled-redraw-sampler": self.tiled_redraw.sampler,
            "tiled-redraw-scheduler": self.tiled_redraw.scheduler,
            "tiled-redraw-denoise": self.tiled_redraw.denoise,
            "tiled-redraw-traversal": self.tiled_redraw.traversal,
            "run-color-match": self.color_match.enabled,
            "color-match-method": self.color_match.method,
            "color-match-strength": self.color_match.strength,
            "run-seedvr2": self.seedvr2.enabled,
            "seedvr2-model": self.seedvr2.model,
            "seedvr2-resolution": self.seedvr2.resolution,
            "seedvr2-max-resolution": self.seedvr2.max_resolution,
            "seedvr2-color-correction": self.seedvr2.color_correction,
            "run-blend": self.blend.enabled,
            "blend-upscale-model": self.blend.upscale_model,
            "blend-refiner-model": self.blend.refiner_model or "",
            "blend-factor": self.blend.factor,
            "blend-mode": self.blend.mode,
        }

    def apply(
        self,
        base: WorkflowConfig,
        *,
        validate_resources: bool = True,
    ) -> WorkflowConfig:
        cfg = replace(
            base,
            enhancement_preset=self.preset,
            enhancement_revision=self.revision or 0,
            run_model_upscale=self.model_upscale.enabled,
            model_upscale_name=self.model_upscale.model,
            model_upscale_resolution=self.model_upscale.resolution,
            run_dlss5=self.dlss5.enabled,
            dlss5_position=self.dlss5.position,
            dlss5_intensity=self.dlss5.intensity,
            dlss5_style=self.dlss5.style,
            dlss5_tone=self.dlss5.tone,
            dlss5_structure=self.dlss5.structure,
            dlss5_skin=self.dlss5.skin,
            dlss5_auto_mask=self.dlss5.auto_mask,
            dlss5_seed=self.dlss5.seed,
            run_tiled_redraw=self.tiled_redraw.enabled,
            tiled_redraw_model_name=self.tiled_redraw.model,
            tiled_redraw_loras=tuple(
                (entry.name, entry.strength) for entry in self.tiled_redraw.loras
            ),
            upscale_model_name=self.tiled_redraw.upscale_model,
            tiled_redraw_upscale_by=self.tiled_redraw.upscale_by,
            tiled_redraw_steps=self.tiled_redraw.steps,
            tiled_redraw_sampler_name=self.tiled_redraw.sampler,
            tiled_redraw_scheduler=self.tiled_redraw.scheduler,
            tiled_redraw_denoise=self.tiled_redraw.denoise,
            tiled_redraw_traversal=self.tiled_redraw.traversal,
            tiled_redraw_seed=self.tiled_redraw.seed,
            run_color_match=self.color_match.enabled,
            color_match_method=self.color_match.method,
            color_match_strength=self.color_match.strength,
            run_seedvr2=self.seedvr2.enabled,
            seedvr2=replace(
                base.seedvr2,
                dit_model=self.seedvr2.model,
                resolution=self.seedvr2.resolution,
                max_resolution=self.seedvr2.max_resolution,
                color_correction=self.seedvr2.color_correction,
                seed=self.seedvr2.seed,
                degrid=self.seedvr2.degrid,
            ),
            run_blend=self.blend.enabled,
            blend_upscale_model_name=self.blend.upscale_model,
            blend_refiner_model_name=self.blend.refiner_model,
            blend_factor=self.blend.factor,
            blend_mode=self.blend.mode,
        )
        try:
            validate_settings(cfg)
            if validate_resources:
                validate_enhancement_models(cfg)
        except (FileNotFoundError, PermissionError, OSError, ValueError) as exc:
            raise InvalidJobRequest(str(exc)) from exc
        return cfg


@dataclass(frozen=True)
class JobParameters:
    """Allowlisted per-job generation overrides."""

    seed: int | None = None
    performance_mode: str | None = None
    acceleration_mode: str | None = None
    variation_mode: str | None = None
    moss_workflow: str | None = None
    workflow: str | None = None
    width: int | None = None
    height: int | None = None
    steps: int | None = None
    model: str | None = None
    decode_vae: str | None = None
    vae_degrid: bool | None = None
    negative_prompt: str | None = None
    negative_guidance_strength: float | None = None
    negative_guidance_steps: int | None = None
    cfg: float | None = None
    sampler: str | None = None
    scheduler: str | None = None
    anatomy_review: bool | None = None
    visual_relay_mode: str | None = None
    visual_relay_source_prefix: str | None = None
    visual_relay_target_prefix: str | None = None
    final_cleanup: bool | None = None
    final_cleanup_strength: float | None = None
    restoration_mode: str | None = None
    restoration_strength: float | None = None
    tonal_balance: bool | None = None
    prompt_style: str | None = None
    prompt_prefix: str | None = None
    loras: tuple[JobLora, ...] | None = None

    @classmethod
    def from_json(cls, value: object) -> JobParameters:
        if value is None:
            return cls()
        if not isinstance(value, dict):
            raise InvalidJobRequest("params must be a JSON object")
        unknown = set(value) - JOB_PARAMETER_NAMES
        if unknown:
            raise InvalidJobRequest(
                f"unknown job parameter: {sorted(unknown)[0]}"
            )

        normalized: dict[str, Any] = {}
        if "seed" in value:
            raw_seed = value["seed"]
            if isinstance(raw_seed, str) and raw_seed.strip().lower() == "random":
                normalized["seed"] = secrets.randbits(64)
            else:
                seed = _integer(raw_seed, "seed")
                if not 0 <= seed <= (1 << 64) - 1:
                    raise InvalidJobRequest(
                        "params.seed must be an unsigned 64-bit integer "
                        "or 'random'"
                    )
                normalized["seed"] = seed
        from .moss_profiles import MOSS_WORKFLOWS

        for name, choices in (
            ("performance_mode", PERFORMANCE_MODES),
            ("acceleration_mode", ACCELERATION_MODES),
            ("variation_mode", VARIATION_MODES),
            ("moss_workflow", set(MOSS_WORKFLOWS)),
        ):
            if name not in value:
                continue
            selected = _text(value[name], f"params.{name}")
            if selected not in choices:
                allowed = ", ".join(sorted(choices))
                raise InvalidJobRequest(
                    f"params.{name} must be one of: {allowed}"
                )
            normalized[name] = selected

        if "workflow" in value:
            workflow = _text(value["workflow"], "params.workflow")
            if len(workflow) > 64 or not all(ch.isalnum() or ch in "-_" for ch in workflow):
                raise InvalidJobRequest("params.workflow must be a model workflow ID")
            normalized["workflow"] = workflow

        for name in ("width", "height"):
            if name in value:
                normalized[name] = _integer(value[name], name)
        if ("width" in normalized) != ("height" in normalized):
            raise InvalidJobRequest(
                "params.width and params.height must be supplied together"
            )
        if "width" in normalized:
            width = normalized["width"]
            height = normalized["height"]
            if width <= 0 or height <= 0:
                raise InvalidJobRequest(
                    "params.width and params.height must be greater than zero"
                )
            if width % 8 or height % 8:
                raise InvalidJobRequest(
                    "params.width and params.height must be multiples of 8"
                )
            if width > MAX_JOB_DIMENSION or height > MAX_JOB_DIMENSION:
                raise InvalidJobRequest(
                    "params.width and params.height must not exceed "
                    f"{MAX_JOB_DIMENSION}"
                )
            if width * height > MAX_JOB_PIXELS:
                raise InvalidJobRequest(
                    f"job base image must not exceed {MAX_JOB_PIXELS} pixels"
                )

        if "steps" in value:
            steps = _integer(value["steps"], "steps")
            if not 1 <= steps <= MAX_JOB_STEPS:
                raise InvalidJobRequest(
                    f"params.steps must be between 1 and {MAX_JOB_STEPS}"
                )
            normalized["steps"] = steps
        if "model" in value:
            normalized["model"] = _model_id(value["model"], "params.model", max_parts=2)
        if "decode_vae" in value:
            normalized["decode_vae"] = _model_id(
                value["decode_vae"],
                "params.decode_vae",
                max_parts=1,
            )
        if "negative_prompt" in value:
            negative = _text(
                value["negative_prompt"],
                "params.negative_prompt",
                allow_empty=True,
            )
            if len(negative) > MAX_PROMPT_CHARS:
                raise InvalidJobRequest(
                    "params.negative_prompt must be at most "
                    f"{MAX_PROMPT_CHARS} characters"
                )
            normalized["negative_prompt"] = negative
        if "negative_guidance_strength" in value:
            normalized["negative_guidance_strength"] = _number(
                value["negative_guidance_strength"],
                "negative_guidance_strength",
            )
        if "negative_guidance_steps" in value:
            guidance_steps = _integer(
                value["negative_guidance_steps"],
                "negative_guidance_steps",
            )
            if not 1 <= guidance_steps <= MAX_JOB_STEPS:
                raise InvalidJobRequest(
                    "params.negative_guidance_steps must be between 1 and "
                    f"{MAX_JOB_STEPS}"
                )
            normalized["negative_guidance_steps"] = guidance_steps
        if "cfg" in value:
            normalized["cfg"] = _number(value["cfg"], "cfg")
        for name in ("sampler", "scheduler"):
            if name in value:
                normalized[name] = _text(
                    value[name],
                    f"params.{name}",
                )
        if "anatomy_review" in value:
            flag = value["anatomy_review"]
            if not isinstance(flag, bool):
                raise InvalidJobRequest("params.anatomy_review must be a boolean")
            normalized["anatomy_review"] = flag
        if "visual_relay_mode" in value:
            relay_mode = _text(
                value["visual_relay_mode"],
                "params.visual_relay_mode",
            )
            if relay_mode not in {"off", "fast", "fidelity"}:
                raise InvalidJobRequest(
                    "params.visual_relay_mode must be off, fast, or fidelity"
                )
            normalized["visual_relay_mode"] = relay_mode
        for name in (
            "visual_relay_source_prefix",
            "visual_relay_target_prefix",
        ):
            if name not in value:
                continue
            prefix = _text(
                value[name],
                f"params.{name}",
                allow_empty=True,
            )
            if len(prefix) > visual_relay.MAX_PREFIX_LENGTH:
                raise InvalidJobRequest(
                    f"params.{name} must be at most "
                    f"{visual_relay.MAX_PREFIX_LENGTH} characters"
                )
            normalized[name] = prefix
        if "final_cleanup" in value:
            normalized["final_cleanup"] = _boolean(
                value["final_cleanup"],
                "params.final_cleanup",
            )
        if "final_cleanup_strength" in value:
            strength = _number(
                value["final_cleanup_strength"],
                "final_cleanup_strength",
            )
            if not 0 <= strength <= 1:
                raise InvalidJobRequest(
                    "params.final_cleanup_strength must be between 0 and 1"
                )
            normalized["final_cleanup_strength"] = strength
        if "restoration_mode" in value:
            mode = _text(
                value["restoration_mode"],
                "params.restoration_mode",
            )
            try:
                restoration.validate_mode(mode)
            except ValueError as exc:
                raise InvalidJobRequest(str(exc)) from exc
            normalized["restoration_mode"] = mode
        if "restoration_strength" in value:
            strength = _number(
                value["restoration_strength"],
                "restoration_strength",
            )
            if not 0 <= strength <= 1:
                raise InvalidJobRequest(
                    "params.restoration_strength must be between 0 and 1"
                )
            normalized["restoration_strength"] = strength
        if "tonal_balance" in value:
            normalized["tonal_balance"] = _boolean(
                value["tonal_balance"],
                "params.tonal_balance",
            )
        if "vae_degrid" in value:
            normalized["vae_degrid"] = _boolean(
                value["vae_degrid"],
                "params.vae_degrid",
            )
        if "prompt_style" in value:
            from .prompt_styles import PROMPT_STYLE_CHOICES

            style_id = _text(value["prompt_style"], "params.prompt_style")
            if style_id not in PROMPT_STYLE_CHOICES:
                choices = ", ".join(sorted(PROMPT_STYLE_CHOICES))
                raise InvalidJobRequest(
                    f"params.prompt_style must be one of: {choices}"
                )
            normalized["prompt_style"] = style_id
        if "prompt_prefix" in value:
            from .prompt_styles import MAX_PROMPT_PREFIX_LENGTH

            prefix = _text(
                value["prompt_prefix"],
                "params.prompt_prefix",
                allow_empty=True,
            )
            if len(prefix) > MAX_PROMPT_PREFIX_LENGTH:
                raise InvalidJobRequest(
                    f"params.prompt_prefix must be at most "
                    f"{MAX_PROMPT_PREFIX_LENGTH} characters"
                )
            normalized["prompt_prefix"] = prefix
        if "loras" in value:
            normalized["loras"] = _loras(value["loras"])
        return cls(**normalized)

    def as_json(self) -> dict[str, Any]:
        payload = {
            field.name: value
            for field in fields(self)
            if (value := getattr(self, field.name)) is not None
        }
        if self.loras is not None:
            payload["loras"] = [
                lora.as_json()
                for lora in self.loras
            ]
        return payload

    def apply(
        self,
        base: WorkflowConfig,
        prompt: str,
        output_subdir: str,
    ) -> WorkflowConfig:
        cfg = self.apply_recipe(
            base.without_identity_references(),
            prompt,
            validate_model=True,
        )
        return replace(
            cfg,
            output_dir=base.job_output_dir,
            subdir=output_subdir,
            service_mode=False,
        )

    def apply_recipe(
        self,
        base: WorkflowConfig,
        prompt: str,
        *,
        validate_model: bool = False,
    ) -> WorkflowConfig:
        """Overlay recipe-owned generation settings without changing runtime IO."""

        updates: dict[str, Any] = {
            "prompt": prompt,
            "prompt_theme": None,
            "prompt_index": None,
            "prompt_seed": None,
        }
        from .backends.registry import descriptor_for
        from .bundles import backend_for_model

        selected_model = self.model or base.dit_model_name
        current_backend = backend_for_model(base.model_root, base.dit_model_name)
        selected_backend = backend_for_model(base.model_root, selected_model)
        sampling_profile = descriptor_for(selected_backend).sampling_profile
        # Checkpoints of one backend may carry different sampling defaults.
        profile_changed = (
            sampling_profile is not None
            and selected_backend == current_backend
            and self.model is not None
            and sampling_profile(selected_model, "standard").profile_id
            != sampling_profile(base.dit_model_name, "standard").profile_id
        )
        if self.model is not None and selected_backend != current_backend:
            descriptor = descriptor_for(selected_backend)
            updates.update(
                steps=descriptor.default_steps,
                cfg=descriptor.default_cfg,
                sampler_name=descriptor.default_sampler,
                scheduler=descriptor.default_scheduler,
                performance_mode="standard",
                variation_mode="stable",
                moss_workflow="standard",
                loras=[],
                lora_trigger_buckets=(),
                decode_vae_name=None,
                anatomy_review=False,
                visual_relay_mode="off",
                edit_subject_image=None,
                edit_scene_image=None,
                edit_source_image=None,
                edit_reference_images=(),
                edit_mask_image=None,
                structure_control_image=None,
                style_reference_images=(),
                run_tiled_redraw=False,
                run_color_match=False,
                tiled_redraw_model_name=None,
                negative_guidance_strength=0.0,
                seed_variance_strength=0.0,
                prompt_adherence_strength=0.0,
                prompt_adherence_text_scale=1.0,
            )
            previous_default = descriptor_for(current_backend).default_negative_prompt
            if "cfg" not in descriptor.guidance_modes:
                updates["negative_prompt"] = ""
            elif descriptor.default_negative_prompt and not base.negative_prompt.strip():
                updates["negative_prompt"] = descriptor.default_negative_prompt
            elif (
                previous_default
                and base.negative_prompt.strip() == previous_default
            ):
                # Do not carry one backend's built-in negative prompt over.
                updates["negative_prompt"] = ""
            multiple = descriptor.resolution.multiple
            if (
                self.width is None
                and self.height is None
                and base.width is not None
                and base.height is not None
                and (base.width % multiple or base.height % multiple)
            ):
                updates["width"] = max(multiple, round(base.width / multiple) * multiple)
                updates["height"] = max(multiple, round(base.height / multiple) * multiple)
        selected_descriptor = descriptor_for(selected_backend)
        from .model_layout import vae_latent_arch
        if self.decode_vae is None and (
            "decode_vae" not in selected_descriptor.backend_params
            or (
                base.decode_vae_name is not None
                and selected_descriptor.latent_arch
                and vae_latent_arch(base.decode_vae_name) != selected_descriptor.latent_arch
            )
        ):
            updates["decode_vae_name"] = None
        if self.workflow is not None:
            options = selected_descriptor.composer.workflows
            if not options or self.workflow not in {option.id for option in options}:
                raise InvalidJobRequest(f"model {selected_model!r} does not support workflow {self.workflow!r}")
            if selected_descriptor.composer.workflow_param == "moss_workflow":
                if self.moss_workflow is not None and self.moss_workflow != self.workflow:
                    raise InvalidJobRequest("params.workflow and params.moss_workflow disagree")
                updates["moss_workflow"] = self.workflow
            else:
                updates["workflow"] = self.workflow
        selected_workflow = self.moss_workflow or updates.get("moss_workflow", base.moss_workflow)
        if sampling_profile is not None and (
            selected_workflow != base.moss_workflow
            or selected_backend != current_backend
            or profile_changed
        ):
            profile = sampling_profile(selected_model, selected_workflow)
            updates.update(
                steps=profile.steps,
                cfg=profile.cfg,
                sampler_name=profile.sampler,
                scheduler=profile.scheduler,
            )
        for name in (
            "seed",
            "performance_mode",
            "acceleration_mode",
            "variation_mode",
            "moss_workflow",
            "width",
            "height",
            "steps",
            "negative_prompt",
            "negative_guidance_strength",
            "negative_guidance_steps",
            "cfg",
            "scheduler",
            "anatomy_review",
            "visual_relay_mode",
            "visual_relay_source_prefix",
            "visual_relay_target_prefix",
            "prompt_style",
            "prompt_prefix",
        ):
            value = getattr(self, name)
            if value is not None:
                updates[name] = value
        if self.tonal_balance is not None:
            updates["run_tonal_balance"] = self.tonal_balance
        if self.final_cleanup is not None:
            updates["run_final_cleanup"] = self.final_cleanup
        if self.final_cleanup_strength is not None:
            updates["final_cleanup_strength"] = self.final_cleanup_strength
        if self.restoration_mode is not None:
            updates["restoration_mode"] = self.restoration_mode
        if self.restoration_strength is not None:
            updates["restoration_strength"] = self.restoration_strength
        if self.model is not None:
            updates["dit_model_name"] = self.model
        if self.decode_vae is not None:
            updates["decode_vae_name"] = self.decode_vae
        if self.vae_degrid is not None:
            updates["vae_degrid"] = self.vae_degrid
        if self.sampler is not None:
            updates["sampler_name"] = self.sampler
        if self.loras is not None:
            updates["loras"] = [
                [entry.name, entry.strength]
                for entry in self.loras
            ]
            updates["lora_trigger_buckets"] = tuple(
                LoraTriggerBucket(entry.name, entry.triggers)
                for entry in self.loras
            )
        elif self.variation_mode == "explore":
            updates["loras"] = []
            updates["lora_trigger_buckets"] = ()
        cfg = replace(base, **updates)
        try:
            validate_settings(cfg)
        except ValueError as exc:
            raise InvalidJobRequest(str(exc)) from exc
        model_path: str | None = None
        if validate_model and self.model is not None:
            try:
                model_path = loaders.require_generation_model(self.model, cfg.model_root)
            except (OSError, ValueError) as exc:
                raise InvalidJobRequest(str(exc)) from exc
        if validate_model and self.loras is not None:
            try:
                active = [entry for entry in self.loras if entry.strength]
                if active:
                    from .backends.registry import get_backend

                    backend = get_backend(selected_backend)
                    if model_path is None:
                        model_path = loaders.require_generation_model(
                            cfg.dit_model_name, cfg.model_root
                        )
                    for entry in active:
                        backend.validate_lora(
                            entry.name, cfg.model_root, model_path=model_path,
                        )
            except (OSError, ValueError) as exc:
                raise InvalidJobRequest(str(exc)) from exc
        if validate_model and self.decode_vae is not None:
            try:
                loaders.require_model(
                    "vae",
                    self.decode_vae,
                    cfg.model_root,
                    "decode VAE",
                )
            except (OSError, ValueError) as exc:
                raise InvalidJobRequest(str(exc)) from exc
        if validate_model and (
            cfg.performance_mode == "fast"
            or cfg.variation_mode == "explore"
            or cfg.moss_workflow == "fast"
        ):
            try:
                foundation = resolve_execution_plan(cfg).render.foundation
                for adapter in (
                    *foundation.static_adapters,
                    *foundation.runtime_adapters,
                ):
                    loaders.require_model(
                        "loras",
                        adapter.model,
                        cfg.model_root,
                        f"{adapter.role} adapter",
                    )
            except (OSError, ValueError) as exc:
                raise InvalidJobRequest(str(exc)) from exc
        if validate_model and cfg.visual_relay_mode != "off":
            try:
                validate_visual_relay_models(cfg)
            except (OSError, ValueError) as exc:
                raise InvalidJobRequest(str(exc)) from exc
        if (
            validate_model
            and self.restoration_mode is not None
            and cfg.restoration_mode in restoration.NEURAL_MODES
        ):
            try:
                validate_enhancement_models(cfg)
            except (OSError, ValueError) as exc:
                raise InvalidJobRequest(str(exc)) from exc
        return cfg

    @staticmethod
    def effective_json(cfg: WorkflowConfig) -> dict[str, Any]:
        from .backends.registry import descriptor_for

        width, height = cfg.resolve_size()
        plan = resolve_execution_plan(cfg)
        denoise = plan.render.denoise
        model = Path(plan.render.foundation.model).expanduser()
        foundation_descriptor = descriptor_for(plan.render.foundation.backend_id)
        return {
            "seed": cfg.seed,
            "performance_mode": plan.intent.performance,
            "acceleration_mode": plan.render.foundation.acceleration_mode,
            "variation_mode": plan.intent.variation,
            **(
                {"moss_workflow": cfg.moss_workflow}
                if foundation_descriptor.composer.workflow_param == "moss_workflow"
                else {}
            ),
            **({"workflow": cfg.workflow} if cfg.workflow != "standard" else {}),
            "width": width,
            "height": height,
            "steps": denoise.steps,
            "model": (
                model.name
                if model.is_absolute()
                else plan.render.foundation.model
            ),
            **(
                {"decode_vae": Path(plan.render.foundation.decode_vae).expanduser().name}
                if (
                    "decode_vae" in foundation_descriptor.backend_params
                    and (foundation_descriptor.records_decode_vae or cfg.decode_vae_name is not None)
                ) else {}
            ),
            **(
                {"vae_degrid": cfg.vae_degrid}
                if "vae_degrid" in foundation_descriptor.backend_params
                else {}
            ),
            "negative_prompt": cfg.negative_prompt,
            "negative_guidance_strength": cfg.negative_guidance_strength,
            "negative_guidance_steps": cfg.negative_guidance_steps,
            "cfg": denoise.cfg,
            "sampler": denoise.sampler,
            "scheduler": denoise.scheduler,
            "anatomy_review": cfg.anatomy_review,
            "visual_relay_mode": cfg.visual_relay_mode,
            "visual_relay_source_prefix": cfg.visual_relay_source_prefix,
            "visual_relay_target_prefix": cfg.visual_relay_target_prefix,
            "final_cleanup": cfg.run_final_cleanup,
            "final_cleanup_strength": cfg.final_cleanup_strength,
            "restoration_mode": cfg.restoration_mode,
            "restoration_strength": cfg.restoration_strength,
            "tonal_balance": cfg.run_tonal_balance,
            "prompt_style": cfg.prompt_style,
            "prompt_prefix": cfg.prompt_prefix,
            "loras": [
                {
                    "name": name,
                    "strength": strength,
                    "triggers": list(triggers),
                }
                for name, strength, triggers in cfg.resolve_lora_entries()
            ],
        }


@dataclass(frozen=True)
class JobImageControl:
    """Opaque uploaded image reference used for structural guidance."""

    image: str
    type: str = "depth"
    mode: str = "fast"
    strength: float = 1.0

    @classmethod
    def from_json(cls, value: object) -> JobImageControl | None:
        if value is None:
            return None
        if not isinstance(value, dict):
            raise InvalidJobRequest("control must be a JSON object")
        unknown = set(value) - {"image", "type", "mode", "strength"}
        if unknown:
            raise InvalidJobRequest(
                f"unknown control field: {sorted(unknown)[0]}"
            )
        image = _text(value.get("image"), "control.image")
        control_type = _text(
            value.get("type"),
            "control.type",
        )
        if control_type != "depth":
            raise InvalidJobRequest("control.type must be depth")
        mode = _text(value.get("mode", "fast"), "control.mode")
        if mode not in {"fast", "fidelity"}:
            raise InvalidJobRequest(
                "control.mode must be fast or fidelity"
            )
        raw_strength = value.get("strength", 1.0)
        if (
            isinstance(raw_strength, bool)
            or not isinstance(raw_strength, (int, float))
            or not math.isfinite(raw_strength)
        ):
            raise InvalidJobRequest(
                "control.strength must be a finite number"
            )
        strength = float(raw_strength)
        if not 0 < strength <= 2:
            raise InvalidJobRequest(
                "control.strength must be greater than 0 and at most 2"
            )
        return cls(
            image=image,
            type=control_type,
            mode=mode,
            strength=strength,
        )

    def as_json(self) -> dict[str, str | float]:
        return {
            "image": self.image,
            "type": self.type,
            "mode": self.mode,
            "strength": self.strength,
        }

    def apply(
        self,
        cfg: WorkflowConfig,
        resolve: Callable[[str], os.PathLike],
    ) -> WorkflowConfig:
        try:
            image = resolve(self.image)
        except (InvalidIdentityReference, OSError, ValueError) as exc:
            raise InvalidJobRequest(str(exc)) from exc
        control_cfg = cfg.with_structure_control(
            image,
            self.type,
            self.mode,
            self.strength,
        )
        try:
            validate_settings(control_cfg)
            validate_structure_control_models(control_cfg)
        except (
            FileNotFoundError,
            PermissionError,
            OSError,
            SafetensorError,
            ValueError,
        ) as exc:
            raise InvalidJobRequest(str(exc)) from exc
        return control_cfg


@dataclass(frozen=True)
class JobIdentityReferences:
    """Opaque IDs for the durable inputs of one Identity Edit job."""

    subject: str
    scene: str | None = None

    @classmethod
    def from_json(cls, value: object) -> JobIdentityReferences | None:
        if value is None:
            return None
        if not isinstance(value, dict):
            raise InvalidJobRequest("identity must be a JSON object")
        unknown = set(value) - {"subject", "scene"}
        if unknown:
            raise InvalidJobRequest(
                f"unknown identity field: {sorted(unknown)[0]}"
            )
        subject = _text(value.get("subject"), "identity.subject")
        scene = (
            _text(value["scene"], "identity.scene")
            if value.get("scene") is not None
            else None
        )
        return cls(subject=subject, scene=scene)

    def as_json(self) -> dict[str, str]:
        payload = {"subject": self.subject}
        if self.scene is not None:
            payload["scene"] = self.scene
        return payload

    def apply(
        self,
        cfg: WorkflowConfig,
        resolve: Callable[[str], os.PathLike],
    ) -> WorkflowConfig:
        try:
            subject = resolve(self.subject)
            scene = resolve(self.scene) if self.scene is not None else None
        except (InvalidIdentityReference, OSError, ValueError) as exc:
            raise InvalidJobRequest(str(exc)) from exc
        identity_cfg = cfg.with_identity_references(subject, scene)
        width, height = identity_cfg.resolve_size()
        if width * height > MAX_IDENTITY_PIXELS:
            raise InvalidJobRequest(
                "identity edit base image must not exceed "
                f"{MAX_IDENTITY_PIXELS:,} pixels"
            )
        try:
            validate_settings(identity_cfg)
            validate_identity_edit_models(identity_cfg)
        except (
            FileNotFoundError,
            PermissionError,
            OSError,
            SafetensorError,
            ValueError,
        ) as exc:
            raise InvalidJobRequest(str(exc)) from exc
        return identity_cfg


@dataclass(frozen=True)
class JobImageEdit:
    source: str
    mode: str = "instruction"
    mask: str | None = None
    strength: float = 1.0
    references: tuple[str, ...] = ()
    resolution: int | None = None
    use_source_size: bool = False

    @classmethod
    def from_json(cls, value: object) -> JobImageEdit | None:
        if value is None:
            return None
        if not isinstance(value, dict):
            raise InvalidJobRequest("edit must be a JSON object")
        unknown = set(value) - {"source", "mode", "mask", "strength", "references", "resolution", "use_source_size"}
        if unknown:
            raise InvalidJobRequest(f"unknown edit field: {sorted(unknown)[0]}")
        source = _text(value.get("source"), "edit.source")
        mode = _text(value.get("mode", "instruction"), "edit.mode")
        mask = _text(value["mask"], "edit.mask") if value.get("mask") is not None else None
        strength = _number(value.get("strength", 1.0), "edit.strength")
        if not 0 <= strength <= 1:
            raise InvalidJobRequest("edit.strength must be between 0 and 1")
        raw_refs = value.get("references")
        references: tuple[str, ...] = ()
        if raw_refs is not None:
            if not isinstance(raw_refs, list):
                raise InvalidJobRequest("edit.references must be a list of uploaded reference IDs")
            references = tuple(
                _text(item, f"edit.references[{index}]")
                for index, item in enumerate(raw_refs)
            )
        raw_resolution = value.get("resolution")
        resolution: int | None = None
        if raw_resolution is not None:
            if isinstance(raw_resolution, bool) or not isinstance(raw_resolution, int):
                raise InvalidJobRequest("edit.resolution must be an integer")
            if not (0 <= raw_resolution <= 4096) or (raw_resolution % 32 != 0):
                raise InvalidJobRequest("edit.resolution must be between 0 and 4096 and a multiple of 32")
            resolution = raw_resolution
        use_source_size = value.get("use_source_size", False)
        if not isinstance(use_source_size, bool):
            raise InvalidJobRequest("edit.use_source_size must be a boolean")
        return cls(source, mode, mask, strength, references, resolution, use_source_size)

    def as_json(self) -> dict:
        return {
            "source": self.source,
            "mode": self.mode,
            "strength": self.strength,
            **({"mask": self.mask} if self.mask else {}),
            **({"references": list(self.references)} if self.references else {}),
            **({"resolution": self.resolution} if self.resolution is not None else {}),
            **({"use_source_size": True} if self.use_source_size else {}),
        }

    def apply(self, cfg: WorkflowConfig, resolve: Callable[[str], os.PathLike]) -> WorkflowConfig:
        from .backends.registry import descriptor_for, get_backend
        from .bundles import backend_for_model
        from PIL import Image, ImageOps

        descriptor = descriptor_for(backend_for_model(cfg.model_root, cfg.dit_model_name))
        if self.mode not in descriptor.edit_modes:
            raise InvalidJobRequest(f"model {cfg.dit_model_name!r} does not support edit mode {self.mode!r}")
        if self.mask and not descriptor.edit_mask:
            raise InvalidJobRequest(f"model {cfg.dit_model_name!r} does not support edit masks")
        if self.mode == "inpaint" and not self.mask:
            raise InvalidJobRequest("inpaint requires edit.mask")
        max_refs = descriptor.max_references.get("edit", 1)
        if 1 + len(self.references) > max_refs:
            raise InvalidJobRequest(
                f"model {cfg.dit_model_name!r} supports at most {max_refs} edit reference image(s)"
            )
        try:
            source = resolve(self.source)
            extra_paths = tuple(os.fspath(resolve(ref_id)) for ref_id in self.references)
            mask = resolve(self.mask) if self.mask else None
            if mask is not None:
                with Image.open(source) as source_image, Image.open(mask) as mask_image:
                    if source_image.size != mask_image.size:
                        raise InvalidJobRequest("edit mask dimensions must match the source image")
            source_size: tuple[int, int] | None = None
            if self.use_source_size:
                with Image.open(source) as source_image:
                    source_size = ImageOps.exif_transpose(source_image).size
        except (InvalidIdentityReference, OSError, ValueError) as exc:
            if isinstance(exc, InvalidJobRequest):
                raise
            raise InvalidJobRequest(str(exc)) from exc
        updates: dict[str, Any] = {
            "edit_source_image": os.fspath(source),
            "edit_reference_images": extra_paths,
            "edit_mask_image": os.fspath(mask) if mask else None,
            "edit_mode": self.mode,
            "edit_strength": self.strength,
            "edit_resolution": self.resolution,
            "edit_use_source_size": self.use_source_size,
        }
        canvas = (
            get_backend(descriptor.backend_id).edit_canvas_dimensions(
                source_size[0], source_size[1], self.resolution,
            )
            if source_size is not None
            else None
        )
        if canvas is not None:
            updates["width"], updates["height"] = canvas
        if self.mode == "remove_background" and descriptor.output_alpha:
            updates["extension"] = "png"
        cfg = replace(cfg, **updates)
        # Only backends that declare the identity edit mode reach this point.
        if self.mode == "identity":
            cfg = cfg.with_identity_references(source)
            width, height = cfg.resolve_size()
            if width * height > MAX_IDENTITY_PIXELS:
                raise InvalidJobRequest(f"identity edit base image must not exceed {MAX_IDENTITY_PIXELS:,} pixels")
            try:
                validate_settings(cfg)
                validate_identity_edit_models(cfg)
            except (OSError, ValueError) as exc:
                raise InvalidJobRequest(str(exc)) from exc
        return cfg


@dataclass(frozen=True)
class JobStyleReferences:
    """One or two uploaded images used for Style Reference conditioning."""

    images: tuple[str, ...]

    @classmethod
    def from_json(cls, value: object) -> JobStyleReferences | None:
        if value is None:
            return None
        if not isinstance(value, dict):
            raise InvalidJobRequest(
                "style_reference must be a JSON object"
            )
        unknown = set(value) - {"images"}
        if unknown:
            raise InvalidJobRequest(
                "unknown style_reference field: "
                f"{sorted(unknown)[0]}"
            )
        raw_images = value.get("images")
        if not isinstance(raw_images, list):
            raise InvalidJobRequest(
                "style_reference.images must be an array"
            )
        images = tuple(
            _text(image, f"style_reference.images[{index}]")
            for index, image in enumerate(raw_images)
        )
        if not 1 <= len(images) <= 2:
            raise InvalidJobRequest(
                "style_reference.images must contain one or two IDs"
            )
        if len(set(images)) != len(images):
            raise InvalidJobRequest(
                "style_reference.images must contain unique IDs"
            )
        return cls(images)

    def as_json(self) -> dict[str, list[str]]:
        return {"images": list(self.images)}

    def apply(
        self,
        cfg: WorkflowConfig,
        resolve: Callable[[str], os.PathLike],
    ) -> WorkflowConfig:
        try:
            images = tuple(resolve(image) for image in self.images)
        except (InvalidIdentityReference, OSError, ValueError) as exc:
            raise InvalidJobRequest(str(exc)) from exc
        style_cfg = cfg.with_style_references(images, self.images)
        try:
            validate_settings(style_cfg)
            validate_style_reference_models(style_cfg)
        except (
            FileNotFoundError,
            PermissionError,
            OSError,
            SafetensorError,
            ValueError,
        ) as exc:
            raise InvalidJobRequest(str(exc)) from exc
        return style_cfg


def _snapshot_config(cfg: WorkflowConfig) -> dict[str, Any]:
    snapshot = asdict(cfg)
    for field_name in (
        "mcp_enabled",
        "mcp_host",
        "mcp_port",
    ):
        snapshot.pop(field_name)
    snapshot["dtype"] = str(cfg.dtype).removeprefix("torch.")
    return snapshot


def _restore_config(
    snapshot: object,
    *,
    legacy: bool = False,
) -> WorkflowConfig:
    if not isinstance(snapshot, dict):
        raise SubmittedJobSchemaError("invalid submitted-job config snapshot")
    values = dict(snapshot)
    for control, default in dlss5_runtime.LEGACY_CONTROLS.items():
        values.setdefault(f"dlss5_{control}", default)
    unknown = set(values) - {field.name for field in fields(WorkflowConfig)}
    if unknown:
        raise SubmittedJobSchemaError(
            f"unknown submitted-job config field: {sorted(unknown)[0]}"
        )
    dtype_name = values.pop("dtype", "bfloat16")
    dtype = _DTYPES.get(dtype_name)
    if dtype is None:
        raise SubmittedJobSchemaError(
            f"unsupported submitted-job dtype: {dtype_name!r}"
        )
    seedvr2_raw = values.pop("seedvr2", {})
    if not isinstance(seedvr2_raw, dict):
        raise SubmittedJobSchemaError(
            "invalid submitted-job SeedVR2 snapshot"
        )
    try:
        seedvr2 = SeedVR2Config(**seedvr2_raw)
        if "loras" in values:
            values["loras"] = [
                tuple(item) for item in values["loras"]
            ]
        for tuple_field in (
            "style_reference_images",
            "style_reference_ids",
            "edit_reference_images",
        ):
            if tuple_field in values:
                values[tuple_field] = tuple(values[tuple_field])
        raw_buckets = values.get("lora_trigger_buckets", [])
        if not isinstance(raw_buckets, (list, tuple)):
            raise ValueError("LoRA trigger buckets must be an array")
        buckets: list[LoraTriggerBucket] = []
        for index, item in enumerate(raw_buckets):
            if not isinstance(item, dict) or set(item) != {"name", "triggers"}:
                raise ValueError(
                    f"LoRA trigger bucket {index + 1} is invalid"
                )
            name = item["name"]
            triggers = item["triggers"]
            if not isinstance(name, str) or not isinstance(
                triggers,
                (list, tuple),
            ):
                raise ValueError(
                    f"LoRA trigger bucket {index + 1} is invalid"
                )
            if not all(isinstance(trigger, str) for trigger in triggers):
                raise ValueError(
                    f"LoRA trigger bucket {index + 1} is invalid"
                )
            buckets.append(LoraTriggerBucket(name, tuple(triggers)))
        values["lora_trigger_buckets"] = tuple(buckets)
        defaults = WorkflowConfig()
        if legacy:
            if not values.get(
                "run_tiled_redraw",
                defaults.run_tiled_redraw,
            ):
                values["run_color_match"] = False
            if not values.get("run_seedvr2", defaults.run_seedvr2):
                values["run_blend"] = False
        values["config_schema"] = defaults.config_schema
        cfg = replace(
            defaults,
            **values,
            dtype=dtype,
            seedvr2=seedvr2,
        )
        validate_settings(cfg)
    except (TypeError, ValueError) as exc:
        raise SubmittedJobSchemaError(
            f"invalid submitted-job config snapshot: {exc}"
        ) from exc
    return cfg


@dataclass(frozen=True)
class SubmittedJob:
    """Immutable snapshot of one submitted prompt and its execution state."""

    job_id: str
    sequence: int
    prompt: str
    parameters: JobParameters
    enhancement: JobEnhancement | None
    identity: JobIdentityReferences | None
    control: JobImageControl | None
    style_reference: JobStyleReferences | None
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
    request_schema_version: int | None = None
    edit: JobImageEdit | None = None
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
        if self.identity is not None:
            request["identity"] = self.identity.as_json()
        if self.control is not None:
            request["control"] = self.control.as_json()
        if self.style_reference is not None:
            request["style_reference"] = self.style_reference.as_json()
        if self.edit is not None:
            request["edit"] = self.edit.as_json()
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
            cfg: WorkflowConfig | None = None
            try:
                cfg = _restore_config(
                    self.config_snapshot,
                    legacy=_uses_legacy_snapshot_semantics(
                        self.request_schema_version
                    ),
                )
            except SubmittedJobSchemaError:
                if self.state not in {"succeeded", "failed", "cancelled"}:
                    raise
            if cfg is not None:
                base_width, base_height = cfg.resolve_size()
                output_width, output_height = expected_output_dimensions(
                    base_width,
                    base_height,
                    tiled_redraw_enabled=cfg.run_tiled_redraw,
                    tiled_redraw_upscale_by=cfg.tiled_redraw_upscale_by,
                    seedvr2_enabled=cfg.run_seedvr2,
                    seedvr2_resolution=cfg.seedvr2.resolution,
                    seedvr2_max_resolution=cfg.seedvr2.max_resolution,
                    model_upscale_enabled=cfg.run_model_upscale,
                    model_upscale_resolution=cfg.model_upscale_resolution,
                )
                plan = resolve_execution_plan(cfg)
                response["program"] = {
                    "version": PROGRAM_SCHEMA, "fingerprint": plan.fingerprint,
                    "backend": plan.render.foundation.backend_id, "bundle": plan.render.foundation.bundle_id,
                    "stages": [node.stage_id for node in plan.program_graph.ordered()],
                }
                response["effective"] = {
                    "params": JobParameters.effective_json(cfg),
                    "enhancement": JobEnhancement.from_config(cfg).as_json(),
                    "output": {
                        "subdir": self.output_subdir,
                        "format": cfg.extension,
                        "width": output_width,
                        "height": output_height,
                    },
                }
        return response

    def render_config(self, base: WorkflowConfig) -> WorkflowConfig:
        """Return the immutable submitted render config, or upgrade a v1 job."""
        if self.config_snapshot is not None:
            snapshot = _restore_config(
                self.config_snapshot,
                legacy=_uses_legacy_snapshot_semantics(
                    self.request_schema_version
                ),
            )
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
        legacy_base = (
            replace(
                base,
                run_final_cleanup=False,
                run_tonal_balance=False,
                prompt_style="off",
                prompt_prefix="",
            )
            if _uses_legacy_snapshot_semantics(
                self.request_schema_version
            )
            else base
        )
        return self.parameters.apply(
            legacy_base,
            self.prompt,
            self.output_subdir,
        )


@dataclass(frozen=True)
class _PreparedSubmission:
    prompt: str
    parameters: JobParameters
    enhancement: JobEnhancement | None
    identity: JobIdentityReferences | None
    control: JobImageControl | None
    style_reference: JobStyleReferences | None
    output_subdir: str
    output_format: str | None
    config_snapshot: dict[str, Any] | None
    request_json: str
    edit: JobImageEdit | None = None


class SubmittedJobQueue:
    """Thread-safe persistent queue shared by HTTP request and worker threads."""

    _SCHEMA_VERSION = 2
    _STATES = {"queued", "running", "succeeded", "failed"}
    _DATABASE_NAME = SUBMITTED_JOB_QUEUE_DATABASE_NAME

    def __init__(self, state_dir: str | os.PathLike):
        state = Path(state_dir).expanduser()
        state.mkdir(parents=True, exist_ok=True)
        self.path = resolve_sqlite_state(
            state,
            self._DATABASE_NAME,
        )
        self._lock = threading.RLock()
        # Finished rows never change, but serializing one restores, validates
        # and re-plans its config snapshot; keep the JSON keyed by the row.
        self._finished_json: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._finished_json_lock = threading.Lock()
        self._available = threading.Event()
        self._wake_callback: Callable[[], None] | None = None
        self._change_callback: Callable[[str, "SubmittedJob"], None] | None = None
        self._db = sqlite3.connect(
            self.path,
            timeout=30,
            check_same_thread=False,
        )
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.execute("PRAGMA busy_timeout=30000")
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
        if len(normalized) > MAX_PROMPT_CHARS:
            raise InvalidJobRequest(
                f"prompt must be at most {MAX_PROMPT_CHARS} characters"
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
        if version == 0 and "submitted_jobs" in tables:
            raise SubmittedJobSchemaError(
                f"unversioned submitted-job schema in {self.path}"
            )
        if version not in {0, 1, self._SCHEMA_VERSION}:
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
            persisted_version = (
                self._SCHEMA_VERSION if version == self._SCHEMA_VERSION else 1
            )
            self._db.execute(f"PRAGMA user_version={persisted_version}")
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
            identity = request.get("identity")
            if isinstance(identity, dict):
                for role in ("subject", "scene"):
                    reference_id = identity.get(role)
                    if isinstance(reference_id, str):
                        reference_ids.add(reference_id)
            control = request.get("control")
            if isinstance(control, dict):
                reference_id = control.get("image")
                if isinstance(reference_id, str):
                    reference_ids.add(reference_id)
            edit = request.get("edit")
            if isinstance(edit, dict):
                reference_ids.update(edit[role] for role in ("source", "mask") if isinstance(edit.get(role), str))
                extra_refs = edit.get("references")
                if isinstance(extra_refs, list):
                    reference_ids.update(
                        ref_id for ref_id in extra_refs if isinstance(ref_id, str)
                    )
            style_reference = request.get("style_reference")
            if isinstance(style_reference, dict):
                images = style_reference.get("images")
                if isinstance(images, list):
                    reference_ids.update(
                        image
                        for image in images
                        if isinstance(image, str)
                    )
        return reference_ids

    def active_identity_reference_ids(self) -> set[str]:
        """Backward-compatible alias for the shared managed-reference store."""

        return self.active_reference_ids()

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
        cfg = _restore_config(prepared.config_snapshot)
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
        """Submit one job only if no queued or running job already exists."""

        with JOB_DISPATCH_LOCK, self._lock:
            active = self._db.execute(
                """
                SELECT 1
                FROM submitted_jobs
                WHERE state IN ('queued', 'running')
                LIMIT 1
                """
            ).fetchone()
            if active is not None:
                return None
            return self.submit_many(
                [request],
                base_config,
                identity_resolver,
                default_output,
                allow_reserved_output=allow_reserved_output,
            )[0]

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
        edit = JobImageEdit.from_json(payload.get("edit"))
        raw_prompt = payload.get("prompt")
        if (
            edit is not None
            and edit.mode == "remove_background"
            and (raw_prompt is None or (isinstance(raw_prompt, str) and not raw_prompt.strip()))
        ):
            from .backends.qwen_image import REMOVE_BACKGROUND_PROMPT
            raw_prompt = REMOVE_BACKGROUND_PROMPT
        normalized = self._normalize_prompt(raw_prompt)
        draft = payload.get("draft", False)
        if not isinstance(draft, bool):
            raise InvalidJobRequest("draft must be true or false")
        promote = payload.get("promote")
        if promote is not None and (not isinstance(promote, str) or not JOB_ID_PATTERN.fullmatch(promote)):
            raise InvalidJobRequest("promote must be a job ID")
        if draft and promote is not None:
            raise InvalidJobRequest("draft and promote are mutually exclusive")
        if draft and payload.get("enhancement") is not None:
            raise InvalidJobRequest("draft cannot include enhancement; promote it after selection")
        parameters = JobParameters.from_json(payload.get("params"))
        identity = JobIdentityReferences.from_json(payload.get("identity"))
        control = JobImageControl.from_json(payload.get("control"))
        style_reference = JobStyleReferences.from_json(
            payload.get("style_reference")
        )
        if sum(
            item is not None
            for item in (identity, control, style_reference, edit)
        ) > 1:
            raise InvalidJobRequest(
                "identity, control, style_reference, and edit are mutually exclusive"
            )
        raw_output = payload.get("output")
        if default_output is not None:
            inherited_subdir, inherited_format = default_output
            if raw_output is None:
                raw_output = {
                    "subdir": inherited_subdir,
                    "format": inherited_format,
                }
            elif isinstance(raw_output, dict):
                raw_output = {
                    "subdir": inherited_subdir,
                    "format": inherited_format,
                    **raw_output,
                }
        output_subdir, output_format = normalize_job_output(
            raw_output,
            allow_reserved_output=allow_reserved_output,
        )
        config_snapshot = None
        enhancement = None
        if base_config is not None:
            raw_enhancement = payload.get("enhancement")
            enhancement = JobEnhancement.from_json(
                {"preset": "base-only", "revision": 1} if draft else raw_enhancement,
                base_config,
            )
            raw_tiled_redraw = (
                raw_enhancement.get("tiled_redraw")
                if isinstance(raw_enhancement, dict)
                else None
            )
            explicitly_enables_tiled_redraw = (
                isinstance(raw_tiled_redraw, dict)
                and raw_tiled_redraw.get("enabled") is True
            ) or (
                isinstance(raw_enhancement, dict)
                and raw_enhancement.get("preset") not in {None, "custom"}
                and enhancement.tiled_redraw.enabled
            )
            render_config = parameters.apply(
                base_config,
                normalized,
                output_subdir,
            )
            if promote is not None:
                original = self.get(promote)
                if original.state != "succeeded" or not original.config_snapshot or not original.config_snapshot.get("draft"):
                    raise InvalidJobRequest("promotion requires a succeeded draft job")
                if original.prompt != normalized or len(original.result_paths) != 1:
                    raise InvalidJobRequest("promotion requires the original draft prompt and one base image")
                if set(parameters.as_json()) - {"seed"} or (parameters.seed is not None and parameters.seed != original.config_snapshot.get("seed")):
                    raise InvalidJobRequest("promotion preserves the draft model and settings; only its original seed may be supplied")
                path = Path(original.result_paths[0]).resolve()
                if not path.is_relative_to(Path(base_config.job_output_dir).resolve()) or not path.is_file():
                    raise InvalidJobRequest("draft base image is unavailable")
                render_config = replace(_restore_config(original.config_snapshot), prompt=normalized,
                                        subdir=output_subdir,
                                        promote_job_id=promote, promote_image=str(path), draft=False)
                enhancement_base = (
                    replace(base_config, run_tiled_redraw=False, run_color_match=False)
                    if raw_enhancement is None
                    else base_config
                )
                enhancement = JobEnhancement.from_json(raw_enhancement, enhancement_base)
                if enhancement.tiled_redraw.enabled and not enhancement.tiled_redraw.model:
                    raise InvalidJobRequest("promotion cannot rerun tiled redraw or color matching")
                if enhancement.color_match.enabled and not (
                    enhancement.tiled_redraw.enabled and enhancement.tiled_redraw.model
                ):
                    raise InvalidJobRequest("promotion cannot rerun tiled redraw or color matching")
            if draft:
                if render_config.batch_size != 1:
                    raise InvalidJobRequest("draft requires batch-size=1 so one base can be promoted")
                render_config = replace(render_config, draft=True, extension="png", run_final_cleanup=False, restoration_mode="off", run_tonal_balance=False)
                output_format = "png"
            if output_format is not None:
                render_config = replace(
                    render_config,
                    extension=output_format,
                )
            render_config = enhancement.apply(
                render_config,
                validate_resources=payload.get("enhancement") is not None,
            )
            if edit is not None:
                if identity_resolver is None:
                    raise InvalidJobRequest("image edit is unavailable in this service")
                render_config = edit.apply(render_config, identity_resolver)
            if identity is not None:
                if identity_resolver is None:
                    raise InvalidJobRequest(
                        "identity edit is unavailable in this service"
                    )
                render_config = identity.apply(
                    render_config,
                    identity_resolver,
                )
            if control is not None:
                if identity_resolver is None:
                    raise InvalidJobRequest(
                        "structure control is unavailable in this service"
                    )
                render_config = control.apply(
                    render_config,
                    identity_resolver,
                )
            if style_reference is not None:
                if identity_resolver is None:
                    raise InvalidJobRequest(
                        "Style Reference is unavailable in this service"
                    )
                explicit_loras = (
                    render_config.resolve_loras()
                    if parameters.loras is not None
                    else []
                )
                explicit_lora_catalog = (
                    render_config.resolve_lora_catalog()
                )
                explicit_compatible_loras = {
                    name
                    for name, entry in explicit_lora_catalog.items()
                    if (
                        entry.kind == "character"
                        or entry.style_reference_compatible
                    )
                }
                explicit_character_count = sum(
                    explicit_lora_catalog.get(name) is not None
                    and explicit_lora_catalog[name].kind == "character"
                    for name, _strength in explicit_loras
                )
                if (
                    parameters.performance_mode
                    not in {None, "standard"}
                    or parameters.variation_mode
                    not in {None, "stable"}
                    or parameters.visual_relay_mode
                    not in {None, "off"}
                    or parameters.anatomy_review is True
                    or (
                        parameters.negative_guidance_strength
                        is not None
                        and parameters.negative_guidance_strength != 0
                    )
                    or (
                        parameters.loras is not None
                        and (
                            explicit_character_count > 1
                            or any(
                                name not in explicit_compatible_loras
                                for name, _strength in explicit_loras
                            )
                        )
                    )
                    or explicitly_enables_tiled_redraw
                ):
                    raise InvalidJobRequest(
                        "Style Reference requires Standard/Stable, at most "
                        "one catalogued character, only explicitly compatible "
                        "LoRAs, no other guidance modes, and no tiled redraw"
                    )
                render_config = style_reference.apply(
                    render_config,
                    identity_resolver,
                )
                enhancement = JobEnhancement.from_config(render_config)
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
            config_snapshot = _snapshot_config(render_config)
        elif (
            draft or promote is not None or parameters.as_json()
            or payload.get("enhancement") is not None
            or identity is not None
            or control is not None
            or style_reference is not None
            or edit is not None
            or output_subdir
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
                "identity": (
                    identity.as_json() if identity is not None else None
                ),
                "control": (
                    control.as_json() if control is not None else None
                ),
                "style_reference": (
                    style_reference.as_json()
                    if style_reference is not None
                    else None
                ),
                **({"edit": edit.as_json()} if edit is not None else {}),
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
            identity=identity,
            control=control,
            style_reference=style_reference,
            output_subdir=output_subdir,
            output_format=output_format,
            config_snapshot=config_snapshot,
            request_json=request_json,
            edit=edit,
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

        candidates = list(requests)
        if not candidates:
            raise InvalidJobRequest("at least one job request is required")
        prepared = [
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
                        identity=item.identity,
                        control=item.control,
                        style_reference=item.style_reference,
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
                        request_schema_version=JOB_REQUEST_SCHEMA_VERSION,
                        edit=item.edit,
                    )
                )
            if before_commit is not None:
                before_commit(jobs, self._db)
            self._db.execute(f"PRAGMA user_version={self._SCHEMA_VERSION}")
            self._available.set()
        self._counts_changed(len(jobs), queued=len(jobs))
        for job in jobs:
            self._notify_change("queued", job)
        self._notify_worker()
        return jobs

    def get(self, job_id: str) -> SubmittedJob:
        if not isinstance(job_id, str) or not JOB_ID_PATTERN.fullmatch(job_id):
            raise JobNotFoundError("submitted job not found")
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM submitted_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if row is None:
            raise JobNotFoundError("submitted job not found")
        return self._record(row)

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
                if not JOB_ID_PATTERN.fullmatch(cursor):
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
        return [self._record(row) for row in rows], next_cursor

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
        with self._finished_json_lock:
            cached = self._finished_json.get(key)
            if cached is not None:
                self._finished_json.move_to_end(key)
                return copy.deepcopy(cached)
        payload = self._record(row).as_json()
        with self._finished_json_lock:
            self._finished_json[key] = copy.deepcopy(payload)
            while len(self._finished_json) > FINISHED_JOB_JSON_CACHE_SIZE:
                self._finished_json.popitem(last=False)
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

    def cancel_requested(self, job_id: str) -> bool:
        with self._lock:
            row = self._db.execute("SELECT request_json FROM submitted_jobs WHERE job_id=?", (job_id,)).fetchone()
        return bool(row is not None and json.loads(row["request_json"]).get("_cancel_requested"))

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

    def cancel_queued(self) -> int:
        """Clear the entire backlog, returning how many jobs were dropped.

        Running work is left alone: the queue only owns what has not yet
        been claimed.
        """
        return len(self.cancel_queued_jobs())

    def cancel_queued_jobs(self) -> tuple[SubmittedJob, ...]:
        """Clear the backlog and return immutable snapshots of dropped jobs."""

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

    def queued_with_output_subdir(
        self,
        output_subdir: str,
    ) -> tuple[SubmittedJob, ...]:
        """Return queued jobs routed to an exact output subdirectory."""

        with self._lock:
            rows = self._db.execute(
                """
                SELECT *
                FROM submitted_jobs
                WHERE state = 'queued'
                ORDER BY sequence
                """
            )
            return tuple(
                job
                for row in rows
                if (job := self._record(row)).output_subdir == output_subdir
            )

    def transfer_queued_to(
        self,
        target: SubmittedJobQueue,
        job_id: str,
        *,
        output_subdir: str,
    ) -> SubmittedJob | None:
        """Idempotently move one queued job to another queue database."""

        if target is self:
            raise ValueError("job transfer requires a different target queue")
        normalized_subdir, _format = normalize_job_output(
            {"subdir": output_subdir},
            allow_reserved_output=True,
        )
        inserted = False
        removed: SubmittedJob | None = None
        with JOB_DISPATCH_LOCK, self._lock, target._lock:
            row = self._db.execute(
                """
                SELECT *
                FROM submitted_jobs
                WHERE job_id = ? AND state = 'queued'
                """,
                (job_id,),
            ).fetchone()
            if row is None:
                return None
            removed = self._record(row)
            request = json.loads(row["request_json"])
            raw_output = request.get("output")
            output = {"subdir": normalized_subdir}
            if isinstance(raw_output, dict) and raw_output.get("format"):
                output["format"] = raw_output["format"]
            request["output"] = output
            request_json = json.dumps(
                request,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            existing = target._db.execute(
                "SELECT request_json FROM submitted_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if existing is None:
                with target._db:
                    target._db.execute(
                        """
                        INSERT INTO submitted_jobs(
                            job_id, request_json, state, attempts, created_at
                        ) VALUES (?, ?, 'queued', ?, ?)
                        """,
                        (
                            job_id,
                            request_json,
                            int(row["attempts"]),
                            int(row["created_at"]),
                        ),
                    )
                inserted = True
            elif str(existing["request_json"]) != request_json:
                raise RuntimeError(
                    f"target queue contains conflicting job {job_id}"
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
                    raise RuntimeError(
                        f"submitted job {job_id} is no longer queued"
                    )
            self._sync_available_locked()
            target._sync_available_locked()
        self._counts_changed(1, queued=-1)
        if inserted:
            target._counts_changed(1, queued=1)
        moved = target.get(job_id)
        self._notify_change("cancelled", removed)
        if inserted:
            target._notify_worker()
            target._notify_change("queued", moved)
        return moved

    def claim_next(self) -> SubmittedJob | None:
        with JOB_DISPATCH_LOCK, self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                row = self._db.execute(
                    """
                    SELECT * FROM submitted_jobs
                    WHERE state = 'queued'
                    ORDER BY sequence
                    LIMIT 1
                    """
                ).fetchone()
                if row is None:
                    self._available.clear()
                    self._db.commit()
                    return None
                queued = self._record(row)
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
        self._counts_changed(1, queued=-1, running=1)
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
        if schema_version not in {
            None,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            JOB_REQUEST_SCHEMA_VERSION,
        }:
            raise SubmittedJobSchemaError(
                f"unsupported submitted-job request schema {schema_version}"
            )
        raw_parameters = request.get("params")
        if (
            schema_version != JOB_REQUEST_SCHEMA_VERSION
            and isinstance(raw_parameters, dict)
        ):
            raw_loras = raw_parameters.get("loras")
            if isinstance(raw_loras, list):
                raw_parameters = dict(raw_parameters)
                raw_parameters["loras"] = [
                    (
                        {**item, "triggers": []}
                        if isinstance(item, dict) and "triggers" not in item
                        else item
                    )
                    for item in raw_loras
                ]
        parameters = JobParameters.from_json(raw_parameters)
        config_snapshot = request.get("config")
        terminal_state = row["state"] in {"succeeded", "failed", "cancelled"}
        if request.get("enhancement") is not None:
            if config_snapshot is not None:
                try:
                    base = _restore_config(
                        config_snapshot,
                        legacy=_uses_legacy_snapshot_semantics(
                            schema_version
                        ),
                    )
                except SubmittedJobSchemaError:
                    if not terminal_state:
                        raise
                    base = WorkflowConfig()
            else:
                base = WorkflowConfig()
            enhancement = JobEnhancement.from_json(
                request.get("enhancement"),
                base,
            )
        elif (
            config_snapshot is not None
            and not _uses_legacy_snapshot_semantics(schema_version)
        ):
            try:
                enhancement = JobEnhancement.from_config(
                    _restore_config(config_snapshot)
                )
            except SubmittedJobSchemaError:
                if not terminal_state:
                    raise
                enhancement = None
        else:
            enhancement = None
        identity = JobIdentityReferences.from_json(request.get("identity"))
        control = JobImageControl.from_json(request.get("control"))
        style_reference = JobStyleReferences.from_json(
            request.get("style_reference")
        )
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
            identity=identity,
            control=control,
            style_reference=style_reference,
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
            request_schema_version=schema_version,
            edit=JobImageEdit.from_json(request.get("edit")),
            timings=(dict(result["timings"]) if result is not None and isinstance(result.get("timings"), dict) else None),
        )


class IdleJobQueue(SubmittedJobQueue):
    """Persistent queue reserved for lowest-priority generated work."""

    _DATABASE_NAME = IDLE_JOB_QUEUE_DATABASE_NAME
