"""Submitted job requests: the parameters, enhancement layers, references
and outputs a job may ask for, validated and applied to a configuration."""

from __future__ import annotations

import functools
import math
import os
import secrets
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Literal

import torch
from safetensors import SafetensorError

from . import dlss5, loaders, restoration, visual_relay
from .backends.base import BACKEND_TOGGLES, BackendDescriptor, features_off
from .identity_references import InvalidIdentityReference
from .image_output import ALPHA_OUTPUT_FORMAT, OUTPUT_EXTENSIONS
from .output_paths import COMPARISON_OUTPUT_DIRECTORY, IDLE_OUTPUT_DIRECTORY
from .planning import ACCELERATION_MODES, ExecutionPlan, resolve_execution_plan
from .profiles import enhancement_preset_names, get_enhancement_preset, resolve_enhancement_preset
from .limits import MAX_DECODE_VAE_ID_PARTS, MAX_LORA_ID_PARTS, MAX_MODEL_ID_LENGTH, MAX_MODEL_ID_PARTS, MAX_PROMPT_LENGTH, MAX_SAMPLING_STEPS, MAX_SEED, MAX_SEEDVR2_SEED
from .seedvr2 import SeedVR2Config
from .validation import validate_enhancement_models, validate_reference_models, validate_settings
from .workflow_config import LoraTriggerBucket, WorkflowConfig
from .fields import int_field, number_field, text_field
from .backends.registry import descriptor_for, get_backend, validate_lora
from .model_layout import vae_latent_arch
from .bundles import BundleError, backend_for_model, descriptor_for_model
from .prompt_styles import MAX_PROMPT_PREFIX_LENGTH, PROMPT_STYLE_CHOICES


#: Images one job may render together from one prompt (seeds seed .. seed + n - 1).
MAX_JOB_BATCH_SIZE = 8
MAX_JOB_SUBDIR_CHARS = 1_024
MAX_JOB_LORAS = 16
MAX_JOB_LORA_STRENGTH = 10.0

JOB_PARAMETER_NAMES = frozenset(
    {
        "seed",
        "acceleration_mode",
        "workflow",
        "width",
        "height",
        "steps",
        "batch_size",
        "model",
        "decode_vae",
        "vae_degrid",
        "magic_prompt",
        "snapback",
        "negative_prompt",
        "negative_guidance_strength",
        "negative_guidance_steps",
        "prompt_adherence_strength",
        "cfg",
        "sampler",
        "scheduler",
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


class InvalidJobRequest(ValueError):
    """Raised when a submitted job request is invalid."""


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


_text = functools.partial(text_field, error=InvalidJobRequest)


def _model_id(
    value: object,
    name: str = "params.model",
    *,
    max_parts: int = MAX_MODEL_ID_PARTS,
) -> str:
    model = _text(value, name)
    parts = model.split("/")
    if (
        len(model) > MAX_MODEL_ID_LENGTH
        or model in {".", ".."}
        or "\\" in model
        or Path(model).is_absolute()
        or any(part in {"", ".", ".."} for part in parts)
        or len(parts) > max_parts
    ):
        raise InvalidJobRequest(f"{name} must be a model ID, not a path")
    return model


#: The configuration field each request parameter sets when given.
REQUEST_CONFIG_FIELDS: dict[str, str] = {
    **{name: name for name in (
        "seed", "acceleration_mode", "width", "height", "steps", "batch_size", "negative_prompt",
        "negative_guidance_strength", "negative_guidance_steps", "prompt_adherence_strength", "cfg",
        "scheduler", "visual_relay_mode",
        "visual_relay_source_prefix", "visual_relay_target_prefix", "prompt_style", "prompt_prefix",
        "final_cleanup_strength", "restoration_mode", "restoration_strength", *BACKEND_TOGGLES,
    )},
    "tonal_balance": "run_tonal_balance",
    "final_cleanup": "run_final_cleanup",
    "model": "dit_model_name",
    "decode_vae": "decode_vae_name",
    "sampler": "sampler_name",
}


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


def _loras(value: object, name: str = "params.loras") -> tuple[JobLora, ...]:
    if not isinstance(value, list):
        raise InvalidJobRequest(f"{name} must be an array")
    if len(value) > MAX_JOB_LORAS:
        raise InvalidJobRequest(
            f"{name} must hold at most {MAX_JOB_LORAS} adapters"
        )
    stack: list[JobLora] = []
    seen: set[str] = set()
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise InvalidJobRequest(
                f"{name}[{index}] must be a JSON object"
            )
        unknown = set(item) - {
            "name",
            "strength",
            "triggers",
            "trigger_disabled",
        }
        if unknown:
            raise InvalidJobRequest(
                f"unknown {name}[{index}] field: {sorted(unknown)[0]}"
            )
        if not {"name", "strength", "triggers"} <= set(item):
            raise InvalidJobRequest(
                f"{name}[{index}] requires a name, strength, and triggers"
            )
        lora_name = _model_id(
            item["name"],
            f"{name}[{index}].name",
            max_parts=MAX_LORA_ID_PARTS,
        )
        if lora_name in seen:
            raise InvalidJobRequest(
                f"{name}[{index}].name is listed more than once"
            )
        seen.add(lora_name)
        strength = _number(
            item["strength"],
            f"{name.removeprefix('params.')}[{index}].strength",
        )
        if abs(strength) > MAX_JOB_LORA_STRENGTH:
            raise InvalidJobRequest(
                f"{name}[{index}].strength must be between "
                f"-{MAX_JOB_LORA_STRENGTH} and {MAX_JOB_LORA_STRENGTH}"
            )
        raw_triggers = item["triggers"]
        if not isinstance(raw_triggers, list):
            raise InvalidJobRequest(
                f"{name}[{index}].triggers must be an array"
            )
        triggers: list[str] = []
        seen_triggers: set[str] = set()
        for trigger_index, raw_trigger in enumerate(raw_triggers):
            trigger = _text(
                raw_trigger,
                f"{name}[{index}].triggers[{trigger_index}]",
            )
            if len(trigger) > MAX_PROMPT_LENGTH:
                raise InvalidJobRequest(
                    f"{name}[{index}].triggers[{trigger_index}] must be "
                    f"at most {MAX_PROMPT_LENGTH} characters"
                )
            if trigger in seen_triggers:
                raise InvalidJobRequest(
                    f"{name}[{index}].triggers contains duplicate "
                    f"trigger {trigger!r}"
                )
            seen_triggers.add(trigger)
            triggers.append(trigger)
        trigger_disabled = item.get("trigger_disabled", False)
        if not isinstance(trigger_disabled, bool):
            raise InvalidJobRequest(
                f"{name}[{index}].trigger_disabled must be a boolean"
            )
        if trigger_disabled and triggers:
            raise InvalidJobRequest(
                f"{name}[{index}] cannot disable automatic triggers "
                "and select a trigger"
            )
        stack.append(
            JobLora(lora_name, strength, tuple(triggers), trigger_disabled)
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
        policy = item["trigger_policy"] if item else "optional"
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
    if output_format not in OUTPUT_EXTENSIONS:
        raise InvalidJobRequest(
            f"output.format must be one of: {', '.join(OUTPUT_EXTENSIONS)}"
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


def reference_mode_prompt(
    params: object, mode: str, base_config: WorkflowConfig | None,
) -> str | None:
    """Prompt the job's model publishes for ``mode`` when the request has none."""

    if base_config is None:
        return None
    raw_model = params.get("model") if isinstance(params, dict) else None
    model = (
        _model_id(raw_model, "params.model")
        if raw_model is not None
        else base_config.dit_model_name
    )
    descriptor = descriptor_for_model(base_config.model_root, model)
    if descriptor is None:
        return None
    reference_mode = descriptor.reference_mode(mode)
    if reference_mode is None or not reference_mode.default_prompt:
        return None
    return reference_mode.default_prompt


def _refine_defaults(model_root: str, model: object) -> Any:
    """``RefineDefaults`` published by ``model``'s backend, if any."""

    if not isinstance(model, str):
        return None
    descriptor = descriptor_for_model(model_root, model)
    return descriptor.refine_defaults if descriptor is not None else None


def _refine_backend(model_root: str, model: object) -> str | None:
    """Backend ID of refine ``model``, or None when it cannot be resolved."""

    if not isinstance(model, str) or not model:
        return None
    try:
        return backend_for_model(model_root, model)
    except (ValueError, FileNotFoundError):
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
    cfg: float = 1.0

    def as_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["seed"] = str(self.seed)
        # Always explicit: an omitted list inherits the configured Refine
        # LoRAs, so an empty stack must survive a round trip as empty.
        payload["loras"] = [lora.as_json() for lora in self.loras]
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


def _optional_model_id(value: object, name: str) -> str | None:
    return None if value is None else _model_id(value, name)


def _tiled_redraw_seed(value: object, name: str) -> int:
    if isinstance(value, str) and value.strip().casefold() == "random":
        return secrets.randbits(64)
    return _seed(value, name, MAX_SEED)


def _dlss5_seed(value: object, name: str) -> int | str:
    if value == "generation":
        return "generation"
    return _seed(value, name, dlss5.MAX_SEED)


#: Each editable field of each enhancement stage, keyed by wire name (also
#: the stage dataclass field): the configuration field holding it
#: (``seedvr2.<name>`` for the SeedVR2 settings) and how a request's value is
#: read. A stage section may only name these fields; omitted ones keep the
#: configured value. Sections are checked in this order and fields are parsed
#: in table order, which fixes which error a request with several problems
#: reports.
_ENHANCEMENT_STAGE_FIELDS: dict[str, dict[str, tuple[str, Callable[[object, str], Any]]]] = {
    "tiled_redraw": {
        "enabled": ("run_tiled_redraw", _boolean),
        # An empty refine model means the job's main model.
        "model": ("tiled_redraw_model_name", lambda value, name: (
            None if value is None or value == "" else _model_id(value, name)
        )),
        "loras": ("tiled_redraw_loras", _loras),
        "upscale_model": ("upscale_model_name", _model_id),
        "upscale_by": ("tiled_redraw_upscale_by", _number),
        "steps": ("tiled_redraw_steps", _integer),
        "sampler": ("tiled_redraw_sampler_name", _text),
        "scheduler": ("tiled_redraw_scheduler", _text),
        "denoise": ("tiled_redraw_denoise", _number),
        "cfg": ("tiled_redraw_cfg", _number),
        "traversal": ("tiled_redraw_traversal", _text),
        "seed": ("tiled_redraw_seed", _tiled_redraw_seed),
    },
    "color_match": {
        "enabled": ("run_color_match", _boolean),
        "method": ("color_match_method", _text),
        "strength": ("color_match_strength", _number),
    },
    "seedvr2": {
        "enabled": ("run_seedvr2", _boolean),
        "model": ("seedvr2.dit_model", _model_id),
        "resolution": ("seedvr2.resolution", _integer),
        "max_resolution": ("seedvr2.max_resolution", _integer),
        "color_correction": ("seedvr2.color_correction", _text),
        "seed": ("seedvr2.seed", lambda value, name: _seed(value, name, MAX_SEEDVR2_SEED)),
    },
    "blend": {
        "enabled": ("run_blend", _boolean),
        "upscale_model": ("blend_upscale_model_name", _model_id),
        "refiner_model": ("blend_refiner_model_name", _optional_model_id),
        "factor": ("blend_factor", _number),
        "mode": ("blend_mode", _text),
    },
    "model_upscale": {
        "enabled": ("run_model_upscale", _boolean),
        "model": ("model_upscale_name", _model_id),
        "resolution": ("model_upscale_resolution", _integer),
    },
    "dlss5": {
        "position": ("dlss5_position", _text),
        "enabled": ("run_dlss5", _boolean),
        "intensity": ("dlss5_intensity", _number),
        "style": ("dlss5_style", _integer),
        "tone": ("dlss5_tone", _number),
        "structure": ("dlss5_structure", _number),
        "skin": ("dlss5_skin", _number),
        "auto_mask": ("dlss5_auto_mask", _boolean),
        "seed": ("dlss5_seed", _dlss5_seed),
    },
}
ENHANCEMENT_STAGE_TYPES: dict[str, type] = {
    "tiled_redraw": JobTiledRedraw,
    "color_match": JobColorMatch,
    "seedvr2": JobSeedVR2,
    "blend": JobBlend,
    "model_upscale": JobModelUpscale,
    "dlss5": JobDLSS5,
}


def _stage_from_config(stage: str, cfg: WorkflowConfig) -> Any:
    """``stage``'s settings as ``cfg`` holds them."""
    values = {}
    for field, (path, _parse) in _ENHANCEMENT_STAGE_FIELDS[stage].items():
        owner, _, name = path.rpartition(".")
        values[field] = getattr(getattr(cfg, owner) if owner else cfg, name)
    if "loras" in values:
        values["loras"] = tuple(JobLora(name, strength, ()) for name, strength in values["loras"])
    return ENHANCEMENT_STAGE_TYPES[stage](**values)


def _merge_stage(
    current: Any,
    section: Mapping[str, object],
    stage: str,
    fallbacks: Mapping[str, Any],
) -> Any:
    """``current`` with each field the request names parsed from ``section``;
    an omitted field takes ``fallbacks`` first, then the current value."""
    changes = {
        field: (
            parse(section[field], f"enhancement.{stage}.{field}")
            if field in section
            else fallbacks[field]
        )
        for field, (_path, parse) in _ENHANCEMENT_STAGE_FIELDS[stage].items()
        if field in section or field in fallbacks
    }
    return replace(current, **changes)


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
            **{stage: _stage_from_config(stage, cfg) for stage in _ENHANCEMENT_STAGE_FIELDS},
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
        *,
        source_model: str | None = None,
        canvas: tuple[int, int] | None = None,
    ) -> JobEnhancement:
        """Merge request ``value`` over ``base``'s configured enhancement.

        ``base.dit_model_name`` is the job's main model; ``source_model`` is the
        main model the configured refine settings were made for (``base``'s
        own when omitted) and ``canvas`` the base size the refine scale is
        chosen for.
        """
        if value is None:
            value = {}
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

        sections = {
            stage: _stage(value.get(stage), stage, frozenset(parsers))
            for stage, parsers in _ENHANCEMENT_STAGE_FIELDS.items()
        }
        tiled = sections["tiled_redraw"]
        current = cls.from_config(configured)
        if "model" in tiled:
            # Validate before the name reaches filesystem lookups.
            tiled = {
                **tiled,
                "model": (
                    None if tiled["model"] in (None, "")
                    else _model_id(tiled["model"], "enhancement.tiled_redraw.model")
                ),
            }
            sections["tiled_redraw"] = tiled
        # The configured refine settings were made for one refine backend:
        # the configured refine model's, or the configured main model's when
        # Refine reuses it. An empty refine model means the job's main model.
        refine_model = tiled["model"] if "model" in tiled else current.tiled_redraw.model
        configured_backend = _refine_backend(
            base.model_root, current.tiled_redraw.model or source_model or base.dit_model_name,
        )
        refine_backend = _refine_backend(base.model_root, refine_model or base.dit_model_name)
        # The refine model's published preset fills whatever the request leaves
        # out whenever the configured values were not made for it: a packaged
        # preset, a newly named refine model, or a different refine backend.
        refine_preset = (
            _refine_defaults(base.model_root, refine_model or base.dit_model_name)
            if (
                preset != "custom"
                or (refine_model and refine_model != current.tiled_redraw.model)
                or refine_backend != configured_backend
            )
            else None
        )
        redraw_fallbacks: dict[str, Any] = {}
        color_match_fallbacks: dict[str, Any] = {}
        if refine_preset is not None:
            width, height = canvas or base.resolve_size()
            redraw_fallbacks = {
                "steps": refine_preset.steps,
                "sampler": refine_preset.sampler,
                "scheduler": refine_preset.scheduler,
                "denoise": refine_preset.denoise,
                "cfg": refine_preset.cfg,
                "upscale_by": refine_preset.upscale_for(width, height),
            }
            if tiled.get("enabled", current.tiled_redraw.enabled):
                color_match_fallbacks = {"enabled": refine_preset.color_match}
        if refine_backend != configured_backend:
            # LoRAs of another backend cannot load here; an omitted list
            # then means none.
            redraw_fallbacks["loras"] = ()

        def merged(stage: str, fallbacks: Mapping[str, Any] | None = None) -> Any:
            return _merge_stage(
                getattr(current, stage),
                sections[stage],
                stage,
                fallbacks or {},
            )

        normalized = cls(
            preset=preset,
            revision=revision,
            model_upscale=merged("model_upscale"),
            dlss5=merged("dlss5"),
            tiled_redraw=merged("tiled_redraw", redraw_fallbacks),
            color_match=merged("color_match", color_match_fallbacks),
            seedvr2=merged("seedvr2"),
            blend=merged("blend"),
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

    def apply(
        self,
        base: WorkflowConfig,
        *,
        validate_resources: bool = True,
    ) -> WorkflowConfig:
        changes: dict[str, Any] = {
            "enhancement_preset": self.preset,
            "enhancement_revision": self.revision or 0,
        }
        seedvr2: dict[str, Any] = {}
        for stage, stage_fields in _ENHANCEMENT_STAGE_FIELDS.items():
            settings = getattr(self, stage)
            for field, (path, _parse) in stage_fields.items():
                value = getattr(settings, field)
                if field == "loras":
                    value = tuple((entry.name, entry.strength) for entry in value)
                owner, _, name = path.rpartition(".")
                (seedvr2 if owner else changes)[name] = value
        cfg = replace(base, **changes, seedvr2=replace(base.seedvr2, **seedvr2))
        try:
            validate_settings(cfg)
            if validate_resources:
                validate_enhancement_models(cfg)
        except (FileNotFoundError, PermissionError, OSError, ValueError) as exc:
            raise InvalidJobRequest(str(exc)) from exc
        return cfg


def _job_seed(raw: object) -> int:
    if isinstance(raw, str) and raw.strip().lower() == "random":
        return secrets.randbits(64)
    seed = _integer(raw, "seed")
    if not 0 <= seed <= MAX_SEED:
        raise InvalidJobRequest("params.seed must be an unsigned 64-bit integer or 'random'")
    return seed


def _workflow_id(raw: object) -> str:
    workflow = _text(raw, "params.workflow")
    if len(workflow) > 64 or not all(ch.isalnum() or ch in "-_" for ch in workflow):
        raise InvalidJobRequest("params.workflow must be a model workflow ID")
    return workflow


def _choice(name: str, choices: Callable[[], Sequence[str]]) -> Callable[[object], str]:
    """A parser accepting one of ``choices()``, listed in that order when not."""
    def parse(raw: object) -> str:
        selected = _text(raw, f"params.{name}")
        if selected not in (allowed := choices()):
            raise InvalidJobRequest(f"params.{name} must be one of: {', '.join(allowed)}")
        return selected
    return parse


def _restoration_mode(raw: object) -> str:
    mode = _text(raw, "params.restoration_mode")
    try:
        restoration.validate_mode(mode)
    except ValueError as exc:
        raise InvalidJobRequest(str(exc)) from exc
    return mode


def _bounded_int(name: str, maximum: int) -> Callable[[object], int]:
    return lambda raw: int_field(raw, f"params.{name}", minimum=1, maximum=maximum, error=InvalidJobRequest)


def _unit_number(name: str) -> Callable[[object], float]:
    return lambda raw: number_field(raw, f"params.{name}", (0, 1), error=InvalidJobRequest)


def _bounded_text(name: str, maximum: int) -> Callable[[object], str]:
    return lambda raw: _text(raw, f"params.{name}", maximum, allow_empty=True)


def _flag(name: str) -> Callable[[object], bool]:
    return lambda raw: _boolean(raw, f"params.{name}")


#: How each job parameter is read, in the order its errors are reported.
_PARAMETER_PARSERS: dict[str, Callable[[object], Any]] = {
    "seed": _job_seed,
    "acceleration_mode": _choice("acceleration_mode", lambda: sorted(ACCELERATION_MODES)),
    "workflow": _workflow_id,
    "width": lambda raw: _integer(raw, "width"),
    "height": lambda raw: _integer(raw, "height"),
    "steps": _bounded_int("steps", MAX_SAMPLING_STEPS),
    "batch_size": _bounded_int("batch_size", MAX_JOB_BATCH_SIZE),
    "model": lambda raw: _model_id(raw, "params.model"),
    "decode_vae": lambda raw: _model_id(raw, "params.decode_vae", max_parts=MAX_DECODE_VAE_ID_PARTS),
    "negative_prompt": _bounded_text("negative_prompt", MAX_PROMPT_LENGTH),
    "negative_guidance_strength": lambda raw: _number(raw, "negative_guidance_strength"),
    "negative_guidance_steps": _bounded_int("negative_guidance_steps", MAX_SAMPLING_STEPS),
    "prompt_adherence_strength": lambda raw: _number(raw, "prompt_adherence_strength"),
    "cfg": lambda raw: _number(raw, "cfg"),
    "sampler": lambda raw: _text(raw, "params.sampler"),
    "scheduler": lambda raw: _text(raw, "params.scheduler"),
    "visual_relay_mode": _choice("visual_relay_mode", visual_relay.modes),
    "visual_relay_source_prefix": _bounded_text("visual_relay_source_prefix", visual_relay.MAX_PREFIX_LENGTH),
    "visual_relay_target_prefix": _bounded_text("visual_relay_target_prefix", visual_relay.MAX_PREFIX_LENGTH),
    "final_cleanup": _flag("final_cleanup"),
    "final_cleanup_strength": _unit_number("final_cleanup_strength"),
    "restoration_mode": _restoration_mode,
    "restoration_strength": _unit_number("restoration_strength"),
    "tonal_balance": _flag("tonal_balance"),
    **{name: _flag(name) for name in BACKEND_TOGGLES},
    "prompt_style": _choice("prompt_style", lambda: sorted(PROMPT_STYLE_CHOICES)),
    "prompt_prefix": _bounded_text("prompt_prefix", MAX_PROMPT_PREFIX_LENGTH),
    "loras": _loras,
}


@dataclass(frozen=True)
class JobParameters:
    """Allowlisted per-job generation overrides."""

    seed: int | None = None
    acceleration_mode: str | None = None
    workflow: str | None = None
    width: int | None = None
    height: int | None = None
    steps: int | None = None
    batch_size: int | None = None
    model: str | None = None
    decode_vae: str | None = None
    vae_degrid: bool | None = None
    magic_prompt: bool | None = None
    snapback: bool | None = None
    negative_prompt: str | None = None
    negative_guidance_strength: float | None = None
    negative_guidance_steps: int | None = None
    prompt_adherence_strength: float | None = None
    cfg: float | None = None
    sampler: str | None = None
    scheduler: str | None = None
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

        normalized = {name: parse(value[name]) for name, parse in _PARAMETER_PARSERS.items() if name in value}
        if ("width" in normalized) != ("height" in normalized):
            raise InvalidJobRequest(
                "params.width and params.height must be supplied together"
            )
        # The selected model's resolution policy checks the rest when the
        # parameters are applied.
        if "width" in normalized and (normalized["width"] <= 0 or normalized["height"] <= 0):
            raise InvalidJobRequest(
                "params.width and params.height must be greater than zero"
            )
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
            base.without_references(),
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

        selected_model = self.model or base.dit_model_name
        try:
            current_backend = backend_for_model(base.model_root, base.dit_model_name)
            selected_backend = backend_for_model(base.model_root, selected_model)
        except (BundleError, FileNotFoundError) as exc:
            raise InvalidJobRequest(str(exc)) from exc
        backend_changed = self.model is not None and selected_backend != current_backend
        selected_descriptor = descriptor_for(selected_backend)
        if backend_changed:
            updates.update(self._model_switch_updates(base, selected_descriptor, descriptor_for(current_backend)))
        if self.decode_vae is None and (
            not selected_descriptor.implements("decode_vae")
            or (
                base.decode_vae_name is not None
                and selected_descriptor.latent_arch
                and vae_latent_arch(base.decode_vae_name) != selected_descriptor.latent_arch
            )
        ):
            updates["decode_vae_name"] = None
        if self.workflow is not None:
            if self.workflow not in selected_descriptor.workflow_ids():
                raise InvalidJobRequest(f"model {selected_model!r} does not support workflow {self.workflow!r}")
            updates["workflow"] = self.workflow
        selected_workflow = updates.get("workflow", base.workflow)
        # A new model starts from its own preset; a workflow change applies
        # the sampling its option declares.
        option = selected_descriptor.workflow_option(selected_workflow)
        if backend_changed:
            preset = selected_descriptor.sampling_preset(selected_workflow)
        elif option is not None and selected_workflow != base.workflow:
            preset = option.preset()
        else:
            preset = {}
        updates.update(
            (field_name, preset[key])
            for key, field_name in (
                ("steps", "steps"), ("cfg", "cfg"), ("sampler", "sampler_name"), ("scheduler", "scheduler"),
            )
            if key in preset
        )
        if option is not None and option.unsupported:
            updates.update(features_off(option.unsupported))
        elif (
            not backend_changed
            and selected_workflow != base.workflow
            and selected_descriptor.implements("prompt_adherence")
        ):
            updates["prompt_adherence_strength"] = selected_descriptor.default_prompt_adherence_strength
        effective_visual_relay = (
            self.visual_relay_mode
            if self.visual_relay_mode is not None
            else updates.get("visual_relay_mode", base.visual_relay_mode)
        )
        if (relay := selected_descriptor.visual_relay_modes.get(effective_visual_relay)) is not None:
            # A relay mode fixes what it declares, as a reference mode does.
            updates.update(relay.settings)
        updates.update(
            (field_name, value)
            for name, field_name in REQUEST_CONFIG_FIELDS.items()
            if (value := getattr(self, name)) is not None
        )
        if self.loras is not None:
            updates["loras"] = [[entry.name, entry.strength] for entry in self.loras]
            updates["lora_trigger_buckets"] = tuple(
                LoraTriggerBucket(entry.name, entry.triggers) for entry in self.loras
            )
        elif not getattr(option, "creative_adapters", True):
            updates["loras"] = []
            updates["lora_trigger_buckets"] = ()
        cfg = replace(base, **updates)
        try:
            validate_settings(cfg)
            if validate_model:
                self._require_installed(cfg, selected_backend)
        except (OSError, ValueError) as exc:
            raise InvalidJobRequest(str(exc)) from exc
        return cfg

    def _model_switch_updates(
        self,
        base: WorkflowConfig,
        descriptor: BackendDescriptor,
        previous: BackendDescriptor,
    ) -> dict[str, Any]:
        """What switching ``base`` to a model of another backend resets."""
        # Features and toggles the new model lacks turn off; a decode VAE it
        # takes stays while it decodes the model's latents (``apply_recipe``).
        updates: dict[str, Any] = {
            **descriptor.settings_it_lacks(),
            "prompt_adherence_strength": descriptor.default_prompt_adherence_strength,
            "workflow": "standard",
            # LoRAs are trained for one family.
            "loras": [],
            "lora_trigger_buckets": (),
            "visual_relay_mode": "off",
            "reference_mode": None,
            "references": (),
            "run_tiled_redraw": False,
            "run_color_match": False,
            "tiled_redraw_model_name": None,
            "tiled_redraw_loras": (),
        }
        prev_builtin_negs = {
            text.strip()
            for text in (
                previous.default_negative_prompt,
                *(preset.negative_prompt or "" for preset in previous.model_presets),
            )
            if text.strip()
        }
        if "cfg" not in descriptor.guidance_modes:
            updates["negative_prompt"] = ""
        elif not base.negative_prompt.strip() or base.negative_prompt.strip() in prev_builtin_negs:
            # Swap untouched built-in negative prompts cleanly across backends.
            updates["negative_prompt"] = descriptor.default_negative_prompt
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
        return updates

    def _require_installed(self, cfg: WorkflowConfig, backend_id: str) -> None:
        """Check that the files the request names, and the adapters its
        model's compiler adds, are installed and fit the model."""
        model_path: str | None = None
        if self.model is not None:
            model_path = loaders.require_generation_model(self.model, cfg.model_root)
        active = [entry for entry in self.loras or () if entry.strength]
        if active:
            model_path = model_path or loaders.require_generation_model(cfg.dit_model_name, cfg.model_root)
            for entry in active:
                validate_lora(backend_id, entry.name, cfg.model_root, model_path=model_path)
        if self.decode_vae is not None:
            loaders.require_model("vae", self.decode_vae, cfg.model_root, "decode VAE")
        # Protocol adapters (distillation, style reference, ...) are chosen
        # by the model's compiler; their files must be installed.
        foundation = resolve_execution_plan(cfg).render.foundation
        requested = {name for name, _strength in cfg.resolve_loras()}
        for adapter in (*foundation.static_adapters, *foundation.runtime_adapters):
            if adapter.model not in requested:
                loaders.require_model("loras", adapter.model, cfg.model_root, f"{adapter.role} adapter")
        validate_reference_models(cfg)
        if self.restoration_mode is not None and cfg.restoration_mode in restoration.NEURAL_MODES:
            validate_enhancement_models(cfg)

    @staticmethod
    def effective_json(cfg: WorkflowConfig, plan: ExecutionPlan | None = None) -> dict[str, Any]:
        """The parameters ``cfg`` renders with; ``plan`` is its execution
        plan when the caller already resolved it."""
        width, height = cfg.resolve_size()
        plan = plan or resolve_execution_plan(cfg)
        denoise = plan.render.denoise
        model = Path(plan.render.foundation.model).expanduser()
        foundation_descriptor = descriptor_for(plan.render.foundation.backend_id)
        return {
            "seed": cfg.seed,
            "acceleration_mode": plan.render.foundation.acceleration_mode,
            **(
                {"workflow": cfg.workflow}
                if foundation_descriptor.workflow_ids() != ("standard",)
                else {}
            ),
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
                    foundation_descriptor.implements("decode_vae")
                    and (
                        foundation_descriptor.local_finetune_assets == "configured"
                        or cfg.decode_vae_name is not None
                    )
                ) else {}
            ),
            **{
                name: getattr(cfg, name)
                for name in BACKEND_TOGGLES
                if name in foundation_descriptor.backend_params
            },
            "negative_prompt": cfg.negative_prompt,
            "negative_guidance_strength": cfg.negative_guidance_strength,
            "negative_guidance_steps": cfg.negative_guidance_steps,
            **(
                {"prompt_adherence_strength": cfg.prompt_adherence_strength}
                if foundation_descriptor.implements("prompt_adherence")
                else {}
            ),
            "cfg": denoise.cfg,
            "sampler": denoise.sampler,
            "scheduler": denoise.scheduler,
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
class JobReferences:
    """Uploaded images for one of the selected model's reference modes, by
    role. The model's descriptor declares each mode's roles and options."""

    mode: str
    #: ``(role, ids)`` in request order.
    images: tuple[tuple[str, tuple[str, ...]], ...]
    strength: float | None = None
    variant: str | None = None
    resolution: int | None = None
    use_source_size: bool = False
    edit_mask: str | None = None

    @classmethod
    def from_json(cls, value: object) -> JobReferences | None:
        if value is None:
            return None
        if not isinstance(value, dict):
            raise InvalidJobRequest("references must be a JSON object")
        unknown = set(value) - {
            "mode",
            "images",
            "strength",
            "variant",
            "resolution",
            "use_source_size",
            "edit_mask",
        }
        if unknown:
            raise InvalidJobRequest(f"unknown references field: {sorted(unknown)[0]}")
        mode = _text(value.get("mode"), "references.mode")
        raw_images = value.get("images")
        if not isinstance(raw_images, dict) or not raw_images:
            raise InvalidJobRequest("references.images must map roles to uploaded image IDs")
        images = []
        for role, ids in raw_images.items():
            if not isinstance(ids, list) or not ids:
                raise InvalidJobRequest(f"references.images.{role} must be a non-empty list of IDs")
            parsed = tuple(_text(item, f"references.images.{role}[{index}]") for index, item in enumerate(ids))
            if len(set(parsed)) != len(parsed):
                raise InvalidJobRequest(f"references.images.{role} must contain unique IDs")
            images.append((_text(role, "references.images role"), parsed))
        strength = value.get("strength")
        if strength is not None:
            if (
                isinstance(strength, bool)
                or not isinstance(strength, (int, float))
                or not math.isfinite(strength)
            ):
                raise InvalidJobRequest("references.strength must be a finite number")
            strength = float(strength)
        variant = value.get("variant")
        if variant is not None:
            variant = _text(variant, "references.variant")
        resolution = value.get("resolution")
        if resolution is not None and (isinstance(resolution, bool) or not isinstance(resolution, int)):
            raise InvalidJobRequest("references.resolution must be an integer")
        use_source_size = value.get("use_source_size", False)
        if not isinstance(use_source_size, bool):
            raise InvalidJobRequest("references.use_source_size must be a boolean")
        raw_edit_mask = value.get("edit_mask")
        edit_mask = (
            _text(raw_edit_mask, "references.edit_mask")
            if raw_edit_mask is not None
            else None
        )
        return cls(mode, tuple(images), strength, variant, resolution, use_source_size, edit_mask)

    def as_json(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "images": {role: list(ids) for role, ids in self.images},
            **({"strength": self.strength} if self.strength is not None else {}),
            **({"variant": self.variant} if self.variant is not None else {}),
            **({"resolution": self.resolution} if self.resolution is not None else {}),
            **({"use_source_size": True} if self.use_source_size else {}),
            **({"edit_mask": self.edit_mask} if self.edit_mask is not None else {}),
        }

    def ids(self) -> tuple[str, ...]:
        ref_ids = [reference_id for _role, ids in self.images for reference_id in ids]
        if self.edit_mask is not None:
            ref_ids.append(self.edit_mask)
        return tuple(ref_ids)

    def apply(
        self,
        cfg: WorkflowConfig,
        resolve: Callable[[str], os.PathLike],
    ) -> WorkflowConfig:
        from PIL import Image, ImageOps


        try:
            references = tuple(
                (role, os.fspath(resolve(reference_id)), reference_id)
                for role, ids in self.images
                for reference_id in ids
            )
            edit_mask_path = (
                os.fspath(resolve(self.edit_mask))
                if self.edit_mask is not None
                else None
            )
            cfg = cfg.with_references(
                self.mode, references,
                strength=self.strength, variant=self.variant,
                resolution=self.resolution, source_size=self.use_source_size,
                edit_mask_path=edit_mask_path,
            )
            mode = cfg.reference_spec()
            updates: dict[str, Any] = {}
            if mode.source_canvas and self.use_source_size:
                with Image.open(cfg.reference_paths(mode.roles[0].role)[0]) as source:
                    width, height = ImageOps.exif_transpose(source).size
                # Modes that keep the source canvas belong to backends that
                # size it (a contract test holds them to it).
                updates["width"], updates["height"] = get_backend(
                    backend_for_model(cfg.model_root, cfg.dit_model_name)
                ).edit_canvas_dimensions(width, height, self.resolution)
            if mode.alpha_output:
                updates["extension"] = ALPHA_OUTPUT_FORMAT
            cfg = replace(cfg, **updates)
            validate_settings(cfg)
            validate_reference_models(cfg)
        except (
            InvalidIdentityReference,
            FileNotFoundError,
            PermissionError,
            OSError,
            SafetensorError,
            ValueError,
        ) as exc:
            if isinstance(exc, InvalidJobRequest):
                raise
            raise InvalidJobRequest(str(exc)) from exc
        return cfg


def resolve_enhancement(raw: object, base: WorkflowConfig, render_config: WorkflowConfig) -> JobEnhancement:
    """Request enhancement ``raw`` merged over ``base``'s for a job that
    renders ``render_config``: on the job's main model, with ``base``'s model
    as the one its configured refine settings were made for, sized for the
    job's canvas."""
    return JobEnhancement.from_json(
        raw,
        replace(base, dit_model_name=render_config.dit_model_name),
        source_model=base.dit_model_name,
        canvas=render_config.resolve_size(),
    )


#: Service settings a job snapshot leaves to the running service.
_UNSNAPSHOTTED_FIELDS = ("mcp_enabled", "mcp_host", "mcp_port")


def snapshot_config(cfg: WorkflowConfig) -> dict[str, Any]:
    snapshot = asdict(cfg)
    for field_name in _UNSNAPSHOTTED_FIELDS:
        snapshot.pop(field_name)
    snapshot["dtype"] = str(cfg.dtype).removeprefix("torch.")
    return snapshot


def restore_config(snapshot: object) -> WorkflowConfig:
    """The configuration :func:`snapshot_config` stored, read back exactly:
    every field must be present, and nothing is checked against the files
    installed now (rendering validates the job)."""
    if not isinstance(snapshot, dict):
        raise SubmittedJobSchemaError("invalid submitted-job config snapshot")
    values = dict(snapshot)
    expected = {field.name for field in fields(WorkflowConfig)} - set(_UNSNAPSHOTTED_FIELDS)
    if unknown := set(values) - expected:
        raise SubmittedJobSchemaError(
            f"unknown submitted-job config field: {sorted(unknown)[0]}"
        )
    if missing := expected - set(values):
        raise SubmittedJobSchemaError(
            f"submitted-job config snapshot lacks {sorted(missing)[0]}"
        )
    dtype_name = values.pop("dtype")
    dtype = _DTYPES.get(dtype_name)
    if dtype is None:
        raise SubmittedJobSchemaError(
            f"unsupported submitted-job dtype: {dtype_name!r}"
        )
    seedvr2_raw = values.pop("seedvr2")
    if not isinstance(seedvr2_raw, dict):
        raise SubmittedJobSchemaError(
            "invalid submitted-job SeedVR2 snapshot"
        )
    try:
        seedvr2 = SeedVR2Config(**seedvr2_raw)
        values["loras"] = [tuple(item) for item in values["loras"]]
        values["references"] = tuple(tuple(item) for item in values["references"])
        values["model_settings"] = tuple(tuple(item) for item in values["model_settings"])
        raw_buckets = values["lora_trigger_buckets"]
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
        cfg = replace(
            defaults,
            **values,
            dtype=dtype,
            seedvr2=seedvr2,
        )
    except (TypeError, ValueError) as exc:
        raise SubmittedJobSchemaError(
            f"invalid submitted-job config snapshot: {exc}"
        ) from exc
    return cfg
