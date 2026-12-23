"""Declarative photo-editing workflow templates and tracked batch runs.

Templates stay strictly model-agnostic: each template declares the
``required_reference_mode`` it needs, and eligible models, backend toggles, and
prompt reference citation syntax are resolved solely from registered
``BackendDescriptor`` declarations.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import sqlite3
import tempfile
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from .backends.base import BACKEND_TOGGLES, BackendDescriptor, ReferenceMode
from .backends.registry import descriptor_for
from .bundles import BundleError, backend_for_model
from .image_output import ALPHA_OUTPUT_FORMAT, OUTPUT_FORMATS
from .jobs import (
    SUBMITTED_JOB_QUEUE_DATABASE_NAME,
    InvalidJobRequest,
    JobNotCancellableError,
    JobNotFoundError,
    SubmittedJob,
    SubmittedJobQueue,
)
from .limits import ID_PATTERN, MAX_PROMPT_LENGTH, MAX_SEED as MAX_JOB_SEED
from .loaders import available_generation_models
from .output_paths import WORKFLOW_OUTPUT_DIRECTORY
from . import restoration

if TYPE_CHECKING:
    from .workflow import WorkflowConfig

TEMPLATE_STORE_VERSION = 2
WORKFLOW_RUN_STORE_VERSION = 2

MAX_CUSTOM_TEMPLATES = 100
MAX_WORKFLOW_RUNS = 200
MAX_TEMPLATE_ID = 64
MAX_TEMPLATE_NAME = 80
MAX_TEMPLATE_DESCRIPTION = 300
MAX_RUN_NAME = 80
MAX_SLOT_LABEL = 60
MAX_SLOT_DESCRIPTION = 200
MAX_SLOTS = 10
MAX_VARIABLES = 12
MAX_VARIABLE_OPTIONS = 24
MAX_VARIABLE_VALUE = 240
MAX_TEMPLATE_TAGS = 8
MAX_SHOTS = 64
MAX_RUN_ITEMS = 100
MAX_PROMPT_FILE_LINES = 100
#: Bounds of a template's or run's requested output side, in pixels.
MIN_OUTPUT_SIDE = 64
MAX_OUTPUT_SIDE = 8192

EXECUTION_MODES = frozenset({"fanout", "per_image", "prompt_file"})
#: Template categories in display order, with the labels clients show.
TEMPLATE_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("portrait-set", "Portrait sets"),
    ("ecommerce", "E-commerce"),
    ("restoration", "Photo restoration"),
    ("cutout", "Cutout"),
    ("style-structure", "Style & structure"),
    ("creative", "Creative & IP"),
    ("batch-edit", "Batch edit"),
    ("custom", "Custom"),
)
TEMPLATE_CATEGORY_IDS = frozenset(category for category, _ in TEMPLATE_CATEGORIES)
VARIABLE_KINDS = frozenset({"text", "select"})
SEED_STRATEGIES = frozenset({"random", "fixed", "incremental"})

_TEMPLATE_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SLOT_KEY_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_TAG_PATTERN = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
_LOCALE_PATTERN = re.compile(r"^[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*$")
_RESERVED_TOKEN_PATTERN = re.compile(r"^(?:source|ref[0-9]+)$")
_WORKFLOW_CATALOG_DIR = Path(__file__).resolve().parent / "workflow_catalog"
_RUN_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
_REFERENCE_ID_PATTERN = re.compile(ID_PATTERN)
_CONDITIONAL_BLOCK_RE = re.compile(
    r"\{\{#([a-z][a-z0-9_]{0,31})\}\}(.*?)\{\{/\1\}\}",
    re.DOTALL,
)
_PLACEHOLDER_RE = re.compile(r"\{\{([a-z][a-z0-9_]{0,31})\}\}")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


class InvalidWorkflowTemplateRequest(ValueError):
    """Raised when a workflow template definition is malformed."""


class WorkflowTemplateNotFoundError(KeyError):
    """Raised when a requested workflow template does not exist."""


class ProtectedWorkflowTemplateError(ValueError):
    """Raised when attempting to modify or delete a built-in template."""


class InvalidWorkflowRunRequest(ValueError):
    """Raised when a workflow run preview/submission/retry payload is invalid."""


class WorkflowRunNotFoundError(KeyError):
    """Raised when a requested workflow run or item does not exist."""


def _now() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def _text(
    value: object,
    field: str,
    maximum: int,
    *,
    allow_empty: bool = False,
    error_cls: type[ValueError] = InvalidWorkflowTemplateRequest,
) -> str:
    if not isinstance(value, str):
        raise error_cls(f"{field} must be a string")
    normalized = value.strip()
    if not normalized and not allow_empty:
        raise error_cls(f"{field} must not be empty")
    if len(normalized) > maximum:
        raise error_cls(f"{field} must be at most {maximum} characters")
    return normalized


def _bool(
    value: object,
    field: str,
    *,
    default: bool = False,
    error_cls: type[ValueError] = InvalidWorkflowTemplateRequest,
) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise error_cls(f"{field} must be a boolean")
    return value


def _positive_int(
    value: object,
    field: str,
    *,
    minimum: int = 1,
    maximum: int = 10_000,
    error_cls: type[ValueError] = InvalidWorkflowTemplateRequest,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise error_cls(f"{field} must be an integer")
    if not minimum <= value <= maximum:
        raise error_cls(f"{field} must be between {minimum} and {maximum}")
    return value


def _slug(value: str, fallback: str) -> str:
    cleaned = _SLUG_RE.sub("-", value.lower()).strip("-")
    return (cleaned[:32] or fallback)


def _serialize_i18n(
    i18n: Mapping[str, Mapping[str, str]] | None,
) -> dict[str, dict[str, str]]:
    if not i18n:
        return {}
    return {
        locale: dict(fields)
        for locale, fields in i18n.items()
        if fields
    }


@dataclass(frozen=True)
class TemplateSlot:
    key: str
    label: str
    role: str
    required: bool = True
    multiple: bool = False
    max_items: int = 1
    overflow_role: str | None = None
    mask: bool = False
    fallback_text: str = ""
    description: str = ""
    i18n: Mapping[str, Mapping[str, str]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.i18n is None:
            object.__setattr__(self, "i18n", {})

    def as_json(self) -> dict[str, Any]:
        serialized_i18n = _serialize_i18n(self.i18n)
        return {
            "key": self.key,
            "label": self.label,
            "role": self.role,
            "required": self.required,
            "multiple": self.multiple,
            "max_items": self.max_items,
            **({"overflow_role": self.overflow_role} if self.overflow_role else {}),
            "mask": self.mask,
            "fallback_text": self.fallback_text,
            "description": self.description,
            **({"i18n": serialized_i18n} if serialized_i18n else {}),
        }


@dataclass(frozen=True)
class TemplateVariableOption:
    value: str
    label: str
    i18n: Mapping[str, Mapping[str, str]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.i18n is None:
            object.__setattr__(self, "i18n", {})

    def as_json(self) -> dict[str, Any]:
        serialized_i18n = _serialize_i18n(self.i18n)
        return {
            "value": self.value,
            "label": self.label,
            **({"i18n": serialized_i18n} if serialized_i18n else {}),
        }


@dataclass(frozen=True)
class TemplateVariable:
    key: str
    label: str
    kind: str = "text"
    default: str = ""
    required: bool = False
    placeholder: str = ""
    description: str = ""
    options: tuple[TemplateVariableOption, ...] = ()
    i18n: Mapping[str, Mapping[str, str]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.i18n is None:
            object.__setattr__(self, "i18n", {})

    def as_json(self) -> dict[str, Any]:
        serialized_i18n = _serialize_i18n(self.i18n)
        return {
            "key": self.key,
            "label": self.label,
            "kind": self.kind,
            "default": self.default,
            "required": self.required,
            "placeholder": self.placeholder,
            "description": self.description,
            **({"options": [opt.as_json() for opt in self.options]} if self.options else {}),
            **({"i18n": serialized_i18n} if serialized_i18n else {}),
        }


@dataclass(frozen=True)
class TemplateShot:
    shot_id: str
    label: str
    prompt: str
    width: int | None = None
    height: int | None = None
    use_source_size: bool | None = None
    enabled: bool = True
    i18n: Mapping[str, Mapping[str, str]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.i18n is None:
            object.__setattr__(self, "i18n", {})

    def as_json(self) -> dict[str, Any]:
        serialized_i18n = _serialize_i18n(self.i18n)
        return {
            "id": self.shot_id,
            "label": self.label,
            "prompt": self.prompt,
            **({"width": self.width} if self.width is not None else {}),
            **({"height": self.height} if self.height is not None else {}),
            **(
                {"use_source_size": self.use_source_size}
                if self.use_source_size is not None
                else {}
            ),
            "enabled": self.enabled,
            **({"i18n": serialized_i18n} if serialized_i18n else {}),
        }


@dataclass(frozen=True)
class WorkflowTemplate:
    template_id: str
    name: str
    description: str
    category: str
    execution_mode: str
    required_reference_mode: str | None
    slots: tuple[TemplateSlot, ...]
    variables: tuple[TemplateVariable, ...] = ()
    shots: tuple[TemplateShot, ...] = ()
    default_prompt: str = ""
    defaults: Mapping[str, Any] = None  # type: ignore[assignment]
    produces: tuple[str, ...] = ()
    accepts: tuple[str, ...] = ()
    i18n: Mapping[str, Mapping[str, str]] = None  # type: ignore[assignment]
    builtin: bool = False
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if self.defaults is None:
            object.__setattr__(self, "defaults", {})
        if self.i18n is None:
            object.__setattr__(self, "i18n", {})

    def as_json(self) -> dict[str, Any]:
        serialized_i18n = _serialize_i18n(self.i18n)
        return {
            "id": self.template_id,
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "execution_mode": self.execution_mode,
            "required_reference_mode": self.required_reference_mode,
            "slots": [slot.as_json() for slot in self.slots],
            "variables": [variable.as_json() for variable in self.variables],
            "shots": [shot.as_json() for shot in self.shots],
            "default_prompt": self.default_prompt,
            "defaults": dict(self.defaults),
            "produces": list(self.produces),
            "accepts": list(self.accepts),
            **({"i18n": serialized_i18n} if serialized_i18n else {}),
            "builtin": self.builtin,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }



def parse_prompt_file_lines(text: str) -> list[str]:
    """Split a prompt file or multi-line input into non-empty, non-comment prompts."""
    if not isinstance(text, str):
        raise InvalidWorkflowRunRequest("prompt_text must be a string")
    lines: list[str] = []
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if len(stripped) > MAX_PROMPT_LENGTH:
            raise InvalidWorkflowRunRequest(
                f"prompt line exceeds maximum length of {MAX_PROMPT_LENGTH} characters"
            )
        lines.append(stripped)
    if len(lines) > MAX_PROMPT_FILE_LINES:
        raise InvalidWorkflowRunRequest(
            f"prompt list supports at most {MAX_PROMPT_FILE_LINES} prompts per run"
        )
    return lines


def eligible_models_for_template(
    template: WorkflowTemplate,
    installed_models: Sequence[str],
    model_backends: Mapping[str, Mapping[str, Any]],
    *,
    base_config: WorkflowConfig | None = None,
) -> list[str]:
    """Return installed models whose declared descriptor satisfies ``template``."""
    from dataclasses import replace as dc_replace
    from .validation import conditioning_available

    required_mode = template.required_reference_mode
    eligible: list[str] = []
    for model in installed_models:
        meta = model_backends.get(model)
        if not meta:
            continue
        if required_mode is None:
            if "text_to_image" in (meta.get("tasks") or ()):
                eligible.append(model)
            continue
        modes = {
            mode.get("id"): mode
            for mode in (meta.get("reference_modes") or ())
            if isinstance(mode, Mapping)
        }
        mode_meta = modes.get(required_mode)
        if mode_meta is None:
            continue
        declared_roles = {
            role.get("role")
            for role in (mode_meta.get("roles") or ())
            if isinstance(role, Mapping)
        }
        slot_roles = {slot.role for slot in template.slots} | {
            slot.overflow_role for slot in template.slots if slot.overflow_role
        }
        if not (slot_roles <= declared_roles):
            continue
        if base_config is not None:
            variants = mode_meta.get("variants") or ("",)
            probe_variant = variants[0] if variants else ""
            roles_list = [
                role_meta
                for role_meta in (mode_meta.get("roles") or ())
                if isinstance(role_meta, Mapping) and role_meta.get("role")
            ]
            probe_refs = tuple(
                (role_meta["role"], f"{role_meta['role']}-{idx}", "")
                for role_meta in roles_list
                for idx in range(int(role_meta.get("min", 0)))
            )
            if not probe_refs and roles_list:
                probe_refs = ((roles_list[0]["role"], f"{roles_list[0]['role']}-0", ""),)
            probe = dc_replace(
                base_config,
                dit_model_name=model,
                workflow="standard",
                width=1024,
                height=1024,
                steps=int(meta.get("default_steps") or base_config.steps),
                cfg=float(meta.get("default_cfg") if meta.get("default_cfg") is not None else base_config.cfg),
                sampler_name=str(meta.get("default_sampler") or base_config.sampler_name),
                scheduler=str(meta.get("default_scheduler") or base_config.scheduler),
                decode_vae_name=None,
                loras=[],
                seed_variance_strength=0.0,
                prompt_adherence_strength=0.0,
                negative_guidance_strength=0.0,
                visual_relay_mode="off",
                reference_mode=required_mode,
                reference_variant=probe_variant,
                reference_strength=1.0,
                references=probe_refs,
            )
            if not conditioning_available(probe):
                continue
        eligible.append(model)
    return eligible


def recommend_model_for_template(
    template: WorkflowTemplate,
    eligible: Sequence[str],
    model_backends: Mapping[str, Mapping[str, Any]],
    *,
    default_model: str | None = None,
) -> str | None:
    """Pick the best default model for ``template`` purely from declared capabilities."""
    if not eligible:
        return None
    preferred = template.defaults.get("model")
    if isinstance(preferred, str) and preferred in eligible:
        return preferred

    # When a template enables specific backend toggles by default (for example
    # pixel-preserving blending), prefer eligible models that declare them.
    enabled_toggles = {
        name
        for name, val in (template.defaults.get("toggles") or {}).items()
        if val is True
    }
    pool: Sequence[str] = eligible
    if enabled_toggles:
        matching = [
            model
            for model in eligible
            if enabled_toggles <= set((model_backends.get(model) or {}).get("backend_params") or ())
        ]
        if matching:
            pool = matching

    if default_model and default_model in pool:
        return default_model
    return pool[0]


def _render_prompt_template(
    template_text: str,
    bound_tokens: Mapping[str, str],
) -> str:
    """Resolve ``{{#slot}}...{{/slot}}`` conditionals and ``{{slot}}`` tokens."""

    def _replace_conditional(match: re.Match[str]) -> str:
        key = match.group(1)
        body = match.group(2)
        if key in bound_tokens and bound_tokens[key]:
            return body
        return ""

    rendered = _CONDITIONAL_BLOCK_RE.sub(_replace_conditional, template_text)

    def _replace_placeholder(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in bound_tokens:
            return bound_tokens[key]
        return match.group(0)

    rendered = _PLACEHOLDER_RE.sub(_replace_placeholder, rendered)
    # Collapse accidental double spaces left by omitted optional clauses.
    rendered = re.sub(r"[ \t]{2,}", " ", rendered)
    rendered = re.sub(r"\s+([,.;:])", r"\1", rendered)
    return rendered.strip()


def _format_reference_token(
    mode: ReferenceMode | None,
    index: int,
    fallback_text: str,
) -> str:
    if mode is not None and mode.prompt_reference_template:
        return mode.prompt_reference_template.format(index=index)
    return fallback_text


def _validate_reference_id(value: object, field: str) -> str:
    ref_id = _text(value, field, 64, error_cls=InvalidWorkflowRunRequest)
    if not _REFERENCE_ID_PATTERN.fullmatch(ref_id):
        raise InvalidWorkflowRunRequest(f"{field} is not a valid reference ID")
    return ref_id


def _parse_i18n(
    raw: object,
    field: str,
    allowed_keys: Mapping[str, int],
) -> dict[str, dict[str, str]]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise InvalidWorkflowTemplateRequest(f"{field} must be an object mapping locale tags to translated fields")
    parsed: dict[str, dict[str, str]] = {}
    for locale_raw, entries in raw.items():
        if not isinstance(locale_raw, str) or not _LOCALE_PATTERN.fullmatch(locale_raw.strip()):
            raise InvalidWorkflowTemplateRequest(f"{field} contains an invalid locale tag: {locale_raw!r}")
        locale = locale_raw.strip()
        if not isinstance(entries, Mapping):
            raise InvalidWorkflowTemplateRequest(f"{field}.{locale} must be an object")
        unknown = set(entries) - set(allowed_keys)
        if unknown:
            raise InvalidWorkflowTemplateRequest(
                f"unknown field in {field}.{locale}: {sorted(unknown)[0]}"
            )
        translated: dict[str, str] = {}
        for key, value in entries.items():
            text = _text(
                value,
                f"{field}.{locale}.{key}",
                allowed_keys[key],
                allow_empty=True,
            )
            if text:
                translated[key] = text
        if translated:
            parsed[locale] = translated
    return parsed


def _parse_tags(raw: object, field: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise InvalidWorkflowTemplateRequest(f"{field} must be a list of tag strings")
    if len(raw) > MAX_TEMPLATE_TAGS:
        raise InvalidWorkflowTemplateRequest(
            f"{field} may contain at most {MAX_TEMPLATE_TAGS} tags"
        )
    tags: list[str] = []
    seen: set[str] = set()
    for idx, entry in enumerate(raw):
        tag = _text(entry, f"{field}[{idx}]", 32).lower()
        if not _TAG_PATTERN.fullmatch(tag):
            raise InvalidWorkflowTemplateRequest(
                f"{field}[{idx}] must start with a lowercase letter and contain only a-z, 0-9, -, _"
            )
        if tag in seen:
            raise InvalidWorkflowTemplateRequest(f"{field} contains duplicate tag {tag!r}")
        seen.add(tag)
        tags.append(tag)
    return tuple(tags)


def _parse_slot(raw: object, index: int) -> TemplateSlot:
    if not isinstance(raw, Mapping):
        raise InvalidWorkflowTemplateRequest(f"slots[{index}] must be an object")
    key = _text(raw.get("key"), f"slots[{index}].key", 32)
    if not _SLOT_KEY_PATTERN.fullmatch(key):
        raise InvalidWorkflowTemplateRequest(
            f"slots[{index}].key must start with a lowercase letter and contain only a-z, 0-9, _"
        )
    label = _text(raw.get("label"), f"slots[{index}].label", MAX_SLOT_LABEL)
    role = _text(raw.get("role"), f"slots[{index}].role", 32)
    overflow_raw = raw.get("overflow_role")
    overflow_role = (
        _text(overflow_raw, f"slots[{index}].overflow_role", 32)
        if overflow_raw is not None and overflow_raw != ""
        else None
    )
    required = _bool(raw.get("required"), f"slots[{index}].required", default=True)
    multiple = _bool(raw.get("multiple"), f"slots[{index}].multiple", default=False)
    max_items = _positive_int(
        raw.get("max_items", MAX_RUN_ITEMS if multiple else 1),
        f"slots[{index}].max_items",
        minimum=1,
        maximum=MAX_RUN_ITEMS,
    )
    if not multiple and max_items != 1:
        raise InvalidWorkflowTemplateRequest(
            f"slots[{index}].max_items must be 1 when multiple is false"
        )
    mask = _bool(raw.get("mask"), f"slots[{index}].mask", default=False)
    fallback_text = _text(
        raw.get("fallback_text", label.lower()),
        f"slots[{index}].fallback_text",
        60,
        allow_empty=True,
    )
    description = _text(
        raw.get("description", ""),
        f"slots[{index}].description",
        MAX_SLOT_DESCRIPTION,
        allow_empty=True,
    )
    i18n = _parse_i18n(
        raw.get("i18n"),
        f"slots[{index}].i18n",
        {"label": MAX_SLOT_LABEL, "description": MAX_SLOT_DESCRIPTION},
    )
    return TemplateSlot(
        key=key,
        label=label,
        role=role,
        required=required,
        multiple=multiple,
        max_items=max_items,
        overflow_role=overflow_role,
        mask=mask,
        fallback_text=fallback_text,
        description=description,
        i18n=i18n,
    )


def _parse_variable_option(
    raw: object,
    var_index: int,
    opt_index: int,
) -> TemplateVariableOption:
    field = f"variables[{var_index}].options[{opt_index}]"
    if not isinstance(raw, Mapping):
        raise InvalidWorkflowTemplateRequest(
            f"{field} must be an object with 'value' and 'label'"
        )
    value = _text(raw.get("value"), f"{field}.value", MAX_VARIABLE_VALUE)
    label = _text(raw.get("label"), f"{field}.label", MAX_SLOT_LABEL)
    i18n = _parse_i18n(
        raw.get("i18n"),
        f"{field}.i18n",
        {"label": MAX_SLOT_LABEL},
    )
    return TemplateVariableOption(value=value, label=label, i18n=i18n)


def _parse_variable(raw: object, index: int) -> TemplateVariable:
    if not isinstance(raw, Mapping):
        raise InvalidWorkflowTemplateRequest(f"variables[{index}] must be an object")
    key = _text(raw.get("key"), f"variables[{index}].key", 32)
    if not _SLOT_KEY_PATTERN.fullmatch(key):
        raise InvalidWorkflowTemplateRequest(
            f"variables[{index}].key must start with a lowercase letter and contain only a-z, 0-9, _"
        )
    if _RESERVED_TOKEN_PATTERN.fullmatch(key):
        raise InvalidWorkflowTemplateRequest(
            f"variables[{index}].key {key!r} is reserved for image references"
        )
    label = _text(raw.get("label"), f"variables[{index}].label", MAX_SLOT_LABEL)
    kind = _text(raw.get("kind", "text"), f"variables[{index}].kind", 16)
    if kind not in VARIABLE_KINDS:
        raise InvalidWorkflowTemplateRequest(
            f"variables[{index}].kind must be one of: {', '.join(sorted(VARIABLE_KINDS))}"
        )
    required = _bool(raw.get("required"), f"variables[{index}].required", default=False)
    default = _text(
        raw.get("default", ""),
        f"variables[{index}].default",
        MAX_VARIABLE_VALUE,
        allow_empty=True,
    )
    placeholder = _text(
        raw.get("placeholder", ""),
        f"variables[{index}].placeholder",
        MAX_SLOT_DESCRIPTION,
        allow_empty=True,
    )
    description = _text(
        raw.get("description", ""),
        f"variables[{index}].description",
        MAX_SLOT_DESCRIPTION,
        allow_empty=True,
    )
    raw_options = raw.get("options", [])
    if raw_options is None:
        raw_options = []
    if not isinstance(raw_options, list):
        raise InvalidWorkflowTemplateRequest(f"variables[{index}].options must be a list")
    if len(raw_options) > MAX_VARIABLE_OPTIONS:
        raise InvalidWorkflowTemplateRequest(
            f"variables[{index}].options may contain at most {MAX_VARIABLE_OPTIONS} choices"
        )
    options = tuple(
        _parse_variable_option(opt, index, opt_idx)
        for opt_idx, opt in enumerate(raw_options)
    )
    option_values = [opt.value for opt in options]
    if len(set(option_values)) != len(option_values):
        raise InvalidWorkflowTemplateRequest(
            f"variables[{index}].options must not contain duplicate values"
        )
    if kind == "select":
        if not options:
            raise InvalidWorkflowTemplateRequest(
                f"variables[{index}].options must be non-empty when kind is 'select'"
            )
        if default and default not in option_values:
            raise InvalidWorkflowTemplateRequest(
                f"variables[{index}].default must match one of its options"
            )
        if not default:
            default = options[0].value
    i18n = _parse_i18n(
        raw.get("i18n"),
        f"variables[{index}].i18n",
        {
            "label": MAX_SLOT_LABEL,
            "placeholder": MAX_SLOT_DESCRIPTION,
            "description": MAX_SLOT_DESCRIPTION,
        },
    )
    return TemplateVariable(
        key=key,
        label=label,
        kind=kind,
        default=default,
        required=required,
        placeholder=placeholder,
        description=description,
        options=options,
        i18n=i18n,
    )


def _parse_shot(raw: object, index: int) -> TemplateShot:
    if not isinstance(raw, Mapping):
        raise InvalidWorkflowTemplateRequest(f"shots[{index}] must be an object")
    label = _text(raw.get("label"), f"shots[{index}].label", MAX_SLOT_LABEL)
    raw_id = raw.get("id")
    shot_id = (
        _text(raw_id, f"shots[{index}].id", 48)
        if raw_id is not None and raw_id != ""
        else f"shot-{index + 1:02d}-{_slug(label, 'item')}"
    )
    if not _TEMPLATE_ID_PATTERN.fullmatch(shot_id):
        raise InvalidWorkflowTemplateRequest(
            f"shots[{index}].id must contain only lowercase letters, digits, hyphens, and underscores"
        )
    prompt = _text(raw.get("prompt"), f"shots[{index}].prompt", MAX_PROMPT_LENGTH)
    width = (
        _positive_int(raw["width"], f"shots[{index}].width", minimum=MIN_OUTPUT_SIDE, maximum=MAX_OUTPUT_SIDE)
        if raw.get("width") is not None
        else None
    )
    height = (
        _positive_int(raw["height"], f"shots[{index}].height", minimum=MIN_OUTPUT_SIDE, maximum=MAX_OUTPUT_SIDE)
        if raw.get("height") is not None
        else None
    )
    use_source_size = (
        _bool(raw["use_source_size"], f"shots[{index}].use_source_size")
        if raw.get("use_source_size") is not None
        else None
    )
    enabled = _bool(raw.get("enabled"), f"shots[{index}].enabled", default=True)
    i18n = _parse_i18n(
        raw.get("i18n"),
        f"shots[{index}].i18n",
        {"label": MAX_SLOT_LABEL},
    )
    return TemplateShot(
        shot_id=shot_id,
        label=label,
        prompt=prompt,
        width=width,
        height=height,
        use_source_size=use_source_size,
        enabled=enabled,
        i18n=i18n,
    )


def _parse_defaults(raw: object) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise InvalidWorkflowTemplateRequest("defaults must be an object")
    allowed = {
        "model",
        "width",
        "height",
        "steps",
        "use_source_size",
        "reference_resolution",
        "reference_variant",
        "reference_strength",
        "output_format",
        "seed_strategy",
        "toggles",
        "restoration_mode",
        "restoration_strength",
        "tonal_balance",
        "seedvr2",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise InvalidWorkflowTemplateRequest(
            f"unknown template defaults field: {sorted(unknown)[0]}"
        )
    normalized: dict[str, Any] = {}
    if raw.get("model") is not None and raw.get("model") != "":
        normalized["model"] = _text(raw["model"], "defaults.model", 256)
    if raw.get("width") is not None:
        normalized["width"] = _positive_int(raw["width"], "defaults.width", minimum=MIN_OUTPUT_SIDE, maximum=MAX_OUTPUT_SIDE)
    if raw.get("height") is not None:
        normalized["height"] = _positive_int(raw["height"], "defaults.height", minimum=MIN_OUTPUT_SIDE, maximum=MAX_OUTPUT_SIDE)
    if raw.get("steps") is not None:
        normalized["steps"] = _positive_int(raw["steps"], "defaults.steps", minimum=1, maximum=100)
    if raw.get("use_source_size") is not None:
        normalized["use_source_size"] = _bool(raw["use_source_size"], "defaults.use_source_size")
    if raw.get("reference_resolution") is not None:
        normalized["reference_resolution"] = _positive_int(
            raw["reference_resolution"], "defaults.reference_resolution", minimum=0, maximum=4096
        )
    if raw.get("reference_variant") is not None and raw.get("reference_variant") != "":
        normalized["reference_variant"] = _text(
            raw["reference_variant"], "defaults.reference_variant", 32
        )
    if raw.get("reference_strength") is not None:
        strength_raw = raw["reference_strength"]
        if (
            isinstance(strength_raw, bool)
            or not isinstance(strength_raw, (int, float))
            or not math.isfinite(strength_raw)
            or not 0.01 <= float(strength_raw) <= 10.0
        ):
            raise InvalidWorkflowTemplateRequest(
                "defaults.reference_strength must be a finite number between 0.01 and 10.0"
            )
        normalized["reference_strength"] = float(strength_raw)
    if raw.get("output_format") is not None:
        fmt = _text(raw["output_format"], "defaults.output_format", 16).lower()
        if fmt not in OUTPUT_FORMATS:
            raise InvalidWorkflowTemplateRequest(
                f"defaults.output_format must be one of: {', '.join(OUTPUT_FORMATS)}"
            )
        normalized["output_format"] = fmt
    if raw.get("seed_strategy") is not None:
        strategy = _text(raw["seed_strategy"], "defaults.seed_strategy", 24)
        if strategy not in SEED_STRATEGIES:
            raise InvalidWorkflowTemplateRequest(
                f"defaults.seed_strategy must be one of: {', '.join(sorted(SEED_STRATEGIES))}"
            )
        normalized["seed_strategy"] = strategy
    if raw.get("toggles") is not None:
        toggles = raw["toggles"]
        if not isinstance(toggles, Mapping):
            raise InvalidWorkflowTemplateRequest("defaults.toggles must be an object")
        bad_toggles = set(toggles) - set(BACKEND_TOGGLES)
        if bad_toggles:
            raise InvalidWorkflowTemplateRequest(
                f"unknown backend toggle in defaults.toggles: {sorted(bad_toggles)[0]}"
            )
        normalized["toggles"] = {
            name: _bool(val, f"defaults.toggles.{name}")
            for name, val in toggles.items()
        }
    if raw.get("restoration_mode") is not None:
        mode = _text(raw["restoration_mode"], "defaults.restoration_mode", 32)
        try:
            restoration.validate_mode(mode)
        except ValueError as exc:
            raise InvalidWorkflowTemplateRequest(str(exc)) from exc
        normalized["restoration_mode"] = mode
    if raw.get("restoration_strength") is not None:
        strength = raw["restoration_strength"]
        try:
            restoration.validate_strength(strength)
        except ValueError as exc:
            raise InvalidWorkflowTemplateRequest(str(exc)) from exc
        normalized["restoration_strength"] = float(strength)
    if raw.get("tonal_balance") is not None:
        normalized["tonal_balance"] = _bool(raw["tonal_balance"], "defaults.tonal_balance")
    if raw.get("seedvr2") is not None:
        normalized["seedvr2"] = _bool(raw["seedvr2"], "defaults.seedvr2")
    return normalized


def parse_template_payload(
    payload: object,
    *,
    template_id: str | None = None,
    builtin: bool = False,
    created_at: str | None = None,
    updated_at: str | None = None,
) -> WorkflowTemplate:
    if not isinstance(payload, Mapping):
        raise InvalidWorkflowTemplateRequest("template payload must be a JSON object")
    name = _text(payload.get("name"), "name", MAX_TEMPLATE_NAME)
    description = _text(
        payload.get("description", ""),
        "description",
        MAX_TEMPLATE_DESCRIPTION,
        allow_empty=True,
    )
    category = _text(payload.get("category", "custom"), "category", 32)
    if category not in TEMPLATE_CATEGORY_IDS:
        raise InvalidWorkflowTemplateRequest(
            f"category must be one of: {', '.join(sorted(TEMPLATE_CATEGORY_IDS))}"
        )
    execution_mode = _text(payload.get("execution_mode"), "execution_mode", 24)
    if execution_mode not in EXECUTION_MODES:
        raise InvalidWorkflowTemplateRequest(
            f"execution_mode must be one of: {', '.join(sorted(EXECUTION_MODES))}"
        )
    req_mode_raw = payload.get("required_reference_mode")
    required_reference_mode = (
        _text(req_mode_raw, "required_reference_mode", 32)
        if req_mode_raw is not None and req_mode_raw != ""
        else None
    )

    raw_slots = payload.get("slots")
    if not isinstance(raw_slots, list) or not raw_slots:
        raise InvalidWorkflowTemplateRequest("slots must be a non-empty list")
    if len(raw_slots) > MAX_SLOTS:
        raise InvalidWorkflowTemplateRequest(f"slots may contain at most {MAX_SLOTS} entries")
    slots = tuple(_parse_slot(item, idx) for idx, item in enumerate(raw_slots))
    if len({slot.key for slot in slots}) != len(slots):
        raise InvalidWorkflowTemplateRequest("slot keys must be unique")

    if execution_mode == "per_image":
        multi_slots = [slot for slot in slots if slot.multiple]
        if len(multi_slots) != 1:
            raise InvalidWorkflowTemplateRequest(
                "per_image templates must declare exactly one multi-image batch slot"
            )

    raw_variables = payload.get("variables", [])
    if raw_variables is None:
        raw_variables = []
    if not isinstance(raw_variables, list):
        raise InvalidWorkflowTemplateRequest("variables must be a list")
    if len(raw_variables) > MAX_VARIABLES:
        raise InvalidWorkflowTemplateRequest(
            f"variables may contain at most {MAX_VARIABLES} entries"
        )
    variables = tuple(_parse_variable(item, idx) for idx, item in enumerate(raw_variables))
    variable_keys = [var.key for var in variables]
    if len(set(variable_keys)) != len(variable_keys):
        raise InvalidWorkflowTemplateRequest("variable keys must be unique")
    slot_keys = {slot.key for slot in slots}
    colliding = slot_keys & set(variable_keys)
    if colliding:
        raise InvalidWorkflowTemplateRequest(
            f"variable key {sorted(colliding)[0]!r} collides with a photo slot key"
        )

    raw_shots = payload.get("shots", [])
    if not isinstance(raw_shots, list):
        raise InvalidWorkflowTemplateRequest("shots must be a list")
    if len(raw_shots) > MAX_SHOTS:
        raise InvalidWorkflowTemplateRequest(f"shots may contain at most {MAX_SHOTS} entries")
    shots = tuple(_parse_shot(item, idx) for idx, item in enumerate(raw_shots))
    if len({shot.shot_id for shot in shots}) != len(shots):
        raise InvalidWorkflowTemplateRequest("shot ids must be unique")

    if execution_mode == "fanout" and not shots:
        raise InvalidWorkflowTemplateRequest("fanout templates must declare at least one shot")

    default_prompt = _text(
        payload.get("default_prompt", ""),
        "default_prompt",
        MAX_PROMPT_LENGTH,
        allow_empty=True,
    )
    if (
        execution_mode == "per_image"
        and not default_prompt
        and required_reference_mode != "remove_background"
    ):
        raise InvalidWorkflowTemplateRequest(
            "per_image templates require a default_prompt unless using a mode with a built-in default prompt"
        )

    defaults = _parse_defaults(payload.get("defaults"))
    produces = _parse_tags(payload.get("produces"), "produces")
    accepts = _parse_tags(payload.get("accepts"), "accepts")
    i18n = _parse_i18n(
        payload.get("i18n"),
        "i18n",
        {"name": MAX_TEMPLATE_NAME, "description": MAX_TEMPLATE_DESCRIPTION},
    )

    now = _now()
    if template_id is None:
        raw_id = payload.get("id")
        if raw_id is not None and raw_id != "":
            resolved_id = _text(raw_id, "id", MAX_TEMPLATE_ID)
            if not _TEMPLATE_ID_PATTERN.fullmatch(resolved_id):
                raise InvalidWorkflowTemplateRequest(
                    "id must start with a lowercase letter or digit and contain only a-z, 0-9, -, _"
                )
        else:
            resolved_id = f"{_slug(name, 'template')}-{uuid.uuid4().hex[:8]}"
    else:
        resolved_id = template_id

    return WorkflowTemplate(
        template_id=resolved_id,
        name=name,
        description=description,
        category=category,
        execution_mode=execution_mode,
        required_reference_mode=required_reference_mode,
        slots=slots,
        variables=variables,
        shots=shots,
        default_prompt=default_prompt,
        defaults=defaults,
        produces=produces,
        accepts=accepts,
        i18n=i18n,
        builtin=builtin,
        created_at="" if builtin else (created_at or now),
        updated_at="" if builtin else (updated_at if updated_at is not None else now),
    )


def _load_builtin_templates(
    catalog_dir: Path = _WORKFLOW_CATALOG_DIR,
) -> tuple[WorkflowTemplate, ...]:
    if not catalog_dir.is_dir():
        raise RuntimeError(f"workflow catalog directory is missing: {catalog_dir}")
    catalog_files = sorted(catalog_dir.glob("*.json"))
    if not catalog_files:
        raise RuntimeError(f"workflow catalog directory contains no JSON files: {catalog_dir}")
    loaded: list[WorkflowTemplate] = []
    seen_ids: set[str] = set()
    for path in catalog_files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"invalid workflow catalog file {path.name}: {exc}") from exc
        entries = payload.get("templates") if isinstance(payload, Mapping) else None
        if not isinstance(entries, list):
            raise RuntimeError(
                f"workflow catalog file {path.name} must contain a 'templates' list"
            )
        for entry in entries:
            if (
                not isinstance(entry, Mapping)
                or not isinstance(entry.get("id"), str)
                or not entry["id"].strip()
            ):
                raise RuntimeError(
                    f"built-in template in {path.name} must declare a non-empty 'id'"
                )
            tpl = parse_template_payload(entry, builtin=True)
            if tpl.template_id in seen_ids:
                raise RuntimeError(
                    f"duplicate built-in workflow template id: {tpl.template_id!r}"
                )
            seen_ids.add(tpl.template_id)
            loaded.append(tpl)
    return tuple(loaded)


BUILTIN_TEMPLATES: tuple[WorkflowTemplate, ...] = _load_builtin_templates()
BUILTIN_TEMPLATES_BY_ID: dict[str, WorkflowTemplate] = {
    template.template_id: template for template in BUILTIN_TEMPLATES
}


class WorkflowTemplateStore:
    """Thread-safe JSON persistence for user-defined workflow templates."""

    def __init__(self, state_dir: str | os.PathLike):
        self.path = (
            Path(state_dir).expanduser().resolve() / "workflow-templates.json"
        )
        self._lock = threading.Lock()
        self._custom: dict[str, WorkflowTemplate] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise OSError(f"invalid workflow template store {self.path}: {exc}") from exc
        if (
            not isinstance(payload, dict)
            or payload.get("version") != TEMPLATE_STORE_VERSION
            or not isinstance(payload.get("templates"), list)
        ):
            raise OSError(
                f"invalid workflow template store {self.path}: unsupported version"
            )
        loaded: dict[str, WorkflowTemplate] = {}
        for entry in payload["templates"]:
            if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
                raise OSError(f"invalid template entry in {self.path}")
            tpl = parse_template_payload(
                entry,
                template_id=entry["id"],
                created_at=entry.get("created_at") if isinstance(entry.get("created_at"), str) else None,
            )
            if isinstance(entry.get("updated_at"), str) and entry["updated_at"]:
                tpl = WorkflowTemplate(
                    **{**tpl.__dict__, "updated_at": entry["updated_at"]}
                )
            loaded[tpl.template_id] = tpl
        self._custom = loaded

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": TEMPLATE_STORE_VERSION,
            "updated_at": _now(),
            "templates": [tpl.as_json() for tpl in self._custom.values()],
        }
        encoded = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        fd, tmp = tempfile.mkstemp(
            dir=str(self.path.parent),
            prefix=".workflow-templates.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def list_all(self) -> list[WorkflowTemplate]:
        with self._lock:
            return [*BUILTIN_TEMPLATES, *self._custom.values()]

    def get(self, template_id: str) -> WorkflowTemplate:
        if template_id in BUILTIN_TEMPLATES_BY_ID:
            return BUILTIN_TEMPLATES_BY_ID[template_id]
        with self._lock:
            tpl = self._custom.get(template_id)
        if tpl is None:
            raise WorkflowTemplateNotFoundError(f"workflow template not found: {template_id}")
        return tpl

    def create(self, payload: object) -> WorkflowTemplate:
        tpl = parse_template_payload(payload)
        with self._lock:
            if tpl.template_id in BUILTIN_TEMPLATES_BY_ID or tpl.template_id in self._custom:
                raise InvalidWorkflowTemplateRequest(
                    f"workflow template id {tpl.template_id!r} already exists"
                )
            if len(self._custom) >= MAX_CUSTOM_TEMPLATES:
                raise InvalidWorkflowTemplateRequest(
                    f"at most {MAX_CUSTOM_TEMPLATES} custom workflow templates may be stored"
                )
            self._custom[tpl.template_id] = tpl
            self._save_locked()
        return tpl

    def update(self, template_id: str, payload: object) -> WorkflowTemplate:
        if template_id in BUILTIN_TEMPLATES_BY_ID:
            raise ProtectedWorkflowTemplateError(
                "built-in workflow templates cannot be modified directly; duplicate as a custom template instead"
            )
        with self._lock:
            existing = self._custom.get(template_id)
            if existing is None:
                raise WorkflowTemplateNotFoundError(f"workflow template not found: {template_id}")
            updated = parse_template_payload(
                payload,
                template_id=template_id,
                created_at=existing.created_at,
            )
            self._custom[template_id] = updated
            self._save_locked()
        return updated

    def delete(self, template_id: str) -> None:
        if template_id in BUILTIN_TEMPLATES_BY_ID:
            raise ProtectedWorkflowTemplateError(
                "built-in workflow templates cannot be deleted"
            )
        with self._lock:
            if template_id not in self._custom:
                raise WorkflowTemplateNotFoundError(f"workflow template not found: {template_id}")
            del self._custom[template_id]
            self._save_locked()


def _resolve_model_and_descriptor(
    template: WorkflowTemplate,
    requested_model: object,
    base_config: WorkflowConfig,
) -> tuple[str, BackendDescriptor, ReferenceMode | None]:
    installed = available_generation_models(base_config.model_root)
    if not installed:
        raise InvalidWorkflowRunRequest("no generation models are installed")

    descriptors: dict[str, BackendDescriptor] = {}
    for model_name in installed:
        try:
            backend_id = backend_for_model(base_config.model_root, model_name)
            descriptors[model_name] = descriptor_for(backend_id)
        except (BundleError, FileNotFoundError, KeyError):
            continue

    model_backends_json = {
        name: desc.as_json() for name, desc in descriptors.items()
    }
    eligible = eligible_models_for_template(
        template,
        installed,
        model_backends_json,
        base_config=base_config,
    )
    if not eligible:
        mode_desc = template.required_reference_mode or "text_to_image"
        raise InvalidWorkflowRunRequest(
            f"no installed model supports workflow mode {mode_desc!r}"
        )

    if requested_model is not None and requested_model != "":
        chosen = _text(requested_model, "model", 256, error_cls=InvalidWorkflowRunRequest)
        if chosen not in eligible:
            raise InvalidWorkflowRunRequest(
                f"model {chosen!r} does not support template {template.template_id!r}"
            )
    else:
        chosen = recommend_model_for_template(
            template,
            eligible,
            model_backends_json,
            default_model=base_config.dit_model_name,
        ) or eligible[0]

    descriptor = descriptors[chosen]
    ref_mode = (
        descriptor.reference_mode(template.required_reference_mode)
        if template.required_reference_mode is not None
        else None
    )
    return chosen, descriptor, ref_mode


def _parse_slot_bindings(
    template: WorkflowTemplate,
    raw_slots: object,
) -> dict[str, list[str]]:
    if not isinstance(raw_slots, Mapping):
        raise InvalidWorkflowRunRequest("slots must be an object mapping slot keys to reference IDs")
    known_keys = {slot.key for slot in template.slots}
    unknown = set(raw_slots) - known_keys
    if unknown:
        raise InvalidWorkflowRunRequest(f"unknown slot key: {sorted(unknown)[0]}")

    bindings: dict[str, list[str]] = {}
    for slot in template.slots:
        raw_value = raw_slots.get(slot.key)
        ids: list[str]
        if raw_value is None:
            ids = []
        elif isinstance(raw_value, str):
            ids = [_validate_reference_id(raw_value, f"slots.{slot.key}")]
        elif isinstance(raw_value, list):
            ids = [
                _validate_reference_id(item, f"slots.{slot.key}[{idx}]")
                for idx, item in enumerate(raw_value)
            ]
        else:
            raise InvalidWorkflowRunRequest(
                f"slots.{slot.key} must be a reference ID or list of reference IDs"
            )
        if slot.required and not ids:
            raise InvalidWorkflowRunRequest(
                f"required photo slot {slot.label!r} ({slot.key}) is missing"
            )
        if not slot.multiple and len(ids) > 1:
            raise InvalidWorkflowRunRequest(
                f"slot {slot.key!r} accepts at most 1 image"
            )
        if len(ids) > slot.max_items:
            raise InvalidWorkflowRunRequest(
                f"slot {slot.key!r} accepts at most {slot.max_items} images"
            )
        if slot.multiple and len(set(ids)) != len(ids):
            raise InvalidWorkflowRunRequest(
                f"slot {slot.key!r} contains duplicate image IDs"
            )
        bindings[slot.key] = ids
    return bindings


def _parse_variable_values(
    template: WorkflowTemplate,
    raw_variables: object,
) -> dict[str, str]:
    if raw_variables is None:
        raw_variables = {}
    if not isinstance(raw_variables, Mapping):
        raise InvalidWorkflowRunRequest("variables must be an object mapping variable keys to strings")
    declared = {var.key: var for var in template.variables}
    unknown = set(raw_variables) - set(declared)
    if unknown:
        raise InvalidWorkflowRunRequest(f"unknown template variable: {sorted(unknown)[0]}")
    resolved: dict[str, str] = {}
    for var in template.variables:
        raw = raw_variables.get(var.key)
        if raw is None:
            value = var.default
        else:
            value = _text(
                raw,
                f"variables.{var.key}",
                MAX_VARIABLE_VALUE,
                allow_empty=True,
                error_cls=InvalidWorkflowRunRequest,
            )
            if not value and var.default and not var.required:
                value = ""
        if var.required and not value:
            raise InvalidWorkflowRunRequest(
                f"required template field {var.label!r} ({var.key}) must not be empty"
            )
        option_values = {opt.value for opt in var.options}
        if var.kind == "select" and value and option_values and value not in option_values:
            raise InvalidWorkflowRunRequest(
                f"variables.{var.key} must be one of the declared options"
            )
        resolved[var.key] = value
    return resolved


def _merge_prompt_tokens(
    slot_tokens: Mapping[str, str],
    variable_values: Mapping[str, str],
) -> dict[str, str]:
    """Combine image slot tokens with variable values (resolving slot citations inside variables)."""
    merged = dict(slot_tokens)
    for key, value in variable_values.items():
        merged[key] = _render_prompt_template(value, slot_tokens) if value else ""
    return merged


def _build_role_images_and_tokens(
    template: WorkflowTemplate,
    item_slot_bindings: Mapping[str, Sequence[str]],
    ref_mode: ReferenceMode | None,
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Map per-item slot bindings to ``references.images`` and prompt tokens."""
    role_lists: dict[str, list[str]] = {}
    slot_ref_indices: dict[str, list[int]] = {}

    # Preserve reference numbering in the exact role order the backend declares.
    ordered_role_names = (
        tuple(role.role for role in ref_mode.roles)
        if ref_mode is not None
        else ()
    )
    role_slots_entries: list[tuple[str, str, str, int | None]] = []
    for slot in template.slots:
        ids = list(item_slot_bindings.get(slot.key, ()))
        for idx, ref_id in enumerate(ids):
            target_role = (
                slot.overflow_role
                if (idx > 0 and slot.overflow_role)
                else slot.role
            )
            role_slots_entries.append((target_role, slot.key, ref_id, idx))

    for role_name in ordered_role_names:
        role_lists[role_name] = []

    for target_role, _slot_key, ref_id, _idx in role_slots_entries:
        bucket = role_lists.setdefault(target_role, [])
        if ref_id in bucket:
            raise InvalidWorkflowRunRequest(
                f"reference image {ref_id} cannot be assigned more than once to role {target_role!r}"
            )
        bucket.append(ref_id)

    # Remove empty role buckets.
    role_images = {role: ids for role, ids in role_lists.items() if ids}

    # Assign 1-based reference indices across non-mask roles in descriptor order.
    mask_roles = (
        {role.role for role in ref_mode.roles if role.mask}
        if ref_mode is not None
        else set()
    )
    ref_id_to_index: dict[str, int] = {}
    running_index = 1
    role_order = list(ordered_role_names) + [
        role for role in role_images if role not in ordered_role_names
    ]
    for role_name in role_order:
        if role_name in mask_roles:
            continue
        for ref_id in role_images.get(role_name, ()):
            ref_id_to_index[ref_id] = running_index
            running_index += 1

    # Validate role min/max constraints against the backend's ReferenceMode.
    if ref_mode is not None:
        for role_spec in ref_mode.roles:
            count = len(role_images.get(role_spec.role, ()))
            if count < role_spec.min:
                raise InvalidWorkflowRunRequest(
                    f"mode {ref_mode.id!r} requires at least {role_spec.min} {role_spec.role} image(s)"
                )
            if role_spec.max is not None and count > role_spec.max:
                raise InvalidWorkflowRunRequest(
                    f"mode {ref_mode.id!r} accepts at most {role_spec.max} {role_spec.role} image(s)"
                )

    bound_tokens: dict[str, str] = {}
    slot_by_key = {slot.key: slot for slot in template.slots}
    for slot in template.slots:
        ids = list(item_slot_bindings.get(slot.key, ()))
        if not ids:
            continue
        indices = [
            ref_id_to_index[ref_id]
            for ref_id in ids
            if ref_id in ref_id_to_index
        ]
        slot_ref_indices[slot.key] = indices
        if indices:
            bound_tokens[slot.key] = _format_reference_token(
                ref_mode, indices[0], slot.fallback_text
            )
            for offset, ref_index in enumerate(indices, start=1):
                bound_tokens[f"{slot.key}{offset}"] = _format_reference_token(
                    ref_mode, ref_index, slot.fallback_text
                )
        elif slot.fallback_text:
            bound_tokens[slot.key] = slot.fallback_text

    # Universal numbered aliases: {{ref1}}, {{ref2}}, ..., and {{source}}.
    all_numbered = sorted(
        ((idx, ref_id) for ref_id, idx in ref_id_to_index.items()),
        key=lambda pair: pair[0],
    )
    for idx, _ref_id in all_numbered:
        token = _format_reference_token(ref_mode, idx, f"reference {idx}")
        bound_tokens[f"ref{idx}"] = token
        if idx == 1 and "source" not in bound_tokens:
            first_fallback = next(
                (slot_by_key[k].fallback_text for k in slot_ref_indices if 1 in slot_ref_indices[k]),
                "the source image",
            )
            bound_tokens["source"] = _format_reference_token(ref_mode, 1, first_fallback)

    return role_images, bound_tokens


def _resolve_item_seed(
    seed_strategy: str,
    base_seed: int,
    item_index: int,
) -> int:
    if seed_strategy == "fixed":
        return base_seed
    if seed_strategy == "incremental":
        return (base_seed + item_index) % (MAX_JOB_SEED + 1)
    return secrets.randbelow(MAX_JOB_SEED + 1)


def _normalize_run_settings(
    template: WorkflowTemplate,
    raw_settings: object,
    descriptor: BackendDescriptor,
    ref_mode: ReferenceMode | None,
) -> dict[str, Any]:
    if raw_settings is None:
        raw_settings = {}
    if not isinstance(raw_settings, Mapping):
        raise InvalidWorkflowRunRequest("settings must be a JSON object")

    defaults = template.defaults
    settings: dict[str, Any] = {}

    use_source_size = _bool(
        raw_settings.get("use_source_size", defaults.get("use_source_size", False)),
        "settings.use_source_size",
        error_cls=InvalidWorkflowRunRequest,
    )
    if ref_mode is None or not ref_mode.source_canvas:
        use_source_size = False
    settings["use_source_size"] = use_source_size

    width_raw = raw_settings.get("width", defaults.get("width"))
    height_raw = raw_settings.get("height", defaults.get("height"))
    if width_raw is not None:
        settings["width"] = _positive_int(
            width_raw, "settings.width", minimum=MIN_OUTPUT_SIDE, maximum=MAX_OUTPUT_SIDE, error_cls=InvalidWorkflowRunRequest
        )
    if height_raw is not None:
        settings["height"] = _positive_int(
            height_raw, "settings.height", minimum=MIN_OUTPUT_SIDE, maximum=MAX_OUTPUT_SIDE, error_cls=InvalidWorkflowRunRequest
        )
    if raw_settings.get("steps", defaults.get("steps")) is not None:
        settings["steps"] = _positive_int(
            raw_settings.get("steps", defaults.get("steps")),
            "settings.steps",
            minimum=1,
            maximum=100,
            error_cls=InvalidWorkflowRunRequest,
        )
    if raw_settings.get("reference_resolution", defaults.get("reference_resolution")) is not None:
        settings["reference_resolution"] = _positive_int(
            raw_settings.get("reference_resolution", defaults.get("reference_resolution")),
            "settings.reference_resolution",
            minimum=0,
            maximum=4096,
            error_cls=InvalidWorkflowRunRequest,
        )

    if ref_mode is not None and ref_mode.variants:
        variant_raw = raw_settings.get(
            "reference_variant",
            defaults.get("reference_variant", ref_mode.variants[0]),
        )
        variant = _text(
            variant_raw,
            "settings.reference_variant",
            32,
            error_cls=InvalidWorkflowRunRequest,
        )
        if variant not in ref_mode.variants:
            raise InvalidWorkflowRunRequest(
                f"settings.reference_variant must be one of: {', '.join(ref_mode.variants)}"
            )
        settings["reference_variant"] = variant

    if ref_mode is not None and ref_mode.strength is not None:
        strength_raw = raw_settings.get(
            "reference_strength", defaults.get("reference_strength")
        )
        if strength_raw is not None:
            low, high = ref_mode.strength
            if (
                isinstance(strength_raw, bool)
                or not isinstance(strength_raw, (int, float))
                or not math.isfinite(strength_raw)
                or not low <= float(strength_raw) <= high
            ):
                raise InvalidWorkflowRunRequest(
                    f"settings.reference_strength must be between {low} and {high}"
                )
            settings["reference_strength"] = float(strength_raw)

    seed_strategy = _text(
        raw_settings.get("seed_strategy", defaults.get("seed_strategy", "incremental")),
        "settings.seed_strategy",
        24,
        error_cls=InvalidWorkflowRunRequest,
    )
    if seed_strategy not in SEED_STRATEGIES:
        raise InvalidWorkflowRunRequest(
            f"settings.seed_strategy must be one of: {', '.join(sorted(SEED_STRATEGIES))}"
        )
    settings["seed_strategy"] = seed_strategy

    raw_seed = raw_settings.get("seed")
    if raw_seed is not None:
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int) or not 0 <= raw_seed <= MAX_JOB_SEED:
            raise InvalidWorkflowRunRequest(
                f"settings.seed must be an integer between 0 and {MAX_JOB_SEED}"
            )
        settings["seed"] = raw_seed
    else:
        settings["seed"] = secrets.randbelow(MAX_JOB_SEED + 1)

    output_format_raw = raw_settings.get("output_format", defaults.get("output_format"))
    if ref_mode is not None and ref_mode.alpha_output:
        settings["output_format"] = ALPHA_OUTPUT_FORMAT
    elif output_format_raw is not None:
        fmt = _text(output_format_raw, "settings.output_format", 16, error_cls=InvalidWorkflowRunRequest).lower()
        if fmt not in OUTPUT_FORMATS:
            raise InvalidWorkflowRunRequest(
                f"settings.output_format must be one of: {', '.join(OUTPUT_FORMATS)}"
            )
        settings["output_format"] = fmt

    # Merge backend toggles, retaining only toggles the chosen descriptor supports.
    merged_toggles: dict[str, bool] = {}
    default_toggles = defaults.get("toggles")
    if isinstance(default_toggles, Mapping):
        for name, val in default_toggles.items():
            if name in descriptor.backend_params:
                merged_toggles[name] = bool(val)
    raw_toggles = raw_settings.get("toggles")
    if raw_toggles is not None:
        if not isinstance(raw_toggles, Mapping):
            raise InvalidWorkflowRunRequest("settings.toggles must be an object")
        for name, val in raw_toggles.items():
            if name not in BACKEND_TOGGLES:
                raise InvalidWorkflowRunRequest(f"unknown backend toggle: {name}")
            if name in descriptor.backend_params:
                merged_toggles[name] = _bool(
                    val, f"settings.toggles.{name}", error_cls=InvalidWorkflowRunRequest
                )
    settings["toggles"] = merged_toggles

    # Optional finishing controls.
    restoration_mode = raw_settings.get("restoration_mode", defaults.get("restoration_mode"))
    if restoration_mode is not None:
        mode = _text(restoration_mode, "settings.restoration_mode", 32, error_cls=InvalidWorkflowRunRequest)
        try:
            restoration.validate_mode(mode)
        except ValueError as exc:
            raise InvalidWorkflowRunRequest(str(exc)) from exc
        settings["restoration_mode"] = mode
    restoration_strength = raw_settings.get("restoration_strength", defaults.get("restoration_strength"))
    if restoration_strength is not None:
        try:
            restoration.validate_strength(restoration_strength)
        except ValueError as exc:
            raise InvalidWorkflowRunRequest(str(exc)) from exc
        settings["restoration_strength"] = float(restoration_strength)
    if raw_settings.get("tonal_balance", defaults.get("tonal_balance")) is not None:
        settings["tonal_balance"] = _bool(
            raw_settings.get("tonal_balance", defaults.get("tonal_balance")),
            "settings.tonal_balance",
            error_cls=InvalidWorkflowRunRequest,
        )
    if raw_settings.get("seedvr2", defaults.get("seedvr2")) is not None:
        settings["seedvr2"] = _bool(
            raw_settings.get("seedvr2", defaults.get("seedvr2")),
            "settings.seedvr2",
            error_cls=InvalidWorkflowRunRequest,
        )
    return settings


def _compile_job_request(
    *,
    prompt: str,
    model: str,
    ref_mode: ReferenceMode | None,
    role_images: Mapping[str, Sequence[str]],
    settings: Mapping[str, Any],
    seed: int,
    output_subdir: str,
    width_override: int | None = None,
    height_override: int | None = None,
    use_source_size_override: bool | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "model": model,
        "seed": seed,
    }
    use_source_size = (
        use_source_size_override
        if use_source_size_override is not None
        else bool(settings.get("use_source_size", False))
    )
    if ref_mode is None or not ref_mode.source_canvas:
        use_source_size = False

    width = width_override if width_override is not None else settings.get("width")
    height = height_override if height_override is not None else settings.get("height")
    if not use_source_size:
        if width is not None:
            params["width"] = width
        if height is not None:
            params["height"] = height
    if settings.get("steps") is not None:
        params["steps"] = settings["steps"]
    for toggle_name, toggle_val in (settings.get("toggles") or {}).items():
        params[toggle_name] = bool(toggle_val)
    if settings.get("restoration_mode") is not None:
        params["restoration_mode"] = settings["restoration_mode"]
    if settings.get("restoration_strength") is not None:
        params["restoration_strength"] = settings["restoration_strength"]
    if settings.get("tonal_balance") is not None:
        params["tonal_balance"] = bool(settings["tonal_balance"])

    output: dict[str, Any] = {"subdir": output_subdir}
    if settings.get("output_format"):
        output["format"] = settings["output_format"]

    request: dict[str, Any] = {
        "prompt": prompt,
        "params": params,
        "output": output,
    }
    if settings.get("seedvr2") is not None:
        request["enhancement"] = {
            "seedvr2": {"enabled": bool(settings["seedvr2"])}
        }
    if ref_mode is not None and role_images:
        ref_payload: dict[str, Any] = {
            "mode": ref_mode.id,
            "images": {role: list(ids) for role, ids in role_images.items()},
        }
        if settings.get("reference_resolution") is not None:
            ref_payload["resolution"] = settings["reference_resolution"]
        if settings.get("reference_variant") and ref_mode.variants:
            ref_payload["variant"] = settings["reference_variant"]
        if settings.get("reference_strength") is not None and ref_mode.strength is not None:
            ref_payload["strength"] = settings["reference_strength"]
        if use_source_size:
            ref_payload["use_source_size"] = True
        request["references"] = ref_payload
    return request


def compile_workflow_run(
    payload: object,
    templates: WorkflowTemplateStore,
    base_config: WorkflowConfig,
    *,
    run_id: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compile a run request into a persisted run plan and concrete job requests."""
    if not isinstance(payload, Mapping):
        raise InvalidWorkflowRunRequest("workflow run request must be a JSON object")

    template_id = _text(payload.get("template_id"), "template_id", MAX_TEMPLATE_ID, error_cls=InvalidWorkflowRunRequest)
    template = templates.get(template_id)

    name_raw = payload.get("name")
    run_name = (
        _text(name_raw, "name", MAX_RUN_NAME, error_cls=InvalidWorkflowRunRequest)
        if name_raw is not None and str(name_raw).strip()
        else template.name
    )

    model, descriptor, ref_mode = _resolve_model_and_descriptor(
        template, payload.get("model"), base_config
    )
    settings = _normalize_run_settings(template, payload.get("settings"), descriptor, ref_mode)
    slot_bindings = _parse_slot_bindings(template, payload.get("slots"))
    variable_values = _parse_variable_values(template, payload.get("variables"))

    resolved_run_id = run_id or uuid.uuid4().hex
    output_subdir = f"{WORKFLOW_OUTPUT_DIRECTORY}/{resolved_run_id}"
    seed_strategy = settings["seed_strategy"]
    base_seed = settings["seed"]

    compiled_items: list[dict[str, Any]] = []
    job_requests: list[dict[str, Any]] = []

    if template.execution_mode == "fanout":
        raw_shots = payload.get("shots")
        if raw_shots is None:
            effective_shots = [shot for shot in template.shots if shot.enabled]
        else:
            if not isinstance(raw_shots, list) or not raw_shots:
                raise InvalidWorkflowRunRequest("shots override must be a non-empty list")
            if len(raw_shots) > MAX_SHOTS:
                raise InvalidWorkflowRunRequest(f"at most {MAX_SHOTS} shots are allowed per run")
            effective_shots = []
            for idx, item in enumerate(raw_shots):
                try:
                    parsed_shot = _parse_shot(item, idx)
                except InvalidWorkflowTemplateRequest as exc:
                    raise InvalidWorkflowRunRequest(str(exc)) from exc
                if parsed_shot.enabled:
                    effective_shots.append(parsed_shot)
        if not effective_shots:
            raise InvalidWorkflowRunRequest("select at least one enabled shot to run")

        role_images, slot_tokens = _build_role_images_and_tokens(template, slot_bindings, ref_mode)
        bound_tokens = _merge_prompt_tokens(slot_tokens, variable_values)
        for item_index, shot in enumerate(effective_shots):
            compiled_prompt = _render_prompt_template(shot.prompt, bound_tokens)
            if not compiled_prompt and not (ref_mode and ref_mode.default_prompt):
                raise InvalidWorkflowRunRequest(f"shot {shot.label!r} produced an empty prompt")
            seed = _resolve_item_seed(seed_strategy, base_seed, item_index)
            req = _compile_job_request(
                prompt=compiled_prompt,
                model=model,
                ref_mode=ref_mode,
                role_images=role_images,
                settings=settings,
                seed=seed,
                output_subdir=output_subdir,
                width_override=shot.width,
                height_override=shot.height,
                use_source_size_override=shot.use_source_size,
            )
            compiled_items.append(
                {
                    "index": item_index,
                    "shot_id": shot.shot_id,
                    "label": shot.label,
                    "prompt": compiled_prompt or (ref_mode.default_prompt if ref_mode else ""),
                    "template_prompt": shot.prompt,
                    "seed": seed,
                    "references": {role: list(ids) for role, ids in role_images.items()},
                    "request": req,
                    "job_id": None,
                    "job_history": [],
                }
            )
            job_requests.append(req)

    elif template.execution_mode == "per_image":
        batch_slot = next(slot for slot in template.slots if slot.multiple)
        batch_ids = slot_bindings.get(batch_slot.key, [])
        if not batch_ids:
            raise InvalidWorkflowRunRequest(
                f"upload at least one photo for {batch_slot.label!r}"
            )
        raw_prompt = payload.get("prompt")
        prompt_template = (
            _text(raw_prompt, "prompt", MAX_PROMPT_LENGTH, allow_empty=True, error_cls=InvalidWorkflowRunRequest)
            if raw_prompt is not None
            else template.default_prompt
        )
        for item_index, ref_id in enumerate(batch_ids):
            item_slots = dict(slot_bindings)
            item_slots[batch_slot.key] = [ref_id]
            role_images, slot_tokens = _build_role_images_and_tokens(template, item_slots, ref_mode)
            bound_tokens = _merge_prompt_tokens(slot_tokens, variable_values)
            compiled_prompt = _render_prompt_template(prompt_template, bound_tokens)
            effective_prompt = compiled_prompt or (ref_mode.default_prompt if ref_mode else "")
            if not effective_prompt:
                raise InvalidWorkflowRunRequest("prompt must not be empty")
            seed = _resolve_item_seed(seed_strategy, base_seed, item_index)
            req = _compile_job_request(
                prompt=compiled_prompt,
                model=model,
                ref_mode=ref_mode,
                role_images=role_images,
                settings=settings,
                seed=seed,
                output_subdir=output_subdir,
            )
            compiled_items.append(
                {
                    "index": item_index,
                    "shot_id": f"image-{item_index + 1:03d}",
                    "label": f"Photo {item_index + 1}",
                    "source_reference_id": ref_id,
                    "prompt": effective_prompt,
                    "template_prompt": prompt_template,
                    "seed": seed,
                    "references": {role: list(ids) for role, ids in role_images.items()},
                    "request": req,
                    "job_id": None,
                    "job_history": [],
                }
            )
            job_requests.append(req)

    elif template.execution_mode == "prompt_file":
        raw_lines = payload.get("prompts")
        if raw_lines is not None:
            if not isinstance(raw_lines, list) or any(not isinstance(item, str) for item in raw_lines):
                raise InvalidWorkflowRunRequest("prompts must be a list of strings")
            lines = parse_prompt_file_lines("\n".join(raw_lines))
        else:
            prompt_text = payload.get("prompt_text", "")
            lines = parse_prompt_file_lines(prompt_text)
        if not lines:
            raise InvalidWorkflowRunRequest(
                "provide at least one non-empty prompt line (comments starting with # are ignored)"
            )
        role_images, slot_tokens = _build_role_images_and_tokens(template, slot_bindings, ref_mode)
        bound_tokens = _merge_prompt_tokens(slot_tokens, variable_values)
        for item_index, line in enumerate(lines):
            compiled_prompt = _render_prompt_template(line, bound_tokens)
            if not compiled_prompt:
                raise InvalidWorkflowRunRequest(f"prompt line {item_index + 1} expanded to empty text")
            seed = _resolve_item_seed(seed_strategy, base_seed, item_index)
            req = _compile_job_request(
                prompt=compiled_prompt,
                model=model,
                ref_mode=ref_mode,
                role_images=role_images,
                settings=settings,
                seed=seed,
                output_subdir=output_subdir,
            )
            compiled_items.append(
                {
                    "index": item_index,
                    "shot_id": f"line-{item_index + 1:03d}",
                    "label": f"Prompt {item_index + 1}",
                    "prompt": compiled_prompt,
                    "template_prompt": line,
                    "seed": seed,
                    "references": {role: list(ids) for role, ids in role_images.items()},
                    "request": req,
                    "job_id": None,
                    "job_history": [],
                }
            )
            job_requests.append(req)

    all_ref_ids = sorted(
        {
            ref_id
            for ids in slot_bindings.values()
            for ref_id in ids
        }
    )

    plan = {
        "schema": WORKFLOW_RUN_STORE_VERSION,
        "id": resolved_run_id,
        "name": run_name,
        "template_id": template.template_id,
        "template_name": template.name,
        "category": template.category,
        "execution_mode": template.execution_mode,
        "required_reference_mode": template.required_reference_mode,
        "produces": list(template.produces),
        "model": model,
        "output_subdir": output_subdir,
        "created_at": _now(),
        "slots": {key: list(ids) for key, ids in slot_bindings.items() if ids},
        "variables": variable_values,
        "reference_ids": all_ref_ids,
        "settings": settings,
        "items": compiled_items,
    }
    return plan, job_requests


def attach_workflow_job_ids(
    plan: dict[str, Any],
    job_ids: Sequence[str],
) -> dict[str, Any]:
    items = plan.get("items") or []
    if len(items) != len(job_ids):
        raise ValueError("workflow job count does not match compiled item count")
    updated = {
        **plan,
        "items": [
            {
                **item,
                "job_id": job_id,
                "job_history": [*item.get("job_history", []), job_id],
            }
            for item, job_id in zip(items, job_ids, strict=True)
        ],
    }
    return updated


def preview_workflow_run(
    payload: object,
    templates: WorkflowTemplateStore,
    base_config: WorkflowConfig,
) -> dict[str, Any]:
    plan, _requests = compile_workflow_run(payload, templates, base_config)
    preview_items: list[dict[str, Any]] = []
    for item in plan["items"]:
        req_params = (item.get("request") or {}).get("params") or {}
        req_refs = (item.get("request") or {}).get("references") or {}
        preview_items.append(
            {
                "index": item["index"],
                "shot_id": item["shot_id"],
                "label": item["label"],
                "prompt": item["prompt"],
                "seed": item["seed"],
                **({"width": req_params["width"]} if "width" in req_params else {}),
                **({"height": req_params["height"]} if "height" in req_params else {}),
                "use_source_size": bool(req_refs.get("use_source_size", False)),
                **(
                    {"source_reference_id": item["source_reference_id"]}
                    if "source_reference_id" in item
                    else {}
                ),
                "references": item["references"],
            }
        )
    return {
        "name": plan["name"],
        "template_id": plan["template_id"],
        "template_name": plan["template_name"],
        "execution_mode": plan["execution_mode"],
        "model": plan["model"],
        "variables": plan["variables"],
        "settings": plan["settings"],
        "item_count": len(plan["items"]),
        "reference_count": len(plan["reference_ids"]),
        "items": preview_items,
    }


def summarize_workflow_run(
    run: Mapping[str, Any],
    jobs_by_id: Mapping[str, SubmittedJob],
    *,
    include_items: bool = True,
    image_lookup: Callable[[str], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Reconcile a persisted workflow run against live ``SubmittedJob`` states."""
    counts = {
        "total": 0,
        "queued": 0,
        "running": 0,
        "succeeded": 0,
        "failed": 0,
        "cancelled": 0,
        "missing": 0,
    }
    hydrated_items: list[dict[str, Any]] = []
    for item in run.get("items") or ():
        counts["total"] += 1
        job_id = item.get("job_id")
        job = jobs_by_id.get(job_id) if isinstance(job_id, str) else None
        if job is None:
            state = "cancelled" if item.get("cancelled") else "missing"
            counts[state] += 1
            result_paths: list[str] = []
            error = None
            created_at = None
            finished_at = None
        else:
            state = job.state
            counts[state] = counts.get(state, 0) + 1
            result_paths = list(job.result_paths)
            error = job.error
            created_at = job.created_at
            finished_at = job.finished_at
        if include_items:
            outputs = []
            for path in result_paths:
                record = image_lookup(path) if image_lookup is not None else None
                outputs.append(
                    {
                        "path": path,
                        **({"image": record} if record is not None else {}),
                    }
                )
            hydrated_items.append(
                {
                    "index": item["index"],
                    "shot_id": item["shot_id"],
                    "label": item["label"],
                    "prompt": item["prompt"],
                    "template_prompt": item.get("template_prompt", item["prompt"]),
                    "seed": item["seed"],
                    **(
                        {"source_reference_id": item["source_reference_id"]}
                        if "source_reference_id" in item
                        else {}
                    ),
                    "references": item.get("references", {}),
                    "job_id": job_id,
                    "attempts": len(item.get("job_history") or ([job_id] if job_id else [])),
                    "state": state,
                    "error": error,
                    "created_at": created_at,
                    "finished_at": finished_at,
                    "outputs": outputs,
                }
            )

    if counts["total"] == 0:
        status = "completed"
    elif counts["running"] > 0:
        status = "running"
    elif counts["queued"] > 0:
        status = "queued"
    elif counts["failed"] > 0 and counts["succeeded"] == 0:
        status = "failed"
    elif counts["failed"] > 0:
        status = "completed_with_errors"
    elif counts["cancelled"] > 0 and counts["succeeded"] == 0:
        status = "cancelled"
    else:
        status = "completed"

    payload: dict[str, Any] = {
        "id": run["id"],
        "name": run["name"],
        "template_id": run["template_id"],
        "template_name": run["template_name"],
        "category": run.get("category", "custom"),
        "execution_mode": run["execution_mode"],
        "required_reference_mode": run.get("required_reference_mode"),
        "produces": list(run.get("produces") or ()),
        "model": run["model"],
        "output_subdir": run["output_subdir"],
        "created_at": run["created_at"],
        "slots": run.get("slots", {}),
        "variables": run.get("variables", {}),
        "reference_ids": run.get("reference_ids", []),
        "settings": run.get("settings", {}),
        "status": status,
        "counts": counts,
    }
    if include_items:
        payload["items"] = hydrated_items
    return payload


class WorkflowRunStore:
    """Workflow runs stored transactionally alongside submitted jobs."""

    def __init__(
        self,
        state_dir: str | os.PathLike,
        *,
        database_path: str | os.PathLike | None = None,
    ):
        state = Path(state_dir).expanduser().resolve()
        state.mkdir(parents=True, exist_ok=True)
        self.path = (
            Path(database_path).expanduser().resolve()
            if database_path is not None
            else state / SUBMITTED_JOB_QUEUE_DATABASE_NAME
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS workflow_runs (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    run_json TEXT NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def _decode(raw: str) -> dict[str, Any]:
        try:
            run = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise OSError("invalid workflow run record") from exc
        if (
            not isinstance(run, dict)
            or run.get("schema") != WORKFLOW_RUN_STORE_VERSION
            or not isinstance(run.get("id"), str)
        ):
            raise OSError("unsupported workflow run record schema")
        return run

    def create(
        self,
        plan: dict[str, Any],
        *,
        connection: sqlite3.Connection | None = None,
    ) -> dict[str, Any]:
        if (
            not isinstance(plan, dict)
            or plan.get("schema") != WORKFLOW_RUN_STORE_VERSION
            or not isinstance(plan.get("id"), str)
            or not _RUN_ID_PATTERN.fullmatch(plan["id"])
        ):
            raise InvalidWorkflowRunRequest("invalid workflow run plan")
        encoded = json.dumps(plan, allow_nan=False, separators=(",", ":"))
        sql = (
            "INSERT INTO workflow_runs(run_id, created_at, run_json) "
            "VALUES (?, ?, ?)"
        )
        params = (plan["id"], plan["created_at"], encoded)
        if connection is not None:
            connection.execute(sql, params)
            return plan
        with self._lock, self._connect() as owned:
            owned.execute(sql, params)
        return plan

    def update(
        self,
        plan: dict[str, Any],
        *,
        connection: sqlite3.Connection | None = None,
    ) -> dict[str, Any]:
        encoded = json.dumps(plan, allow_nan=False, separators=(",", ":"))
        sql = "UPDATE workflow_runs SET run_json = ? WHERE run_id = ?"
        params = (encoded, plan["id"])
        if connection is not None:
            cursor = connection.execute(sql, params)
            if cursor.rowcount == 0:
                raise WorkflowRunNotFoundError(f"workflow run not found: {plan['id']}")
            return plan
        with self._lock, self._connect() as owned:
            cursor = owned.execute(sql, params)
            if cursor.rowcount == 0:
                raise WorkflowRunNotFoundError(f"workflow run not found: {plan['id']}")
        return plan

    def get(self, run_id: str) -> dict[str, Any]:
        if not isinstance(run_id, str) or not _RUN_ID_PATTERN.fullmatch(run_id):
            raise WorkflowRunNotFoundError("workflow run not found")
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT run_json FROM workflow_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            raise WorkflowRunNotFoundError(f"workflow run not found: {run_id}")
        return self._decode(row["run_json"])

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_WORKFLOW_RUNS:
            raise InvalidWorkflowRunRequest(
                f"limit must be between 1 and {MAX_WORKFLOW_RUNS}"
            )
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT run_json FROM workflow_runs ORDER BY sequence DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._decode(row["run_json"]) for row in rows]

    def delete(self, run_id: str) -> dict[str, Any]:
        existing = self.get(run_id)
        with self._lock, self._connect() as connection:
            connection.execute("DELETE FROM workflow_runs WHERE run_id = ?", (run_id,))
        return existing

    def prune_excess(self, keep: int = MAX_WORKFLOW_RUNS) -> list[str]:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT run_id FROM workflow_runs
                ORDER BY sequence DESC
                LIMIT -1 OFFSET ?
                """,
                (keep,),
            ).fetchall()
            removed = [row["run_id"] for row in rows]
            if removed:
                connection.executemany(
                    "DELETE FROM workflow_runs WHERE run_id = ?",
                    [(run_id,) for run_id in removed],
                )
        return removed

    def protected_reference_ids(self) -> set[str]:
        """Return all uploaded reference IDs pinned by stored workflow runs."""
        with self._lock, self._connect() as connection:
            rows = connection.execute("SELECT run_json FROM workflow_runs").fetchall()
        protected: set[str] = set()
        for row in rows:
            try:
                run = self._decode(row["run_json"])
            except OSError:
                continue
            for ref_id in run.get("reference_ids") or ():
                if isinstance(ref_id, str):
                    protected.add(ref_id)
        return protected


def retry_workflow_run_item(
    run_id: str,
    item_index: int,
    override: object,
    *,
    runs: WorkflowRunStore,
    submitted_jobs: SubmittedJobQueue,
    base_config: WorkflowConfig,
    identity_resolver: Callable[[str], os.PathLike] | None,
) -> dict[str, Any]:
    """Enqueue a new job for one item in an existing run, reusing its pinned references."""
    run = runs.get(run_id)
    items = list(run.get("items") or ())
    if isinstance(item_index, bool) or not isinstance(item_index, int) or not 0 <= item_index < len(items):
        raise WorkflowRunNotFoundError(f"workflow run item {item_index} not found")

    if override is None:
        override = {}
    if not isinstance(override, Mapping):
        raise InvalidWorkflowRunRequest("retry payload must be a JSON object")

    item = dict(items[item_index])
    req = json.loads(json.dumps(item["request"]))

    if "prompt" in override and override["prompt"] is not None:
        new_prompt = _text(
            override["prompt"], "prompt", MAX_PROMPT_LENGTH, error_cls=InvalidWorkflowRunRequest
        )
        req["prompt"] = new_prompt
        item["prompt"] = new_prompt

    if "seed" in override and override["seed"] is not None:
        raw_seed = override["seed"]
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int) or not 0 <= raw_seed <= MAX_JOB_SEED:
            raise InvalidWorkflowRunRequest(
                f"seed must be an integer between 0 and {MAX_JOB_SEED}"
            )
        new_seed = raw_seed
    else:
        new_seed = secrets.randbelow(MAX_JOB_SEED + 1)

    req.setdefault("params", {})["seed"] = new_seed
    item["seed"] = new_seed
    item["request"] = req

    updated_run: dict[str, Any] | None = None

    def persist_retry(
        staged: Sequence[SubmittedJob],
        transaction: sqlite3.Connection,
    ) -> None:
        nonlocal updated_run
        new_job_id = staged[0].job_id
        item["job_id"] = new_job_id
        item["job_history"] = [*item.get("job_history", []), new_job_id]
        item.pop("cancelled", None)
        items[item_index] = item
        updated_run = runs.update(
            {**run, "items": items},
            connection=transaction,
        )

    submitted_jobs.submit_many(
        [req],
        base_config,
        identity_resolver=identity_resolver,
        before_commit=persist_retry,
    )
    if updated_run is None:
        raise RuntimeError("workflow run retry was not persisted")
    return updated_run


def cancel_workflow_run_queued_jobs(
    run_id: str,
    *,
    runs: WorkflowRunStore,
    submitted_jobs: SubmittedJobQueue,
) -> tuple[dict[str, Any], list[str]]:
    """Cancel every queued (not yet running) job belonging to ``run_id``."""
    run = runs.get(run_id)
    cancelled: list[str] = []
    items = [dict(item) for item in (run.get("items") or ())]
    changed = False
    for item in items:
        job_id = item.get("job_id")
        if not isinstance(job_id, str):
            continue
        try:
            job = submitted_jobs.get(job_id)
        except JobNotFoundError:
            continue
        if job.state != "queued":
            continue
        try:
            submitted_jobs.cancel(job_id)
            cancelled.append(job_id)
            item["cancelled"] = True
            changed = True
        except (JobNotFoundError, JobNotCancellableError, InvalidJobRequest):
            continue
    if changed:
        run = runs.update({**run, "items": items})
    return run, cancelled
