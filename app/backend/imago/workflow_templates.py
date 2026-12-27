"""Declarative photo-editing workflow templates and tracked batch runs.

Templates stay strictly model-agnostic: each template declares the
``required_reference_mode`` it needs, and eligible models, backend toggles, and
prompt reference citation syntax are resolved solely from registered
``BackendDescriptor`` declarations.
"""

from __future__ import annotations

import functools
import io
import json
import os
import re
import shutil
import threading
import uuid
from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from PIL import Image, ImageOps, UnidentifiedImageError

from .backends.base import BACKEND_TOGGLES
from .backends.registry import descriptor_for, registered_descriptors
from .image_output import OUTPUT_FORMATS
from .limits import MAX_PROMPT_LENGTH
from . import restoration
from .profiles import enhancement_preset_names
from .fields import bool_field, int_field, text_field, utc_now
from .validation import reference_mode_available
from .state import read_json_store, write_json_store

if TYPE_CHECKING:
    from .workflow_config import WorkflowConfig

TEMPLATE_STORE_VERSION = 2

MAX_CUSTOM_TEMPLATES = 100
MAX_TEMPLATE_ID = 64
MAX_TEMPLATE_NAME = 80
MAX_TEMPLATE_DESCRIPTION = 300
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
_PREVIEW_FILENAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}\.(?:webp|png|jpe?g)$")
_ASPECT_RATIO_PATTERN = re.compile(r"^[1-9][0-9]{0,2}:[1-9][0-9]{0,2}$")
_PREVIEW_KINDS = frozenset({"before_after", "multi_shot", "single"})
_PREVIEW_CONTENT_TYPES = {
    ".webp": "image/webp",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}
MAX_PREVIEW_FRAMES = 8
MAX_CUSTOM_PREVIEW_SIDE = 480
_CUSTOM_PREVIEW_WEBP_QUALITY = 84
_WORKFLOW_CATALOG_DIR = Path(__file__).resolve().parent / "workflow_catalog"
_WORKFLOW_PREVIEW_DIR = _WORKFLOW_CATALOG_DIR / "previews"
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


_text = functools.partial(text_field, error=InvalidWorkflowTemplateRequest)


_bool = functools.partial(bool_field, error=InvalidWorkflowTemplateRequest)
_positive_int = functools.partial(int_field, error=InvalidWorkflowTemplateRequest)

#: Integer settings a template defaults and a run sets: (key, minimum, maximum).
SETTING_BOUNDS = (
    ("width", MIN_OUTPUT_SIDE, MAX_OUTPUT_SIDE),
    ("height", MIN_OUTPUT_SIDE, MAX_OUTPUT_SIDE),
    ("steps", 1, 100),
    ("reference_resolution", 0, 4096),
)


def bounded_settings(get: Callable[[str], Any], prefix: str, error: type[ValueError]) -> dict[str, int]:
    """The :data:`SETTING_BOUNDS` integers ``get`` returns (None when unset),
    named ``<prefix>.<key>`` in errors."""
    settings: dict[str, int] = {}
    for key, minimum, maximum in SETTING_BOUNDS:
        if (value := get(key)) is not None:
            settings[key] = int_field(value, f"{prefix}.{key}", minimum=minimum, maximum=maximum, error=error)
    return settings


def output_format_setting(value: Any, label: str, error: type[ValueError]) -> str:
    fmt = text_field(value, label, 16, error=error).lower()
    if fmt not in OUTPUT_FORMATS:
        raise error(f"{label} must be one of: {', '.join(OUTPUT_FORMATS)}")
    return fmt


def seed_strategy_setting(value: Any, label: str, error: type[ValueError]) -> str:
    strategy = text_field(value, label, 24, error=error)
    if strategy not in SEED_STRATEGIES:
        raise error(f"{label} must be one of: {', '.join(sorted(SEED_STRATEGIES))}")
    return strategy


def finishing_settings(get: Callable[[str], Any], prefix: str, error: type[ValueError]) -> dict[str, Any]:
    """Restoration, tonal balance and SeedVR2 as ``get`` returns them (None
    when unset), named ``<prefix>.<key>`` in errors."""
    settings: dict[str, Any] = {}
    if (mode := get("restoration_mode")) is not None:
        mode = text_field(mode, f"{prefix}.restoration_mode", 32, error=error)
        try:
            restoration.validate_mode(mode)
        except ValueError as exc:
            raise error(str(exc)) from exc
        settings["restoration_mode"] = mode
    if (strength := get("restoration_strength")) is not None:
        try:
            restoration.validate_strength(strength)
        except ValueError as exc:
            raise error(str(exc)) from exc
        settings["restoration_strength"] = float(strength)
    for key in ("tonal_balance", "seedvr2", "draft"):
        if (value := get(key)) is not None:
            settings[key] = bool_field(value, f"{prefix}.{key}", error=error)
    if (preset := get("enhancement_preset")) is not None and preset != "":
        preset_name = text_field(preset, f"{prefix}.enhancement_preset", 64, error=error)
        valid_presets = enhancement_preset_names()
        if preset_name not in valid_presets:
            raise error(
                f"{prefix}.enhancement_preset must be one of: {', '.join(valid_presets)}"
            )
        settings["enhancement_preset"] = preset_name
    return settings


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
class TemplatePreviewFrame:
    file: str
    label: str = ""
    i18n: Mapping[str, Mapping[str, str]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.i18n is None:
            object.__setattr__(self, "i18n", {})

    def as_json(self, template_id: str) -> dict[str, Any]:
        serialized_i18n = _serialize_i18n(self.i18n)
        return {
            "file": self.file,
            "url": f"/v1/workflow-templates/{template_id}/previews/{self.file}",
            **({"label": self.label} if self.label else {}),
            **({"i18n": serialized_i18n} if serialized_i18n else {}),
        }


@dataclass(frozen=True)
class TemplatePreview:
    kind: str
    aspect_ratio: str = "4:5"
    before: TemplatePreviewFrame | None = None
    after: TemplatePreviewFrame | None = None
    input: TemplatePreviewFrame | None = None
    frames: tuple[TemplatePreviewFrame, ...] = ()
    transparent: bool = False

    def as_json(self, template_id: str) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "aspect_ratio": self.aspect_ratio,
            **({"before": self.before.as_json(template_id)} if self.before is not None else {}),
            **({"after": self.after.as_json(template_id)} if self.after is not None else {}),
            **({"input": self.input.as_json(template_id)} if self.input is not None else {}),
            **({"frames": [frame.as_json(template_id) for frame in self.frames]} if self.frames else {}),
            **({"transparent": True} if self.transparent else {}),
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
    preview: TemplatePreview | None = None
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
            **(
                {"preview": self.preview.as_json(self.template_id)}
                if self.preview is not None
                else {}
            ),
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
            mode = descriptor_for(meta["id"]).reference_mode(required_mode)
            if mode is None or not reference_mode_available(base_config, model, mode):
                continue
        eligible.append(model)
    return eligible


def _mode_is_vision_conditioned(
    model_meta: Mapping[str, Any] | None,
    mode_id: str | None,
) -> bool:
    if not model_meta or not mode_id:
        return False
    for mode in model_meta.get("reference_modes") or ():
        if isinstance(mode, Mapping) and mode.get("id") == mode_id:
            return bool(mode.get("vision_conditioned"))
    return False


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
    # pixel-preserving blending or typography prompt expansion), prefer eligible
    # models that declare them.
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
    elif template.required_reference_mode:
        # Otherwise, for reference-guided templates, prefer vision-conditioned
        # backends (multimodal reference encoding alongside latent tokens).
        vision_matching = [
            model
            for model in eligible
            if _mode_is_vision_conditioned(
                model_backends.get(model),
                template.required_reference_mode,
            )
        ]
        if vision_matching:
            pool = vision_matching

    if default_model and default_model in pool:
        return default_model
    return pool[0]


def resolve_template_preview_path(
    template_id: str,
    filename: str,
    *,
    preview_root: Path = _WORKFLOW_PREVIEW_DIR,
    custom_preview_root: Path | None = None,
) -> tuple[Path, str]:
    """Validate and resolve a packaged built-in or user custom template preview asset."""
    if not _TEMPLATE_ID_PATTERN.fullmatch(template_id):
        raise WorkflowTemplateNotFoundError(f"unknown template preview: {template_id}")
    if not _PREVIEW_FILENAME_PATTERN.fullmatch(filename):
        raise WorkflowTemplateNotFoundError(f"invalid preview filename: {filename}")
    roots: list[Path] = []
    if custom_preview_root is not None:
        roots.append(custom_preview_root.resolve())
    roots.append(preview_root.resolve())
    for root in roots:
        candidate = (root / template_id / filename).resolve()
        if candidate.is_relative_to(root) and candidate.is_file():
            content_type = _PREVIEW_CONTENT_TYPES.get(
                candidate.suffix.lower(), "application/octet-stream"
            )
            return candidate, content_type
    raise WorkflowTemplateNotFoundError(
        f"template preview not found: {template_id}/{filename}"
    )


def _infer_preview_aspect_ratio(width: int, height: int) -> str:
    if width <= 0 or height <= 0:
        return "4:5"
    ratio = width / height
    presets = (
        ("16:9", 16 / 9),
        ("4:3", 4 / 3),
        ("1:1", 1.0),
        ("4:5", 4 / 5),
        ("3:4", 3 / 4),
        ("9:16", 9 / 16),
    )
    return min(presets, key=lambda item: abs(item[1] - ratio))[0]


def _encode_preview_webp(source: Path | bytes, dest_path: Path) -> tuple[int, int, bool]:
    """Resize ``source`` (a file, or a stored image's bytes) to <=
    ``MAX_CUSTOM_PREVIEW_SIDE`` and write WebP."""
    try:
        with Image.open(io.BytesIO(source) if isinstance(source, bytes) else source) as opened:
            img = ImageOps.exif_transpose(opened)
            has_alpha = img.mode in {"RGBA", "LA"} or (
                img.mode == "P" and "transparency" in img.info
            )
            converted = img.convert("RGBA" if has_alpha else "RGB")
            transparent = False
            if has_alpha:
                alpha_extrema = converted.getchannel("A").getextrema()
                transparent = bool(alpha_extrema and alpha_extrema[0] < 250)
                if not transparent:
                    converted = converted.convert("RGB")
            width, height = converted.size
            longest = max(width, height)
            if longest > MAX_CUSTOM_PREVIEW_SIDE:
                scale = MAX_CUSTOM_PREVIEW_SIDE / float(longest)
                new_size = (
                    max(1, int(round(width * scale))),
                    max(1, int(round(height * scale))),
                )
                converted = converted.resize(new_size, Image.Resampling.LANCZOS)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = dest_path.with_suffix(".webp.tmp")
            converted.save(
                tmp_path,
                format="WEBP",
                quality=_CUSTOM_PREVIEW_WEBP_QUALITY,
                method=6,
            )
            tmp_path.replace(dest_path)
            return converted.size[0], converted.size[1], transparent
    except (OSError, UnidentifiedImageError) as exc:
        raise InvalidWorkflowTemplateRequest(
            f"preview source image could not be encoded: {exc}"
        ) from exc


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


def parse_shot(raw: object, index: int) -> TemplateShot:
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
        "draft",
        "enhancement_preset",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise InvalidWorkflowTemplateRequest(
            f"unknown template defaults field: {sorted(unknown)[0]}"
        )
    error = InvalidWorkflowTemplateRequest
    normalized: dict[str, Any] = bounded_settings(raw.get, "defaults", error)
    if raw.get("model") is not None and raw.get("model") != "":
        normalized["model"] = _text(raw["model"], "defaults.model", 256)
    if raw.get("use_source_size") is not None:
        normalized["use_source_size"] = _bool(raw["use_source_size"], "defaults.use_source_size")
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
        normalized["output_format"] = output_format_setting(raw["output_format"], "defaults.output_format", error)
    if raw.get("seed_strategy") is not None:
        normalized["seed_strategy"] = seed_strategy_setting(raw["seed_strategy"], "defaults.seed_strategy", error)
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
    normalized.update(finishing_settings(raw.get, "defaults", error))
    return normalized


def _declares_default_prompt(mode_id: str | None) -> bool:
    """Whether a registered model's reference mode ``mode_id`` brings its own prompt."""
    return any(
        mode.id == mode_id and mode.default_prompt
        for descriptor in registered_descriptors()
        for mode in descriptor.reference_modes
    )


def _parse_preview_frame(raw: object, field: str) -> TemplatePreviewFrame:
    if not isinstance(raw, Mapping):
        raise InvalidWorkflowTemplateRequest(f"{field} must be an object")
    filename = _text(raw.get("file"), f"{field}.file", 80)
    if not _PREVIEW_FILENAME_PATTERN.fullmatch(filename):
        raise InvalidWorkflowTemplateRequest(
            f"{field}.file must be a lowercase webp, png, or jpeg filename"
        )
    label = _text(raw.get("label", ""), f"{field}.label", MAX_SLOT_LABEL, allow_empty=True)
    i18n = _parse_i18n(raw.get("i18n"), f"{field}.i18n", {"label": MAX_SLOT_LABEL})
    return TemplatePreviewFrame(file=filename, label=label, i18n=i18n)


def _parse_preview(raw: object) -> TemplatePreview | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise InvalidWorkflowTemplateRequest("preview must be an object")
    allowed = {"kind", "aspect_ratio", "before", "after", "input", "frames", "transparent"}
    unknown = set(raw) - allowed
    if unknown:
        raise InvalidWorkflowTemplateRequest(
            f"unknown preview field: {sorted(unknown)[0]}"
        )
    kind = _text(raw.get("kind"), "preview.kind", 24)
    if kind not in _PREVIEW_KINDS:
        raise InvalidWorkflowTemplateRequest(
            f"preview.kind must be one of: {', '.join(sorted(_PREVIEW_KINDS))}"
        )
    aspect_ratio = _text(raw.get("aspect_ratio", "4:5"), "preview.aspect_ratio", 16)
    if not _ASPECT_RATIO_PATTERN.fullmatch(aspect_ratio):
        raise InvalidWorkflowTemplateRequest(
            "preview.aspect_ratio must have the form W:H (for example 4:5 or 1:1)"
        )
    before = (
        _parse_preview_frame(raw["before"], "preview.before")
        if raw.get("before") is not None
        else None
    )
    after = (
        _parse_preview_frame(raw["after"], "preview.after")
        if raw.get("after") is not None
        else None
    )
    input_frame = (
        _parse_preview_frame(raw["input"], "preview.input")
        if raw.get("input") is not None
        else None
    )
    raw_frames = raw.get("frames", [])
    if raw_frames is None:
        raw_frames = []
    if not isinstance(raw_frames, list):
        raise InvalidWorkflowTemplateRequest("preview.frames must be a list")
    if len(raw_frames) > MAX_PREVIEW_FRAMES:
        raise InvalidWorkflowTemplateRequest(
            f"preview.frames may contain at most {MAX_PREVIEW_FRAMES} frames"
        )
    frames = tuple(
        _parse_preview_frame(item, f"preview.frames[{idx}]")
        for idx, item in enumerate(raw_frames)
    )
    transparent = _bool(raw.get("transparent"), "preview.transparent", default=False)
    if kind == "before_after" and (before is None or after is None):
        raise InvalidWorkflowTemplateRequest(
            "before_after previews require both 'before' and 'after' frames"
        )
    if kind == "multi_shot" and len(frames) < 2:
        raise InvalidWorkflowTemplateRequest(
            "multi_shot previews require at least 2 frames"
        )
    if kind == "single" and after is None and not frames:
        raise InvalidWorkflowTemplateRequest(
            "single previews require 'after' or at least one frame"
        )
    return TemplatePreview(
        kind=kind,
        aspect_ratio=aspect_ratio,
        before=before,
        after=after,
        input=input_frame,
        frames=frames,
        transparent=transparent,
    )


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
    shots = tuple(parse_shot(item, idx) for idx, item in enumerate(raw_shots))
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
        and not _declares_default_prompt(required_reference_mode)
    ):
        raise InvalidWorkflowTemplateRequest(
            "per_image templates require a default_prompt unless using a mode with a built-in default prompt"
        )

    defaults = _parse_defaults(payload.get("defaults"))
    produces = _parse_tags(payload.get("produces"), "produces")
    accepts = _parse_tags(payload.get("accepts"), "accepts")
    preview = _parse_preview(payload.get("preview"))
    i18n = _parse_i18n(
        payload.get("i18n"),
        "i18n",
        {"name": MAX_TEMPLATE_NAME, "description": MAX_TEMPLATE_DESCRIPTION},
    )

    now = utc_now()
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
        preview=preview,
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


def _preview_files(preview: TemplatePreview | None) -> set[str]:
    """The files ``preview`` shows."""
    if preview is None:
        return set()
    frames = (preview.before, preview.after, preview.input, *preview.frames)
    return {frame.file for frame in frames if frame is not None}


class WorkflowTemplateStore:
    """Thread-safe JSON persistence for user-defined workflow templates."""

    #: The store's file in the state directory.
    FILENAME = "workflow-templates.json"
    #: The templates' preview images: ``<template id>/<file>``.
    PREVIEW_DIRECTORY = "workflow-template-previews"

    def __init__(self, state_dir: str | os.PathLike):
        resolved_state = Path(state_dir).expanduser().resolve()
        self.path = resolved_state / self.FILENAME
        self.preview_root = resolved_state / self.PREVIEW_DIRECTORY
        self._lock = threading.Lock()
        self._custom: dict[str, WorkflowTemplate] = {}
        # The file tokens of previews being encoded, by template, which a
        # concurrent preview change must not delete.
        self._encoding: dict[str, set[str]] = {}
        self._load()

    def _load(self) -> None:
        payload = read_json_store(
            self.path, "workflow template store", version=("version", TEMPLATE_STORE_VERSION),
        )
        if payload is None:
            return
        if not isinstance(payload.get("templates"), list):
            raise OSError(f"invalid workflow template store {self.path}")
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
                tpl = replace(tpl, updated_at=entry["updated_at"])
            loaded[tpl.template_id] = tpl
        self._custom = loaded

    def _commit_locked(self, custom: dict[str, WorkflowTemplate]) -> None:
        """Write ``custom`` as the stored templates, then adopt it, so a
        failed write leaves memory as it is on disk."""
        write_json_store(self.path, {
            "version": TEMPLATE_STORE_VERSION,
            "updated_at": utc_now(),
            "templates": [tpl.as_json() for tpl in custom.values()],
        })
        self._custom = custom

    def _prune_previews_locked(self, template_id: str) -> None:
        """Delete ``template_id``'s preview files except those its stored
        preview references and those a preview still being encoded writes;
        the folder goes once empty."""
        target = self.preview_root / template_id
        if not target.is_dir():
            return
        template = self._custom.get(template_id)
        keep = _preview_files(template.preview) if template is not None else set()
        encoding = tuple(f"p-{token}-" for token in self._encoding.get(template_id, ()))
        for path in target.iterdir():
            if path.name in keep or path.name.startswith(encoding):
                continue
            try:
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                else:
                    path.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            target.rmdir()
        except OSError:
            pass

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
            self._commit_locked({**self._custom, tpl.template_id: tpl})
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
            if (
                isinstance(payload, Mapping)
                and "preview" not in payload
                and existing.preview is not None
            ):
                updated = replace(updated, preview=existing.preview)
            self._commit_locked({**self._custom, template_id: updated})
        return updated

    def set_preview(
        self,
        template_id: str,
        *,
        kind: str,
        before_path: Path | bytes | None = None,
        after_path: Path | bytes | None = None,
        input_path: Path | bytes | None = None,
        frame_sources: Sequence[tuple[Path | bytes, str]] = (),
        aspect_ratio: str | None = None,
    ) -> WorkflowTemplate:
        """Encode WebP thumbnails and attach a visual preview to a custom template."""
        if template_id in BUILTIN_TEMPLATES_BY_ID:
            raise ProtectedWorkflowTemplateError(
                "built-in workflow template previews cannot be overwritten"
            )
        if kind not in _PREVIEW_KINDS:
            raise InvalidWorkflowTemplateRequest(
                f"preview kind must be one of: {', '.join(sorted(_PREVIEW_KINDS))}"
            )
        if aspect_ratio is not None and not _ASPECT_RATIO_PATTERN.fullmatch(aspect_ratio):
            raise InvalidWorkflowTemplateRequest(
                "aspect_ratio must have the form W:H (for example 4:5 or 1:1)"
            )

        token = uuid.uuid4().hex[:8]
        with self._lock:
            if template_id not in self._custom:
                raise WorkflowTemplateNotFoundError(f"workflow template not found: {template_id}")
            self._encoding.setdefault(template_id, set()).add(token)

        target_dir = self.preview_root / template_id
        primary_dims: tuple[int, int] | None = None
        any_transparent = False

        def _write(src: Path | bytes, suffix: str) -> str:
            nonlocal primary_dims, any_transparent
            filename = f"p-{token}-{suffix}.webp"
            w, h, trans = _encode_preview_webp(src, target_dir / filename)
            if primary_dims is None:
                primary_dims = (w, h)
            any_transparent = any_transparent or trans
            return filename

        try:
            before_frame: TemplatePreviewFrame | None = None
            after_frame: TemplatePreviewFrame | None = None
            input_frame: TemplatePreviewFrame | None = None
            frames: list[TemplatePreviewFrame] = []

            if kind == "before_after":
                if before_path is None or after_path is None:
                    raise InvalidWorkflowTemplateRequest(
                        "before_after preview requires both before and after images"
                    )
                after_file = _write(after_path, "after")
                before_file = _write(before_path, "before")
                before_frame = TemplatePreviewFrame(file=before_file)
                after_frame = TemplatePreviewFrame(file=after_file)
            elif kind == "multi_shot":
                if len(frame_sources) < 2 or len(frame_sources) > MAX_PREVIEW_FRAMES:
                    raise InvalidWorkflowTemplateRequest(
                        f"multi_shot preview requires between 2 and {MAX_PREVIEW_FRAMES} images"
                    )
                for idx, (src, label) in enumerate(frame_sources, start=1):
                    fname = _write(src, f"shot-{idx}")
                    frames.append(
                        TemplatePreviewFrame(
                            file=fname,
                            label=label[:MAX_SLOT_LABEL].strip(),
                        )
                    )
                if input_path is not None:
                    input_frame = TemplatePreviewFrame(file=_write(input_path, "input"))
            else:
                src = after_path or (frame_sources[0][0] if frame_sources else None)
                if src is None:
                    raise InvalidWorkflowTemplateRequest(
                        "single preview requires an output image"
                    )
                after_frame = TemplatePreviewFrame(file=_write(src, "after"))

            resolved_aspect = aspect_ratio or (
                _infer_preview_aspect_ratio(*primary_dims) if primary_dims else "4:5"
            )
            preview = TemplatePreview(
                kind=kind,
                aspect_ratio=resolved_aspect,
                before=before_frame,
                after=after_frame,
                input=input_frame,
                frames=tuple(frames),
                transparent=any_transparent,
            )

            with self._lock:
                latest = self._custom.get(template_id)
                if latest is None:
                    raise WorkflowTemplateNotFoundError(
                        f"workflow template not found: {template_id}"
                    )
                updated = replace(latest, preview=preview, updated_at=utc_now())
                self._commit_locked({**self._custom, template_id: updated})
        finally:
            # Whatever the stored preview does not reference goes: this
            # call's files when it failed, the superseded ones when it did not.
            with self._lock:
                tokens = self._encoding[template_id]
                tokens.discard(token)
                if not tokens:
                    del self._encoding[template_id]
                self._prune_previews_locked(template_id)
        return updated

    def clear_preview(self, template_id: str) -> WorkflowTemplate:
        """Remove a custom template's saved visual preview."""
        if template_id in BUILTIN_TEMPLATES_BY_ID:
            raise ProtectedWorkflowTemplateError(
                "built-in workflow template previews cannot be deleted"
            )
        with self._lock:
            existing = self._custom.get(template_id)
            if existing is None:
                raise WorkflowTemplateNotFoundError(f"workflow template not found: {template_id}")
            updated = replace(existing, preview=None, updated_at=utc_now())
            self._commit_locked({**self._custom, template_id: updated})
            self._prune_previews_locked(template_id)
        return updated

    def delete(self, template_id: str) -> None:
        if template_id in BUILTIN_TEMPLATES_BY_ID:
            raise ProtectedWorkflowTemplateError(
                "built-in workflow templates cannot be deleted"
            )
        with self._lock:
            if template_id not in self._custom:
                raise WorkflowTemplateNotFoundError(f"workflow template not found: {template_id}")
            self._commit_locked({key: tpl for key, tpl in self._custom.items() if key != template_id})
            self._prune_previews_locked(template_id)


