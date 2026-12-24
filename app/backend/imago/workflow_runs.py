"""Workflow runs: a template and its uploads compiled into submitted jobs,
the runs stored beside them, their summaries and item retries."""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import re
import secrets
import sqlite3
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from .backends.base import BACKEND_TOGGLES, BackendDescriptor, ReferenceMode
from .backends.registry import UnknownBackend, descriptor_for
from .bundles import BundleError, backend_for_model
from .image_output import ALPHA_OUTPUT_FORMAT
from .jobs import JobNotCancellableError, JobNotFoundError, SubmittedJob, SubmittedJobQueue
from .job_requests import InvalidJobRequest
from .limits import ID_PATTERN, MAX_PROMPT_LENGTH, MAX_SEED as MAX_JOB_SEED
from .loaders import available_generation_models
from .output_paths import WORKFLOW_OUTPUT_DIRECTORY
from .fields import bool_field, int_field, text_field, utc_now
from .run_store import RunStore
from .workflow_templates import (
    InvalidWorkflowRunRequest,
    InvalidWorkflowTemplateRequest,
    MAX_SHOTS,
    MAX_TEMPLATE_ID,
    MAX_VARIABLE_VALUE,
    WorkflowRunNotFoundError,
    WorkflowTemplate,
    WorkflowTemplateStore,
    bounded_settings,
    eligible_models_for_template,
    finishing_settings,
    output_format_setting,
    parse_prompt_file_lines,
    parse_shot,
    recommend_model_for_template,
    seed_strategy_setting,
)

if TYPE_CHECKING:
    from .workflow_config import WorkflowConfig


_text = functools.partial(text_field, error=InvalidWorkflowRunRequest)
_bool = functools.partial(bool_field, error=InvalidWorkflowRunRequest)
_positive_int = functools.partial(int_field, error=InvalidWorkflowRunRequest)

WORKFLOW_RUN_STORE_VERSION = 2

MAX_WORKFLOW_RUNS = 200

MAX_RUN_NAME = 80

_REFERENCE_ID_PATTERN = re.compile(ID_PATTERN)
_CONDITIONAL_BLOCK_RE = re.compile(
    r"\{\{#([a-z][a-z0-9_]{0,31})\}\}(.*?)\{\{/\1\}\}",
    re.DOTALL,
)
_PLACEHOLDER_RE = re.compile(r"\{\{([a-z][a-z0-9_]{0,31})\}\}")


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
    ref_id = _text(value, field, 64)
    if not _REFERENCE_ID_PATTERN.fullmatch(ref_id):
        raise InvalidWorkflowRunRequest(f"{field} is not a valid reference ID")
    return ref_id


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
        except (BundleError, UnknownBackend, FileNotFoundError):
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
        chosen = _text(requested_model, "model", 256)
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
    # Random, but drawn from the base seed: submitting a preview's base seed
    # renders the item seeds that preview showed.
    digest = hashlib.blake2b(f"{base_seed}:{item_index}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") % (MAX_JOB_SEED + 1)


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

    def given(key: str, fallback: Any = None) -> Any:
        """The run's ``key``, else the template's default, else ``fallback``."""
        return raw_settings.get(key, defaults.get(key, fallback))

    use_source_size = _bool(given("use_source_size", False), "settings.use_source_size")
    if ref_mode is None or not ref_mode.source_canvas:
        use_source_size = False
    error = InvalidWorkflowRunRequest
    settings: dict[str, Any] = {"use_source_size": use_source_size, **bounded_settings(given, "settings", error)}

    if ref_mode is not None and ref_mode.variants:
        variant = _text(given("reference_variant", ref_mode.variants[0]), "settings.reference_variant", 32)
        if variant not in ref_mode.variants:
            raise InvalidWorkflowRunRequest(
                f"settings.reference_variant must be one of: {', '.join(ref_mode.variants)}"
            )
        settings["reference_variant"] = variant

    if ref_mode is not None and ref_mode.strength is not None:
        if (strength_raw := given("reference_strength")) is not None:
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

    settings["seed_strategy"] = seed_strategy_setting(given("seed_strategy", "incremental"), "settings.seed_strategy", error)

    raw_seed = raw_settings.get("seed")
    if raw_seed is not None:
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int) or not 0 <= raw_seed <= MAX_JOB_SEED:
            raise InvalidWorkflowRunRequest(
                f"settings.seed must be an integer between 0 and {MAX_JOB_SEED}"
            )
        settings["seed"] = raw_seed
    else:
        settings["seed"] = secrets.randbelow(MAX_JOB_SEED + 1)

    output_format_raw = given("output_format")
    if ref_mode is not None and ref_mode.alpha_output:
        settings["output_format"] = ALPHA_OUTPUT_FORMAT
    elif output_format_raw is not None:
        settings["output_format"] = output_format_setting(output_format_raw, "settings.output_format", error)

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
                    val, f"settings.toggles.{name}"
                )
    settings["toggles"] = merged_toggles

    settings.update(finishing_settings(given, "settings", error))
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
    is_draft = bool(settings.get("draft", False))
    if ref_mode is not None and ref_mode.alpha_output:
        is_draft = False
    if is_draft:
        request["draft"] = True
    elif settings.get("enhancement_preset"):
        request["enhancement"] = {"preset": settings["enhancement_preset"]}
    elif settings.get("seedvr2") is not None:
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


@dataclass(frozen=True)
class _ItemSpec:
    """One job a run renders, before its seed and request are fixed."""

    shot_id: str
    label: str
    template_prompt: str
    #: The prompt the job is submitted with; empty when the reference mode's
    #: default prompt applies.
    prompt: str
    #: The prompt the run records for the item.
    shown_prompt: str
    role_images: Mapping[str, Sequence[str]]
    #: Per-item size overrides for ``_compile_job_request``.
    overrides: Mapping[str, Any] = field(default_factory=dict)
    #: Extra fields the run records for the item.
    extra: Mapping[str, Any] = field(default_factory=dict)


def _fanout_items(
    template: WorkflowTemplate,
    payload: Mapping[str, Any],
    slot_bindings: dict[str, list[str]],
    variable_values: dict[str, str],
    ref_mode: ReferenceMode | None,
) -> list[_ItemSpec]:
    """One item per enabled shot (the run's shot list when it gives one)."""
    raw_shots = payload.get("shots")
    if raw_shots is None:
        shots = [shot for shot in template.shots if shot.enabled]
    else:
        if not isinstance(raw_shots, list) or not raw_shots:
            raise InvalidWorkflowRunRequest("shots override must be a non-empty list")
        if len(raw_shots) > MAX_SHOTS:
            raise InvalidWorkflowRunRequest(f"at most {MAX_SHOTS} shots are allowed per run")
        shots = []
        for idx, item in enumerate(raw_shots):
            try:
                parsed_shot = parse_shot(item, idx)
            except InvalidWorkflowTemplateRequest as exc:
                raise InvalidWorkflowRunRequest(str(exc)) from exc
            if parsed_shot.enabled:
                shots.append(parsed_shot)
    if not shots:
        raise InvalidWorkflowRunRequest("select at least one enabled shot to run")
    role_images, slot_tokens = _build_role_images_and_tokens(template, slot_bindings, ref_mode)
    bound_tokens = _merge_prompt_tokens(slot_tokens, variable_values)
    items = []
    for shot in shots:
        compiled_prompt = _render_prompt_template(shot.prompt, bound_tokens)
        if not compiled_prompt and not (ref_mode and ref_mode.default_prompt):
            raise InvalidWorkflowRunRequest(f"shot {shot.label!r} produced an empty prompt")
        items.append(_ItemSpec(
            shot.shot_id, shot.label, shot.prompt, compiled_prompt,
            compiled_prompt or (ref_mode.default_prompt if ref_mode else ""), role_images,
            overrides={
                "width_override": shot.width,
                "height_override": shot.height,
                "use_source_size_override": shot.use_source_size,
            },
        ))
    return items


def _per_image_items(
    template: WorkflowTemplate,
    payload: Mapping[str, Any],
    slot_bindings: dict[str, list[str]],
    variable_values: dict[str, str],
    ref_mode: ReferenceMode | None,
) -> list[_ItemSpec]:
    """One item per photo bound to the template's multi-image slot."""
    batch_slot = next(slot for slot in template.slots if slot.multiple)
    batch_ids = slot_bindings.get(batch_slot.key, [])
    if not batch_ids:
        raise InvalidWorkflowRunRequest(
            f"upload at least one photo for {batch_slot.label!r}"
        )
    raw_prompt = payload.get("prompt")
    prompt_template = (
        _text(raw_prompt, "prompt", MAX_PROMPT_LENGTH, allow_empty=True)
        if raw_prompt is not None
        else template.default_prompt
    )
    items = []
    for item_index, ref_id in enumerate(batch_ids):
        role_images, slot_tokens = _build_role_images_and_tokens(
            template, {**slot_bindings, batch_slot.key: [ref_id]}, ref_mode,
        )
        compiled_prompt = _render_prompt_template(prompt_template, _merge_prompt_tokens(slot_tokens, variable_values))
        effective_prompt = compiled_prompt or (ref_mode.default_prompt if ref_mode else "")
        if not effective_prompt:
            raise InvalidWorkflowRunRequest("prompt must not be empty")
        items.append(_ItemSpec(
            f"image-{item_index + 1:03d}", f"Photo {item_index + 1}", prompt_template, compiled_prompt,
            effective_prompt, role_images, extra={"source_reference_id": ref_id},
        ))
    return items


def _prompt_file_items(
    template: WorkflowTemplate,
    payload: Mapping[str, Any],
    slot_bindings: dict[str, list[str]],
    variable_values: dict[str, str],
    ref_mode: ReferenceMode | None,
) -> list[_ItemSpec]:
    """One item per prompt line (``#`` comments and blank lines skipped)."""
    raw_lines = payload.get("prompts")
    if raw_lines is not None:
        if not isinstance(raw_lines, list) or any(not isinstance(item, str) for item in raw_lines):
            raise InvalidWorkflowRunRequest("prompts must be a list of strings")
        lines = parse_prompt_file_lines("\n".join(raw_lines))
    else:
        lines = parse_prompt_file_lines(payload.get("prompt_text", ""))
    if not lines:
        raise InvalidWorkflowRunRequest(
            "provide at least one non-empty prompt line (comments starting with # are ignored)"
        )
    role_images, slot_tokens = _build_role_images_and_tokens(template, slot_bindings, ref_mode)
    bound_tokens = _merge_prompt_tokens(slot_tokens, variable_values)
    items = []
    for item_index, line in enumerate(lines):
        compiled_prompt = _render_prompt_template(line, bound_tokens)
        if not compiled_prompt:
            raise InvalidWorkflowRunRequest(f"prompt line {item_index + 1} expanded to empty text")
        items.append(_ItemSpec(
            f"line-{item_index + 1:03d}", f"Prompt {item_index + 1}", line, compiled_prompt, compiled_prompt,
            role_images,
        ))
    return items


#: How each execution mode turns a run request into items.
_ITEM_SOURCES: dict[str, Callable[..., list[_ItemSpec]]] = {
    "fanout": _fanout_items,
    "per_image": _per_image_items,
    "prompt_file": _prompt_file_items,
}


def parse_reference_export(payload: object) -> tuple[str, list[int] | None]:
    """The reference kind a run's outputs are exported as (``source`` or
    ``identity``) and the chosen item indices, deduplicated in order; None
    chooses every item."""
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        raise InvalidWorkflowRunRequest("export payload must be a JSON object")
    kind = payload.get("kind", "source")
    if kind not in {"source", "identity"}:
        raise InvalidWorkflowRunRequest("kind must be 'source' or 'identity'")
    raw_indices = payload.get("item_indices")
    if raw_indices is None:
        return kind, None
    if not isinstance(raw_indices, list) or not raw_indices:
        raise InvalidWorkflowRunRequest("item_indices must be a non-empty list of integers")
    if any(isinstance(entry, bool) or not isinstance(entry, int) or entry < 0 for entry in raw_indices):
        raise InvalidWorkflowRunRequest("item_indices must contain non-negative integers")
    return kind, list(dict.fromkeys(raw_indices))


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

    template_id = _text(payload.get("template_id"), "template_id", MAX_TEMPLATE_ID)
    template = templates.get(template_id)

    name_raw = payload.get("name")
    run_name = (
        _text(name_raw, "name", MAX_RUN_NAME)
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

    item_specs = _ITEM_SOURCES[template.execution_mode](template, payload, slot_bindings, variable_values, ref_mode)
    compiled_items: list[dict[str, Any]] = []
    job_requests: list[dict[str, Any]] = []
    for item_index, spec in enumerate(item_specs):
        seed = _resolve_item_seed(seed_strategy, base_seed, item_index)
        req = _compile_job_request(
            prompt=spec.prompt,
            model=model,
            ref_mode=ref_mode,
            role_images=spec.role_images,
            settings=settings,
            seed=seed,
            output_subdir=output_subdir,
            **spec.overrides,
        )
        compiled_items.append(
            {
                "index": item_index,
                "shot_id": spec.shot_id,
                "label": spec.label,
                **spec.extra,
                "prompt": spec.shown_prompt,
                "template_prompt": spec.template_prompt,
                "seed": seed,
                "references": {role: list(ids) for role, ids in spec.role_images.items()},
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
        "created_at": utc_now(),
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
                "job_history": [*item["job_history"], job_id],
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
            promoted_jobs = []
            for p_id in item.get("promote_job_ids") or ():
                pjob = jobs_by_id.get(p_id) if isinstance(p_id, str) else None
                if pjob is None:
                    continue
                p_outputs = []
                for p_path in pjob.result_paths:
                    p_record = image_lookup(p_path) if image_lookup is not None else None
                    p_outputs.append(
                        {
                            "path": p_path,
                            **({"image": p_record} if p_record is not None else {}),
                        }
                    )
                promoted_jobs.append(
                    {
                        "job_id": pjob.job_id,
                        "state": pjob.state,
                        "error": pjob.error,
                        "created_at": pjob.created_at,
                        "finished_at": pjob.finished_at,
                        "outputs": p_outputs,
                    }
                )
            item_is_draft = (
                bool(job.config_snapshot.get("draft"))
                if job is not None and isinstance(job.config_snapshot, Mapping)
                else bool((item.get("request") or {}).get("draft", False))
            )
            hydrated_items.append(
                {
                    "index": item["index"],
                    "shot_id": item["shot_id"],
                    "label": item["label"],
                    "prompt": item["prompt"],
                    "template_prompt": item["template_prompt"],
                    "seed": item["seed"],
                    **(
                        {"source_reference_id": item["source_reference_id"]}
                        if "source_reference_id" in item
                        else {}
                    ),
                    "references": item["references"],
                    "job_id": job_id,
                    "attempts": len(item["job_history"]),
                    "state": state,
                    "draft": item_is_draft,
                    "error": error,
                    "created_at": created_at,
                    "finished_at": finished_at,
                    "outputs": outputs,
                    "promoted_jobs": promoted_jobs,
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
        "category": run["category"],
        "execution_mode": run["execution_mode"],
        "required_reference_mode": run["required_reference_mode"],
        "produces": list(run["produces"]),
        "model": run["model"],
        "output_subdir": run["output_subdir"],
        "created_at": run["created_at"],
        "slots": run["slots"],
        "variables": run["variables"],
        "reference_ids": run["reference_ids"],
        "settings": run["settings"],
        "status": status,
        "counts": counts,
    }
    if include_items:
        payload["items"] = hydrated_items
    return payload


class WorkflowRunStore(RunStore):
    """Workflow runs stored transactionally alongside submitted jobs."""

    table = "workflow_runs"
    schema = WORKFLOW_RUN_STORE_VERSION
    label = "workflow run"
    not_found = WorkflowRunNotFoundError
    invalid = InvalidWorkflowRunRequest
    max_listed = MAX_WORKFLOW_RUNS
    retained = MAX_WORKFLOW_RUNS

    @staticmethod
    def job_ids(run: dict[str, Any]) -> set[str]:
        ids: set[str] = set()
        for item in run.get("items") or ():
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("job_id"), str):
                ids.add(item["job_id"])
            for p_id in item.get("promote_job_ids") or ():
                if isinstance(p_id, str):
                    ids.add(p_id)
        return ids

    def create(
        self,
        plan: dict[str, Any],
        *,
        connection: sqlite3.Connection | None = None,
    ) -> dict[str, Any]:
        self._insert(plan, connection)
        return plan

    def update(
        self,
        plan: dict[str, Any],
        *,
        connection: sqlite3.Connection | None = None,
    ) -> dict[str, Any]:
        encoded = self._encode(plan)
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

    def delete(self, run_id: str) -> dict[str, Any]:
        """Delete one run and return its snapshot."""
        with self._lock, self._connect() as connection:
            existing = self._read_for_update(connection, run_id)
            connection.execute("DELETE FROM workflow_runs WHERE run_id = ?", (run_id,))
        return existing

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
            override["prompt"], "prompt", MAX_PROMPT_LENGTH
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


def promote_workflow_run_items(
    run_id: str,
    payload: object,
    *,
    runs: WorkflowRunStore,
    submitted_jobs: SubmittedJobQueue,
    base_config: WorkflowConfig,
) -> tuple[dict[str, Any], list[str]]:
    """Promote succeeded base-draft items of ``run_id`` to final 4K output."""
    if payload is None:
        payload = {}
    if not isinstance(payload, Mapping):
        raise InvalidWorkflowRunRequest("promote payload must be a JSON object")
    unknown = set(payload) - {"item_indices", "enhancement"}
    if unknown:
        raise InvalidWorkflowRunRequest(
            f"unknown promote field: {sorted(unknown)[0]}"
        )

    run = runs.get(run_id)
    items = [dict(item) for item in (run.get("items") or ())]
    raw_indices = payload.get("item_indices")
    if raw_indices is None:
        target_indices = list(range(len(items)))
    else:
        if not isinstance(raw_indices, list) or not raw_indices:
            raise InvalidWorkflowRunRequest(
                "item_indices must be a non-empty list of item indices"
            )
        target_indices = []
        seen: set[int] = set()
        for value in raw_indices:
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < len(items):
                raise InvalidWorkflowRunRequest(f"invalid item index: {value!r}")
            if value not in seen:
                seen.add(value)
                target_indices.append(value)

    enhancement_override = payload.get("enhancement")
    requests: list[dict[str, Any]] = []
    selected_indices: list[int] = []
    for idx in target_indices:
        item = items[idx]
        job_id = item.get("job_id")
        if not isinstance(job_id, str):
            continue
        try:
            job = submitted_jobs.get(job_id)
        except JobNotFoundError:
            continue
        if (
            job.state != "succeeded"
            or not job.config_snapshot
            or not job.config_snapshot.get("draft")
        ):
            continue
        req: dict[str, Any] = {
            "prompt": job.prompt,
            "promote": job.job_id,
            "params": {"seed": job.config_snapshot["seed"]},
            "output": {"subdir": str(run["output_subdir"])},
        }
        if enhancement_override is not None:
            req["enhancement"] = enhancement_override
        requests.append(req)
        selected_indices.append(idx)

    if not requests:
        raise InvalidWorkflowRunRequest(
            "no succeeded draft items are available to promote"
        )

    updated_run: dict[str, Any] | None = None
    promoted_job_ids: list[str] = []

    def persist_promotions(
        staged: Sequence[SubmittedJob],
        transaction: sqlite3.Connection,
    ) -> None:
        nonlocal updated_run, promoted_job_ids
        promoted_job_ids = [job.job_id for job in staged]
        for idx, pjob in zip(selected_indices, staged, strict=True):
            item = dict(items[idx])
            item["promote_job_ids"] = [
                *(item.get("promote_job_ids") or ()),
                pjob.job_id,
            ]
            items[idx] = item
        updated_run = runs.update(
            {**run, "items": items},
            connection=transaction,
        )

    submitted_jobs.submit_many(
        requests,
        base_config,
        before_commit=persist_promotions,
    )
    if updated_run is None:
        raise RuntimeError("workflow run promotion was not persisted")
    return updated_run, promoted_job_ids


def retry_failed_workflow_run_items(
    run_id: str,
    *,
    runs: WorkflowRunStore,
    submitted_jobs: SubmittedJobQueue,
    base_config: WorkflowConfig,
    identity_resolver: Callable[[str], os.PathLike] | None,
) -> tuple[dict[str, Any], list[int]]:
    """Re-enqueue every failed or cancelled item in ``run_id`` with a fresh seed."""
    run = runs.get(run_id)
    items = [dict(item) for item in (run.get("items") or ())]
    retried_indices: list[int] = []
    requests: list[dict[str, Any]] = []
    prepared_items: dict[int, dict[str, Any]] = {}

    for idx, raw_item in enumerate(items):
        job_id = raw_item.get("job_id")
        state = "cancelled" if raw_item.get("cancelled") else "missing"
        if isinstance(job_id, str):
            try:
                state = submitted_jobs.get(job_id).state
            except JobNotFoundError:
                pass
        if state not in {"failed", "cancelled"}:
            continue
        item = dict(raw_item)
        req = json.loads(json.dumps(item["request"]))
        new_seed = secrets.randbelow(MAX_JOB_SEED + 1)
        req.setdefault("params", {})["seed"] = new_seed
        item["seed"] = new_seed
        item["request"] = req
        retried_indices.append(idx)
        requests.append(req)
        prepared_items[idx] = item

    if not requests:
        raise InvalidWorkflowRunRequest(
            "no failed or cancelled items are available to retry"
        )

    updated_run: dict[str, Any] | None = None

    def persist_retries(
        staged: Sequence[SubmittedJob],
        transaction: sqlite3.Connection,
    ) -> None:
        nonlocal updated_run
        for idx, job in zip(retried_indices, staged, strict=True):
            item = prepared_items[idx]
            item["job_id"] = job.job_id
            item["job_history"] = [*item.get("job_history", []), job.job_id]
            item.pop("cancelled", None)
            items[idx] = item
        updated_run = runs.update(
            {**run, "items": items},
            connection=transaction,
        )

    submitted_jobs.submit_many(
        requests,
        base_config,
        identity_resolver=identity_resolver,
        before_commit=persist_retries,
    )
    if updated_run is None:
        raise RuntimeError("workflow run bulk retry was not persisted")
    return updated_run, retried_indices
