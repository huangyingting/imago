"""Conversational multi-turn image editing sessions.

An edit session anchors on one source photo (either uploaded directly or
imported from the gallery — automatically recovering the pre-upscale draft
base PNG when the gallery image was promoted to 4K), records a branching tree
of base-resolution conversational turns, and promotes approved turns to final
4K output on demand.

Sessions remain strictly model-agnostic: eligible edit models, reference
modes, prompt citation syntax, and supported backend toggles are resolved
exclusively from registered :class:`BackendDescriptor` declarations.
"""

from __future__ import annotations

from dataclasses import replace as dc_replace
import functools
import re
import secrets
import sqlite3
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from PIL import Image, ImageOps, UnidentifiedImageError

from .backends.base import BACKEND_TOGGLES, BackendDescriptor, ReferenceMode
from .backends.registry import UnknownBackend, descriptor_for
from .bundles import BundleError, backend_for_model
from .fields import bool_field, int_field, text_field, utc_now
from .image_description import CONTENT_TYPES_BY_FORMAT
from .image_output import ALPHA_OUTPUT_FORMAT
from .image_quality import analyze_image_quality
from .jobs import JobNotFoundError, SubmittedJob, SubmittedJobQueue
from .limits import MAX_PROMPT_LENGTH, MAX_SEED as MAX_JOB_SEED
from .metadata import read_generation_manifest
from .output_paths import EDIT_OUTPUT_DIRECTORY
from .run_store import RunStore
from .validation import REFERENCE_RESOLUTION_MULTIPLE, conditioning_available

if TYPE_CHECKING:
    from .identity_references import IdentityReferenceStore
    from .image_catalog import ImageCatalog
    from .workflow_config import WorkflowConfig

EDIT_SESSION_STORE_VERSION = 1

MAX_EDIT_SESSIONS = 100
MAX_LISTED_EDIT_SESSIONS = 60
MAX_SESSION_TITLE = 80
MAX_TURNS_PER_SESSION = 80
MAX_EXTRA_REFERENCES = 8
DEFAULT_EDIT_RESOLUTION = 1536
MIN_EDIT_RESOLUTION = 512
MAX_EDIT_RESOLUTION = 2048
#: Oversized photos (for example 4K images without a saved draft base) are
#: Lanczos-downscaled to this longest side so every conversational edit turn
#: stays fast and sharp while final 4K promotion handles high-res output.
MAX_EDIT_BASE_SIDE = 2048
#: Maximum lineage hops walked when searching for a pre-upscale draft PNG.
_MAX_RECOVERY_HOPS = 4

_REF_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
_PLACEHOLDER_PATTERN = re.compile(r"\{\{\s*([a-z][a-z0-9_]*)\s*\}\}")


class InvalidEditSessionRequest(ValueError):
    """Raised when an edit-session create, turn, or promote request is invalid."""


class EditSessionNotFoundError(KeyError):
    """Raised when a requested edit session or turn does not exist."""


_text = functools.partial(text_field, error=InvalidEditSessionRequest)
_bool = functools.partial(bool_field, error=InvalidEditSessionRequest)
_int = functools.partial(int_field, error=InvalidEditSessionRequest)


def _validate_ref_id(value: object, field: str) -> str:
    ref_id = _text(value, field, 64)
    if not _REF_ID_PATTERN.fullmatch(ref_id):
        raise InvalidEditSessionRequest(f"{field} must be a valid reference ID")
    return ref_id


def _image_dimensions(path: Path) -> tuple[int, int]:
    try:
        with Image.open(path) as img:
            transposed = ImageOps.exif_transpose(img)
            return int(transposed.width), int(transposed.height)
    except (OSError, UnidentifiedImageError) as exc:
        raise InvalidEditSessionRequest(
            f"source image could not be decoded: {exc}"
        ) from exc


def _content_type_for_path(path: Path) -> str:
    suffix = path.suffix.lower().lstrip(".")
    if suffix == "jpg":
        suffix = "jpeg"
    return CONTENT_TYPES_BY_FORMAT.get(suffix, "image/png")


def _edit_modes_for_descriptor(
    descriptor: BackendDescriptor,
    model: str,
    base_config: WorkflowConfig,
) -> list[ReferenceMode]:
    modes: list[ReferenceMode] = []
    preset = descriptor.sampling_preset("standard")
    for mode in descriptor.reference_modes:
        if mode.task != "edit":
            continue
        probe_refs = tuple(
            (role.role, f"{role.role}-{idx}", "")
            for role in mode.roles
            for idx in range(role.min)
        )
        if not probe_refs and mode.roles:
            probe_refs = ((mode.roles[0].role, f"{mode.roles[0].role}-0", ""),)
        probe_variant = mode.variants[0] if mode.variants else ""
        probe = dc_replace(
            base_config,
            dit_model_name=model,
            workflow="standard",
            width=1024,
            height=1024,
            steps=int(preset.get("steps") or base_config.steps),
            cfg=float(preset["cfg"]) if "cfg" in preset else base_config.cfg,
            sampler_name=str(preset.get("sampler") or base_config.sampler_name),
            scheduler=str(preset.get("scheduler") or base_config.scheduler),
            decode_vae_name=None,
            loras=[],
            seed_variance_strength=0.0,
            prompt_adherence_strength=0.0,
            negative_guidance_strength=0.0,
            visual_relay_mode="off",
            reference_mode=mode.id,
            reference_variant=probe_variant,
            reference_strength=1.0,
            references=probe_refs,
        )
        if not conditioning_available(probe):
            continue
        modes.append(mode)
    return modes


def _descriptor_for_model(model: str, base_config: WorkflowConfig) -> BackendDescriptor:
    try:
        backend_id = backend_for_model(base_config.model_root, model)
        return descriptor_for(backend_id)
    except (BundleError, UnknownBackend, ValueError) as exc:
        raise InvalidEditSessionRequest(
            f"model {model!r} is not recognized by any installed backend"
        ) from exc


def _resolve_model_and_mode(
    base_config: WorkflowConfig,
    *,
    requested_model: object = None,
    requested_mode: object = None,
    installed_models: Sequence[str] | None = None,
) -> tuple[str, BackendDescriptor, ReferenceMode]:
    """Resolve an edit-capable ``(model, descriptor, reference_mode)`` purely
    from registered backend descriptors."""
    mode_filter: str | None = None
    if requested_mode is not None and str(requested_mode).strip():
        mode_filter = _text(requested_mode, "mode", 48)

    if requested_model is not None and str(requested_model).strip():
        model = _text(requested_model, "model", 256)
        descriptor = _descriptor_for_model(model, base_config)
        modes = _edit_modes_for_descriptor(descriptor, model, base_config)
        if not modes:
            raise InvalidEditSessionRequest(
                f"model {model!r} does not have an available image-editing mode"
            )
        if mode_filter is not None:
            chosen = next((m for m in modes if m.id == mode_filter), None)
            if chosen is None:
                supported = ", ".join(m.id for m in modes)
                raise InvalidEditSessionRequest(
                    f"model {model!r} does not support edit mode {mode_filter!r} "
                    f"(available: {supported})"
                )
            return model, descriptor, chosen
        chosen = next((m for m in modes if m.id == "instruction"), modes[0])
        return model, descriptor, chosen

    candidates: list[str] = []
    if installed_models:
        candidates.extend(installed_models)
    if base_config.dit_model_name and base_config.dit_model_name not in candidates:
        candidates.insert(0, base_config.dit_model_name)

    # Prefer models supporting the requested mode (or "instruction" by default).
    # Among exact-mode matches, prefer vision-conditioned backends so open-ended
    # conversational edits preserve multi-subject and semantic grounding best.
    preferred_mode = mode_filter or "instruction"
    exact_matches: list[tuple[str, BackendDescriptor, ReferenceMode]] = []
    fallback: tuple[str, BackendDescriptor, ReferenceMode] | None = None
    for model in candidates:
        try:
            descriptor = _descriptor_for_model(model, base_config)
        except InvalidEditSessionRequest:
            continue
        modes = _edit_modes_for_descriptor(descriptor, model, base_config)
        if not modes:
            continue
        exact = next((m for m in modes if m.id == preferred_mode), None)
        if exact is not None:
            exact_matches.append((model, descriptor, exact))
        elif mode_filter is None and fallback is None:
            fallback = (model, descriptor, modes[0])

    if exact_matches:
        vision_match = next(
            (item for item in exact_matches if item[2].vision_conditioned),
            None,
        )
        return vision_match if vision_match is not None else exact_matches[0]
    if fallback is not None:
        return fallback
    raise InvalidEditSessionRequest(
        "no installed model supports conversational image editing"
        + (f" with mode {mode_filter!r}" if mode_filter else "")
    )


def _normalize_toggles(
    raw_toggles: object,
    descriptor: BackendDescriptor,
    base: Mapping[str, bool] | None = None,
) -> dict[str, bool]:
    merged: dict[str, bool] = {}
    if base:
        for name, val in base.items():
            if name in descriptor.backend_params:
                merged[name] = bool(val)
    if raw_toggles is None:
        return merged
    if not isinstance(raw_toggles, Mapping):
        raise InvalidEditSessionRequest("toggles must be an object")
    for name, val in raw_toggles.items():
        if name not in BACKEND_TOGGLES:
            raise InvalidEditSessionRequest(f"unknown backend toggle: {name}")
        if name in descriptor.backend_params:
            merged[name] = _bool(val, f"toggles.{name}")
    return merged


def _normalize_resolution(value: object, default: int = DEFAULT_EDIT_RESOLUTION) -> int:
    if value is None:
        return default
    res = _int(value, "reference_resolution", minimum=0, maximum=MAX_EDIT_RESOLUTION)
    if res != 0 and (res < MIN_EDIT_RESOLUTION or res % REFERENCE_RESOLUTION_MULTIPLE):
        raise InvalidEditSessionRequest(
            f"reference_resolution must be 0 or a multiple of {REFERENCE_RESOLUTION_MULTIPLE} "
            f"between {MIN_EDIT_RESOLUTION} and {MAX_EDIT_RESOLUTION}"
        )
    return res


def _compile_chat_prompt(
    instruction: str,
    ref_mode: ReferenceMode,
    total_refs: int,
) -> str:
    """Substitute ``{{source}}`` / ``{{refN}}`` placeholders using the backend's
    declared prompt reference template while keeping plain instructions intact."""
    if not instruction:
        return ref_mode.default_prompt or ""

    def format_index(idx: int) -> str:
        template = ref_mode.prompt_reference_template
        return template.format(index=idx) if template else f"image {idx}"

    tokens: dict[str, str] = {"source": format_index(1)}
    for idx in range(1, total_refs + 1):
        tokens[f"ref{idx}"] = format_index(idx)

    def replace_match(match: re.Match[str]) -> str:
        key = match.group(1)
        return tokens.get(key, match.group(0))

    return _PLACEHOLDER_PATTERN.sub(replace_match, instruction).strip()


def _assign_role_images(
    ref_mode: ReferenceMode,
    source_ref_id: str,
    extra_ref_ids: Sequence[str],
) -> dict[str, list[str]]:
    """Map the primary canvas + optional extra references into the backend's
    declared non-mask :class:`ReferenceMode` roles."""
    non_mask_roles = [role for role in ref_mode.roles if not role.mask]
    if not non_mask_roles:
        raise InvalidEditSessionRequest(
            f"edit mode {ref_mode.id!r} declares no image roles"
        )
    primary = non_mask_roles[0]
    role_images: dict[str, list[str]] = {primary.role: [source_ref_id]}
    if not extra_ref_ids:
        return role_images

    # Prefer the second non-mask role (e.g. "reference" or "scene"); otherwise
    # append to the primary role if it allows multiple images (e.g. "style").
    if len(non_mask_roles) >= 2:
        secondary = non_mask_roles[1]
        if secondary.max is not None and len(extra_ref_ids) > secondary.max:
            raise InvalidEditSessionRequest(
                f"edit mode {ref_mode.id!r} accepts at most {secondary.max} extra reference(s)"
            )
        role_images[secondary.role] = list(extra_ref_ids)
        return role_images

    max_primary = primary.max if primary.max is not None else 1 + MAX_EXTRA_REFERENCES
    if 1 + len(extra_ref_ids) > max_primary:
        raise InvalidEditSessionRequest(
            f"edit mode {ref_mode.id!r} accepts at most {max(0, max_primary - 1)} extra reference(s)"
        )
    role_images[primary.role].extend(extra_ref_ids)
    return role_images


def _recover_pre_upscale_base(
    image_path: Path,
    *,
    submitted_jobs: SubmittedJobQueue,
    base_config: WorkflowConfig,
) -> tuple[Path, str] | None:
    """Walk up to ``_MAX_RECOVERY_HOPS`` of ``promoted_from`` lineage on
    ``image_path``; if an intact pre-upscale draft PNG is still on disk, return
    ``(base_path, draft_job_id)``."""
    output_root = Path(base_config.job_output_dir).expanduser().resolve()
    current_path = image_path
    seen_jobs: set[str] = set()
    for _ in range(_MAX_RECOVERY_HOPS):
        try:
            manifest = read_generation_manifest(current_path)
        except Exception:
            return None
        if not isinstance(manifest, Mapping):
            return None
        promoted_from = manifest.get("promoted_from")
        if (
            not isinstance(promoted_from, str)
            or not promoted_from
            or promoted_from in seen_jobs
        ):
            return None
        seen_jobs.add(promoted_from)
        try:
            parent_job = submitted_jobs.get(promoted_from)
        except JobNotFoundError:
            return None
        if parent_job.state != "succeeded" or not parent_job.result_paths:
            return None
        candidate_path = Path(parent_job.result_paths[0]).resolve()
        if not candidate_path.is_relative_to(output_root) or not candidate_path.is_file():
            return None
        if parent_job.config_snapshot and parent_job.config_snapshot.get("draft"):
            return candidate_path, promoted_from
        current_path = candidate_path
    return None


def _analyze_path_quality(
    path: Path,
    *,
    source_size: tuple[int, int] | None = None,
    resized: bool = False,
) -> dict[str, Any]:
    with Image.open(path) as opened:
        opened.load()
        transposed = ImageOps.exif_transpose(opened)
        return analyze_image_quality(
            transposed,
            source_size=source_size or transposed.size,
            kind="source",
            resized=resized,
        )


def create_edit_session(
    payload: object,
    *,
    sessions: EditSessionStore,
    identity_references: IdentityReferenceStore,
    submitted_jobs: SubmittedJobQueue,
    catalog: ImageCatalog | None,
    base_config: WorkflowConfig,
    installed_models: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Create and persist a new conversational editing session."""
    if not isinstance(payload, Mapping):
        raise InvalidEditSessionRequest("edit session payload must be a JSON object")
    allowed = {
        "title",
        "source_reference_id",
        "source_image_id",
        "model",
        "mode",
        "reference_resolution",
        "toggles",
    }
    unknown = set(payload) - allowed
    if unknown:
        raise InvalidEditSessionRequest(
            f"unknown edit session field: {sorted(unknown)[0]}"
        )

    raw_ref_id = payload.get("source_reference_id")
    raw_image_id = payload.get("source_image_id")
    if bool(raw_ref_id) == bool(raw_image_id):
        raise InvalidEditSessionRequest(
            "provide exactly one of source_reference_id or source_image_id"
        )

    source_image_id: str | None = None
    base_recovered = False
    source_downscaled = False
    recovered_from_job_id: str | None = None
    original_width: int | None = None
    original_height: int | None = None
    source_quality: dict[str, Any] | None = None
    inferred_title = "Edit session"

    if raw_image_id is not None:
        if catalog is None:
            raise InvalidEditSessionRequest("gallery catalog is unavailable")
        source_image_id = _text(raw_image_id, "source_image_id", 256)
        record = catalog.get(source_image_id)
        original_width, original_height = _image_dimensions(record.path)
        inferred_title = record.path.stem[:MAX_SESSION_TITLE] or "Edit session"
        recovered = _recover_pre_upscale_base(
            record.path,
            submitted_jobs=submitted_jobs,
            base_config=base_config,
        )
        if recovered is not None:
            base_path, draft_job_id = recovered
            stored = identity_references.put_edit(
                base_path.read_bytes(),
                _content_type_for_path(base_path),
                kind="source",
                max_side=MAX_EDIT_BASE_SIDE,
            )
            source_ref_id = stored.reference_id
            source_width, source_height = stored.width, stored.height
            base_recovered = True
            source_downscaled = (
                stored.width != stored.source_width
                or stored.height != stored.source_height
            )
            recovered_from_job_id = draft_job_id
            source_quality = dict(stored.quality) if stored.quality is not None else None
        else:
            stored = identity_references.put_edit(
                record.path.read_bytes(),
                _content_type_for_path(record.path),
                kind="source",
                max_side=MAX_EDIT_BASE_SIDE,
            )
            source_ref_id = stored.reference_id
            source_width, source_height = stored.width, stored.height
            source_downscaled = (
                source_width != original_width or source_height != original_height
            )
            source_quality = dict(stored.quality) if stored.quality is not None else None
    else:
        source_ref_id = _validate_ref_id(raw_ref_id, "source_reference_id")
        ref_path = identity_references.resolve(source_ref_id)
        original_width, original_height = _image_dimensions(ref_path)
        if max(original_width, original_height) > MAX_EDIT_BASE_SIDE:
            stored = identity_references.put_edit(
                ref_path.read_bytes(),
                _content_type_for_path(ref_path),
                kind="source",
                max_side=MAX_EDIT_BASE_SIDE,
            )
            source_ref_id = stored.reference_id
            source_width, source_height = stored.width, stored.height
            source_downscaled = (
                source_width != original_width or source_height != original_height
            )
            source_quality = dict(stored.quality) if stored.quality is not None else None
        else:
            source_width, source_height = original_width, original_height
            source_quality = _analyze_path_quality(
                ref_path,
                source_size=(original_width, original_height),
                resized=False,
            )

    model, descriptor, ref_mode = _resolve_model_and_mode(
        base_config,
        requested_model=payload.get("model"),
        requested_mode=payload.get("mode"),
        installed_models=installed_models,
    )
    reference_resolution = _normalize_resolution(
        payload.get("reference_resolution"),
        DEFAULT_EDIT_RESOLUTION,
    )
    toggles = _normalize_toggles(payload.get("toggles"), descriptor)

    raw_title = payload.get("title")
    title = (
        _text(raw_title, "title", MAX_SESSION_TITLE)
        if raw_title is not None and str(raw_title).strip()
        else inferred_title
    )

    session_id = uuid.uuid4().hex
    now = utc_now()
    session: dict[str, Any] = {
        "schema": EDIT_SESSION_STORE_VERSION,
        "id": session_id,
        "title": title,
        "created_at": now,
        "updated_at": now,
        "source_reference_id": source_ref_id,
        "source_image_id": source_image_id,
        "source_width": source_width,
        "source_height": source_height,
        "original_width": original_width,
        "original_height": original_height,
        "base_recovered": base_recovered,
        "source_downscaled": source_downscaled,
        "recovered_from_job_id": recovered_from_job_id,
        "source_quality": source_quality,
        "model": model,
        "mode": ref_mode.id,
        "reference_resolution": reference_resolution,
        "toggles": toggles,
        "output_subdir": f"{EDIT_OUTPUT_DIRECTORY}/{session_id}",
        "turns": [],
    }
    return sessions.create(session)


def submit_edit_turn(
    session_id: str,
    payload: object,
    *,
    sessions: EditSessionStore,
    identity_references: IdentityReferenceStore,
    submitted_jobs: SubmittedJobQueue,
    base_config: WorkflowConfig,
    installed_models: Sequence[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Append a conversational edit turn to ``session_id`` and enqueue its job."""
    if not isinstance(payload, Mapping):
        raise InvalidEditSessionRequest("edit turn payload must be a JSON object")
    allowed = {
        "instruction",
        "parent_turn_id",
        "extra_reference_ids",
        "model",
        "mode",
        "reference_resolution",
        "steps",
        "seed",
        "toggles",
        "draft",
        "width",
        "height",
        "retried_from_turn_id",
    }
    unknown = set(payload) - allowed
    if unknown:
        raise InvalidEditSessionRequest(
            f"unknown edit turn field: {sorted(unknown)[0]}"
        )

    session = sessions.get(session_id)
    turns = [dict(t) for t in (session.get("turns") or ())]
    if len(turns) >= MAX_TURNS_PER_SESSION:
        raise InvalidEditSessionRequest(
            f"edit session reached the limit of {MAX_TURNS_PER_SESSION} turns"
        )

    model, descriptor, ref_mode = _resolve_model_and_mode(
        base_config,
        requested_model=payload.get("model", session.get("model")),
        requested_mode=payload.get("mode", session.get("mode")),
        installed_models=installed_models,
    )

    raw_instruction = payload.get("instruction", "")
    if ref_mode.alpha_output and (
        raw_instruction is None or not str(raw_instruction).strip()
    ):
        instruction = ""
    else:
        instruction = _text(raw_instruction, "instruction", MAX_PROMPT_LENGTH)

    parent_turn_id: str | None = None
    raw_parent = payload.get("parent_turn_id")
    if raw_parent is not None and str(raw_parent).strip():
        parent_turn_id = _text(raw_parent, "parent_turn_id", 64)

    # Resolve input canvas: original session source OR parent turn's base output.
    parent_idx: int | None = None
    if parent_turn_id is None:
        input_ref_id = str(session["source_reference_id"])
        try:
            identity_references.resolve(input_ref_id)
        except Exception as exc:
            raise InvalidEditSessionRequest(
                "session source image is no longer available on disk"
            ) from exc
    else:
        parent_idx = next(
            (i for i, t in enumerate(turns) if t.get("id") == parent_turn_id),
            None,
        )
        if parent_idx is None:
            raise EditSessionNotFoundError(f"edit turn not found: {parent_turn_id}")
        parent = turns[parent_idx]
        cached_ref = parent.get("result_reference_id")
        if isinstance(cached_ref, str) and cached_ref:
            try:
                identity_references.resolve(cached_ref)
                input_ref_id = cached_ref
            except Exception:
                cached_ref = None
        if not cached_ref:
            parent_job_id = parent.get("job_id")
            if not isinstance(parent_job_id, str):
                raise InvalidEditSessionRequest("parent turn has no rendered image")
            try:
                parent_job = submitted_jobs.get(parent_job_id)
            except JobNotFoundError:
                raise InvalidEditSessionRequest(
                    "parent turn job is no longer available"
                ) from None
            if parent_job.state != "succeeded" or not parent_job.result_paths:
                raise InvalidEditSessionRequest(
                    "parent turn must finish rendering before you can edit from it"
                )
            output_path = Path(parent_job.result_paths[0]).resolve()
            output_root = Path(base_config.job_output_dir).expanduser().resolve()
            if not output_path.is_relative_to(output_root) or not output_path.is_file():
                raise InvalidEditSessionRequest("parent turn image is no longer on disk")
            stored = identity_references.put_edit(
                output_path.read_bytes(),
                _content_type_for_path(output_path),
                kind="source",
                max_side=MAX_EDIT_BASE_SIDE,
            )
            input_ref_id = stored.reference_id
            parent["result_reference_id"] = input_ref_id
            turns[parent_idx] = parent

    raw_extra = payload.get("extra_reference_ids") or []
    if not isinstance(raw_extra, list):
        raise InvalidEditSessionRequest("extra_reference_ids must be a list")
    if len(raw_extra) > MAX_EXTRA_REFERENCES:
        raise InvalidEditSessionRequest(
            f"extra_reference_ids may contain at most {MAX_EXTRA_REFERENCES} images"
        )
    extra_ref_ids: list[str] = []
    for idx, item in enumerate(raw_extra):
        ref_id = _validate_ref_id(item, f"extra_reference_ids[{idx}]")
        if ref_id == input_ref_id or ref_id in extra_ref_ids:
            continue
        identity_references.resolve(ref_id)
        extra_ref_ids.append(ref_id)

    role_images = _assign_role_images(ref_mode, input_ref_id, extra_ref_ids)
    total_refs = sum(len(ids) for ids in role_images.values())
    compiled_prompt = _compile_chat_prompt(instruction, ref_mode, total_refs)

    reference_resolution = _normalize_resolution(
        payload.get("reference_resolution"),
        int(session.get("reference_resolution", DEFAULT_EDIT_RESOLUTION)),
    )
    toggles = _normalize_toggles(
        payload.get("toggles"),
        descriptor,
        base=session.get("toggles"),
    )

    raw_seed = payload.get("seed")
    if raw_seed is not None:
        seed = _int(raw_seed, "seed", minimum=0, maximum=MAX_JOB_SEED)
    else:
        seed = secrets.randbelow(MAX_JOB_SEED + 1)

    steps: int | None = None
    if payload.get("steps") is not None:
        steps = _int(payload["steps"], "steps", minimum=1, maximum=100)

    is_draft = _bool(payload.get("draft", True), "draft")
    if ref_mode.alpha_output:
        is_draft = False

    params: dict[str, Any] = {
        "model": model,
        "seed": seed,
    }
    if steps is not None:
        params["steps"] = steps
    for name, val in toggles.items():
        params[name] = bool(val)

    use_source_size = bool(ref_mode.source_canvas)
    if not use_source_size:
        width = payload.get("width")
        height = payload.get("height")
        if width is not None:
            params["width"] = _int(width, "width", minimum=256, maximum=4096)
        if height is not None:
            params["height"] = _int(height, "height", minimum=256, maximum=4096)

    ref_payload: dict[str, Any] = {
        "mode": ref_mode.id,
        "images": role_images,
    }
    if use_source_size:
        ref_payload["use_source_size"] = True
        # 0 asks for the source's own size, which no resolution would mean.
        ref_payload["resolution"] = reference_resolution

    output_subdir = str(session["output_subdir"])
    output_cfg: dict[str, Any] = {"subdir": output_subdir}
    if ref_mode.alpha_output:
        output_cfg["format"] = ALPHA_OUTPUT_FORMAT

    job_request: dict[str, Any] = {
        "prompt": compiled_prompt,
        "params": params,
        "references": ref_payload,
        "output": output_cfg,
    }
    if is_draft:
        job_request["draft"] = True

    retried_from_turn_id: str | None = None
    raw_retried_from = payload.get("retried_from_turn_id")
    if raw_retried_from is not None and str(raw_retried_from).strip():
        retried_from_turn_id = _text(raw_retried_from, "retried_from_turn_id", 64)

    turn_id = uuid.uuid4().hex[:16]
    turn_record: dict[str, Any] = {
        "id": turn_id,
        "index": len(turns),
        "parent_turn_id": parent_turn_id,
        "retried_from_turn_id": retried_from_turn_id,
        "instruction": instruction,
        "compiled_prompt": compiled_prompt,
        "model": model,
        "mode": ref_mode.id,
        "reference_resolution": reference_resolution,
        "steps": steps,
        "seed": seed,
        "toggles": toggles,
        "draft": is_draft,
        "input_reference_id": input_ref_id,
        "extra_reference_ids": extra_ref_ids,
        "result_reference_id": None,
        "job_id": None,
        "promote_job_ids": [],
        "created_at": utc_now(),
    }

    updated_session: dict[str, Any] | None = None

    def persist_turn(
        staged: Sequence[SubmittedJob],
        transaction: sqlite3.Connection,
    ) -> None:
        nonlocal updated_session
        turn_record["job_id"] = staged[0].job_id
        turns.append(turn_record)
        updated_session = sessions.update(
            {
                **session,
                "updated_at": utc_now(),
                "model": model,
                "mode": ref_mode.id,
                "reference_resolution": reference_resolution,
                "toggles": toggles,
                "turns": turns,
            },
            connection=transaction,
        )

    submitted_jobs.submit_many(
        [job_request],
        base_config,
        identity_resolver=identity_references.resolve,
        before_commit=persist_turn,
    )
    if updated_session is None:
        raise RuntimeError("edit turn was not persisted")
    return updated_session, turn_record


def promote_edit_turn(
    session_id: str,
    turn_id: str,
    payload: object,
    *,
    sessions: EditSessionStore,
    submitted_jobs: SubmittedJobQueue,
    base_config: WorkflowConfig,
) -> tuple[dict[str, Any], SubmittedJob]:
    """Promote a succeeded base-resolution draft turn to final 4K output."""
    if payload is None:
        payload = {}
    if not isinstance(payload, Mapping):
        raise InvalidEditSessionRequest("promote payload must be a JSON object")
    unknown = set(payload) - {"enhancement"}
    if unknown:
        raise InvalidEditSessionRequest(
            f"unknown promote field: {sorted(unknown)[0]}"
        )

    session = sessions.get(session_id)
    turns = [dict(t) for t in (session.get("turns") or ())]
    turn_idx = next((i for i, t in enumerate(turns) if t.get("id") == turn_id), None)
    if turn_idx is None:
        raise EditSessionNotFoundError(f"edit turn not found: {turn_id}")
    turn = turns[turn_idx]

    job_id = turn.get("job_id")
    if not isinstance(job_id, str):
        raise InvalidEditSessionRequest("turn has no job to promote")
    try:
        original = submitted_jobs.get(job_id)
    except JobNotFoundError:
        raise InvalidEditSessionRequest("turn job is no longer available") from None
    if (
        original.state != "succeeded"
        or not original.config_snapshot
        or not original.config_snapshot.get("draft")
    ):
        raise InvalidEditSessionRequest(
            "promotion requires a succeeded draft turn"
        )

    req: dict[str, Any] = {
        "prompt": original.prompt,
        "promote": original.job_id,
        "params": {"seed": original.config_snapshot["seed"]},
        "output": {"subdir": str(session["output_subdir"])},
    }
    if "enhancement" in payload and payload["enhancement"] is not None:
        req["enhancement"] = payload["enhancement"]

    updated_session: dict[str, Any] | None = None
    promoted_job: SubmittedJob | None = None

    def persist_promotion(
        staged: Sequence[SubmittedJob],
        transaction: sqlite3.Connection,
    ) -> None:
        nonlocal updated_session, promoted_job
        promoted_job = staged[0]
        turn["promote_job_ids"] = [
            *(turn.get("promote_job_ids") or ()),
            promoted_job.job_id,
        ]
        turns[turn_idx] = turn
        updated_session = sessions.update(
            {**session, "updated_at": utc_now(), "turns": turns},
            connection=transaction,
        )

    submitted_jobs.submit_many(
        [req],
        base_config,
        before_commit=persist_promotion,
    )
    if updated_session is None or promoted_job is None:
        raise RuntimeError("edit turn promotion was not persisted")
    return updated_session, promoted_job


def retry_edit_turn(
    session_id: str,
    turn_id: str,
    payload: object,
    *,
    sessions: EditSessionStore,
    identity_references: IdentityReferenceStore,
    submitted_jobs: SubmittedJobQueue,
    base_config: WorkflowConfig,
    installed_models: Sequence[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Re-run an existing edit turn as a non-destructive sibling attempt with a
    fresh seed (or optional seed/model/steps override)."""
    if payload is None:
        payload = {}
    if not isinstance(payload, Mapping):
        raise InvalidEditSessionRequest("retry payload must be a JSON object")
    unknown = set(payload) - {"seed", "model", "steps"}
    if unknown:
        raise InvalidEditSessionRequest(
            f"unknown retry field: {sorted(unknown)[0]}"
        )

    session = sessions.get(session_id)
    turns = session.get("turns") or ()
    target = next((t for t in turns if t.get("id") == turn_id), None)
    if target is None:
        raise EditSessionNotFoundError(f"edit turn not found: {turn_id}")

    retry_payload: dict[str, Any] = {
        "instruction": target.get("instruction", ""),
        "parent_turn_id": target.get("parent_turn_id"),
        "extra_reference_ids": list(target.get("extra_reference_ids") or ()),
        "model": payload.get("model", target.get("model", session.get("model"))),
        "mode": target.get("mode", session.get("mode")),
        "reference_resolution": target.get(
            "reference_resolution",
            session.get("reference_resolution", DEFAULT_EDIT_RESOLUTION),
        ),
        "toggles": dict(target.get("toggles") or {}),
        "draft": bool(target.get("draft", True)),
        "retried_from_turn_id": turn_id,
    }
    if "seed" in payload and payload["seed"] is not None:
        retry_payload["seed"] = payload["seed"]
    if "steps" in payload and payload["steps"] is not None:
        retry_payload["steps"] = payload["steps"]
    elif target.get("steps") is not None:
        retry_payload["steps"] = target["steps"]

    return submit_edit_turn(
        session_id,
        retry_payload,
        sessions=sessions,
        identity_references=identity_references,
        submitted_jobs=submitted_jobs,
        base_config=base_config,
        installed_models=installed_models,
    )


def _turn_chain_depths(raw_turns: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    parents = {
        str(t["id"]): (str(t["parent_turn_id"]) if t.get("parent_turn_id") else None)
        for t in raw_turns
        if isinstance(t, Mapping) and isinstance(t.get("id"), str)
    }
    depths: dict[str, int] = {}
    for tid in parents:
        depth = 1
        cur = parents[tid]
        seen = {tid}
        while cur is not None and cur in parents and cur not in seen:
            seen.add(cur)
            depth += 1
            cur = parents[cur]
        depths[tid] = depth
    return depths


def summarize_edit_session(
    session: Mapping[str, Any],
    jobs_by_id: Mapping[str, SubmittedJob],
    *,
    include_turns: bool = True,
    image_lookup: Callable[[str], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Reconcile a persisted edit session against live jobs and catalog records."""
    raw_turns = session.get("turns") or ()
    chain_depths = _turn_chain_depths(raw_turns)
    active_count = 0
    succeeded_count = 0
    hydrated_turns: list[dict[str, Any]] = []
    latest_image: dict[str, Any] | None = None

    for turn in raw_turns:
        job_id = turn.get("job_id")
        job = jobs_by_id.get(job_id) if isinstance(job_id, str) else None
        if job is None:
            state = "missing"
            result_paths: list[str] = []
            error = None
            finished_at = None
        else:
            state = job.state
            result_paths = list(job.result_paths)
            error = job.error
            finished_at = job.finished_at

        if state in {"queued", "running"}:
            active_count += 1
        elif state == "succeeded":
            succeeded_count += 1

        outputs = []
        for path in result_paths:
            record = image_lookup(path) if image_lookup is not None else None
            outputs.append(
                {
                    "path": path,
                    **({"image": record} if record is not None else {}),
                }
            )
            if record is not None:
                latest_image = record

        promoted_jobs = []
        for p_id in turn.get("promote_job_ids") or ():
            pjob = jobs_by_id.get(p_id) if isinstance(p_id, str) else None
            if pjob is None:
                continue
            if pjob.state in {"queued", "running"}:
                active_count += 1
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

        if include_turns:
            hydrated_turns.append(
                {
                    "id": turn["id"],
                    "index": turn["index"],
                    "parent_turn_id": turn.get("parent_turn_id"),
                    "retried_from_turn_id": turn.get("retried_from_turn_id"),
                    "chain_depth": chain_depths.get(str(turn["id"]), 1),
                    "instruction": turn.get("instruction", ""),
                    "compiled_prompt": turn.get("compiled_prompt", ""),
                    "model": turn.get("model", session.get("model")),
                    "mode": turn.get("mode", session.get("mode")),
                    "reference_resolution": turn.get(
                        "reference_resolution",
                        session.get("reference_resolution", DEFAULT_EDIT_RESOLUTION),
                    ),
                    "steps": turn.get("steps"),
                    "seed": turn.get("seed"),
                    "toggles": turn.get("toggles", {}),
                    "draft": (
                        bool(job.config_snapshot.get("draft"))
                        if job is not None and isinstance(job.config_snapshot, Mapping)
                        else bool(turn.get("draft", True))
                    ),
                    "input_reference_id": turn.get("input_reference_id"),
                    "extra_reference_ids": list(turn.get("extra_reference_ids") or ()),
                    "result_reference_id": turn.get("result_reference_id"),
                    "job_id": job_id,
                    "state": state,
                    "error": error,
                    "created_at": turn.get("created_at"),
                    "finished_at": finished_at,
                    "outputs": outputs,
                    "promoted_jobs": promoted_jobs,
                }
            )

    payload: dict[str, Any] = {
        "id": session["id"],
        "title": session["title"],
        "created_at": session["created_at"],
        "updated_at": session.get("updated_at", session["created_at"]),
        "source_reference_id": session["source_reference_id"],
        "source_image_id": session.get("source_image_id"),
        "source_width": session.get("source_width"),
        "source_height": session.get("source_height"),
        "original_width": session.get("original_width"),
        "original_height": session.get("original_height"),
        "base_recovered": bool(session.get("base_recovered", False)),
        "source_downscaled": bool(session.get("source_downscaled", False)),
        "recovered_from_job_id": session.get("recovered_from_job_id"),
        **(
            {"source_quality": session["source_quality"]}
            if session.get("source_quality") is not None
            else {}
        ),
        "model": session["model"],
        "mode": session["mode"],
        "reference_resolution": session.get(
            "reference_resolution", DEFAULT_EDIT_RESOLUTION
        ),
        "toggles": session.get("toggles", {}),
        "output_subdir": session["output_subdir"],
        "turn_count": len(raw_turns),
        "succeeded_count": succeeded_count,
        "active_count": active_count,
        **({"latest_image": latest_image} if latest_image is not None else {}),
    }
    if include_turns:
        payload["turns"] = hydrated_turns
    return payload


class EditSessionStore(RunStore):
    """Conversational edit sessions stored transactionally alongside jobs."""

    table = "edit_sessions"
    schema = EDIT_SESSION_STORE_VERSION
    label = "edit session"
    not_found = EditSessionNotFoundError
    invalid = InvalidEditSessionRequest
    max_listed = MAX_LISTED_EDIT_SESSIONS
    retained = MAX_EDIT_SESSIONS

    @staticmethod
    def job_ids(session: dict[str, Any]) -> set[str]:
        ids: set[str] = set()
        for turn in session.get("turns") or ():
            if not isinstance(turn, dict):
                continue
            if isinstance(turn.get("job_id"), str):
                ids.add(turn["job_id"])
            for p_id in turn.get("promote_job_ids") or ():
                if isinstance(p_id, str):
                    ids.add(p_id)
        return ids

    def create(
        self,
        session: dict[str, Any],
        *,
        connection: sqlite3.Connection | None = None,
    ) -> dict[str, Any]:
        self._insert(session, connection)
        return session

    def update(
        self,
        session: dict[str, Any],
        *,
        connection: sqlite3.Connection | None = None,
    ) -> dict[str, Any]:
        encoded = self._encode(session)
        sql = "UPDATE edit_sessions SET run_json = ? WHERE run_id = ?"
        params = (encoded, session["id"])
        if connection is not None:
            cursor = connection.execute(sql, params)
            if cursor.rowcount == 0:
                raise EditSessionNotFoundError(
                    f"edit session not found: {session['id']}"
                )
            return session
        with self._lock, self._connect() as owned:
            cursor = owned.execute(sql, params)
            if cursor.rowcount == 0:
                raise EditSessionNotFoundError(
                    f"edit session not found: {session['id']}"
                )
        return session

    def delete(self, session_id: str) -> dict[str, Any]:
        with self._lock, self._connect() as connection:
            existing = self._read_for_update(connection, session_id)
            connection.execute(
                "DELETE FROM edit_sessions WHERE run_id = ?", (session_id,)
            )
        return existing

    def protected_reference_ids(self) -> set[str]:
        """Return every uploaded or intermediate reference ID pinned by stored
        edit sessions so reference-store pruning never evicts active history."""
        with self._lock, self._connect() as connection:
            rows = connection.execute("SELECT run_json FROM edit_sessions").fetchall()
        protected: set[str] = set()
        for row in rows:
            try:
                session = self._decode(row["run_json"])
            except OSError:
                continue
            src = session.get("source_reference_id")
            if isinstance(src, str):
                protected.add(src)
            for turn in session.get("turns") or ():
                if not isinstance(turn, dict):
                    continue
                for key in ("input_reference_id", "result_reference_id"):
                    val = turn.get(key)
                    if isinstance(val, str):
                        protected.add(val)
                for ref_id in turn.get("extra_reference_ids") or ():
                    if isinstance(ref_id, str):
                        protected.add(ref_id)
        return protected
