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

import functools
import io
import secrets
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Sequence

from PIL import Image, ImageOps, UnidentifiedImageError

from .storage import outputs as storage_outputs
from .backends.base import BackendDescriptor, ReferenceMode

from .bundles import descriptor_for_model
from .prompt_tokens import render_prompt_tokens
from .fields import bool_field, int_field, reference_id_field, text_field, utc_now
from .image_output import ALPHA_OUTPUT_FORMAT
from .image_quality import analyze_image_quality
from .jobs import (
    JobNotCancellableError,
    JobNotFoundError,
    SubmittedJob,
    SubmittedJobQueue,
    promotion_request,
)
from .limits import (
    DEFAULT_EDIT_RESOLUTION,
    MAX_EDIT_RESOLUTION,
    MAX_PROMPT_LENGTH,
    MAX_SEED as MAX_JOB_SEED,
    MIN_EDIT_RESOLUTION,
)
from .metadata import read_generation_manifest
from .output_paths import EDIT_OUTPUT_DIRECTORY
from .run_store import EntryRunStore, entry_view
from .snapback import describe_mask_region
from .validation import REFERENCE_RESOLUTION_MULTIPLE, reference_mode_available

if TYPE_CHECKING:
    from .identity_references import IdentityReferenceStore
    from .image_catalog import ImageCatalog
    from .workflow_config import WorkflowConfig

EDIT_SESSION_STORE_VERSION = 1

MAX_EDIT_SESSIONS = 100
MAX_LISTED_EDIT_SESSIONS = 60
MAX_SESSION_TITLE = 80
MAX_TURNS_PER_SESSION = 80
#: Oversized photos (for example 4K images without a saved draft base) are
#: Lanczos-downscaled to this longest side so every conversational edit turn
#: stays fast and sharp while final 4K promotion handles high-res output.
MAX_EDIT_BASE_SIDE = 2048
#: Maximum lineage hops walked when searching for a pre-upscale draft PNG.
_MAX_RECOVERY_HOPS = 4


class InvalidEditSessionRequest(ValueError):
    """Raised when an edit-session create, turn, or promote request is invalid."""


class EditSessionNotFoundError(KeyError):
    """Raised when a requested edit session or turn does not exist."""


_text = functools.partial(text_field, error=InvalidEditSessionRequest)
_bool = functools.partial(bool_field, error=InvalidEditSessionRequest)
_int = functools.partial(int_field, error=InvalidEditSessionRequest)


_reference_id = functools.partial(reference_id_field, error=InvalidEditSessionRequest)


def _image_dimensions(data: bytes) -> tuple[int, int]:
    try:
        with Image.open(io.BytesIO(data)) as img:
            transposed = ImageOps.exif_transpose(img)
            return int(transposed.width), int(transposed.height)
    except (OSError, UnidentifiedImageError) as exc:
        raise InvalidEditSessionRequest(
            f"source image could not be decoded: {exc}"
        ) from exc


def _edit_modes_for_descriptor(
    descriptor: BackendDescriptor,
    model: str,
    base_config: WorkflowConfig,
) -> list[ReferenceMode]:
    """``model``'s edit reference modes this deployment can render."""
    return [
        mode for mode in descriptor.reference_modes
        if mode.task == "edit" and reference_mode_available(base_config, model, mode)
    ]


def _descriptor_for_model(model: str, base_config: WorkflowConfig) -> BackendDescriptor:
    descriptor = descriptor_for_model(base_config.model_root, model)
    if descriptor is None:
        raise InvalidEditSessionRequest(f"model {model!r} is not recognized by any installed backend")
    return descriptor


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
        return model, descriptor, next((m for m in modes if m.free_form), modes[0])

    candidates: list[str] = []
    if installed_models:
        candidates.extend(installed_models)
    if base_config.dit_model_name and base_config.dit_model_name not in candidates:
        candidates.insert(0, base_config.dit_model_name)

    # Prefer models supporting the requested mode (or a free-form edit by
    # default). Among exact-mode matches, prefer vision-conditioned backends so
    # open-ended conversational edits preserve multi-subject and semantic
    # grounding best.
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
        exact = (
            next((m for m in modes if m.id == mode_filter), None) if mode_filter is not None
            else next((m for m in modes if m.free_form), None)
        )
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

    tokens: dict[str, str] = {"source": ref_mode.cite(1, "the source image")}
    for idx in range(1, total_refs + 1):
        tokens[f"ref{idx}"] = ref_mode.cite(idx, f"reference {idx}")

    return render_prompt_tokens(instruction, tokens)


def _assign_role_images(
    ref_mode: ReferenceMode,
    source_ref_id: str,
    extra_ref_ids: Sequence[str],
) -> dict[str, list[str]]:
    """Map the primary canvas + optional extra references into the backend's
    declared non-mask :class:`ReferenceMode` roles."""
    non_mask_roles = ref_mode.image_roles
    if not non_mask_roles:
        raise InvalidEditSessionRequest(
            f"edit mode {ref_mode.id!r} declares no image roles"
        )
    primary = non_mask_roles[0]
    role_images: dict[str, list[str]] = {primary.role: [source_ref_id]}
    if not extra_ref_ids:
        return role_images

    # Extras fill the second image role (e.g. "reference"), or else the
    # source's own role when it takes several images (e.g. "style").
    target = non_mask_roles[1] if len(non_mask_roles) >= 2 else primary
    budget = target.max if target is not primary else primary.max - 1
    if len(extra_ref_ids) > budget:
        raise InvalidEditSessionRequest(
            f"edit mode {ref_mode.id!r} accepts at most {budget} extra reference(s)"
        )
    role_images.setdefault(target.role, []).extend(extra_ref_ids)
    return role_images


def _recover_pre_upscale_base(
    image: bytes,
    *,
    submitted_jobs: SubmittedJobQueue,
    base_config: WorkflowConfig,
) -> tuple[bytes, str] | None:
    """Walk up to ``_MAX_RECOVERY_HOPS`` of ``promoted_from`` lineage on
    ``image``; if an intact pre-upscale draft is still in the store, return
    ``(draft_bytes, draft_job_id)``."""
    store, area = storage_outputs.target(base_config.job_output_dir)
    current = image
    seen_jobs: set[str] = set()
    for _ in range(_MAX_RECOVERY_HOPS):
        try:
            manifest = read_generation_manifest(current)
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
        candidate = parent_job.result_paths[0]
        if not candidate.startswith(area):
            return None
        try:
            with store.open(candidate) as stream:
                current = stream.read_all()
        except FileNotFoundError:
            return None
        if parent_job.config_snapshot and parent_job.config_snapshot.get("draft"):
            return current, promoted_from
    return None


def _analyze_image_quality(
    data: bytes,
    *,
    source_size: tuple[int, int] | None = None,
    resized: bool = False,
) -> dict[str, Any]:
    with Image.open(io.BytesIO(data)) as opened:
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
        source_bytes = catalog.read_image_bytes(record)
        original_width, original_height = _image_dimensions(source_bytes)
        inferred_title = Path(record.name).stem[:MAX_SESSION_TITLE] or "Edit session"
        recovered = _recover_pre_upscale_base(
            source_bytes,
            submitted_jobs=submitted_jobs,
            base_config=base_config,
        )
        if recovered is not None:
            draft_bytes, draft_job_id = recovered
            stored = identity_references.put_image(draft_bytes, "source", max_side=MAX_EDIT_BASE_SIDE)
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
            stored = identity_references.put_image(source_bytes, "source", max_side=MAX_EDIT_BASE_SIDE)
            source_ref_id = stored.reference_id
            source_width, source_height = stored.width, stored.height
            source_downscaled = (
                source_width != original_width or source_height != original_height
            )
            source_quality = dict(stored.quality) if stored.quality is not None else None
    else:
        source_ref_id = _reference_id(raw_ref_id, "source_reference_id")
        ref_bytes = identity_references.resolve(source_ref_id).read_bytes()
        original_width, original_height = _image_dimensions(ref_bytes)
        if max(original_width, original_height) > MAX_EDIT_BASE_SIDE:
            stored = identity_references.put_image(ref_bytes, "source", max_side=MAX_EDIT_BASE_SIDE)
            source_ref_id = stored.reference_id
            source_width, source_height = stored.width, stored.height
            source_downscaled = (
                source_width != original_width or source_height != original_height
            )
            source_quality = dict(stored.quality) if stored.quality is not None else None
        else:
            source_width, source_height = original_width, original_height
            source_quality = _analyze_image_quality(
                ref_bytes,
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
    toggles = descriptor.toggle_settings(None, payload.get("toggles"), field="toggles", error=InvalidEditSessionRequest)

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
        "mask_reference_id",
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
    turns = [dict(t) for t in session["turns"]]
    if len(turns) >= MAX_TURNS_PER_SESSION:
        raise InvalidEditSessionRequest(
            f"edit session reached the limit of {MAX_TURNS_PER_SESSION} turns"
        )

    model, descriptor, ref_mode = _resolve_model_and_mode(
        base_config,
        requested_model=payload.get("model", session["model"]),
        requested_mode=payload.get("mode", session["mode"]),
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
    # The parent's base output, newly stored as a reference for later turns.
    parent_result_reference_id: str | None = None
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
        cached_ref = parent["result_reference_id"]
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
            output_key = parent_job.result_paths[0]
            store, area = storage_outputs.target(base_config.job_output_dir)
            try:
                if not output_key.startswith(area):
                    raise FileNotFoundError(output_key)
                with store.open(output_key) as stream:
                    output_bytes = stream.read_all()
            except FileNotFoundError:
                raise InvalidEditSessionRequest("parent turn image is no longer in storage") from None
            stored = identity_references.put_image(output_bytes, "source", max_side=MAX_EDIT_BASE_SIDE)
            input_ref_id = stored.reference_id
            parent_result_reference_id = input_ref_id

    raw_extra = payload.get("extra_reference_ids") or []
    if not isinstance(raw_extra, list):
        raise InvalidEditSessionRequest("extra_reference_ids must be a list")
    extra_ref_ids: list[str] = []
    for idx, item in enumerate(raw_extra):
        ref_id = _reference_id(item, f"extra_reference_ids[{idx}]")
        if ref_id == input_ref_id or ref_id in extra_ref_ids:
            continue
        identity_references.resolve(ref_id)
        extra_ref_ids.append(ref_id)

    role_images = _assign_role_images(ref_mode, input_ref_id, extra_ref_ids)
    total_refs = sum(len(ids) for ids in role_images.values())
    compiled_prompt = _compile_chat_prompt(instruction, ref_mode, total_refs)

    mask_reference_id: str | None = None
    composite_mask_id: str | None = None
    raw_mask = payload.get("mask_reference_id")
    if raw_mask is not None and str(raw_mask).strip():
        mask_reference_id = _reference_id(raw_mask, "mask_reference_id")
        mask_path = identity_references.resolve(mask_reference_id)
        native_mask_role = next((r for r in ref_mode.roles if r.mask), None)
        if native_mask_role is not None:
            role_images[native_mask_role.role] = [mask_reference_id]
        else:
            composite_mask_id = mask_reference_id
            region_hint = describe_mask_region(mask_path)
            if region_hint:
                compiled_prompt = (
                    f"{compiled_prompt}\n{region_hint}"
                    if compiled_prompt
                    else region_hint
                )

    reference_resolution = _normalize_resolution(
        payload.get("reference_resolution"),
        session["reference_resolution"],
    )
    toggles = descriptor.toggle_settings(
        session["toggles"], payload.get("toggles"), field="toggles", error=InvalidEditSessionRequest,
    )

    raw_seed = payload.get("seed")
    if raw_seed is not None:
        seed = _int(raw_seed, "seed", minimum=0, maximum=MAX_JOB_SEED)
    else:
        seed = secrets.randbelow(MAX_JOB_SEED + 1)

    steps: int | None = None
    if payload.get("steps") is not None:
        # Bounds are the job's: the model's step range and canvas limits.
        steps = _int(payload["steps"], "steps")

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
            params["width"] = _int(width, "width")
        if height is not None:
            params["height"] = _int(height, "height")

    ref_payload: dict[str, Any] = {
        "mode": ref_mode.id,
        "images": role_images,
        **({"edit_mask": composite_mask_id} if composite_mask_id is not None else {}),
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
        "mask_reference_id": mask_reference_id,
        "result_reference_id": None,
        "job_id": None,
        "promote_job_ids": [],
        "created_at": utc_now(),
    }

    def appended(current: dict[str, Any] | None, staged: Sequence[SubmittedJob]) -> dict[str, Any]:
        turns = [dict(t) for t in current["turns"]]
        if len(turns) >= MAX_TURNS_PER_SESSION:
            raise InvalidEditSessionRequest(
                f"edit session reached the limit of {MAX_TURNS_PER_SESSION} turns"
            )
        if parent_result_reference_id is not None:
            for turn in turns:
                if turn.get("id") == parent_turn_id:
                    turn["result_reference_id"] = parent_result_reference_id
        turn_record["index"] = max((int(t.get("index", -1)) for t in turns), default=-1) + 1
        turn_record["job_id"] = staged[0].job_id
        return {
            **current,
            "updated_at": utc_now(),
            "model": model,
            "mode": ref_mode.id,
            "reference_resolution": reference_resolution,
            "toggles": toggles,
            "turns": [*turns, turn_record],
        }

    updated_session, _jobs = sessions.submit(
        submitted_jobs, [job_request], base_config,
        run_id=session_id, mutate=appended, identity_resolver=identity_references.resolve,
    )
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
    turn = next((t for t in session["turns"] if t.get("id") == turn_id), None)
    if turn is None:
        raise EditSessionNotFoundError(f"edit turn not found: {turn_id}")

    job_id = turn.get("job_id")
    if not isinstance(job_id, str):
        raise InvalidEditSessionRequest("turn has no job to promote")
    try:
        original = submitted_jobs.get(job_id)
    except JobNotFoundError:
        raise InvalidEditSessionRequest("turn job is no longer available") from None
    req = promotion_request(
        original, subdir=str(session["output_subdir"]), enhancement=payload.get("enhancement"),
    )

    def promoted(current: dict[str, Any] | None, staged: Sequence[SubmittedJob]) -> dict[str, Any]:
        turns = [
            {**t, "promote_job_ids": [*t["promote_job_ids"], staged[0].job_id]} if t.get("id") == turn_id else t
            for t in current["turns"]
        ]
        return {**current, "updated_at": utc_now(), "turns": turns}

    updated_session, staged = sessions.submit(
        submitted_jobs, [req], base_config, run_id=session_id, mutate=promoted,
    )
    return updated_session, staged[0]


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
    turns = session["turns"]
    target = next((t for t in turns if t.get("id") == turn_id), None)
    if target is None:
        raise EditSessionNotFoundError(f"edit turn not found: {turn_id}")

    retry_payload: dict[str, Any] = {
        "instruction": target.get("instruction", ""),
        "parent_turn_id": target["parent_turn_id"],
        "extra_reference_ids": list(target["extra_reference_ids"]),
        **(
            {"mask_reference_id": target["mask_reference_id"]}
            if target.get("mask_reference_id")
            else {}
        ),
        "model": payload.get("model", target["model"]),
        "mode": target["mode"],
        "reference_resolution": target["reference_resolution"],
        "toggles": dict(target["toggles"]),
        "draft": target["draft"],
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


def rename_edit_session(
    session_id: str,
    payload: object,
    *,
    sessions: EditSessionStore,
) -> dict[str, Any]:
    """Update the display title of an existing edit session."""
    if not isinstance(payload, Mapping) or set(payload) != {"title"}:
        raise InvalidEditSessionRequest("edit session update requires only a title")
    title = _text(payload["title"], "title", MAX_SESSION_TITLE)
    return sessions.modify(
        session_id,
        lambda current: {
            **current,
            "title": title,
            "updated_at": utc_now(),
        },
    )


def delete_edit_turn(
    session_id: str,
    turn_id: str,
    *,
    sessions: EditSessionStore,
    submitted_jobs: SubmittedJobQueue,
) -> dict[str, Any]:
    """Remove a single edit turn from ``session_id``, cancelling any queued
    jobs it owns and re-parenting direct child turns to its parent."""
    session = sessions.get(session_id)
    initial_target = next((t for t in session["turns"] if t.get("id") == turn_id), None)
    if initial_target is None:
        raise EditSessionNotFoundError(f"edit turn not found: {turn_id}")

    def _turn_job_ids(turn: Mapping[str, Any]) -> list[str]:
        ids: list[str] = []
        job_id = turn.get("job_id")
        if isinstance(job_id, str) and job_id:
            ids.append(job_id)
        for pid in turn.get("promote_job_ids") or ():
            if isinstance(pid, str) and pid:
                ids.append(pid)
        return ids

    def _cancel_queued(job_ids: Iterable[str]) -> None:
        for jid in job_ids:
            try:
                submitted_jobs.cancel(jid)
            except (JobNotFoundError, JobNotCancellableError):
                pass

    _cancel_queued(_turn_job_ids(initial_target))
    extra_job_ids: list[str] = []

    def _remove(current: dict[str, Any]) -> dict[str, Any]:
        turns = list(current["turns"])
        target = next((t for t in turns if t.get("id") == turn_id), None)
        if target is None:
            raise EditSessionNotFoundError(f"edit turn not found: {turn_id}")
        extra_job_ids.extend(_turn_job_ids(target))
        fallback_parent = target.get("parent_turn_id")
        remaining: list[dict[str, Any]] = []
        for turn in turns:
            if turn.get("id") == turn_id:
                continue
            updated = dict(turn)
            if updated.get("parent_turn_id") == turn_id:
                updated["parent_turn_id"] = fallback_parent
            if updated.get("retried_from_turn_id") == turn_id:
                updated["retried_from_turn_id"] = None
            remaining.append(updated)
        return {
            **current,
            "updated_at": utc_now(),
            "turns": remaining,
        }

    updated_session = sessions.modify(session_id, _remove)
    _cancel_queued(extra_job_ids)
    return updated_session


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
    raw_turns = session["turns"]
    chain_depths = _turn_chain_depths(raw_turns)
    active_count = 0
    succeeded_count = 0
    hydrated_turns: list[dict[str, Any]] = []
    latest_image: dict[str, Any] | None = None

    for turn in raw_turns:
        view = entry_view(turn, jobs_by_id, image_lookup, draft=turn["draft"])
        state = view["state"]
        if state in {"queued", "running"}:
            active_count += 1
        elif state == "succeeded":
            succeeded_count += 1
        active_count += sum(job["state"] in {"queued", "running"} for job in view["promoted_jobs"])
        for output in view["outputs"]:
            if "image" in output:
                latest_image = output["image"]

        if include_turns:
            hydrated_turns.append(
                {
                    "id": turn["id"],
                    "index": turn["index"],
                    "parent_turn_id": turn["parent_turn_id"],
                    "retried_from_turn_id": turn["retried_from_turn_id"],
                    "chain_depth": chain_depths.get(str(turn["id"]), 1),
                    "instruction": turn["instruction"],
                    "compiled_prompt": turn["compiled_prompt"],
                    "model": turn["model"],
                    "mode": turn["mode"],
                    "reference_resolution": turn["reference_resolution"],
                    "steps": turn["steps"],
                    "seed": turn["seed"],
                    "toggles": turn["toggles"],
                    "draft": view["draft"],
                    "input_reference_id": turn["input_reference_id"],
                    "extra_reference_ids": list(turn["extra_reference_ids"]),
                    "mask_reference_id": turn.get("mask_reference_id"),
                    "result_reference_id": turn["result_reference_id"],
                    "job_id": turn.get("job_id"),
                    "state": state,
                    "error": view["error"],
                    "created_at": turn["created_at"],
                    "finished_at": view["finished_at"],
                    "outputs": view["outputs"],
                    "promoted_jobs": view["promoted_jobs"],
                }
            )

    payload: dict[str, Any] = {
        "id": session["id"],
        "title": session["title"],
        "created_at": session["created_at"],
        "updated_at": session["updated_at"],
        "source_reference_id": session["source_reference_id"],
        "source_image_id": session["source_image_id"],
        "source_width": session["source_width"],
        "source_height": session["source_height"],
        "original_width": session["original_width"],
        "original_height": session["original_height"],
        "base_recovered": session["base_recovered"],
        "source_downscaled": session["source_downscaled"],
        "recovered_from_job_id": session["recovered_from_job_id"],
        **(
            {"source_quality": session["source_quality"]}
            if session.get("source_quality") is not None
            else {}
        ),
        "model": session["model"],
        "mode": session["mode"],
        "reference_resolution": session["reference_resolution"],
        "toggles": session["toggles"],
        "output_subdir": session["output_subdir"],
        "turn_count": len(raw_turns),
        "succeeded_count": succeeded_count,
        "active_count": active_count,
        **({"latest_image": latest_image} if latest_image is not None else {}),
    }
    if include_turns:
        payload["turns"] = hydrated_turns
    return payload


class EditSessionStore(EntryRunStore):
    """Conversational edit sessions stored transactionally alongside jobs."""

    table = "edit_sessions"
    schema = EDIT_SESSION_STORE_VERSION
    label = "edit session"
    not_found = EditSessionNotFoundError
    invalid = InvalidEditSessionRequest
    max_listed = MAX_LISTED_EDIT_SESSIONS
    retained = MAX_EDIT_SESSIONS
    entries = "turns"
    output_directory = EDIT_OUTPUT_DIRECTORY

    @staticmethod
    def reference_ids(run: dict[str, Any]) -> Iterable[str]:
        """The session's source and every turn's input, result, mask, and extra
        references, so pruning never evicts active history."""
        yield run["source_reference_id"]
        for turn in run["turns"]:
            yield from (
                turn[key]
                for key in ("input_reference_id", "result_reference_id", "mask_reference_id")
                if turn.get(key)
            )
            yield from turn["extra_reference_ids"]
