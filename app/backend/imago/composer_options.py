"""The Studio's composer options: the models, presets, limits and defaults the
service publishes, rebuilt only when the model library changes."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Collection, Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

from . import (
    blend,
    color_match,
    dlss5,
    final_cleanup,
    performance,
    planning,
    restoration,
    tiled_redraw,
    validation,
    visual_relay,
)
from .image_description import MAX_UPLOAD_BYTES as MAX_IMAGE_DESCRIPTION_BYTES, SUPPORTED_CONTENT_TYPES as IMAGE_DESCRIPTION_CONTENT_TYPES
from .backends.base import BACKEND_TOGGLES, FEATURE_SETTINGS
from .defaults import DLSS5_BRIGHT_NATURAL, PIPELINE_DEFAULTS
from .limits import (
    DEFAULT_EDIT_RESOLUTION,
    DEFAULT_REFERENCE_RESOLUTION,
    EDIT_RESOLUTION_CHOICES,
    MAX_EDIT_RESOLUTION,
    MIN_EDIT_RESOLUTION,
    ID_PATTERN,
    MAX_BATCH_JOBS,
    MAX_DECODE_VAE_ID_PARTS,
    MAX_LORA_ID_PARTS,
    MAX_LORA_STRENGTH,
    MAX_LORAS,
    MAX_MODEL_ID_LENGTH,
    MAX_MODEL_ID_PARTS,
    MAX_MULTILINE_PROMPT_BYTES,
    MAX_PROMPT_LENGTH,
    MAX_SAMPLING_STEPS,
    MAX_SEED,
    MAX_SEED_32,
    MAX_THUMBNAIL_SIDE,
    NEGATIVE_GUIDANCE_CFG,
    REFERENCE_RESOLUTION_CHOICES,
    THUMBNAIL_SIDES,
)
from .job_requests import (
    MAX_JOB_SUBDIR_CHARS,
    JobEnhancement,
)
from .evaluation_catalog import EVALUATION_SIDECAR
from .model_layout import filter_decode_vaes, parse_checkpoint_display, SEEDVR2_DIR
from .loaders import LORA_COLLECTION_MANIFEST, LORA_COLLECTION_METADATA, MODEL_SUFFIXES, available_supported_lora_collections, available_generation_models, available_models, upscale_model_scale, upscale_model_scale_hint
from .seedvr2.color_fix import COLOR_CORRECTIONS
from .profiles import enhancement_preset_options, get_base_profile
from .resolution import (
    PRESET_LONG_SIDE,
    PRESET_MULTIPLE,
    aspect_ratio_presets,
    megapixel_aspect_ratio_presets,
    resolve_dimensions,
    SEEDVR2_MULTIPLE,
)
from .recipes import RecipeStore
from .prompt_styles import MAX_PROMPT_PREFIX_LENGTH, prompt_style_options
from .validation import reference_mode_available, visual_relay_available
from .bundles import backend_for_model, declared_bundles
from .backends.registry import descriptor_for, registered_descriptors
from .planning import capabilities_for
from .workflows import available_studio_workflows
from .image_output import ALPHA_OUTPUT_FORMAT, OUTPUT_FORMATS
from .workflow_config import WorkflowConfig

logger = logging.getLogger(__name__)


_UPSCALE_MODEL_PRESENTATION = {
    "4x-UltraSharpV2_Lite.pth": {
        "label": "UltraSharp V2 Lite · Fast natural skin",
        "description": (
            "Fastest natural skin pores and crisp detail without stripes or "
            "color shift."
        ),
    },
    "2xNomosUni_esrgan_multijpg.safetensors": {
        "label": "NomosUni 2x · Fast smooth",
        "description": (
            "Native 2x upscale with smooth skin transitions and no downscale "
            "aliasing."
        ),
    },
    "4xFaceUpDAT.pth": {
        "label": "FaceUp DAT · Portrait filmic skin",
        "description": (
            "Dedicated portrait model for soft, natural filmic human skin."
        ),
    },
    "4xFaceUpSharpDAT.pth": {
        "label": "FaceUp Sharp DAT · Portrait crisp detail",
        "description": (
            "Dedicated portrait model for crisp eyelashes, hair, and fine "
            "skin pores."
        ),
    },
    "4xNomos2_hq_atd.safetensors": {
        "label": "Nomos2 HQ ATD · Clean photography",
        "description": (
            "High-fidelity clean photography and portraits with near-zero "
            "color shift."
        ),
    },
    "001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth": {
        "label": "SwinIR classical x4 · Fidelity",
        "description": (
            "Highest-fidelity reconstruction for faces, text, diagrams, "
            "and source-preserving work."
        ),
    },
    "1x-SuperScale_RPLKSR_S.safetensors": {
        "label": "SuperScale 1x · Clean clarity refiner",
        "description": (
            "Clean 1x micro-clarity refiner (~0.6s at 4K) without skin spots "
            "or grid artifacts."
        ),
    },
    "4xNomosWebPhoto_RealPLKSR.pth": {
        "label": "NomosWebPhoto · Fast photo",
        "description": (
            "Fast photographic enhancement with stronger texture changes."
        ),
    },
}

_BLEND_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "id": "fast-natural-skin",
        "label": "Fast natural skin",
        "description": "Fastest (~1s), natural skin pores, no stripes or color shift.",
        "upscale_model": "4x-UltraSharpV2_Lite.pth",
        "refiner_model": None,
    },
    {
        "id": "fast-natural-skin-refined",
        "label": "Fast natural skin + 1x clarity",
        "description": "Adds clean 1x clarity refinement (~1.6s total) without spots or grid artifacts.",
        "upscale_model": "4x-UltraSharpV2_Lite.pth",
        "refiner_model": "1x-SuperScale_RPLKSR_S.safetensors",
    },
    {
        "id": "fast-2x-smooth",
        "label": "Fast 2x smooth",
        "description": "Native 2x upscale (~0.9s) with smooth skin transitions.",
        "upscale_model": "2xNomosUni_esrgan_multijpg.safetensors",
        "refiner_model": None,
    },
    {
        "id": "portrait-filmic",
        "label": "Portrait filmic skin",
        "description": "Dedicated portrait model for soft, filmic human skin (~25s).",
        "upscale_model": "4xFaceUpDAT.pth",
        "refiner_model": None,
    },
    {
        "id": "portrait-filmic-refined",
        "label": "Portrait filmic skin + 1x clarity",
        "description": "Soft filmic portrait skin with clean 1x clarity refinement (~26s).",
        "upscale_model": "4xFaceUpDAT.pth",
        "refiner_model": "1x-SuperScale_RPLKSR_S.safetensors",
    },
    {
        "id": "portrait-crisp",
        "label": "Portrait crisp detail",
        "description": "Dedicated portrait model for crisp lashes, hair, and fine pores (~25s).",
        "upscale_model": "4xFaceUpSharpDAT.pth",
        "refiner_model": None,
    },
    {
        "id": "photo-clean-hq",
        "label": "Clean HQ photography",
        "description": "High-fidelity photography and portraits with near-zero color shift (~24s).",
        "upscale_model": "4xNomos2_hq_atd.safetensors",
        "refiner_model": None,
    },
    {
        "id": "archival-fidelity",
        "label": "Archival fidelity (SwinIR)",
        "description": "Non-GAN reconstruction for maximum source fidelity (~13s).",
        "upscale_model": "001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth",
        "refiner_model": None,
    },
    {
        "id": "nomos-web-photo",
        "label": "NomosWebPhoto · Fast photo",
        "description": "Fast photographic enhancement with stronger texture changes.",
        "upscale_model": "4xNomosWebPhoto_RealPLKSR.pth",
        "refiner_model": None,
    },
)


def _upscale_model_options(names: list[str]) -> list[dict[str, str]]:
    return [
        {
            "id": name,
            "label": _UPSCALE_MODEL_PRESENTATION.get(name, {}).get(
                "label",
                name,
            ),
            "description": _UPSCALE_MODEL_PRESENTATION.get(name, {}).get(
                "description",
                "",
            ),
        }
        for name in names
    ]


def _blend_presets(
    upscale_models: list[str],
    refiner_models: list[str],
) -> list[dict[str, Any]]:
    available = set(upscale_models)
    refiners = set(refiner_models)
    presets: list[dict[str, Any]] = []
    covered_models: set[str] = set()
    for preset in _BLEND_PRESETS:
        upscaler = preset["upscale_model"]
        refiner = preset["refiner_model"]
        if upscaler not in available:
            continue
        if refiner is not None and refiner not in refiners:
            continue
        presets.append({**preset, "mode": PIPELINE_DEFAULTS["blend_mode"]})
        if refiner is None:
            covered_models.add(upscaler)
    for name in upscale_models:
        if name in covered_models or name in refiners:
            continue
        meta = _UPSCALE_MODEL_PRESENTATION.get(name, {})
        presets.append({
            "id": name,
            "label": meta.get("label", name),
            "description": meta.get("description", ""),
            "upscale_model": name,
            "refiner_model": None,
            "mode": PIPELINE_DEFAULTS["blend_mode"],
        })
    return presets


def _refiner_models(names: list[str], model_root: str) -> list[str]:
    refiners = []
    for name in names:
        hint = upscale_model_scale_hint(name)
        if hint is not None and hint != 1:
            continue
        try:
            if upscale_model_scale(name, model_root) == 1:
                refiners.append(name)
        except (OSError, RuntimeError, ValueError, TypeError, EOFError):
            logger.warning("could not inspect upscale model scale for %s", name)
    return refiners


_SIGNATURE_SIDECARS = frozenset({
    LORA_COLLECTION_MANIFEST, LORA_COLLECTION_METADATA, EVALUATION_SIDECAR,
})


#: How long a model-library signature answers for its directories. Each
#: ``stat`` gives up the GIL, which a render holds while it launches
#: kernels, so walking ~400 files per request cost >100 ms mid-render.
_SIGNATURE_TTL_SECONDS = 2.0
_SIGNATURES: dict[tuple[str, str | None], tuple[float, tuple]] = {}
_SIGNATURES_LOCK = threading.Lock()


def peek_model_signature(model_root: str, seedvr2_dir: str | None) -> tuple | None:
    """Return the cached model-library signature if still within TTL, else ``None``."""
    key = (model_root, seedvr2_dir)
    now = time.monotonic()
    with _SIGNATURES_LOCK:
        cached = _SIGNATURES.get(key)
    if cached is not None and now - cached[0] < _SIGNATURE_TTL_SECONDS:
        return cached[1]
    return None


def _composer_model_signature(model_root: str, seedvr2_dir: str | None) -> tuple:
    """The model library's signature, walked again at most every
    :data:`_SIGNATURE_TTL_SECONDS`."""
    cached = peek_model_signature(model_root, seedvr2_dir)
    if cached is not None:
        return cached
    key = (model_root, seedvr2_dir)
    signature = _walk_model_signature(model_root, seedvr2_dir)
    with _SIGNATURES_LOCK:
        _SIGNATURES[key] = (time.monotonic(), signature)
    return signature


def _walk_model_signature(model_root: str, seedvr2_dir: str | None) -> tuple:
    """Track published model inputs without revalidating every tensor per request."""
    root = Path(model_root)
    categories = (
        "loras", "diffusion_models", "vae", "upscale_models", "text_encoders",
        "controlnet", SEEDVR2_DIR, "depth", "depth_anything", "restoration_models",
    )
    paths = [root / name for name in categories]
    if seedvr2_dir:
        paths.append(Path(seedvr2_dir).expanduser())
    signature = []
    pending = [(path, 0) for path in paths]
    while pending:
        path, depth = pending.pop()
        try:
            stat = path.stat()
        except OSError:
            signature.append((str(path), None))
            continue
        signature.append((str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        if depth >= 3 or not path.is_dir() or (depth and path.is_symlink()):
            continue
        try:
            with os.scandir(path) as entries:
                pending.extend(
                    (Path(entry.path), depth + 1) for entry in entries
                    if not entry.name.startswith(".") or entry.name in _SIGNATURE_SIDECARS
                )
        except OSError:
            continue
    return tuple(sorted(signature))


class _ModelLibraryCache:
    """Rebuild an expensive per-config value only when the model library changes.

    The key is the config plus a cheap stat signature of the model library,
    so installing or editing checkpoints, LoRAs, or their sidecars refreshes
    it. Callers share the cached value and must not modify it.
    """

    def __init__(self, build: Callable[[WorkflowConfig], dict[str, Any]]):
        self._build = build
        self._lock = threading.Lock()
        self._key: tuple | None = None
        self._value: dict[str, Any] | None = None

    def peek(self, cfg: WorkflowConfig) -> dict[str, Any] | None:
        """Return the cached value without disk I/O when the TTL signature and config match."""
        sig = peek_model_signature(cfg.model_root, cfg.seedvr2.model_dir)
        if sig is None:
            return None
        key = (repr(cfg), sig)
        with self._lock:
            if key == self._key and self._value is not None:
                return self._value
        return None

    def get(self, cfg: WorkflowConfig) -> dict[str, Any]:
        key = (repr(cfg), _composer_model_signature(cfg.model_root, cfg.seedvr2.model_dir))
        with self._lock:
            if key != self._key or self._value is None:
                self._value = self._build(cfg)
                self._key = key
            return self._value


def _range(bounds: tuple[float, float]) -> dict[str, float]:
    return {"min": bounds[0], "max": bounds[1]}


def composer_limits() -> dict[str, Any]:
    """The request bounds and choices job validation enforces, and the size
    rules of the finishing stages, published so the Studio checks a
    submission and sizes its output with the same values instead of
    restating them."""

    return {
        "max_prompt_length": MAX_PROMPT_LENGTH,
        "max_prompt_prefix_length": MAX_PROMPT_PREFIX_LENGTH,
        "max_steps": MAX_SAMPLING_STEPS,
        "max_batch_jobs": MAX_BATCH_JOBS,
        "max_loras": MAX_LORAS,
        "max_lora_strength": MAX_LORA_STRENGTH,
        "max_visual_relay_prefix_length": visual_relay.MAX_PREFIX_LENGTH,
        "max_output_subdir_length": MAX_JOB_SUBDIR_CHARS,
        "max_model_id_length": MAX_MODEL_ID_LENGTH,
        # How many "/"-separated parts each kind of model ID may have.
        "max_model_id_parts": MAX_MODEL_ID_PARTS,
        "max_lora_id_parts": MAX_LORA_ID_PARTS,
        "max_decode_vae_id_parts": MAX_DECODE_VAE_ID_PARTS,
        "output_formats": list(OUTPUT_FORMATS),
        "restoration_modes": list(restoration.MODES),
        "restoration_mode_labels": dict(restoration.MODE_LABELS),
        # The finishing stages a job's program lists and the stages its
        # timing summary shows, with their names.
        "finish_stages": dict(planning.FINISH_STAGE_LABELS),
        "timing_stages": dict(performance.STAGE_LABELS),
        # A string: JSON numbers lose precision past 2**53.
        "max_seed": str(MAX_SEED),
        "max_multiline_prompt_bytes": MAX_MULTILINE_PROMPT_BYTES,
        # The size and media types of an uploaded image: one to describe,
        # a style or structure reference.
        "max_image_upload_bytes": MAX_IMAGE_DESCRIPTION_BYTES,
        "image_upload_types": list(IMAGE_DESCRIPTION_CONTENT_TYPES),
        # The longest side GET /v1/images/{id}/thumbnail renders.
        "max_thumbnail_side": MAX_THUMBNAIL_SIDE,
        "thumbnail_sides": list(THUMBNAIL_SIDES),
        "reference_id_pattern": ID_PATTERN,
        "alpha_output_format": ALPHA_OUTPUT_FORMAT,
        "negative_guidance_cfg": NEGATIVE_GUIDANCE_CFG,
        # Chat Edit's canvas: 0 keeps the source's own size.
        "edit_resolution": {
            "default": DEFAULT_EDIT_RESOLUTION,
            "choices": list(EDIT_RESOLUTION_CHOICES),
            "min": MIN_EDIT_RESOLUTION,
            "max": MAX_EDIT_RESOLUTION,
            "multiple": validation.REFERENCE_RESOLUTION_MULTIPLE,
        },
        "toggle_labels": {name: FEATURE_SETTINGS[name].label for name in BACKEND_TOGGLES},
        "reference_resolution": {
            "default": DEFAULT_REFERENCE_RESOLUTION,
            "choices": list(REFERENCE_RESOLUTION_CHOICES),
            "min": 0,
            "max": validation.MAX_REFERENCE_RESOLUTION,
            "multiple": validation.REFERENCE_RESOLUTION_MULTIPLE,
        },
        "negative_guidance_strength": _range(validation.NEGATIVE_GUIDANCE_STRENGTH_RANGE),
        "prompt_adherence_strength": _range(validation.PROMPT_ADHERENCE_STRENGTH_RANGE),
        # The strength tested on 4096-pixel output, which the Studio recommends.
        "final_cleanup_strength": {
            **_range(final_cleanup.STRENGTH_RANGE),
            "recommended": final_cleanup.DEFAULT_STRENGTH,
        },
        "restoration_strength": _range(restoration.STRENGTH_RANGE),
        "min_dlss5_input_side": dlss5.MIN_INPUT_SIDE,
        # Keyed like the request's enhancement stages and their fields.
        "enhancement": {
            "tiled_redraw": {
                "denoise": _range(validation.TILED_REDRAW_DENOISE_RANGE),
                "cfg": {"min": validation.MIN_TILED_REDRAW_CFG},
                "traversals": list(tiled_redraw.TRAVERSALS),
            },
            "color_match": {"strength": _range(validation.COLOR_MATCH_STRENGTH_RANGE)},
            "seedvr2": {
                "seed": {"min": 0, "max": MAX_SEED_32},
                # SeedVR2 crops its output to multiples of this.
                "output_multiple": SEEDVR2_MULTIPLE,
            },
            "blend": {"factor": _range(validation.BLEND_FACTOR_RANGE)},
            "model_upscale": {
                "resolution": _range(validation.MODEL_UPSCALE_RESOLUTION_RANGE),
            },
            "dlss5": {
                "positions": list(dlss5.POSITIONS),
                "position_labels": dict(dlss5.POSITION_LABELS),
                "intensity": _range(dlss5.INTENSITY_RANGE),
                "style": {"min": min(dlss5.STYLES), "max": max(dlss5.STYLES)},
                **{name: _range(bounds) for name, bounds in dlss5.CONTROL_RANGES.items()},
                "seed": {"min": 0, "max": MAX_SEED_32},
            },
        },
    }


def generation_defaults(job_config: WorkflowConfig, recipes: RecipeStore) -> dict[str, Any]:
    """``/v1/defaults`` without its composer options: the default recipe's
    params, enhancement and output, which the Studio's form starts from."""
    default = recipes.get_default()
    output = recipes.default_output()
    # The workspace area the Studio's renders go to, as a store key prefix.
    output["root"] = f"workspaces/{Path(job_config.job_output_dir).name}/"
    params = deepcopy(default.settings["params"])
    params.setdefault("acceleration_mode", job_config.acceleration_mode)
    params.setdefault("decode_vae", job_config.decode_vae_name or job_config.vae_name)
    params.setdefault("visual_relay_mode", job_config.visual_relay_mode)
    params.setdefault("visual_relay_source_prefix", job_config.visual_relay_source_prefix)
    params.setdefault("visual_relay_target_prefix", job_config.visual_relay_target_prefix)
    return {
        "default_recipe_id": recipes.default_recipe_id,
        "original_recipe_id": recipes.original_recipe_id,
        "prompt": job_config.prompt or "",
        "params": params,
        # Every backend toggle's configured value, which a model taking a
        # toggle the default model does not starts from.
        "toggles": {toggle: getattr(job_config, toggle) for toggle in BACKEND_TOGGLES},
        # Every stored recipe carries its enhancement.
        "enhancement": deepcopy(default.settings["enhancement"]),
        "output": output,
    }


def _resolve_model_presets(
    descriptor: Any,
    installed_loras: Collection[str] | None,
) -> list[dict[str, Any]]:
    """Resolve concrete framing sizes and installed LoRA availability for
    each of ``descriptor``'s curated model presets."""
    default_multiple = (
        descriptor.size_presets.multiple
        if descriptor.size_presets is not None
        else max(PRESET_MULTIPLE, descriptor.resolution.multiple)
    )
    default_sizes = (
        megapixel_aspect_ratio_presets(
            descriptor.size_presets.megapixels,
            descriptor.size_presets.multiple,
        )
        if descriptor.size_presets is not None
        else aspect_ratio_presets(PRESET_LONG_SIDE, default_multiple)
    )
    resolved: list[dict[str, Any]] = []
    for preset in descriptor.model_presets:
        entry = preset.as_json()
        multiple = preset.size_multiple or default_multiple
        if preset.megapixels is not None:
            preset_sizes = megapixel_aspect_ratio_presets(preset.megapixels, multiple)
        elif preset.long_side is not None:
            preset_sizes = aspect_ratio_presets(preset.long_side, multiple)
        else:
            preset_sizes = None
        # Omit redundant size tables when a preset keeps the backend's default
        # resolution tier, so standard composer sizes stay authoritative.
        entry["sizes"] = None if preset_sizes == default_sizes else preset_sizes
        if preset.loras is not None and installed_loras is not None:
            available = []
            missing = []
            for item in preset.loras:
                if item.name in installed_loras:
                    available.append(item.as_json())
                else:
                    missing.append(item.name)
            entry["loras"] = available
            if missing:
                entry["missing_loras"] = missing
        resolved.append(entry)
    return resolved


def backend_family_payload(
    backend_id: str,
    *,
    decode_vaes: list[str] = (),
    installed_loras: Collection[str] | None = None,
) -> dict[str, Any]:
    """The shared descriptor and deployment-resolved capabilities for one
    backend family, published once per backend ID and referenced by every
    checkpoint of that family."""

    descriptor = descriptor_for(backend_id)
    contracts = capabilities_for(backend_id)
    exact_steps = {
        contract.exact_steps for contract in contracts.values()
        if contract.slot == "denoise"
    }
    compatible_vaes = (
        filter_decode_vaes(list(decode_vaes), descriptor.latent_arch)
        if descriptor.implements("decode_vae") and descriptor.latent_arch
        else []
    )
    payload = {
        **descriptor.as_json(),
        "model_presets": _resolve_model_presets(descriptor, installed_loras),
        "decode_vaes": compatible_vaes,
        "decode_vae_labels": {
            name: " · ".join(part for part in parse_checkpoint_display(name) if part)
            for name in compatible_vaes
        },
        "capabilities": list(contracts),
        "fixed_steps": next(iter(exact_steps)) if len(exact_steps) == 1 else None,
    }
    if descriptor.size_presets is not None:
        payload["sizes"] = megapixel_aspect_ratio_presets(
            descriptor.size_presets.megapixels, descriptor.size_presets.multiple,
        )
    return payload


def model_backend_payload(
    model: str,
    backend_id: str,
    *,
    decode_vaes: list[str] = (),
    declared_name: str | None = None,
    installed_loras: Collection[str] | None = None,
) -> dict[str, Any]:
    """Everything the Studio knows about one checkpoint: its backend
    descriptor with its presets (steps, samplers, schedulers, workflows,
    sizes). The UI never restates these."""

    descriptor = descriptor_for(backend_id)
    model_label, model_badge = parse_checkpoint_display(
        model,
        family=descriptor.family,
        declared_name=declared_name,
    )
    return {
        **backend_family_payload(
            backend_id,
            decode_vaes=decode_vaes,
            installed_loras=installed_loras,
        ),
        "model_label": model_label,
        "model_badge": model_badge,
    }


def expand_model_backends(options: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Expand normalized ``backend_families`` + per-checkpoint
    ``model_backends`` entries into full per-checkpoint descriptor dicts."""
    families = options.get("backend_families") or {}
    entries = options.get("model_backends") or {}
    expanded: dict[str, dict[str, Any]] = {}
    for model, entry in entries.items():
        backend_id = entry.get("backend_id")
        if isinstance(backend_id, str) and backend_id in families:
            expanded[model] = {
                **families[backend_id],
                "model_label": entry["model_label"],
                "model_badge": entry["model_badge"],
            }
        else:
            expanded[model] = dict(entry)
    return expanded


def build_lora_collections(cfg: WorkflowConfig) -> dict[str, Any]:
    """Return the supported public LoRA collections installed for ``cfg``."""
    return {
        "lora_collections": available_supported_lora_collections(cfg.model_root),
    }


def _enhancement_presets(cfg: WorkflowConfig) -> list[dict[str, Any]]:
    """Each enhancement preset with its resolved settings, and the sizes of
    its base profile where it names one."""
    presets = []
    for option in enhancement_preset_options():
        public_option = {key: value for key, value in option.items() if key != "base_profile"}
        if isinstance(base_profile_name := option.get("base_profile"), str):
            values = get_base_profile(base_profile_name).values
            sizes = []
            for size in aspect_ratio_presets():
                width, height = resolve_dimensions(
                    str(size["ratio"]), float(values["megapixels"]), int(values["multiple-of"]),
                )
                sizes.append({**size, "width": width, "height": height})
            public_option["sizes"] = sizes
        settings = JobEnhancement.from_json({"preset": option["id"], "revision": option["revision"]}, cfg)
        presets.append({**public_option, "settings": settings.as_json()})
    return presets


def _seedvr2_models(cfg: WorkflowConfig) -> list[str]:
    """The SeedVR2 DiT checkpoints installed (its VAE excluded)."""
    directory = Path(cfg.seedvr2.model_dir or Path(cfg.model_root) / SEEDVR2_DIR).expanduser()
    try:
        return sorted(
            (
                entry.name
                for entry in directory.iterdir()
                if entry.is_file()
                and entry.suffix.lower() in MODEL_SUFFIXES
                and not entry.name.startswith(".")
                and "vae" not in entry.name.casefold()
            ),
            key=str.casefold,
        )
    except OSError:
        return []


def _declared_modes() -> tuple[dict[str, list], dict[str, tuple[str, str]], dict[str, tuple[str, str]]]:
    """The reference modes the models declare by task, the structure-control
    variants and the visual relay modes, each in declaration order."""
    modes_by_task: dict[str, list] = {}
    structure_variants: dict[str, tuple[str, str]] = {}
    relay_modes: dict[str, tuple[str, str]] = {}
    for descriptor in registered_descriptors():
        for mode in descriptor.reference_modes:
            modes_by_task.setdefault(mode.task, []).append(mode)
            if mode.task == "structure_control":
                for variant in mode.variants:
                    structure_variants.setdefault(variant, mode.variant_text.get(variant, (variant, "")))
        for mode, declared in descriptor.visual_relay_modes.items():
            relay_modes.setdefault(mode, (declared.label, declared.description))
    return modes_by_task, structure_variants, relay_modes


def build_composer_options(
    cfg: WorkflowConfig,
    *,
    lora_collections: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Describe what this deployment can actually offer a composer.

    Framings, checkpoints, and adapters are all deployment-specific, so the
    interface reads them from the service rather than hard-coding a list that
    silently drifts from the installed model library. Per-family backend
    descriptors are emitted once under ``backend_families`` and referenced by
    thin per-checkpoint entries in ``model_backends``; public LoRA catalogs
    are served separately by ``GET /v1/loras``.
    """
    resolved_loras = (
        lora_collections
        if lora_collections is not None
        else available_supported_lora_collections(cfg.model_root)
    )
    installed_loras = frozenset(
        item["path"]
        for collection in resolved_loras
        for item in collection.get("items", ())
        if isinstance(item.get("path"), str)
    )
    diffusion_models = available_generation_models(cfg.model_root)

    family_order = {
        family: index
        for index, family in enumerate(dict.fromkeys(d.family for d in registered_descriptors()))
    }

    declared_names = {bundle.model: bundle.name for bundle in declared_bundles()}
    decode_vaes = available_models("vae", cfg.model_root)
    backend_ids = {model: backend_for_model(cfg.model_root, model) for model in diffusion_models}
    backend_families = {
        backend_id: backend_family_payload(
            backend_id,
            decode_vaes=decode_vaes,
            installed_loras=installed_loras,
        )
        for backend_id in dict.fromkeys(backend_ids.values())
    }
    model_entries: dict[str, dict[str, str]] = {}
    expanded_backends: dict[str, dict[str, Any]] = {}
    for model in diffusion_models:
        backend_id = backend_ids[model]
        family = backend_families[backend_id]
        model_label, model_badge = parse_checkpoint_display(
            model,
            family=family["family"],
            declared_name=declared_names.get(model),
        )
        model_entries[model] = {
            "backend_id": backend_id,
            "model_label": model_label,
            "model_badge": model_badge,
        }
        expanded_backends[model] = {
            **family,
            "model_label": model_label,
            "model_badge": model_badge,
        }
    diffusion_models = sorted(
        diffusion_models,
        key=lambda m: (
            family_order.get(expanded_backends[m]["family"], len(family_order)),
            expanded_backends[m]["model_label"].casefold(),
            m.casefold(),
        ),
    )
    model_entries = {model: model_entries[model] for model in diffusion_models}
    def reference_models(task: str, variant: str = "") -> list[str]:
        """Models whose declared ``task`` reference mode (and variant) this
        deployment can render."""
        found = []
        for model in diffusion_models:
            mode = next(
                (m for m in descriptor_for(backend_ids[model]).reference_modes if m.task == task),
                None,
            )
            if mode is None or variant not in (mode.variants or ("",)):
                continue
            if reference_mode_available(cfg, model, mode, variant):
                found.append(model)
        return found

    def relay_models(mode: str) -> list[str]:
        return [model for model in diffusion_models if visual_relay_available(cfg, model, mode)]

    modes_by_task, structure_variants, relay_modes = _declared_modes()
    structure_control_models_by_mode = {
        variant: reference_models("structure_control", variant) for variant in structure_variants
    }
    structure_control_models = sorted(
        {model for models in structure_control_models_by_mode.values() for model in models},
        key=diffusion_models.index,
    )
    visual_relay_models_by_mode = {mode: relay_models(mode) for mode in relay_modes}
    upscale_models = available_models("upscale_models", cfg.model_root)
    style_ref_available = bool(reference_models("style_reference"))
    # Option ranges come from the reference modes the models declare.
    style_roles = [mode.roles[0] for mode in modes_by_task.get("style_reference", ())]
    structure_modes = modes_by_task.get("structure_control", [])
    guidance_available = bool(
        structure_control_models
        or style_ref_available
        or any(visual_relay_models_by_mode.values())
    )
    studio_workflows = available_studio_workflows(
        diffusion_models,
        expanded_backends,
        guidance_available=guidance_available,
    )
    return {
        "limits": composer_limits(),
        "sizes": aspect_ratio_presets(),
        "models": diffusion_models,
        "backend_families": backend_families,
        "model_backends": model_entries,
        "workflows": studio_workflows,
        "prompt_styles": prompt_style_options(),
        "decode_vaes": decode_vaes,
        "style_reference": {
            "available": style_ref_available,
            "min_images": min((role.min for role in style_roles), default=1),
            "max_images": max((role.max for role in style_roles), default=1),
            "max_upload_bytes": MAX_IMAGE_DESCRIPTION_BYTES,
        },
        "structure_control": {
            "available": bool(structure_control_models),
            "compatible_models": structure_control_models,
            "modes": [
                {
                    "id": variant,
                    "label": label,
                    "description": description,
                    "available": bool(structure_control_models_by_mode[variant]),
                    "compatible_models": structure_control_models_by_mode[variant],
                }
                for variant, (label, description) in structure_variants.items()
            ],
            "default_mode": next(iter(structure_variants), None),
            "default_strength": WorkflowConfig.reference_strength,
            "min_strength": min((mode.strength[0] for mode in structure_modes), default=1.0),
            "max_strength": max((mode.strength[1] for mode in structure_modes), default=1.0),
            "max_upload_bytes": MAX_IMAGE_DESCRIPTION_BYTES,
        },
        "visual_relay_modes": [
            {
                "id": "off",
                "label": "Off",
                "description": "Generate the requested image directly.",
                "available": True,
            },
            *(
                {
                    "id": mode,
                    "label": label,
                    "description": description,
                    "available": bool(visual_relay_models_by_mode[mode]),
                    "compatible_models": visual_relay_models_by_mode[mode],
                }
                for mode, (label, description) in relay_modes.items()
            ),
        ],
        "visual_relay_presets": {
            "source": [
                preset.as_json()
                for preset in visual_relay.SOURCE_PRESETS
            ],
            "target": [
                preset.as_json()
                for preset in visual_relay.TARGET_PRESETS
            ],
        },
        "enhancement": {
            "presets": _enhancement_presets(cfg),
            "refinement_models": (refinement_models := [
                model
                for model in diffusion_models
                if "refine" in expanded_backends[model]["tasks"]
            ]),
            "upscale_models": upscale_models,
            "upscale_model_options": _upscale_model_options(upscale_models),
            "refiner_models": (refiner_models := _refiner_models(upscale_models, cfg.model_root)),
            "blend_presets": _blend_presets(upscale_models, refiner_models),
            "seedvr2_models": _seedvr2_models(cfg),
            # What some redraw model takes; each model's own lists are in
            # model_backends, and validation holds a redraw to its model's.
            "samplers": sorted({name for model in refinement_models for name in expanded_backends[model]["samplers"]}),
            "schedulers": sorted({name for model in refinement_models for name in expanded_backends[model]["schedulers"]}),
            "color_match_methods": list(color_match.METHODS),
            "color_corrections": list(COLOR_CORRECTIONS),
            "blend_modes": list(blend.MODES),
            "dlss5_bright_natural": dict(DLSS5_BRIGHT_NATURAL),
        },
    }
