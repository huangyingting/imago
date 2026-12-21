"""Local HTTP monitoring and generated-image management."""

from __future__ import annotations

import gzip
import ipaddress
import json
import logging
import os
import re
import secrets
import shutil
import socket
import sqlite3
import tempfile
import threading
import time
import zipfile
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import cached_property
from hashlib import blake2b
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable
from urllib.parse import parse_qs, quote, urlsplit

from PIL import Image, ImageOps, UnidentifiedImageError

from . import blend, color_match, performance, sampling, visual_relay
from .config import prune_recipe_generation_settings
from .comparisons import (
    ComparisonNotFoundError,
    ComparisonReviewConflictError,
    ComparisonStore,
    InvalidComparisonRequest,
    attach_job_ids,
    comparison_export_json,
    comparison_export_markdown,
    comparison_options,
    comparison_review_summary,
    comparison_summary,
    plan_comparison,
    preview_comparison,
)
from .deployment import (
    DEPLOYMENT_JOURNAL_ENV,
    DEPLOYMENT_MARKER_ENV,
    deployment_marker_phase as _deployment_marker_phase,
    deployment_transaction_active,
)
from .output_paths import (
    COMPARISON_OUTPUT_DIRECTORY,
    comparison_run_id_from_subdir,
)
from .events import (
    Event,
    EventHub,
    SubscriberLimitError,
    encode as encode_event,
)
from .favorites import FavoriteStore
from .image_catalog_index import GalleryIndex
from .image_description import (
    CONTENT_TYPES_BY_FORMAT as IMAGE_DESCRIPTION_FORMATS,
    MAX_UPLOAD_BYTES as MAX_IMAGE_DESCRIPTION_BYTES,
    SUPPORTED_CONTENT_TYPES as IMAGE_DESCRIPTION_CONTENT_TYPES,
    ImageDescription,
    InvalidImageDescription,
)
from .identity_references import (
    IdentityReferenceStore,
    InvalidIdentityReference,
)
from .jobs import (
    InvalidJobRequest,
    JobEnhancement,
    JobNotCancellableError,
    JobNotFoundError,
    SubmittedJobQueue,
    SubmittedJobSchemaError,
)
from .labels import (
    DEFAULT_BATCH_SIZE,
    InvalidLabelRequest,
    Label,
    LabelStore,
    select_batch,
)
from .evaluations import EVALUATION_SIDECAR
from .loaders import (
    LORA_COLLECTION_MANIFEST,
    LORA_COLLECTION_METADATA,
    available_supported_lora_collections,
    available_generation_models,
    available_models,
    upscale_model_scale,
    upscale_model_scale_hint,
)
from .metadata import manifest_from_image, read_generation_manifest
from .profiles import enhancement_preset_options, get_base_profile
from .resolution import (
    aspect_ratio_presets,
    megapixel_aspect_ratio_presets,
    resolve_dimensions,
)
from .recipes import (
    Recipe,
    RecipeStore,
    InvalidRecipeRequest,
    ProtectedRecipeError,
    RecipeNotFoundError,
)
from .validation import (
    identity_edit_models_available,
    style_reference_models_available,
    structure_control_models_available,
    visual_relay_models_available,
)

if TYPE_CHECKING:
    from .workflow import OutputWriter, WorkflowConfig

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
IMAGE_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 200
# Smaller JSON bodies fit a TCP window; compressing them only adds latency.
JSON_GZIP_MIN_BYTES = 1_024
DEFAULT_THUMBNAIL_SIDE = 512
MAX_THUMBNAIL_SIDE = 1024
LABEL_THUMBNAIL_WORKERS = 4
# The kernel accept queue. The stdlib default of 5 is far below what a gallery
# page opens at once, and the overflow is dropped rather than refused, costing
# the client a full SYN-retransmission timeout.
LISTEN_BACKLOG = 128
# Sides warmed in the background as soon as an image is published, so a gallery
# tile is served from cache instead of paying for a decode of the original.
WARM_THUMBNAIL_SIDES = (256, 512)
THUMBNAIL_WARM_WORKERS = 2
THUMBNAIL_ENCODE_WORKERS = 4
# WebP effort. 4 encodes a 512px tile in roughly half the time of 6 and costs
# about three percent more bytes, which is the better trade for a gallery that
# renders dozens of tiles at once.
THUMBNAIL_WEBP_METHOD = 4
THUMBNAIL_WEBP_QUALITY = 85
THUMBNAIL_FILE_PATTERN = re.compile(
    r"(?P<image_id>[0-9a-f]{32})-(?P<revision>[0-9a-f]{24}|[0-9]+-[0-9]+-[0-9]+)-"
    r"(?P<side>[1-9][0-9]{0,3})\.webp"
)
THUMBNAIL_TEMP_PATTERN = re.compile(
    r"\.[0-9a-f]{32}-(?:[0-9a-f]{24}|[0-9]+-[0-9]+-[0-9]+)-"
    r"(?P<side>[1-9][0-9]{0,3})-[a-z0-9_]{8}\.webp"
)
THUMBNAIL_TEMP_MAX_AGE = 3600
# A full walk stats every file under both roots, so repeat reads inside this
# window reuse the previous scan. Writes through the API bypass it, and a miss
# always forces a fresh walk, so a newly rendered image is never hidden.
RECONCILE_INTERVAL_SECONDS = 1.0
MAX_IMAGE_SEARCH_LENGTH = 256
MAX_CACHED_MANIFESTS = 128
# Versioned original URLs may be reused briefly without a round trip.
IMAGE_CACHE_CONTROL = "private, max-age=300"
THUMBNAIL_CACHE_CONTROL = "private, max-age=31536000, immutable"
MAX_JOB_REQUEST_BYTES = 64 * 1024
# A 32-case review can contain 68,000 Unicode characters of valid notes.
MAX_COMPARISON_REVIEW_REQUEST_BYTES = 512 * 1024
# Bulk gallery actions are interactive, so they are bounded to what a reader
# can plausibly curate in one pass rather than to the whole catalog.
MAX_BULK_IMAGE_IDS = 500
MAX_ARCHIVE_BYTES = 1024 * 1024 * 1024
MAX_EVENT_STREAMS = 8
EVENT_HEARTBEAT_SECONDS = 15.0
HTTP_SOCKET_TIMEOUT_SECONDS = 120.0
EVENT_RETRY_MS = 3_000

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
            "Clean 1x micro-clarity refiner (~1.7s at 4K) without skin spots "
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
        presets.append(dict(preset))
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


def _composer_model_signature(model_root: str, seedvr2_dir: str | None) -> tuple:
    """Track published model inputs without revalidating every tensor per request."""
    root = Path(model_root)
    categories = (
        "loras", "diffusion_models", "vae", "upscale_models", "text_encoders",
        "controlnet", "SEEDVR2", "depth", "depth_anything", "restoration_models",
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
    it. Callers receive private copies.
    """

    def __init__(self, build: Callable[[WorkflowConfig], dict[str, Any]]):
        self._build = build
        self._lock = threading.Lock()
        self._key: tuple | None = None
        self._value: dict[str, Any] | None = None

    def get(self, cfg: WorkflowConfig) -> dict[str, Any]:
        key = (repr(cfg), _composer_model_signature(cfg.model_root, cfg.seedvr2.model_dir))
        with self._lock:
            if key != self._key or self._value is None:
                self._value = self._build(cfg)
                self._key = key
            return deepcopy(self._value)


def model_backend_payload(
    model: str,
    backend_id: str,
    *,
    decode_vaes: list[str] = (),
    declared_name: str | None = None,
) -> dict[str, Any]:
    """Everything the Studio knows about one checkpoint: its backend
    descriptor plus the presets (steps, samplers, schedulers, workflows) of
    the checkpoint's own sampling profile. The UI never restates these."""
    from .backends.descriptors import composer_for_model
    from .backends.registry import descriptor_for
    from .model_layout import FAMILY_LABELS, filter_decode_vaes, parse_checkpoint_display
    from .planning import capabilities_for

    descriptor = descriptor_for(backend_id)
    contracts = capabilities_for(backend_id)
    sampling_profile = descriptor.sampling_profile
    profile = sampling_profile(model, "standard") if sampling_profile else None
    if profile is not None:
        # A checkpoint offers the denoise programs of its own profiles.
        selected_denoise = {
            f"denoise.{sampling_profile(model, workflow).program_id}"
            for workflow in descriptor.sampling_workflows
        }
        contracts = {
            capability_id: contract
            for capability_id, contract in contracts.items()
            if contract.slot != "denoise" or capability_id in selected_denoise
        }
    exact_steps = {
        contract.exact_steps for contract in contracts.values()
        if contract.slot == "denoise"
    }
    model_label, model_badge = parse_checkpoint_display(
        model,
        family=descriptor.family,
        declared_name=declared_name,
    )
    payload = {
        **descriptor.as_json(),
        "model_label": model_label,
        "model_badge": model_badge,
        "family_label": FAMILY_LABELS.get(descriptor.family, descriptor.display_name),
        "decode_vaes": (
            filter_decode_vaes(list(decode_vaes), descriptor.latent_arch)
            if "decode_vae" in descriptor.backend_params and descriptor.latent_arch
            else []
        ),
        "composer": composer_for_model(descriptor, model),
        "capabilities": list(contracts),
        "fixed_steps": next(iter(exact_steps)) if len(exact_steps) == 1 else None,
    }
    if profile is not None:
        payload.update(
            sampling_profile=profile.profile_id,
            default_steps=profile.steps,
            default_cfg=profile.cfg,
            default_sampler=profile.sampler,
            default_scheduler=profile.scheduler,
            fixed_steps=profile.steps if profile.fixed_steps else None,
            sizes=megapixel_aspect_ratio_presets(profile.megapixels, profile.multiple),
        )
    return payload


def _composer_options(cfg: WorkflowConfig) -> dict[str, Any]:
    """Describe what this deployment can actually offer a composer.

    Framings, checkpoints, and adapters are all deployment-specific, so the
    interface reads them from the service rather than hard-coding a list that
    silently drifts from the installed model library. The identity-edit
    adapter is withheld: ``resolve_loras`` attaches it on its own whenever edit
    mode is active and drops any manual copy, so offering it as a style
    adapter would only invite a selection the pipeline overrides.
    """
    lora_collections = available_supported_lora_collections(cfg.model_root)
    presets = []
    for option in enhancement_preset_options():
        base_profile_name = option.get("base_profile")
        public_option = {
            key: value
            for key, value in option.items()
            if key != "base_profile"
        }
        if isinstance(base_profile_name, str):
            base_profile = get_base_profile(base_profile_name)
            base_sizes = []
            for size in aspect_ratio_presets():
                width, height = resolve_dimensions(
                    str(size["ratio"]),
                    float(base_profile.values["megapixels"]),
                    int(base_profile.values["multiple-of"]),
                )
                base_sizes.append({**size, "width": width, "height": height})
            public_option["sizes"] = base_sizes
        settings = JobEnhancement.from_json(
            {
                "preset": option["id"],
                "revision": option["revision"],
            },
            cfg,
        )
        presets.append({**public_option, "settings": settings.as_json()})
    seedvr2_dir = Path(
        cfg.seedvr2.model_dir or Path(cfg.model_root) / "SEEDVR2"
    ).expanduser()
    try:
        seedvr2_models = sorted(
            (
                entry.name
                for entry in seedvr2_dir.iterdir()
                if entry.is_file()
                and entry.suffix.lower()
                in {".safetensors", ".sft", ".ckpt", ".pth"}
                and not entry.name.startswith(".")
                and "vae" not in entry.name.casefold()
            ),
            key=str.casefold,
        )
    except OSError:
        seedvr2_models = []
    diffusion_models = available_generation_models(cfg.model_root)
    from .bundles import backend_for_model, declared_bundles
    from .model_layout import FAMILY_ORDER

    declared_names = {bundle.model: bundle.name for bundle in declared_bundles()}
    decode_vaes = available_models("vae", cfg.model_root)
    model_backends = {
        model: model_backend_payload(
            model,
            backend_for_model(cfg.model_root, model),
            decode_vaes=decode_vaes,
            declared_name=declared_names.get(model),
        )
        for model in diffusion_models
    }
    diffusion_models = sorted(
        diffusion_models,
        key=lambda m: (
            FAMILY_ORDER.get(model_backends[m]["family"], 99),
            model_backends[m]["model_label"].casefold(),
            m.casefold(),
        ),
    )
    structure_control_models_by_mode = {
        mode: [
            model
            for model in diffusion_models
            if structure_control_models_available(
                replace(cfg, dit_model_name=model),
                mode,
            )
        ]
        for mode in ("fast", "fidelity")
    }
    structure_control_models = structure_control_models_by_mode["fast"]
    visual_relay_models_by_mode = {
        mode: [
            model
            for model in diffusion_models
            if visual_relay_models_available(
                replace(cfg, dit_model_name=model),
                mode,
            )
        ]
        for mode in ("fast", "fidelity")
    }
    upscale_models = available_models(
        "upscale_models",
        cfg.model_root,
    )
    identity_available = identity_edit_models_available(cfg)
    style_ref_available = style_reference_models_available(cfg)
    guidance_available = bool(
        structure_control_models
        or style_ref_available
        or visual_relay_models_by_mode["fast"]
        or visual_relay_models_by_mode["fidelity"]
    )
    from .prompt_styles import prompt_style_options
    from .workflows import available_studio_workflows
    studio_workflows = available_studio_workflows(
        diffusion_models,
        model_backends,
        identity_available=identity_available,
        guidance_available=guidance_available,
    )
    return {
        "sizes": aspect_ratio_presets(),
        "models": diffusion_models,
        "model_backends": model_backends,
        "workflows": studio_workflows,
        "prompt_styles": prompt_style_options(),
        "decode_vaes": decode_vaes,
        "lora_collections": lora_collections,
        "identity_edit": {
            "available": identity_available,
            "sizes": aspect_ratio_presets(long_side=1_408),
            "max_upload_bytes": MAX_IMAGE_DESCRIPTION_BYTES,
        },
        "style_reference": {
            "available": style_ref_available,
            "min_images": 1,
            "max_images": 2,
            "max_upload_bytes": MAX_IMAGE_DESCRIPTION_BYTES,
        },
        "structure_control": {
            "available": bool(structure_control_models),
            "compatible_models": structure_control_models,
            "modes": [
                {
                    "id": "fast",
                    "label": "Fast",
                    "description": (
                        "Preserve composition and pose with visual grounding "
                        "and Depth."
                    ),
                    "available": bool(
                        structure_control_models_by_mode["fast"]
                    ),
                    "compatible_models": (
                        structure_control_models_by_mode["fast"]
                    ),
                },
                {
                    "id": "fidelity",
                    "label": "High fidelity",
                    "description": (
                        "Also use Identity guidance and a clean source latent "
                        "to retain the subject more closely."
                    ),
                    "available": bool(
                        structure_control_models_by_mode["fidelity"]
                    ),
                    "compatible_models": (
                        structure_control_models_by_mode["fidelity"]
                    ),
                },
            ],
            "types": [
                {
                    "id": "depth",
                    "label": "Depth",
                    "description": (
                        "Preserve the uploaded image's spatial structure "
                        "while generating from the prompt."
                    ),
                },
            ],
            "default_type": "depth",
            "default_mode": "fast",
            "default_strength": 1.0,
            "min_strength": 0.01,
            "max_strength": 2.0,
            "max_upload_bytes": MAX_IMAGE_DESCRIPTION_BYTES,
        },
        "visual_relay_modes": [
            {
                "id": "off",
                "label": "Off",
                "description": "Generate the requested image directly.",
                "available": True,
            },
            {
                "id": "fast",
                "label": "Fast",
                "description": (
                    "Translate a flat source through grounded reference and Depth."
                ),
                "available": bool(visual_relay_models_by_mode["fast"]),
                "compatible_models": visual_relay_models_by_mode["fast"],
            },
            {
                "id": "fidelity",
                "label": "Fidelity",
                "description": (
                    "Add Identity and a 1024 clean-latent reference for stronger "
                    "expression and pose fidelity."
                ),
                "available": bool(
                    visual_relay_models_by_mode["fidelity"]
                ),
                "compatible_models": (
                    visual_relay_models_by_mode["fidelity"]
                ),
            },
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
        "program_preview": True,
        "enhancement": {
            "presets": presets,
            "refinement_models": [
                model
                for model in diffusion_models
                if "refine" in model_backends[model]["tasks"]
            ],
            "upscale_models": upscale_models,
            "upscale_model_options": _upscale_model_options(upscale_models),
            "refiner_models": (refiner_models := _refiner_models(upscale_models, cfg.model_root)),
            "blend_presets": _blend_presets(upscale_models, refiner_models),
            "seedvr2_models": seedvr2_models,
            "samplers": sorted(sampling.SAMPLERS),
            "schedulers": sorted(sampling.SCHEDULERS),
            "color_match_methods": list(color_match.METHODS),
            "color_corrections": ["none", "wavelet", "adain", "lab"],
            "blend_modes": list(blend.MODES),
        },
    }

UI_ROOT = Path(__file__).with_name("web").resolve()
UI_CONTENT_TYPES = {
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".map": "application/json; charset=utf-8",
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".webp": "image/webp",
    ".webmanifest": "application/manifest+json",
    ".woff2": "font/woff2",
}


class ImageNotFoundError(FileNotFoundError):
    """Raised when an image ID is absent from the current output catalog."""


class InvalidImageRequest(ValueError):
    """Raised when an image API request is malformed."""


class GenerationDataNotFoundError(LookupError):
    """Raised when an image has no embedded imago manifest."""


class InvalidGenerationDataError(ValueError):
    """Raised when embedded imago metadata is invalid or unsupported."""


class _ThumbnailBudget:
    """Share decode capacity across HTTP, label, and background workers."""

    def __init__(self, workers: int = THUMBNAIL_ENCODE_WORKERS):
        self._condition = threading.Condition()
        self._workers = workers
        self._active = 0
        self._waiting = [0, 0, 0]
        self._priorities: dict[str, int] = {}
        self._queued: dict[object, int] = {}

    def promote(self, key: str, priority: int) -> None:
        with self._condition:
            self._priorities[key] = min(
                priority, self._priorities.get(key, priority),
            )
            previous = self._queued.get(key)
            if previous is not None and priority < previous:
                self._waiting[previous] -= 1
                self._waiting[priority] += 1
                self._queued[key] = priority
                self._condition.notify_all()

    def forget(self, key: str) -> None:
        with self._condition:
            self._priorities.pop(key, None)

    @contextmanager
    def acquire(self, priority: int, key: str | None = None):
        ticket = key if key is not None else object()
        with self._condition:
            priority = self._priorities.get(key, priority)
            self._queued[ticket] = priority
            self._waiting[priority] += 1
            self._condition.notify_all()
            try:
                while (
                    self._active >= self._workers
                    or any(self._waiting[:self._queued[ticket]])
                ):
                    self._condition.wait()
                self._active += 1
            finally:
                self._waiting[self._queued.pop(ticket)] -= 1
                self._condition.notify_all()
        try:
            yield
        finally:
            with self._condition:
                self._active -= 1
                self._condition.notify_all()


def _deployment_active(
    marker: Path | None,
    journal: Path | None = None,
) -> bool:
    return (
        _deployment_marker_phase(marker) is not None
        or deployment_transaction_active(journal)
    )


@dataclass(frozen=True)
class ImageRecord:
    image_id: str
    origin: str
    relative_path: str
    path: Path
    width: int
    height: int
    image_format: str
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int

    @cached_property
    def revision(self) -> str:
        """Short token that changes whenever the file on disk changes."""
        identity = (
            f"{self.device:x}-{self.inode:x}-{self.mtime_ns:x}-"
            f"{self.ctime_ns:x}-{self.size:x}"
        )
        return blake2b(identity.encode(), digest_size=12).hexdigest()

    def as_json(self, *, favorite: bool | None = None) -> dict[str, Any]:
        seconds, nanoseconds = divmod(self.mtime_ns, 1_000_000_000)
        modified = (
            datetime.fromtimestamp(seconds, tz=timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%S"
            )
            + f".{nanoseconds:09d}+00:00"
        )
        base = f"/v1/images/{self.image_id}"
        payload: dict[str, Any] = {
            "id": self.image_id,
            "revision": self.revision,
            "origin": self.origin,
            "path": self.relative_path,
            "width": self.width,
            "height": self.height,
            "format": self.image_format.lower(),
            "size": self.size,
            "modified_at": modified,
            "urls": {
                "image": f"{base}?rev={quote(self.revision, safe='')}",
                "thumbnail": f"{base}/thumbnail",
                "generation_data": f"{base}/generation-data",
            },
        }
        # Callers without a favourites store omit the key entirely rather than
        # asserting a default the record cannot know.
        if favorite is not None:
            payload["favorite"] = favorite
        return payload


class ImageCatalog:
    """Filesystem-backed catalog restricted to configured output roots."""

    def __init__(
        self,
        output_dir: str | os.PathLike,
        state_dir: str | os.PathLike,
        job_output_dir: str | os.PathLike | None = None,
        idle_output_dir: str | os.PathLike | None = None,
    ):
        self.output_root = Path(output_dir).expanduser().resolve()
        self.output_roots = {"source": self.output_root}
        for origin, configured_root in (
            ("job", job_output_dir),
            ("idle", idle_output_dir),
        ):
            if configured_root is None:
                continue
            root = Path(configured_root).expanduser().resolve()
            for existing_origin, existing_root in self.output_roots.items():
                if (
                    root == existing_root
                    or root.is_relative_to(existing_root)
                    or existing_root.is_relative_to(root)
                ):
                    raise ValueError(
                        f"{existing_origin} and {origin} output roots must be "
                        "separate, non-overlapping directories"
                    )
            self.output_roots[origin] = root
        self.thumbnail_root = (
            Path(state_dir).expanduser().resolve() / "thumbnails"
        )
        self._records: dict[str, ImageRecord] = {}
        self._lock = threading.RLock()
        self._reconcile_lock = threading.Lock()
        self._generation = 0
        self._mutations: dict[str, int] = {}
        self._invalidations = 0
        self._ordered_records: tuple[ImageRecord, ...] | None = None
        self._ordered_positions: dict[str, int] = {}
        self._gallery_records: tuple[ImageRecord, ...] | None = None
        self._gallery_positions: dict[str, int] = {}
        self._manifest_cache: OrderedDict[
            str, tuple[str, dict[str, Any] | None, str | None]
        ] = OrderedDict()
        # Encoding must not run under the catalog lock, so each thumbnail gets
        # its own gate: concurrent requests for different images proceed in
        # parallel while requests for the same one wait instead of duplicating
        # the work.
        self._thumbnail_gates: dict[str, tuple[threading.Lock, list[int]]] = {}
        self._gate_lock = threading.Lock()
        self._thumbnail_budget = _ThumbnailBudget()
        # New/replaced records extract metadata from the header already opened
        # for dimensions. Searches then operate on revision-keyed documents.
        self._search_documents: dict[str, tuple[str, str]] = {}
        self._search_index_lock = threading.Lock()
        try:
            self._index: GalleryIndex | None = GalleryIndex(state_dir)
            for row in self._index.load():
                root = self.output_roots.get(row["origin"])
                relative = Path(row["relative"])
                if root is None or relative.is_absolute() or ".." in relative.parts or not relative.parts:
                    continue
                record = ImageRecord(
                    row["id"], row["origin"], row["relative"], root / relative,
                    row["width"], row["height"], row["format"], row["device"],
                    row["inode"], row["size"], row["mtime"], row["ctime"],
                )
                if record.revision != row["revision"]:
                    continue
                self._records[record.image_id] = record
                if row["document"] is not None:
                    self._search_documents[record.image_id] = (record.revision, row["document"])
        except (OSError, sqlite3.Error) as exc:
            self._index = None
            logger.warning("gallery index unavailable; filesystem reconciliation remains authoritative: %s", exc)
        self._reconciled_at = 0.0
        self._direct_update_at = 0.0
        self._scan_incomplete = False
        self._thumbnail_cleanup_lock = threading.Lock()
        # Tiles are warmed off the request path, so a freshly rendered image is
        # already cached by the time the gallery asks for it. Workers are
        # daemon threads that exit once the queue drains, so no catalog leaves
        # a pool behind for the life of the process.
        self._warm_queue: deque[str] = deque()
        self._backfill_queue: Iterable[str] = iter(())
        self._backfill_pending = False
        self._warming: set[str] = set()
        self._warm_workers = 0
        self._warm_lock = threading.Lock()

    def warm_thumbnails(
        self, image_ids: Iterable[str], *, backfill: bool = False,
    ) -> None:
        """Queue background encoding for images that have no cached tiles.

        Generating a tile on first request costs about 90 ms, which a gallery
        page pays for every visible image at once. Doing it when the image is
        published moves that cost off the read path entirely.
        """
        with self._warm_lock:
            if backfill:
                # Only active backfill items enter the work queue. Published
                # outputs can jump ahead of the rest of this lazy iterator.
                self._backfill_queue = iter(image_ids)
                self._backfill_pending = True
            else:
                for image_id in dict.fromkeys(image_ids):
                    if image_id in self._warming:
                        continue
                    self._warming.add(image_id)
                    self._warm_queue.append(image_id)
            starting = min(
                THUMBNAIL_WARM_WORKERS - self._warm_workers,
                THUMBNAIL_WARM_WORKERS
                if self._backfill_pending else len(self._warm_queue),
            )
            self._warm_workers += max(0, starting)
        for _ in range(max(0, starting)):
            threading.Thread(
                target=self._warm_loop,
                name="thumbnail-warm",
                daemon=True,
            ).start()

    def _warm_loop(self) -> None:
        while True:
            with self._warm_lock:
                priority = 1
                if self._warm_queue:
                    image_id = self._warm_queue.popleft()
                else:
                    priority = 2
                    image_id = next(self._backfill_queue, None)
                    if image_id is None:
                        self._backfill_pending = False
                        self._warm_workers -= 1
                        return
                    if image_id in self._warming:
                        continue
                    self._warming.add(image_id)
            try:
                # Largest first: the smaller sides then downscale the tile this
                # produced instead of decoding the original again.
                for side in sorted(WARM_THUMBNAIL_SIDES, reverse=True):
                    self.thumbnail(image_id, side, _priority=priority)
            except (ImageNotFoundError, InvalidImageRequest, OSError) as exc:
                logger.debug(
                    "thumbnail warm skipped for %s: %s", image_id, exc
                )
            except Exception:
                logger.exception("thumbnail warm failed for %s", image_id)
            finally:
                with self._warm_lock:
                    self._warming.discard(image_id)

    def warm_missing_thumbnails(self) -> int:
        """Queue every catalogued image that has no cached gallery tile.

        Warming on publish only covers images rendered from now on, so an
        existing library would still pay a decode per tile the first time it
        is scrolled. Returns the number of images queued.
        """
        try:
            self.reconcile(max_age=RECONCILE_INTERVAL_SECONDS)
        except OSError:
            logger.debug("thumbnail backfill skipped: catalog walk failed")
            return 0
        if not self._scan_incomplete:
            try:
                removed = self.prune_thumbnails()
                if removed:
                    logger.info("removed %d orphaned or obsolete thumbnails", removed)
            except OSError:
                logger.exception("thumbnail cache cleanup failed")
        records = self._gallery_snapshot()
        largest = max(WARM_THUMBNAIL_SIDES)
        pending = [
            record.image_id
            for record in records
            if not self._thumbnail_path(record, largest).is_file()
        ]
        if pending:
            logger.info("warming %d missing thumbnail sets", len(pending))
            self.warm_thumbnails(pending, backfill=True)
        return len(pending)

    def wait_for_thumbnail_warm(self, timeout: float = 30.0) -> bool:
        """Block until queued warming finishes. Returns False on timeout."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._warm_lock:
                if not self._warming and not self._backfill_pending:
                    return True
            time.sleep(0.01)
        with self._warm_lock:
            return not self._warming and not self._backfill_pending

    def close(self) -> None:
        """Drop queued warming; running workers finish their current tile."""
        with self._warm_lock:
            for image_id in self._warm_queue:
                self._warming.discard(image_id)
            self._warm_queue.clear()
            self._backfill_queue = iter(())
            self._backfill_pending = False

    def _sync_index(self, records: Iterable[ImageRecord], removed: Iterable[str] = ()) -> None:
        if self._index is None:
            return
        rows = []
        for record in records:
            with self._lock:
                document = self._search_documents.get(record.image_id)
            rows.append((record.image_id, record.revision, record.origin, record.relative_path,
                         record.width, record.height, record.image_format, record.device,
                         record.inode, record.size, record.mtime_ns, record.ctime_ns,
                         document[1] if document is not None and document[0] == record.revision else None))
        try:
            self._index.update(rows, removed)
        except (OSError, sqlite3.Error) as exc:
            logger.warning("could not update gallery index; filesystem reconciliation remains authoritative: %s", exc)

    @staticmethod
    def _image_id(relative_path: str, origin: str = "source") -> str:
        identity = (
            relative_path
            if origin == "source"
            else f"{origin}\0{relative_path}"
        )
        return blake2b(identity.encode(), digest_size=16).hexdigest()

    @staticmethod
    def _safe_file(file: Path, root: Path) -> Path | None:
        try:
            if file.is_symlink() or not file.is_file():
                return None
            resolved = file.resolve()
            resolved.relative_to(root)
        except (OSError, ValueError):
            return None
        return resolved

    def _record(
        self,
        origin: str,
        root: Path,
        file: Path,
        previous: ImageRecord | None,
        scanned_stat: os.stat_result | None = None,
    ) -> ImageRecord | None:
        if (
            scanned_stat is not None
            and previous is not None
            and previous.path == file
            and self._same_stat(previous, scanned_stat)
        ):
            return previous
        safe = self._safe_file(file, root)
        if safe is None:
            return None
        try:
            relative = safe.relative_to(root)
        except ValueError:
            return None
        if any(part.startswith(".") for part in relative.parts):
            return None
        relative_path = relative.as_posix()
        try:
            stat = safe.stat()
        except OSError:
            return None
        if (
            previous is not None
            and previous.origin == origin
            and previous.relative_path == relative_path
            and self._same_stat(previous, stat)
        ):
            return previous
        try:
            with Image.open(safe) as image:
                width, height = image.size
                image_format = image.format
                try:
                    manifest = manifest_from_image(image)
                    metadata_error = None
                except (OSError, ValueError) as exc:
                    manifest = None
                    metadata_error = str(exc)
                    logger.warning(
                        "could not index image metadata for %s: %s",
                        safe, exc,
                    )
        except (OSError, UnidentifiedImageError):
            return None
        if (
            image_format not in {"PNG", "JPEG", "WEBP"}
            or width < 1
            or height < 1
        ):
            return None
        record = ImageRecord(
            image_id=self._image_id(relative_path, origin),
            origin=origin,
            relative_path=relative_path,
            path=safe,
            width=width,
            height=height,
            image_format=image_format,
            device=stat.st_dev,
            inode=stat.st_ino,
            size=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            ctime_ns=stat.st_ctime_ns,
        )
        try:
            if not self._same_stat(record, safe.stat()):
                return None
        except OSError:
            return None
        with self._lock:
            current = self._records.get(record.image_id)
            if current is previous:
                self._cache_manifest(record, manifest, metadata_error)
        return record

    @staticmethod
    def _same_stat(record: ImageRecord, stat: os.stat_result) -> bool:
        return (
            record.device == stat.st_dev
            and record.inode == stat.st_ino
            and record.size == stat.st_size
            and record.mtime_ns == stat.st_mtime_ns
            and record.ctime_ns == stat.st_ctime_ns
        )

    def _image_files(self, root: Path):
        pending = [root]
        while pending:
            directory = pending.pop()
            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        if entry.name.startswith("."):
                            continue
                        file = directory / entry.name
                        if file == self.thumbnail_root:
                            continue
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                pending.append(file)
                            elif (
                                file.suffix.lower() in IMAGE_SUFFIXES
                                and entry.is_file(follow_symlinks=False)
                            ):
                                yield file, entry.stat(follow_symlinks=False)
                        except (FileNotFoundError, NotADirectoryError):
                            continue
                        except PermissionError as exc:
                            self._scan_incomplete = True
                            logger.warning(
                                "catalog skipped inaccessible entry %s: %s",
                                file, exc,
                            )
            except (FileNotFoundError, NotADirectoryError):
                if directory in self.output_roots.values():
                    self._scan_incomplete = True
                continue
            except PermissionError as exc:
                self._scan_incomplete = True
                logger.warning(
                    "catalog skipped inaccessible directory %s: %s",
                    directory, exc,
                )

    def _changed_locked(self, image_id: str | None = None) -> None:
        self._generation += 1
        if image_id is not None:
            self._mutations[image_id] = self._generation
        self._ordered_records = None
        self._ordered_positions = {}
        self._gallery_records = None
        self._gallery_positions = {}

    def _ordered_snapshot(self) -> tuple[ImageRecord, ...]:
        with self._lock:
            if self._ordered_records is not None:
                return self._ordered_records
            generation = self._generation
            records = tuple(self._records.values())
        ordered = tuple(sorted(
            records,
            key=lambda item: (item.mtime_ns, item.origin, item.relative_path),
            reverse=True,
        ))
        positions = {record.image_id: index for index, record in enumerate(ordered)}
        gallery = tuple(
            record for record in ordered if self._visible_in_gallery(record)
        )
        gallery_positions = {
            record.image_id: index for index, record in enumerate(gallery)
        }
        with self._lock:
            if generation == self._generation:
                self._ordered_records = ordered
                self._ordered_positions = positions
                self._gallery_records = gallery
                self._gallery_positions = gallery_positions
        return ordered

    def _gallery_snapshot(self) -> tuple[ImageRecord, ...]:
        with self._lock:
            cached = self._gallery_records
        if cached is not None:
            return cached
        ordered = self._ordered_snapshot()
        with self._lock:
            cached = self._gallery_records
        if cached is not None:
            return cached
        return tuple(
            record for record in ordered if self._visible_in_gallery(record)
        )

    @staticmethod
    def _visible_in_gallery(record: ImageRecord) -> bool:
        return not (
            record.origin == "job"
            and comparison_run_id_from_subdir(record.relative_path) is not None
        )

    def _fresh_locked(self, max_age: float) -> bool:
        updated = max(self._reconciled_at, self._direct_update_at)
        return max_age > 0 and updated > 0 and time.monotonic() - updated < max_age

    def reconcile(self, *, max_age: float = 0.0) -> None:
        """Refresh the catalog and discard files removed outside the API.

        `max_age` reuses a scan younger than that many seconds; the default of
        zero always walks the filesystem.
        """
        with self._lock:
            if self._fresh_locked(max_age):
                return
        with self._reconcile_lock:
            with self._lock:
                if self._fresh_locked(max_age):
                    return
                before = dict(self._records)
                generation = self._generation
                invalidations = self._invalidations
            discovered: dict[str, ImageRecord] = {}
            self._scan_incomplete = False
            for origin, root in self.output_roots.items():
                for file, stat in self._image_files(root):
                    relative_hint = file.relative_to(root).as_posix()
                    image_id = self._image_id(relative_hint, origin)
                    record = self._record(
                        origin,
                        root,
                        file,
                        before.get(image_id),
                        stat,
                    )
                    if record is None:
                        continue
                    existing = discovered.get(record.image_id)
                    if (
                        existing is not None
                        and (
                            existing.origin != record.origin
                            or existing.relative_path != record.relative_path
                        )
                    ):
                        logger.error(
                            "image ID collision between %s and %s",
                            existing.path,
                            record.path,
                        )
                        continue
                    discovered[record.image_id] = record
            with self._lock:
                tombstones: set[str] = set()
                if generation != self._generation:
                    # API writes win over a scan that started before them,
                    # including tombstones represented by a removed record.
                    for image_id, changed in self._mutations.items():
                        if changed <= generation:
                            continue
                        current = self._records.get(image_id)
                        if current is None:
                            discovered.pop(image_id, None)
                            tombstones.add(image_id)
                        else:
                            discovered[image_id] = current
                if self._scan_incomplete:
                    # Preserve previously known records when parts of the tree
                    # were temporarily unreadable; wait for a complete scan to
                    # confirm deletions.
                    for image_id, record in before.items():
                        if image_id not in discovered and image_id not in tombstones:
                            discovered[image_id] = record
                obsolete = {
                    image_id
                    for image_id, record in self._records.items()
                    if record is not discovered.get(image_id)
                } | tombstones
                if self._records != discovered:
                    self._records = discovered
                    self._changed_locked()
                self._reconciled_at = (
                    time.monotonic()
                    if invalidations == self._invalidations and not self._scan_incomplete
                    else 0.0
                )
                self._mutations.clear()
                changed = [record for key, record in discovered.items() if before.get(key) is not record]
                removed_ids = obsolete - set(discovered)
                for image_id in obsolete:
                    current = discovered.get(image_id)
                    for cache in (self._search_documents, self._manifest_cache):
                        cached = cache.get(image_id)
                        if cached is not None and (
                            current is None or cached[0] != current.revision
                        ):
                            cache.pop(image_id, None)
            self._sync_index(changed, removed_ids)
            self._remove_thumbnails_many(obsolete)

    def invalidate(self) -> None:
        """Force the next listing to walk the filesystem again."""
        with self._lock:
            self._invalidations += 1
            self._generation += 1
            self._reconciled_at = 0.0
            self._direct_update_at = 0.0

    def register_output_paths(self, output_paths: Iterable[str]) -> bool:
        """Publish completed workflow outputs without a full catalog walk.

        The catalog is already authoritative for service writes. Updating the
        handful of completed paths directly keeps the image event's first-page
        refresh fast while periodic reconciliation still catches external
        filesystem changes.
        """
        published: list[str] = []
        indexed: list[ImageRecord] = []
        obsolete: set[str] = set()
        with self._lock:
            had_snapshot = self._reconciled_at > 0.0
            complete = True
            roots = tuple(self.output_roots.items())
            for output_path in dict.fromkeys(output_paths):
                try:
                    target = Path(output_path).expanduser().resolve()
                except (OSError, RuntimeError, ValueError):
                    complete = False
                    continue
                location: tuple[str, Path] | None = None
                for origin, root in roots:
                    try:
                        target.relative_to(root)
                    except ValueError:
                        continue
                    location = (origin, root)
                    break
                if location is None:
                    complete = False
                    continue
                origin, root = location
                relative_hint = target.relative_to(root).as_posix()
                image_id = self._image_id(relative_hint, origin)
                previous = self._records.get(image_id)
                record = self._record(
                    origin,
                    root,
                    target,
                    previous,
                )
                if record is None:
                    complete = False
                    continue
                if (
                    previous is not None
                    and previous.revision != record.revision
                ):
                    obsolete.add(record.image_id)
                if previous is not record:
                    self._changed_locked(record.image_id)
                self._records[record.image_id] = record
                indexed.append(record)
                if self._visible_in_gallery(record):
                    published.append(record.image_id)
            if complete and had_snapshot:
                self._direct_update_at = time.monotonic()
            elif not complete:
                self._invalidations += 1
                self._generation += 1
                self._reconciled_at = 0.0
                self._direct_update_at = 0.0
        # Encoding must never hold the catalog lock.
        self._sync_index(indexed)
        self._remove_thumbnails_many(obsolete)
        if published:
            self.warm_thumbnails(published)
        return complete

    def list(
        self,
        *,
        limit: int = DEFAULT_PAGE_SIZE,
        cursor: str | None = None,
    ) -> tuple[list[ImageRecord], str | None]:
        page, next_cursor, _total = self.search(
            limit=limit,
            cursor=cursor,
        )
        return page, next_cursor

    @staticmethod
    def _metadata_search_fields(manifest: dict[str, Any]) -> list[str]:
        fields: list[str] = []
        prompt = manifest.get("prompt")
        if isinstance(prompt, dict):
            for key in ("positive", "rendered_positive", "negative"):
                value = prompt.get(key)
                if isinstance(value, str):
                    fields.append(value)
        models = manifest.get("models")
        if isinstance(models, dict):
            for key in (
                "diffusion",
                "text_encoder",
                "vae",
                "decode_vae",
                "tiled_redraw_upscaler",
                "blend_upscaler",
                "blend_refiner",
                "seedvr2_dit",
                "seedvr2_vae",
            ):
                value = models.get(key)
                if isinstance(value, str):
                    fields.append(value)
            loras = models.get("loras")
            if isinstance(loras, list):
                for lora in loras:
                    if not isinstance(lora, dict):
                        continue
                    name = lora.get("name")
                    if isinstance(name, str):
                        fields.append(name)
        return fields

    def _document_for_record(
        self, record: ImageRecord, manifest: dict[str, Any] | None,
    ) -> str:
        fields = [
            record.relative_path,
            record.image_format,
            record.origin,
            {
                "source": "source",
                "job": "studio",
                "idle": "idle",
            }[record.origin],
            f"{record.width}x{record.height}",
        ]
        if manifest is not None:
            fields.extend(self._metadata_search_fields(manifest))
        return "\n".join(fields).casefold()

    def _cache_manifest(
        self,
        record: ImageRecord,
        manifest: dict[str, Any] | None,
        error: str | None = None,
    ) -> None:
        self._manifest_cache[record.image_id] = (
            record.revision, manifest, error,
        )
        self._manifest_cache.move_to_end(record.image_id)
        while len(self._manifest_cache) > MAX_CACHED_MANIFESTS:
            self._manifest_cache.popitem(last=False)
        self._search_documents[record.image_id] = (
            record.revision, self._document_for_record(record, manifest),
        )

    def _search_document(self, record: ImageRecord) -> str:
        with self._lock:
            cached = self._search_documents.get(record.image_id)
            if cached is not None and cached[0] == record.revision:
                return cached[1]
        with self._search_index_lock:
            with self._lock:
                cached = self._search_documents.get(record.image_id)
                if cached is not None and cached[0] == record.revision:
                    return cached[1]
            try:
                manifest = self._manifest_for_record(record)
            except (OSError, ValueError):
                manifest = None
            document = self._document_for_record(record, manifest)
            self._sync_index((record,))
            return document

    def search(
        self,
        *,
        limit: int = DEFAULT_PAGE_SIZE,
        cursor: str | None = None,
        query: str | None = None,
        origin: str | None = None,
        favorites: frozenset[str] | None = None,
    ) -> tuple[list[ImageRecord], str | None, int]:
        if not 1 <= limit <= MAX_PAGE_SIZE:
            raise InvalidImageRequest(
                f"limit must be between 1 and {MAX_PAGE_SIZE}"
            )
        normalized_query = (query or "").strip()
        if len(normalized_query) > MAX_IMAGE_SEARCH_LENGTH:
            raise InvalidImageRequest(
                "image search must be at most "
                f"{MAX_IMAGE_SEARCH_LENGTH} characters"
            )
        if origin not in {None, "", "source", "job", "idle"}:
            raise InvalidImageRequest(
                "origin must be source, job, or idle"
            )
        normalized_origin = origin or None
        terms = tuple(normalized_query.casefold().split())

        self.reconcile(max_age=RECONCILE_INTERVAL_SECONDS)
        records: tuple[ImageRecord, ...] | list[ImageRecord] = (
            self._gallery_snapshot()
        )
        if normalized_origin is not None:
            records = [
                record
                for record in records
                if record.origin == normalized_origin
            ]
        if favorites is not None:
            # Narrowing before the metadata search keeps a favourites query
            # from indexing the whole library to answer it.
            records = [
                record for record in records if record.image_id in favorites
            ]
        if terms:
            matches = []
            for record in records:
                document = self._search_document(record)
                if all(term in document for term in terms):
                    matches.append(record)
            records = matches

        start = 0
        if cursor is not None:
            if not IMAGE_ID_PATTERN.fullmatch(cursor):
                raise InvalidImageRequest("cursor is invalid")
            try:
                with self._lock:
                    position = (
                        self._gallery_positions.get(cursor)
                        if records is self._gallery_records else None
                    )
                start = (
                    position + 1 if position is not None else next(
                        index + 1
                        for index, item in enumerate(records)
                        if item.image_id == cursor
                    )
                )
            except StopIteration as exc:
                raise InvalidImageRequest("cursor no longer exists") from exc
        page = list(records[start : start + limit])
        next_cursor = (
            page[-1].image_id
            if page and start + len(page) < len(records)
            else None
        )
        return page, next_cursor, len(records)

    def snapshot(self) -> list[ImageRecord]:
        """Every Gallery-visible record, newest first.

        Labelling samples across the whole corpus, which the paginated
        ``list`` cannot express without walking every page.
        """
        self.reconcile(max_age=RECONCILE_INTERVAL_SECONDS)
        return list(self._gallery_snapshot())

    def get(self, image_id: str, *, _reconcile: bool = True) -> ImageRecord:
        if not IMAGE_ID_PATTERN.fullmatch(image_id):
            raise ImageNotFoundError(image_id)
        reconciled = False
        while True:
            with self._lock:
                record = self._records.get(image_id)
            if record is None:
                if reconciled or not _reconcile:
                    raise ImageNotFoundError(image_id)
                self.reconcile(max_age=1.0)
                reconciled = True
                continue
            safe = self._safe_file(
                record.path,
                self.output_roots[record.origin],
            )
            if safe is not None:
                try:
                    stat = safe.stat()
                except OSError:
                    pass
                else:
                    if (
                        stat.st_dev == record.device
                        and stat.st_ino == record.inode
                        and stat.st_size == record.size
                        and stat.st_mtime_ns == record.mtime_ns
                        and stat.st_ctime_ns == record.ctime_ns
                    ):
                        return record
            if reconciled or not _reconcile:
                raise ImageNotFoundError(image_id)
            self.reconcile()
            reconciled = True

    def get_many(
        self, image_ids: Iterable[str],
    ) -> tuple[list[ImageRecord], list[str]]:
        """Resolve a selection with at most one safety scan for stale IDs."""
        ids = list(dict.fromkeys(image_ids))
        found: dict[str, ImageRecord] = {}
        missing: list[str] = []
        for image_id in ids:
            try:
                found[image_id] = self.get(image_id, _reconcile=False)
            except ImageNotFoundError:
                missing.append(image_id)
        if missing:
            self.reconcile()
            found.clear()
            missing.clear()
            for image_id in ids:
                try:
                    found[image_id] = self.get(image_id, _reconcile=False)
                except ImageNotFoundError:
                    missing.append(image_id)
        return [found[image_id] for image_id in ids if image_id in found], missing

    def resolve_output_path(self, output_path: str) -> ImageRecord:
        """Resolve an absolute workflow result path to its catalog record."""
        if not output_path or len(output_path) > 4096:
            raise InvalidImageRequest(
                "image output path must be a non-empty absolute path"
            )
        try:
            candidate = Path(output_path).expanduser()
        except (OSError, RuntimeError, ValueError) as exc:
            raise InvalidImageRequest("image output path is invalid") from exc
        if not candidate.is_absolute():
            raise InvalidImageRequest("image output path must be absolute")
        try:
            target = candidate.resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise InvalidImageRequest("image output path is invalid") from exc

        for origin, root in self.output_roots.items():
            try:
                relative = target.relative_to(root).as_posix()
            except ValueError:
                continue
            # IDs are deterministic from root and relative path. `get` returns
            # a valid cached record immediately and forces a fresh walk on a
            # miss, covering the job-completion event race without scanning
            # every request.
            return self.get(self._image_id(relative, origin))
        raise ImageNotFoundError(f"image output not found: {output_path}")

    def generation_data(
        self, image_id: str, *, expected_revision: str | None = None,
    ) -> dict[str, Any]:
        # Reading the manifest touches the disk, so it happens outside the
        # catalog lock; `get` already validated that the file is unchanged.
        record = self.get(image_id)
        if expected_revision is not None and record.revision != expected_revision:
            raise ImageNotFoundError("image revision no longer exists")
        try:
            manifest = self._manifest_for_record(record)
        except ValueError as exc:
            raise InvalidGenerationDataError(str(exc)) from exc
        if manifest is None:
            raise GenerationDataNotFoundError(image_id)
        return deepcopy(manifest)

    def _manifest_for_record(self, record: ImageRecord) -> dict[str, Any] | None:
        with self._lock:
            cached = self._manifest_cache.get(record.image_id)
            if cached is not None and cached[0] == record.revision:
                self._manifest_cache.move_to_end(record.image_id)
                if cached[2] is not None:
                    raise ValueError(cached[2])
                return cached[1]
        error = None
        try:
            manifest = read_generation_manifest(record.path)
        except ValueError as exc:
            manifest = None
            error = str(exc)
        if not self._same_stat(record, record.path.stat()):
            raise ImageNotFoundError("image revision changed while reading metadata")
        with self._lock:
            if self._records.get(record.image_id) is record:
                self._cache_manifest(record, manifest, error)
        if error is not None:
            raise ValueError(error)
        return manifest

    def thumbnail(
        self,
        image_id: str,
        max_side: int,
        *,
        expected_revision: str | None = None,
        _priority: int = 0,
    ) -> Path:
        if not 1 <= max_side <= MAX_THUMBNAIL_SIDE:
            raise InvalidImageRequest(
                f"max_side must be between 1 and {MAX_THUMBNAIL_SIDE}"
            )
        record = self.get(image_id, _reconcile=_priority == 0)
        if (
            expected_revision is not None
            and record.revision != expected_revision
        ):
            raise ImageNotFoundError(
                f"image revision no longer exists: {image_id}"
            )
        target = self._thumbnail_path(record, max_side)
        if target.is_file() and not target.is_symlink():
            return target

        gate = self._acquire_thumbnail_gate(target.name, _priority)
        try:
            with gate:
                # A racing request may have finished while this one waited.
                if target.is_file() and not target.is_symlink():
                    return target
                self.thumbnail_root.mkdir(parents=True, exist_ok=True)
                source = self._cached_source(record, max_side) or record.path
                with self._thumbnail_budget.acquire(_priority, target.name):
                    self._encode_thumbnail(source, target, max_side)
                try:
                    current = self.get(image_id, _reconcile=_priority == 0)
                except ImageNotFoundError:
                    target.unlink(missing_ok=True)
                    raise
                if current.revision != record.revision:
                    target.unlink(missing_ok=True)
                    if expected_revision is not None:
                        raise ImageNotFoundError(
                            f"image revision no longer exists: {image_id}"
                        )
                    return self.thumbnail(image_id, max_side, _priority=_priority)
        finally:
            self._release_thumbnail_gate(target.name)
        return target

    def _thumbnail_path(self, record: ImageRecord, max_side: int) -> Path:
        return self.thumbnail_root / (
            f"{record.image_id}-{record.revision}-{max_side}.webp"
        )

    def _cached_source(
        self,
        record: ImageRecord,
        max_side: int,
    ) -> Path | None:
        """Find an already-encoded larger tile to downscale from.

        Decoding the 4096px original costs about 70 ms and dominates the work;
        decoding a cached tile costs a few. `thumbnail` never upscales, so a
        cached tile is a faithful source whenever its side is the larger one.
        """
        for side in sorted(WARM_THUMBNAIL_SIDES + (MAX_THUMBNAIL_SIDE,)):
            if side <= max_side:
                continue
            candidate = self._thumbnail_path(record, side)
            if candidate.is_file() and not candidate.is_symlink():
                return candidate
        return None

    def _acquire_thumbnail_gate(
        self, name: str, priority: int = 0,
    ) -> threading.Lock:
        with self._gate_lock:
            entry = self._thumbnail_gates.get(name)
            if entry is None:
                entry = (threading.Lock(), [0])
                self._thumbnail_gates[name] = entry
            entry[1][0] += 1
            self._thumbnail_budget.promote(name, priority)
            return entry[0]

    def _release_thumbnail_gate(self, name: str) -> None:
        with self._gate_lock:
            entry = self._thumbnail_gates.get(name)
            if entry is None:
                return
            entry[1][0] -= 1
            # The last waiter drops the gate; releasing it earlier would let a
            # queued request wait on a lock nobody else can see.
            if entry[1][0] <= 0:
                self._thumbnail_gates.pop(name, None)
                self._thumbnail_budget.forget(name)

    def _encode_thumbnail(
        self,
        source: Path,
        target: Path,
        max_side: int,
    ) -> None:
        with Image.open(source) as opened:
            # JPEG can be decoded straight to a smaller size by libjpeg, which
            # is far cheaper than decoding the full frame and resampling it.
            opened.draft("RGB", (max_side, max_side))
            image = ImageOps.exif_transpose(opened)
            image.thumbnail(
                (max_side, max_side),
                resample=Image.Resampling.LANCZOS,
            )
            if image.mode not in {"RGB", "RGBA"}:
                image = image.convert("RGB")
            fd, temporary = tempfile.mkstemp(
                prefix=f".{target.stem}-",
                suffix=".webp",
                dir=self.thumbnail_root,
            )
            os.close(fd)
            try:
                image.save(
                    temporary,
                    format="WEBP",
                    quality=THUMBNAIL_WEBP_QUALITY,
                    method=THUMBNAIL_WEBP_METHOD,
                )
                with open(temporary, "rb") as fh:
                    os.fsync(fh.fileno())
                os.replace(temporary, target)
            except BaseException:
                try:
                    os.unlink(temporary)
                except FileNotFoundError:
                    pass
                raise

    def delete(
        self, image_id: str, *, _reconcile: bool = True, _cleanup: bool = True,
        _index_sync: bool = True,
    ) -> ImageRecord:
        while True:
            record = self.get(image_id, _reconcile=_reconcile)
            with self._lock:
                if self._records.get(image_id) is not record:
                    continue
                try:
                    record.path.unlink()
                except FileNotFoundError as exc:
                    raise ImageNotFoundError(image_id) from exc
                self._records.pop(image_id, None)
                self._search_documents.pop(image_id, None)
                self._manifest_cache.pop(image_id, None)
                self._changed_locked(image_id)
                self._direct_update_at = time.monotonic()
                break
        if _index_sync:
            self._sync_index((), (image_id,))
        if _cleanup:
            self._remove_thumbnails(image_id)
        return record

    def delete_many(
        self,
        image_ids: Iterable[str],
    ) -> tuple[list[str], list[str], list[str]]:
        """Delete several images at once.

        One unreadable file must not abandon the rest of the selection, so
        every ID is reported back as deleted, already missing, or failed.
        """
        deleted: list[str] = []
        records, missing = self.get_many(image_ids)
        failed: list[str] = []
        for record in records:
            image_id = record.image_id
            try:
                record = self.delete(
                    image_id, _reconcile=False, _cleanup=False, _index_sync=False,
                )
            except ImageNotFoundError:
                missing.append(image_id)
            except OSError:
                logger.exception("bulk image deletion failed for %s", image_id)
                failed.append(image_id)
            else:
                deleted.append(record.image_id)
        self._sync_index((), deleted)
        self._remove_thumbnails_many(deleted)
        return deleted, missing, failed

    def prune_thumbnails(self) -> int:
        """Remove only owned, obsolete tiles after a complete catalog scan."""
        with self._thumbnail_cleanup_lock:
            with self._lock:
                if self._reconciled_at == 0.0 or self._scan_incomplete:
                    return 0
                revisions = {
                    image_id: record.revision
                    for image_id, record in self._records.items()
                }
            try:
                entries = os.scandir(self.thumbnail_root)
            except FileNotFoundError:
                return 0
            removed = 0
            with entries:
                for entry in entries:
                    match = THUMBNAIL_FILE_PATTERN.fullmatch(entry.name)
                    if match is None:
                        temp_match = THUMBNAIL_TEMP_PATTERN.fullmatch(entry.name)
                        if temp_match is None or int(temp_match["side"]) > MAX_THUMBNAIL_SIDE:
                            continue
                        target_name = entry.name[1:].rsplit("-", 1)[0] + ".webp"
                        with self._gate_lock:
                            if target_name in self._thumbnail_gates:
                                continue
                        try:
                            if (
                                entry.is_file(follow_symlinks=False)
                                and time.time() - entry.stat(follow_symlinks=False).st_mtime
                                > THUMBNAIL_TEMP_MAX_AGE
                            ):
                                Path(entry.path).unlink()
                                removed += 1
                        except FileNotFoundError:
                            pass
                        continue
                    if int(match["side"]) > MAX_THUMBNAIL_SIDE:
                        continue
                    image_id = match["image_id"]
                    revision = match["revision"]
                    with self._gate_lock:
                        if entry.name in self._thumbnail_gates:
                            continue
                    with self._lock:
                        current = self._records.get(image_id)
                        if current is not None and current.revision == revision:
                            continue
                        if current is None and image_id in revisions:
                            continue
                    try:
                        if entry.is_file(follow_symlinks=False):
                            Path(entry.path).unlink()
                            removed += 1
                    except FileNotFoundError:
                        pass
            return removed

    def _remove_thumbnails(self, image_id: str) -> None:
        self._remove_thumbnails_many((image_id,))

    def _remove_thumbnails_many(self, image_ids: Iterable[str]) -> None:
        wanted = set(image_ids)
        if not wanted:
            return
        try:
            entries = os.scandir(self.thumbnail_root)
        except FileNotFoundError:
            return
        with entries:
            for entry in entries:
                image_id, separator, revision = entry.name.partition("-")
                if (
                    not separator or image_id not in wanted
                    or not entry.name.endswith(".webp")
                ):
                    continue
                with self._lock:
                    current = self._records.get(image_id)
                    if current is not None and revision.startswith(
                        current.revision + "-"
                    ):
                        continue
                try:
                    Path(entry.path).unlink()
                except FileNotFoundError:
                    pass


class ArchiveTooLargeError(ValueError):
    """Raised when a requested image archive would exceed the size ceiling."""


def _build_image_archive(
    catalog: ImageCatalog,
    image_ids: Iterable[str],
) -> tuple[Path, int, list[str]]:
    """Pack the requested catalog images into a temporary ZIP file.

    The archive is written to disk rather than memory because a curated
    selection can easily reach hundreds of megabytes. Images are already
    compressed, so members are stored rather than deflated. Returns the
    archive path, the number of packed images, and the IDs that were skipped.
    """
    records, skipped = catalog.get_many(image_ids)
    total = 0
    for record in records:
        total += record.size
        if total > MAX_ARCHIVE_BYTES:
            raise ArchiveTooLargeError(
                f"the selected images exceed {MAX_ARCHIVE_BYTES} bytes"
            )
    if not records:
        raise ImageNotFoundError("none of the requested images are available")

    handle, raw_path = tempfile.mkstemp(prefix="imago-archive-", suffix=".zip")
    os.close(handle)
    archive = Path(raw_path)
    try:
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as bundle:
            used: set[str] = set()
            for record in records:
                # Origins share a namespace only inside the archive, so the
                # root keeps two identically named files apart.
                name = f"{record.origin}/{record.relative_path}"
                if name in used:
                    stem = Path(name)
                    name = (
                        f"{stem.with_suffix('')}-{record.image_id[:8]}"
                        f"{stem.suffix}"
                    )
                used.add(name)
                bundle.write(record.path, arcname=name)
    except BaseException:
        archive.unlink(missing_ok=True)
        raise
    return archive, len(records), skipped


def _label_thumbnail_sources(
    catalog: ImageCatalog,
    staged: list[Label],) -> dict[str, Path]:
    """Resolve and prepare one 1024px cache thumbnail for every label."""
    wanted = {label.path for label in staged}
    if not wanted:
        return {}
    records: dict[str, ImageRecord] = {}
    for record in catalog.snapshot():
        if record.relative_path not in wanted:
            continue
        if record.relative_path in records:
            raise InvalidLabelRequest(
                "label image path exists in more than one output root: "
                f"{record.relative_path}"
            )
        records[record.relative_path] = record
    missing = wanted - records.keys()
    if missing:
        raise InvalidLabelRequest(
            f"label image does not exist: {sorted(missing)[0]}"
        )

    workers = min(LABEL_THUMBNAIL_WORKERS, len(records))
    with ThreadPoolExecutor(
        max_workers=workers,
        thread_name_prefix="label-thumbnail",
    ) as executor:
        pending = {
            path: executor.submit(
                catalog.thumbnail,
                record.image_id,
                MAX_THUMBNAIL_SIDE,
            )
            for path, record in records.items()
        }
        sources: dict[str, Path] = {}
        for path, future in pending.items():
            try:
                sources[path] = future.result()
            except ImageNotFoundError as exc:
                raise InvalidLabelRequest(
                    f"label image no longer exists: {path}"
                ) from exc
    return sources


class RuntimeStatus:
    """Thread-safe snapshot of the source/theme worker's current activity."""

    def __init__(self, mode: str):
        self._lock = threading.Lock()
        self._instance_id = secrets.token_hex(12)
        self._started_at = time.time()
        self._mode = mode
        self._ready = False
        self._state = "starting"
        self._stage: str | None = None
        self._current: dict[str, Any] | None = None
        self._queue: dict[str, Any] | None = None
        self._idle_queue: dict[str, Any] | None = None
        self._last_error: str | None = None
        self._readiness_error: str | None = None
        self._last_outputs: list[str] = []
        self._observer: Callable[[str, dict[str, Any]], None] | None = None
        self._token = 0
        self.output_writer: OutputWriter | None = None
        self._source_paused = False
        self._cancel_job: str | None = None
        self._finalizing_job: str | None = None
        self._cancel_job: str | None = None
        self._eta: float | None = None
        self._eta_started = 0.0

    def set_observer(
        self,
        observer: Callable[[str, dict[str, Any]], None] | None,
    ) -> None:
        """Watch runtime transitions so the API can push them to clients."""

        with self._lock:
            self._observer = observer

    def _notify(self, reason: str, extra: dict[str, Any] | None = None) -> None:
        with self._lock:
            observer = self._observer
        if observer is None:
            return
        payload = self.snapshot()
        payload["reason"] = reason
        if extra:
            payload.update(extra)
        try:
            observer(reason, payload)
        except Exception:
            logger.exception("runtime status observer failed")

    def ready(self) -> None:
        with self._lock:
            self._ready = True
            self._state = "idle"
            if self._readiness_error is not None:
                self._last_error = None
            self._readiness_error = None
        self._notify("ready")

    def readiness_failed(self, error: BaseException) -> None:
        with self._lock:
            self._ready = False
            self._state = "degraded"
            self._readiness_error = str(error)
            self._last_error = self._readiness_error
        self._notify("readiness_failed")

    def begin(self, current: dict[str, Any], stage: str = "preparing") -> None:
        with self._lock:
            self._token += 1
            self._state = "running"
            self._stage = stage
            self._eta = None
            self._cancel_job = None
            self._finalizing_job = None
            self._current = dict(current)
            self._last_error = None
        self._notify("started")

    @property
    def source_paused(self) -> bool:
        with self._lock:
            return self._source_paused

    def pause_source(self, paused: bool) -> None:
        with self._lock:
            self._source_paused = paused
        self._notify("source_paused")

    def request_cancel(self, job_id: str) -> bool:
        with self._lock:
            if (
                not self._current
                or self._current.get("job_id") != job_id
                or self._current.get("source") not in {"submitted", "idle"}
                or self._finalizing_job == job_id
            ):
                return False
            self._cancel_job = job_id
        self._notify("cancelling")
        return True

    def begin_finalizing(self, job_id: str) -> bool:
        """Atomically enter the non-cancellable saving phase if no cancel arrived."""
        with self._lock:
            if self._cancel_job == job_id:
                return False
            if self._current and self._current.get("job_id") == job_id:
                self._finalizing_job = job_id
            return True

    def cancel_requested(self, job_id: str) -> bool:
        with self._lock:
            return self._cancel_job == job_id

    def clear_cancel(self, job_id: str) -> None:
        with self._lock:
            if self._cancel_job == job_id:
                self._cancel_job = None

    def cancelled(self) -> None:
        with self._lock:
            self._cancel_job = None
            self._finalizing_job = None
            self._state = "idle"
            self._stage = None
            self._current = None
            self._eta = None
        self._notify("cancelled")

    def set_eta(self, seconds: float | None) -> None:
        with self._lock:
            self._eta = seconds
            self._eta_started = time.monotonic()

    def current_token(self) -> int:
        with self._lock:
            return self._token

    def finish_output(self, paths: list[str], token: int) -> None:
        with self._lock:
            current = token == self._token
            if current:
                self._state = "idle"
                self._stage = None
                self._current = None
            self._last_outputs = list(paths)
        self._notify("completed" if current else "outputs", {"outputs": list(paths)})

    def fail_output(self, error: BaseException, token: int) -> None:
        with self._lock:
            if token != self._token:
                return
        self.job_failed(error)

    def set_prompt(self, prompt: str) -> None:
        with self._lock:
            if self._current is not None:
                self._current["prompt"] = prompt[:500]
        self._notify("prompt")

    def progress(self, stage: str) -> None:
        with self._lock:
            self._stage = stage[:500]
        self._notify("progress")

    def complete(self, paths: list[str]) -> None:
        with self._lock:
            self._cancel_job = None
            self._finalizing_job = None
            self._state = "idle"
            self._stage = None
            self._current = None
            self._last_outputs = list(paths)
        self._notify("completed", {"outputs": list(paths)})

    def fail(self, error: BaseException) -> None:
        with self._lock:
            self._ready = False
            self._state = "degraded"
            self._stage = None
            self._last_error = str(error)
        self._notify("failed")

    def job_failed(self, error: BaseException) -> None:
        with self._lock:
            self._ready = True
            self._state = "idle"
            self._stage = None
            self._current = None
            self._last_error = str(error)
        self._notify("job_failed")

    def set_queue(self, **values: Any) -> None:
        with self._lock:
            self._queue = dict(values)
        self._notify("queue")

    def set_idle_queue(self, **values: Any) -> None:
        with self._lock:
            self._idle_queue = dict(values)
        self._notify("idle_queue")

    def decrement_pending(self) -> None:
        with self._lock:
            if self._queue is None:
                return
            pending = self._queue.get("pending")
            completed = self._queue.get("completed")
            if isinstance(pending, int) and pending > 0:
                self._queue["pending"] = pending - 1
            if isinstance(completed, int):
                self._queue["completed"] = completed + 1
        self._notify("queue")

    def stopping(self) -> None:
        with self._lock:
            self._ready = False
            self._state = "stopping"
        self._notify("stopping")

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "instance_id": self._instance_id,
                "mode": self._mode,
                "state": self._state,
                "ready": self._ready,
                "uptime_seconds": max(0, round(time.time() - self._started_at, 3)),
                "stage": self._stage,
                "source_paused": self._source_paused,
                "cancel_job_id": self._cancel_job,
                "eta_seconds": max(0, round(self._eta - (time.monotonic() - self._eta_started))) if self._state == "running" and self._eta is not None else None,
                "current": dict(self._current) if self._current is not None else None,
                "queue": dict(self._queue) if self._queue is not None else None,
                "idle_queue": (
                    dict(self._idle_queue)
                    if self._idle_queue is not None
                    else None
                ),
                "last_error": self._last_error,
                "readiness_error": self._readiness_error,
                "last_outputs": list(self._last_outputs),
            }


class _BacklogThreadingHTTPServer(ThreadingHTTPServer):
    # socketserver defaults the listen backlog to 5. A gallery page opens far
    # more connections than that at once, and an overflowing accept queue is
    # dropped silently rather than refused, so the client only recovers on its
    # SYN retransmission about a second later.
    request_queue_size = LISTEN_BACKLOG


class _IPv6ThreadingHTTPServer(_BacklogThreadingHTTPServer):
    address_family = socket.AF_INET6


def _matches_server_authority(
    authority: str,
    expected_host: str,
    expected_port: int,
) -> bool:
    if not authority or authority != authority.strip():
        return False
    try:
        parsed = urlsplit(f"//{authority}")
        if (
            parsed.username is not None
            or parsed.password is not None
            or parsed.path
            or parsed.query
            or parsed.fragment
            or parsed.port != expected_port
        ):
            return False
        request_address = ipaddress.ip_address(parsed.hostname or "")
        server_address = ipaddress.ip_address(expected_host)
    except ValueError:
        return False
    return request_address == server_address


class HttpApiServer:
    """Context-managed loopback HTTP server running in a daemon thread."""

    def __init__(
        self,
        host: str,
        port: int,
        catalog: ImageCatalog,
        status: RuntimeStatus,
        submitted_jobs: SubmittedJobQueue | None = None,
        job_config: WorkflowConfig | None = None,
        deployment_marker: str | os.PathLike | None = None,
        max_event_streams: int = MAX_EVENT_STREAMS,
        labels: LabelStore | None = None,
        favorites: FavoriteStore | None = None,
        image_describer: Callable[[bytes, str], ImageDescription] | None = None,
        backfill_thumbnails: bool = True,
        recipes: RecipeStore | None = None,
        config_path: str | os.PathLike | None = None,
        config_valid: dict[str, str] | None = None,
        identity_references: IdentityReferenceStore | None = None,
        comparison_store: ComparisonStore | None = None,
    ):
        self.backfill_thumbnails = backfill_thumbnails
        self.host = host
        self.port = port
        self.catalog = catalog
        self.status = status
        self.labels = labels
        # Favourites are cheap and always available: the store is a small JSON
        # document beside the thumbnail cache, so the gallery filter never has
        # to degrade because a dependency was not injected.
        self.favorites = favorites or FavoriteStore(
            catalog.thumbnail_root.parent
        )
        self.image_describer = image_describer
        self.submitted_jobs = submitted_jobs
        self.job_config = job_config
        self.identity_references = (
            identity_references
            if identity_references is not None
            else (
                IdentityReferenceStore(
                    catalog.thumbnail_root.parent,
                    submitted_jobs.active_reference_ids,
                )
                if submitted_jobs is not None and job_config is not None
                else None
            )
        )
        self.recipes = recipes or RecipeStore(
            catalog.thumbnail_root.parent,
            default_recipe_id=(
                job_config.default_recipe_id
                if job_config is not None
                else "default"
            ),
            initial_config=job_config,
        )
        if (
            comparison_store is not None
            and submitted_jobs is not None
            and comparison_store.path != submitted_jobs.path.resolve()
        ):
            raise ValueError(
                "comparison store and submitted jobs must share a database"
            )
        self.comparisons = comparison_store or ComparisonStore(
            catalog.thumbnail_root.parent,
            database_path=(
                submitted_jobs.path if submitted_jobs is not None else None
            ),
        )
        self.config_path = (
            Path(config_path).expanduser()
            if config_path is not None
            else None
        )
        self.config_valid = dict(config_valid or {})
        self._defaults_lock = threading.RLock()
        # Late-bound lambdas keep the module-level builders patchable.
        self._composer_cache = _ModelLibraryCache(lambda cfg: _composer_options(cfg))
        # Comparison targets validate every checkpoint and LoRA header.
        self._comparison_options_cache = _ModelLibraryCache(
            lambda cfg: comparison_options(cfg),
        )
        self._comparison_delete_lock = threading.Lock()
        if self.job_config is not None:
            self.job_config._generation_defaults_lock = self._defaults_lock
            self.recipes.initialize(
                self.job_config,
                self.job_config.default_recipe_id,
            )
            resolved = self.recipes.resolve_default(
                self.job_config,
                prompt=self.job_config.prompt,
            )
            self._replace_live_generation_config(resolved)
            if self.config_path is not None and self.config_valid:
                prune_recipe_generation_settings(
                    self.config_path,
                    self.config_valid,
                    self.job_config.default_recipe_id,
                )
        configured_marker = (
            os.environ.get(DEPLOYMENT_MARKER_ENV)
            if deployment_marker is None
            else os.fspath(deployment_marker)
        )
        self.deployment_marker = (
            Path(configured_marker).expanduser()
            if configured_marker
            else None
        )
        configured_journal = os.environ.get(DEPLOYMENT_JOURNAL_ENV)
        self.deployment_journal = (
            Path(configured_journal).expanduser()
            if configured_journal
            else None
        )
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._description_gate = threading.Lock()
        # A process-specific microsecond epoch makes a cursor from an older
        # service instance fall outside this replay window after a restart.
        self.events = EventHub(
            max_subscribers=max_event_streams,
            initial_sequence=time.time_ns() // 1_000,
        )

    @property
    def address(self) -> tuple[str, int]:
        if self._server is None:
            raise RuntimeError("HTTP API is not running")
        host, port = self._server.server_address[:2]
        return str(host), int(port)

    def __enter__(self) -> HttpApiServer:
        address = ipaddress.ip_address(self.host)
        if not address.is_loopback:
            raise ValueError("api-host must be a loopback IP address")
        server_type = (
            _IPv6ThreadingHTTPServer
            if address.version == 6
            else _BacklogThreadingHTTPServer
        )
        try:
            if self.submitted_jobs is not None:
                self._prune_comparison_runs()
            handler = self._handler_type()
            self._server = server_type((self.host, self.port), handler)
            self._server.daemon_threads = True
            self._thread = threading.Thread(
                target=self._server.serve_forever,
                name="imago-http-api",
                daemon=True,
            )
            self.status.set_observer(self._publish_status)
            if self.submitted_jobs is not None:
                self.submitted_jobs.set_change_callback(self._publish_job)
            self._thread.start()
            if self.backfill_thumbnails:
                # Off the startup path: the walk and the encoding both take
                # longer than a client waits for the first page.
                threading.Thread(
                    target=self._backfill_thumbnails,
                    name="thumbnail-backfill",
                    daemon=True,
                ).start()
                if self.job_config is not None:
                    # The first Studio load would otherwise pay for scanning
                    # and validating the whole model library.
                    threading.Thread(
                        target=self._warm_composer_options,
                        name="composer-options-warm",
                        daemon=True,
                    ).start()
        except BaseException:
            self.status.set_observer(None)
            if self.submitted_jobs is not None:
                self.submitted_jobs.set_change_callback(None)
            self.events.close()
            if self._server is not None:
                if self._thread is not None and self._thread.is_alive():
                    self._server.shutdown()
                self._server.server_close()
            if self._thread is not None and self._thread.is_alive():
                self._thread.join(timeout=5)
            self._server = None
            self._thread = None
            raise
        host, port = self.address
        display_host = f"[{host}]" if ":" in host else host
        logger.info("HTTP API listening on http://%s:%d", display_host, port)
        return self

    def _publish_status(self, reason: str, payload: dict[str, Any]) -> None:
        snapshot = dict(payload)
        outputs = snapshot.pop("outputs", None)
        if reason in {"completed", "outputs"}:
            registered = bool(outputs) and self.catalog.register_output_paths(
                outputs
            )
            if not registered:
                # Unexpected or externally moved output: force the regular
                # safe scan instead of publishing a success-shaped cache hit.
                self.catalog.invalidate()
                if outputs:
                    logger.warning(
                        "completed outputs could not be registered directly"
                    )
        self.events.publish("status", snapshot)
        if reason in {"completed", "outputs"} and outputs:
            self.events.publish(
                "images",
                {"outputs": list(outputs), "count": len(outputs)},
            )

    def _publish_job(self, event: str, job: Any) -> None:
        payload: dict[str, Any] = {"event": event, "job": job.as_json()}
        if self.submitted_jobs is not None:
            try:
                payload["counts"] = self.submitted_jobs.counts()
            except Exception:  # pragma: no cover - counts are advisory
                logger.debug("job counts unavailable for event", exc_info=True)
        self.events.publish("jobs", payload)
        if event in {"succeeded", "failed", "cancelled"}:
            self._prune_comparison_runs()

    def _select_default_recipe(
        self,
        value: object,
    ) -> dict[str, Any]:
        if self.job_config is None:
            raise InvalidRecipeRequest(
                "generation defaults require a configured service"
            )
        if not isinstance(value, dict):
            raise InvalidRecipeRequest("request body must be a JSON object")
        unknown = set(value) - {"recipe_id"}
        if unknown:
            raise InvalidRecipeRequest(
                f"unknown defaults field: {sorted(unknown)[0]}"
            )
        if "recipe_id" not in value:
            raise InvalidRecipeRequest("default selection is missing recipe_id")
        with self._defaults_lock:
            self.recipes.select_default(
                value["recipe_id"],
                self.job_config,
            )
            resolved = self.recipes.resolve_default(self.job_config)
            self._replace_live_generation_config(resolved)
            payload = self._generation_defaults_payload(include_options=False)
            snapshot = replace(self.job_config, loras=list(self.job_config.loras))
        payload["options"] = self._composer_options_for(snapshot)
        return payload

    def _update_generation_recipe(
        self,
        recipe_id: str,
        value: object,
    ) -> Recipe:
        if (
            recipe_id == self.recipes.default_recipe_id
            and self.job_config is None
        ):
            raise InvalidRecipeRequest(
                "generation defaults require a configured service"
            )
        with self._defaults_lock:
            recipe = self.recipes.update(recipe_id, value)
            if recipe_id == self.recipes.default_recipe_id:
                resolved = self.recipes.resolve_default(
                    self.job_config,
                    validate_resources=True,
                )
                self._replace_live_generation_config(resolved)
            return recipe

    def _replace_live_generation_config(
        self,
        resolved: WorkflowConfig,
    ) -> None:
        if self.job_config is None:
            raise InvalidRecipeRequest(
                "generation defaults require a configured service"
            )
        for name in (
            "prompt",
            "seed",
            "performance_mode",
            "acceleration_mode",
            "variation_mode",
            "width",
            "height",
            "steps",
            "moss_workflow",
            "workflow",
            "dit_model_name",
            "decode_vae_name",
            "extension",
            "negative_prompt",
            "prompt_style",
            "prompt_prefix",
            "negative_guidance_strength",
            "negative_guidance_steps",
            "cfg",
            "sampler_name",
            "scheduler",
            "anatomy_review",
            "visual_relay_mode",
            "visual_relay_source_prefix",
            "visual_relay_target_prefix",
            "run_final_cleanup",
            "final_cleanup_strength",
            "restoration_mode",
            "restoration_strength",
            "run_tonal_balance",
            "vae_degrid",
            "loras",
            "lora_trigger_buckets",
            "enhancement_preset",
            "enhancement_revision",
            "upscale_model_name",
            "tiled_redraw_upscale_by",
            "tiled_redraw_steps",
            "tiled_redraw_sampler_name",
            "tiled_redraw_scheduler",
            "tiled_redraw_denoise",
            "tiled_redraw_traversal",
            "tiled_redraw_seed",
            "tiled_redraw_model_name",
            "run_tiled_redraw",
            "run_color_match",
            "color_match_method",
            "color_match_strength",
            "run_seedvr2",
            "run_blend",
            "blend_upscale_model_name",
            "blend_refiner_model_name",
            "blend_factor",
            "blend_mode",
            "run_model_upscale",
            "model_upscale_name",
            "model_upscale_resolution",
            "run_dlss5",
            "dlss5_position",
            "dlss5_intensity",
            "dlss5_style",
            "dlss5_tone",
            "dlss5_structure",
            "dlss5_skin",
            "dlss5_auto_mask",
            "dlss5_seed",
        ):
            setattr(self.job_config, name, getattr(resolved, name))
        self.job_config.seedvr2 = resolved.seedvr2
        revision = getattr(resolved, "_generation_recipe_revision", None)
        if revision is not None:
            self.job_config._generation_recipe_revision = revision
        self.job_config._generation_recipe_uses_random_seed = getattr(
            resolved,
            "_generation_recipe_uses_random_seed",
            False,
        )

    def _comparison_options_for(self, cfg: WorkflowConfig) -> dict[str, Any]:
        return self._comparison_options_cache.get(cfg)

    def _warm_composer_options(self) -> None:
        try:
            with self._defaults_lock:
                snapshot = replace(self.job_config, loras=list(self.job_config.loras))
            self._composer_options_for(snapshot)
        except Exception:
            logger.warning("could not pre-build composer options", exc_info=True)

    def _composer_options_for(self, cfg: WorkflowConfig) -> dict[str, Any]:
        return self._composer_cache.get(cfg)

    def _generation_defaults_payload(self, *, include_options: bool = True) -> dict[str, Any]:
        if self.job_config is None:
            raise InvalidRecipeRequest(
                "generation defaults require a configured service"
            )
        default = self.recipes.get_default()
        output = self.recipes.default_output()
        output["root"] = str(
            Path(self.job_config.job_output_dir).expanduser().resolve()
        )
        params = deepcopy(default.settings["params"])
        params.setdefault(
            "performance_mode",
            self.job_config.performance_mode,
        )
        params.setdefault(
            "acceleration_mode",
            self.job_config.acceleration_mode,
        )
        params.setdefault(
            "variation_mode",
            self.job_config.variation_mode,
        )
        params.setdefault(
            "decode_vae",
            self.job_config.decode_vae_name or self.job_config.vae_name,
        )
        params.setdefault(
            "visual_relay_mode",
            self.job_config.visual_relay_mode,
        )
        params.setdefault(
            "visual_relay_source_prefix",
            self.job_config.visual_relay_source_prefix,
        )
        params.setdefault(
            "visual_relay_target_prefix",
            self.job_config.visual_relay_target_prefix,
        )
        payload = {
            "default_recipe_id": self.recipes.default_recipe_id,
            "original_recipe_id": self.recipes.original_recipe_id,
            "prompt": self.job_config.prompt or "",
            "params": params,
            "output": output,
        }
        if include_options:
            payload["options"] = self._composer_options_for(self.job_config)
        if "enhancement" in default.settings:
            payload["enhancement"] = deepcopy(default.settings["enhancement"])
        return payload

    def _comparison_run_payload(
        self,
        run: dict[str, Any],
        *,
        include_cases: bool,
    ) -> dict[str, Any]:
        payload = deepcopy(run)
        if not isinstance(payload.get("target_loras"), list):
            legacy_target = payload.pop("target_lora", None)
            payload["target_loras"] = (
                [legacy_target]
                if isinstance(legacy_target, dict)
                else []
            )
        states: list[str] = []
        completed = 0
        for case in payload["cases"]:
            for variant in case["variants"]:
                job_id = variant["job_id"]
                try:
                    job = (
                        self.submitted_jobs.get(job_id)
                        if self.submitted_jobs is not None
                        else None
                    )
                except JobNotFoundError:
                    job = None
                if job is None:
                    variant["state"] = "missing"
                    variant["job"] = None
                    variant["image"] = None
                    states.append("missing")
                    completed += 1
                    continue
                resolved_state = job.state
                job_payload = job.as_json()
                variant["job"] = job_payload
                variant["image"] = None
                if job.state == "succeeded":
                    if job.result_paths:
                        try:
                            record = self.catalog.resolve_output_path(
                                job.result_paths[0]
                            )
                        except (
                            ImageNotFoundError,
                            InvalidImageRequest,
                            OSError,
                        ):
                            logger.warning(
                                "comparison output is not in the image catalog: %s",
                                job.result_paths[0],
                            )
                            resolved_state = "missing"
                        else:
                            variant["image"] = record.as_json(
                                favorite=self.favorites.contains(record.image_id)
                            )
                    else:
                        logger.warning(
                            "comparison job %s succeeded without an output",
                            job.job_id,
                        )
                        resolved_state = "missing"
                variant["state"] = resolved_state
                states.append(resolved_state)
                if resolved_state in {
                    "succeeded",
                    "failed",
                    "cancelled",
                    "missing",
                }:
                    completed += 1
        total = len(states)
        if any(state in {"queued", "running"} for state in states):
            state = "running" if "running" in states else "queued"
        elif states and all(state == "succeeded" for state in states):
            state = "succeeded"
        else:
            state = "failed"
        progress = {
            "state": state,
            "completed": completed,
            "total": total,
            "succeeded": states.count("succeeded"),
            "failed": (
                states.count("failed")
                + states.count("cancelled")
                + states.count("missing")
            ),
        }
        review = self.comparisons.get_review_for_run(payload)
        review_summary = comparison_review_summary(
            review,
            len(payload["cases"]),
        )
        if include_cases:
            payload["progress"] = progress
            payload["review"] = review
            payload["review_summary"] = review_summary
            return payload

        return {
            **comparison_summary(payload),
            "progress": progress,
            "review_summary": review_summary,
        }

    def _delete_comparison_output(self, run_id: str) -> bool:
        if self.job_config is None:
            raise OSError("comparison generation is not enabled")
        if (
            comparison_run_id_from_subdir(
                f"{COMPARISON_OUTPUT_DIRECTORY}/{run_id}"
            )
            != run_id
        ):
            raise OSError("invalid comparison run ID")
        comparison_root = (
            Path(self.job_config.job_output_dir).expanduser().resolve()
            / COMPARISON_OUTPUT_DIRECTORY
        )
        if comparison_root.is_symlink():
            raise OSError(
                "comparison output directory must not be a symlink"
            )
        run_directory = comparison_root / run_id
        if run_directory.is_symlink():
            raise OSError(
                "comparison run directory must not be a symlink"
            )
        if run_directory.resolve().parent != comparison_root.resolve():
            raise OSError("comparison output directory is outside its root")
        if not run_directory.exists():
            return False
        if not run_directory.is_dir():
            raise OSError("comparison output path is not a directory")
        shutil.rmtree(run_directory)
        return True

    def _prune_comparison_runs(self) -> None:
        if self.submitted_jobs is None or self.job_config is None:
            return
        try:
            candidates = self.comparisons.retention_candidates(
                self.submitted_jobs.active_job_ids()
            )
        except (OSError, sqlite3.DatabaseError):
            logger.exception("comparison retention scan failed")
            return
        catalog_changed = False
        for run_id in candidates:
            try:
                with self._comparison_delete_lock:
                    run = self.comparisons.get(run_id)
                    run_job_ids = {
                        variant["job_id"]
                        for case in run.get("cases", [])
                        if isinstance(case, dict)
                        for variant in case.get("variants", [])
                        if isinstance(variant, dict)
                        and isinstance(variant.get("job_id"), str)
                    }
                    if run_job_ids & self.submitted_jobs.active_job_ids():
                        continue
                    catalog_changed = (
                        self._delete_comparison_output(run_id)
                        or catalog_changed
                    )
                    self.comparisons.delete(run_id)
            except ComparisonNotFoundError:
                continue
            except (OSError, sqlite3.DatabaseError):
                logger.exception(
                    "comparison retention cleanup failed for %s",
                    run_id,
                )
        if catalog_changed:
            self.catalog.invalidate()

    def _backfill_thumbnails(self) -> None:
        try:
            self.catalog.warm_missing_thumbnails()
        except Exception:  # pragma: no cover - advisory background work
            logger.exception("thumbnail backfill failed")

    def __exit__(self, *_exc: object) -> None:
        self.catalog.close()
        self.status.stopping()
        self.status.set_observer(None)
        if self.submitted_jobs is not None:
            self.submitted_jobs.set_change_callback(None)
        self.events.close()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._server = None
        self._thread = None

    def _handler_type(self) -> type[BaseHTTPRequestHandler]:
        catalog = self.catalog
        labels = self.labels
        favorites = self.favorites
        runtime = self.status
        events = self.events
        recipes = self.recipes
        comparisons = self.comparisons
        submitted_jobs = self.submitted_jobs
        job_config = self.job_config
        deployment_marker = self.deployment_marker
        deployment_journal = self.deployment_journal
        image_describer = self.image_describer
        identity_references = self.identity_references
        description_gate = self._description_gate
        api = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "imago"
            sys_version = ""

            # Keep-alive matters here: a gallery page pulls dozens of
            # thumbnails, and HTTP/1.0 forced a fresh connection for each one.
            protocol_version = "HTTP/1.1"
            # Without a socket timeout, every idle keep-alive connection or
            # stalled request body pins a server thread forever. Event streams
            # write a heartbeat well inside this window.
            timeout = HTTP_SOCKET_TIMEOUT_SECONDS

            def parse_request(self) -> bool:
                if not super().parse_request():
                    return False
                authorities = self.headers.get_all("Host", [])
                host, port = self.server.server_address[:2]
                if (
                    len(authorities) == 1
                    and _matches_server_authority(
                        authorities[0],
                        str(host),
                        int(port),
                    )
                ):
                    return True
                self.send_error(
                    HTTPStatus.MISDIRECTED_REQUEST,
                    "request authority does not match the local API",
                )
                self.close_connection = True
                return False

            def setup(self) -> None:
                super().setup()
                # Headers and small JSON bodies are separate writes. Disabling
                # Nagle avoids a ~40 ms delayed-ACK stall on reused sockets.
                self.connection.setsockopt(
                    socket.IPPROTO_TCP,
                    socket.TCP_NODELAY,
                    1,
                )

            def log_request(
                self,
                code: int | str = "-",
                size: int | str = "-",
            ) -> None:
                path = urlsplit(self.path).path
                quiet_poll = (
                    code == HTTPStatus.OK
                    and self.command == "GET"
                    and path in {"/health", "/v1/status", "/v1/jobs"}
                )
                log = logger.debug if quiet_poll else logger.info
                log(
                    'HTTP %s - "%s" %s %s',
                    self.address_string(),
                    self.requestline,
                    code,
                    size,
                )

            def log_message(self, format: str, *args: object) -> None:
                logger.info("HTTP %s - %s", self.address_string(), format % args)

            def _headers(
                self,
                status: HTTPStatus,
                content_type: str,
                length: int,
                *,
                cache_control: str = "no-store",
                disposition: str | None = None,
                etag: str | None = None,
                content_encoding: str | None = None,
                vary: str | None = None,
            ) -> None:
                self.send_response(status)
                if self.close_connection:
                    # Tell the client too, otherwise it waits for a reply that
                    # can never arrive on a socket about to be closed.
                    self.send_header("Connection", "close")
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(length))
                self.send_header("Cache-Control", cache_control)
                if etag is not None:
                    self.send_header("ETag", etag)
                if content_encoding is not None:
                    self.send_header("Content-Encoding", content_encoding)
                if vary is not None:
                    self.send_header("Vary", vary)
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'self'; "
                    "img-src 'self' blob: data:; "
                    "style-src 'self'; "
                    "script-src 'self'; "
                    "connect-src 'self'; "
                    "object-src 'none'; "
                    "base-uri 'none'; "
                    "frame-ancestors 'none'; "
                    "form-action 'none'",
                )
                if disposition is not None:
                    self.send_header("Content-Disposition", disposition)
                self.end_headers()

            def _accepted_encodings(self) -> dict[str, float]:
                encodings: dict[str, float] = {}
                for item in self.headers.get("Accept-Encoding", "").split(","):
                    coding, *parameters = item.strip().lower().split(";")
                    coding = coding.strip()
                    if not coding:
                        continue
                    quality = 1.0
                    for parameter in parameters:
                        name, separator, value = parameter.strip().partition("=")
                        if name.strip() == "q" and separator:
                            try:
                                quality = float(value)
                            except ValueError:
                                quality = 0.0
                    encodings[coding] = quality if 0 <= quality <= 1 else 0.0
                return encodings

            def _json(
                self,
                status: HTTPStatus,
                body: dict[str, Any],
                *,
                cache_control: str = "no-store",
                etag: str | None = None,
                revalidate: bool = False,
            ) -> None:
                """Send JSON, gzip-compressed when large and accepted.

                ``revalidate`` derives an ETag from the body so unchanged
                configuration answers a conditional request with 304. Each
                content-coding gets its own strong ETag, as HTTP requires.
                """
                encodings = self._accepted_encodings()
                variant = (
                    "gzip"
                    if encodings.get("gzip", encodings.get("*", 0.0)) > 0
                    else "identity"
                )
                if etag is not None:
                    if etag.endswith('"'):
                        etag = f'{etag[:-1]}-{variant}"'
                    if self._matches_etag(etag):
                        self._not_modified(etag, cache_control, "Accept-Encoding")
                        return
                raw = json.dumps(
                    body,
                    allow_nan=False,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode()
                large = len(raw) >= JSON_GZIP_MIN_BYTES
                coding = "gzip" if large and variant == "gzip" else None
                if revalidate and etag is None:
                    digest = blake2b(raw, digest_size=16).hexdigest()
                    etag = f'"{digest}-{variant}"'
                    cache_control = "private, no-cache"
                    if self._matches_etag(etag):
                        self._not_modified(etag, cache_control, "Accept-Encoding")
                        return
                vary = "Accept-Encoding" if large or etag is not None else None
                if coding is not None:
                    raw = gzip.compress(raw, compresslevel=5, mtime=0)
                self._headers(
                    status, "application/json; charset=utf-8", len(raw),
                    cache_control=cache_control, etag=etag,
                    content_encoding=coding, vary=vary,
                )
                self.wfile.write(raw)

            def _error(
                self,
                status: HTTPStatus,
                code: str,
                message: str,
            ) -> None:
                # A rejected request may still have an unread body sitting in
                # the socket, which would be parsed as the next request on a
                # kept-alive connection.
                if self.command in {"POST", "PUT", "PATCH"}:
                    self.close_connection = True
                self._json(
                    status,
                    {"error": {"code": code, "message": message}},
                )

            def _not_modified(
                self, etag: str, cache_control: str, vary: str | None = None,
            ) -> None:
                self.send_response(HTTPStatus.NOT_MODIFIED)
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", cache_control)
                if vary is not None:
                    self.send_header("Vary", vary)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def _matches_etag(self, etag: str) -> bool:
                header = self.headers.get("If-None-Match")
                if not header:
                    return False
                candidates = {
                    value.strip().removeprefix("W/")
                    for value in header.split(",")
                }
                return etag in candidates or "*" in candidates

            def _stream_events(self, last_event_id: int | None) -> None:
                """Serve /v1/events as a long-lived text/event-stream."""

                try:
                    subscription = events.subscribe(last_event_id)
                except SubscriberLimitError as exc:
                    self._error(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        "too_many_streams",
                        str(exc),
                    )
                    return

                self.close_connection = True
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store, no-transform")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.end_headers()

                hello: dict[str, Any] = {
                    "status": runtime.snapshot(),
                    "last_event_id": subscription.cursor,
                    "heartbeat_seconds": EVENT_HEARTBEAT_SECONDS,
                    "resumed": last_event_id is not None,
                    "replay_complete": subscription.replay_complete,
                }
                if submitted_jobs is not None:
                    try:
                        hello["counts"] = submitted_jobs.counts()
                    except Exception:  # pragma: no cover - advisory only
                        logger.debug("job counts unavailable", exc_info=True)
                try:
                    self.wfile.write(f"retry: {EVENT_RETRY_MS}\n\n".encode())
                    self.wfile.write(
                        encode_event(Event(subscription.cursor, "hello", hello))
                    )
                    while True:
                        batch = subscription.drain(EVENT_HEARTBEAT_SECONDS)
                        if batch is None:
                            break
                        if not batch:
                            self.wfile.write(b": keep-alive\n\n")
                            continue
                        self.wfile.write(
                            b"".join(encode_event(item) for item in batch)
                        )
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    logger.debug("event stream client disconnected")
                except OSError as exc:  # pragma: no cover - socket teardown
                    logger.debug("event stream ended: %s", exc)
                finally:
                    subscription.close()

            def _file(
                self,
                path: Path,
                content_type: str,
                *,
                disposition: str | None = None,
                cache_control: str = "no-store",
                etag: str | None = None,
                expected_record: ImageRecord | None = None,
                content_encoding: str | None = None,
                vary: str | None = None,
            ) -> None:
                try:
                    if (
                        expected_record is None
                        and etag is not None
                        and self._matches_etag(etag)
                    ):
                        self._not_modified(etag, cache_control, vary)
                        return
                    with path.open("rb") as fh:
                        stat = os.fstat(fh.fileno())
                        if expected_record is not None and (
                            stat.st_dev != expected_record.device
                            or stat.st_ino != expected_record.inode
                            or stat.st_size != expected_record.size
                            or stat.st_mtime_ns != expected_record.mtime_ns
                            or stat.st_ctime_ns != expected_record.ctime_ns
                        ):
                            raise FileNotFoundError(
                                "image revision changed before it was opened"
                            )
                        if etag is not None and self._matches_etag(etag):
                            self._not_modified(etag, cache_control, vary)
                            return
                        self._headers(
                            HTTPStatus.OK,
                            content_type,
                            stat.st_size,
                            cache_control=cache_control,
                            disposition=disposition,
                            etag=etag,
                            content_encoding=content_encoding,
                            vary=vary,
                        )
                        if self.command != "HEAD":
                            shutil.copyfileobj(fh, self.wfile)
                except FileNotFoundError:
                    self._error(
                        HTTPStatus.NOT_FOUND,
                        "image_not_found",
                        "image no longer exists",
                    )
                except (ConnectionError, TimeoutError):
                    # The declared Content-Length can no longer be satisfied,
                    # so the connection cannot carry another request.
                    self.close_connection = True
                    logger.debug(
                        "HTTP client disconnected while streaming %s",
                        path,
                    )

            def _ui(self, request_path: str) -> bool:
                if request_path == "/":
                    relative = Path("index.html")
                elif request_path.startswith("/assets/"):
                    relative = Path(request_path.removeprefix("/"))
                elif request_path in {"/favicon.svg", "/site.webmanifest"}:
                    relative = Path(request_path.removeprefix("/"))
                else:
                    return False
                if (
                    not relative.parts
                    or any(
                        part in {"", ".", ".."} or part.startswith(".")
                        for part in relative.parts
                    )
                ):
                    return False
                candidate = (UI_ROOT / relative).resolve()
                try:
                    candidate.relative_to(UI_ROOT)
                except ValueError:
                    return False
                if not candidate.is_file() or candidate.is_symlink():
                    return False
                content_type = UI_CONTENT_TYPES.get(candidate.suffix.lower())
                if content_type is None:
                    return False
                original_stat = candidate.stat()
                encodings = self._accepted_encodings()
                identity_quality = encodings.get(
                    "identity", 0.0 if encodings.get("*") == 0 else 0.001,
                )
                choices = [(identity_quality, 0, candidate, None)]
                for preference, coding, suffix in ((1, "gzip", ".gz"), (2, "br", ".br")):
                    quality = encodings.get(coding, encodings.get("*", 0.0))
                    compressed = candidate.with_name(candidate.name + suffix)
                    if (
                        quality > 0 and compressed.is_file()
                        and not compressed.is_symlink()
                        and compressed.stat().st_mtime_ns >= original_stat.st_mtime_ns
                    ):
                        choices.append((quality, preference, compressed, coding))
                quality, _preference, representation, coding = max(choices)
                if quality <= 0:
                    self._error(
                        HTTPStatus.NOT_ACCEPTABLE, "not_acceptable",
                        "no acceptable asset encoding is available",
                    )
                    return True
                representation_stat = representation.stat()
                self._file(
                    representation,
                    content_type,
                    content_encoding=coding,
                    vary="Accept-Encoding",
                    etag=(
                        f'"asset-{representation_stat.st_dev:x}-'
                        f'{representation_stat.st_ino:x}-'
                        f'{representation_stat.st_mtime_ns:x}-'
                        f'{representation_stat.st_ctime_ns:x}-'
                        f'{representation_stat.st_size:x}-{coding or "identity"}"'
                    ),
                    cache_control=(
                        "public, max-age=31536000, immutable"
                        if relative.parts[0] == "assets"
                        else "no-cache"
                    ),
                )
                return True

            @staticmethod
            def _query(
                raw_query: str,
                allowed: set[str],
            ) -> dict[str, str]:
                parsed = parse_qs(raw_query, keep_blank_values=True)
                unknown = set(parsed) - allowed
                if unknown:
                    raise InvalidImageRequest(
                        f"unknown query parameter: {sorted(unknown)[0]}"
                    )
                if any(len(values) != 1 for values in parsed.values()):
                    raise InvalidImageRequest(
                        "query parameters may be supplied only once"
                    )
                return {key: values[0] for key, values in parsed.items()}

            @staticmethod
            def _flag(value: str | None, name: str) -> bool:
                """Read a boolean query parameter strictly.

                A typo such as ``?favorite=yes`` silently returning the whole
                library is worse than a 400, so only the two spellings the
                interface emits are accepted.
                """
                if value is None:
                    return False
                if value in {"true", "1"}:
                    return True
                if value in {"false", "0", ""}:
                    return False
                raise InvalidImageRequest(f"{name} must be true or false")

            def do_GET(self) -> None:
                target = urlsplit(self.path)
                parts = [part for part in target.path.split("/") if part]
                try:
                    if self._ui(target.path):
                        return
                    if target.path == "/health":
                        if target.query:
                            raise InvalidImageRequest(
                                "health does not accept query parameters"
                            )
                        snapshot = runtime.snapshot()
                        status = (
                            HTTPStatus.OK
                            if snapshot["ready"]
                            else HTTPStatus.SERVICE_UNAVAILABLE
                        )
                        self._json(
                            status,
                            {
                                "status": (
                                    "ok"
                                    if snapshot["ready"]
                                    else snapshot["state"]
                                ),
                                "ready": snapshot["ready"],
                                **({"readiness_error": snapshot["readiness_error"]}
                                   if snapshot["readiness_error"] is not None else {}),
                            },
                        )
                        return
                    if target.path == "/v1/status":
                        if target.query:
                            raise InvalidImageRequest(
                                "status does not accept query parameters"
                            )
                        from .backup import storage_status
                        snapshot = runtime.snapshot()
                        snapshot["storage"] = storage_status([str(root) for root in catalog.output_roots.values()])
                        self._json(HTTPStatus.OK, snapshot)
                        return
                    if target.path == "/v1/performance":
                        if target.query:
                            raise InvalidImageRequest("performance does not accept query parameters")
                        self._json(HTTPStatus.OK, performance.PERFORMANCE.snapshot())
                        return
                    if target.path == "/v1/defaults":
                        if target.query:
                            raise InvalidImageRequest(
                                "defaults does not accept query parameters"
                            )
                        if job_config is None:
                            self._error(
                                HTTPStatus.NOT_FOUND,
                                "not_found",
                                "endpoint not found",
                            )
                            return
                        with api._defaults_lock:
                            payload = api._generation_defaults_payload(include_options=False)
                            snapshot = replace(job_config, loras=list(job_config.loras))
                        payload["options"] = api._composer_options_for(snapshot)
                        self._json(HTTPStatus.OK, payload, revalidate=True)
                        return
                    if target.path == "/v1/models":
                        if target.query or job_config is None:
                            self._error(HTTPStatus.BAD_REQUEST if target.query else HTTPStatus.NOT_FOUND, "invalid_request" if target.query else "not_found", "model catalog unavailable")
                            return
                        from .backends.registry import descriptor_for
                        from .bundles import declared_bundles, resolve_bundle
                        from .loaders import available_generation_models
                        installed = set(available_generation_models(job_config.model_root))
                        bundles = {bundle.model: bundle for bundle in declared_bundles()}
                        for model in installed - bundles.keys():
                            from .bundles import backend_for_model
                            backend = backend_for_model(job_config.model_root, model)
                            bundles[model] = resolve_bundle(job_config, model, backend)
                        models = []
                        for model, bundle in sorted(bundles.items()):
                            descriptor = descriptor_for(bundle.backend)
                            models.append({**bundle.as_json(job_config.model_root), "selectable": model in installed,
                                           "tasks": sorted(descriptor.tasks), "edit_modes": list(descriptor.edit_modes),
                                           "render_stages": list(descriptor.render_stages)})
                        self._json(HTTPStatus.OK, {"root": job_config.model_root, "models": models}, revalidate=True)
                        return
                    if target.path == "/v1/capabilities":
                        if target.query or job_config is None:
                            self._error(HTTPStatus.BAD_REQUEST if target.query else HTTPStatus.NOT_FOUND,
                                        "invalid_request" if target.query else "not_found", "capabilities unavailable")
                            return
                        from .stages import FINISH_SPECS, PRODUCT_SPECS, RENDER_SPECS
                        with api._defaults_lock:
                            options = api._composer_options_for(job_config)
                        self._json(HTTPStatus.OK, {"schema": 1, "models": options["model_backends"],
                            "stages": {key: {"id": spec.stage_id, "revision": spec.revision,
                                "inputs": [{"name": p.name, "kind": p.kind, "required": p.required} for p in spec.inputs],
                                "outputs": [{"name": p.name, "kind": p.kind} for p in spec.outputs]}
                                for key, spec in {**RENDER_SPECS, **FINISH_SPECS, **PRODUCT_SPECS}.items()}}, revalidate=True)
                        return
                    if target.path == "/v1/recipes":
                        if target.query:
                            raise InvalidImageRequest(
                                "recipes does not accept query parameters"
                            )
                        self._json(HTTPStatus.OK, recipes.as_json(), revalidate=True)
                        return
                    if target.path == "/v1/comparisons":
                        if submitted_jobs is None or job_config is None:
                            self._error(
                                HTTPStatus.NOT_FOUND,
                                "not_found",
                                "comparison generation is not enabled",
                            )
                            return
                        query = self._query(target.query, {"limit"})
                        try:
                            limit = int(query.get("limit", 20))
                            runs = comparisons.list_recent(limit)
                            options = api._comparison_options_for(job_config)
                        except (InvalidComparisonRequest, ValueError) as exc:
                            raise InvalidImageRequest(str(exc)) from exc
                        except (OSError, sqlite3.DatabaseError):
                            logger.exception("comparison listing failed")
                            self._error(
                                HTTPStatus.INTERNAL_SERVER_ERROR,
                                "comparison_store_error",
                                "comparison history is unavailable",
                            )
                            return
                        self._json(
                            HTTPStatus.OK,
                            {
                                "options": options,
                                "runs": [
                                    api._comparison_run_payload(
                                        run,
                                        include_cases=False,
                                    )
                                    for run in runs
                                ],
                            },
                        )
                        return
                    if (
                        len(parts) == 4
                        and parts[:2] == ["v1", "comparisons"]
                        and parts[3] == "export"
                    ):
                        if submitted_jobs is None or job_config is None:
                            self._error(
                                HTTPStatus.NOT_FOUND,
                                "not_found",
                                "comparison generation is not enabled",
                            )
                            return
                        query = self._query(target.query, {"format"})
                        export_format = query.get("format")
                        if export_format not in {"json", "markdown"}:
                            raise InvalidImageRequest(
                                "comparison export format must be json or "
                                "markdown"
                            )
                        try:
                            run = comparisons.get(parts[2])
                            payload = api._comparison_run_payload(
                                run,
                                include_cases=True,
                            )
                        except ComparisonNotFoundError as exc:
                            self._error(
                                HTTPStatus.NOT_FOUND,
                                "comparison_not_found",
                                str(exc.args[0]),
                            )
                            return
                        except (OSError, sqlite3.DatabaseError):
                            logger.exception("comparison export failed")
                            self._error(
                                HTTPStatus.INTERNAL_SERVER_ERROR,
                                "comparison_store_error",
                                "comparison export is unavailable",
                            )
                            return
                        review = payload.pop("review")
                        payload.pop("review_summary", None)
                        if export_format == "json":
                            raw = json.dumps(
                                comparison_export_json(payload, review),
                                allow_nan=False,
                                ensure_ascii=False,
                                indent=2,
                            ).encode()
                            content_type = "application/json; charset=utf-8"
                            extension = "json"
                        else:
                            raw = comparison_export_markdown(
                                payload,
                                review,
                            ).encode()
                            content_type = "text/markdown; charset=utf-8"
                            extension = "md"
                        self._headers(
                            HTTPStatus.OK,
                            content_type,
                            len(raw),
                            disposition=(
                                "attachment; filename="
                                f'"comparison-{parts[2]}.{extension}"'
                            ),
                        )
                        self.wfile.write(raw)
                        return
                    if (
                        len(parts) == 3
                        and parts[:2] == ["v1", "comparisons"]
                    ):
                        if target.query:
                            raise InvalidImageRequest(
                                "comparison detail does not accept query parameters"
                            )
                        if submitted_jobs is None or job_config is None:
                            self._error(
                                HTTPStatus.NOT_FOUND,
                                "not_found",
                                "comparison generation is not enabled",
                            )
                            return
                        try:
                            run = comparisons.get(parts[2])
                        except ComparisonNotFoundError as exc:
                            self._error(
                                HTTPStatus.NOT_FOUND,
                                "comparison_not_found",
                                str(exc.args[0]),
                            )
                            return
                        except (OSError, sqlite3.DatabaseError):
                            logger.exception("comparison lookup failed")
                            self._error(
                                HTTPStatus.INTERNAL_SERVER_ERROR,
                                "comparison_store_error",
                                "comparison history is unavailable",
                            )
                            return
                        self._json(
                            HTTPStatus.OK,
                            {
                                "run": api._comparison_run_payload(
                                    run,
                                    include_cases=True,
                                )
                            },
                        )
                        return
                    if target.path == "/v1/identity-references":
                        if identity_references is None:
                            self._error(
                                HTTPStatus.NOT_FOUND,
                                "not_found",
                                "endpoint not found",
                            )
                            return
                        if target.query:
                            raise InvalidImageRequest(
                                "identity references does not accept query parameters"
                            )
                        self._json(
                            HTTPStatus.OK,
                            {
                                "references": [
                                    reference.as_json()
                                    for reference
                                    in identity_references.list_recent()
                                ],
                            },
                        )
                        return
                    if target.path == "/v1/events":
                        query = self._query(target.query, {"last_event_id"})
                        raw_cursor = self.headers.get(
                            "Last-Event-ID"
                        ) or query.get("last_event_id")
                        cursor: int | None = None
                        if raw_cursor:
                            try:
                                cursor = int(raw_cursor)
                            except ValueError as exc:
                                raise InvalidImageRequest(
                                    "last_event_id must be an integer"
                                ) from exc
                            if cursor < 0:
                                raise InvalidImageRequest(
                                    "last_event_id must not be negative"
                                )
                        self._stream_events(cursor)
                        return
                    if (
                        len(parts) == 4
                        and parts[:2] == ["v1", "identity-references"]
                        and parts[3] == "thumbnail"
                    ):
                        if identity_references is None or target.query:
                            self._error(
                                HTTPStatus.NOT_FOUND,
                                "not_found",
                                "identity reference not found",
                            )
                            return
                        try:
                            path = identity_references.thumbnail(parts[2])
                        except InvalidIdentityReference:
                            self._error(
                                HTTPStatus.NOT_FOUND,
                                "identity_reference_not_found",
                                "identity reference not found",
                            )
                            return
                        self._file(
                            path,
                            "image/webp",
                            cache_control=(
                                "private, max-age=31536000, immutable"
                            ),
                            etag=f'"{parts[2]}-thumbnail"',
                        )
                        return
                    if (
                        len(parts) == 3
                        and parts[:2] == ["v1", "identity-references"]
                    ):
                        if identity_references is None or target.query:
                            self._error(
                                HTTPStatus.NOT_FOUND,
                                "not_found",
                                "identity reference not found",
                            )
                            return
                        try:
                            path = identity_references.resolve(parts[2])
                        except InvalidIdentityReference:
                            self._error(
                                HTTPStatus.NOT_FOUND,
                                "identity_reference_not_found",
                                "identity reference not found",
                            )
                            return
                        self._file(
                            path,
                            "image/png",
                            cache_control="private, max-age=31536000, immutable",
                            etag=f'"{parts[2]}"',
                        )
                        return
                    if target.path == "/v1/jobs":
                        if submitted_jobs is None:
                            self._error(
                                HTTPStatus.NOT_FOUND,
                                "not_found",
                                "endpoint not found",
                            )
                            return
                        query = self._query(
                            target.query,
                            {"limit", "cursor"},
                        )
                        try:
                            limit = int(
                                query.get("limit", DEFAULT_PAGE_SIZE)
                            )
                        except ValueError as exc:
                            raise InvalidImageRequest(
                                "limit must be an integer"
                            ) from exc
                        try:
                            jobs, next_cursor = submitted_jobs.list_recent_json(
                                limit=limit,
                                cursor=query.get("cursor"),
                            )
                        except InvalidJobRequest as exc:
                            raise InvalidImageRequest(str(exc)) from exc
                        self._json(
                            HTTPStatus.OK,
                            {
                                "jobs": jobs,
                                "counts": submitted_jobs.counts(),
                                "next_cursor": next_cursor,
                            },
                        )
                        return
                    if len(parts) == 4 and parts[:2] == ["v1", "jobs"] and parts[3] == "program":
                        if target.query or submitted_jobs is None or job_config is None:
                            self._error(HTTPStatus.BAD_REQUEST if target.query else HTTPStatus.NOT_FOUND, "invalid_request" if target.query else "not_found", "job program unavailable")
                            return
                        from .planning import resolve_execution_plan
                        job = submitted_jobs.get(parts[2])
                        if job.config_snapshot is None:
                            self._error(HTTPStatus.NOT_FOUND, "not_found", "job program unavailable")
                            return
                        self._json(HTTPStatus.OK, {"program": resolve_execution_plan(job.render_config(job_config)).as_json()})
                        return
                    if len(parts) == 3 and parts[:2] == ["v1", "jobs"]:
                        if target.query:
                            raise InvalidImageRequest(
                                "job status does not accept query parameters"
                            )
                        if submitted_jobs is None:
                            self._error(
                                HTTPStatus.NOT_FOUND,
                                "not_found",
                                "endpoint not found",
                            )
                            return
                        self._json(
                            HTTPStatus.OK,
                            {"job": submitted_jobs.get(parts[2]).as_json()},
                        )
                        return
                    if target.path in ("/v1/labels", "/v1/labels/batch"):
                        if labels is None:
                            self._error(
                                HTTPStatus.NOT_FOUND,
                                "not_found",
                                "labelling is not enabled",
                            )
                            return
                        recorded = labels.all()
                        if target.path == "/v1/labels":
                            if target.query:
                                raise InvalidLabelRequest(
                                    "labels does not accept query parameters"
                                )
                            self._json(
                                HTTPStatus.OK,
                                {
                                    "labels": [
                                        label.as_json()
                                        for label in sorted(
                                            recorded.values(),
                                            key=lambda item: item.path,
                                        )
                                    ],
                                    "summary": labels.summary(),
                                },
                            )
                            return
                        query = self._query(
                            target.query,
                            {"size", "include_labelled"},
                        )
                        try:
                            size = int(query.get("size", DEFAULT_BATCH_SIZE))
                        except ValueError as exc:
                            raise InvalidLabelRequest(
                                "size must be an integer"
                            ) from exc
                        include = query.get("include_labelled") == "true"
                        records = catalog.snapshot()
                        batch = select_batch(
                            records,
                            recorded,
                            size=size,
                            include_labelled=include,
                        )
                        remaining = sum(
                            1
                            for record in records
                            if record.relative_path not in recorded
                        )
                        self._json(
                            HTTPStatus.OK,
                            {
                                "images": [
                                    dict(
                                        record.as_json(),
                                        verdict=(
                                            recorded[record.relative_path].verdict
                                            if record.relative_path in recorded
                                            else None
                                        ),
                                    )
                                    for record in batch
                                ],
                                "remaining": remaining,
                                "total": len(records),
                                "summary": labels.summary(),
                            },
                        )
                        return
                    if target.path == "/v1/images":
                        query = self._query(
                            target.query,
                            {"limit", "cursor", "q", "origin", "favorite"},
                        )
                        try:
                            limit = int(query.get("limit", DEFAULT_PAGE_SIZE))
                        except ValueError as exc:
                            raise InvalidImageRequest(
                                "limit must be an integer"
                            ) from exc
                        favorite_ids = favorites.ids()
                        records, next_cursor, total = catalog.search(
                            limit=limit,
                            cursor=query.get("cursor"),
                            query=query.get("q"),
                            origin=query.get("origin"),
                            favorites=(
                                favorite_ids
                                if self._flag(query.get("favorite"), "favorite")
                                else None
                            ),
                        )
                        self._json(
                            HTTPStatus.OK,
                            {
                                "images": [
                                    record.as_json(
                                        favorite=(
                                            record.image_id in favorite_ids
                                        )
                                    )
                                    for record in records
                                ],
                                "next_cursor": next_cursor,
                                "total": total,
                                "favorites": len(favorite_ids),
                            },
                        )
                        return
                    if target.path == "/v1/images/resolve":
                        query = self._query(target.query, {"path"})
                        output_path = query.get("path")
                        if not output_path:
                            raise InvalidImageRequest(
                                "path query parameter is required"
                            )
                        resolved = catalog.resolve_output_path(output_path)
                        self._json(
                            HTTPStatus.OK,
                            {
                                "image": resolved.as_json(
                                    favorite=favorites.contains(
                                        resolved.image_id
                                    )
                                )
                            },
                        )
                        return
                    if len(parts) >= 3 and parts[:2] == ["v1", "images"]:
                        image_id = parts[2]
                        if len(parts) == 3:
                            query = self._query(target.query, {"rev"})
                            record = catalog.get(image_id)
                            requested_revision = query.get("rev")
                            if (
                                requested_revision is not None
                                and requested_revision != record.revision
                            ):
                                raise ImageNotFoundError(
                                    "image revision no longer exists: "
                                    f"{image_id}"
                                )
                            media_type = {
                                "PNG": "image/png",
                                "JPEG": "image/jpeg",
                                "WEBP": "image/webp",
                            }[record.image_format]
                            disposition = (
                                "inline; filename*=UTF-8''"
                                + quote(record.path.name, safe="")
                            )
                            self._file(
                                record.path,
                                media_type,
                                disposition=disposition,
                                cache_control=(
                                    IMAGE_CACHE_CONTROL
                                    if requested_revision is not None
                                    else "private, no-cache"
                                ),
                                etag=f'"{record.image_id}-{record.revision}"',
                                expected_record=record,
                            )
                            return
                        if len(parts) == 4 and parts[3] == "thumbnail":
                            # Versioned URLs can be cached immutably; reject an
                            # old token rather than serving new bytes under it.
                            query = self._query(
                                target.query,
                                {"max_side", "rev"},
                            )
                            try:
                                max_side = int(
                                    query.get(
                                        "max_side",
                                        DEFAULT_THUMBNAIL_SIDE,
                                    )
                                )
                            except ValueError as exc:
                                raise InvalidImageRequest(
                                    "max_side must be an integer"
                                ) from exc
                            record = catalog.get(image_id)
                            requested_revision = query.get("rev")
                            if (
                                requested_revision is not None
                                and requested_revision != record.revision
                            ):
                                raise ImageNotFoundError(
                                    "image revision no longer exists: "
                                    f"{image_id}"
                                )
                            etag = (
                                f'"{record.image_id}-{record.revision}'
                                f'-{max_side}"'
                            )
                            cache_control = (
                                THUMBNAIL_CACHE_CONTROL
                                if requested_revision is not None
                                else "private, no-cache"
                            )
                            if self._matches_etag(etag):
                                self._not_modified(
                                    etag,
                                    cache_control,
                                )
                                return
                            self._file(
                                catalog.thumbnail(
                                    image_id,
                                    max_side,
                                    expected_revision=record.revision,
                                ),
                                "image/webp",
                                cache_control=cache_control,
                                etag=etag,
                            )
                            return
                        if len(parts) == 4 and parts[3] == "generation-data":
                            if target.query:
                                raise InvalidImageRequest(
                                    "generation-data does not accept query parameters"
                                )
                            record = catalog.get(image_id)
                            self._json(
                                HTTPStatus.OK,
                                catalog.generation_data(
                                    image_id, expected_revision=record.revision,
                                ),
                                cache_control="private, no-cache",
                                etag=f'"generation-{image_id}-{record.revision}"',
                            )
                            return
                    self._error(
                        HTTPStatus.NOT_FOUND,
                        "not_found",
                        "endpoint not found",
                    )
                except ImageNotFoundError as exc:
                    self._error(
                        HTTPStatus.NOT_FOUND,
                        "image_not_found",
                        str(exc),
                    )
                except JobNotFoundError as exc:
                    self._error(
                        HTTPStatus.NOT_FOUND,
                        "job_not_found",
                        str(exc),
                    )
                except GenerationDataNotFoundError:
                    self._error(
                        HTTPStatus.NOT_FOUND,
                        "generation_data_not_found",
                        "image has no embedded imago generation data",
                    )
                except InvalidLabelRequest as exc:
                    self._error(
                        HTTPStatus.BAD_REQUEST,
                        "invalid_request",
                        str(exc),
                    )
                except InvalidImageRequest as exc:
                    self._error(
                        HTTPStatus.BAD_REQUEST,
                        "invalid_request",
                        str(exc),
                    )
                except InvalidGenerationDataError as exc:
                    self._error(
                        HTTPStatus.UNPROCESSABLE_ENTITY,
                        "invalid_generation_data",
                        str(exc),
                    )
                except FileNotFoundError:
                    self._error(
                        HTTPStatus.NOT_FOUND,
                        "image_not_found",
                        "image no longer exists",
                    )
                except OSError as exc:
                    logger.exception("image API request failed")
                    self._error(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        "io_error",
                        str(exc),
                    )
                except (sqlite3.DatabaseError, SubmittedJobSchemaError):
                    logger.exception("submitted-job status request failed")
                    self._error(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        "job_store_error",
                        "submitted-job state is unavailable",
                    )

            def _cancel_job(self, job_id: str, raw_query: str) -> None:
                if submitted_jobs is None:
                    self._error(
                        HTTPStatus.NOT_FOUND,
                        "not_found",
                        "endpoint not found",
                    )
                    return
                if raw_query:
                    self._error(
                        HTTPStatus.BAD_REQUEST,
                        "invalid_request",
                        "job cancellation does not accept query parameters",
                    )
                    return
                try:
                    job = submitted_jobs.get(job_id)
                    if job.state == "running":
                        if not runtime.request_cancel(job_id):
                            self._error(HTTPStatus.CONFLICT, "job_not_cancellable", "job is not active in this worker")
                            return
                        if not submitted_jobs.request_cancel(job_id):
                            runtime.clear_cancel(job_id)
                            self._error(HTTPStatus.CONFLICT, "job_not_cancellable", "job is not active in this worker")
                            return
                        self._json(HTTPStatus.ACCEPTED, {"cancelling": True})
                        return
                    submitted_jobs.cancel(job_id)
                except JobNotFoundError as exc:
                    self._error(
                        HTTPStatus.NOT_FOUND,
                        "job_not_found",
                        str(exc),
                    )
                    return
                except JobNotCancellableError as exc:
                    self._error(
                        HTTPStatus.CONFLICT,
                        "job_not_cancellable",
                        str(exc),
                    )
                    return
                self._headers(HTTPStatus.NO_CONTENT, "application/json", 0)

            def _clear_queued_jobs(self, raw_query: str) -> None:
                if submitted_jobs is None:
                    self._error(
                        HTTPStatus.NOT_FOUND,
                        "not_found",
                        "endpoint not found",
                    )
                    return
                try:
                    query = self._query(raw_query, {"state"})
                except InvalidImageRequest as exc:
                    self._error(
                        HTTPStatus.BAD_REQUEST,
                        "invalid_request",
                        str(exc),
                    )
                    return
                # Clearing the backlog is destructive, so the caller has to
                # name the state it means to drop instead of relying on a
                # bare DELETE on the collection.
                if query.get("state") != "queued":
                    self._error(
                        HTTPStatus.BAD_REQUEST,
                        "invalid_request",
                        "clearing jobs requires state=queued",
                    )
                    return
                cancelled = submitted_jobs.cancel_queued_jobs()
                cleared = len(cancelled)
                counts = submitted_jobs.counts()
                if cleared:
                    comparison_ids = sorted(
                        {
                            run_id
                            for job in cancelled
                            if (
                                run_id := comparison_run_id_from_subdir(
                                    job.output_subdir
                                )
                            )
                            is not None
                        }
                    )
                    events.publish(
                        "jobs",
                        {
                            "event": "cleared",
                            "cleared": cleared,
                            "counts": counts,
                            "comparison_ids": comparison_ids,
                        },
                    )
                    api._prune_comparison_runs()
                self._json(
                    HTTPStatus.OK,
                    {"cleared": cleared, "counts": counts},
                )

            def _reject_cross_origin_mutation(self) -> bool:
                fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
                if fetch_site == "cross-site":
                    self._error(
                        HTTPStatus.FORBIDDEN,
                        "cross_origin_forbidden",
                        "cross-site mutation requests are forbidden",
                    )
                    return True
                origin = (self.headers.get("Origin") or "").strip()
                if origin:
                    if origin.lower() == "null":
                        self._error(
                            HTTPStatus.FORBIDDEN,
                            "cross_origin_forbidden",
                            "null origin mutation requests are forbidden",
                        )
                        return True
                    parsed_origin = urlsplit(origin)
                    host_header = (self.headers.get("Host") or "").strip()
                    host, port = self.server.server_address[:2]
                    origin_authority = parsed_origin.netloc
                    forwarded_match = False
                    if origin_authority:
                        peer = str(self.client_address[0]) if self.client_address else ""
                        try:
                            is_loopback_peer = bool(peer) and ipaddress.ip_address(peer).is_loopback
                        except ValueError:
                            is_loopback_peer = False
                        if is_loopback_peer:
                            forwarded_host = (
                                (self.headers.get("X-Forwarded-Host") or "")
                                .split(",", 1)[0]
                                .strip()
                            )
                            if forwarded_host and origin_authority.casefold() == forwarded_host.casefold():
                                forwarded_match = True
                    if (
                        not origin_authority
                        or (
                            fetch_site != "same-origin"
                            and not forwarded_match
                            and origin_authority.casefold() != host_header.casefold()
                            and not _matches_server_authority(
                                origin_authority,
                                str(host),
                                int(port),
                            )
                        )
                    ):
                        self._error(
                            HTTPStatus.FORBIDDEN,
                            "cross_origin_forbidden",
                            "cross-origin mutation requests are forbidden",
                        )
                        return True
                return False

            def _reject_cors_simple_content_type(self) -> bool:
                raw_ct = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                if raw_ct in {
                    "text/plain",
                    "application/x-www-form-urlencoded",
                    "multipart/form-data",
                }:
                    self._error(
                        HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                        "unsupported_media_type",
                        "simple cross-origin content types are not allowed",
                    )
                    return True
                return False

            def do_DELETE(self) -> None:
                if self._reject_cross_origin_mutation():
                    return
                if _deployment_active(
                    deployment_marker,
                    deployment_journal,
                ):
                    self._error(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        "service_unavailable",
                        "updates are paused during deployment",
                    )
                    return
                target = urlsplit(self.path)
                parts = [part for part in target.path.split("/") if part]
                if (
                    len(parts) == 3
                    and parts[:2] == ["v1", "comparisons"]
                ):
                    if target.query:
                        self._error(
                            HTTPStatus.BAD_REQUEST,
                            "invalid_request",
                            "comparison deletion does not accept query parameters",
                        )
                        return
                    if submitted_jobs is None or job_config is None:
                        self._error(
                            HTTPStatus.NOT_FOUND,
                            "not_found",
                            "comparison generation is not enabled",
                        )
                        return
                    with api._comparison_delete_lock:
                        try:
                            run = comparisons.get(parts[2])
                        except ComparisonNotFoundError as exc:
                            self._error(
                                HTTPStatus.NOT_FOUND,
                                "comparison_not_found",
                                str(exc.args[0]),
                            )
                            return
                        try:
                            active = []
                            for case in run["cases"]:
                                for variant in case["variants"]:
                                    job_id = variant.get("job_id")
                                    if not isinstance(job_id, str):
                                        continue
                                    try:
                                        job = submitted_jobs.get(job_id)
                                    except JobNotFoundError:
                                        continue
                                    if job.state in {"queued", "running"}:
                                        active.append(job_id)
                            if active:
                                self._error(
                                    HTTPStatus.CONFLICT,
                                    "comparison_active",
                                    "an active comparison cannot be deleted",
                                )
                                return
                            api._delete_comparison_output(parts[2])
                            comparisons.delete(parts[2])
                            catalog.invalidate()
                        except (OSError, sqlite3.DatabaseError):
                            logger.exception("comparison deletion failed")
                            self._error(
                                HTTPStatus.INTERNAL_SERVER_ERROR,
                                "comparison_store_error",
                                "comparison could not be deleted",
                            )
                            return
                    self._headers(
                        HTTPStatus.NO_CONTENT,
                        "application/json",
                        0,
                    )
                    return
                if (
                    len(parts) == 3
                    and parts[:2] == ["v1", "recipes"]
                    and not target.query
                ):
                    try:
                        recipes.delete(parts[2])
                    except ProtectedRecipeError as exc:
                        self._error(
                            HTTPStatus.CONFLICT,
                            "protected_recipe",
                            str(exc),
                        )
                        return
                    except RecipeNotFoundError:
                        self._error(
                            HTTPStatus.NOT_FOUND,
                            "recipe_not_found",
                            "recipe not found",
                        )
                        return
                    except OSError:
                        logger.exception("recipe deletion failed")
                        self._error(
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                            "recipe_store_error",
                            "recipes are unavailable",
                        )
                        return
                    self._headers(
                        HTTPStatus.NO_CONTENT,
                        "application/json",
                        0,
                    )
                    return
                if target.path == "/v1/jobs":
                    self._clear_queued_jobs(target.query)
                    return
                if len(parts) == 3 and parts[:2] == ["v1", "jobs"]:
                    self._cancel_job(parts[2], target.query)
                    return
                if (
                    len(parts) == 4
                    and parts[:2] == ["v1", "images"]
                    and parts[3] == "favorite"
                    and not target.query
                ):
                    self._set_favorite(parts[2], False)
                    return
                if (
                    len(parts) != 3
                    or parts[:2] != ["v1", "images"]
                    or target.query
                ):
                    self._error(
                        HTTPStatus.NOT_FOUND,
                        "not_found",
                        "endpoint not found",
                    )
                    return
                try:
                    record = catalog.delete(parts[2])
                    favorites.remove(record.image_id)
                    events.publish(
                        "images",
                        {
                            "outputs": [],
                            "count": 0,
                            "deleted": [record.image_id],
                        },
                    )
                    self._headers(
                        HTTPStatus.NO_CONTENT,
                        "application/json",
                        0,
                    )
                except ImageNotFoundError as exc:
                    self._error(
                        HTTPStatus.NOT_FOUND,
                        "image_not_found",
                        str(exc),
                    )
                except OSError as exc:
                    logger.exception("image deletion failed")
                    self._error(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        "io_error",
                        str(exc),
                    )

            def do_POST(self) -> None:
                if self._reject_cross_origin_mutation():
                    return
                if _deployment_active(
                    deployment_marker,
                    deployment_journal,
                ):
                    self._error(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        "service_unavailable",
                        "updates are paused during deployment",
                    )
                    return
                target = urlsplit(self.path)
                parts = [part for part in target.path.split("/") if part]
                if target.path in {"/v1/source/pause", "/v1/source/resume"}:
                    if self._reject_cors_simple_content_type():
                        return
                    if target.query:
                        self._error(HTTPStatus.BAD_REQUEST, "invalid_request", "source controls do not accept query parameters")
                        return
                    runtime.pause_source(target.path.endswith("/pause"))
                    self._json(HTTPStatus.OK, {"source_paused": runtime.source_paused})
                    return
                if (
                    len(parts) == 4
                    and parts[:2] == ["v1", "images"]
                    and parts[3] == "describe"
                    and image_describer is not None
                ):
                    if self._reject_cors_simple_content_type():
                        return
                    # A stored image carries no request body, so this route
                    # skips the upload machinery below entirely.
                    self._describe_catalog_image(parts[2], target.query)
                    return
                is_program_preview = target.path == "/v1/program/preview"
                is_generation_preview = target.path in {"/v1/generation/validate", "/v1/plans/preview", "/v1/program/preview"} and submitted_jobs is not None and job_config is not None
                is_jobs = target.path == "/v1/jobs" and submitted_jobs is not None
                is_promote = len(parts) == 4 and parts[:2] == ["v1", "jobs"] and parts[3] == "promote" and submitted_jobs is not None and job_config is not None
                is_labels = target.path == "/v1/labels" and labels is not None
                is_bulk_delete = target.path == "/v1/images/delete"
                is_archive = target.path == "/v1/images/archive"
                is_recipes = target.path == "/v1/recipes"
                is_comparisons = (
                    target.path == "/v1/comparisons"
                    and submitted_jobs is not None
                    and job_config is not None
                )
                is_comparison_preview = (
                    target.path == "/v1/comparisons/preview"
                    and submitted_jobs is not None
                    and job_config is not None
                )
                is_description = (
                    target.path == "/v1/images/describe"
                    and image_describer is not None
                )
                is_edit_reference = target.path == "/v1/edit-references" and identity_references is not None
                is_identity_reference = (
                    target.path == "/v1/identity-references"
                    and identity_references is not None
                )
                if not (
                    is_jobs
                    or is_promote
                    or is_generation_preview
                    or is_labels
                    or is_description
                    or is_identity_reference
                    or is_edit_reference
                    or is_bulk_delete
                    or is_archive
                    or is_recipes
                    or is_comparisons
                    or is_comparison_preview
                ):
                    self._method_not_allowed()
                    return
                if target.query and (not is_edit_reference or set(parse_qs(target.query)) != {"kind"}):
                    self._error(
                        HTTPStatus.BAD_REQUEST,
                        "invalid_request",
                        "this endpoint does not accept these query parameters",
                    )
                    return
                if self.headers.get("Transfer-Encoding") is not None:
                    self._error(
                        HTTPStatus.BAD_REQUEST,
                        "invalid_request",
                        "transfer encoding is not supported",
                    )
                    return
                content_type = self.headers.get_content_type()
                supported_content_types = (
                    IMAGE_DESCRIPTION_CONTENT_TYPES
                    if is_description or is_identity_reference or is_edit_reference
                    else {"application/json"}
                )
                if content_type not in supported_content_types:
                    self._error(
                        HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                        "unsupported_media_type",
                        (
                            "Content-Type must be image/png, image/jpeg, or "
                            "image/webp"
                            if is_description or is_identity_reference or is_edit_reference
                            else "Content-Type must be application/json"
                        ),
                    )
                    return
                raw_length = self.headers.get("Content-Length")
                if raw_length is None:
                    self._error(
                        HTTPStatus.LENGTH_REQUIRED,
                        "length_required",
                        "Content-Length is required",
                    )
                    return
                try:
                    length = int(raw_length)
                except ValueError:
                    self._error(
                        HTTPStatus.BAD_REQUEST,
                        "invalid_request",
                        "Content-Length must be an integer",
                    )
                    return
                if length < 0:
                    self._error(
                        HTTPStatus.BAD_REQUEST,
                        "invalid_request",
                        "Content-Length must not be negative",
                    )
                    return
                max_length = (
                    MAX_IMAGE_DESCRIPTION_BYTES
                    if is_description or is_identity_reference or is_edit_reference
                    else MAX_JOB_REQUEST_BYTES
                )
                if length > max_length:
                    self._error(
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        "request_too_large",
                        (
                            (
                                "image upload"
                                if is_description or is_identity_reference or is_edit_reference
                                else "job request"
                            )
                            + f" must be at most {max_length} bytes"
                        ),
                    )
                    return
                raw = self.rfile.read(length)
                if len(raw) != length:
                    self._error(
                        HTTPStatus.BAD_REQUEST,
                        "invalid_request",
                        "request body ended before Content-Length bytes arrived",
                    )
                    return
                if is_description:
                    if not description_gate.acquire(blocking=False):
                        self._error(
                            HTTPStatus.CONFLICT,
                            "description_busy",
                            "another image description is already running",
                        )
                        return
                    try:
                        result = image_describer(raw, content_type)
                    except InvalidImageDescription as exc:
                        self._error(
                            HTTPStatus.BAD_REQUEST,
                            "invalid_image",
                            str(exc),
                        )
                        return
                    except Exception:
                        logger.exception("image description failed")
                        self._error(
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                            "description_failed",
                            "Qwen could not describe the image",
                        )
                        return
                    finally:
                        description_gate.release()
                    self._json(HTTPStatus.OK, result.as_json())
                    return
                if is_identity_reference or is_edit_reference:
                    try:
                        if is_edit_reference:
                            kind = parse_qs(target.query).get("kind", ["source"])
                            if len(kind) != 1 or kind[0] not in {"source", "mask"}:
                                raise InvalidIdentityReference("edit upload kind must be source or mask")
                            reference = identity_references.put_edit(raw, content_type, kind[0])
                        else:
                            reference = identity_references.put(raw, content_type)
                    except InvalidIdentityReference as exc:
                        self._error(
                            HTTPStatus.BAD_REQUEST,
                            "invalid_identity_reference",
                            str(exc),
                        )
                        return
                    except OSError:
                        logger.exception("identity reference storage failed")
                        self._error(
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                            "identity_reference_store_error",
                            "identity reference storage is unavailable",
                        )
                        return
                    self._json(
                        HTTPStatus.CREATED,
                        {"reference": reference.as_json()},
                    )
                    return
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except (
                    UnicodeDecodeError,
                    json.JSONDecodeError,
                    RecursionError,
                    ValueError,
                ):
                    self._error(
                        HTTPStatus.BAD_REQUEST,
                        "invalid_json",
                        "request body must be valid UTF-8 JSON",
                    )
                    return
                if is_promote:
                    try:
                        if not isinstance(payload, dict) or set(payload) - {"enhancement"}:
                            raise InvalidJobRequest("promotion accepts only enhancement")
                        original = submitted_jobs.get(parts[2])
                        if not original.config_snapshot or not original.config_snapshot.get("draft") or original.state != "succeeded":
                            raise InvalidJobRequest("promotion requires a succeeded draft job")
                        request = {"prompt": original.prompt, "promote": original.job_id,
                                   "params": {"seed": original.config_snapshot["seed"]}}
                        if "enhancement" in payload:
                            request["enhancement"] = payload["enhancement"]
                        with api._defaults_lock:
                            output = recipes.default_output()
                            job = submitted_jobs.submit(
                                request,
                                job_config,
                                default_output=(
                                    output["subdir"],
                                    output.get("format"),
                                ),
                            )
                    except JobNotFoundError:
                        self._error(HTTPStatus.NOT_FOUND, "job_not_found", "submitted job not found")
                        return
                    except InvalidJobRequest as exc:
                        self._error(HTTPStatus.BAD_REQUEST, "invalid_job", str(exc))
                        return
                    self._json(HTTPStatus.ACCEPTED, {"job": job.as_json()})
                    return
                if is_generation_preview:
                    try:
                        if not isinstance(payload, dict):
                            raise InvalidJobRequest("request body must be a JSON object")
                        with api._defaults_lock:
                            output = recipes.default_output()
                            if is_program_preview and not payload.get("prompt"):
                                payload = {**payload, "prompt": "program preview"}
                            preview = submitted_jobs.preview(
                                payload, job_config,
                                identity_references.resolve if identity_references is not None else None,
                                (output.get("subdir", ""), output.get("format")),
                            )
                    except InvalidJobRequest as exc:
                        self._error(HTTPStatus.BAD_REQUEST, "invalid_job", str(exc))
                        return
                    self._json(HTTPStatus.OK, preview)
                    return
                if is_bulk_delete:
                    self._delete_images(payload)
                    return
                if is_archive:
                    self._archive_images(payload)
                    return
                if is_recipes:
                    try:
                        recipe = recipes.create(payload)
                    except InvalidRecipeRequest as exc:
                        self._error(
                            HTTPStatus.BAD_REQUEST,
                            "invalid_recipe",
                            str(exc),
                        )
                        return
                    except OSError:
                        logger.exception("recipe creation failed")
                        self._error(
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                            "recipe_store_error",
                            "recipes are unavailable",
                        )
                        return
                    self._json(
                        HTTPStatus.CREATED,
                        {"recipe": recipe.as_json()},
                    )
                    return
                if is_comparison_preview:
                    try:
                        with api._defaults_lock:
                            preview = preview_comparison(payload, job_config)
                    except (InvalidComparisonRequest, InvalidJobRequest) as exc:
                        self._error(
                            HTTPStatus.BAD_REQUEST,
                            "invalid_comparison",
                            str(exc),
                        )
                        return
                    self._json(
                        HTTPStatus.OK,
                        {"preview": preview},
                    )
                    return
                if is_comparisons:
                    run: dict[str, Any] | None = None
                    try:
                        with api._defaults_lock:
                            plan, requests = plan_comparison(
                                payload,
                                job_config,
                            )

                            def persist_plan(
                                staged: Any,
                                transaction: sqlite3.Connection,
                            ) -> None:
                                nonlocal run
                                run = comparisons.create(
                                    attach_job_ids(
                                        plan,
                                        [job.job_id for job in staged],
                                    ),
                                    connection=transaction,
                                )

                            submitted_jobs.submit_many(
                                requests,
                                job_config,
                                before_commit=persist_plan,
                                allow_reserved_output=True,
                                allow_comparison_trigger_omissions=True,
                            )
                    except (InvalidComparisonRequest, InvalidJobRequest) as exc:
                        self._error(
                            HTTPStatus.BAD_REQUEST,
                            "invalid_comparison",
                            str(exc),
                        )
                        return
                    except (
                        OSError,
                        sqlite3.DatabaseError,
                        SubmittedJobSchemaError,
                    ):
                        logger.exception("comparison creation failed")
                        self._error(
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                            "comparison_store_error",
                            "comparison run could not be created",
                        )
                        return
                    if run is None:
                        raise RuntimeError(
                            "comparison plan was not persisted"
                        )
                    api._prune_comparison_runs()
                    self._json(
                        HTTPStatus.ACCEPTED,
                        {
                            "run": api._comparison_run_payload(
                                run,
                                include_cases=True,
                            )
                        },
                    )
                    return
                if is_labels:
                    try:
                        if not isinstance(payload, dict):
                            raise InvalidLabelRequest(
                                "request body must be a JSON object"
                            )
                        entries = payload.get("labels")
                        if not isinstance(entries, list):
                            raise InvalidLabelRequest(
                                "labels must be a list"
                            )
                        staged: list[Label] = []
                        for entry in entries:
                            if not isinstance(entry, dict):
                                raise InvalidLabelRequest(
                                    "each label must be a JSON object"
                                )
                            path_value = entry.get("path")
                            verdict = entry.get("verdict")
                            if not isinstance(path_value, str):
                                raise InvalidLabelRequest(
                                    "each label needs a path"
                                )
                            if not isinstance(verdict, str):
                                raise InvalidLabelRequest(
                                    "each label needs a verdict"
                                )
                            note = entry.get("note", "")
                            staged.append(
                                Label(
                                    path=path_value,
                                    verdict=verdict,
                                    note=str(note) if note is not None else "",
                                )
                            )
                        staged = labels.validate(staged)
                        thumbnails = _label_thumbnail_sources(catalog, staged)
                        saved = labels.record(staged, thumbnails=thumbnails)
                    except InvalidLabelRequest as exc:
                        self._error(
                            HTTPStatus.BAD_REQUEST,
                            "invalid_request",
                            str(exc),
                        )
                        return
                    except OSError as exc:
                        self._error(
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                            "label_store_unavailable",
                            str(exc),
                        )
                        return
                    self._json(
                        HTTPStatus.OK,
                        {
                            "saved": saved,
                            "captured": len(thumbnails),
                            "summary": labels.summary(),
                        },
                    )
                    return
                try:
                    if not isinstance(payload, dict):
                        raise InvalidJobRequest(
                            "request body must be a JSON object"
                        )
                    # Default selection/updates and submitted-job snapshots
                    # share one lock, so a job sees one complete recipe.
                    identity_guard = (
                        identity_references.submission_guard()
                        if (
                            identity_references is not None
                            and (
                                payload.get("identity") is not None
                                or payload.get("control") is not None
                                or payload.get("style_reference") is not None
                                or payload.get("edit") is not None
                            )
                        )
                        else nullcontext()
                    )
                    with api._defaults_lock, identity_guard:
                        default_output = (
                            recipes.default_output()
                            if job_config is not None
                            else None
                        )
                        job = submitted_jobs.submit(
                            payload,
                            job_config,
                            (
                                identity_references.resolve
                                if identity_references is not None
                                else None
                            ),
                            (
                                (
                                    default_output.get("subdir", ""),
                                    default_output.get("format"),
                                )
                                if default_output is not None
                                else None
                            ),
                        )
                except InvalidJobRequest as exc:
                    self._error(
                        HTTPStatus.BAD_REQUEST,
                        "invalid_job",
                        str(exc),
                    )
                    return
                except (
                    OSError,
                    sqlite3.DatabaseError,
                    SubmittedJobSchemaError,
                ):
                    logger.exception("submitted-job creation failed")
                    self._error(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        "job_store_error",
                        "submitted-job state is unavailable",
                    )
                    return
                self._json(
                    HTTPStatus.ACCEPTED,
                    {"job": job.as_json()},
                )

            def do_PUT(self) -> None:
                if self._reject_cross_origin_mutation():
                    return
                if _deployment_active(
                    deployment_marker,
                    deployment_journal,
                ):
                    self._error(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        "service_unavailable",
                        "updates are paused during deployment",
                    )
                    return
                target = urlsplit(self.path)
                parts = [part for part in target.path.split("/") if part]
                if (
                    len(parts) == 4
                    and parts[:2] == ["v1", "images"]
                    and parts[3] == "favorite"
                    and not target.query
                ):
                    self._set_favorite(parts[2], True)
                    return
                is_defaults = target.path == "/v1/defaults"
                is_recipe = (
                    len(parts) == 3
                    and parts[:2] == ["v1", "recipes"]
                )
                is_comparison = (
                    len(parts) == 3
                    and parts[:2] == ["v1", "comparisons"]
                    and submitted_jobs is not None
                    and job_config is not None
                )
                is_comparison_review = (
                    len(parts) == 4
                    and parts[:2] == ["v1", "comparisons"]
                    and parts[3] == "review"
                    and submitted_jobs is not None
                    and job_config is not None
                )
                if not (
                    is_defaults
                    or is_recipe
                    or is_comparison
                    or is_comparison_review
                ):
                    self._method_not_allowed()
                    return
                if target.query:
                    self._error(
                        HTTPStatus.BAD_REQUEST,
                        "invalid_request",
                        "this endpoint does not accept query parameters",
                    )
                    return
                if self.headers.get_content_type() != "application/json":
                    self._error(
                        HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                        "unsupported_media_type",
                        "Content-Type must be application/json",
                    )
                    return
                raw_length = self.headers.get("Content-Length")
                if raw_length is None:
                    self._error(
                        HTTPStatus.LENGTH_REQUIRED,
                        "length_required",
                        "Content-Length is required",
                    )
                    return
                try:
                    length = int(raw_length)
                except ValueError:
                    self._error(
                        HTTPStatus.BAD_REQUEST,
                        "invalid_request",
                        "Content-Length must be an integer",
                    )
                    return
                request_limit = (
                    MAX_COMPARISON_REVIEW_REQUEST_BYTES
                    if is_comparison_review
                    else MAX_JOB_REQUEST_BYTES
                )
                if length < 0 or length > request_limit:
                    too_large = length > request_limit
                    self._error(
                        (
                            HTTPStatus.REQUEST_ENTITY_TOO_LARGE
                            if too_large
                            else HTTPStatus.BAD_REQUEST
                        ),
                        (
                            "request_too_large"
                            if too_large
                            else "invalid_request"
                        ),
                        "request body has an invalid size",
                    )
                    return
                raw = self.rfile.read(length)
                if len(raw) != length:
                    self._error(
                        HTTPStatus.BAD_REQUEST,
                        "invalid_request",
                        "request body ended before Content-Length bytes arrived",
                    )
                    return
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except (
                    UnicodeDecodeError,
                    json.JSONDecodeError,
                    RecursionError,
                    ValueError,
                ):
                    self._error(
                        HTTPStatus.BAD_REQUEST,
                        "invalid_json",
                        "request body must be valid UTF-8 JSON",
                    )
                    return
                if is_comparison_review:
                    try:
                        run = comparisons.get(parts[2])
                        review = comparisons.save_review(parts[2], payload)
                    except ComparisonNotFoundError as exc:
                        self._error(
                            HTTPStatus.NOT_FOUND,
                            "comparison_not_found",
                            str(exc.args[0]),
                        )
                    except ComparisonReviewConflictError as exc:
                        self._error(
                            HTTPStatus.CONFLICT,
                            "comparison_review_conflict",
                            str(exc),
                        )
                    except InvalidComparisonRequest as exc:
                        self._error(
                            HTTPStatus.BAD_REQUEST,
                            "invalid_comparison_review",
                            str(exc),
                        )
                    except (OSError, sqlite3.DatabaseError):
                        logger.exception("comparison review update failed")
                        self._error(
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                            "comparison_store_error",
                            "comparison review could not be saved",
                        )
                    else:
                        self._json(
                            HTTPStatus.OK,
                            {
                                "review": review,
                                "review_summary": comparison_review_summary(
                                    review,
                                    len(run.get("cases", [])),
                                ),
                            },
                        )
                    return
                if is_comparison:
                    try:
                        if (
                            not isinstance(payload, dict)
                            or set(payload) != {"name"}
                        ):
                            raise InvalidComparisonRequest(
                                "comparison update requires only a name"
                            )
                        run = comparisons.rename(
                            parts[2],
                            payload["name"],
                        )
                    except ComparisonNotFoundError as exc:
                        self._error(
                            HTTPStatus.NOT_FOUND,
                            "comparison_not_found",
                            str(exc.args[0]),
                        )
                    except InvalidComparisonRequest as exc:
                        self._error(
                            HTTPStatus.BAD_REQUEST,
                            "invalid_comparison",
                            str(exc),
                        )
                    except (OSError, sqlite3.DatabaseError):
                        logger.exception("comparison update failed")
                        self._error(
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                            "comparison_store_error",
                            "comparison history is unavailable",
                        )
                    else:
                        self._json(
                            HTTPStatus.OK,
                            {
                                "run": api._comparison_run_payload(
                                    run,
                                    include_cases=True,
                                )
                            },
                        )
                    return
                try:
                    if is_defaults:
                        self._json(
                            HTTPStatus.OK,
                            api._select_default_recipe(payload),
                        )
                        return
                    recipe = api._update_generation_recipe(
                        parts[2],
                        payload,
                    )
                except ProtectedRecipeError as exc:
                    self._error(
                        HTTPStatus.CONFLICT,
                        "protected_recipe",
                        str(exc),
                    )
                except RecipeNotFoundError:
                    self._error(
                        HTTPStatus.NOT_FOUND,
                        "recipe_not_found",
                        "recipe not found",
                    )
                except InvalidRecipeRequest as exc:
                    self._error(
                        HTTPStatus.BAD_REQUEST,
                        "invalid_recipe",
                        str(exc),
                    )
                except (OSError, ValueError, SystemExit) as exc:
                    logger.exception("generation settings update failed")
                    self._error(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        "settings_store_error",
                        str(exc),
                    )
                else:
                    self._json(
                        HTTPStatus.OK,
                        {"recipe": recipe.as_json()},
                    )

            def _describe_catalog_image(
                self,
                image_id: str,
                raw_query: str,
            ) -> None:
                """Describe an image the service already stores.

                The bytes are on local disk, so re-uploading them from the
                browser would only cost bandwidth and a second decode.
                """
                if raw_query:
                    self._error(
                        HTTPStatus.BAD_REQUEST,
                        "invalid_request",
                        "this endpoint does not accept query parameters",
                    )
                    return
                if _deployment_active(
                    deployment_marker,
                    deployment_journal,
                ):
                    self._error(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        "service_unavailable",
                        "GPU requests are paused during deployment",
                    )
                    return
                try:
                    record = catalog.get(image_id)
                except ImageNotFoundError as exc:
                    self._error(
                        HTTPStatus.NOT_FOUND,
                        "image_not_found",
                        str(exc),
                    )
                    return
                content_type = IMAGE_DESCRIPTION_FORMATS.get(
                    record.image_format
                )
                if content_type is None:
                    self._error(
                        HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                        "unsupported_media_type",
                        f"{record.image_format} images cannot be described",
                    )
                    return
                if record.size > MAX_IMAGE_DESCRIPTION_BYTES:
                    self._error(
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        "request_too_large",
                        "image must be at most "
                        f"{MAX_IMAGE_DESCRIPTION_BYTES} bytes",
                    )
                    return
                if not description_gate.acquire(blocking=False):
                    self._error(
                        HTTPStatus.CONFLICT,
                        "description_busy",
                        "another image description is already running",
                    )
                    return
                try:
                    raw = record.path.read_bytes()
                    result = image_describer(raw, content_type)
                except OSError as exc:
                    logger.exception("catalog image could not be read")
                    self._error(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        "io_error",
                        str(exc),
                    )
                    return
                except InvalidImageDescription as exc:
                    self._error(
                        HTTPStatus.BAD_REQUEST,
                        "invalid_image",
                        str(exc),
                    )
                    return
                except Exception:
                    logger.exception("image description failed")
                    self._error(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        "description_failed",
                        "Qwen could not describe the image",
                    )
                    return
                finally:
                    description_gate.release()
                self._json(HTTPStatus.OK, result.as_json())

            def _requested_image_ids(self, payload: object) -> list[str]:
                if not isinstance(payload, dict):
                    raise InvalidImageRequest(
                        "request body must be a JSON object"
                    )
                unknown = set(payload) - {"ids"}
                if unknown:
                    raise InvalidImageRequest(
                        f"unknown request field: {sorted(unknown)[0]}"
                    )
                ids = payload.get("ids")
                if not isinstance(ids, list) or not ids:
                    raise InvalidImageRequest(
                        "ids must be a non-empty list of image IDs"
                    )
                if len(ids) > MAX_BULK_IMAGE_IDS:
                    raise InvalidImageRequest(
                        f"ids must hold at most {MAX_BULK_IMAGE_IDS} images"
                    )
                seen: list[str] = []
                known: set[str] = set()
                for value in ids:
                    if not isinstance(value, str) or not IMAGE_ID_PATTERN.fullmatch(
                        value
                    ):
                        raise InvalidImageRequest("ids must be image IDs")
                    if value not in known:
                        known.add(value)
                        seen.append(value)
                return seen

            def _delete_images(self, payload: object) -> None:
                try:
                    image_ids = self._requested_image_ids(payload)
                except InvalidImageRequest as exc:
                    self._error(
                        HTTPStatus.BAD_REQUEST,
                        "invalid_request",
                        str(exc),
                    )
                    return
                deleted, missing, failed = catalog.delete_many(image_ids)
                if deleted or missing:
                    # A mark for a file that is gone would otherwise keep
                    # inflating the favourites count forever.
                    favorites.discard_many([*deleted, *missing])
                if deleted:
                    # One event for the whole selection keeps every open tab
                    # from refreshing the grid once per removed image.
                    events.publish(
                        "images",
                        {"outputs": [], "count": 0, "deleted": deleted},
                    )
                self._json(
                    HTTPStatus.OK,
                    {
                        "deleted": deleted,
                        "missing": missing,
                        "failed": failed,
                    },
                )

            def _archive_images(self, payload: object) -> None:
                try:
                    image_ids = self._requested_image_ids(payload)
                except InvalidImageRequest as exc:
                    self._error(
                        HTTPStatus.BAD_REQUEST,
                        "invalid_request",
                        str(exc),
                    )
                    return
                try:
                    archive, packed, _skipped = _build_image_archive(
                        catalog,
                        image_ids,
                    )
                except ArchiveTooLargeError as exc:
                    self._error(
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        "archive_too_large",
                        str(exc),
                    )
                    return
                except ImageNotFoundError as exc:
                    self._error(
                        HTTPStatus.NOT_FOUND,
                        "image_not_found",
                        str(exc),
                    )
                    return
                except OSError as exc:
                    logger.exception("image archive could not be written")
                    self._error(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        "io_error",
                        str(exc),
                    )
                    return
                try:
                    size = archive.stat().st_size
                    filename = f"imago-images-{packed}.zip"
                    self._headers(
                        HTTPStatus.OK,
                        "application/zip",
                        size,
                        disposition=(
                            "attachment; filename*=UTF-8''"
                            + quote(filename, safe="")
                        ),
                    )
                    with archive.open("rb") as fh:
                        shutil.copyfileobj(fh, self.wfile)
                except (ConnectionError, TimeoutError):
                    self.close_connection = True
                finally:
                    archive.unlink(missing_ok=True)

            def _set_favorite(self, image_id: str, favorite: bool) -> None:
                try:
                    record = catalog.get(image_id)
                except ImageNotFoundError as exc:
                    self._error(
                        HTTPStatus.NOT_FOUND,
                        "image_not_found",
                        str(exc),
                    )
                    return
                try:
                    if favorite:
                        favorites.add(record.image_id, record.relative_path)
                    else:
                        favorites.remove(record.image_id)
                except OSError as exc:
                    logger.exception("favorite update failed")
                    self._error(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        "io_error",
                        str(exc),
                    )
                    return
                self._json(
                    HTTPStatus.OK,
                    {
                        "image": record.as_json(favorite=favorite),
                        "favorites": favorites.count(),
                    },
                )

            def _method_not_allowed(self) -> None:
                self._error(
                    HTTPStatus.METHOD_NOT_ALLOWED,
                    "method_not_allowed",
                    "the endpoint does not support this method",
                )

            def do_PATCH(self) -> None:
                self._method_not_allowed()

        return Handler
