"""Model loading helpers.

Loads supported checkpoints directly from a configurable model directory:

* ``diffusion_models/<family>/*.safetensors`` -> family-scoped DiT checkpoints
* ``loras/<family>/<collection>/*.safetensors`` -> family-scoped LoRA collections
* ``controlnet/<family>/*.safetensors`` -> family-scoped ControlNet adapters
* ``vae/qwen-image-16ch__bf16.safetensors`` -> :class:`WanVAE`
* ``text_encoders/qwen3-vl-4b__bf16.safetensors`` -> :class:`Qwen3VLTextEncoder`
* ``upscale_models/*.pth`` -> a Spandrel image upscaler
* ``restoration_models/*.pth`` -> a Spandrel same-resolution RGB model
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import pickle
import re
import threading
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from . import accel, compatibility
from .int8 import ConvRotSpec
from .models.dit import Krea2Config, SingleStreamDiT
from .models.vae import WanVAE
from .quantization import CheckpointState

logger = logging.getLogger(__name__)

COMFY_MODEL_ROOT = "/data/ComfyUI/models"
ALTERNATE_MODEL_ROOT = "/data/imago/models"
DEFAULT_MODEL_ROOT = os.environ.get("IMAGO_MODEL_ROOT", COMFY_MODEL_ROOT)


@dataclass(frozen=True)
class FP8LoadPlan:
    backend: str
    dtype: torch.dtype
    scales: dict[str, torch.Tensor]
    scaled_checkpoint: bool


@dataclass(frozen=True)
class Int8LoadPlan:
    backend: str
    dtype: torch.dtype
    specs: dict[str, ConvRotSpec]


def _resolve_weight_only_fp8_backend(
    requested: str,
    device: str | torch.device,
    dtype: torch.dtype,
    converted_bytes: int,
    *,
    available_bytes: int | None = None,
) -> str:
    from .marlin import (
        WEIGHT_ONLY_FP8_BACKENDS,
        device_supports_marlin,
    )
    from .native_fp8 import device_supports_native_fp8
    if requested not in WEIGHT_ONLY_FP8_BACKENDS:
        raise ValueError(f"unsupported weight-only FP8 backend {requested!r}")
    if requested == "convert":
        return requested
    if requested == "native":
        if device_supports_native_fp8(device, dtype):
            return requested
        raise RuntimeError(
            f"native FP8 is not supported on {torch.device(device)} with {dtype}"
        )
    if requested == "marlin":
        if dtype not in {torch.float16, torch.bfloat16}:
            raise RuntimeError(
                "Marlin FP8 requires float16 or bfloat16 compute dtype"
            )
        if device_supports_marlin(device, dtype):
            return "marlin"
        raise RuntimeError(
            f"Marlin FP8 is not supported on {torch.device(device)} with {dtype}"
        )
    if device_supports_native_fp8(device, dtype):
        return "native"
    return "convert"


def normalize_model_root(model_root: str) -> str:
    if not isinstance(model_root, str) or not model_root:
        raise ValueError("model-root must be a non-empty absolute path")
    root = os.path.expanduser(model_root)
    if not os.path.isabs(root):
        raise ValueError("model-root must be an absolute path")
    return os.path.normpath(root)


def canonical_lora_name(name: str) -> str:
    return name


def resolve_model(kind: str, name: str, model_root: str = DEFAULT_MODEL_ROOT) -> str:
    """Resolve an asset relative to the owned root, including legacy root aliases."""
    if not isinstance(name, str) or not name:
        raise ValueError("model name must be a non-empty path")
    name = os.path.expanduser(name)
    root = normalize_model_root(model_root)
    if os.path.isabs(name):
        for alias in (COMFY_MODEL_ROOT, ALTERNATE_MODEL_ROOT):
            if name.startswith(alias + os.sep):
                relative = os.path.relpath(name, alias)
                if relative.split(os.sep, 1)[0] == kind:
                    return os.path.join(root, relative)
        return name
    return os.path.join(root, kind, name)


#: Weight containers the composer can offer for selection.
MODEL_SUFFIXES = (".safetensors", ".sft", ".ckpt", ".pth")
LORA_COLLECTION_MANIFEST = ".imago-collection.json"
LORA_COLLECTION_METADATA = ".imago-metadata.json"
VERSIONED_LORA_FILENAME = re.compile(
    r"^[a-z0-9]+(?:-[a-z0-9]+)*__v"
    r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)"
    r"\.safetensors$"
)
LORA_COLLECTION_ID = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
LORA_COLLECTION_KINDS = {"style", "character", "control"}
LORA_COLLECTION_SELECTIONS = {"single", "multiple", "sliders"}
LORA_TRIGGER_POLICIES = {"optional", "required_one"}
LORA_LOCALE = re.compile(r"^[a-z]{2}(?:-[A-Z]{2})?$")


@dataclass(frozen=True)
class LoraCatalogEntry:
    """Trusted semantic properties resolved from one published collection."""

    kind: str
    style_reference_compatible: bool


def _available_model_files(
    directory: str,
    suffixes: tuple[str, ...] = MODEL_SUFFIXES,
    *,
    recursive: bool = False,
) -> list[str]:
    if recursive:
        names: list[str] = []
        try:
            for root, directories, files in os.walk(
                directory,
                followlinks=False,
            ):
                directories[:] = [
                    name for name in directories if not name.startswith(".")
                ]
                for name in files:
                    if (
                        name.startswith(".")
                        or os.path.splitext(name)[1].lower() not in suffixes
                    ):
                        continue
                    path = os.path.join(root, name)
                    if not os.path.isfile(path):
                        continue
                    names.append(
                        os.path.relpath(path, directory).replace(os.sep, "/")
                    )
        except OSError:
            return []
        return sorted(names, key=str.casefold)
    try:
        entries = os.scandir(directory)
    except OSError:
        return []
    names: list[str] = []
    with entries:
        for entry in entries:
            try:
                if not entry.is_file():
                    continue
            except OSError:
                continue
            if entry.name.startswith("."):
                continue
            if os.path.splitext(entry.name)[1].lower() in suffixes:
                names.append(entry.name)
    return sorted(names, key=str.casefold)


def available_models(
    kind: str,
    model_root: str = DEFAULT_MODEL_ROOT,
    suffixes: tuple[str, ...] = MODEL_SUFFIXES,
    *,
    recursive: bool = False,
) -> list[str]:
    """List selectable weight files under ``model_root/kind``.

    Returns an empty list when the directory is missing or unreadable so a
    partially provisioned library still serves the rest of the interface.
    """
    directory = os.path.join(normalize_model_root(model_root), kind)
    return _available_model_files(
        directory,
        suffixes,
        recursive=recursive,
    )


def available_krea2_models(model_root: str = DEFAULT_MODEL_ROOT) -> list[str]:
    """List only positively recognized Krea2 diffusion checkpoints under ``diffusion_models/krea2/``."""
    from .bundles import checkpoint_family

    models = []
    for name in available_models("diffusion_models", model_root, recursive=True):
        parts = name.split("/")
        if len(parts) != 2 or parts[0].startswith((".", "_")):
            continue
        if parts[0] != "krea2":
            continue
        if checkpoint_family(model_root, name) not in {None, "krea2"}:
            continue
        try:
            require_krea2_model(name, model_root)
        except (OSError, ValueError) as exc:
            logger.warning("excluding incompatible diffusion model %s: %s", name, exc)
        else:
            models.append(name)
    return models


def available_generation_models(model_root: str = DEFAULT_MODEL_ROOT) -> list[str]:
    from types import SimpleNamespace

    from .backends.assets import BundleValidationBackend
    from .backends.registry import get_backend, registered_descriptors
    from .bundles import installed_bundles

    models = available_krea2_models(model_root)
    for descriptor in registered_descriptors():
        if descriptor.family == "krea2":
            continue
        backend = get_backend(descriptor.backend_id)
        for bundle in installed_bundles(
            SimpleNamespace(model_root=model_root), descriptor.backend_id,
        ):
            try:
                if missing := bundle.missing(model_root):
                    raise ValueError(
                        "missing " + ", ".join(component.asset for component in missing)
                    )
                if isinstance(backend, BundleValidationBackend):
                    backend.validate_assets(model_root, bundle)
            except (OSError, ValueError) as exc:
                logger.warning("excluding incomplete model bundle %s: %s", bundle.bundle_id, exc)
            else:
                models.append(bundle.model)
    return sorted(models, key=str.casefold)


def require_generation_model(name: str, model_root: str = DEFAULT_MODEL_ROOT) -> str:
    from types import SimpleNamespace

    from .backends.registry import get_backend
    from .bundles import backend_for_model, resolve_bundle

    backend_id = backend_for_model(model_root, name)
    backend = get_backend(backend_id)
    bundle = resolve_bundle(SimpleNamespace(model_root=model_root), name, backend_id)
    backend.validate_assets(model_root, bundle)
    return resolve_model("diffusion_models", bundle.component("dit").name, model_root)


def _manifest_string(
    value: Any,
    field: str,
    *,
    pattern: re.Pattern[str] | None = None,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    value = value.strip()
    if pattern is not None and not pattern.fullmatch(value):
        raise ValueError(f"{field} has an invalid value")
    return value


def _manifest_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    return number


def _parse_translations(
    value: Any,
    field: str,
    allowed_fields: set[str],
) -> dict[str, dict[str, str]]:
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{field} must be a non-empty object")
    translations: dict[str, dict[str, str]] = {}
    for locale, raw in value.items():
        if not isinstance(locale, str) or not LORA_LOCALE.fullmatch(locale):
            raise ValueError(f"{field} contains an invalid locale")
        if not isinstance(raw, dict) or not raw:
            raise ValueError(f"{field}.{locale} must be a non-empty object")
        unexpected = set(raw) - allowed_fields
        if unexpected:
            raise ValueError(
                f"{field}.{locale} contains unsupported fields: "
                f"{sorted(unexpected)}"
            )
        translations[locale] = {
            key: _manifest_string(text, f"{field}.{locale}.{key}")
            for key, text in raw.items()
        }
    return translations


def _parse_lora_collection(
    path: Path,
    lora_root: Path,
) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("manifest root must be an object")
    if data.get("schema") != 1:
        raise ValueError("schema must be 1")
    collection_id = _manifest_string(
        data.get("id"),
        "id",
        pattern=LORA_COLLECTION_ID,
    )
    label = _manifest_string(data.get("label"), "label")
    category = (
        _manifest_string(data["category"], "category")
        if "category" in data
        else label
    )
    kind = _manifest_string(data.get("kind"), "kind")
    selection = _manifest_string(data.get("selection"), "selection")
    if kind not in LORA_COLLECTION_KINDS:
        raise ValueError(f"kind must be one of {sorted(LORA_COLLECTION_KINDS)}")
    if selection not in LORA_COLLECTION_SELECTIONS:
        raise ValueError(
            f"selection must be one of {sorted(LORA_COLLECTION_SELECTIONS)}"
        )
    expected_selection = {
        "style": "multiple",
        "character": "single",
        "control": "sliders",
    }[kind]
    if selection != expected_selection:
        raise ValueError(
            f"{kind} collections must use {expected_selection!r} selection"
        )
    raw_items = data.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("items must be a non-empty array")

    relative_directory = path.parent.relative_to(lora_root).as_posix()
    ids: set[str] = set()
    names: set[str] = set()
    items: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_items):
        prefix = f"items[{index}]"
        if not isinstance(raw, dict):
            raise ValueError(f"{prefix} must be an object")
        item_id = _manifest_string(
            raw.get("id"),
            f"{prefix}.id",
            pattern=LORA_COLLECTION_ID,
        )
        if item_id in ids:
            raise ValueError(f"{prefix}.id is duplicated")
        ids.add(item_id)
        item_label = _manifest_string(raw.get("label"), f"{prefix}.label")
        filename = _manifest_string(raw.get("path"), f"{prefix}.path")
        if (
            Path(filename).name != filename
            or not VERSIONED_LORA_FILENAME.fullmatch(filename)
        ):
            raise ValueError(
                f"{prefix}.path must be a local versioned safetensors filename"
            )
        if filename in names:
            raise ValueError(f"{prefix}.path is duplicated")
        names.add(filename)
        version = _manifest_string(raw.get("version"), f"{prefix}.version")
        if f"__v{version}.safetensors" not in filename:
            raise ValueError(f"{prefix}.version does not match its filename")
        model_path = path.parent / filename
        if not model_path.is_file():
            raise ValueError(f"{prefix}.path does not exist")
        default_strength = _manifest_number(
            raw.get("default_strength"),
            f"{prefix}.default_strength",
        )
        minimum = _manifest_number(
            raw.get("min_strength", -4.0),
            f"{prefix}.min_strength",
        )
        maximum = _manifest_number(
            raw.get("max_strength", 4.0),
            f"{prefix}.max_strength",
        )
        recommended_minimum = _manifest_number(
            raw.get("recommended_min_strength", minimum),
            f"{prefix}.recommended_min_strength",
        )
        recommended_maximum = _manifest_number(
            raw.get("recommended_max_strength", maximum),
            f"{prefix}.recommended_max_strength",
        )
        step = _manifest_number(
            raw.get("step", 0.05),
            f"{prefix}.step",
        )
        if minimum >= maximum:
            raise ValueError(f"{prefix}.min_strength must be below max_strength")
        if step <= 0 or not minimum <= default_strength <= maximum:
            raise ValueError(
                f"{prefix} has an invalid strength range or default"
            )
        if not (
            minimum
            <= recommended_minimum
            <= default_strength
            <= recommended_maximum
            <= maximum
        ):
            raise ValueError(
                f"{prefix} has an invalid recommended strength range"
            )
        default_visible = raw.get("default_visible", True)
        if not isinstance(default_visible, bool):
            raise ValueError(f"{prefix}.default_visible must be a boolean")
        enabled = raw.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError(f"{prefix}.enabled must be a boolean")
        if not enabled:
            continue
        item: dict[str, Any] = {
            "id": item_id,
            "label": item_label,
            "path": (
                f"{relative_directory}/{filename}"
                if relative_directory != "."
                else filename
            ),
            "version": version,
            "description": _manifest_string(
                raw.get("description"),
                f"{prefix}.description",
            ),
            "default_strength": default_strength,
            "min_strength": minimum,
            "max_strength": maximum,
            "recommended_min_strength": recommended_minimum,
            "recommended_max_strength": recommended_maximum,
            "step": step,
            "default_visible": default_visible,
        }
        for optional in (
            "native_label",
            "low_label",
            "high_label",
            "category",
        ):
            if optional in raw:
                item[optional] = _manifest_string(
                    raw[optional],
                    f"{prefix}.{optional}",
                )
        sensitive = raw.get("sensitive", False)
        if not isinstance(sensitive, bool):
            raise ValueError(f"{prefix}.sensitive must be a boolean")
        item["sensitive"] = sensitive
        compatibility = raw.get("compatibility", {})
        if not isinstance(compatibility, dict):
            raise ValueError(f"{prefix}.compatibility must be an object")
        item["compatibility"] = compatibility
        for optional in ("format", "targets"):
            if optional in raw:
                item[optional] = raw[optional]
        if kind == "control" and (
            "low_label" not in item or "high_label" not in item
        ):
            raise ValueError(
                f"{prefix} control sliders require low_label and high_label"
            )
        items.append(item)

    return {
        "schema": 1,
        "id": collection_id,
        "label": label,
        "category": category,
        "kind": kind,
        "selection": selection,
        "description": _manifest_string(data.get("description"), "description"),
        "items": items,
    }


def _apply_lora_collection_metadata(
    path: Path,
    collection: dict[str, Any],
) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("metadata root must be an object")
    if not {"schema", "collection", "items"} <= set(data) or set(data) - {
        "schema",
        "collection",
        "guidance",
        "translations",
        "items",
    }:
        raise ValueError(
            "metadata must contain schema, collection, items, and optional "
            "guidance"
        )
    if data["schema"] != 1:
        raise ValueError("metadata schema must be 1")
    if data["collection"] != collection["id"]:
        raise ValueError("metadata collection must match the manifest id")
    raw_items = data["items"]
    if not isinstance(raw_items, list):
        raise ValueError("metadata items must be an array")
    collection_guidance = (
        _manifest_string(data["guidance"], "metadata.guidance")
        if "guidance" in data
        else None
    )
    if "translations" in data:
        collection["translations"] = _parse_translations(
            data["translations"],
            "metadata.translations",
            {"label", "category", "description", "guidance"},
        )

    manifest_items = {item["id"]: item for item in collection["items"]}
    metadata_ids: set[str] = set()
    for index, raw in enumerate(raw_items):
        prefix = f"metadata.items[{index}]"
        if not isinstance(raw, dict):
            raise ValueError(f"{prefix} must be an object")
        unexpected = set(raw) - {
            "id",
            "trigger_policy",
            "trigger_words",
            "guidance",
            "translations",
            "source",
        }
        if unexpected:
            raise ValueError(
                f"{prefix} contains unsupported fields: {sorted(unexpected)}"
            )
        item_id = _manifest_string(
            raw.get("id"),
            f"{prefix}.id",
            pattern=LORA_COLLECTION_ID,
        )
        if item_id in metadata_ids:
            raise ValueError(f"{prefix}.id is duplicated")
        metadata_ids.add(item_id)
        item = manifest_items.get(item_id)
        if item is None:
            raise ValueError(f"{prefix}.id is not present in the manifest")

        if "trigger_words" in raw:
            trigger_words = raw["trigger_words"]
            if not isinstance(trigger_words, list):
                raise ValueError(f"{prefix}.trigger_words must be an array")
            parsed_words = [
                _manifest_string(word, f"{prefix}.trigger_words[{word_index}]")
                for word_index, word in enumerate(trigger_words)
            ]
            if len(parsed_words) != len(set(parsed_words)):
                raise ValueError(f"{prefix}.trigger_words contains duplicates")
            item["trigger_words"] = parsed_words
        if "trigger_policy" in raw:
            trigger_policy = _manifest_string(
                raw["trigger_policy"],
                f"{prefix}.trigger_policy",
            )
            if trigger_policy not in LORA_TRIGGER_POLICIES:
                raise ValueError(
                    f"{prefix}.trigger_policy must be one of "
                    f"{sorted(LORA_TRIGGER_POLICIES)}"
                )
            if not item.get("trigger_words"):
                raise ValueError(
                    f"{prefix}.trigger_policy requires trigger_words"
                )
            item["trigger_policy"] = trigger_policy
        if "guidance" in raw:
            item["guidance"] = _manifest_string(
                raw["guidance"],
                f"{prefix}.guidance",
            )
        if "translations" in raw:
            item["translations"] = _parse_translations(
                raw["translations"],
                f"{prefix}.translations",
                {
                    "label",
                    "description",
                    "category",
                    "low_label",
                    "high_label",
                    "guidance",
                },
            )
        if "source" in raw:
            source = raw["source"]
            if not isinstance(source, dict):
                raise ValueError(f"{prefix}.source must be an object")
            unexpected_source = set(source) - {
                "url",
                "sha256",
                "original_filename",
            }
            if unexpected_source:
                raise ValueError(
                    f"{prefix}.source contains unsupported fields: "
                    f"{sorted(unexpected_source)}"
                )
            source_url = _manifest_string(
                source.get("url"),
                f"{prefix}.source.url",
            )
            if not source_url.startswith("https://"):
                raise ValueError(f"{prefix}.source.url must use HTTPS")
            sha256 = _manifest_string(
                source.get("sha256"),
                f"{prefix}.source.sha256",
            ).lower()
            if not re.fullmatch(r"[0-9a-f]{64}", sha256):
                raise ValueError(
                    f"{prefix}.source.sha256 must be a SHA-256 digest"
                )
            parsed_source = {"url": source_url, "sha256": sha256}
            if "original_filename" in source:
                original_filename = _manifest_string(
                    source["original_filename"],
                    f"{prefix}.source.original_filename",
                )
                if Path(original_filename).name != original_filename:
                    raise ValueError(
                        f"{prefix}.source.original_filename must be a filename"
                    )
                parsed_source["original_filename"] = original_filename
            item["source"] = parsed_source

    if metadata_ids != set(manifest_items):
        missing = sorted(set(manifest_items) - metadata_ids)
        raise ValueError(f"metadata is missing manifest items: {missing}")
    if collection_guidance:
        for item in manifest_items.values():
            item.setdefault("guidance", collection_guidance)



_LORA_COLLECTION_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_LORA_COLLECTION_CACHE_LOCK = threading.Lock()
_LORA_COLLECTION_CACHE_SIZE = 256


def _optional_bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes() if path.is_file() else None
    except FileNotFoundError:
        return None


def _load_lora_collection(manifest: Path, lora_root: Path) -> dict[str, Any]:
    """Return a private, mutable copy of a memoized collection."""
    return copy.deepcopy(_shared_lora_collection(manifest, lora_root))


def _shared_lora_collection(manifest: Path, lora_root: Path) -> dict[str, Any]:
    """Parse a collection manifest plus metadata, memoized on their inputs.

    Validation depends only on the two JSON files and which LoRA files exist
    beside them, so those form the key. The result is shared between callers
    and must be treated as read-only; use :func:`_load_lora_collection` to
    modify it.
    """
    metadata = manifest.with_name(LORA_COLLECTION_METADATA)
    manifest_bytes = manifest.read_bytes()
    metadata_bytes = _optional_bytes(metadata)
    with os.scandir(manifest.parent) as entries:
        files = frozenset(entry.name for entry in entries if entry.is_file())
    key = (str(manifest), str(lora_root), manifest_bytes, metadata_bytes, files)
    with _LORA_COLLECTION_CACHE_LOCK:
        cached = _LORA_COLLECTION_CACHE.get(key)
        if cached is not None:
            _LORA_COLLECTION_CACHE.move_to_end(key)
            return cached
    collection = _parse_lora_collection(manifest, lora_root)
    if metadata_bytes is not None:
        _apply_lora_collection_metadata(metadata, collection)
    with _LORA_COLLECTION_CACHE_LOCK:
        for stale in [k for k in _LORA_COLLECTION_CACHE if k[:2] == key[:2]]:
            del _LORA_COLLECTION_CACHE[stale]
        _LORA_COLLECTION_CACHE[key] = collection
        while len(_LORA_COLLECTION_CACHE) > _LORA_COLLECTION_CACHE_SIZE:
            _LORA_COLLECTION_CACHE.popitem(last=False)
    return collection


def available_lora_collections(
    model_root: str = DEFAULT_MODEL_ROOT,
) -> list[dict[str, Any]]:
    """Load manifests from family-scoped ``loras/<family>/<collection>/`` folders."""
    lora_root = Path(normalize_model_root(model_root)) / "loras"
    collections: list[dict[str, Any]] = []
    try:
        manifests: list[Path] = []
        for family_dir in sorted(lora_root.iterdir(), key=lambda p: p.name.casefold()):
            if (
                not family_dir.is_dir()
                or family_dir.is_symlink()
                or family_dir.name.startswith((".", "_"))
            ):
                continue
            for collection_dir in sorted(family_dir.iterdir(), key=lambda p: p.name.casefold()):
                if (
                    not collection_dir.is_dir()
                    or collection_dir.is_symlink()
                    or collection_dir.name.startswith((".", "_"))
                ):
                    continue
                manifest = collection_dir / LORA_COLLECTION_MANIFEST
                if manifest.is_file():
                    manifests.append(manifest)
    except OSError:
        return []
    ids: set[str] = set()
    item_paths: set[str] = set()
    for manifest in manifests:
        try:
            family_name = manifest.parent.parent.name
            collection = _load_lora_collection(manifest, lora_root)
            collection["family"] = family_name
            for item in collection["items"]:
                declared = compatibility.lora_declared_families(item)
                if family_name not in declared:
                    raise ValueError(
                        f"item {item['id']!r} in loras/{family_name}/ must declare family {family_name!r}"
                    )
            if collection["id"] in ids:
                raise ValueError(
                    f"collection id {collection['id']!r} is duplicated"
                )
            paths = {item["path"] for item in collection["items"]}
            duplicate_paths = paths & item_paths
            if duplicate_paths:
                raise ValueError(
                    f"item paths are duplicated: {sorted(duplicate_paths)}"
                )
            ids.add(collection["id"])
            item_paths.update(paths)
            if collection["items"]:
                collections.append(collection)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.error("invalid LoRA collection manifest %s: %s", manifest, exc)
    return collections


def lora_catalog_entries(
    names: Iterable[str],
    model_root: str = DEFAULT_MODEL_ROOT,
) -> dict[str, LoraCatalogEntry]:
    """Return validated catalog entries from ``loras/<family>/<collection>/<file>``."""

    lora_root = Path(normalize_model_root(model_root)) / "loras"
    requested_by_manifest: dict[Path, set[str]] = {}
    for raw_name in set(names):
        relative = Path(raw_name)
        if (
            relative.is_absolute()
            or len(relative.parts) != 3
            or relative.as_posix() != raw_name
            or relative.parts[0].startswith((".", "_"))
            or relative.parts[1].startswith((".", "_"))
        ):
            continue
        directory = lora_root / relative.parts[0] / relative.parts[1]
        manifest = directory / LORA_COLLECTION_MANIFEST
        if directory.is_symlink() or not manifest.is_file():
            continue
        requested_by_manifest.setdefault(manifest, set()).add(raw_name)

    result: dict[str, LoraCatalogEntry] = {}
    for manifest, requested in requested_by_manifest.items():
        try:
            collection = _shared_lora_collection(manifest, lora_root)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.error("invalid LoRA collection manifest %s: %s", manifest, exc)
            continue
        for item in collection["items"]:
            if item["path"] in requested:
                result[item["path"]] = LoraCatalogEntry(
                    kind=collection["kind"],
                    style_reference_compatible=(
                        item["compatibility"].get("style_reference") is True
                    ),
                )
    return result


def available_krea2_lora_collections(
    model_root: str = DEFAULT_MODEL_ROOT,
) -> list[dict[str, Any]]:
    """Filter validated collections by both declarations and tensor structure."""
    collections = []
    for collection in available_lora_collections(model_root):
        items = []
        for item in collection["items"]:
            try:
                compatibility.validate_lora_metadata(item)
                compatibility.validate_krea2_lora(
                    resolve_model("loras", item["path"], model_root),
                )
            except (OSError, ValueError) as exc:
                logger.warning("excluding incompatible LoRA %s: %s", item["path"], exc)
            else:
                items.append(item)
        if items:
            collections.append({**collection, "items": items})
    return collections


def available_supported_lora_collections(
    model_root: str = DEFAULT_MODEL_ROOT,
) -> list[dict[str, Any]]:
    """Return validated LoRA collections across all supported families (Krea2 and MOSS)."""
    collections = []
    for collection in available_lora_collections(model_root):
        items = []
        for item in collection["items"]:
            try:
                families = compatibility.lora_declared_families(item)
                lora_path = resolve_model("loras", item["path"], model_root)
                matched_any = False
                if "krea2" in families:
                    compatibility.validate_lora_metadata(item, required_family="krea2")
                    compatibility.validate_krea2_lora(lora_path)
                    matched_any = True
                if "moss_image" in families:
                    compatibility.validate_lora_metadata(item, required_family="moss_image")
                    compatibility.validate_moss_lora(lora_path)
                    matched_any = True
                if not matched_any:
                    raise ValueError(f"unsupported LoRA families: {families}")
            except (OSError, ValueError) as exc:
                logger.warning("excluding incompatible LoRA %s: %s", item["path"], exc)
            else:
                items.append(item)
        if items:
            collections.append({**collection, "items": items})
    return collections


def require_moss_lora(
    name: str,
    model_root: str = DEFAULT_MODEL_ROOT,
) -> str:
    path = require_model("loras", name, model_root, f"LoRA {name!r}")
    lora_root = Path(normalize_model_root(model_root)) / "loras"
    model_path_in_catalog = Path(path)
    manifest = model_path_in_catalog.parent / LORA_COLLECTION_MANIFEST
    if (
        model_path_in_catalog.parent.parent.parent == lora_root
        and model_path_in_catalog.parent.parent.name == "moss_image"
        and manifest.is_file()
    ):
        collection = _shared_lora_collection(manifest, lora_root)
        for item in collection["items"]:
            if lora_root / item["path"] == model_path_in_catalog:
                compatibility.validate_lora_metadata(item, required_family="moss_image")
                break
    compatibility.validate_moss_lora(path)
    return path


def lora_collection_kinds(
    names: Iterable[str],
    model_root: str = DEFAULT_MODEL_ROOT,
) -> dict[str, str]:
    """Return validated semantic kinds for selected published LoRAs."""

    return {
        name: entry.kind
        for name, entry in lora_catalog_entries(names, model_root).items()
    }


def require_model(kind: str, name: str, model_root: str = DEFAULT_MODEL_ROOT,
                  label: str = "model") -> str:
    """Resolve a model and fail with configuration context when it is unavailable."""
    path = resolve_model(kind, name, model_root)
    if os.path.isdir(path):
        from .bundles import declared_bundles

        for bundle in declared_bundles():
            for component in bundle.components:
                if (
                    component.kind == kind
                    and Path(resolve_model(kind, component.name, model_root)) == Path(path)
                    and component.files and component.installed(model_root)
                ):
                    return path
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{label} not found: {path} (configured as {name!r}; "
            f"model-root={normalize_model_root(model_root)!r})"
        )
    if not os.access(path, os.R_OK):
        raise PermissionError(f"{label} is not readable: {path}")
    return path


def require_krea2_model(
    name: str, model_root: str = DEFAULT_MODEL_ROOT,
) -> str:
    path = require_model("diffusion_models", name, model_root, "Krea 2 checkpoint")
    compatibility.krea2_checkpoint_shapes(path)
    return path


def require_krea2_lora(
    name: str,
    model_root: str = DEFAULT_MODEL_ROOT,
    *,
    model_path: str | Path | None = None,
) -> str:
    path = require_model("loras", name, model_root, f"LoRA {name!r}")
    lora_root = Path(normalize_model_root(model_root)) / "loras"
    model_path_in_catalog = Path(path)
    manifest = model_path_in_catalog.parent / LORA_COLLECTION_MANIFEST
    if (
        model_path_in_catalog.parent.parent.parent == lora_root
        and model_path_in_catalog.parent.parent.name == "krea2"
        and manifest.is_file()
    ):
        collection = _shared_lora_collection(manifest, lora_root)
        for item in collection["items"]:
            if lora_root / item["path"] == model_path_in_catalog:
                compatibility.validate_lora_metadata(item)
                break
    targets = (
        compatibility.krea2_checkpoint_shapes(model_path)
        if model_path is not None else None
    )
    compatibility.validate_krea2_lora(path, targets)
    return path


def attach_checkpoint_metadata(
    path: str,
    state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Retain file-header quantization when tensors may need it."""
    if (
        isinstance(state, CheckpointState)
        or Path(path).suffix.lower() == ".pth"
        or not any(tensor.dtype == torch.int8 for tensor in state.values())
    ):
        return state
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata()
    return CheckpointState(state, metadata) if metadata else state


def load_state_dict(path: str, prefix: str | None = None) -> dict[str, torch.Tensor]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"checkpoint not found: {path}")
    if Path(path).suffix.lower() == ".pth":
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(loaded, dict) or not all(
            isinstance(key, str) and isinstance(value, torch.Tensor)
            for key, value in loaded.items()
        ):
            raise ValueError(f"checkpoint is not a tensor state dict: {path}")
        sd = loaded
    else:
        sd = load_file(path, device="cpu")
        sd = attach_checkpoint_metadata(path, sd)
    if prefix:
        prefixed = {
            k[len(prefix):]: v
            for k, v in sd.items()
            if k.startswith(prefix)
        }
        if prefixed:
            sd = (
                CheckpointState(prefixed, sd.metadata)
                if isinstance(sd, CheckpointState)
                else prefixed
            )
    return sd


def _load_into(
    model: torch.nn.Module,
    sd: dict[str, torch.Tensor],
    dtype: torch.dtype,
    device: str | torch.device,
    *,
    preserve_float8: bool = False,
    preserve_int8: bool = False,
) -> torch.nn.Module:
    from .quantization import FLOAT8_DTYPES

    converted = {}
    model_sd = model.state_dict()
    for k, v in sd.items():
        if k not in model_sd:
            raise KeyError(f"unexpected checkpoint key {k!r}")
        target = model_sd[k]
        target_dtype = (
            v.dtype
            if preserve_float8 and v.dtype in FLOAT8_DTYPES
            else v.dtype
            if preserve_int8 and v.dtype == torch.int8
            else dtype if v.is_floating_point() else target.dtype
        )
        converted[k] = v.to(device=device, dtype=target_dtype)
    model.requires_grad_(False)
    missing, unexpected = model.load_state_dict(converted, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"state dict mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    model.eval()
    model.requires_grad_(False)
    return model


def load_dit(
    name: str,
    device="cuda",
    dtype=torch.bfloat16,
    model_root: str = DEFAULT_MODEL_ROOT,
    fp8_backend: str = "auto",
    int8_backend: str = "auto",
) -> SingleStreamDiT:
    from .marlin import dequantize_fp8_weight
    from .quantization import (
        FLOAT8_DTYPES,
        parse_quantized_checkpoint,
        try_reserve_conversion,
    )
    from .int8 import (
        dequantize_int8_convrot,
        resolve_int8_backend,
    )

    path = require_krea2_model(name, model_root)
    logger.info("loading diffusion model %s", path)
    sd = load_state_dict(path, prefix="model.diffusion_model.")
    # Some community Krea2 files carry two documented non-model payload
    # tensors; neither exists in the official architecture.
    sd.pop("last.down.weight", None)
    sd.pop("last.up.weight", None)
    checkpoint = parse_quantized_checkpoint(sd, label="Krea2")
    sd = checkpoint.state
    config = Krea2Config.from_state_dict(sd)
    logger.info("krea2 config: %s", config)
    with torch.device("meta"):
        model = SingleStreamDiT(config)
    if checkpoint.kind == "int8":
        selected_int8_backend = resolve_int8_backend(
            int8_backend,
            device,
            dtype,
        )
        reservation = (
            try_reserve_conversion(
                device,
                checkpoint.converted_nbytes(dtype),
            )
            if (
                selected_int8_backend == "convert"
                and int8_backend == "auto"
            )
            else None
        )
        try:
            if selected_int8_backend == "convert":
                sd = {
                    key: dequantize_int8_convrot(
                        value,
                        checkpoint.int8_specs[key],
                        dtype,
                        device,
                    )
                    if key in checkpoint.int8_specs
                    else value
                    for key, value in sd.items()
                }
            model = _load_into(
                model,
                sd,
                dtype,
                device,
                preserve_int8=selected_int8_backend == "kernel",
            )
        finally:
            if reservation is not None:
                reservation.release()
        if selected_int8_backend == "kernel":
            model._int8_load_plan = Int8LoadPlan(
                selected_int8_backend,
                dtype,
                checkpoint.int8_specs,
            )
        return model

    uses_float8 = checkpoint.kind == "fp8"
    converted_bytes = checkpoint.converted_nbytes(dtype)
    native_auto = (
        uses_float8
        and fp8_backend == "auto"
        and _resolve_weight_only_fp8_backend(
            fp8_backend,
            device,
            dtype,
            converted_bytes,
            available_bytes=0,
        )
        == "native"
    )
    reservation = (
        try_reserve_conversion(device, converted_bytes)
        if uses_float8 and fp8_backend == "auto" and not native_auto
        else None
    )
    try:
        backend = (
            "convert"
            if reservation is not None
            else _resolve_weight_only_fp8_backend(
                fp8_backend,
                device,
                dtype,
                converted_bytes,
                available_bytes=0 if fp8_backend == "auto" else None,
            )
            if uses_float8
            else "convert"
        )
        if backend == "convert":
            sd = {
                key: dequantize_fp8_weight(
                    value,
                    checkpoint.fp8_scales.get(key),
                    dtype,
                )
                if value.dtype in FLOAT8_DTYPES
                else value
                for key, value in sd.items()
            }
        model = _load_into(
            model,
            sd,
            dtype,
            device,
            preserve_float8=backend in {"native", "marlin"},
        )
    finally:
        if reservation is not None:
            reservation.release()
    if backend in {"native", "marlin"}:
        model._fp8_load_plan = FP8LoadPlan(
            backend,
            dtype,
            checkpoint.fp8_scales,
            checkpoint.scaled_fp8,
        )
    return model


def finalize_dit_quantization(model: torch.nn.Module, *, label: str = "Krea2") -> None:
    int8_plan = getattr(model, "_int8_load_plan", None)
    if int8_plan is not None:
        from .int8 import convert_int8_linears

        converted = convert_int8_linears(
            model,
            int8_plan.specs,
            int8_plan.dtype,
        )
        if not converted:
            raise RuntimeError(
                "INT8 ConvRot selected but no compatible linear layers were found"
            )
        model._uses_int8 = True
        logger.info("%s INT8 backend: ConvRot W8A8 (%d linears)", label, converted)
        return

    plan = getattr(model, "_fp8_load_plan", None)
    if plan is None:
        return
    from .quantization import FLOAT8_DTYPES

    if plan.backend == "native":
        from .native_fp8 import convert_native_fp8_linears

        conversion = convert_native_fp8_linears(model, plan.dtype, plan.scales)
        backend_name = "native"
        skipped = conversion.skipped
    else:
        from .marlin import convert_fp8_linears

        conversion = convert_fp8_linears(model, plan.dtype, plan.scales)
        backend_name = "Marlin"
        skipped = conversion.skipped_unaligned
    if not conversion.converted and not skipped:
        raise RuntimeError(
            f"{backend_name} FP8 selected but no compatible {label} linear layers "
            "were found"
        )
    remaining = [
        name
        for name, parameter in model.named_parameters()
        if parameter.dtype in FLOAT8_DTYPES
    ]
    if remaining:
        raise RuntimeError(
            f"{label} FP8 parameters were not converted: {remaining[:3]}"
        )
    if plan.backend == "native":
        if conversion.converted:
            model._uses_native_fp8 = True
    else:
        model.to(dtype=plan.dtype)
        model._uses_marlin = True
    logger.info(
        "%s FP8 backend: %s (%d linears, %d compute-dtype fallbacks)",
        label,
        backend_name,
        conversion.converted,
        len(skipped),
    )


def load_vae(name: str = "qwen-image-16ch__bf16.safetensors", device="cuda",
             dtype=torch.bfloat16, model_root: str = DEFAULT_MODEL_ROOT) -> WanVAE:
    path = require_model("vae", name, model_root, "image VAE")
    logger.info("loading vae %s", path)
    sd = load_state_dict(path)
    dim = sd["decoder.head.0.gamma"].shape[0]
    image_channels = sd["encoder.conv1.weight"].shape[1]
    conv_out_channels = sd["decoder.head.2.weight"].shape[0]
    with torch.device("meta"):
        model = WanVAE(dim=dim, z_dim=16, dim_mult=(1, 2, 4, 4), num_res_blocks=2,
                       attn_scales=(), temperal_downsample=(False, True, True),
                       image_channels=image_channels, conv_out_channels=conv_out_channels)
    if device != "cpu":
        accel.tune_backends()
    return _load_into(model, sd, dtype, device)


def load_text_encoder(
    name: str = "qwen3-vl-4b__bf16.safetensors",
    device="cuda",
    dtype=torch.bfloat16,
    model_root: str = DEFAULT_MODEL_ROOT,
    fp8_backend: str = "auto",
    int8_backend: str = "auto",
):
    from .models.text_encoder import Qwen3VLTextEncoder

    path = require_model("text_encoders", name, model_root, "text encoder")
    logger.info("loading text encoder %s", path)
    return Qwen3VLTextEncoder(
        path,
        device=device,
        dtype=dtype,
        fp8_backend=fp8_backend,
        int8_backend=int8_backend,
    )


def _upscale_descriptor(path: str):
    import spandrel

    if path.lower().endswith(".safetensors"):
        from safetensors.torch import load_file

        sd = load_file(path, device="cpu")
    else:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    if "module.layers.0.residual_group.blocks.0.norm1.weight" in sd:
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
    out = spandrel.ModelLoader().load_from_state_dict(sd).eval()
    if not isinstance(out, spandrel.ImageModelDescriptor):
        raise RuntimeError("Upscale model must be a single-image model.")
    return out


@lru_cache(maxsize=128)
def _upscale_scale(path: str, mtime_ns: int, size: int) -> float:
    return float(_upscale_descriptor(path).scale)


def upscale_model_scale(name: str, model_root: str = DEFAULT_MODEL_ROOT) -> float:
    path = require_model("upscale_models", name, model_root, "upscale model")
    metadata = Path(path).stat()
    try:
        return _upscale_scale(path, metadata.st_mtime_ns, metadata.st_size)
    except (RuntimeError, ValueError, TypeError, EOFError, pickle.UnpicklingError) as exc:
        raise ValueError(f"cannot inspect upscale model {name!r}: {exc}") from exc


def upscale_model_scale_hint(name: str) -> int | None:
    match = re.match(r"^(\d+)x", name, re.IGNORECASE)
    if match is None:
        match = re.search(r"[_-]x(\d+)(?=[_.-]|$)", name, re.IGNORECASE)
    return int(match.group(1)) if match is not None else None


_EAGER_UPSCALE_ARCHITECTURES = frozenset({
    "SPAN",
    "DAT",
    "ATD",
    "DRCT",
    "HAT",
    "SwinIR",
    "Swin2SR",
})
# Transformer upscalers verified to retain ~50 dB PSNR and run cleanly with
# direct BF16 weights/inputs (ATD loses accuracy under BF16; SwinIR keeps FP32
# internal buffers).
_BF16_UPSCALE_ARCHITECTURES = frozenset({"DAT"})
# Window-attention restoration models (e.g. SCUNet) recompile slowly across
# einops/window shapes; run them eager (in FP16 when supported).
_EAGER_RESTORATION_ARCHITECTURES = frozenset({"SCUNet"})


def load_upscale_model(name: str, device="cuda",
                       model_root: str = DEFAULT_MODEL_ROOT):
    """Load a spandrel-compatible image upscaler."""
    path = require_model("upscale_models", name, model_root, "upscale model")
    logger.info("loading upscale model %s", path)
    out = _upscale_descriptor(path)
    out = out.to(device)
    if device != "cpu":
        # ``out.model`` is the bare nn.Module; the descriptor wrapper only
        # forwards to it, so NHWC + compilation can be applied underneath it.
        accel.tune_backends()
        architecture = getattr(getattr(out, "architecture", None), "id", None)
        if architecture in _EAGER_UPSCALE_ARCHITECTURES:
            # SPAN mutates eval_conv weights on every forward; window-attention
            # transformers recompile slowly across varying edge tile shapes.
            if (
                architecture in _BF16_UPSCALE_ARCHITECTURES
                and getattr(out, "supports_bfloat16", False)
                and torch.cuda.is_available()
                and torch.cuda.is_bf16_supported()
            ):
                out = out.to(torch.bfloat16)
                logger.info("using BF16 eager execution for %s upscale model %s", architecture, name)
            else:
                logger.info("using eager execution for %s upscale model %s", architecture, name)
        else:
            if getattr(out, "supports_half", False):
                out = out.half()
                logger.info("using FP16 compiled execution for %s upscale model %s", architecture, name)
            out._model = accel.compile_module(accel.channels_last(out.model))
    return out


def load_restoration_model(
    name: str,
    device="cuda",
    model_root: str = DEFAULT_MODEL_ROOT,
):
    """Load a Spandrel-compatible same-resolution restoration model."""
    import spandrel

    path = require_model(
        "restoration_models",
        name,
        model_root,
        "restoration model",
    )
    logger.info("loading restoration model %s", path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = spandrel.ModelLoader().load_from_state_dict(state).eval()
    if not isinstance(model, spandrel.ImageModelDescriptor):
        raise RuntimeError("Restoration model must be a single-image model.")
    if (
        model.scale != 1
        or model.input_channels != 3
        or model.output_channels != 3
    ):
        raise RuntimeError(
            "Restoration model must preserve resolution and three RGB channels."
        )
    model = model.to(device)
    if device != "cpu":
        accel.tune_backends()
        architecture = getattr(getattr(model, "architecture", None), "id", None)
        if getattr(model, "supports_half", False):
            model = model.half()
            logger.info("using FP16 execution for %s restoration model %s", architecture, name)
        if architecture in _EAGER_RESTORATION_ARCHITECTURES:
            logger.info("using eager execution for %s restoration model %s", architecture, name)
        else:
            model._model = accel.compile_module(
                accel.channels_last(model.model)
            )
    return model
