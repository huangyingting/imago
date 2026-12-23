"""Checkpoint and LoRA checks from safetensors headers, without loading weights."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from math import prod
from pathlib import Path
from typing import Any, Mapping

from safetensors import SafetensorError, safe_open


Shapes = Mapping[str, tuple[int, ...]]


@lru_cache(maxsize=512)
def _weight_shapes(
    path: str, device: int, inode: int, size: int, mtime: int, ctime: int,
) -> dict[str, tuple[int, ...]]:
    try:
        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            return {
                key: tuple(checkpoint.get_slice(key).get_shape())
                for key in checkpoint.keys()
            }
    except SafetensorError as exc:
        raise ValueError(f"unreadable safetensors header: {path}: {exc}") from exc


def weight_shapes(path: str | Path) -> Shapes:
    path = Path(path).resolve()
    stat = path.stat()
    return _weight_shapes(
        str(path), stat.st_dev, stat.st_ino, stat.st_size,
        stat.st_mtime_ns, stat.st_ctime_ns,
    )


def lora_tensor_pairs(
    path: str | Path,
    parse: Callable[[str], tuple[str, str] | None],
    family: str,
) -> dict[str, dict[str, tuple[int, ...]]]:
    """A LoRA file's tensor shapes by target and slot (``parse`` maps a key
    to them, or ``None`` when it is not one of the family's tensors).
    Rejects unknown and duplicate tensors, empty files and non-scalar alphas;
    the family checks each target's shapes."""
    pairs: dict[str, dict[str, tuple[int, ...]]] = {}
    for key, shape in weight_shapes(path).items():
        parsed = parse(key)
        if parsed is None:
            raise ValueError(f"unsupported {family} LoRA tensor: {key}")
        target, slot = parsed
        pair = pairs.setdefault(target, {})
        if slot in pair:
            raise ValueError(f"duplicate {family} LoRA tensor: {key}")
        pair[slot] = shape
    if not pairs:
        raise ValueError(f"no {family} LoRA tensor pairs: {path}")
    for target, pair in pairs.items():
        if "alpha" in pair and prod(pair["alpha"]) != 1:
            raise ValueError(f"{family} LoRA alpha must be scalar: {target}")
    return pairs


#: What a LoRA catalog item's ``compatibility`` may declare.
COMPATIBILITY_FIELDS = frozenset({"base_models", "format", "targets", "style_reference"})


def _compatibility(item: Mapping[str, Any]) -> Mapping[str, Any]:
    compatibility = item.get("compatibility", {})
    unknown = sorted(set(compatibility) - COMPATIBILITY_FIELDS)
    if unknown:
        raise ValueError(f"unknown LoRA compatibility field: {unknown[0]}")
    return compatibility


def lora_declared_families(item: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the base model family IDs declared for a LoRA catalog item."""
    compatibility = _compatibility(item)
    if "base_models" in compatibility:
        values = compatibility["base_models"]
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            raise ValueError("LoRA compatibility.base_models must be a list of strings")
        if values:
            return tuple(dict.fromkeys(values))
    # Undeclared items belong to the family their ``<family>/`` folder names.
    from .model_layout import family_from_model_path

    family = family_from_model_path(str(item.get("path", "")))
    return (family,) if family else ()


def validate_lora_metadata(
    item: Mapping[str, Any],
    *,
    required_family: str,
) -> None:
    compatibility = _compatibility(item)
    if "base_models" in compatibility:
        values = compatibility["base_models"]
        if (
            not isinstance(values, list)
            or not all(isinstance(value, str) for value in values)
            or required_family not in values
        ):
            raise ValueError(f"LoRA compatibility.base_models does not include {required_family}")
    from .model_layout import family_descriptor

    descriptor = family_descriptor(required_family)
    family_label = descriptor.family_label if descriptor is not None else required_family
    formats = set(descriptor.lora_formats) if descriptor is not None else set()
    adapter_format = compatibility.get("format")
    if adapter_format is not None and (
        not isinstance(adapter_format, str) or adapter_format not in formats
    ):
        raise ValueError(f"unsupported {family_label} LoRA format: {adapter_format}")
    targets = compatibility.get("targets")
    if targets is not None and targets != ["dit"]:
        raise ValueError(f"{family_label} LoRAs must target only the DiT")

