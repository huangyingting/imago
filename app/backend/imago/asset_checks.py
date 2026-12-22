"""Krea2 asset checks using tensor headers, without loading weight data."""

from __future__ import annotations

from functools import lru_cache
from math import prod
from pathlib import Path
from typing import Any, Mapping

import torch
from safetensors import SafetensorError, safe_open

from .lora import ADAPTER_SUFFIXES, _normalize_target
from .models.dit import Krea2Config, SingleStreamDiT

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


def krea2_checkpoint_shapes(path: str | Path) -> Shapes:
    if Path(path).suffix.lower() == ".pth":
        raise ValueError("Krea2 diffusion checkpoints require a safetensors container")
    raw = weight_shapes(path)
    prefix = "model.diffusion_model."
    shapes = (
        {key.removeprefix(prefix): shape for key, shape in raw.items() if key.startswith(prefix)}
        if any(key.startswith(prefix) for key in raw)
        else raw
    )
    required = {
        "first.weight",
        "last.linear.weight",
        "blocks.0.attn.wq.weight",
        "blocks.0.attn.wk.weight",
        "blocks.0.attn.qknorm.qnorm.scale",
        "blocks.0.attn.qknorm.knorm.scale",
        "txtfusion.projector.weight",
        "txtfusion.layerwise_blocks.0.prenorm.scale",
    }
    if not required <= shapes.keys():
        raise ValueError(f"not a recognized Krea2 diffusion checkpoint: {path}")
    first = shapes["first.weight"]
    if (
        len(first) != 2 or first[0] <= 0 or first[1] != 64
        or shapes["last.linear.weight"] != (64, first[0])
        or shapes["blocks.0.attn.wq.weight"] != (first[0], first[0])
        or shapes["blocks.0.attn.qknorm.qnorm.scale"] != (128,)
        or shapes["blocks.0.attn.qknorm.knorm.scale"] != (128,)
    ):
        raise ValueError(f"unsupported Krea2 diffusion tensor shapes: {path}")
    return shapes


@lru_cache(maxsize=1)
def _standard_lora_targets() -> Shapes:
    with torch.device("meta"):
        model = SingleStreamDiT(Krea2Config())
    return {
        name: tuple(parameter.shape)
        for name, parameter in model.named_parameters()
        if name.endswith(".weight")
    }


def lora_declared_families(item: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the normalized base model family IDs declared for a LoRA catalog item."""
    compatibility = item.get("compatibility", {})
    found: list[str] = []
    for field in ("families", "base_models", "backends"):
        if field not in compatibility:
            continue
        values = compatibility[field]
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            raise ValueError(f"LoRA compatibility.{field} must be a list of strings")
        for value in values:
            if value not in found:
                found.append(value)
    if found:
        return tuple(found)
    # Undeclared items belong to the family their ``<family>/`` folder names.
    from .model_layout import family_from_model_path

    family = family_from_model_path(str(item.get("path", "")))
    return (family,) if family else ()


def validate_lora_metadata(
    item: Mapping[str, Any],
    *,
    required_family: str,
) -> None:
    compatibility = item.get("compatibility", {})
    for field in ("families", "base_models", "backends"):
        if field not in compatibility:
            continue
        values = compatibility[field]
        if (
            not isinstance(values, list)
            or not all(isinstance(value, str) for value in values)
            or required_family not in values
        ):
            raise ValueError(f"LoRA compatibility.{field} does not include {required_family}")
    from .model_layout import family_descriptor

    descriptor = family_descriptor(required_family)
    family_label = descriptor.family_label if descriptor is not None else required_family
    formats = set(descriptor.lora_formats) if descriptor is not None else set()
    for declaration in (compatibility, item):
        adapter_format = declaration.get("format")
        if adapter_format is not None and (
            not isinstance(adapter_format, str) or adapter_format not in formats
        ):
            raise ValueError(f"unsupported {family_label} LoRA format: {adapter_format}")
        targets = declaration.get("targets")
        if targets is not None and targets != ["dit"]:
            raise ValueError(f"{family_label} LoRAs must target only the DiT")


_MOSS_PROJ_SHAPES: dict[str, tuple[int, int]] = {
    "q": (3072, 3072),
    "k": (3072, 3072),
    "v": (3072, 3072),
    "qkv": (9216, 3072),
    "o": (3072, 3072),
    "ffn_up_gate": (16384, 3072),
    "ffn_down": (3072, 8192),
}


def validate_moss_lora(path: str | Path) -> None:
    """Validate a MOSS-Image-SFT LoRA (down/up or A/B, with or without ``.proj.``, including fused ``qkv``)."""
    from .backends.moss_image import _normalize_moss_adapter_key

    pairs: dict[str, dict[str, tuple[int, ...]]] = {}
    for key, shape in weight_shapes(path).items():
        parsed = _normalize_moss_adapter_key(key)
        if parsed is None:
            raise ValueError(f"unsupported MOSS LoRA tensor: {key}")
        target, slot = parsed
        pair = pairs.setdefault(target, {})
        if slot in pair:
            raise ValueError(f"duplicate MOSS LoRA tensor: {key}")
        pair[slot] = shape
    if not pairs:
        raise ValueError(f"no MOSS LoRA tensor pairs: {path}")
    for target, pair in pairs.items():
        parts = target.split(".")
        layer_idx = int(parts[1])
        proj = parts[2]
        if not 0 <= layer_idx < 42 or proj not in _MOSS_PROJ_SHAPES:
            raise ValueError(f"LoRA target is not compatible with MOSS: {target}")
        if "alpha" in pair and prod(pair["alpha"]) != 1:
            raise ValueError(f"MOSS LoRA alpha must be scalar: {target}")
        if "down" not in pair or "up" not in pair:
            raise ValueError(f"incomplete MOSS LoRA tensor pair: {target}")
        down, up = pair["down"], pair["up"]
        if len(down) != 2 or len(up) != 2 or down[0] <= 0 or up[1] != down[0]:
            raise ValueError(f"invalid MOSS LoRA rank: {target}")
        expected = _MOSS_PROJ_SHAPES[proj]
        actual = (up[0], down[1])
        if actual != expected:
            raise ValueError(
                f"LoRA target {target} has shape {actual}, "
                f"but MOSS requires {expected}"
            )


def validate_krea2_lora(path: str | Path, targets: Shapes | None = None) -> None:
    targets = _standard_lora_targets() if targets is None else targets
    kohya = {
        f"lora_unet_{name.removesuffix('.weight').replace('.', '_')}":
        name.removesuffix(".weight")
        for name in targets if name.endswith(".weight")
    }
    pairs: dict[str, dict[str, tuple[int, ...]]] = {}
    for key, shape in weight_shapes(path).items():
        for suffix, slot in ADAPTER_SUFFIXES:
            if key.endswith(suffix):
                source = key[:-len(suffix)]
                target = kohya.get(source, _normalize_target(source, "diffusion_model."))
                pair = pairs.setdefault(target, {})
                if slot in pair:
                    raise ValueError(f"duplicate Krea2 LoRA tensor: {key}")
                pair[slot] = shape
                break
        else:
            raise ValueError(f"unsupported Krea2 LoRA tensor: {key}")
    if not pairs:
        raise ValueError(f"no Krea2 LoRA tensor pairs: {path}")
    for target, pair in pairs.items():
        expected = targets.get(target + ".weight")
        if expected is None:
            raise ValueError(f"LoRA target is not compatible with Krea2: {target}")
        if "alpha" in pair and prod(pair["alpha"]) != 1:
            raise ValueError(f"LoRA alpha must be scalar: {target}")
        if {"A", "B"} <= pair.keys() and not {"W1", "W2"} & pair.keys():
            a, b = pair["A"], pair["B"]
            if len(a) < 2 or len(b) < 2 or a[0] <= 0 or a[0] != prod(b[1:]):
                raise ValueError(f"invalid Krea2 LoRA rank: {target}")
            actual = (b[0], prod(a[1:]))
        elif {"W1", "W2"} <= pair.keys() and not {"A", "B"} & pair.keys():
            w1, w2 = pair["W1"], pair["W2"]
            if len(w1) != 2 or len(w2) != 2:
                raise ValueError(f"unsupported Krea2 LoKR dimensions: {target}")
            actual = tuple(left * right for left, right in zip(w1, w2))
        else:
            raise ValueError(f"incomplete Krea2 LoRA tensor pair: {target}")
        if actual != expected:
            raise ValueError(
                f"LoRA target {target} has shape {actual}, "
                f"but Krea2 requires {expected}"
            )
