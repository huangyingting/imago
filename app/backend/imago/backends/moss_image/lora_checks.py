"""MOSS-Image LoRA validation from safetensors headers."""

from __future__ import annotations

from math import prod
from pathlib import Path

from ...asset_checks import weight_shapes
from ...loaders import DEFAULT_MODEL_ROOT, _require_family_lora


def require_moss_lora(
    name: str,
    model_root: str = DEFAULT_MODEL_ROOT,
) -> str:
    path = _require_family_lora(name, model_root, "moss_image")
    validate_moss_lora(path)
    return path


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
    from . import _normalize_moss_adapter_key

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
