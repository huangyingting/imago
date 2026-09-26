"""Same-resolution DLSS5NR enhancement using locally supplied weights."""

from __future__ import annotations

import logging
import math
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch
from torch import Tensor

from . import loaders

if TYPE_CHECKING:
    from .dlss5nr import DLSS5NR

logger = logging.getLogger(__name__)

MODEL_DIRECTORY = "DLSS5NR"
MODEL_NAME = "dlss5nr.safetensors"
CONFIG_NAME = "config.json"
POSITIONS = ("before-upscale", "final")
LEGACY_CONTROLS = {
    "position": "final",
    "intensity": 1.0,
    "style": 0,
    "tone": 1.0,
    "structure": 1.0,
    "skin": -1.0,
    "auto_mask": True,
    "seed": "generation",
}


def require_models(model_root: str) -> tuple[str, str]:
    return (
        loaders.require_model(
            MODEL_DIRECTORY, MODEL_NAME, model_root, "DLSS 5 checkpoint"
        ),
        loaders.require_model(
            MODEL_DIRECTORY, CONFIG_NAME, model_root, "DLSS 5 configuration"
        ),
    )


def validate_intensity(intensity: float) -> None:
    if (
        isinstance(intensity, bool)
        or not isinstance(intensity, (int, float))
        or not math.isfinite(intensity)
        or not 0 <= intensity <= 2
    ):
        raise ValueError("dlss5-intensity must be between 0 and 2")


def parse_seed(value: object) -> int | Literal["generation"]:
    if isinstance(value, str):
        value = value.strip().lower()
        if value == "generation":
            return "generation"
        if value.isdecimal():
            value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**32:
        raise ValueError("dlss5-seed must be an unsigned 32-bit integer or 'generation'")
    return value


def validate_controls(
    *, intensity: float, style: int, tone: float, structure: float,
    skin: float, auto_mask: bool,
) -> None:
    validate_intensity(intensity)
    if isinstance(style, bool) or not isinstance(style, int) or style not in (0, 1, 2):
        raise ValueError("dlss5-style must be 0, 1, or 2")
    for name, value, minimum in (
        ("tone", tone, 0), ("structure", structure, 0), ("skin", skin, -1),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not minimum <= value <= 2
        ):
            raise ValueError(f"dlss5-{name} must be between {minimum} and 2")
    if not isinstance(auto_mask, bool):
        raise ValueError("dlss5-auto-mask must be true or false")


def _snapshot(path: str) -> tuple[int, int, int, int]:
    stat = Path(path).stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=1)
def _load_model(
    weights: str,
    config: str,
    device: str,
    snapshots: tuple[tuple[int, int, int, int], tuple[int, int, int, int]],
) -> DLSS5NR:
    from .dlss5nr import DLSS5NR

    logger.info("Loading DLSS5NR on %s (native FP16 on CUDA)", device)
    return DLSS5NR(weights, config, device=device)


def release_model() -> None:
    """Drop the cached DLSS model and release its accelerator allocations."""
    _load_model.cache_clear()


@torch.inference_mode()
def enhance(
    image: Tensor,
    *,
    model_root: str,
    device: str,
    intensity: float = 0.5,
    style: int = 0,
    tone: float = 1.5,
    structure: float = 1.0,
    skin: float = -1.0,
    auto_mask: bool = True,
    seed: int = 0,
) -> Tensor:
    """Enhance BHWC RGB/RGBA images; preserve dimensions and alpha exactly."""
    validate_controls(
        intensity=intensity, style=style, tone=tone, structure=structure,
        skin=skin, auto_mask=auto_mask,
    )
    if (
        image.ndim != 4
        or min(image.shape[:3]) < 1
        or image.shape[-1] not in (3, 4)
    ):
        raise ValueError("DLSS 5 input must be a non-empty BHWC RGB/RGBA batch")
    if not image.is_floating_point() or not torch.isfinite(image).all():
        raise ValueError("DLSS 5 input must contain finite floating-point pixels")
    if image.min() < 0 or image.max() > 1:
        raise ValueError("DLSS 5 input pixels must be between 0 and 1")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**64:
        raise ValueError("DLSS 5 seed must be an unsigned 64-bit integer")
    if intensity == 0:
        return image

    from .dlss5nr import geometry_from_valid
    from .dlss5nr.preprocess import make_features

    geometry = geometry_from_valid(image.shape[2], image.shape[1])
    weights, config = require_models(model_root)
    model = _load_model(
        weights, config, device, (_snapshot(weights), _snapshot(config))
    )
    outputs = []
    # The upstream graph is single-image; don't multiply its 4K VRAM peak by
    # the generation batch size or retain one image's head during the next.
    for index, source in enumerate(image):
        features = make_features(
            source, geometry, seed=(seed + index) & 0xFFFFFFFF, device=device,
            style=style, tone=tone, structure=structure, skin=skin,
            auto_mask=auto_mask,
        )
        head = model(features, geometry)
        rgb = model.render(source, head, geometry, intensity).float().cpu()
        if source.shape[-1] == 4:
            rgb = torch.cat((rgb, source[..., 3:4].float().cpu()), dim=-1)
        outputs.append(rgb)
        del features, head
    return torch.stack(outputs)
