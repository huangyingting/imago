"""Same-resolution DLSS5NR finishing using locally supplied weights."""

from __future__ import annotations

import logging
import math
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from . import loaders

if TYPE_CHECKING:
    from .dlss5nr import DLSS5NR

logger = logging.getLogger(__name__)

MODEL_DIRECTORY = "DLSS5NR"
MODEL_NAME = "dlss5nr.safetensors"
CONFIG_NAME = "config.json"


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


@torch.inference_mode()
def enhance(
    image: Tensor,
    *,
    model_root: str,
    device: str,
    intensity: float = 1.0,
    seed: int = 0,
) -> Tensor:
    """Enhance BHWC RGB/RGBA images; preserve dimensions and alpha exactly."""
    validate_intensity(intensity)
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
            source, geometry, seed=(seed + index) & 0xFFFFFFFF, device=device
        )
        head = model(features, geometry)
        rgb = model.render(source, head, geometry, intensity).float().cpu()
        if source.shape[-1] == 4:
            rgb = torch.cat((rgb, source[..., 3:4].float().cpu()), dim=-1)
        outputs.append(rgb)
        del features, head
    return torch.stack(outputs)
