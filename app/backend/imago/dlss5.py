"""Same-resolution DLSS5NR enhancement using locally supplied weights."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch
from torch import Tensor

from . import loaders
from .limits import MAX_SEEDVR2_SEED
from .components import COMPONENTS, Component, ComponentCache

if TYPE_CHECKING:
    from .dlss5nr import DLSS5NR

logger = logging.getLogger(__name__)

MODEL_DIRECTORY = "DLSS5NR"
MODEL_NAME = "dlss5nr.safetensors"
CONFIG_NAME = "config.json"
#: Where DLSS 5 runs, and the name the Studio shows for it.
POSITION_LABELS = {"before-upscale": "Before upscaling", "final": "Final step"}
POSITIONS = tuple(POSITION_LABELS)
INTENSITY_RANGE = (0.0, 2.0)
STYLES = (0, 1, 2)
CONTROL_RANGES = {"tone": (0.0, 2.0), "structure": (0.0, 2.0), "skin": (-1.0, 2.0)}
# The network needs this many pixels on each side of its input.
MIN_INPUT_SIDE = 33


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
        or not INTENSITY_RANGE[0] <= intensity <= INTENSITY_RANGE[1]
    ):
        low, high = INTENSITY_RANGE
        raise ValueError(f"dlss5-intensity must be between {low:g} and {high:g}")


def parse_seed(value: object) -> int | Literal["generation"]:
    if isinstance(value, str):
        value = value.strip().lower()
        if value == "generation":
            return "generation"
        if value.isdecimal():
            value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_SEEDVR2_SEED:
        raise ValueError("dlss5-seed must be an unsigned 32-bit integer or 'generation'")
    return value


def validate_controls(
    *, intensity: float, style: int, tone: float, structure: float,
    skin: float, auto_mask: bool,
) -> None:
    validate_intensity(intensity)
    if isinstance(style, bool) or not isinstance(style, int) or style not in STYLES:
        raise ValueError(
            f"dlss5-style must be {', '.join(map(str, STYLES[:-1]))}, or {STYLES[-1]}"
        )
    for name, value in (("tone", tone), ("structure", structure), ("skin", skin)):
        low, high = CONTROL_RANGES[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not low <= value <= high
        ):
            raise ValueError(f"dlss5-{name} must be between {low:g} and {high:g}")
    if not isinstance(auto_mask, bool):
        raise ValueError("dlss5-auto-mask must be true or false")


OWNER = "finish:dlss5"


def model_component(model_root: str, device: str) -> Component:
    weights, config = require_models(model_root)
    return Component(OWNER, "model", (Path(weights), Path(config)), (), device)


def _load_model(weights: str, config: str, device: str) -> DLSS5NR:
    from .dlss5nr import DLSS5NR

    logger.info("Loading DLSS5NR on %s (native FP16 on CUDA)", device)
    return DLSS5NR(weights, config, device=device)


def _resident_bytes(model: DLSS5NR) -> int:
    """DLSS keeps its weights in a lazily filled store, not module parameters."""
    store = getattr(getattr(model, "weights", None), "cache", {})
    return sum(tensor.numel() * tensor.element_size() for tensor in store.values())


def _model(model_root: str, device: str, components: ComponentCache = COMPONENTS) -> DLSS5NR:
    weights, config = require_models(model_root)
    # 0.15 GB: dropped rather than parked when evicted.
    return components.get(
        model_component(model_root, device), lambda: _load_model(weights, config, device),
        modules=lambda _model: (), measure=_resident_bytes,
    )


def release_model(components: ComponentCache = COMPONENTS) -> None:
    """Drop the cached DLSS model and release its accelerator allocations."""
    components.drop(OWNER)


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
    model = _model(model_root, device)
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
        rgb = model.render(source, head, geometry, intensity).float()
        if source.shape[-1] == 4:
            rgb = torch.cat((rgb, source[..., 3:4].float().to(rgb.device)), dim=-1)
        outputs.append(rgb)
        del features, head
    return torch.stack(outputs)
