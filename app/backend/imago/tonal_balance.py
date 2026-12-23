"""Color-preserving perceptual range expansion and cast correction."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from .color_space import lab_to_rgb, rgb_to_lab

DEFAULT_BLACK_PERCENTILE = 0.5
DEFAULT_WHITE_PERCENTILE = 99.5
DEFAULT_NEUTRAL_STRENGTH = 1.0
MAX_BLACK_PERCENTILE = 5.0
MIN_WHITE_PERCENTILE = 95.0
BLACK_PERCENTILE_RANGE = (0.0, MAX_BLACK_PERCENTILE)
WHITE_PERCENTILE_RANGE = (MIN_WHITE_PERCENTILE, 100.0)
NEUTRAL_STRENGTH_RANGE = (0.0, 1.0)
_MAX_PERCENTILE_SAMPLES = 262_144
_NEUTRAL_CHROMA_LIMIT = 12.0
_MAX_CAST_CORRECTION = 8.0
_MAX_WORKING_PIXELS = 1_048_576


def validate_neutral_strength(strength: float) -> None:
    if not NEUTRAL_STRENGTH_RANGE[0] <= strength <= NEUTRAL_STRENGTH_RANGE[1]:
        raise ValueError(
            "tonal-balance-neutral-strength must be between {:g} and {:g}".format(
                *NEUTRAL_STRENGTH_RANGE
            )
        )


def validate_percentiles(black: float, white: float) -> None:
    """Validate conservative percentile endpoints."""
    if not BLACK_PERCENTILE_RANGE[0] <= black <= BLACK_PERCENTILE_RANGE[1]:
        raise ValueError(
            "tonal-balance-black-percentile must be between {:g} and {:g}".format(
                *BLACK_PERCENTILE_RANGE
            )
        )
    if not WHITE_PERCENTILE_RANGE[0] <= white <= WHITE_PERCENTILE_RANGE[1]:
        raise ValueError(
            "tonal-balance-white-percentile must be between {:g} and {:g}".format(
                *WHITE_PERCENTILE_RANGE
            )
        )
    if black >= white:
        raise ValueError(
            "tonal-balance-black-percentile must be smaller than "
            "tonal-balance-white-percentile"
        )


def _sample_lab(image: Tensor) -> Tensor:
    height, width = image.shape[1:3]
    stride = max(
        1,
        math.ceil(math.sqrt(height * width / _MAX_PERCENTILE_SAMPLES)),
    )
    sampled = image[:, ::stride, ::stride].float().clamp(0, 1)
    return rgb_to_lab(sampled.movedim(-1, 1)).flatten(2)


def _neutral_cast(samples: Tensor) -> Tensor:
    lightness = samples[:, 0]
    a = samples[:, 1]
    b = samples[:, 2]
    chroma = torch.sqrt(a.square() + b.square())
    candidates = (
        (lightness >= 10)
        & (lightness <= 98)
        & (chroma <= _NEUTRAL_CHROMA_LIMIT)
    )
    weights = (
        (1 - chroma / _NEUTRAL_CHROMA_LIMIT).clamp_min(0).square()
        * candidates
    )
    weight_sum = weights.sum(dim=1)
    enough = candidates.sum(dim=1) >= 32
    cast_a = (a * weights).sum(dim=1) / weight_sum.clamp_min(1e-6)
    cast_b = (b * weights).sum(dim=1) / weight_sum.clamp_min(1e-6)
    cast = torch.stack((cast_a, cast_b), dim=1)
    cast = cast.clamp(-_MAX_CAST_CORRECTION, _MAX_CAST_CORRECTION)
    return torch.where(enough[:, None], cast, torch.zeros_like(cast))


@torch.no_grad()
def finish(
    image: Tensor,
    black_percentile: float = DEFAULT_BLACK_PERCENTILE,
    white_percentile: float = DEFAULT_WHITE_PERCENTILE,
    neutral_strength: float = DEFAULT_NEUTRAL_STRENGTH,
) -> Tensor:
    """Expand perceptual luminance and remove a conservative global color cast.

    Input and output use the pipeline's BHWC, sRGB-encoded, ``[0, 1]`` tensor
    convention. Statistics and corrections are independent for each batch item.
    """
    if image.ndim != 4 or image.shape[-1] != 3:
        raise ValueError("tonal-balance input must be a BHWC RGB tensor")
    validate_percentiles(black_percentile, white_percentile)
    validate_neutral_strength(neutral_strength)

    samples = _sample_lab(image)
    cast = _neutral_cast(samples) * neutral_strength
    endpoints = torch.quantile(
        samples[:, 0],
        torch.tensor(
            [black_percentile / 100, white_percentile / 100],
            device=samples.device,
        ),
        dim=1,
    )
    low = endpoints[0].view(-1, 1, 1)
    high = endpoints[1].view(-1, 1, 1)
    span = high - low
    result = torch.empty_like(image)
    rows = max(
        1,
        _MAX_WORKING_PIXELS // max(1, image.shape[0] * image.shape[2]),
    )
    for start in range(0, image.shape[1], rows):
        stop = min(start + rows, image.shape[1])
        lab = rgb_to_lab(
            image[:, start:stop].float().clamp(0, 1).movedim(-1, 1)
        )
        lightness = lab[:, 0]
        lab[:, 0] = torch.where(
            span > torch.finfo(lab.dtype).eps,
            (lightness - low)
            * (100 / span.clamp_min(torch.finfo(lab.dtype).eps)),
            lightness,
        ).clamp(0, 100)

        lab[:, 1:] -= cast[:, :, None, None]
        endpoint_chroma_scale = torch.minimum(
            lab[:, 0:1] / 5,
            (100 - lab[:, 0:1]) / 5,
        ).clamp(0, 1)
        lab[:, 1:] *= endpoint_chroma_scale
        rgb = lab_to_rgb(lab)
        rgb = torch.where(lab[:, 0:1] == 0, torch.zeros_like(rgb), rgb)
        rgb = torch.where(lab[:, 0:1] == 100, torch.ones_like(rgb), rgb)
        result[:, start:stop] = rgb.movedim(1, -1).to(image.dtype)
    return result
