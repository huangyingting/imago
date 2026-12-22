"""Edge-aware final cleanup for suppressing low-contrast output artifacts."""

from __future__ import annotations

import math
from numbers import Real

import torch
import torch.nn.functional as F
from torch import Tensor

from .color_space import lab_to_rgb, rgb_to_lab

DEFAULT_STRENGTH = 0.4
STRENGTH_RANGE = (0.0, 1.0)

_BILATERAL_RADIUS = 3
_BILATERAL_SPATIAL_SIGMA = 2.0
_BILATERAL_COLOR_SIGMA = 4.0
_EDGE_LOW = 0.005
_EDGE_HIGH = 0.040
_EDGE_MASK_SIGMA = 0.8
_LUMINANCE_RATIO = 0.55
_STRIPE_ROWS = 128


def validate_strength(strength: float) -> None:
    """Validate the public cleanup strength."""
    if (
        isinstance(strength, bool)
        or not isinstance(strength, Real)
        or not math.isfinite(strength)
        or not STRENGTH_RANGE[0] <= strength <= STRENGTH_RANGE[1]
    ):
        low, high = STRENGTH_RANGE
        raise ValueError(f"final-cleanup-strength must be between {low:g} and {high:g}")


def _padding_mode(image: Tensor, radius: int) -> str:
    return (
        "reflect"
        if image.shape[-2] > radius and image.shape[-1] > radius
        else "replicate"
    )


def _gaussian_kernel(
    sigma: float,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    radius = round(3 * sigma)
    positions = torch.arange(
        -radius,
        radius + 1,
        dtype=dtype,
        device=device,
    )
    kernel = torch.exp(-positions.square() / (2 * sigma * sigma))
    return kernel / kernel.sum()


def _gaussian_blur(image: Tensor, sigma: float) -> Tensor:
    kernel = _gaussian_kernel(
        sigma,
        dtype=image.dtype,
        device=image.device,
    )
    radius = kernel.numel() // 2
    channels = image.shape[1]
    mode = _padding_mode(image, radius)
    horizontal = kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
    vertical = kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
    blurred = F.conv2d(
        F.pad(image, (radius, radius, 0, 0), mode=mode),
        horizontal,
        groups=channels,
    )
    return F.conv2d(
        F.pad(blurred, (0, 0, radius, radius), mode=mode),
        vertical,
        groups=channels,
    )


def _edge_protection(rgb: Tensor) -> Tensor:
    luminance = (
        rgb[:, 0:1] * 0.299
        + rgb[:, 1:2] * 0.587
        + rgb[:, 2:3] * 0.114
    )
    guide = _gaussian_blur(luminance, 1.0)
    sobel_x = guide.new_tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
    ).view(1, 1, 3, 3)
    padded = F.pad(guide, (1, 1, 1, 1), mode=_padding_mode(guide, 1))
    gradient_x = F.conv2d(padded, sobel_x)
    gradient_y = F.conv2d(padded, sobel_x.transpose(-1, -2))
    magnitude = torch.sqrt(gradient_x.square() + gradient_y.square())
    protection = ((magnitude - _EDGE_LOW) / (_EDGE_HIGH - _EDGE_LOW)).clamp(
        0,
        1,
    )
    return _gaussian_blur(protection, _EDGE_MASK_SIGMA)


def _bilateral_filter_one(lab: Tensor) -> Tensor:
    radius = _BILATERAL_RADIUS
    diameter = radius * 2 + 1
    y, x = torch.meshgrid(
        torch.arange(-radius, radius + 1, dtype=lab.dtype, device=lab.device),
        torch.arange(-radius, radius + 1, dtype=lab.dtype, device=lab.device),
        indexing="ij",
    )
    spatial = torch.exp(
        -(x.square() + y.square()) / (2 * _BILATERAL_SPATIAL_SIGMA**2)
    ).reshape(1, 1, diameter * diameter, 1, 1)
    padded = F.pad(
        lab,
        (radius, radius, radius, radius),
        mode=_padding_mode(lab, radius),
    )
    stripes = []
    for start in range(0, lab.shape[-2], _STRIPE_ROWS):
        rows = min(_STRIPE_ROWS, lab.shape[-2] - start)
        source = padded[:, :, start : start + rows + 2 * radius]
        neighbors = F.unfold(source, kernel_size=diameter).reshape(
            1,
            3,
            diameter * diameter,
            rows,
            lab.shape[-1],
        )
        center = lab[:, :, start : start + rows].unsqueeze(2)
        range_weights = torch.exp(
            -(neighbors - center).square().sum(dim=1, keepdim=True)
            / (2 * _BILATERAL_COLOR_SIGMA**2)
        )
        weights = range_weights * spatial
        stripes.append(
            (neighbors * weights).sum(dim=2) / weights.sum(dim=2)
        )
    return torch.cat(stripes, dim=2)


def _bilateral_filter(lab: Tensor) -> Tensor:
    return torch.cat(
        [_bilateral_filter_one(sample.unsqueeze(0)) for sample in lab],
        dim=0,
    )


@torch.inference_mode()
def finish(image: Tensor, strength: float = DEFAULT_STRENGTH) -> Tensor:
    """Clean flat regions while preserving structural edges and fine detail.

    Input and output use the pipeline's BHWC, sRGB-encoded, ``[0, 1]`` tensor
    convention. Filtering runs in float32 CIELAB on the input tensor's device.
    """
    if image.ndim != 4 or image.shape[-1] != 3:
        raise ValueError("final cleanup input must be a BHWC RGB tensor")
    if not torch.is_floating_point(image):
        raise ValueError("final cleanup input must be floating point")
    validate_strength(strength)
    if strength == 0:
        return image

    original_dtype = image.dtype
    rgb = image.movedim(-1, 1).float().clamp(0, 1)
    lab = rgb_to_lab(rgb)
    identity = lab_to_rgb(lab)
    smooth = _bilateral_filter(lab)
    weight = strength * (1 - _edge_protection(rgb))
    mixed = torch.cat(
        (
            torch.lerp(lab[:, :1], smooth[:, :1], weight * _LUMINANCE_RATIO),
            torch.lerp(lab[:, 1:], smooth[:, 1:], weight),
        ),
        dim=1,
    )
    converted = lab_to_rgb(mixed)
    result = (rgb + converted - identity).clamp(0, 1)
    return result.to(original_dtype).movedim(1, -1)
