"""Shared differentiable sRGB and CIELAB conversions."""

from __future__ import annotations

import torch
from torch import Tensor

_RGB_TO_XYZ = (
    (0.4124564, 0.3575761, 0.1804375),
    (0.2126729, 0.7151522, 0.0721750),
    (0.0193339, 0.1191920, 0.9503041),
)
_XYZ_TO_RGB = (
    (3.2404542, -1.5371385, -0.4985314),
    (-0.9692660, 1.8760108, 0.0415560),
    (0.0556434, -0.2040259, 1.0572252),
)
_D65 = (0.95047, 1.0, 1.08883)
_EPSILON = 6.0 / 29.0


def _matmul_channels(image: Tensor, matrix: tuple[tuple[float, ...], ...]) -> Tensor:
    transform = torch.tensor(matrix, dtype=image.dtype, device=image.device)
    batch, _channels, height, width = image.shape
    converted = torch.matmul(
        image.permute(0, 2, 3, 1).reshape(-1, 3),
        transform.T,
    )
    return converted.reshape(batch, height, width, 3).permute(0, 3, 1, 2)


def rgb_to_lab(rgb: Tensor) -> Tensor:
    """Convert BCHW sRGB in ``[0, 1]`` to CIELAB using a D65 white point."""
    linear = torch.where(
        rgb > 0.04045,
        ((rgb + 0.055) / 1.055).pow(2.4),
        rgb / 12.92,
    )
    xyz = _matmul_channels(linear, _RGB_TO_XYZ)
    white = torch.tensor(
        _D65,
        dtype=xyz.dtype,
        device=xyz.device,
    )[None, :, None, None]
    normalized = xyz / white
    transformed = torch.where(
        normalized > _EPSILON ** 3,
        normalized.clamp_min(1e-12).pow(1 / 3),
        normalized / (3 * _EPSILON ** 2) + 4 / 29,
    )
    lightness = 116 * transformed[:, 1:2] - 16
    a = 500 * (transformed[:, 0:1] - transformed[:, 1:2])
    b = 200 * (transformed[:, 1:2] - transformed[:, 2:3])
    return torch.cat((lightness, a, b), dim=1)


def lab_to_rgb(lab: Tensor) -> Tensor:
    """Convert BCHW CIELAB using D65 to sRGB in ``[0, 1]``."""
    fy = (lab[:, 0:1] + 16) / 116
    fx = fy + lab[:, 1:2] / 500
    fz = fy - lab[:, 2:3] / 200
    transformed = torch.cat((fx, fy, fz), dim=1)
    xyz = torch.where(
        transformed > _EPSILON,
        transformed.pow(3),
        3 * _EPSILON ** 2 * (transformed - 4 / 29),
    )
    white = torch.tensor(
        _D65,
        dtype=xyz.dtype,
        device=xyz.device,
    )[None, :, None, None]
    linear = _matmul_channels(xyz * white, _XYZ_TO_RGB).clamp(0, 1)
    return torch.where(
        linear > 0.0031308,
        1.055 * linear.clamp_min(1e-12).pow(1 / 2.4) - 0.055,
        12.92 * linear,
    ).clamp(0, 1)


def apply_lab_edit(rgb: Tensor, lab: Tensor, edited: Tensor) -> Tensor:
    """``rgb`` (BCHW, ``[0, 1]``) with the change from its ``lab`` to
    ``edited`` applied as an RGB difference, so the conversion's round-trip
    error never reaches pixels the edit leaves alone."""
    return (rgb + lab_to_rgb(edited) - lab_to_rgb(lab)).clamp(0, 1)
