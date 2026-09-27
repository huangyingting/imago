"""Conservative, float-preserving image restoration experiments."""

from __future__ import annotations

import math
from numbers import Integral, Real

import torch
import torch.nn.functional as F
from torch import Tensor

from .color_space import lab_to_rgb, rgb_to_lab


def _validate_image(image: Tensor) -> None:
    if image.ndim != 4 or image.shape[-1] != 3:
        raise ValueError("restoration input must be a BHWC RGB tensor")
    if not torch.is_floating_point(image):
        raise ValueError("restoration input must be floating point")
    if not torch.isfinite(image).all():
        raise ValueError("restoration input must contain only finite values")


def _unit_float(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(f"{name} must be between 0 and 1")
    return float(value)


def _positive_float(value: float, name: str, maximum: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or not 0 < value <= maximum
    ):
        raise ValueError(f"{name} must be greater than 0 and at most {maximum:g}")
    return float(value)


def _bounded_int(value: int, name: str, minimum: int, maximum: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not minimum <= value <= maximum
    ):
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return int(value)


def _padding_mode(image: Tensor, radius: int) -> str:
    return (
        "reflect"
        if image.shape[-2] > radius and image.shape[-1] > radius
        else "replicate"
    )


def _gaussian_blur(image: Tensor, sigma: float) -> Tensor:
    radius = max(1, math.ceil(3 * sigma))
    positions = torch.arange(
        -radius,
        radius + 1,
        dtype=image.dtype,
        device=image.device,
    )
    kernel = torch.exp(-positions.square() / (2 * sigma * sigma))
    kernel /= kernel.sum()
    channels = image.shape[1]
    horizontal = kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
    vertical = kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
    mode = _padding_mode(image, radius)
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


def _lab_lightness(image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    rgb = image.movedim(-1, 1).float().clamp(0, 1)
    lab = rgb_to_lab(rgb)
    return rgb, lab, lab[:, :1] / 100


def _replace_lightness(
    image: Tensor,
    rgb: Tensor,
    lab: Tensor,
    lightness: Tensor,
) -> Tensor:
    identity = lab_to_rgb(lab)
    adjusted = lab.clone()
    adjusted[:, :1] = lightness.clamp(0, 1) * 100
    converted = lab_to_rgb(adjusted)
    return (rgb + converted - identity).clamp(0, 1).to(image.dtype).movedim(1, -1)


@torch.inference_mode()
def smart_sharpen(
    image: Tensor,
    amount: float = 0.35,
    radius: float = 1.0,
    threshold: float = 0.01,
) -> Tensor:
    """Sharpen perceptual lightness while limiting noise and halo amplification."""
    _validate_image(image)
    amount = _unit_float(amount, "amount")
    radius = _positive_float(radius, "radius", 5)
    threshold = _unit_float(threshold, "threshold")
    if amount == 0:
        return image

    rgb, lab, lightness = _lab_lightness(image)
    detail = lightness - _gaussian_blur(lightness, radius)
    selected = detail.sign() * (detail.abs() - threshold).clamp_min(0)
    limited = selected / (1 + selected.abs() / 0.08)
    return _replace_lightness(
        image,
        rgb,
        lab,
        lightness + amount * limited,
    )


def _haar_split(image: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, tuple[int, int]]:
    height, width = image.shape[-2:]
    padded = F.pad(
        image,
        (0, width % 2, 0, height % 2),
        mode=_padding_mode(image, 1),
    )
    a = padded[..., 0::2, 0::2]
    b = padded[..., 0::2, 1::2]
    c = padded[..., 1::2, 0::2]
    d = padded[..., 1::2, 1::2]
    return (
        (a + b + c + d) * 0.5,
        (a - b + c - d) * 0.5,
        (a + b - c - d) * 0.5,
        (a - b - c + d) * 0.5,
        (height, width),
    )


def _haar_merge(
    low: Tensor,
    horizontal: Tensor,
    vertical: Tensor,
    diagonal: Tensor,
    shape: tuple[int, int],
) -> Tensor:
    output = low.new_empty(
        low.shape[:-2] + (low.shape[-2] * 2, low.shape[-1] * 2)
    )
    output[..., 0::2, 0::2] = (low + horizontal + vertical + diagonal) * 0.5
    output[..., 0::2, 1::2] = (low - horizontal + vertical - diagonal) * 0.5
    output[..., 1::2, 0::2] = (low + horizontal - vertical - diagonal) * 0.5
    output[..., 1::2, 1::2] = (low - horizontal - vertical + diagonal) * 0.5
    return output[..., : shape[0], : shape[1]]


def _soft_threshold(detail: Tensor, threshold: Tensor) -> Tensor:
    return detail.sign() * (detail.abs() - threshold).clamp_min(0)


@torch.inference_mode()
def wavelet_denoise(
    image: Tensor,
    strength: float = 0.5,
    levels: int = 3,
) -> Tensor:
    """Denoise perceptual lightness with a multilevel orthonormal Haar transform."""
    _validate_image(image)
    strength = _unit_float(strength, "strength")
    levels = _bounded_int(levels, "levels", 1, 4)
    if strength == 0:
        return image

    rgb, lab, lightness = _lab_lightness(image)
    low = lightness
    pyramid: list[tuple[Tensor, Tensor, Tensor, tuple[int, int]]] = []
    noise_sigma: Tensor | None = None
    for _ in range(levels):
        low, horizontal, vertical, diagonal, shape = _haar_split(low)
        if noise_sigma is None:
            noise_sigma = diagonal.abs().flatten(1).median(dim=1).values
            noise_sigma = (noise_sigma / 0.6745).view(-1, 1, 1, 1)
        pyramid.append((horizontal, vertical, diagonal, shape))

    assert noise_sigma is not None
    noise_variance = noise_sigma.square()
    for horizontal, vertical, diagonal, shape in reversed(pyramid):
        details = []
        for detail in (horizontal, vertical, diagonal):
            observed_variance = detail.square().mean(dim=(-2, -1), keepdim=True)
            signal_sigma = (observed_variance - noise_variance).clamp_min(1e-8).sqrt()
            threshold = (
                strength * noise_variance / signal_sigma
            ).clamp_max(3 * noise_sigma)
            details.append(_soft_threshold(detail, threshold))
        low = _haar_merge(low, *details, shape)

    return _replace_lightness(image, rgb, lab, low)


@torch.inference_mode()
def non_local_means(
    image: Tensor,
    strength: float = 0.35,
    patch_radius: int = 1,
    search_radius: int = 3,
    filtering_h: float = 0.04,
) -> Tensor:
    """Denoise perceptual lightness using bounded patch-based non-local means."""
    _validate_image(image)
    strength = _unit_float(strength, "strength")
    patch_radius = _bounded_int(patch_radius, "patch-radius", 1, 3)
    search_radius = _bounded_int(search_radius, "search-radius", 1, 5)
    filtering_h = _positive_float(filtering_h, "filtering-h", 0.25)
    if strength == 0:
        return image

    rgb, lab, lightness = _lab_lightness(image)
    radius = patch_radius + search_radius
    padded = F.pad(
        lightness,
        (radius, radius, radius, radius),
        mode=_padding_mode(lightness, radius),
    )
    height, width = lightness.shape[-2:]
    weighted = torch.zeros_like(lightness)
    weights = torch.zeros_like(lightness)
    kernel = patch_radius * 2 + 1
    for y in range(-search_radius, search_radius + 1):
        for x in range(-search_radius, search_radius + 1):
            shifted = padded[
                ...,
                radius + y : radius + y + height,
                radius + x : radius + x + width,
            ]
            distance = F.avg_pool2d(
                (lightness - shifted).square(),
                kernel,
                stride=1,
                padding=patch_radius,
            )
            weight = torch.exp(-distance / (filtering_h * filtering_h))
            weighted.add_(shifted * weight)
            weights.add_(weight)
    denoised = weighted / weights.clamp_min(torch.finfo(weights.dtype).eps)
    return _replace_lightness(
        image,
        rgb,
        lab,
        torch.lerp(lightness, denoised, strength),
    )
