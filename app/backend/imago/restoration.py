"""Conservative same-resolution image restoration."""

from __future__ import annotations

import logging
import math
from numbers import Integral, Real

import torch
from . import cuda_capture
import torch.nn.functional as F
from torch import Tensor

from .color_space import lab_to_rgb, rgb_to_lab
from .fields import number_field
from .gpu_memory import stitch_device
from .image_ops import gaussian_blur, padding_mode, tiled_upscale
from .upscale import _model_dtype

logger = logging.getLogger(__name__)

#: Each restoration mode and the name the Studio shows for it.
MODE_LABELS = {
    "off": "Off",
    "smart-sharpen": "Smart sharpen",
    "scunet-real-psnr": "SCUNet quality",
    "scunet-real-gan": "SCUNet texture",
    "dncnn-color-blind": "DnCNN fast",
}
MODES = tuple(MODE_LABELS)
NEURAL_MODES = frozenset(MODES[2:])
DEFAULT_MODE = "off"
DEFAULT_STRENGTH = 1.0
STRENGTH_RANGE = (0.0, 1.0)
DEFAULT_TILE = 512
DEFAULT_OVERLAP = 32
MODEL_NAMES = {
    "scunet-real-psnr": "scunet_color_real_psnr.pth",
    "scunet-real-gan": "scunet_color_real_gan.pth",
    "dncnn-color-blind": "dncnn_color_blind.pth",
}
EXPECTED_ARCHITECTURES = {
    "scunet-real-psnr": "SCUNet",
    "scunet-real-gan": "SCUNet",
    "dncnn-color-blind": "DnCNN",
}


def _validate_image(image: Tensor) -> None:
    if image.ndim != 4 or image.shape[-1] != 3:
        raise ValueError("restoration input must be a BHWC RGB tensor")
    if not torch.is_floating_point(image):
        raise ValueError("restoration input must be floating point")
    if not torch.isfinite(image).all():
        raise ValueError("restoration input must contain only finite values")


def validate_mode(mode: str) -> None:
    if mode not in MODES:
        allowed = ", ".join(MODES)
        raise ValueError(f"restoration-mode must be one of: {allowed}")


def validate_strength(strength: float) -> None:
    number_field(strength, "restoration-strength", STRENGTH_RANGE)


def required_model_name(mode: str) -> str | None:
    validate_mode(mode)
    return MODEL_NAMES.get(mode)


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


def _gaussian_blur(image: Tensor, sigma: float) -> Tensor:
    return gaussian_blur(image, sigma, max(1, math.ceil(3 * sigma)))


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
    amount = number_field(amount, "amount", (0.0, 1.0))
    radius = _positive_float(radius, "radius", 5)
    threshold = number_field(threshold, "threshold", (0.0, 1.0))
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
        mode=padding_mode(image, 1),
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
    strength = number_field(strength, "strength", (0.0, 1.0))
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
    strength = number_field(strength, "strength", (0.0, 1.0))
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
        mode=padding_mode(lightness, radius),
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


def _validate_model(model, mode: str) -> None:
    if mode not in NEURAL_MODES:
        raise ValueError(f"{mode!r} is not a neural restoration mode")
    architecture = getattr(getattr(model, "architecture", None), "id", None)
    expected = EXPECTED_ARCHITECTURES[mode]
    if architecture != expected:
        raise ValueError(
            f"{mode} requires a {expected} checkpoint, got {architecture!r}"
        )
    if (
        getattr(model, "scale", None) != 1
        or getattr(model, "input_channels", None) != 3
        or getattr(model, "output_channels", None) != 3
    ):
        raise ValueError(
            f"{mode} checkpoint must be a same-resolution three-channel model"
        )


@torch.inference_mode()
def apply(
    image: Tensor,
    mode: str = DEFAULT_MODE,
    strength: float = DEFAULT_STRENGTH,
    *,
    model=None,
    device: str | torch.device = "cuda",
    tile: int = DEFAULT_TILE,
    overlap: int = DEFAULT_OVERLAP,
) -> Tensor:
    """Apply one selected same-resolution restoration mode to a BHWC image."""
    _validate_image(image)
    validate_mode(mode)
    validate_strength(strength)
    if mode == "off" or strength == 0:
        return image
    if mode == "smart-sharpen":
        return smart_sharpen(image, amount=strength)
    if model is None:
        raise ValueError(f"{mode} requires a loaded restoration model")
    if (
        isinstance(tile, bool)
        or not isinstance(tile, Integral)
        or tile < 128
        or tile % 8
    ):
        raise ValueError("restoration tile must be a multiple of 8 at least 128")
    if (
        isinstance(overlap, bool)
        or not isinstance(overlap, Integral)
        or not 0 <= overlap < tile
    ):
        raise ValueError(
            "restoration overlap must be non-negative and smaller than tile"
        )

    _validate_model(model, mode)
    target = torch.device(device)
    model.to(target)
    source = image.movedim(-1, 1).float().to(target)
    # The restored float32 image and its tile-weight plane.
    output_device = stitch_device(target, image.numel() * 4 + image.shape[1] * image.shape[2] * 4)
    model_dtype = _model_dtype(model)
    current_tile = int(tile)
    while True:
        try:
            restored = tiled_upscale(
                source,
                lambda sample: model(
                    sample.to(dtype=model_dtype).contiguous(
                        memory_format=torch.channels_last
                    )
                ).float(),
                tile_x=current_tile,
                tile_y=current_tile,
                overlap=min(int(overlap), current_tile - 1),
                upscale_amount=1,
                output_device=output_device,
            ).clamp_(0, 1)
            break
        except torch.cuda.OutOfMemoryError:
            if output_device.type == "cuda":
                output_device = torch.device("cpu")
                logger.warning(
                    "restoration GPU stitching OOM, retrying with CPU accumulation"
                )
            else:
                current_tile //= 2
                logger.warning(
                    "restoration model OOM, retrying with tile=%d",
                    current_tile,
                )
            cuda_capture.empty_cache()
            if current_tile < 128:
                raise

    original = image.movedim(-1, 1).to(
        device=output_device,
        dtype=restored.dtype,
    )
    result = torch.lerp(original, restored, strength).clamp_(0, 1)
    return result.to(dtype=image.dtype).movedim(1, -1)
