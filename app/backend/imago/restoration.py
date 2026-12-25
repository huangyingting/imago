"""Conservative same-resolution image restoration."""

from __future__ import annotations

import logging
import math
from numbers import Integral, Real

import torch
from torch import Tensor

from .color_space import apply_lab_edit, rgb_to_lab
from .fields import number_field
from .gpu_memory import stitch_device
from .image_ops import gaussian_blur
from .upscale import apply_tiled_model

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
    adjusted = lab.clone()
    adjusted[:, :1] = lightness.clamp(0, 1) * 100
    return apply_lab_edit(rgb, lab, adjusted).to(image.dtype).movedim(1, -1)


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
    source = image.movedim(-1, 1).to(target).float()
    # The restored float32 image and its tile-weight plane.
    output_device = stitch_device(target, image.numel() * 4 + image.shape[1] * image.shape[2] * 4)
    restored = apply_tiled_model(
        model, source, tile=int(tile), overlap=min(int(overlap), int(tile) - 1),
        output_device=output_device, label="restoration",
    ).clamp_(0, 1)
    # Stitching may have fallen back to the CPU.
    output_device = restored.device

    original = image.movedim(-1, 1).to(
        device=output_device,
        dtype=restored.dtype,
    )
    result = torch.lerp(original, restored, strength).clamp_(0, 1)
    return result.to(dtype=image.dtype).movedim(1, -1)
