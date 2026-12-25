"""Colour correction for the SeedVR2 output.

``wavelet_reconstruction`` / ``adain_color_fix`` are the transfers used by the
SeedVR research code (they originate from StableSR): the upscaled result keeps
its high frequency detail while the low frequency colour comes from the input.

``lab_color_transfer`` additionally matches CIELAB chrominance histograms and
is the pipeline default.

All functions take ``(B, C, H, W)`` tensors; the range only matters for
``lab_color_transfer`` which expects ``[-1, 1]``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from ..color_space import lab_to_rgb, rgb_to_lab

__all__ = [
    "adain_color_fix",
    "wavelet_reconstruction",
    "lab_color_transfer",
    "apply_color_correction",
    "COLOR_CORRECTIONS",
]

#: The ``color_correction`` names :func:`apply_color_correction` takes.
COLOR_CORRECTIONS = ("none", "wavelet", "adain", "lab")


# --- AdaIN -----------------------------------------------------------------

def adain_color_fix(content_feat: Tensor, style_feat: Tensor) -> Tensor:
    """Match the per-channel mean/std of ``content_feat`` to ``style_feat``."""
    c_mean = content_feat.mean(dim=(2, 3), keepdim=True)
    c_std = content_feat.std(dim=(2, 3), keepdim=True) + 1e-5
    s_mean = style_feat.mean(dim=(2, 3), keepdim=True)
    s_std = style_feat.std(dim=(2, 3), keepdim=True) + 1e-5
    return (content_feat - c_mean) / c_std * s_std + s_mean


# --- wavelet ---------------------------------------------------------------

def wavelet_blur(image: Tensor, radius: int) -> Tensor:
    """3x3 binomial kernel applied with dilation ``radius``."""
    radius = max(1, min(radius, max(1, min(image.shape[-2:]) // 8)))
    kernel = torch.tensor(
        [[0.0625, 0.125, 0.0625],
         [0.1250, 0.250, 0.1250],
         [0.0625, 0.125, 0.0625]],
        dtype=image.dtype, device=image.device,
    )
    channels = image.shape[1]
    kernel = kernel[None, None].repeat(channels, 1, 1, 1)
    image = F.pad(image, (radius,) * 4, mode="replicate")
    return F.conv2d(image, kernel, groups=channels, dilation=radius)


def wavelet_decomposition(image: Tensor, levels: int = 5) -> tuple[Tensor, Tensor]:
    """Split into (high frequency detail, low frequency colour)."""
    high_freq = torch.zeros_like(image)
    low_freq = image
    for i in range(levels):
        low_freq = wavelet_blur(image, 2 ** i)
        high_freq = high_freq + (image - low_freq)
        image = low_freq
    return high_freq, low_freq


def wavelet_reconstruction(content_feat: Tensor, style_feat: Tensor) -> Tensor:
    """Content detail + style colour."""
    content_high, _ = wavelet_decomposition(content_feat)
    style_low = style_feat
    for i in range(5):
        style_low = wavelet_blur(style_low, 2 ** i)
    return content_high + style_low


def match_histogram(
    source: Tensor,
    reference: Tensor,
    *,
    fast: bool = False,
    bins: int = 1024,
) -> Tensor:
    """Quantile (CDF) matching of ``source`` onto ``reference``."""
    shape = source.shape
    src = source.flatten()
    ref = reference.flatten()
    if fast and src.numel() >= 65536 and bins >= 16:
        # One host sync for the four extremes (float64 holds each exactly).
        s_min, s_max, r_min, r_max = torch.stack(
            [value.double() for value in (*torch.aminmax(src), *torch.aminmax(ref))]
        ).tolist()
        if s_max > s_min and r_max > r_min:
            src_hist = torch.histc(src, bins=bins, min=s_min, max=s_max)
            ref_hist = torch.histc(ref, bins=bins, min=r_min, max=r_max)
            src_cdf = src_hist.cumsum(0)
            src_cdf = src_cdf / src_cdf[-1].clamp_min(1.0)
            ref_cdf = ref_hist.cumsum(0)
            ref_cdf = ref_cdf / ref_cdf[-1].clamp_min(1.0)
            mapped_bins = torch.searchsorted(ref_cdf, src_cdf).clamp_(0, bins - 1)
            ref_centers = torch.linspace(
                r_min, r_max, steps=bins, device=source.device, dtype=src.dtype
            )
            lut = ref_centers[mapped_bins]
            scale = (bins - 1) / (s_max - s_min)
            idx = ((src - s_min) * scale).long().clamp_(0, bins - 1)
            return lut[idx].reshape(shape)
    src_sorted, src_index = torch.sort(src)
    ref_sorted, _ = torch.sort(ref)
    if src_sorted.numel() == ref_sorted.numel():
        matched_sorted = ref_sorted
    else:
        quantiles = torch.linspace(0, 1, src_sorted.numel(), device=source.device)
        idx = (quantiles * (ref_sorted.numel() - 1)).long().clamp_(0, ref_sorted.numel() - 1)
        matched_sorted = ref_sorted[idx]
    return matched_sorted.new_empty(src.shape).scatter_(
        0, src_index.to(matched_sorted.device), matched_sorted
    ).reshape(shape)


def lab_color_transfer(content_feat: Tensor, style_feat: Tensor,
                       luminance_weight: float = 0.8,
                       *, fast: bool = False) -> Tensor:
    """Wavelet reconstruction followed by CIELAB histogram matching.

    Inputs and outputs are in ``[-1, 1]``.  ``luminance_weight`` is how much of
    the content's own L* channel is kept.
    """
    dtype = content_feat.dtype
    style = style_feat.float()
    content_feat = content_feat.float()
    if content_feat.shape[-2:] != style.shape[-2:]:
        style = F.interpolate(style, size=content_feat.shape[-2:], mode="bilinear",
                              align_corners=False)
    content = wavelet_reconstruction(content_feat, style)

    content_lab = rgb_to_lab(content.add(1.0).mul(0.5).clamp_(0.0, 1.0))
    style_lab = rgb_to_lab(style.add(1.0).mul(0.5).clamp_(0.0, 1.0))

    matched_a = match_histogram(content_lab[:, 1], style_lab[:, 1], fast=fast)
    matched_b = match_histogram(content_lab[:, 2], style_lab[:, 2], fast=fast)
    if luminance_weight < 1.0:
        matched_l = match_histogram(content_lab[:, 0], style_lab[:, 0], fast=fast)
        lightness = content_lab[:, 0] * luminance_weight + matched_l * (1.0 - luminance_weight)
    else:
        lightness = content_lab[:, 0]

    result = lab_to_rgb(torch.stack([lightness, matched_a, matched_b], dim=1))
    return result.mul_(2.0).sub_(1.0).to(dtype)


def apply_color_correction(
    method: str,
    content_feat: Tensor,
    style_feat: Tensor,
    *,
    fast: bool = False,
) -> Tensor:
    """Dispatch on the ``color_correction`` name used by the workflow."""
    if method == "none":
        return content_feat
    if method == "wavelet":
        return wavelet_reconstruction(content_feat, style_feat)
    if method == "adain":
        return adain_color_fix(content_feat, style_feat)
    if method == "lab":
        return lab_color_transfer(content_feat, style_feat, fast=fast)
    raise ValueError(f"unknown color correction method: {method!r}")
