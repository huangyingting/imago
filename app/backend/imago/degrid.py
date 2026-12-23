"""Suppression of the faint 2px Nyquist lattice some VAE decoders and upscalers
leave in their output; shared by the decoders and the finishing stages."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


DEFAULT_UPSCALE_NYQUIST_DEGRID_LIMIT = 0.015
_NYQUIST_KERNEL_9 = (1.0, -8.0, 28.0, -56.0, 70.0, -56.0, 28.0, -8.0, 1.0)
#: Phase-locked lattice amplitude below which an image is treated as clean.
NYQUIST_GRID_FLOOR = 0.5 / 255.0
_AUTO_LIMIT_RANGE = (0.004, 0.05)
_AUTO_LIMIT_SAMPLES = 1_000_000


def _lattice_amplitude(grid: Tensor) -> Tensor:
    """Peak-to-peak amplitude of the phase-locked 2px lattice, per image.

    The VAE grid is tied to the decoder's output stride, so its phase is the
    same across the frame: averaging each ``(y % 2, x % 2)`` sublattice keeps
    the grid while incoherent detail in the notch band cancels out.
    """
    h = grid.shape[-2] // 2 * 2
    w = grid.shape[-1] // 2 * 2
    cropped = grid[..., :h, :w]
    means = torch.stack(
        [cropped[..., i::2, j::2].mean(dim=(-2, -1)) for i in (0, 1) for j in (0, 1)],
        dim=-1,
    )
    return (means.amax(-1) - means.amin(-1)).amax(-1)


def _auto_limit(grid: Tensor) -> Tensor:
    """Per-image correction cap: 3x the 75th percentile of the notch residual
    (flat regions dominate, so it tracks the grid; edges are the outliers)."""
    flat = grid.abs().reshape(grid.shape[0], -1)
    if flat.shape[-1] > _AUTO_LIMIT_SAMPLES:
        flat = flat[:, :: flat.shape[-1] // _AUTO_LIMIT_SAMPLES + 1]
    return (torch.quantile(flat, 0.75, dim=1) * 3.0).clamp(*_AUTO_LIMIT_RANGE)


def suppress_vae_nyquist_grid(
    pixels_bchw: Tensor,
    *,
    limit: float | None = None,
) -> Tensor:
    """Suppress the faint 2px Nyquist lattice produced by Wan/Qwen-Image VAEs.

    Uses a separable 9-tap alternating binomial notch with 2D response
    ``(1 - sin^8(wx/2))(1 - sin^8(wy/2))`` — an exact zero at 2px horizontal,
    vertical, and checkerboard frequencies and flat 8th-order unity at DC and
    lower frequencies. The removed component is clamped to ``[-limit, limit]``
    (per image from the residual when ``limit`` is None) so real high-contrast
    edges pass through, and images without a measurable phase-locked lattice
    are returned untouched. Detection and auto limit follow the DeGrid node
    (lunaaispace-eng, Apache-2.0).
    """
    if pixels_bchw.shape[-1] < 5 or pixels_bchw.shape[-2] < 5:
        return pixels_bchw
    if limit is not None and limit <= 0.0:
        return pixels_bchw
    x = pixels_bchw.float()
    channels = x.shape[1]
    k1d = torch.tensor(_NYQUIST_KERNEL_9, device=x.device, dtype=torch.float32) / 256.0
    kx = k1d.view(1, 1, 1, 9).expand(channels, 1, 1, 9)
    ky = k1d.view(1, 1, 9, 1).expand(channels, 1, 9, 1)
    bx = F.conv2d(F.pad(x, (4, 4, 0, 0), mode="reflect"), kx, groups=channels)
    by = F.conv2d(F.pad(x, (0, 0, 4, 4), mode="reflect"), ky, groups=channels)
    bxy = F.conv2d(F.pad(bx, (0, 0, 4, 4), mode="reflect"), ky, groups=channels)
    grid = bx + by - bxy
    present = _lattice_amplitude(grid) >= NYQUIST_GRID_FLOOR
    if not bool(present.any()):
        return pixels_bchw
    cap = (
        _auto_limit(grid)
        if limit is None
        else torch.full((x.shape[0],), float(limit), device=x.device)
    ).view(-1, 1, 1, 1)
    grid = torch.maximum(torch.minimum(grid, cap), -cap)
    grid = grid * present.view(-1, 1, 1, 1)
    out = (x - grid).clamp_(0.0, 1.0)
    return out.to(pixels_bchw.dtype)
