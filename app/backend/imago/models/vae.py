"""Qwen-Image VAE using the Wan2.1 architecture for still-image inference.

Still-image latents have one temporal frame, so temporal feature caching and
temporal up/downsampling are unnecessary. Checkpoint key names remain unchanged.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Callable, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

logger = logging.getLogger(__name__)


class CausalConv3d(nn.Conv3d):
    """Conv3d with causal zero padding along the temporal axis."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._padding = 2 * self.padding[0]
        self.padding = (0, self.padding[1], self.padding[2])
        self._weight_2d: Tensor | None = None
        self._weight_2d_version: int | None = None

    def _apply(self, fn, recurse=True):
        self._weight_2d = None
        self._weight_2d_version = None
        return super()._apply(fn, recurse=recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self._weight_2d = None
        self._weight_2d_version = None
        return super()._load_from_state_dict(*args, **kwargs)

    def _still_frame_weight_2d(self) -> Tensor:
        weight = self.weight
        if self.kernel_size[0] == 1:
            return weight[:, :, 0]
        cached = self._weight_2d
        version = weight._version
        if (
            cached is None
            or self._weight_2d_version != version
            or cached.device != weight.device
            or cached.dtype != weight.dtype
        ):
            cached = weight[:, :, -1].contiguous()
            self._weight_2d = cached
            self._weight_2d_version = version
        return cached

    def forward(self, x: Tensor) -> Tensor:
        # For a single frame (T=1) with full causal temporal padding (k_t - 1),
        # all preceding padded frames are zero, so the 3D convolution depends
        # solely on the last temporal kernel slice and is mathematically
        # identical to a 2D convolution (3x fewer FLOPs for k_t=3, no pad copy).
        if (
            x.shape[2] == 1
            and self.dilation[0] == 1
            and self._padding == self.kernel_size[0] - 1
        ):
            return F.conv2d(
                x.squeeze(2),
                self._still_frame_weight_2d(),
                self.bias,
                stride=self.stride[1:],
                padding=self.padding[1:],
                dilation=self.dilation[1:],
                groups=self.groups,
            ).unsqueeze(2)
        if self._padding > 0:
            x = F.pad(x, (0, 0, 0, 0, self._padding, 0))
        return super().forward(x)


class RMS_norm(nn.Module):
    def __init__(self, dim: int, channel_first: bool = True, images: bool = True, bias: bool = False):
        super().__init__()
        broadcastable_dims = (1, 1, 1) if not images else (1, 1)
        shape = (dim, *broadcastable_dims) if channel_first else (dim,)
        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        out = F.normalize(x, dim=(1 if self.channel_first else -1)) * self.scale * self.gamma.to(x)
        if self.bias is not None:
            out = out + self.bias.to(x)
        return out


class Resample(nn.Module):
    def __init__(self, dim: int, mode: str):
        super().__init__()
        assert mode in ("none", "upsample2d", "upsample3d", "downsample2d", "downsample3d")
        self.dim = dim
        self.mode = mode
        if mode in ("upsample2d", "upsample3d"):
            self.resample = nn.Sequential(
                nn.Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim // 2, 3, padding=1),
            )
            if mode == "upsample3d":
                self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode in ("downsample2d", "downsample3d"):
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
            if mode == "downsample3d":
                self.time_conv = CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))
        else:
            self.resample = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        # Temporal convolutions are only active for cached multi-frame inference.
        t = x.shape[2]
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = self.resample(x)
        return rearrange(x, "(b t) c h w -> b c t h w", t=t)


class ResidualBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.residual = nn.Sequential(
            RMS_norm(in_dim, images=False),
            nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            CausalConv3d(out_dim, out_dim, 3, padding=1),
        )
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.residual(x) + self.shortcut(x)


class AttentionBlock(nn.Module):
    """Single-head spatial self-attention."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.norm = RMS_norm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        t = x.shape[2]
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = self.norm(x)
        q, k, v = self.to_qkv(x).chunk(3, dim=1)
        b, c, h, w = q.shape
        q, k, v = (t_.view(b, 1, c, h * w).transpose(2, 3).contiguous() for t_ in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(2, 3).reshape(b, c, h, w)
        out = self.proj(out)
        out = rearrange(out, "(b t) c h w -> b c t h w", t=t)
        return out + identity


class Encoder3d(nn.Module):
    def __init__(self, dim=128, z_dim=4, input_channels=3, dim_mult=(1, 2, 4, 4), num_res_blocks=2,
                 attn_scales=(), temperal_downsample=(True, True, False), dropout=0.0):
        super().__init__()
        dims = [dim * u for u in [1] + list(dim_mult)]
        scale = 1.0
        self.conv1 = CausalConv3d(input_channels, dims[0], 3, padding=1)
        downsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            for _ in range(num_res_blocks):
                downsamples.append(ResidualBlock(in_dim, out_dim, dropout))
                if scale in attn_scales:
                    downsamples.append(AttentionBlock(out_dim))
                in_dim = out_dim
            if i != len(dim_mult) - 1:
                mode = "downsample3d" if temperal_downsample[i] else "downsample2d"
                downsamples.append(Resample(out_dim, mode=mode))
                scale /= 2.0
        self.downsamples = nn.Sequential(*downsamples)
        self.middle = nn.Sequential(
            ResidualBlock(out_dim, out_dim, dropout), AttentionBlock(out_dim),
            ResidualBlock(out_dim, out_dim, dropout),
        )
        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False), nn.SiLU(), CausalConv3d(out_dim, z_dim, 3, padding=1)
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        x = self.downsamples(x)
        x = self.middle(x)
        return self.head(x)


class Decoder3d(nn.Module):
    def __init__(self, dim=128, z_dim=4, output_channels=3, dim_mult=(1, 2, 4, 4), num_res_blocks=2,
                 attn_scales=(), temperal_upsample=(False, True, True), dropout=0.0):
        super().__init__()
        dims = [dim * u for u in [dim_mult[-1]] + list(dim_mult)[::-1]]
        scale = 1.0 / 2 ** (len(dim_mult) - 2)
        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)
        self.middle = nn.Sequential(
            ResidualBlock(dims[0], dims[0], dropout), AttentionBlock(dims[0]),
            ResidualBlock(dims[0], dims[0], dropout),
        )
        upsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            if i in (1, 2, 3):
                in_dim = in_dim // 2
            for _ in range(num_res_blocks + 1):
                upsamples.append(ResidualBlock(in_dim, out_dim, dropout))
                if scale in attn_scales:
                    upsamples.append(AttentionBlock(out_dim))
                in_dim = out_dim
            if i != len(dim_mult) - 1:
                mode = "upsample3d" if temperal_upsample[i] else "upsample2d"
                upsamples.append(Resample(out_dim, mode=mode))
                scale *= 2.0
        self.upsamples = nn.Sequential(*upsamples)
        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False), nn.SiLU(),
            CausalConv3d(out_dim, output_channels, 3, padding=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        x = self.middle(x)
        x = self.upsamples(x)
        return self.head(x)


class WanVAE(nn.Module):
    def __init__(self, dim=96, z_dim=16, dim_mult=(1, 2, 4, 4), num_res_blocks=2, attn_scales=(),
                 temperal_downsample=(False, True, True), image_channels=3, conv_out_channels=3,
                 dropout=0.0):
        super().__init__()
        self.z_dim = z_dim
        self.encoder = Encoder3d(dim, z_dim * 2, image_channels, dim_mult, num_res_blocks,
                                 attn_scales, temperal_downsample, dropout)
        self.conv1 = CausalConv3d(z_dim * 2, z_dim * 2, 1)
        self.conv2 = CausalConv3d(z_dim, z_dim, 1)
        self.decoder = Decoder3d(dim, z_dim, conv_out_channels, dim_mult, num_res_blocks,
                                 attn_scales, tuple(temperal_downsample)[::-1], dropout)

    def encode(self, x: Tensor) -> Tensor:
        """x: (B, 3, 1, H, W) in [-1, 1] -> mu (B, 16, 1, H/8, W/8)."""
        assert x.shape[2] == 1, "image-only VAE supports a single frame"
        out = self.encoder(x)
        mu, _log_var = self.conv1(out).chunk(2, dim=1)
        return mu

    def decode(self, z: Tensor) -> Tensor:
        """z: (B, 16, 1, h, w) -> (B, 3, 1, h*8, w*8) in [-1, 1]."""
        assert z.shape[2] == 1, "image-only VAE supports a single frame"
        return self.decoder(self.conv2(z))


def _tile_starts(size: int, tile: int, overlap: int) -> list[int]:
    if size <= tile:
        return [0]
    starts = list(range(0, size - tile + 1, tile - overlap))
    if starts[-1] + tile < size:
        starts.append(size - tile)
    return starts


def _blend_ramp(length: int, ramp: int, start: bool, end: bool, device) -> Tensor:
    weights = torch.ones(length, device=device)
    rising = (torch.arange(ramp, device=device) + 0.5) / ramp
    if start:
        weights[:ramp] = rising
    if end:
        weights[-ramp:] = rising.flip(0)
    return weights


def decode_tiled(
    decode: Callable[[Tensor], Tensor],
    z: Tensor,
    *,
    scale: int = 8,
    tile: int = 128,
    overlap: int = 32,
) -> Tensor:
    """Decode ``(B, C, T, h, w)`` latents in overlapping spatial tiles.

    Each tile decodes alone, which bounds activation memory at any size.
    Overlaps blend with linear ramps over ``overlap * scale`` pixels so seams
    fade; ``tile``/``overlap`` are in latent pixels.
    """
    height, width = z.shape[-2:]
    ramp = overlap * scale
    output = weights = None
    for top in _tile_starts(height, tile, overlap):
        for left in _tile_starts(width, tile, overlap):
            tile_h, tile_w = min(tile, height), min(tile, width)
            pixels = decode(z[..., top : top + tile_h, left : left + tile_w])
            if output is None:
                output = torch.zeros(
                    (*pixels.shape[:-2], height * scale, width * scale),
                    device=pixels.device, dtype=torch.float32,
                )
                weights = torch.zeros(
                    height * scale, width * scale, device=pixels.device
                )
            mask = (
                _blend_ramp(tile_h * scale, ramp, top > 0, top + tile_h < height, pixels.device)[:, None]
                * _blend_ramp(tile_w * scale, ramp, left > 0, left + tile_w < width, pixels.device)[None, :]
            )
            rows = slice(top * scale, (top + tile_h) * scale)
            cols = slice(left * scale, (left + tile_w) * scale)
            output[..., rows, cols] += pixels.float() * mask
            weights[rows, cols] += mask
    return (output / weights).to(pixels.dtype)


@contextmanager
def diffusers_tiling_suspended(vae: Any) -> Iterator[None]:
    """Decode a diffusers VAE in one pass or through ``decode_tiled`` without
    it re-tiling each piece; its own tiling stays on for encoding."""
    enabled = bool(getattr(vae, "use_tiling", False))
    if enabled:
        vae.disable_tiling()
    try:
        yield
    finally:
        if enabled:
            vae.enable_tiling()


def free_device_memory(device: torch.device | str) -> int | None:
    """Free bytes on a CUDA device, counting the allocator's cached blocks;
    ``None`` off CUDA or when it cannot be read."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    try:
        free, _total = torch.cuda.mem_get_info(device)
    except RuntimeError:
        return None
    return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def decode_within_memory(
    z: Tensor,
    *,
    untiled: Callable[[Tensor], Tensor],
    tiled: Callable[[Tensor], Tensor],
    bytes_needed: int,
    device: torch.device | str,
    label: str,
) -> Tensor:
    """Decode in one pass when it fits, otherwise tiled.

    Free memory is checked first, so a decode that cannot fit skips the
    doomed attempt and its out-of-memory unwind; an estimate that proves
    too small still falls back to tiles.
    """
    free = free_device_memory(device)
    if free is None or bytes_needed <= free:
        try:
            return untiled(z)
        except torch.cuda.OutOfMemoryError:
            pass
        # Retried outside the handler so the failed attempt's tensors are freed.
        torch.cuda.empty_cache()
        logger.warning(
            "%s VAE decode ran out of memory at %dx%d latent; retrying tiled",
            label, z.shape[-1], z.shape[-2],
        )
    else:
        logger.info(
            "%s VAE decode at %dx%d latent exceeds free memory; decoding tiled",
            label, z.shape[-1], z.shape[-2],
        )
    return tiled(z)


def decode_items(
    latents: Tensor,
    decode: Callable[[Tensor], Tensor],
    *,
    scale: int,
    bytes_per_pixel: int,
    device: torch.device | str,
    label: str,
    finish: Callable[[Tensor], Tensor] = lambda pixels: pixels,
    tile: int = 128,
    overlap: int = 32,
) -> Tensor:
    """Decode ``latents`` one item at a time (VAE activations grow with the
    batch, throughput does not), each in one pass when it fits and otherwise
    tiled. Pixels map from ``[-1, 1]`` to ``[0, 1]``; ``finish`` then runs on
    the decoding device (degrid, layout) before each item moves to the CPU."""
    images = []
    for item in latents.split(1):
        pixels = decode_within_memory(
            item,
            untiled=decode,
            tiled=lambda latent: decode_tiled(decode, latent, scale=scale, tile=tile, overlap=overlap),
            bytes_needed=item.shape[-2] * item.shape[-1] * scale * scale * bytes_per_pixel,
            device=device,
            label=label,
        )
        images.append(finish(((pixels.float() + 1.0) / 2.0).clamp(0.0, 1.0)).cpu())
    return torch.cat(images)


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


# --- Wan2.1 latent format --------------------------------------------------------------

LATENTS_MEAN = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
]
LATENTS_STD = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
]


def _stats(latent: Tensor) -> tuple[Tensor, Tensor]:
    shape = (1, len(LATENTS_MEAN)) + (1,) * (latent.ndim - 2)
    mean = torch.tensor(LATENTS_MEAN, device=latent.device, dtype=latent.dtype).view(shape)
    std = torch.tensor(LATENTS_STD, device=latent.device, dtype=latent.dtype).view(shape)
    return mean, std


def process_latent_in(latent: Tensor, scale_factor: float = 1.0) -> Tensor:
    mean, std = _stats(latent)
    return (latent - mean) * scale_factor / std


def process_latent_out(latent: Tensor, scale_factor: float = 1.0) -> Tensor:
    mean, std = _stats(latent)
    return latent * std / scale_factor + mean
