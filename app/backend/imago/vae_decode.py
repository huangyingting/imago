"""VAE decoding shared by every backend: one item at a time, in one pass
when it fits the device and otherwise in overlapping tiles."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Callable, Iterator

import torch
from torch import Tensor

from . import tiling
from .gpu_memory import available_cuda_bytes, retry_on_oom

logger = logging.getLogger(__name__)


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
    fade; ``tile``/``overlap`` are in latent pixels. The blend stays float32:
    rounding it back to a bf16 VAE's dtype would add an error in every overlap.
    """
    height, width = z.shape[-2:]
    ramp = overlap * scale
    stitcher: tiling.Stitcher | None = None
    for top in tiling.flush_starts(height, tile, overlap):
        for left in tiling.flush_starts(width, tile, overlap):
            tile_h, tile_w = min(tile, height), min(tile, width)
            pixels = decode(z[..., top : top + tile_h, left : left + tile_w])
            if stitcher is None:
                stitcher = tiling.Stitcher(
                    (*pixels.shape[:-2], height * scale, width * scale),
                    (height * scale, width * scale),
                    pixels.device,
                )
                rising = (torch.arange(ramp, device=pixels.device) + 0.5) / ramp
                falling = rising.flip(0)
            mask = (
                tiling.axis_weights(
                    tile_h * scale, rising, falling, start=top > 0, end=top + tile_h < height,
                )[:, None]
                * tiling.axis_weights(
                    tile_w * scale, rising, falling, start=left > 0, end=left + tile_w < width,
                )[None, :]
            )
            rows = slice(top * scale, (top + tile_h) * scale)
            cols = slice(left * scale, (left + tile_w) * scale)
            stitcher.add((Ellipsis, rows, cols), pixels.float(), mask)
    return stitcher.result()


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
    free = available_cuda_bytes(device)
    if free is not None and bytes_needed > free:
        logger.info(
            "%s VAE decode at %dx%d latent exceeds free memory; decoding tiled",
            label, z.shape[-1], z.shape[-2],
        )
        return tiled(z)

    def step_down(is_tiled: bool) -> bool | None:
        if is_tiled:
            return None
        logger.warning(
            "%s VAE decode ran out of memory at %dx%d latent; retrying tiled",
            label, z.shape[-1], z.shape[-2],
        )
        return True

    return retry_on_oom(lambda is_tiled: (tiled if is_tiled else untiled)(z), False, step_down)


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
