"""VAE decoding shared by every backend: one item at a time, in one pass
when it fits the device and otherwise in overlapping tiles."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Callable, Iterator

import torch
from torch import Tensor

logger = logging.getLogger(__name__)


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
