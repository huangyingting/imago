"""Spatially tiled VAE encode / decode for the SeedVR2 causal video VAE.

The official SeedVR repository runs the VAE on the whole frame. Spatial tiling
with a 1024 px tile and 128 px overlap keeps the 4096x4096 stage fast and within
a practical VRAM budget.

Tiles are blended with a separable raised-cosine ramp over the overlap region.
Fades are only applied on *interior* tile edges so the outer image border keeps
full weight.  Tile size / overlap are expressed in **pixel** space and are
converted to latent space for the encoder (whose input is pixels but whose
output is latents) and used directly in latent space for the decoder.
"""

from __future__ import annotations

import logging
import math
from typing import Tuple

import torch

from imago.tiling import Stitcher, axis_weights, stride_starts

logger = logging.getLogger(__name__)

__all__ = ["tiled_encode", "tiled_decode"]


def _ramp(steps: int, device) -> torch.Tensor:
    t = torch.linspace(0, 1, steps=steps, device=device, dtype=torch.float32)
    return 0.5 - 0.5 * torch.cos(t * math.pi)


def _edge_weights(length: int, overlap: int, fade_start: bool, fade_end: bool,
                  ramp: torch.Tensor | None, device) -> torch.Tensor:
    """Float32 weights along one tile axis, faded over interior overlaps."""
    ov = max(0, min(overlap, length - 1))
    if ov > 0 and ramp is not None:
        return axis_weights(length, ramp[:ov], 1 - ramp[:ov], start=fade_start, end=fade_end)
    return torch.ones((length,), device=device)


def _cached_edge_weights(cache, length, overlap, fade_start, fade_end, ramp, device):
    key = (length, overlap, fade_start, fade_end, device)
    if key not in cache:
        cache[key] = _edge_weights(length, overlap, fade_start, fade_end, ramp, device)
    return cache[key]


def tiled_encode(vae, x: torch.Tensor, tile_size: Tuple[int, int] = (512, 512),
                 tile_overlap: Tuple[int, int] = (64, 64),
                 tile_batch_size: int = 1) -> torch.Tensor:
    """Encode ``x`` (B, C, F, H, W pixels) tile by tile, blending in latent space."""
    if x.ndim != 5:
        x = x.unsqueeze(2)

    batch_in, _, _, height, width = x.shape
    tile_h, tile_w = tile_size
    if height <= tile_h and width <= tile_w:
        return vae.slicing_encode(x)

    scale = vae.spatial_downsample_factor
    overlap_h, overlap_w = tile_overlap

    lat_tile_h = max(1, tile_h // scale)
    lat_tile_w = max(1, tile_w // scale)
    lat_ov_h = max(0, min(overlap_h // scale, lat_tile_h - 1))
    lat_ov_w = max(0, min(overlap_w // scale, lat_tile_w - 1))

    lat_h_total = (height + scale - 1) // scale
    lat_w_total = (width + scale - 1) // scale
    effective_batch = max(1, int(tile_batch_size)) if batch_in == 1 else 1

    logger.info("tiled VAE encode %dx%d (tile=%s overlap=%s batch=%d)", height, width,
                tile_size, tile_overlap, effective_batch)

    ramp_h = _ramp(lat_ov_h, x.device) if lat_ov_h > 0 else None
    ramp_w = _ramp(lat_ov_w, x.device) if lat_ov_w > 0 else None

    coords: list[tuple[int, int, int, int, int, int, int, int]] = []
    for y_lat in stride_starts(lat_h_total, lat_tile_h, lat_ov_h):
        y_lat_end = min(y_lat + lat_tile_h, lat_h_total)
        for x_lat in stride_starts(lat_w_total, lat_tile_w, lat_ov_w):
            x_lat_end = min(x_lat + lat_tile_w, lat_w_total)
            y0, x0 = y_lat * scale, x_lat * scale
            y1 = min(y_lat_end * scale, height)
            x1 = min(x_lat_end * scale, width)
            coords.append((y_lat, y_lat_end, x_lat, x_lat_end, y0, y1, x0, x1))

    # The overlaps are blended in float32: summing bf16 tiles rounds every
    # seam to bf16 (up to a full 8-bit level) before the division.
    stitcher: Stitcher | None = None
    out_dtype = x.dtype
    weight_cache = {}

    def _accumulate(tile: torch.Tensor, y_lat: int, y_lat_end: int, x_lat: int, x_lat_end: int) -> None:
        nonlocal stitcher, out_dtype
        if stitcher is None:
            b_out, c_out, f_lat = tile.shape[:3]
            stitcher = Stitcher(
                (b_out, c_out, f_lat, lat_h_total, lat_w_total),
                (1, 1, 1, lat_h_total, lat_w_total),
                tile.device,
            )
            out_dtype = tile.dtype

        eff_h = min(y_lat_end - y_lat, tile.shape[3], lat_h_total - y_lat)
        eff_w = min(x_lat_end - x_lat, tile.shape[4], lat_w_total - x_lat)
        w_h = _cached_edge_weights(
            weight_cache, eff_h, lat_ov_h, y_lat > 0, y_lat_end < lat_h_total, ramp_h, tile.device,
        )
        w_w = _cached_edge_weights(
            weight_cache, eff_w, lat_ov_w, x_lat > 0, x_lat_end < lat_w_total, ramp_w, tile.device,
        )
        stitcher.add(
            (Ellipsis, slice(y_lat, y_lat + eff_h), slice(x_lat, x_lat + eff_w)),
            tile[..., :eff_h, :eff_w], w_h[:, None] * w_w[None, :],
        )

    if effective_batch == 1:
        for y_lat, y_lat_end, x_lat, x_lat_end, y0, y1, x0, x1 in coords:
            tile = vae.slicing_encode(x[:, :, :, y0:y1, x0:x1])
            _accumulate(tile, y_lat, y_lat_end, x_lat, x_lat_end)
    else:
        shape_groups: dict[tuple[int, int], list[tuple[int, int, int, int, int, int, int, int]]] = {}
        for item in coords:
            shape_groups.setdefault((item[5] - item[4], item[7] - item[6]), []).append(item)
        for group in shape_groups.values():
            for start in range(0, len(group), effective_batch):
                batch_items = group[start:start + effective_batch]
                if len(batch_items) == 1:
                    y_lat, y_lat_end, x_lat, x_lat_end, y0, y1, x0, x1 = batch_items[0]
                    tile = vae.slicing_encode(x[:, :, :, y0:y1, x0:x1])
                    _accumulate(tile, y_lat, y_lat_end, x_lat, x_lat_end)
                else:
                    stacked = torch.cat(
                        [x[:, :, :, y0:y1, x0:x1] for _, _, _, _, y0, y1, x0, x1 in batch_items],
                        dim=0,
                    )
                    encoded = vae.slicing_encode(stacked)
                    for idx, (y_lat, y_lat_end, x_lat, x_lat_end, *_rest) in enumerate(batch_items):
                        _accumulate(encoded[idx:idx + 1], y_lat, y_lat_end, x_lat, x_lat_end)

    result = stitcher.result(min_weight=1e-6).to(out_dtype)
    if x.shape[2] == 1:
        result = result.squeeze(2)
    return result


def tiled_decode(vae, z: torch.Tensor, tile_size: Tuple[int, int] = (512, 512),
                 tile_overlap: Tuple[int, int] = (64, 64),
                 tile_batch_size: int = 1) -> torch.Tensor:
    """Decode ``z`` (B, C, F, H, W latents) tile by tile, blending in pixel space."""
    if z.ndim != 5:
        z = z.unsqueeze(2)

    batch_in, _, _, height, width = z.shape
    scale = vae.spatial_downsample_factor
    tile_h, tile_w = tile_size
    overlap_h, overlap_w = tile_overlap

    lat_tile_h = max(1, tile_h // scale)
    lat_tile_w = max(1, tile_w // scale)
    if height <= lat_tile_h and width <= lat_tile_w:
        return vae.slicing_decode(z)

    lat_ov_h = max(0, min(overlap_h // scale, lat_tile_h - 1))
    lat_ov_w = max(0, min(overlap_w // scale, lat_tile_w - 1))
    eff_ov_h = lat_ov_h * scale
    eff_ov_w = lat_ov_w * scale
    effective_batch = max(1, int(tile_batch_size)) if batch_in == 1 else 1

    logger.info("tiled VAE decode %dx%d latent (tile=%s overlap=%s batch=%d)", height, width,
                tile_size, tile_overlap, effective_batch)

    ramp_h = _ramp(eff_ov_h, z.device) if eff_ov_h > 0 else None
    ramp_w = _ramp(eff_ov_w, z.device) if eff_ov_w > 0 else None

    coords: list[tuple[int, int, int, int]] = []
    for y_lat in stride_starts(height, lat_tile_h, lat_ov_h):
        y_lat_end = min(y_lat + lat_tile_h, height)
        for x_lat in stride_starts(width, lat_tile_w, lat_ov_w):
            x_lat_end = min(x_lat + lat_tile_w, width)
            coords.append((y_lat, y_lat_end, x_lat, x_lat_end))

    # Blended in float32, as in tiled_encode.
    stitcher: Stitcher | None = None
    out_dtype = z.dtype
    weight_cache = {}

    def _accumulate(tile: torch.Tensor, y_lat: int, y_lat_end: int, x_lat: int, x_lat_end: int) -> None:
        nonlocal stitcher, out_dtype
        if stitcher is None:
            b_out, c_out, f_out = tile.shape[:3]
            stitcher = Stitcher(
                (b_out, c_out, f_out, height * scale, width * scale),
                (1, 1, 1, height * scale, width * scale),
                tile.device,
            )
            out_dtype = tile.dtype

        y0, y1 = y_lat * scale, y_lat_end * scale
        x0, x1 = x_lat * scale, x_lat_end * scale
        w_h = _cached_edge_weights(weight_cache, y1 - y0, eff_ov_h, y_lat > 0, y_lat_end < height, ramp_h, tile.device)
        w_w = _cached_edge_weights(weight_cache, x1 - x0, eff_ov_w, x_lat > 0, x_lat_end < width, ramp_w, tile.device)
        stitcher.add((Ellipsis, slice(y0, y1), slice(x0, x1)), tile, w_h[:, None] * w_w[None, :])

    if effective_batch == 1:
        for y_lat, y_lat_end, x_lat, x_lat_end in coords:
            tile = vae.slicing_decode(z[:, :, :, y_lat:y_lat_end, x_lat:x_lat_end])
            _accumulate(tile, y_lat, y_lat_end, x_lat, x_lat_end)
    else:
        shape_groups: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
        for item in coords:
            shape_groups.setdefault((item[1] - item[0], item[3] - item[2]), []).append(item)
        for group in shape_groups.values():
            for start in range(0, len(group), effective_batch):
                batch_items = group[start:start + effective_batch]
                if len(batch_items) == 1:
                    y_lat, y_lat_end, x_lat, x_lat_end = batch_items[0]
                    tile = vae.slicing_decode(z[:, :, :, y_lat:y_lat_end, x_lat:x_lat_end])
                    _accumulate(tile, y_lat, y_lat_end, x_lat, x_lat_end)
                else:
                    stacked = torch.cat(
                        [z[:, :, :, y_lat:y_lat_end, x_lat:x_lat_end] for y_lat, y_lat_end, x_lat, x_lat_end in batch_items],
                        dim=0,
                    )
                    decoded = vae.slicing_decode(stacked)
                    for idx, (y_lat, y_lat_end, x_lat, x_lat_end) in enumerate(batch_items):
                        _accumulate(decoded[idx:idx + 1], y_lat, y_lat_end, x_lat, x_lat_end)

    result = stitcher.result(min_weight=1e-6).to(out_dtype)
    if z.shape[2] == 1:
        result = result.squeeze(2)
    return result
