"""The shared tile layout, fades and stitching reproduce each tiled pass's
previous implementation bit for bit (frozen copies below)."""

from __future__ import annotations

import math

import pytest
import torch

from imago import tiling, vae_decode
from imago.backends import refine_tiling
from imago.backends.base import RefineTiling


# --- the previous implementations ---------------------------------------------------

def _old_upscale_starts(length, tile, overlap):
    return list(range(0, max(1, length - overlap), tile - overlap))


def _old_uniform_starts(length, tile, overlap):
    if length <= tile:
        return [0]
    count = math.ceil((length - overlap) / (tile - overlap))
    return [round(i * (length - tile) / (count - 1)) for i in range(count)]


def _old_decode_starts(size, tile, overlap):
    if size <= tile:
        return [0]
    starts = list(range(0, size - tile + 1, tile - overlap))
    if starts[-1] + tile < size:
        starts.append(size - tile)
    return starts


def _old_seedvr2_starts(length, tile, overlap):
    starts = []
    for start in range(0, length, max(1, tile - overlap)):
        if start > 0 and min(start + tile, length) - start <= overlap:
            continue
        starts.append(start)
    return starts


def _old_blend_ramp(length, ramp, start, end):
    weights = torch.ones(length)
    rising = (torch.arange(ramp) + 0.5) / ramp
    if start:
        weights[:ramp] = rising
    if end:
        weights[-ramp:] = rising.flip(0)
    return weights


def _old_decode_tiled(decode, z, *, scale, tile, overlap):
    height, width = z.shape[-2:]
    ramp = overlap * scale
    output = weights = None
    for top in _old_decode_starts(height, tile, overlap):
        for left in _old_decode_starts(width, tile, overlap):
            tile_h, tile_w = min(tile, height), min(tile, width)
            pixels = decode(z[..., top : top + tile_h, left : left + tile_w])
            if output is None:
                output = torch.zeros((*pixels.shape[:-2], height * scale, width * scale))
                weights = torch.zeros(height * scale, width * scale)
            mask = (
                _old_blend_ramp(tile_h * scale, ramp, top > 0, top + tile_h < height)[:, None]
                * _old_blend_ramp(tile_w * scale, ramp, left > 0, left + tile_w < width)[None, :]
            )
            rows = slice(top * scale, (top + tile_h) * scale)
            cols = slice(left * scale, (left + tile_w) * scale)
            output[..., rows, cols] += pixels.float() * mask
            weights[rows, cols] += mask
    return (output / weights).to(pixels.dtype)


def _old_refine_axis_weights(feather, size, start, full, overlap, ramp_limit):
    weights = torch.ones(size, dtype=torch.float32)
    rising, falling = start > 0, start + size < full
    if feather == "cosine":
        ramp = min(overlap, ramp_limit)
        if ramp > 0:
            curve = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, math.pi, ramp + 2)[1:-1]))
            if rising:
                weights[:ramp] *= curve
            if falling:
                weights[-ramp:] *= curve.flip(0)
    elif feather == "linear":
        ramp = min(overlap, size)
        if overlap > 0 and rising:
            weights[:ramp] = torch.linspace(0.0, 1.0, ramp + 2)[1:-1]
        if overlap > 0 and falling:
            weights[-ramp:] = torch.linspace(1.0, 0.0, ramp + 2)[1:-1]
    else:
        curve = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, math.pi, overlap)))
        if rising:
            weights[:overlap] = curve
        if falling:
            weights[-overlap:] = curve.flip(0)
    return weights


# --- comparisons ---------------------------------------------------------------------

@pytest.mark.parametrize("length", [1, 31, 64, 65, 100, 512, 1000, 1023, 4096])
@pytest.mark.parametrize("tile,overlap", [(64, 8), (64, 0), (128, 32), (512, 32), (136, 8)])
def test_tile_starts_match_each_previous_rule(length, tile, overlap):
    assert list(tiling.stride_starts(length, tile, overlap)) == _old_upscale_starts(length, tile, overlap)
    assert list(tiling.stride_starts(length, tile, overlap)) == _old_seedvr2_starts(length, tile, overlap)
    assert tiling.even_starts(length, tile, overlap) == _old_uniform_starts(length, tile, overlap)
    assert tiling.flush_starts(length, tile, overlap) == _old_decode_starts(length, tile, overlap)


@pytest.mark.parametrize("feather", ["cosine", "linear", "cosine-full"])
@pytest.mark.parametrize("size,start,full,overlap,limit", [
    (256, 0, 700, 64, 128), (256, 222, 700, 64, 128), (256, 444, 700, 64, 128),
    (512, 100, 1000, 256, 256), (300, 0, 300, 32, 150), (96, 50, 400, 96, 48),
])
def test_refine_axis_weights_match_the_previous_curves(feather, size, start, full, overlap, limit):
    expected = _old_refine_axis_weights(feather, size, start, full, overlap, limit)
    actual = refine_tiling._axis_weights(
        RefineTiling(feather=feather), size, start, full, overlap, limit,
    )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("height,width,tile,overlap", [
    (40, 33, 128, 32), (200, 97, 64, 16), (300, 260, 128, 32),
])
def test_decode_tiled_matches_the_previous_stitch_in_float32(dtype, height, width, tile, overlap):
    def decode(z):
        pixels = torch.nn.functional.interpolate(z.flatten(1, 2), scale_factor=8, mode="bilinear")
        return torch.tanh(pixels[:, :3] * 0.7 + pixels[:, 3:6] ** 2).unsqueeze(2).to(dtype)

    z = torch.randn(1, 8, 1, height, width, generator=torch.Generator().manual_seed(height))
    expected = _old_decode_tiled(decode, z, scale=8, tile=tile, overlap=overlap)
    actual = vae_decode.decode_tiled(decode, z, scale=8, tile=tile, overlap=overlap)
    # The same blend, now kept in float32 instead of rounded to the VAE dtype.
    assert actual.dtype == torch.float32
    assert torch.equal(actual.to(dtype), expected)
