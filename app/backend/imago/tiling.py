"""Overlapping tiles shared by every tiled pass: where tiles start along an
axis, how their weights fade over an overlap, and their weighted sum.

Each caller keeps its own start rule and fade curve, so moving one onto
this module does not change its pixels.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


def _check(length: int, tile: int, overlap: int) -> None:
    if length < 1 or tile < 1 or not 0 <= overlap < tile:
        raise ValueError("tile dimensions must be positive and overlap smaller than the tile")


def stride_starts(length: int, tile: int, overlap: int) -> range:
    """Starts every ``tile - overlap`` along ``length``; the last tile may be
    cut short, but never to just the overlap."""
    _check(length, tile, overlap)
    return range(0, max(1, length - overlap), tile - overlap)


def flush_starts(length: int, tile: int, overlap: int) -> list[int]:
    """Starts every ``tile - overlap``, plus one flush with the end when the
    stride leaves a remainder, so every tile is whole."""
    _check(length, tile, overlap)
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, tile - overlap))
    if starts[-1] + tile < length:
        starts.append(length - tile)
    return starts


def even_starts(length: int, tile: int, overlap: int) -> list[int]:
    """The fewest whole tiles overlapping by at least ``overlap``, spread
    evenly over ``length``."""
    _check(length, tile, overlap)
    if length <= tile:
        return [0]
    return spread_starts(length, tile, math.ceil((length - overlap) / (tile - overlap)))


def spread_starts(length: int, tile: int, count: int) -> list[int]:
    """``count`` whole tiles spread evenly from the start to the end."""
    if count < 2:
        return [0]
    return [round(index * (length - tile) / (count - 1)) for index in range(count)]


def axis_weights(
    size: int, rising: Tensor, falling: Tensor, *, start: bool, end: bool,
) -> Tensor:
    """Weights along one axis of a tile: ones, then ``rising`` over its first
    pixels when a neighbour precedes it and ``falling`` over its last when
    one follows (``falling`` overwrites where they meet)."""
    weights = torch.ones(size, dtype=rising.dtype, device=rising.device)
    if start:
        weights[: rising.shape[0]] = rising
    if end:
        weights[size - falling.shape[0]:] = falling
    return weights


class Stitcher:
    """The weighted sum of overlapping tiles and the sum of their weights,
    both in float32. ``weight_shape`` broadcasts against ``shape`` and is
    indexed by the same regions."""

    def __init__(
        self, shape: tuple[int, ...], weight_shape: tuple[int, ...], device: str | torch.device,
    ) -> None:
        self.total = torch.zeros(shape, dtype=torch.float32, device=device)
        self.weights = torch.zeros(weight_shape, dtype=torch.float32, device=device)

    def add(self, region: tuple, tile: Tensor, mask: Tensor) -> None:
        """Add ``tile`` weighted by ``mask`` at ``region``."""
        self.total[region] += tile * mask
        self.weights[region] += mask

    def result(self, *, min_weight: float | None = None) -> Tensor:
        """The blend, in place of the sum; weights below ``min_weight`` are
        raised to it first."""
        weights = self.weights if min_weight is None else self.weights.clamp_min(min_weight)
        return self.total.div_(weights)
