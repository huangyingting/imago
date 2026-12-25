"""Refining a canvas larger than one diffusion pass, shared by every backend.

A backend supplies the single-pass refine; :func:`refine_tiled` decides
between one pass and overlapping tiles and blends them. How a backend tiles
is declared in its descriptor (:class:`imago.backends.base.RefineTiling`) and
reproduced exactly, so moving a backend onto this module never changes its
images.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

from .base import RedrawRequest, RefineRuntime, RefineSettings, RefineTiling
from ..gpu_memory import stitch_device
from ..resolution import redraw_dimensions
from .. import image_ops, upscale


def _tile_size(tiling: RefineTiling, side: int) -> int:
    m = tiling.multiple
    if tiling.tile_from_half is not None:
        tile = max(64, min(tiling.max_tile, ((side // 2 + tiling.tile_from_half + m - 1) // m) * m))
        return min(tile, (side // m) * m)
    cap = (tiling.max_tile // m) * m
    return min(cap, (side // m) * m) if tiling.align_side else min(side, cap)


def _overlap(tiling: RefineTiling, tile: int) -> int:
    if tiling.overlap_quarter is None:
        return tiling.overlap
    low, high = tiling.overlap_quarter
    return min(high, max(low, (tile // 4 // tiling.multiple) * tiling.multiple))


def _axis_layout(tiling: RefineTiling, full: int) -> tuple[int, int, list[int]]:
    """``(tile, overlap, starts)`` along one side: the fewest tiles that
    cover it with at least the declared overlap, shrunk to the smallest
    ``multiple`` that does and spread evenly, so no tile redraws mostly
    what its neighbour already did."""
    tile = _tile_size(tiling, full)
    overlap = _overlap(tiling, tile)
    if full <= tile:
        return tile, overlap, [0]
    count = math.ceil((full - tile) / max(tiling.min_step, tile - overlap)) + 1
    m = tiling.multiple
    tile = min(tile, -(-(full + (count - 1) * overlap) // (count * m)) * m)
    return tile, overlap, [round(index * (full - tile) / (count - 1)) for index in range(count)]


def _axis_weights(
    tiling: RefineTiling, size: int, start: int, full: int, overlap: int, ramp_limit: int,
) -> Tensor:
    """Blend weights along one axis of a tile: ones, ramped where it overlaps."""
    weights = torch.ones(size, dtype=torch.float32)
    rising, falling = start > 0, start + size < full
    if tiling.feather == "cosine":
        ramp = min(overlap, ramp_limit)
        if ramp > 0:
            curve = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, math.pi, ramp + 2)[1:-1]))
            if rising:
                weights[:ramp] *= curve
            if falling:
                weights[-ramp:] *= curve.flip(0)
    elif tiling.feather == "linear":
        ramp = min(overlap, size)
        if overlap > 0 and rising:
            weights[:ramp] = torch.linspace(0.0, 1.0, ramp + 2)[1:-1]
        if overlap > 0 and falling:
            weights[-ramp:] = torch.linspace(1.0, 0.0, ramp + 2)[1:-1]
    elif tiling.feather == "cosine-full":
        curve = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, math.pi, overlap)))
        if rising:
            weights[:overlap] = curve
        if falling:
            weights[-overlap:] = curve.flip(0)
    else:
        raise ValueError(f"unknown refine feather {tiling.feather!r}")
    return weights


def refine_tiled(
    image: Tensor,
    refine: Callable[[Tensor, int], Tensor],
    tiling: RefineTiling,
    *,
    seed: int,
    device: str | torch.device,
    traversal: str = "linear",
) -> Tensor:
    """Refine BHWC ``image`` with ``refine(frame, seed) -> BHWC``, in one pass
    when it fits and otherwise in feathered overlapping tiles. Returns a CPU
    tensor. The ``disabled`` traversal keeps the image as it is (upscale only)."""
    if traversal == "disabled":
        return image.cpu()
    if tiling.per_image and image.shape[0] > 1:
        return torch.cat([
            refine_tiled(
                image[index : index + 1], refine, tiling,
                seed=(seed + index) % tiling.seed_modulus, device=device, traversal=traversal,
            )
            for index in range(image.shape[0])
        ])
    _, full_h, full_w, _ = image.shape
    if full_h * full_w <= tiling.whole_frame_max_pixels:
        return refine(image, seed).cpu()

    tile_h, overlap_y, ys = _axis_layout(tiling, full_h)
    tile_w, overlap_x, xs = _axis_layout(tiling, full_w)
    tiles = [(yi, xi) for yi in range(len(ys)) for xi in range(len(xs))]
    if tiling.honors_traversal and traversal == "checkerboard":
        tiles = (
            [tile for tile in tiles if sum(tile) % 2 == 0]
            + [tile for tile in tiles if sum(tile) % 2 == 1]
        )
    elif tiling.honors_traversal and traversal != "linear":
        raise ValueError(f"unsupported refine traversal {traversal!r}")
    # The weighted sum and its weights, on the GPU while they fit beside the model.
    target = stitch_device(device, image.shape[0] * full_h * full_w * (image.shape[-1] + 1) * 4)
    ramp_limit = min(tile_h // 2, tile_w // 2)
    accum: Tensor | None = None
    weights = torch.zeros((image.shape[0], full_h, full_w, 1), dtype=torch.float32, device=target)
    for index, (yi, xi) in enumerate(tiles):
        top, left = ys[yi], xs[xi]
        out = refine(
            image[:, top : top + tile_h, left : left + tile_w, :],
            (seed + index) % tiling.seed_modulus,
        ).to(target)
        if accum is None:
            accum = torch.zeros((image.shape[0], full_h, full_w, out.shape[-1]), dtype=torch.float32, device=target)
        mask = (
            _axis_weights(tiling, tile_h, top, full_h, overlap_y, ramp_limit)[:, None]
            * _axis_weights(tiling, tile_w, left, full_w, overlap_x, ramp_limit)[None, :]
        ).unsqueeze(-1).to(target)
        accum[:, top : top + tile_h, left : left + tile_w, :] += out * mask
        weights[:, top : top + tile_h, left : left + tile_w, :] += mask
    return (accum / weights.clamp_min(1e-6)).clamp(0.0, 1.0).cpu()


def scale_for_redraw(request: RedrawRequest, multiple: int, device: str | torch.device) -> Tensor:
    """The redraw canvas: ``request.image`` scaled by ``upscale_by`` to a
    multiple of ``multiple``, through the upscale model when one is set (RGB
    only) and Lanczos otherwise."""

    image = request.image
    _, src_h, src_w, channels = image.shape
    target_w, target_h = redraw_dimensions(src_w, src_h, float(request.params.upscale_by), multiple)
    if (target_w, target_h) == (src_w, src_h):
        return image
    if request.upscale_model is not None and channels == 3:
        return upscale.upscale_with_model(
            request.upscale_model,
            image,
            device=device,
            output_size=(target_w, target_h),
        )
    return image_ops.resize_bhwc(image, "lanczos", target_w, target_h)


def refine_by_sampling(
    runtime: Any,
    frame: Tensor,
    conditioning: Any,
    negative: Any,
    seed: int,
    settings: RefineSettings,
    *,
    sample_latent: Callable[..., Tensor] | None = None,
    **decode_args: Any,
) -> Tensor:
    """One frame's refine on a model that redraws by sampling: encode the
    BHWC ``[0, 1]`` RGB ``frame``, sample it ``settings.denoise`` of the way
    with the render's denoiser (``runtime.sample_latent`` unless another
    ``sample_latent`` takes the same keywords), and decode it as RGB with
    ``decode_args``. The negative reaches the sampler only when the
    guidance uses it."""
    batch, height, width, _ = frame.shape
    latent = (sample_latent or runtime.sample_latent)(
        conditioning,
        seed=seed,
        negative=negative if settings.guidance.uses_negative else None,
        width=width,
        height=height,
        steps=settings.steps,
        guidance=settings.guidance,
        sampler_name=settings.sampler,
        scheduler=settings.scheduler,
        batch_size=batch,
        init_latent=runtime.encode_vae(frame),
        denoise=settings.denoise,
    )
    return runtime.decode_vae(latent, **decode_args)[..., :3]


def redraw(tiling: RefineTiling, runtime: RefineRuntime, request: RedrawRequest) -> Tensor:
    """Redraw ``request.image`` on any model: scale it by ``upscale_by``, then
    refine it as ``tiling`` declares, each frame through ``runtime.refine_frame``."""
    image = scale_for_redraw(request, tiling.multiple, runtime.device)
    if image.ndim == 3:
        image = image.unsqueeze(0)
    settings = RefineSettings.from_request(request)
    if settings.denoise <= 0.0:
        return image.detach().float().cpu()
    # The grad mode renders use: compiled graphs guard on it, so a redraw
    # under inference mode would compile every graph a second time.
    with torch.no_grad():
        return refine_tiled(
            image,
            lambda frame, seed: runtime.refine_frame(frame, request.conditioning, request.negative, seed, settings),
            tiling,
            seed=request.params.seed,
            device=runtime.device,
            traversal=request.params.order,
        )

