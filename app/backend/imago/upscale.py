"""Spandrel-backed tiled image upscaling."""

from __future__ import annotations

import logging

import torch
from torch import Tensor
from tqdm.auto import tqdm

from .image_ops import count_upscale_tiles, resize_lanczos_bchw, tiled_upscale
from .resolution import longest_side_dimensions

logger = logging.getLogger(__name__)

DEFAULT_TILE = 1024
_TRANSFORMER_UPSCALE_ARCHITECTURES = frozenset({
    "DAT",
    "ATD",
    "DRCT",
    "HAT",
    "SwinIR",
    "Swin2SR",
})
_TRANSFORMER_MAX_TILE = 512


def upscale_to_resolution(
    model, image: Tensor, resolution: int, *, device: str = "cuda"
) -> Tensor:
    width, height = longest_side_dimensions(
        image.shape[2], image.shape[1], resolution
    )
    return upscale_with_model(
        model,
        image,
        device=device,
        output_size=(width, height),
    )


def _stitch_device(image: Tensor, scale: float, device: str) -> str:
    if torch.device(device).type != "cuda":
        return "cpu"
    height, width = (round(size * scale) for size in image.shape[1:3])
    required = height * width * (image.shape[0] * image.shape[3] + 1) * 4
    free, _total = torch.cuda.mem_get_info(device)
    reusable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return device if free + reusable >= 2 * required + 512 * 1024**2 else "cpu"


@torch.no_grad()
def upscale_with_model(
    upscale_model,
    image: Tensor,
    tile: int = DEFAULT_TILE,
    overlap: int = 32,
    device: str = "cuda",
    output_size: tuple[int, int] | None = None,
) -> Tensor:
    """BHWC [0,1] -> BHWC [0,1] upscaled by ``upscale_model.scale``."""
    architecture = getattr(getattr(upscale_model, "architecture", None), "id", None)
    if architecture in _TRANSFORMER_UPSCALE_ARCHITECTURES:
        tile = min(tile, _TRANSFORMER_MAX_TILE)
    upscale_model.to(device)
    in_img = image.movedim(-1, -3).to(device)
    output_device = _stitch_device(image, upscale_model.scale, device)

    oom = True
    s = None
    while oom:
        bar = None
        try:
            steps = in_img.shape[0] * count_upscale_tiles(
                in_img.shape[3], in_img.shape[2], tile_x=tile, tile_y=tile, overlap=overlap)
            bar = tqdm(total=steps, desc="upscale", leave=False)
            s = tiled_upscale(in_img, lambda a: upscale_model(
                                a.float().contiguous(memory_format=torch.channels_last)),
                            tile_x=tile, tile_y=tile,
                            overlap=overlap, upscale_amount=upscale_model.scale,
                            pbar=bar.update, output_device=output_device)
            bar.close()
            oom = False
        except torch.cuda.OutOfMemoryError:
            if bar is not None:
                bar.close()
            if output_device != "cpu":
                output_device = "cpu"
                logger.warning("upscale GPU stitching OOM, retrying with CPU accumulation")
            else:
                tile //= 2
                logger.warning("upscale model OOM, retrying with tile=%d", tile)
            torch.cuda.empty_cache()
            if tile < 128:
                raise
    s.clamp_(min=0, max=1.0)
    if output_size is not None:
        target_w, target_h = output_size
        if s.shape[-1] != target_w or s.shape[-2] != target_h:
            resized = resize_lanczos_bchw(s, target_w, target_h)
            del s
            s = resized
    return s.movedim(-3, -1).cpu()
