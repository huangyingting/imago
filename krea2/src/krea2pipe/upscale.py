"""Spandrel-backed tiled image upscaling."""

from __future__ import annotations

import logging

import torch
from torch import Tensor
from tqdm.auto import tqdm

from .image_ops import count_upscale_tiles, tiled_upscale

logger = logging.getLogger(__name__)

DEFAULT_TILE = 1024


@torch.no_grad()
def upscale_with_model(
    upscale_model,
    image: Tensor,
    tile: int = DEFAULT_TILE,
    overlap: int = 32,
    device: str = "cuda",
) -> Tensor:
    """BHWC [0,1] -> BHWC [0,1] upscaled by ``upscale_model.scale``."""
    upscale_model.to(device)
    in_img = image.movedim(-1, -3).to(device)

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
                            pbar=bar.update, output_device="cpu")
            bar.close()
            oom = False
        except torch.cuda.OutOfMemoryError:
            if bar is not None:
                bar.close()
            tile //= 2
            logger.warning("upscale model OOM, retrying with tile=%d", tile)
            torch.cuda.empty_cache()
            if tile < 128:
                raise
    return torch.clamp(s.movedim(-3, -1), min=0, max=1.0)
