"""Spandrel-backed tiled image upscaling."""

from __future__ import annotations

import logging

import torch
from torch import Tensor
from tqdm.auto import tqdm

from .image_ops import count_upscale_tiles, resize_lanczos_bchw, tiled_upscale
from .models.vae import DEFAULT_UPSCALE_NYQUIST_DEGRID_LIMIT, suppress_vae_nyquist_grid
from .resolution import longest_side_dimensions

logger = logging.getLogger(__name__)

DEFAULT_TILE = 1056
_TRANSFORMER_UPSCALE_ARCHITECTURES = frozenset({
    "DAT",
    "ATD",
    "DRCT",
    "HAT",
    "SwinIR",
    "Swin2SR",
})
_TRANSFORMER_MAX_TILE = 544
_ATD_MAX_TILE = 416
_TRANSFORMER_MAX_BATCH = 8
_GIB = 1024 ** 3


def upscale_to_resolution(
    model,
    image: Tensor,
    resolution: int,
    *,
    device: str = "cuda",
    degrid: bool = True,
) -> Tensor:
    width, height = longest_side_dimensions(
        image.shape[2], image.shape[1], resolution
    )
    return upscale_with_model(
        model,
        image,
        device=device,
        output_size=(width, height),
        **({} if degrid else {"degrid": False}),
    )


def _model_dtype(upscale_model) -> torch.dtype:
    inner = getattr(upscale_model, "model", None)
    if inner is not None:
        try:
            return next(inner.parameters()).dtype
        except (AttributeError, StopIteration):
            pass
    return torch.float32


def _available_cuda_bytes(device: str) -> int:
    free, _total = torch.cuda.mem_get_info(device)
    reusable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return free + reusable


def _transformer_tile_batch(architecture: str, device: str) -> int:
    if torch.device(device).type != "cuda":
        return 1
    available = _available_cuda_bytes(device)
    reserve = 6 * _GIB
    per_tile = int(4.5 * _GIB) if architecture == "ATD" else int(4.0 * _GIB)
    if available <= reserve + per_tile:
        return 1
    return max(1, min(_TRANSFORMER_MAX_BATCH, (available - reserve) // per_tile))


def _stitch_device(image: Tensor, scale: float, device: str) -> str:
    if torch.device(device).type != "cuda":
        return "cpu"
    height, width = (round(size * scale) for size in image.shape[1:3])
    required = height * width * (image.shape[0] * image.shape[3] + 1) * 4
    return device if _available_cuda_bytes(device) >= 2 * required + 512 * 1024**2 else "cpu"


@torch.inference_mode()
def upscale_with_model(
    upscale_model,
    image: Tensor,
    tile: int = DEFAULT_TILE,
    overlap: int = 32,
    device: str = "cuda",
    output_size: tuple[int, int] | None = None,
    *,
    degrid: bool = True,
) -> Tensor:
    """BHWC [0,1] -> BHWC [0,1] upscaled by ``upscale_model.scale``."""
    architecture = getattr(getattr(upscale_model, "architecture", None), "id", None)
    is_transformer = architecture in _TRANSFORMER_UPSCALE_ARCHITECTURES
    if is_transformer:
        cap = _ATD_MAX_TILE if architecture == "ATD" else _TRANSFORMER_MAX_TILE
        tile = min(tile, cap)
    upscale_model.to(device)
    in_img = image.movedim(-1, -3).to(device)
    output_device = _stitch_device(image, upscale_model.scale, device)
    input_dtype = _model_dtype(upscale_model)
    uniform_tiles = (
        torch.device(device).type == "cuda"
        and max(in_img.shape[2], in_img.shape[3]) >= 512
    )
    tile_batch = (
        _transformer_tile_batch(architecture, device)
        if is_transformer and uniform_tiles and in_img.shape[0] == 1
        else 1
    )

    oom = True
    s = None
    while oom:
        bar = None
        try:
            steps = in_img.shape[0] * count_upscale_tiles(
                in_img.shape[3],
                in_img.shape[2],
                tile_x=tile,
                tile_y=tile,
                overlap=overlap,
                uniform_tiles=uniform_tiles,
            )
            bar = tqdm(total=steps, desc="upscale", leave=False)
            s = tiled_upscale(
                in_img,
                lambda a: upscale_model(
                    a.to(dtype=input_dtype).contiguous(memory_format=torch.channels_last)
                ).float(),
                tile_x=tile,
                tile_y=tile,
                overlap=overlap,
                upscale_amount=upscale_model.scale,
                pbar=bar.update,
                output_device=output_device,
                uniform_tiles=uniform_tiles,
                tile_batch=tile_batch,
            )
            bar.close()
            oom = False
        except torch.cuda.OutOfMemoryError:
            if bar is not None:
                bar.close()
            if tile_batch > 1:
                tile_batch = max(1, tile_batch // 2)
                logger.warning("upscale batch OOM, retrying with tile_batch=%d", tile_batch)
            elif output_device != "cpu":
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
    if degrid and float(upscale_model.scale) > 1.0:
        try:
            s = suppress_vae_nyquist_grid(s, limit=DEFAULT_UPSCALE_NYQUIST_DEGRID_LIMIT)
        except torch.cuda.OutOfMemoryError:
            # The notch filter needs several full-size buffers; stitching was
            # sized without them, so finish on the CPU instead of failing.
            s = s.cpu()
            torch.cuda.empty_cache()
            logger.warning("upscale degrid OOM, retrying on CPU")
            s = suppress_vae_nyquist_grid(s, limit=DEFAULT_UPSCALE_NYQUIST_DEGRID_LIMIT)
    return s.movedim(-3, -1).cpu()
