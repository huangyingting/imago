"""Spandrel-backed tiled image upscaling."""

from __future__ import annotations

import logging

import torch
from torch import Tensor
from tqdm.auto import tqdm

from .gpu_memory import available_cuda_bytes, retry_on_oom, stitch_device
from .image_ops import count_upscale_tiles, resize_lanczos_bchw, tiled_upscale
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


def _model_dtype(upscale_model) -> torch.dtype:
    inner = getattr(upscale_model, "model", None)
    if inner is not None:
        try:
            return next(inner.parameters()).dtype
        except (AttributeError, StopIteration):
            pass
    return torch.float32


def _transformer_tile_batch(architecture: str, device: str) -> int:
    if torch.device(device).type != "cuda":
        return 1
    available = available_cuda_bytes(device) or 0
    reserve = 6 * _GIB
    per_tile = int(4.5 * _GIB) if architecture == "ATD" else int(4.0 * _GIB)
    if available <= reserve + per_tile:
        return 1
    return max(1, min(_TRANSFORMER_MAX_BATCH, (available - reserve) // per_tile))


def _output_bytes(image: Tensor, scale: float) -> int:
    """The upscaled float32 image and its tile-weight plane."""
    height, width = (round(size * scale) for size in image.shape[1:3])
    return height * width * (image.shape[0] * image.shape[3] + 1) * 4


def apply_tiled_model(
    model,
    samples: Tensor,
    *,
    tile: int,
    overlap: int,
    output_device: torch.device,
    uniform_tiles: bool = False,
    tile_batch: int = 1,
    label: str,
    progress: bool = False,
) -> Tensor:
    """Run an image model (an upscaler or a 1x restorer) over BCHW
    ``samples`` in feathered tiles, stitched on ``output_device``.

    After a CUDA out-of-memory error it steps down: fewer tiles per batch,
    then stitching on the CPU, then half-size tiles, down to 128 px.
    """
    input_dtype = _model_dtype(model)

    def run(tile_input: Tensor) -> Tensor:
        return model(tile_input.to(dtype=input_dtype).contiguous(memory_format=torch.channels_last)).float()

    def attempt(settings: tuple[int, int, torch.device, int]) -> Tensor:
        tile, overlap, output_device, tile_batch = settings
        bar = tqdm(
            total=samples.shape[0] * count_upscale_tiles(
                samples.shape[3], samples.shape[2], tile, tile, overlap, uniform_tiles=uniform_tiles,
            ),
            desc=label, leave=False,
        ) if progress else None
        try:
            return tiled_upscale(
                samples, run, tile_x=tile, tile_y=tile, overlap=overlap,
                upscale_amount=model.scale, output_device=output_device,
                pbar=bar.update if bar is not None else None,
                uniform_tiles=uniform_tiles, tile_batch=tile_batch,
            )
        finally:
            if bar is not None:
                bar.close()

    def step_down(settings: tuple[int, int, torch.device, int]) -> tuple[int, int, torch.device, int] | None:
        tile, overlap, output_device, tile_batch = settings
        if tile_batch > 1:
            tile_batch = max(1, tile_batch // 2)
            logger.warning("%s ran out of memory; retrying with %d tiles per batch", label, tile_batch)
        elif output_device.type != "cpu":
            output_device = torch.device("cpu")
            logger.warning("%s stitching ran out of GPU memory; retrying on the CPU", label)
        elif tile // 2 >= 128:
            tile //= 2
            overlap = min(overlap, tile - 1)
            logger.warning("%s ran out of memory; retrying with %d px tiles", label, tile)
        else:
            return None
        return tile, overlap, output_device, tile_batch

    return retry_on_oom(attempt, (tile, overlap, output_device, tile_batch), step_down)


@torch.inference_mode()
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
    is_transformer = architecture in _TRANSFORMER_UPSCALE_ARCHITECTURES
    if is_transformer:
        cap = _ATD_MAX_TILE if architecture == "ATD" else _TRANSFORMER_MAX_TILE
        tile = min(tile, cap)
    upscale_model.to(device)
    in_img = image.movedim(-1, -3).to(device)
    output_device = stitch_device(device, _output_bytes(image, upscale_model.scale))
    uniform_tiles = (
        torch.device(device).type == "cuda"
        and max(in_img.shape[2], in_img.shape[3]) >= 512
    )
    tile_batch = (
        _transformer_tile_batch(architecture, device)
        if is_transformer and uniform_tiles and in_img.shape[0] == 1
        else 1
    )

    s = apply_tiled_model(
        upscale_model, in_img, tile=tile, overlap=overlap, output_device=output_device,
        uniform_tiles=uniform_tiles, tile_batch=tile_batch, label="upscale", progress=True,
    )
    s.clamp_(min=0, max=1.0)
    if output_size is not None:
        target_w, target_h = output_size
        if s.shape[-1] != target_w or s.shape[-2] != target_h:
            resized = resize_lanczos_bchw(s, target_w, target_h)
            del s
            s = resized
    return s.movedim(-3, -1)
