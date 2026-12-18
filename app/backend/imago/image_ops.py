"""BHWC image tensor conversion, resizing, and tiled-scaling helpers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch import Tensor


# --- conversions -------------------------------------------------------------------

def pil_to_tensor(img: Image.Image) -> Tensor:
    """PIL RGB -> (1, H, W, C) float32 in [0, 1]."""
    arr = np.array(img.convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def tensor_to_pil(image: Tensor, index: int = 0) -> Image.Image:
    """(B, H, W, C) float32 in [0, 1] -> PIL RGB."""
    arr = 255.0 * image[index].detach().cpu().float().numpy()
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


# --- resizing ----------------------------------------------------------------------

def resize_lanczos_bchw(
    samples: Tensor,
    width: int,
    height: int,
) -> Tensor:
    """PIL-based Lanczos resize operating on BCHW tensors."""
    def resize_one(image: Tensor) -> Tensor:
        array = np.clip(
            255.0 * image.movedim(0, -1).cpu().float().numpy(),
            0,
            255,
        ).astype(np.uint8)
        resized = Image.fromarray(array).resize(
            (width, height),
            resample=Image.Resampling.LANCZOS,
        )
        return torch.from_numpy(
            np.array(resized).astype(np.float32) / 255.0
        ).movedim(-1, 0)

    if len(samples) == 1:
        images = [resize_one(samples[0])]
    else:
        with ThreadPoolExecutor(max_workers=min(len(samples), 4)) as pool:
            images = list(pool.map(resize_one, samples))
    result = torch.stack(images)
    return result.to(samples.device, samples.dtype)


def resize_bchw(
    samples: Tensor,
    width: int,
    height: int,
    method: str,
    crop: str,
) -> Tensor:
    """Resize a 4D BCHW tensor with optional center cropping."""
    if crop == "center":
        old_width = samples.shape[-1]
        old_height = samples.shape[-2]
        old_aspect = old_width / old_height
        new_aspect = width / height
        x = y = 0
        if old_aspect > new_aspect:
            x = round((old_width - old_width * (new_aspect / old_aspect)) / 2)
        elif old_aspect < new_aspect:
            y = round((old_height - old_height * (old_aspect / new_aspect)) / 2)
        s = samples.narrow(-2, y, old_height - y * 2).narrow(-1, x, old_width - x * 2)
    else:
        s = samples

    if method == "lanczos":
        return resize_lanczos_bchw(s, width, height)
    return torch.nn.functional.interpolate(
        s,
        size=(height, width),
        mode=method,
    )


def resize_bhwc(
    image: Tensor,
    method: str,
    width: int,
    height: int,
    crop: str = "disabled",
) -> Tensor:
    """Resize a BHWC image batch, preserving aspect when one dimension is zero."""
    if width == 0 and height == 0:
        return image
    samples = image.movedim(-1, 1)
    if width == 0:
        width = max(1, round(samples.shape[3] * height / samples.shape[2]))
    elif height == 0:
        height = max(1, round(samples.shape[2] * width / samples.shape[3]))
    return resize_bchw(samples, width, height, method, crop).movedim(1, -1)


def image_dimensions(image: Tensor) -> tuple[int, int, int]:
    """Return ``(width, height, batch_size)`` for a BHWC image tensor."""
    return int(image.shape[2]), int(image.shape[1]), int(image.shape[0])


# --- tiled upscale-model inference --------------------------------------------------

def _tile_starts(length: int, tile: int, overlap: int) -> range:
    if length < 1 or tile < 1 or not 0 <= overlap < tile:
        raise ValueError("tile dimensions must be positive and overlap smaller than the tile")
    return range(0, max(1, length - overlap), tile - overlap)


@torch.no_grad()
def tiled_upscale(
    samples: Tensor,
    function: Callable[[Tensor], Tensor],
    tile_x: int = 64,
    tile_y: int = 64,
    overlap: int = 8,
    upscale_amount: float = 4,
    out_channels: int = 3,
    output_device: str | torch.device = "cpu",
    pbar=None,
) -> Tensor:
    """Scale tiled images while batching corresponding tiles across images."""
    out = torch.zeros(
        (samples.shape[0], out_channels)
        + tuple(round(a * upscale_amount) for a in samples.shape[2:]),
        device=output_device,
    )
    out_div = torch.zeros(
        (1, 1, out.shape[2], out.shape[3]),
        device=output_device,
        dtype=out.dtype,
    )
    mask_cache: dict[tuple[int, int, torch.dtype, torch.device], Tensor] = {}
    feather = round(overlap * upscale_amount)

    for y in _tile_starts(samples.shape[2], tile_y, overlap):
        for x in _tile_starts(samples.shape[3], tile_x, overlap):
            s_in = samples[:, :, y : y + tile_y, x : x + tile_x]

            ps = function(s_in).to(output_device)
            mask_key = (ps.shape[2], ps.shape[3], ps.dtype, ps.device)
            mask = mask_cache.get(mask_key)
            if mask is None:
                mask = torch.ones(
                    (1, 1, ps.shape[2], ps.shape[3]),
                    device=ps.device,
                    dtype=ps.dtype,
                )
                for t in range(feather):
                    factor = (1.0 / feather) * (t + 1)
                    mask[:, :, t : 1 + t, :] *= factor
                    mask[:, :, mask.shape[2] - 1 - t : mask.shape[2] - t, :] *= factor
                    mask[:, :, :, t : 1 + t] *= factor
                    mask[:, :, :, mask.shape[3] - 1 - t : mask.shape[3] - t] *= factor
                mask_cache[mask_key] = mask

            o_y = round(y * upscale_amount)
            o_x = round(x * upscale_amount)
            out[:, :, o_y : o_y + ps.shape[2], o_x : o_x + ps.shape[3]] += ps * mask
            out_div[:, :, o_y : o_y + ps.shape[2], o_x : o_x + ps.shape[3]] += mask
            if pbar is not None:
                for _ in range(samples.shape[0]):
                    pbar()
    return out.div_(out_div)


def count_upscale_tiles(
    width: int,
    height: int,
    tile_x: int,
    tile_y: int,
    overlap: int,
) -> int:
    rows = len(_tile_starts(height, tile_y, overlap))
    cols = len(_tile_starts(width, tile_x, overlap))
    return rows * cols
