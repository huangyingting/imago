"""BHWC image tensor conversion, resizing, and tiled-scaling helpers."""

from __future__ import annotations

import base64
import binascii
import hashlib
from concurrent.futures import ThreadPoolExecutor
import io
import math
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor


# --- conversions -------------------------------------------------------------------

def pil_to_tensor(img: Image.Image, *, keep_alpha: bool = False) -> Tensor:
    """PIL RGB/RGBA -> (1, H, W, C) float32 in [0, 1]."""
    mode = "RGBA" if keep_alpha and (img.mode in ("RGBA", "LA") or "transparency" in img.info) else "RGB"
    arr = np.array(img.convert(mode)).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def to_uint8(values: np.ndarray) -> np.ndarray:
    """``[0, 1]`` floats as the nearest 8-bit levels."""
    return np.clip(np.rint(255.0 * values), 0, 255).astype(np.uint8)


def tensor_to_pil(image: Tensor, index: int = 0) -> Image.Image:
    """(B, H, W, C) float32 in [0, 1] -> PIL RGB or RGBA."""
    arr = to_uint8(image[index].detach().cpu().float().numpy())
    if arr.ndim == 3 and arr.shape[-1] == 4:
        return Image.fromarray(arr, mode="RGBA")
    return Image.fromarray(arr)


# --- resizing ----------------------------------------------------------------------

def png_data_url(image: Image.Image, *, optimize: bool = False) -> str:
    """``image`` as a ``data:image/png;base64,`` URL."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=optimize)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def data_url_bytes(text: str, field: str, error: type[Exception]) -> bytes:
    """The bytes a base64 ``data:`` URL (or bare base64) carries; ``error``
    names ``field`` when it is not valid base64."""
    payload = text.strip()
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]
    try:
        return base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise error(f"{field} is not valid base64 data") from exc


def padding_mode(image: Tensor, radius: int) -> str:
    """Reflect padding when ``image`` is larger than ``radius``, otherwise
    replicate (reflect needs more pixels than it pads)."""
    return "reflect" if image.shape[-2] > radius and image.shape[-1] > radius else "replicate"


def gaussian_blur(image: Tensor, sigma: float, radius: int | None = None) -> Tensor:
    """Separable Gaussian blur of BCHW ``image`` with a ``2 * radius + 1`` tap
    kernel; ``radius`` defaults to ``ceil(3 * sigma)``, at least 1."""
    if radius is None:
        radius = max(1, math.ceil(3 * sigma))
    positions = torch.arange(-radius, radius + 1, dtype=image.dtype, device=image.device)
    kernel = torch.exp(-positions.square() / (2 * sigma * sigma))
    kernel = kernel / kernel.sum()
    channels = image.shape[1]
    horizontal = kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
    vertical = kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
    mode = padding_mode(image, radius)
    blurred = F.conv2d(F.pad(image, (radius, radius, 0, 0), mode=mode), horizontal, groups=channels)
    return F.conv2d(F.pad(blurred, (0, 0, radius, radius), mode=mode), vertical, groups=channels)


def _lanczos_weights(
    in_len: int,
    out_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    scale = in_len / out_len
    support = 3.0 * max(1.0, scale)
    ksize = int(math.ceil(support)) * 2 + 1
    center = (
        torch.arange(out_len, device=device, dtype=torch.float32) + 0.5
    ) * scale - 0.5
    left = torch.floor(center - support).to(torch.long) + 1
    idx = left.unsqueeze(1) + torch.arange(
        ksize, device=device, dtype=torch.long
    ).unsqueeze(0)
    dist = (idx.to(torch.float32) - center.unsqueeze(1)) / max(1.0, scale)
    weights = torch.sinc(dist) * torch.sinc(dist / 3.0)
    valid = (dist.abs() < 3.0) & (idx >= 0) & (idx < in_len)
    weights = torch.where(valid, weights, torch.zeros_like(weights))
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return idx.clamp(0, in_len - 1), weights.to(dtype)


@torch.no_grad()
def _resize_lanczos_tensor(
    samples: Tensor,
    width: int,
    height: int,
) -> Tensor:
    """Separable float32 Lanczos-3 resize on GPU (or tensor) without uint8 loss."""
    batch, channels, in_h, in_w = samples.shape
    if in_h == height and in_w == width:
        return samples
    out = samples.float() if samples.dtype not in (torch.float32, torch.float16, torch.bfloat16) else samples
    if in_w != width:
        idx, wt = _lanczos_weights(in_w, width, out.device, out.dtype)
        resized = torch.empty(
            (batch, channels, in_h, width), device=out.device, dtype=out.dtype
        )
        step = 512
        for y0 in range(0, in_h, step):
            chunk = out[:, :, y0 : y0 + step, :]
            gathered = chunk.index_select(-1, idx.reshape(-1)).view(
                batch, channels, chunk.shape[2], width, idx.shape[1]
            )
            resized[:, :, y0 : y0 + step, :] = (gathered * wt).sum(dim=-1)
        out = resized
    if in_h != height:
        idx, wt = _lanczos_weights(in_h, height, out.device, out.dtype)
        resized = torch.empty(
            (batch, channels, height, width), device=out.device, dtype=out.dtype
        )
        step = 512
        for x0 in range(0, width, step):
            chunk = out[:, :, :, x0 : x0 + step]
            gathered = chunk.index_select(-2, idx.reshape(-1)).view(
                batch, channels, height, idx.shape[1], chunk.shape[3]
            )
            resized[:, :, :, x0 : x0 + step] = (
                gathered * wt.unsqueeze(-1)
            ).sum(dim=-2)
        out = resized
    return out.clamp_(0.0, 1.0).to(samples.dtype)


def resize_lanczos_bchw(
    samples: Tensor,
    width: int,
    height: int,
) -> Tensor:
    """Lanczos-3 resize operating on BCHW tensors (CUDA fast path, PIL on CPU)."""
    if samples.shape[-2] == height and samples.shape[-1] == width:
        return samples
    if samples.is_cuda:
        return _resize_lanczos_tensor(samples, width, height)

    def resize_one(image: Tensor) -> Tensor:
        array = to_uint8(image.movedim(0, -1).cpu().float().numpy())
        # PIL has no (H, W, 1) mode: single-channel planes (alpha) go through "L".
        single = array.shape[-1] == 1
        resized = np.array(Image.fromarray(array[..., 0] if single else array).resize(
            (width, height),
            resample=Image.Resampling.LANCZOS,
        ))
        if single:
            resized = resized[..., None]
        return torch.from_numpy(
            resized.astype(np.float32) / 255.0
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

    if s.shape[-2] == height and s.shape[-1] == width:
        return s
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


def _uniform_tile_starts(length: int, tile: int, overlap: int) -> tuple[int, ...]:
    if length < 1 or tile < 1 or not 0 <= overlap < tile:
        raise ValueError("tile dimensions must be positive and overlap smaller than the tile")
    if length <= tile:
        return (0,)
    count = math.ceil((length - overlap) / (tile - overlap))
    span = length - tile
    return tuple(round(i * span / (count - 1)) for i in range(count))


def _pad_tile_to_size(tile: Tensor, target_h: int, target_w: int) -> Tensor:
    cur_h, cur_w = tile.shape[2], tile.shape[3]
    if cur_h == target_h and cur_w == target_w:
        return tile
    pad_w = target_w - cur_w
    pad_h = target_h - cur_h
    out = tile
    if pad_w > 0:
        mode = "reflect" if pad_w < cur_w else "replicate"
        out = torch.nn.functional.pad(out, (0, pad_w, 0, 0), mode=mode)
    if pad_h > 0:
        mode = "reflect" if pad_h < cur_h else "replicate"
        out = torch.nn.functional.pad(out, (0, 0, 0, pad_h), mode=mode)
    return out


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
    *,
    uniform_tiles: bool = False,
    tile_batch: int = 1,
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

    def _mask_for(h: int, w: int, dtype: torch.dtype, device: torch.device) -> Tensor:
        mask_key = (h, w, dtype, device)
        mask = mask_cache.get(mask_key)
        if mask is None:
            mask = torch.ones((1, 1, h, w), device=device, dtype=dtype)
            edge = min(feather, h, w)
            for t in range(edge):
                factor = (1.0 / feather) * (t + 1)
                mask[:, :, t : 1 + t, :] *= factor
                mask[:, :, h - 1 - t : h - t, :] *= factor
                mask[:, :, :, t : 1 + t] *= factor
                mask[:, :, :, w - 1 - t : w - t] *= factor
            mask_cache[mask_key] = mask
        return mask

    starts_y = (
        _uniform_tile_starts(samples.shape[2], tile_y, overlap)
        if uniform_tiles
        else _tile_starts(samples.shape[2], tile_y, overlap)
    )
    starts_x = (
        _uniform_tile_starts(samples.shape[3], tile_x, overlap)
        if uniform_tiles
        else _tile_starts(samples.shape[3], tile_x, overlap)
    )
    coords = [(y, x) for y in starts_y for x in starts_x]

    if uniform_tiles and tile_batch > 1 and samples.shape[0] == 1:
        for idx in range(0, len(coords), tile_batch):
            group = coords[idx : idx + tile_batch]
            slices = []
            shapes = []
            for y, x in group:
                s_in = samples[:, :, y : y + tile_y, x : x + tile_x]
                shapes.append((s_in.shape[2], s_in.shape[3]))
                slices.append(_pad_tile_to_size(s_in, tile_y, tile_x))
            batch_in = torch.cat(slices, dim=0)
            batch_out = function(batch_in).to(output_device, dtype=out.dtype)
            for i, (y, x) in enumerate(group):
                in_h, in_w = shapes[i]
                out_h = round(in_h * upscale_amount)
                out_w = round(in_w * upscale_amount)
                ps = batch_out[i : i + 1, :, :out_h, :out_w]
                mask = _mask_for(out_h, out_w, ps.dtype, ps.device)
                o_y = round(y * upscale_amount)
                o_x = round(x * upscale_amount)
                out[:, :, o_y : o_y + out_h, o_x : o_x + out_w] += ps * mask
                out_div[:, :, o_y : o_y + out_h, o_x : o_x + out_w] += mask
                if pbar is not None:
                    pbar()
        return out.div_(out_div)

    for y, x in coords:
        s_in = samples[:, :, y : y + tile_y, x : x + tile_x]
        in_h, in_w = s_in.shape[2], s_in.shape[3]
        if uniform_tiles:
            s_in = _pad_tile_to_size(s_in, tile_y, tile_x)
        ps = function(s_in).to(output_device, dtype=out.dtype)
        if uniform_tiles:
            out_h = round(in_h * upscale_amount)
            out_w = round(in_w * upscale_amount)
            ps = ps[:, :, :out_h, :out_w]
        mask = _mask_for(ps.shape[2], ps.shape[3], ps.dtype, ps.device)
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
    *,
    uniform_tiles: bool = False,
) -> int:
    if uniform_tiles:
        rows = len(_uniform_tile_starts(height, tile_y, overlap))
        cols = len(_uniform_tile_starts(width, tile_x, overlap))
    else:
        rows = len(_tile_starts(height, tile_y, overlap))
        cols = len(_tile_starts(width, tile_x, overlap))
    return rows * cols


def fit_area_pixels(
    image: Tensor,
    max_pixels: int,
    snap: int = 1,
) -> Tensor:
    """Downscale one BHWC RGB image to an area budget without stretching it."""
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] < 3:
        raise ValueError("fit_area_pixels takes one BHWC RGB image")
    if max_pixels < 1 or snap < 1:
        raise ValueError("pixel budget and snap must be positive")

    samples = image[..., :3].movedim(-1, 1)
    height, width = samples.shape[-2:]
    if width * height <= max_pixels:
        return image[..., :3]
    if min(width, height) < snap or max_pixels < snap * snap:
        snap = 1
    scale = min(1.0, math.sqrt(max_pixels / (width * height)))
    resized_width = max(round(width * scale / snap) * snap, snap)
    resized_height = max(round(height * scale / snap) * snap, snap)
    resized_width = min(resized_width, (width // snap) * snap)
    resized_height = min(resized_height, (height // snap) * snap)
    while resized_width * resized_height > max_pixels:
        if (
            resized_width > snap
            and resized_width / width >= resized_height / height
        ):
            resized_width -= snap
        elif resized_height > snap:
            resized_height -= snap
        else:
            resized_width -= snap
    if (resized_height, resized_width) == (height, width):
        return image[..., :3]
    return torch.nn.functional.interpolate(
        samples.float(),
        size=(resized_height, resized_width),
        mode="area",
    ).movedim(1, -1).clamp(0, 1)


def content_key(image: torch.Tensor) -> str:
    """A cache key naming ``image``'s pixels, for references that arrive
    without an identifier: equal keys mean equal images."""
    pixels = image.detach().to("cpu", torch.float32).contiguous().numpy()
    return "sha256:" + hashlib.sha256(pixels.tobytes()).hexdigest()
