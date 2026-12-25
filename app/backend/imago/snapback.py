"""Diff snapback: an edit keeps the source's pixels wherever it did not
change them, so a local edit leaves the rest of the photo untouched.

A backend that declares the ``snapback`` toggle names the source its
session restores (:func:`snapback_source`) and applies :func:`diff_snapback`
to what it decodes.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from scipy.ndimage import distance_transform_edt
from torch import Tensor

from . import image_ops


def snapback_source(
    raw: Tensor, prepared: Tensor, width: int, height: int, *, source_size: bool,
) -> Tensor | None:
    """The source a single-image edit of ``width`` x ``height`` restores:
    the prepared reference when it already has the output's size, the raw
    source resized when the output takes the source's size, else none (an
    output of another shape has no pixel-for-pixel source)."""
    if prepared.shape[1:3] == (height, width):
        return prepared
    if source_size:
        return image_ops.resize_bhwc(raw[:, :, :, :3], "lanczos", width, height)
    return None


def _feather_alpha(core: np.ndarray, feather: float) -> tuple[np.ndarray, np.ndarray]:
    """``(alpha, dist)``: the blend weight of the edit, one inside ``core``
    and falling to zero ``feather`` pixels outside it along a cubic
    smoothstep, and each pixel's Euclidean distance from ``core``."""
    dist = distance_transform_edt(~core).astype(np.float32)
    if feather > 0:
        alpha = np.clip(1.0 - dist / float(feather), 0.0, 1.0)
        alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    else:
        alpha = core.astype(np.float32)
    return alpha, dist


def _shade_ring(dist: np.ndarray, feather: float) -> np.ndarray:
    """The transition ring outside the edit where shades are compared."""
    return (dist > 0.0) & (dist <= max(round(feather), 1))


def _shade_matched(edited: np.ndarray, ref_lab: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """``edited`` shifted in CIE LAB so its mean over ``ring`` matches the
    reference's; unchanged when the ring has too few pixels to measure."""
    import cv2

    if int(ring.sum()) <= 50:
        return edited
    ed_lab = cv2.cvtColor(edited, cv2.COLOR_RGB2LAB)
    shift = (ref_lab - ed_lab)[ring].mean(axis=0)
    return np.clip(
        cv2.cvtColor(ed_lab + shift[None, None, :], cv2.COLOR_LAB2RGB),
        0.0,
        1.0,
    )


def _composite(ref: np.ndarray, frame: np.ndarray, alpha: np.ndarray) -> Tensor:
    """``frame`` over ``ref`` with per-pixel weight ``alpha``, as float32."""
    blended = ref * (1.0 - alpha[..., None]) + frame * alpha[..., None]
    return torch.from_numpy(blended.astype(np.float32))


def diff_snapback(
    source_bhwc: torch.Tensor,
    edited_bhwc: torch.Tensor,
    *,
    change_threshold: float = 15.0,
    blur: float = 8.0,
    feather: float = 60.0,
    shade_match: bool = True,
) -> torch.Tensor:
    """Blend unchanged pixels from ``source_bhwc`` back into ``edited_bhwc``.

    Pixels change where their Gaussian-smoothed mean RGB difference (0-255
    scale) passes ``change_threshold``; a Euclidean distance transform with a
    cubic smoothstep feathers the edit into the source, and optional CIE LAB
    shade matching evens the transition ring.
    Inputs are BHWC float32 tensors in ``[0, 1]``.
    """
    import cv2

    if source_bhwc.shape[1:] != edited_bhwc.shape[1:]:
        return edited_bhwc

    ref_np = source_bhwc[0].detach().cpu().float().clamp(0.0, 1.0).numpy()
    ref_lab = cv2.cvtColor(ref_np, cv2.COLOR_RGB2LAB) if shade_match else None

    out_frames: list[torch.Tensor] = []
    for idx in range(edited_bhwc.shape[0]):
        ed_np = edited_bhwc[idx].detach().cpu().float().clamp(0.0, 1.0).numpy()
        diff = np.abs(ed_np - ref_np).mean(axis=-1) * 255.0
        if blur > 0:
            k = int(round(blur * 8 + 1)) | 1
            diff = cv2.GaussianBlur(
                diff.astype(np.float32),
                (k, k),
                sigmaX=blur,
                sigmaY=blur,
                borderType=cv2.BORDER_REFLECT,
            )
        core = diff >= change_threshold
        if not np.any(core):
            out_frames.append(torch.from_numpy(ref_np.copy()))
            continue
        alpha, dist = _feather_alpha(core, feather)
        frame = ed_np
        if shade_match and ref_lab is not None:
            frame = _shade_matched(ed_np, ref_lab, _shade_ring(dist, feather))
        out_frames.append(_composite(ref_np, frame, alpha))
    return torch.stack(out_frames, dim=0).to(device=edited_bhwc.device, dtype=edited_bhwc.dtype)


def describe_mask_region(mask_path: str | os.PathLike) -> str | None:
    """Return a concise spatial directive describing the painted region in
    ``mask_path`` (white = edit, black = keep), or ``None`` when the mask is
    empty or covers almost the whole canvas."""
    try:
        with Image.open(Path(mask_path)) as opened:
            gray = np.asarray(ImageOps.exif_transpose(opened).convert("L"), dtype=np.uint8)
    except OSError:
        return None
    if gray.size == 0:
        return None
    active = gray >= 32
    coverage = float(active.mean())
    if coverage < 0.001 or coverage > 0.95:
        return None
    ys, xs = np.nonzero(active)
    h, w = gray.shape
    x0 = int(round(float(xs.min()) / max(w - 1, 1) * 100.0))
    x1 = int(round(float(xs.max()) / max(w - 1, 1) * 100.0))
    y0 = int(round(float(ys.min()) / max(h - 1, 1) * 100.0))
    y1 = int(round(float(ys.max()) / max(h - 1, 1) * 100.0))
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    v_pos = "upper" if cy < 38.0 else "lower" if cy > 62.0 else "middle"
    h_pos = "left" if cx < 38.0 else "right" if cx > 62.0 else "center"
    zone = "center" if v_pos == "middle" and h_pos == "center" else f"{v_pos}-{h_pos}"
    return (
        f"Edit only the selected region ({zone} area, x={x0}%-{x1}%, y={y0}%-{y1}%); "
        "keep everything outside that region unchanged."
    )


def masked_composite(
    source_bhwc: torch.Tensor,
    edited_bhwc: torch.Tensor,
    mask_path: str | os.PathLike,
    *,
    feather: float | None = None,
    shade_match: bool = True,
) -> torch.Tensor:
    """Composite ``edited_bhwc`` onto ``source_bhwc`` strictly inside the
    painted grayscale mask at ``mask_path`` with cubic-feathered edges.

    Pixels outside the feathered mask remain identical to ``source_bhwc`` so
    local instruction edits never alter untouched parts of the image.
    """
    import cv2

    height, width = int(edited_bhwc.shape[1]), int(edited_bhwc.shape[2])
    with Image.open(Path(mask_path)) as opened:
        mask_img = ImageOps.exif_transpose(opened).convert("L")
        if mask_img.size != (width, height):
            mask_img = mask_img.resize((width, height), Image.Resampling.BILINEAR)
        mask_np = np.asarray(mask_img, dtype=np.float32) / 255.0

    core = mask_np >= 0.5
    if not np.any(core):
        return edited_bhwc

    source_rgb = source_bhwc[..., :3]
    if source_rgb.shape[1:3] != (height, width):
        source_rgb = image_ops.resize_bhwc(source_rgb, "lanczos", width, height)

    has_alpha = edited_bhwc.shape[-1] == 4
    edited_rgb = edited_bhwc[..., :3]

    feather_px = (
        max(6.0, min(48.0, min(height, width) * 0.02))
        if feather is None
        else max(0.0, float(feather))
    )
    alpha, dist = _feather_alpha(core, feather_px)

    ref_np = source_rgb[0].detach().cpu().float().clamp(0.0, 1.0).numpy()
    ref_lab = cv2.cvtColor(ref_np, cv2.COLOR_RGB2LAB) if shade_match else None
    ring = _shade_ring(dist, feather_px) if shade_match else None

    out_frames: list[torch.Tensor] = []
    for idx in range(edited_rgb.shape[0]):
        ed_np = edited_rgb[idx].detach().cpu().float().clamp(0.0, 1.0).numpy()
        frame = ed_np
        if shade_match and ref_lab is not None and ring is not None:
            frame = _shade_matched(ed_np, ref_lab, ring)
        out_frames.append(_composite(ref_np, frame, alpha))

    result_rgb = torch.stack(out_frames, dim=0).to(
        device=edited_bhwc.device, dtype=edited_bhwc.dtype,
    )
    if has_alpha:
        return torch.cat([result_rgb, edited_bhwc[..., 3:4]], dim=-1)
    return result_rgb

