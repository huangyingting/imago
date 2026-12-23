"""Diff snapback: an edit keeps the source's pixels wherever it did not
change them, so a local edit leaves the rest of the photo untouched.

A backend that declares the ``snapback`` toggle names the source its
session restores (:func:`snapback_source`) and applies :func:`diff_snapback`
to what it decodes.
"""

from __future__ import annotations

import numpy as np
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
        dist = distance_transform_edt(~core).astype(np.float32)
        if feather > 0:
            alpha = np.clip(1.0 - dist / float(feather), 0.0, 1.0)
            alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        else:
            alpha = core.astype(np.float32)
        frame = ed_np
        if shade_match and ref_lab is not None:
            ring = (dist > 0.0) & (dist <= max(round(feather), 1))
            if int(ring.sum()) > 50:
                ed_lab = cv2.cvtColor(ed_np, cv2.COLOR_RGB2LAB)
                shift = (ref_lab - ed_lab)[ring].mean(axis=0)
                frame = np.clip(
                    cv2.cvtColor(ed_lab + shift[None, None, :], cv2.COLOR_LAB2RGB),
                    0.0,
                    1.0,
                )
        blended = ref_np * (1.0 - alpha[..., None]) + frame * alpha[..., None]
        out_frames.append(torch.from_numpy(blended.astype(np.float32)))
    return torch.stack(out_frames, dim=0).to(device=edited_bhwc.device, dtype=edited_bhwc.dtype)
