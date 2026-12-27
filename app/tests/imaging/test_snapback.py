"""Snapback's compositing against a frozen copy of its previous
implementation: refactoring the shared helpers must not move a pixel."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
import torch
from PIL import Image
from scipy.ndimage import distance_transform_edt

from imago import snapback


def _reference_diff_snapback(source, edited, *, change_threshold=15.0, blur=8.0, feather=60.0, shade_match=True):
    if source.shape[1:] != edited.shape[1:]:
        return edited
    ref_np = source[0].detach().cpu().float().clamp(0.0, 1.0).numpy()
    ref_lab = cv2.cvtColor(ref_np, cv2.COLOR_RGB2LAB) if shade_match else None
    out_frames = []
    for idx in range(edited.shape[0]):
        ed_np = edited[idx].detach().cpu().float().clamp(0.0, 1.0).numpy()
        diff = np.abs(ed_np - ref_np).mean(axis=-1) * 255.0
        if blur > 0:
            k = int(round(blur * 8 + 1)) | 1
            diff = cv2.GaussianBlur(
                diff.astype(np.float32), (k, k), sigmaX=blur, sigmaY=blur, borderType=cv2.BORDER_REFLECT,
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
                frame = np.clip(cv2.cvtColor(ed_lab + shift[None, None, :], cv2.COLOR_LAB2RGB), 0.0, 1.0)
        blended = ref_np * (1.0 - alpha[..., None]) + frame * alpha[..., None]
        out_frames.append(torch.from_numpy(blended.astype(np.float32)))
    return torch.stack(out_frames, dim=0).to(device=edited.device, dtype=edited.dtype)


def _reference_masked_composite(source, edited, mask_path, *, feather=None, shade_match=True):
    height, width = int(edited.shape[1]), int(edited.shape[2])
    with Image.open(mask_path) as opened:
        mask_img = opened.convert("L")
        if mask_img.size != (width, height):
            mask_img = mask_img.resize((width, height), Image.Resampling.BILINEAR)
        mask_np = np.asarray(mask_img, dtype=np.float32) / 255.0
    core = mask_np >= 0.5
    if not np.any(core):
        return edited
    source_rgb = source[..., :3]
    has_alpha = edited.shape[-1] == 4
    edited_rgb = edited[..., :3]
    feather_px = max(6.0, min(48.0, min(height, width) * 0.02)) if feather is None else max(0.0, float(feather))
    dist = distance_transform_edt(~core).astype(np.float32)
    if feather_px > 0.0:
        alpha = np.clip(1.0 - dist / feather_px, 0.0, 1.0)
        alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    else:
        alpha = core.astype(np.float32)
    ref_np = source_rgb[0].detach().cpu().float().clamp(0.0, 1.0).numpy()
    ref_lab = cv2.cvtColor(ref_np, cv2.COLOR_RGB2LAB) if shade_match else None
    ring = (dist > 0.0) & (dist <= max(round(feather_px), 1)) if shade_match else None
    out_frames = []
    for idx in range(edited_rgb.shape[0]):
        ed_np = edited_rgb[idx].detach().cpu().float().clamp(0.0, 1.0).numpy()
        frame = ed_np
        if shade_match and ref_lab is not None and ring is not None and int(ring.sum()) > 50:
            ed_lab = cv2.cvtColor(ed_np, cv2.COLOR_RGB2LAB)
            shift = (ref_lab - ed_lab)[ring].mean(axis=0)
            frame = np.clip(cv2.cvtColor(ed_lab + shift[None, None, :], cv2.COLOR_LAB2RGB), 0.0, 1.0)
        blended = ref_np * (1.0 - alpha[..., None]) + frame * alpha[..., None]
        out_frames.append(torch.from_numpy(blended.astype(np.float32)))
    result_rgb = torch.stack(out_frames, dim=0).to(device=edited.device, dtype=edited.dtype)
    if has_alpha:
        return torch.cat([result_rgb, edited[..., 3:4]], dim=-1)
    return result_rgb


def _pair(seed: int, height: int = 96, width: int = 128, batch: int = 2):
    generator = torch.Generator().manual_seed(seed)
    source = torch.rand(1, height, width, 3, generator=generator)
    edited = (source.expand(batch, -1, -1, -1) + torch.randn(batch, height, width, 3, generator=generator) * 0.01).clone()
    # A local edit with a colour shift, so the core, ring and shade match all engage.
    edited[:, height // 4 : height // 2, width // 3 : width // 2] += torch.tensor([0.3, -0.2, 0.1])
    edited[1:, :, :] += 0.02
    return source, edited.clamp(0, 1)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize(
    "options",
    [{}, {"feather": 0.0}, {"feather": 7.5, "blur": 0.0}, {"shade_match": False}, {"change_threshold": 255.0}],
)
def test_diff_snapback_matches_previous_implementation(seed, options):
    source, edited = _pair(seed)
    expected = _reference_diff_snapback(source, edited, **options)
    actual = snapback.diff_snapback(source, edited, **options)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("options", [{}, {"feather": 0.0}, {"feather": 12.0}, {"shade_match": False}])
@pytest.mark.parametrize("channels", [3, 4])
def test_masked_composite_matches_previous_implementation(tmp_path, seed, options, channels):
    source, edited = _pair(seed)
    if channels == 4:
        edited = torch.cat([edited, torch.rand(edited.shape[:-1] + (1,))], dim=-1)
    rng = np.random.default_rng(seed)
    mask = np.zeros((48, 64), np.uint8)
    mask[10:30, 20:50] = 255
    mask[rng.random(mask.shape) < 0.02] = 255
    path = tmp_path / "mask.png"
    Image.fromarray(mask).save(path)  # resized to 96x128 bilinearly
    expected = _reference_masked_composite(source, edited, path, **options)
    actual = snapback.masked_composite(source, edited, path, **options)
    assert torch.equal(actual, expected)
