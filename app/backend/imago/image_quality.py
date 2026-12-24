"""Lightweight, deterministic CPU image quality analysis for uploads.

Evaluates resolution, downscale status, aspect ratio, sharpness (tile-wise
Laplacian variance so shallow depth-of-field portraits are not falsely flagged
as blurry), exposure/contrast, transparency, and mask coverage in <15 ms on CPU
using only Pillow and NumPy.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image


MIN_RECOMMENDED_SIDE = 512
VERY_LOW_SIDE = 256
MAX_RECOMMENDED_ASPECT = 3.0
ANALYSIS_MAX_SIDE = 512

# Thresholds tuned on 512 px luminance thumbnails so shallow-DOF studio photos
# (sharp subject on smooth bokeh backdrop) pass cleanly while genuinely blurry,
# severely dark/blown-out, or near-blank uploads raise actionable warnings.
FLAT_STD_THRESHOLD = 4.0
BLUR_TILE_LAPLACIAN_THRESHOLD = 22.0
UNDEREXPOSED_MEAN_THRESHOLD = 32.0
UNDEREXPOSED_DARK_FRACTION = 0.90
OVEREXPOSED_MEAN_THRESHOLD = 232.0
OVEREXPOSED_BRIGHT_FRACTION = 0.65
LOW_CONTRAST_SPAN_THRESHOLD = 35.0
MASK_EMPTY_FRACTION = 0.005
MASK_FULL_FRACTION = 0.92


def _warning(
    code: str,
    severity: str,
    message: str,
    **params: Any,
) -> dict[str, Any]:
    return {
        "code": code,
        "severity": severity,
        "message": message,
        "params": params,
    }


def _luminance_array(image: Image.Image) -> np.ndarray:
    """Return a float32 ``[0, 255]`` luminance array downsampled to <=512 px."""
    work = image.convert("L")
    if max(work.size) > ANALYSIS_MAX_SIDE:
        work.thumbnail((ANALYSIS_MAX_SIDE, ANALYSIS_MAX_SIDE), Image.Resampling.BILINEAR)
    return np.asarray(work, dtype=np.float32)


def _focus_sharpness(luma: np.ndarray) -> float:
    """Return max 3×3-tile Laplacian variance so bokeh backgrounds never trigger
    false blur warnings on sharp foreground subjects."""
    h, w = luma.shape
    if h < 6 or w < 6:
        return 100.0
    lap = (
        -4.0 * luma[1:-1, 1:-1]
        + luma[:-2, 1:-1]
        + luma[2:, 1:-1]
        + luma[1:-1, :-2]
        + luma[1:-1, 2:]
    )
    lh, lw = lap.shape
    if lh < 18 or lw < 18:
        return float(np.var(lap))
    row_edges = np.linspace(0, lh, 4, dtype=int)
    col_edges = np.linspace(0, lw, 4, dtype=int)
    tile_vars = [
        float(np.var(lap[row_edges[r] : row_edges[r + 1], col_edges[c] : col_edges[c + 1]]))
        for r in range(3)
        for c in range(3)
        if row_edges[r + 1] > row_edges[r] and col_edges[c + 1] > col_edges[c]
    ]
    return max(tile_vars) if tile_vars else float(np.var(lap))


def analyze_image_quality(
    image: Image.Image,
    *,
    source_size: tuple[int, int] | None = None,
    kind: str = "source",
    resized: bool = False,
) -> dict[str, Any]:
    """Inspect an image and return a structured quality report with warnings."""
    width, height = int(image.width), int(image.height)
    src_w, src_h = source_size if source_size is not None else (width, height)
    src_w, src_h = int(src_w), int(src_h)

    warnings: list[dict[str, Any]] = []
    min_src_side = min(src_w, src_h)
    max_src_side = max(src_w, src_h)
    aspect_ratio = round(max_src_side / max(1, min_src_side), 2)

    if kind == "mask":
        mask_arr = _luminance_array(image)
        coverage = float(np.mean(mask_arr > 127.0))
        pct = round(coverage * 100.0, 1)
        if coverage < MASK_EMPTY_FRACTION:
            warnings.append(
                _warning(
                    "mask_empty",
                    "warn",
                    f"Mask is nearly empty ({pct}% selected) — paint over the target region so edits take effect.",
                    percent=pct,
                )
            )
        elif coverage > MASK_FULL_FRACTION:
            warnings.append(
                _warning(
                    "mask_full",
                    "warn",
                    f"Mask covers almost the entire image ({pct}%) — narrow it if you only want to affect one area.",
                    percent=pct,
                )
            )
        grade = "poor" if any(w["severity"] == "warn" for w in warnings) else "good"
        return {
            "grade": grade,
            "warnings": warnings,
            "metrics": {
                "width": width,
                "height": height,
                "source_width": src_w,
                "source_height": src_h,
                "aspect_ratio": aspect_ratio,
                "mask_coverage": round(coverage, 4),
            },
        }

    # Resolution checks on original uploaded dimensions.
    if min_src_side < VERY_LOW_SIDE:
        warnings.append(
            _warning(
                "very_low_resolution",
                "warn",
                f"Very low resolution ({src_w}×{src_h}) — details may blur or drift; use at least 512 px on the short side.",
                width=src_w,
                height=src_h,
            )
        )
    elif min_src_side < MIN_RECOMMENDED_SIDE:
        warnings.append(
            _warning(
                "low_resolution",
                "info",
                f"Modest resolution ({src_w}×{src_h}) — 768 px+ gives sharper identity and texture retention.",
                width=src_w,
                height=src_h,
            )
        )

    if resized and (width != src_w or height != src_h):
        warnings.append(
            _warning(
                "downscaled_for_speed",
                "info",
                f"Downscaled from {src_w}×{src_h} to {width}×{height} for fast editing; promote to 4K when finished.",
                source_width=src_w,
                source_height=src_h,
                width=width,
                height=height,
            )
        )

    if aspect_ratio > MAX_RECOMMENDED_ASPECT:
        warnings.append(
            _warning(
                "extreme_aspect_ratio",
                "warn",
                f"Extreme aspect ratio ({aspect_ratio}:1) — consider cropping closer to 1:1–2:1 to avoid composition distortion.",
                ratio=aspect_ratio,
            )
        )

    has_alpha = False
    if "A" in image.getbands():
        alpha_arr = np.asarray(image.getchannel("A"), dtype=np.uint8)
        transparent_fraction = float(np.mean(alpha_arr < 250))
        if transparent_fraction > 0.01:
            has_alpha = True
            warnings.append(
                _warning(
                    "has_transparency",
                    "info",
                    "Image contains transparent areas — preserved for cutouts and composited cleanly during standard edits.",
                    percent=round(transparent_fraction * 100.0, 1),
                )
            )

    luma = _luminance_array(image)
    mean_luma = float(np.mean(luma))
    std_luma = float(np.std(luma))
    p5, p95 = np.percentile(luma, (5, 95))
    contrast_span = float(p95 - p5)
    dark_fraction = float(np.mean(luma < 25.0))
    bright_fraction = float(np.mean(luma > 248.0))
    sharpness = _focus_sharpness(luma)

    if std_luma < FLAT_STD_THRESHOLD:
        warnings.append(
            _warning(
                "flat_image",
                "warn",
                "Image appears nearly blank or solid color — check that the right file was uploaded.",
            )
        )
    else:
        if min(width, height) >= 64 and sharpness < BLUR_TILE_LAPLACIAN_THRESHOLD:
            warnings.append(
                _warning(
                    "blurry_image",
                    "warn",
                    "Image looks soft or out of focus — a sharper source produces noticeably better faces and textures.",
                    sharpness=round(sharpness, 1),
                )
            )
        if mean_luma < UNDEREXPOSED_MEAN_THRESHOLD or dark_fraction > UNDEREXPOSED_DARK_FRACTION:
            warnings.append(
                _warning(
                    "underexposed",
                    "warn",
                    "Photo is very dark or underexposed — shadow details may be difficult to preserve faithfully.",
                    brightness=round(mean_luma, 1),
                )
            )
        elif mean_luma > OVEREXPOSED_MEAN_THRESHOLD or bright_fraction > OVEREXPOSED_BRIGHT_FRACTION:
            warnings.append(
                _warning(
                    "overexposed",
                    "warn",
                    "Photo is heavily overexposed — blown highlights cannot be recovered faithfully.",
                    brightness=round(mean_luma, 1),
                )
            )
        elif contrast_span < LOW_CONTRAST_SPAN_THRESHOLD:
            warnings.append(
                _warning(
                    "low_contrast",
                    "info",
                    "Very flat contrast — faded or hazy sources benefit from restoration or relighting.",
                    contrast=round(contrast_span, 1),
                )
            )

    warn_count = sum(1 for item in warnings if item["severity"] == "warn")
    if warn_count >= 2:
        grade = "poor"
    elif warn_count == 1:
        grade = "fair"
    else:
        grade = "good"

    return {
        "grade": grade,
        "warnings": warnings,
        "metrics": {
            "width": width,
            "height": height,
            "source_width": src_w,
            "source_height": src_h,
            "aspect_ratio": aspect_ratio,
            "sharpness": round(sharpness, 1),
            "brightness": round(mean_luma, 1),
            "contrast": round(contrast_span, 1),
            "has_alpha": has_alpha,
        },
    }
