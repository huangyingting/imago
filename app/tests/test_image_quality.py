"""Unit tests for fast CPU upload image quality checks."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from imago.image_quality import analyze_image_quality


def _textured_image(size: tuple[int, int] = (1280, 1280)) -> Image.Image:
    rng = np.random.default_rng(42)
    w, h = size
    y, x = np.mgrid[0:h, 0:w]
    base = (
        115
        + 40 * np.sin(x / 18.0) * np.cos(y / 21.0)
        + 25 * np.sin((x + y) / 7.0)
        + rng.normal(0, 14, size=(h, w))
    )
    arr = np.clip(base, 0, 255).astype(np.uint8)
    rgb = np.stack([arr, np.clip(arr * 0.96, 0, 255).astype(np.uint8), np.clip(arr * 0.92, 0, 255).astype(np.uint8)], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def test_clean_sharp_photo_reports_good_with_no_warnings():
    report = analyze_image_quality(_textured_image((1280, 1536)))
    assert report["grade"] == "good"
    assert report["warnings"] == []
    assert report["metrics"]["width"] == 1280
    assert report["metrics"]["height"] == 1536


def test_low_and_very_low_resolution_warnings():
    tiny = analyze_image_quality(_textured_image((200, 200)))
    tiny_codes = {w["code"] for w in tiny["warnings"]}
    assert "very_low_resolution" in tiny_codes
    assert tiny["grade"] == "fair"

    modest = analyze_image_quality(_textured_image((400, 400)))
    modest_codes = {w["code"] for w in modest["warnings"]}
    assert "low_resolution" in modest_codes
    assert "very_low_resolution" not in modest_codes
    assert modest["grade"] == "good"


def test_downscaled_and_extreme_aspect_ratio_warnings():
    pano = analyze_image_quality(
        _textured_image((2048, 320)),
        source_size=(4096, 640),
        resized=True,
    )
    codes = {w["code"] for w in pano["warnings"]}
    assert "downscaled_for_speed" in codes
    assert "extreme_aspect_ratio" in codes


def test_flat_underexposed_overexposed_and_transparency_checks():
    blank = analyze_image_quality(Image.new("RGB", (1024, 1024), (120, 120, 120)))
    assert any(w["code"] == "flat_image" for w in blank["warnings"])
    assert blank["grade"] == "fair"

    tiny_blank = analyze_image_quality(Image.new("RGB", (200, 200), (120, 120, 120)))
    assert tiny_blank["grade"] == "poor"

    dark_arr = np.clip(np.asarray(_textured_image((1024, 1024))) * 0.18, 0, 255).astype(np.uint8)
    dark = analyze_image_quality(Image.fromarray(dark_arr, mode="RGB"))
    assert any(w["code"] == "underexposed" for w in dark["warnings"])

    bright_arr = np.clip(226 + np.asarray(_textured_image((1024, 1024))) * 0.16, 0, 255).astype(np.uint8)
    bright = analyze_image_quality(Image.fromarray(bright_arr, mode="RGB"))
    assert any(w["code"] == "overexposed" for w in bright["warnings"])

    rgba = _textured_image((1024, 1024)).convert("RGBA")
    alpha = np.full((1024, 1024), 255, dtype=np.uint8)
    alpha[:, :512] = 0
    rgba.putalpha(Image.fromarray(alpha, mode="L"))
    alpha_report = analyze_image_quality(rgba)
    assert alpha_report["metrics"]["has_alpha"] is True
    assert any(w["code"] == "has_transparency" and w["severity"] == "info" for w in alpha_report["warnings"])


def test_blur_detection_flags_global_blur_but_allows_shallow_dof_portrait():
    sharp = _textured_image((1024, 1024))
    blurred = sharp.filter(ImageFilter.GaussianBlur(radius=9))
    blur_report = analyze_image_quality(blurred)
    assert any(w["code"] == "blurry_image" for w in blur_report["warnings"])

    # Shallow depth-of-field: smooth bokeh outer area + sharp textured subject in center
    shallow = np.asarray(blurred).copy()
    sharp_arr = np.asarray(sharp)
    shallow[256:768, 256:768] = sharp_arr[256:768, 256:768]
    shallow_report = analyze_image_quality(Image.fromarray(shallow, mode="RGB"))
    assert not any(w["code"] == "blurry_image" for w in shallow_report["warnings"])


def test_mask_coverage_warnings():
    empty_mask = analyze_image_quality(Image.new("L", (1024, 1024), 0), kind="mask")
    assert any(w["code"] == "mask_empty" for w in empty_mask["warnings"])

    full_mask = analyze_image_quality(Image.new("L", (1024, 1024), 255), kind="mask")
    assert any(w["code"] == "mask_full" for w in full_mask["warnings"])

    partial = np.zeros((1024, 1024), dtype=np.uint8)
    partial[200:700, 200:700] = 255
    valid_mask = analyze_image_quality(Image.fromarray(partial, mode="L"), kind="mask")
    assert not any(w["code"] in {"mask_empty", "mask_full"} for w in valid_mask["warnings"])
