"""Aspect-ratio-aware image dimension selection."""

from __future__ import annotations

import math


ASPECT_RATIOS = {
    "1:1 (Square)": (1, 1),
    "2:3 (Portrait Photo)": (2, 3),
    "3:2 (Photo)": (3, 2),
    "3:4 (Portrait Standard)": (3, 4),
    "4:3 (Standard)": (4, 3),
    "4:5 (Portrait Social)": (4, 5),
    "5:4 (Social)": (5, 4),
    "3:5 (Tall Portrait)": (3, 5),
    "5:3 (Wide Photo)": (5, 3),
    "9:16 (Portrait Widescreen)": (9, 16),
    "16:9 (Widescreen)": (16, 9),
    "9:21 (Portrait Ultrawide)": (9, 21),
    "21:9 (Ultrawide)": (21, 9),
}

#: The composer offers a fixed long side rather than a pixel budget, so every
#: preset renders at the same detail level and only the framing changes.
PRESET_LONG_SIDE = 2048
#: Matches the workflow's own ``multiple_of`` default, so a preset resolves to
#: exactly what the service would have picked for the same framing.
PRESET_MULTIPLE = 32
#: SeedVR2 crops its output to multiples of this many pixels.
SEEDVR2_MULTIPLE = 16
_SHORT_ASPECT_RATIOS = {
    label.split(" ", 1)[0]: dimensions
    for label, dimensions in ASPECT_RATIOS.items()
}


def resolve_dimensions(
    aspect_ratio: str,
    megapixels: float,
    multiple: int,
) -> tuple[int, int]:
    """Resolve a pixel area and aspect ratio to model-safe dimensions."""
    dimensions = ASPECT_RATIOS.get(aspect_ratio) or _SHORT_ASPECT_RATIOS.get(
        aspect_ratio.strip()
    )
    if dimensions is None:
        choices = ", ".join(_SHORT_ASPECT_RATIOS)
        raise ValueError(
            f"unsupported aspect ratio {aspect_ratio!r}; "
            f"choose one of: {choices}"
        )
    width_ratio, height_ratio = dimensions
    total_pixels = megapixels * 1024 * 1024
    scale = math.sqrt(total_pixels / (width_ratio * height_ratio))
    width = round(width_ratio * scale / multiple) * multiple
    height = round(height_ratio * scale / multiple) * multiple
    return width, height


def longest_side_dimensions(
    width: int, height: int, resolution: int
) -> tuple[int, int]:
    if min(width, height, resolution) <= 0:
        raise ValueError("image dimensions and target resolution must be positive")
    scale = resolution / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def fit_dimensions(
    width: int,
    height: int,
    *,
    multiple: int,
    max_side: int,
    min_side: int = 0,
    area: int | None = None,
    max_pixels: int | None = None,
    keep_aspect: bool = True,
) -> tuple[int, int]:
    """Fit a ``width`` x ``height`` canvas to a model's limits.

    The canvas scales to ``area`` pixels when given, else down to
    ``max_pixels``; with ``keep_aspect`` it then scales down to ``max_side``
    (else each side is clamped on its own). Sides round to ``multiple``
    within ``[max(min_side, multiple), max_side]``, and the longer side
    shrinks by ``multiple`` until the canvas fits ``max_pixels``.
    """
    lowest = max(min_side, multiple)
    w = float(max(1, width))
    h = float(max(1, height))
    if area is not None:
        ratio = w / h
        w, h = math.sqrt(area * ratio), math.sqrt(area / ratio)
    elif max_pixels is not None and w * h > max_pixels:
        scale = math.sqrt(max_pixels / (w * h))
        w *= scale
        h *= scale
    if keep_aspect and max(w, h) > max_side:
        scale = max_side / max(w, h)
        w *= scale
        h *= scale
    out_w = max(lowest, min(max_side, round(w / multiple) * multiple))
    out_h = max(lowest, min(max_side, round(h / multiple) * multiple))
    while max_pixels is not None and out_w * out_h > max_pixels and max(out_w, out_h) > lowest:
        if out_w >= out_h:
            out_w = max(lowest, out_w - multiple)
        else:
            out_h = max(lowest, out_h - multiple)
    return out_w, out_h


def redraw_dimensions(
    width: int, height: int, upscale_by: float, multiple: int,
) -> tuple[int, int]:
    """The canvas a tiled redraw scales a ``width`` x ``height`` image to:
    ``upscale_by`` times larger, rounded to the redraw model's tile multiple."""
    return (
        max(multiple, round(width * upscale_by / multiple) * multiple),
        max(multiple, round(height * upscale_by / multiple) * multiple),
    )


def expected_output_dimensions(
    width: int,
    height: int,
    *,
    tiled_redraw_enabled: bool,
    tiled_redraw_upscale_by: float,
    tiled_redraw_multiple: int,
    seedvr2_enabled: bool,
    seedvr2_resolution: int,
    seedvr2_max_resolution: int,
    model_upscale_enabled: bool = False,
    model_upscale_resolution: int = 4096,
) -> tuple[int, int]:
    """Resolve the final pixel dimensions of the configured image pipeline.
    ``tiled_redraw_multiple`` is the redraw model's refine tile multiple."""
    if width <= 0 or height <= 0:
        raise ValueError("base dimensions must be positive")
    if tiled_redraw_enabled:
        if tiled_redraw_upscale_by <= 0:
            raise ValueError("tiled redraw scale must be positive")
        width, height = redraw_dimensions(
            width, height, tiled_redraw_upscale_by, tiled_redraw_multiple,
        )
    if model_upscale_enabled:
        width, height = longest_side_dimensions(
            width, height, model_upscale_resolution
        )
    if not seedvr2_enabled:
        return width, height
    if seedvr2_resolution <= 0 or seedvr2_max_resolution <= 0:
        raise ValueError("SeedVR2 dimensions must be positive")

    scale = seedvr2_resolution / min(width, height)
    if max(width, height) * scale > seedvr2_max_resolution:
        scale = seedvr2_max_resolution / max(width, height)
        width = round(width * scale)
        height = round(height * scale)
    elif width <= height:
        height = int(seedvr2_resolution * height / width)
        width = seedvr2_resolution
    else:
        width = int(seedvr2_resolution * width / height)
        height = seedvr2_resolution
    return width - width % SEEDVR2_MULTIPLE, height - height % SEEDVR2_MULTIPLE


def preset_dimensions(
    aspect_ratio: str,
    long_side: int = PRESET_LONG_SIDE,
    multiple: int = PRESET_MULTIPLE,
) -> tuple[int, int]:
    """Resolve an aspect ratio to dimensions whose longest side is ``long_side``.

    The long side is exact so every preset shares one detail level; only the
    short side is snapped, which keeps the ratio error under one percent.
    """
    dimensions = ASPECT_RATIOS.get(aspect_ratio) or _SHORT_ASPECT_RATIOS.get(
        aspect_ratio.strip()
    )
    if dimensions is None:
        choices = ", ".join(_SHORT_ASPECT_RATIOS)
        raise ValueError(
            f"unsupported aspect ratio {aspect_ratio!r}; "
            f"choose one of: {choices}"
        )
    if long_side <= 0 or long_side % multiple:
        raise ValueError(
            f"long side must be a positive multiple of {multiple}"
        )
    return ratio_dimensions(*dimensions, long_side, multiple)


def ratio_dimensions(
    width_ratio: int,
    height_ratio: int,
    long_side: int,
    multiple: int,
) -> tuple[int, int]:
    """Dimensions of a ``width_ratio:height_ratio`` frame whose longest side is
    ``long_side``, with the short side snapped to ``multiple``."""
    if width_ratio >= height_ratio:
        return long_side, _snap(long_side * height_ratio / width_ratio, multiple)
    return _snap(long_side * width_ratio / height_ratio, multiple), long_side


def _snap(value: float, multiple: int) -> int:
    return max(multiple, round(value / multiple) * multiple)


def aspect_ratio_presets(
    long_side: int = PRESET_LONG_SIDE,
    multiple: int = PRESET_MULTIPLE,
) -> list[dict[str, object]]:
    """Describe every offered framing in catalogue order."""
    presets: list[dict[str, object]] = []
    for label, (width_ratio, height_ratio) in ASPECT_RATIOS.items():
        ratio, _, name = label.partition(" ")
        width, height = preset_dimensions(ratio, long_side, multiple)
        presets.append(
            {
                "ratio": ratio,
                "label": name.strip("()") or ratio,
                "width": width,
                "height": height,
                "orientation": (
                    "square"
                    if width_ratio == height_ratio
                    else "landscape"
                    if width_ratio > height_ratio
                    else "portrait"
                ),
            }
        )
    return presets


def megapixel_aspect_ratio_presets(
    megapixels: float,
    multiple: int = PRESET_MULTIPLE,
) -> list[dict[str, object]]:
    """Describe every framing at a shared pixel budget."""
    presets: list[dict[str, object]] = []
    for label, (width_ratio, height_ratio) in ASPECT_RATIOS.items():
        ratio, _, name = label.partition(" ")
        width, height = resolve_dimensions(ratio, megapixels, multiple)
        presets.append(
            {
                "ratio": ratio,
                "label": name.strip("()") or ratio,
                "width": width,
                "height": height,
                "orientation": (
                    "square"
                    if width_ratio == height_ratio
                    else "landscape"
                    if width_ratio > height_ratio
                    else "portrait"
                ),
            }
        )
    return presets
