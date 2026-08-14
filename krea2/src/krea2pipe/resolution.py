"""Aspect-ratio-aware image dimension selection."""

from __future__ import annotations

import math


ASPECT_RATIOS = {
    "1:1 (Square)": (1, 1),
    "2:3 (Portrait Photo)": (2, 3),
    "3:2 (Photo)": (3, 2),
    "3:4 (Portrait Standard)": (3, 4),
    "4:3 (Standard)": (4, 3),
    "9:16 (Portrait Widescreen)": (9, 16),
    "16:9 (Widescreen)": (16, 9),
    "21:9 (Ultrawide)": (21, 9),
}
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
