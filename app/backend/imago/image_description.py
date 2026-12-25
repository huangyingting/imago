"""Shared contract for turning a reference image into a generation prompt,
and the one decode guard every uploaded or stored image goes through."""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageOps


SUPPORTED_CONTENT_TYPES = {
    "image/jpeg": "JPEG",
    "image/png": "PNG",
    "image/webp": "WEBP",
}
# Catalog images are described straight from disk, where the stored format is
# what is known rather than a declared media type.
CONTENT_TYPES_BY_FORMAT = {
    image_format: content_type
    for content_type, image_format in SUPPORTED_CONTENT_TYPES.items()
}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
GROUNDING_PX = 1024
MAX_NEW_TOKENS = 320

SYSTEM_PROMPT = (
    "You are an expert text-to-image prompt writer. Study only visible evidence "
    "in the supplied reference image and write one standalone prompt that could "
    "recreate it. Cover the main subject and attributes, pose or action, framing "
    "and camera viewpoint, spatial composition, environment, lighting, color "
    "palette, materials, texture, mood, and visual medium or photographic style. "
    "Preserve clearly legible text exactly, but do not guess obscured text, names, "
    "brands, identities, locations, or backstory. Do not mention a reference, an "
    "upload, or 'this image'. Output one polished paragraph only, with no heading, "
    "bullets, quotation marks, analysis, or explanation. Begin directly with the "
    "content of the prompt."
)
INSTRUCTION = (
    "Write a detailed, reusable text-to-image generation prompt for the visible "
    "content and style."
)


class InvalidImageDescription(ValueError):
    """Raised when an image-description upload cannot be safely processed."""


def open_image(source: str | os.PathLike | bytes) -> Image.Image:
    """``Image.open`` for a file or bytes with every refusal an ``OSError``.

    Pillow refuses a decompression bomb (an image over twice
    ``Image.MAX_IMAGE_PIXELS``) with ``DecompressionBombError`` and a PNG
    whose text chunk inflates past ``PngImagePlugin.MAX_TEXT_CHUNK`` with
    ``ValueError``; neither is an ``OSError``, so a reader that skips
    unreadable files would let one such file fail every request."""
    try:
        return Image.open(io.BytesIO(source) if isinstance(source, bytes) else source)
    except (Image.DecompressionBombError, ValueError) as exc:
        raise OSError(f"image cannot be opened: {exc}") from exc


def decode_upload(
    data: bytes,
    content_type: str | None,
    *,
    error: type[ValueError] = InvalidImageDescription,
    max_pixels: int | None = None,
    max_bytes: int | None = None,
) -> Image.Image:
    """A loaded, EXIF-upright copy of an uploaded static PNG, JPEG or WebP.

    ``content_type`` must name the bytes' format; None accepts any of the
    three. Size, format, frame count and pixel count are all checked before
    the pixels are decoded. Every refusal is ``error``."""
    max_pixels = MAX_IMAGE_PIXELS if max_pixels is None else max_pixels
    max_bytes = MAX_UPLOAD_BYTES if max_bytes is None else max_bytes
    if content_type is not None and content_type not in SUPPORTED_CONTENT_TYPES:
        raise error("image must be PNG, JPEG, or WebP")
    if not data:
        raise error("image upload must not be empty")
    if len(data) > max_bytes:
        raise error(f"image upload must be at most {max_bytes // (1024 * 1024)} MB")
    try:
        with Image.open(io.BytesIO(data)) as opened:
            if content_type is not None and opened.format != SUPPORTED_CONTENT_TYPES[content_type]:
                raise error(f"image bytes do not match {content_type}")
            if opened.format not in CONTENT_TYPES_BY_FORMAT:
                raise error("image must be PNG, JPEG, or WebP")
            if getattr(opened, "n_frames", 1) != 1:
                raise error("animated images are not supported")
            width, height = opened.size
            if width < 1 or height < 1:
                raise error("image dimensions must be positive")
            if width * height > max_pixels:
                raise error(f"image must contain at most {max_pixels:,} pixels")
            opened.load()
            # A copy, so the image outlives the file handle.
            return ImageOps.exif_transpose(opened)
    except error:
        raise
    except (Image.DecompressionBombError, OSError, ValueError) as exc:
        raise error("image is corrupt or unsupported") from exc


@dataclass(frozen=True)
class ImageDescription:
    description: str
    width: int
    height: int
    model: str

    def as_json(self) -> dict[str, Any]:
        return {
            "description": self.description,
            "image": {
                "width": self.width,
                "height": self.height,
            },
            "model": self.model,
        }
