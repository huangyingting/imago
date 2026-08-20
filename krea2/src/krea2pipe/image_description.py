"""Shared contract for turning a reference image into a generation prompt."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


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
