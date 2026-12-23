"""Visual relay settings shared by every backend that declares the feature:
modes, source/target prompt prefixes and their presets."""

from __future__ import annotations

from dataclasses import dataclass


def modes() -> tuple[str, ...]:
    """``off`` and every visual relay mode a registered backend declares."""
    from .backends.registry import registered_descriptors

    return ("off", *dict.fromkeys(
        mode for descriptor in registered_descriptors() for mode in descriptor.visual_relay_modes
    ))


MAX_PREFIX_LENGTH = 4_096


DEFAULT_SOURCE_PREFIX = (
    "Flat 2D editorial satirical caricature, bold contours, deliberately "
    "distorted faces and bodies, muted print colors, minimal shading."
)


DEFAULT_TARGET_PREFIX = (
    "A realistic cinematic photograph of the same scene, preserving the exact "
    "composition, character count, poses, gestures, expressions, framing, and "
    "deliberately exaggerated proportions from the reference."
)


DEFAULT_GROUNDING_SYSTEM_PROMPT = (
    "Use the reference image only for scene geometry, composition, identities, "
    "poses, expressions, and object placement. Render the requested target "
    "medium instead of reproducing a picture, poster, canvas, border, or frame."
)


@dataclass(frozen=True)
class RelayPreset:
    """One selectable prompt prefix for either relay stage."""

    id: str
    label: str
    description: str
    prefix: str

    def as_json(self) -> dict[str, str]:
        return {
            "id": self.id,
            "label": self.label,
            "description": self.description,
            "prefix": self.prefix,
        }


SOURCE_PRESETS = (
    RelayPreset(
        id="editorial-caricature",
        label="Editorial caricature",
        description=(
            "Bold flat shapes and exaggerated anatomy for strong pose transfer."
        ),
        prefix=DEFAULT_SOURCE_PREFIX,
    ),
    RelayPreset(
        id="graphic-novel",
        label="Graphic novel",
        description=(
            "Inked contours, readable silhouettes, and expressive panel staging."
        ),
        prefix=(
            "Dynamic 2D graphic novel panel, bold inked contours, clear "
            "silhouettes, expressive faces and gestures, controlled color "
            "palette, dramatic composition."
        ),
    ),
    RelayPreset(
        id="animation-keyframe",
        label="Animation keyframe",
        description=(
            "Clean animated shapes with expressive poses and coherent staging."
        ),
        prefix=(
            "Polished 2D animation keyframe, clean shapes, readable silhouettes, "
            "expressive poses and faces, simplified materials, coherent scene "
            "layout."
        ),
    ),
)


TARGET_PRESETS = (
    RelayPreset(
        id="cinematic-photo",
        label="Cinematic photograph",
        description=(
            "Realistic live-action rendering while preserving the source geometry."
        ),
        prefix=DEFAULT_TARGET_PREFIX,
    ),
    RelayPreset(
        id="cinematic-3d",
        label="Cinematic 3D",
        description=(
            "Physically based 3D character rendering with dimensional lighting."
        ),
        prefix=(
            "A polished cinematic 3D character render of the same scene, with "
            "physically based materials, dimensional lighting, and detailed "
            "modeled forms, preserving the exact composition, character count, "
            "poses, gestures, expressions, framing, and exaggerated proportions "
            "from the reference."
        ),
    ),
    RelayPreset(
        id="editorial-illustration",
        label="Editorial illustration",
        description=(
            "Refined print-ready illustration with dimensional color and linework."
        ),
        prefix=(
            "A polished editorial illustration of the same scene, with refined "
            "linework, dimensional color, and print-ready detail, preserving the "
            "exact composition, character count, poses, gestures, expressions, "
            "framing, and exaggerated proportions from the reference."
        ),
    ),
)


def matching_preset_id(
    prefix: str,
    presets: tuple[RelayPreset, ...],
) -> str:
    """Return the matching built-in ID, or custom for an edited prefix."""

    normalized = prefix.strip()
    return next(
        (preset.id for preset in presets if preset.prefix == normalized),
        "custom",
    )

