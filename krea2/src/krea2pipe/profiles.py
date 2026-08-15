"""Versioned, composable pipeline profiles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

CONFIG_SCHEMA = 3
DEFAULT_PROFILE = "seedvr2-blend"
DEFAULT_PROFILE_REVISION = 1
IDENTITY_PROFILE = "identity-seedvr2-blend"


@dataclass(frozen=True)
class PipelineProfile:
    """A versioned set of pixel-affecting pipeline defaults."""

    name: str
    revision: int
    description: str
    values: dict[str, Any]
    identity_edit: bool = False


_COMMON = {
    "aspect-ratio": "1:1",
    "megapixels": 4.0,
    "multiple-of": 32,
    "steps": 8,
    "cfg": 1.0,
    "sampler": "er_sde",
    "scheduler": "simple",
    "seed-variance-strength": 0.0,
    "seed-variance-percent": 50.0,
    "seed-variance-distribution": "uniform",
    "seed-variance-granularity": "values",
    "seed-variance-mask-percent": 0.0,
    "seed-variance-mask-starts-at": "beginning",
    "prompt-adherence-strength": 0.0,
    "prompt-adherence-text-scale": 1.0,
    "negative-guidance-strength": 0.0,
    "negative-guidance-steps": 5,
    "dit-model": "moodyKrea2Mix_v50BF16.safetensors",
    "text-encoder-model": "qwen3vl_4b_bf16.safetensors",
    "vae": "qwen_image_vae.safetensors",
    "fp8-backend": "auto",
    "int8-backend": "auto",
    "loras": [
        {"name": "atmospheric photography.safetensors", "strength": 0.5},
    ],
    "upscale-model": "4xNomosWebPhoto_RealPLKSR.pth",
    "run-color-match": False,
    "color-match-method": "hm-mkl-hm",
    "color-match-strength": 0.22,
    "run-seedvr2": True,
    "seedvr2-resolution": 4096,
    "seedvr2-max-resolution": 4096,
    "seedvr2-model": "seedvr2_ema_7b_fp16.safetensors",
    "seedvr2-fp8-backend": "auto",
    "seedvr2-color-correction": "lab",
    "run-blend": True,
    "blend-upscale-model": "4xNomosWebPhoto_RealPLKSR.pth",
    "blend-refiner-model": "1xSkinContrast-SuperUltraCompact.pth",
    "blend-factor": 0.4,
    "blend-mode": "normal",
}

_TILED_REDRAW = {
    "tiled-redraw-upscale-by": 2.0,
    "tiled-redraw-steps": 2,
    "tiled-redraw-sampler": "euler",
    "tiled-redraw-scheduler": "simple",
    "tiled-redraw-denoise": 0.1,
    "tiled-redraw-traversal": "checkerboard",
}

_IDENTITY_EDIT = {
    "sampler": "euler",
    "scheduler": "simple",
    "loras": [],
    "edit-lora": "krea2_identity_edit_v1_2.safetensors",
    "edit-lora-strength": 1.0,
    "edit-subject-boost": 1.0,
    "edit-scene-boost": 1.0,
    "edit-grounding-px": 512,
    "edit-system-prompt": "",
    "edit-prompt-prefix": (
        "Use only the reference person's facial identity "
        "for the main female character"
    ),
}

_PROFILES: dict[str, dict[int, PipelineProfile]] = {
    "seedvr2-blend": {
        1: PipelineProfile(
            name="seedvr2-blend",
            revision=1,
            description=(
                "2048-class base generation, no tiled redraw, SeedVR2 to 4096, "
                "then Nomos plus skin-refiner blend"
            ),
            values={
                **_COMMON,
                **_TILED_REDRAW,
                "run-tiled-redraw": False,
            },
        ),
    },
    "identity-seedvr2-blend": {
        1: PipelineProfile(
            name="identity-seedvr2-blend",
            revision=1,
            description=(
                "2048-class Identity Edit, no tiled redraw, SeedVR2 to 4096, "
                "then Nomos plus skin-refiner blend"
            ),
            values={
                **_COMMON,
                **_TILED_REDRAW,
                "run-tiled-redraw": False,
            },
            identity_edit=True,
        ),
    },
    "tiled-redraw-seedvr2-blend": {
        1: PipelineProfile(
            name="tiled-redraw-seedvr2-blend",
            revision=1,
            description=(
                "2048-class base generation, 2x tiled redraw, SeedVR2 at 4096, "
                "then Nomos plus skin-refiner blend"
            ),
            values={
                **_COMMON,
                **_TILED_REDRAW,
                "run-tiled-redraw": True,
            },
        ),
    },
}

# Width/height must be removed when applying a profile so its 4 MP selector wins.
# Reference paths remain user-owned and are deliberately not profile-managed.
PROFILE_MANAGED_KEYS = frozenset(
    {
        "width",
        "height",
        *{
            key
            for revisions in _PROFILES.values()
            for profile in revisions.values()
            for key in profile.values
        },
        *_IDENTITY_EDIT.keys(),
    }
)


def profile_names() -> tuple[str, ...]:
    """Return stable profile names."""
    return tuple(sorted(_PROFILES))


def latest_revision(name: str) -> int:
    """Return the newest packaged revision for ``name``."""
    revisions = _PROFILES.get(name)
    if revisions is None:
        choices = ", ".join(profile_names())
        raise ValueError(f"unknown pipeline profile {name!r}; choose one of: {choices}")
    return max(revisions)


def get_profile(name: str, revision: int | None = None) -> PipelineProfile:
    """Resolve a named profile revision."""
    if revision is None:
        revision = latest_revision(name)
    revisions = _PROFILES.get(name)
    if revisions is None:
        latest_revision(name)
        raise AssertionError("unreachable")
    profile = revisions.get(revision)
    if profile is None:
        available = ", ".join(str(item) for item in sorted(revisions))
        raise ValueError(
            f"pipeline profile {name!r} has no revision {revision}; "
            f"available revisions: {available}"
        )
    return profile


def resolve_profile(
    name: str,
    revision: int | None = None,
) -> dict[str, Any]:
    """Return a mutable effective profile mapping."""
    profile = get_profile(name, revision)
    values = dict(profile.values)
    if profile.identity_edit:
        values.update(_IDENTITY_EDIT)
    return values


def profile_uses_identity_edit(name: str, revision: int | None = None) -> bool:
    """Return whether Identity Edit is intrinsic to a profile."""
    return get_profile(name, revision).identity_edit


def profile_with_identity_edit(name: str, enabled: bool) -> str:
    """Return the named profile's supported Identity Edit variant."""
    get_profile(name)
    if enabled:
        if name == IDENTITY_PROFILE:
            return name
        if name == DEFAULT_PROFILE:
            return IDENTITY_PROFILE
        raise ValueError(
            f"pipeline profile {name!r} does not support Identity Edit"
        )
    if name == IDENTITY_PROFILE:
        return DEFAULT_PROFILE
    return name


def identity_edit_values() -> dict[str, Any]:
    """Return the packaged Identity Edit layer for inspection."""
    return dict(_IDENTITY_EDIT)
