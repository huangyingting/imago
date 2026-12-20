"""Versioned, composable pipeline profiles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .visual_relay import (
    DEFAULT_GROUNDING_SYSTEM_PROMPT,
    DEFAULT_SOURCE_PREFIX,
    DEFAULT_TARGET_PREFIX,
)

CONFIG_SCHEMA = 3
DEFAULT_BASE_PROFILE = "krea2-default"
ORIGINAL_WORKFLOW_BASE_PROFILE = "krea2-original-1.5mp"
VISUAL_RELAY_BASE_PROFILE = "visual-relay"
DEFAULT_ENHANCEMENT_PRESET = "seedvr2-blend"
DEFAULT_PROFILE = "balanced"
DEFAULT_PROFILE_REVISION = 1


@dataclass(frozen=True)
class BaseProfile:
    """Versioned base-generation defaults."""

    name: str
    revision: int
    description: str
    values: dict[str, Any]


@dataclass(frozen=True)
class EnhancementPreset:
    """Versioned settings for the fixed post-generation stage order."""

    name: str
    revision: int
    label: str
    description: str
    values: dict[str, Any]
    listed: bool = True
    base_profile: str | None = None


@dataclass(frozen=True)
class ServiceProfile:
    """A small deployment bundle selecting one base and one enhancement."""

    name: str
    revision: int
    description: str
    base_profile: str
    base_revision: int
    enhancement_preset: str
    enhancement_revision: int


@dataclass(frozen=True)
class ResolvedProfile:
    """One service profile resolved into concrete pipeline settings."""

    name: str
    revision: int
    description: str
    values: dict[str, Any]
    base_profile: str = DEFAULT_BASE_PROFILE
    base_revision: int = 1
    enhancement_preset: str = DEFAULT_ENHANCEMENT_PRESET
    enhancement_revision: int = 1


_BASE_VALUES = {
    "aspect-ratio": "1:1",
    "megapixels": 4.0,
    "multiple-of": 32,
    "performance-mode": "standard",
    "acceleration-mode": "standard",
    "variation-mode": "stable",
    "moss-workflow": "standard",
    "prompt-style": "off",
    "prompt-prefix": "",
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
    "dit-model": "krea2/krea2-moody-mix__v7.0-bf16.safetensors",
    "text-encoder-model": "qwen3-vl-4b__bf16.safetensors",
    "vae": "qwen-image-16ch__bf16.safetensors",
    "fp8-backend": "auto",
    "int8-backend": "auto",
    "loras": [
        {
            "name": (
                "krea2/styles/"
                "krea2-atmospheric-photography__v1.0.0.safetensors"
            ),
            "strength": 0.5,
        },
    ],
    "visual-relay-mode": "off",
    "visual-relay-control": "krea2/krea2-depth-control-lora__21889413.safetensors",
    "visual-relay-depth-model": "Depth-Anything-V2-Large-hf__7581137e",
    "visual-relay-source-prefix": DEFAULT_SOURCE_PREFIX,
    "visual-relay-target-prefix": DEFAULT_TARGET_PREFIX,
    "visual-relay-source-longest-side": 1024,
    "visual-relay-grounding-px": 1024,
    "visual-relay-grounding-system-prompt": DEFAULT_GROUNDING_SYSTEM_PROMPT,
    "visual-relay-depth-strength": 1.0,
    "visual-relay-clean-reference-boost": 0.5,
}

_ENHANCEMENT_VALUES = {
    "upscale-model": "4x-UltraSharpV2_Lite.pth",
    "tiled-redraw-upscale-by": 2.0,
    "tiled-redraw-steps": 2,
    "tiled-redraw-sampler": "euler",
    "tiled-redraw-scheduler": "simple",
    "tiled-redraw-denoise": 0.1,
    "tiled-redraw-traversal": "checkerboard",
    "run-tiled-redraw": False,
    "run-color-match": False,
    "color-match-method": "hm-mkl-hm",
    "color-match-strength": 0.22,
    "run-seedvr2": False,
    "seedvr2-resolution": 4096,
    "seedvr2-max-resolution": 4096,
    "seedvr2-model": "seedvr2_ema_7b_fp16.safetensors",
    "seedvr2-fp8-backend": "auto",
    "seedvr2-color-correction": "lab",
    "run-blend": False,
    "blend-upscale-model": "4x-UltraSharpV2_Lite.pth",
    "blend-refiner-model": None,
    "blend-factor": 0.4,
    "blend-mode": "normal",
    "run-model-upscale": False,
    "model-upscale-model": "4x-UltraSharpV2_Lite.pth",
    "model-upscale-resolution": 4096,
    "run-dlss5": False,
    "dlss5-position": "final",
    "dlss5-intensity": 0.5,
    "dlss5-style": 0,
    "dlss5-tone": 1.5,
    "dlss5-structure": 1.0,
    "dlss5-skin": -1.0,
    "dlss5-auto-mask": True,
    "dlss5-seed": 0,
}

_IDENTITY_EDIT = {
    "sampler": "euler",
    "scheduler": "simple",
    "loras": [],
    "edit-lora": (
        "_internal/krea2/conradlocke-identity-edit__v2.0.0.safetensors"
    ),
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

_BASE_PROFILES: dict[str, dict[int, BaseProfile]] = {
    "moss-image-pornmaster-v2": {
        1: BaseProfile(
            name="moss-image-pornmaster-v2",
            revision=1,
            description="PornMaster MOSS V2 easy T2I 25-step compatibility recipe",
            values={
                **_BASE_VALUES,
                "dit-model": "moss_image/moss-pornmaster__v2-int8_convrot.safetensors",
                "megapixels": 1.0,
                "multiple-of": 16,
                "steps": 25,
                "cfg": 2.5,
                "sampler": "er_sde",
                "scheduler": "simple",
                "loras": [],
            },
        ),
    },
    "moss-image-moody-v2": {
        1: BaseProfile(
            name="moss-image-moody-v2",
            revision=1,
            description="Moody MOSS Mix single-pass compatibility recipe",
            values={
                **_BASE_VALUES,
                "dit-model": "moss_image/moss-moody-mix__v7.2-fp8.safetensors",
                "megapixels": 2.0,
                "multiple-of": 32,
                "steps": 25,
                "cfg": 3.0,
                "sampler": "er_sde",
                "scheduler": "beta",
                "loras": [],
            },
        ),
    },
    "moss-image-sft-two-pass": {
        1: BaseProfile(
            name="moss-image-sft-two-pass",
            revision=1,
            description="Experimental two-pass MOSS V5 ER-SDE with 1.5x latent refinement",
            values={
                **_BASE_VALUES,
                "dit-model": "moss_image_sft",
                "moss-workflow": "two-pass",
                "megapixels": 4.0,
                "multiple-of": 32,
                "steps": 25,
                "cfg": 3.0,
                "sampler": "er_sde",
                "scheduler": "simple",
                "loras": [],
            },
        ),
    },
    "moss-image-sft-dmd": {
        1: BaseProfile(
            name="moss-image-sft-dmd",
            revision=1,
            description="MOSS-Image-SFT distilled with managed LoRA, 8 steps and no CFG",
            values={
                **_BASE_VALUES,
                "dit-model": "moss_image_sft_dmd",
                "megapixels": 1.0,
                "steps": 8,
                "cfg": 1.0,
                "sampler": "euler",
                "scheduler": "moss",
                "loras": [],
            },
        ),
    },
    "moss-image-sft": {
        1: BaseProfile(
            name="moss-image-sft",
            revision=1,
            description="MOSS-Image-SFT with official 50-step Euler/shift-5 defaults",
            values={
                **_BASE_VALUES,
                "dit-model": "moss_image_sft",
                "megapixels": 1.0,
                "steps": 50,
                "cfg": 3.0,
                "sampler": "euler",
                "scheduler": "moss",
                "loras": [],
            },
        ),
    },
    DEFAULT_BASE_PROFILE: {
        1: BaseProfile(
            name=DEFAULT_BASE_PROFILE,
            revision=1,
            description="Krea 2 base generation tuned for the installed model library",
            values=_BASE_VALUES,
        ),
    },
    ORIGINAL_WORKFLOW_BASE_PROFILE: {
        1: BaseProfile(
            name=ORIGINAL_WORKFLOW_BASE_PROFILE,
            revision=1,
            description="Original workflow 1.5 MP base generation",
            values={**_BASE_VALUES, "megapixels": 1.5},
        ),
    },
    VISUAL_RELAY_BASE_PROFILE: {
        1: BaseProfile(
            name=VISUAL_RELAY_BASE_PROFILE,
            revision=1,
            description=(
                "Two-stage visual translation with grounded reference and "
                "depth geometry control"
            ),
            values={
                **_BASE_VALUES,
                "visual-relay-mode": "fast",
                "dit-model": "krea2/krea2-moody-mix__v7.0-bf16.safetensors",
                "loras": [],
            },
        ),
    },
}


def _enhancement(**updates: Any) -> dict[str, Any]:
    return {**_ENHANCEMENT_VALUES, **updates}


_ENHANCEMENT_PRESETS: dict[str, dict[int, EnhancementPreset]] = {
    "model-upscale": {
        1: EnhancementPreset(
            name="model-upscale",
            revision=1,
            label="Model upscale",
            description="Upscale with a dedicated model, without diffusion redraw",
            values=_enhancement(**{"run-model-upscale": True}),
        ),
    },
    "model-upscale-dlss5": {
        1: EnhancementPreset(
            name="model-upscale-dlss5",
            revision=1,
            label="Model upscale + DLSS 5",
            description="Upscale directly to 4K, then enhance with DLSS5NR",
            listed=False,
            values=_enhancement(
                **{
                    "run-model-upscale": True,
                    "run-dlss5": True,
                    "dlss5-intensity": 1.0,
                    "dlss5-tone": 1.0,
                    "dlss5-seed": "generation",
                },
            ),
        ),
        2: EnhancementPreset(
            name="model-upscale-dlss5",
            revision=2,
            label="Model upscale + DLSS 5",
            description="Upscale directly to 4K, then enhance with DLSS5NR",
            listed=False,
            values=_enhancement(
                **{"run-model-upscale": True, "run-dlss5": True},
            ),
        ),
    },
    "base-only": {
        1: EnhancementPreset(
            name="base-only",
            revision=1,
            label="None",
            description="Return the base render without enhancement",
            values=_enhancement(),
        ),
    },
    "seedvr2": {
        1: EnhancementPreset(
            name="seedvr2",
            revision=1,
            label="SeedVR2",
            description="Upscale the base render with SeedVR2",
            values=_enhancement(**{"run-seedvr2": True}),
        ),
    },
    "seedvr2-blend": {
        1: EnhancementPreset(
            name="seedvr2-blend",
            revision=1,
            label="SeedVR2 + Blend",
            description="Upscale with SeedVR2, then blend conventional detail",
            values=_enhancement(
                **{"run-seedvr2": True, "run-blend": True},
            ),
        ),
    },
    "tiled-redraw": {
        1: EnhancementPreset(
            name="tiled-redraw",
            revision=1,
            label="Tiled redraw",
            description="Use the native tiled redraw stage",
            values=_enhancement(**{"run-tiled-redraw": True}),
            listed=False,
        ),
        2: EnhancementPreset(
            name="tiled-redraw",
            revision=2,
            label="Tiled redraw",
            description="Redraw fine detail while preserving the framing",
            values=_enhancement(
                **{
                    "run-tiled-redraw": True,
                    "run-color-match": True,
                },
            ),
            base_profile=ORIGINAL_WORKFLOW_BASE_PROFILE,
        ),
    },
    "tiled-redraw-seedvr2-blend": {
        1: EnhancementPreset(
            name="tiled-redraw-seedvr2-blend",
            revision=1,
            label="Legacy maximum detail",
            description=(
                "Tiled redraw, ColorMatch, SeedVR2, then conventional blend"
            ),
            values=_enhancement(
                **{
                    "run-tiled-redraw": True,
                    "run-color-match": True,
                    "run-seedvr2": True,
                    "run-blend": True,
                },
            ),
            listed=False,
        ),
        2: EnhancementPreset(
            name="tiled-redraw-seedvr2-blend",
            revision=2,
            label="Maximum detail",
            description="Apply the complete high-detail enhancement flow",
            values=_enhancement(
                **{
                    "run-tiled-redraw": True,
                    "run-color-match": True,
                    "run-seedvr2": True,
                    "run-blend": True,
                    # The source workflow bypasses its separate SkinContrast
                    # branch, so only the active Nomos final blend is retained.
                    "blend-refiner-model": "",
                },
            ),
            base_profile=ORIGINAL_WORKFLOW_BASE_PROFILE,
        ),
    },
    "tiled-redraw-color-match": {
        1: EnhancementPreset(
            name="tiled-redraw-color-match",
            revision=1,
            label="Maximum detail",
            description="2x tiled redraw, then ColorMatch",
            values=_enhancement(
                **{
                    "run-tiled-redraw": True,
                    "run-color-match": True,
                },
            ),
            listed=False,
        ),
    },
    # Submitted schema-3 jobs can reference this hidden preset by id. Keep the
    # exact revision until the durable job queue no longer accepts that schema.
    "compat-tiled-redraw-seedvr2-blend": {
        1: EnhancementPreset(
            name="compat-tiled-redraw-seedvr2-blend",
            revision=1,
            label="Legacy tiled redraw + SeedVR2 + Blend",
            description=(
                "Schema-3 compatibility settings without ColorMatch"
            ),
            values=_enhancement(
                **{
                    "run-tiled-redraw": True,
                    "run-seedvr2": True,
                    "run-blend": True,
                },
            ),
            listed=False,
        ),
    },
}

_SERVICE_PROFILES: dict[str, dict[int, ServiceProfile]] = {
    "moss-image-sft-two-pass": {
        1: ServiceProfile(
            name="moss-image-sft-two-pass",
            revision=1,
            description="Experimental two-pass MOSS with shared 4K SeedVR2 and blend",
            base_profile="moss-image-sft-two-pass",
            base_revision=1,
            enhancement_preset="seedvr2-blend",
            enhancement_revision=1,
        ),
    },
    "moss-image-sft-dmd": {
        1: ServiceProfile(
            name="moss-image-sft-dmd",
            revision=1,
            description="Eight-step MOSS distillation without enhancement",
            base_profile="moss-image-sft-dmd",
            base_revision=1,
            enhancement_preset="base-only",
            enhancement_revision=1,
        ),
    },
    "moss-image-sft": {
        1: ServiceProfile(
            name="moss-image-sft",
            revision=1,
            description="MOSS-Image-SFT text/layout generation without enhancement",
            base_profile="moss-image-sft",
            base_revision=1,
            enhancement_preset="base-only",
            enhancement_revision=1,
        ),
    },
    "model-upscale-dlss5": {
        1: ServiceProfile(
            name="model-upscale-dlss5",
            revision=1,
            description="Base generation with direct model upscale and final DLSS5NR",
            base_profile=DEFAULT_BASE_PROFILE,
            base_revision=1,
            enhancement_preset="model-upscale-dlss5",
            enhancement_revision=1,
        ),
        2: ServiceProfile(
            name="model-upscale-dlss5",
            revision=2,
            description="Base generation with direct upscale and bright-natural DLSS5NR",
            base_profile=DEFAULT_BASE_PROFILE,
            base_revision=1,
            enhancement_preset="model-upscale-dlss5",
            enhancement_revision=2,
        ),
    },
    "visual-relay": {
        1: ServiceProfile(
            name="visual-relay",
            revision=1,
            description=(
                "Generate a flat visual source, then translate it into a "
                "target medium with structural control and no enhancement"
            ),
            base_profile=VISUAL_RELAY_BASE_PROFILE,
            base_revision=1,
            enhancement_preset="base-only",
            enhancement_revision=1,
        ),
    },
    "visual-relay-4k": {
        1: ServiceProfile(
            name="visual-relay-4k",
            revision=1,
            description=(
                "Generate a structurally controlled visual translation, then "
                "apply SeedVR2 and the final detail blend"
            ),
            base_profile=VISUAL_RELAY_BASE_PROFILE,
            base_revision=1,
            enhancement_preset="seedvr2-blend",
            enhancement_revision=1,
        ),
    },
    "fast": {
        1: ServiceProfile(
            name="fast",
            revision=1,
            description="Base generation without enhancement",
            base_profile=DEFAULT_BASE_PROFILE,
            base_revision=1,
            enhancement_preset="base-only",
            enhancement_revision=1,
        ),
    },
    "balanced": {
        1: ServiceProfile(
            name="balanced",
            revision=1,
            description="Base generation with SeedVR2 and final detail blend",
            base_profile=DEFAULT_BASE_PROFILE,
            base_revision=1,
            enhancement_preset="seedvr2-blend",
            enhancement_revision=1,
        ),
    },
    "maximum-detail": {
        1: ServiceProfile(
            name="maximum-detail",
            revision=1,
            description=(
                "Base generation with tiled redraw, ColorMatch, SeedVR2, "
                "and final detail blend"
            ),
            base_profile=DEFAULT_BASE_PROFILE,
            base_revision=1,
            enhancement_preset="tiled-redraw-seedvr2-blend",
            enhancement_revision=1,
        ),
        2: ServiceProfile(
            name="maximum-detail",
            revision=2,
            description=(
                "Base generation with 2x tiled redraw and ColorMatch"
            ),
            base_profile=DEFAULT_BASE_PROFILE,
            base_revision=1,
            enhancement_preset="tiled-redraw-color-match",
            enhancement_revision=1,
        ),
        3: ServiceProfile(
            name="maximum-detail",
            revision=3,
            description=(
                "Original 1.5 MP workflow with 2x tiled redraw, ColorMatch, "
                "SeedVR2 to 4096, and final detail blend"
            ),
            base_profile=ORIGINAL_WORKFLOW_BASE_PROFILE,
            base_revision=1,
            enhancement_preset="tiled-redraw-seedvr2-blend",
            enhancement_revision=2,
        ),
    },
}


def _get_revision(
    registry: dict[str, dict[int, Any]],
    kind: str,
    name: str,
    revision: int | None,
) -> Any:
    revisions = registry.get(name)
    if revisions is None:
        choices = ", ".join(sorted(registry))
        raise ValueError(f"unknown {kind} {name!r}; choose one of: {choices}")
    selected = max(revisions) if revision is None else revision
    value = revisions.get(selected)
    if value is None:
        available = ", ".join(str(item) for item in sorted(revisions))
        raise ValueError(
            f"{kind} {name!r} has no revision {selected}; "
            f"available revisions: {available}"
        )
    return value


def enhancement_preset_names() -> tuple[str, ...]:
    return tuple(
        name
        for name in _ENHANCEMENT_PRESETS
        if get_enhancement_preset(name).listed
    )


def service_profile_names() -> tuple[str, ...]:
    return tuple(sorted(_SERVICE_PROFILES))


def get_base_profile(
    name: str,
    revision: int | None = None,
) -> BaseProfile:
    return _get_revision(_BASE_PROFILES, "base profile", name, revision)


def get_enhancement_preset(
    name: str,
    revision: int | None = None,
) -> EnhancementPreset:
    return _get_revision(
        _ENHANCEMENT_PRESETS,
        "enhancement preset",
        name,
        revision,
    )


def get_service_profile(
    name: str,
    revision: int | None = None,
) -> ServiceProfile:
    return _get_revision(_SERVICE_PROFILES, "pipeline profile", name, revision)


def profile_names() -> tuple[str, ...]:
    """Return stable service profile names."""
    return service_profile_names()


def latest_revision(name: str) -> int:
    """Return the newest packaged service profile revision for ``name``."""
    revisions = _SERVICE_PROFILES.get(name)
    if revisions is None:
        get_service_profile(name)
        raise AssertionError("unreachable")
    return max(revisions)


def get_profile(name: str, revision: int | None = None) -> ResolvedProfile:
    """Resolve a service bundle into concrete pipeline settings."""
    service = get_service_profile(name, revision)
    base = get_base_profile(service.base_profile, service.base_revision)
    enhancement = get_enhancement_preset(
        service.enhancement_preset,
        service.enhancement_revision,
    )
    return ResolvedProfile(
        name=service.name,
        revision=service.revision,
        description=service.description,
        values={**base.values, **enhancement.values},
        base_profile=base.name,
        base_revision=base.revision,
        enhancement_preset=enhancement.name,
        enhancement_revision=enhancement.revision,
    )


def resolve_profile(
    name: str,
    revision: int | None = None,
) -> dict[str, Any]:
    """Return a mutable, flat effective service profile mapping."""
    return dict(get_profile(name, revision).values)


def resolve_enhancement_preset(
    name: str,
    revision: int | None = None,
) -> dict[str, Any]:
    """Return a mutable flat enhancement preset mapping."""
    return dict(get_enhancement_preset(name, revision).values)


def enhancement_preset_options() -> list[dict[str, Any]]:
    """Return stable public metadata for the latest enhancement presets."""
    return [
        {
            "id": name,
            "revision": preset.revision,
            "label": preset.label,
            "description": preset.description,
            **(
                {"base_profile": preset.base_profile}
                if preset.base_profile is not None
                else {}
            ),
        }
        for name in enhancement_preset_names()
        for preset in [get_enhancement_preset(name)]
    ]


def validate_identity_edit_profile(
    name: str,
    revision: int | None = None,
) -> None:
    """Reject profiles whose enhancement path cannot run Identity Edit."""
    profile = get_profile(name, revision)
    if profile.values["run-tiled-redraw"]:
        raise ValueError(
            f"pipeline profile {name!r} does not support Identity Edit"
        )


def identity_edit_values() -> dict[str, Any]:
    """Return the packaged Identity Edit layer for inspection."""
    return dict(_IDENTITY_EDIT)


# Width/height must be removed when applying a profile so its 4 MP selector
# wins. Reference paths remain user-owned and are deliberately not managed.
PROFILE_MANAGED_KEYS = frozenset(
    {
        "width",
        "height",
        *{
            key
            for revisions in _BASE_PROFILES.values()
            for profile in revisions.values()
            for key in profile.values
        },
        *{
            key
            for revisions in _ENHANCEMENT_PRESETS.values()
            for preset in revisions.values()
            for key in preset.values
        },
        *_IDENTITY_EDIT.keys(),
    }
)
