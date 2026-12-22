"""Versioned, composable pipeline profiles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .backends.registry import descriptor_for
from .backends.base import EDIT_GROUNDING_PX, BackendDescriptor
from .bundles import declared_bundles, default_bundle, default_loras
from .visual_relay import (
    DEFAULT_GROUNDING_SYSTEM_PROMPT,
    DEFAULT_SOURCE_PREFIX,
    DEFAULT_TARGET_PREFIX,
)

CONFIG_SCHEMA = 5
DEFAULT_BASE_PROFILE = "default"
ORIGINAL_WORKFLOW_BASE_PROFILE = "original-1.5mp"
VISUAL_RELAY_BASE_PROFILE = "visual-relay"
DEFAULT_ENHANCEMENT_PRESET = "seedvr2-blend"
DEFAULT_PROFILE = "balanced"
DEFAULT_PROFILE_REVISION = 1


def _sampling(descriptor: BackendDescriptor, model: str) -> dict[str, Any]:
    """Base-profile sampling values taken from ``model``'s own preset."""
    return {"dit-model": model, **descriptor.sampling_preset(model)}


_DEFAULT_BUNDLE = default_bundle()
#: The default model's own refine preset.
_DEFAULT_REFINE = descriptor_for(_DEFAULT_BUNDLE.backend).refine_defaults
#: The default model's first declared visual relay mode.
_DEFAULT_VISUAL_RELAY_MODE = next(iter(descriptor_for(_DEFAULT_BUNDLE.backend).visual_relay_modes))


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
    "acceleration-mode": "standard",
    "workflow": "standard",
    "prompt-style": "off",
    "prompt-prefix": "",
    **_sampling(descriptor_for(_DEFAULT_BUNDLE.backend), _DEFAULT_BUNDLE.model),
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
    "text-encoder-model": _DEFAULT_BUNDLE.component("text_encoder").name,
    "vae": _DEFAULT_BUNDLE.component("vae").name,
    "fp8-backend": "auto",
    "int8-backend": "auto",
    "loras": [{"name": name, "strength": strength} for name, strength in default_loras(_DEFAULT_BUNDLE.model)],
    "visual-relay-mode": "off",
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
    # The default model's refine preset; a job refining with another model
    # takes that model's preset instead.
    "tiled-redraw-upscale-by": _DEFAULT_REFINE.upscale_by,
    "tiled-redraw-steps": _DEFAULT_REFINE.steps,
    "tiled-redraw-sampler": _DEFAULT_REFINE.sampler,
    "tiled-redraw-scheduler": _DEFAULT_REFINE.scheduler,
    "tiled-redraw-denoise": _DEFAULT_REFINE.denoise,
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

DEFAULT_EDIT_PROMPT_PREFIX = (
    "Use only the reference person's facial identity for the main female character"
)

#: Grounded-edit tunables shared by every profile; a model's reference mode
#: declares the sampling and adapters it needs.
_GROUNDED_EDIT = {
    "edit-subject-boost": 1.0,
    "edit-scene-boost": 1.0,
    "edit-grounding-px": EDIT_GROUNDING_PX,
    "edit-system-prompt": "",
    "edit-prompt-prefix": DEFAULT_EDIT_PROMPT_PREFIX,
}

_BASE_PROFILES: dict[str, dict[int, BaseProfile]] = {
    DEFAULT_BASE_PROFILE: {
        1: BaseProfile(
            name=DEFAULT_BASE_PROFILE,
            revision=1,
            description="Default-bundle base generation tuned for the installed model library",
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
                "visual-relay-mode": _DEFAULT_VISUAL_RELAY_MODE,
                "dit-model": _DEFAULT_BUNDLE.model,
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
}

_SERVICE_PROFILES: dict[str, dict[int, ServiceProfile]] = {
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


def _bundle_profiles() -> None:
    """Every other declared bundle gets a profile named after it: its own
    models and sampling preset at native size, without enhancement."""
    for bundle in declared_bundles():
        if bundle.default:
            continue
        if bundle.bundle_id in _BASE_PROFILES or bundle.bundle_id in _SERVICE_PROFILES:
            raise ValueError(f"bundle {bundle.bundle_id!r} collides with a profile name")
        _BASE_PROFILES[bundle.bundle_id] = {
            1: BaseProfile(
                name=bundle.bundle_id,
                revision=1,
                description=f"{bundle.name} with its own sampling preset",
                values={
                    **_BASE_VALUES,
                    **_sampling(descriptor_for(bundle.backend), bundle.model),
                    "megapixels": 1.0,
                    "loras": [{"name": name, "strength": strength} for name, strength in default_loras(bundle.model)],
                },
            ),
        }
        _SERVICE_PROFILES[bundle.bundle_id] = {
            1: ServiceProfile(
                name=bundle.bundle_id,
                revision=1,
                description=f"{bundle.name} without enhancement",
                base_profile=bundle.bundle_id,
                base_revision=1,
                enhancement_preset="base-only",
                enhancement_revision=1,
            ),
        }


_bundle_profiles()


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
    return tuple(_ENHANCEMENT_PRESETS)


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


def grounded_edit_values() -> dict[str, Any]:
    """Return the grounded-edit tunables every profile applies."""
    return dict(_GROUNDED_EDIT)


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
        *_GROUNDED_EDIT.keys(),
    }
)
