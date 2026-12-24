"""Versioned, composable pipeline profiles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .backends.registry import descriptor_for
from .backends.base import EDIT_GROUNDING_PX, BackendDescriptor
from .bundles import declared_bundles, default_bundle, default_loras
from .defaults import PIPELINE_DEFAULTS
from .limits import BASE_ONLY_PRESET
from .seedvr2 import SeedVR2Config

CONFIG_SCHEMA = 6
DEFAULT_BASE_PROFILE = "default"
ORIGINAL_WORKFLOW_BASE_PROFILE = "original-1.5mp"
VISUAL_RELAY_BASE_PROFILE = "visual-relay"
DEFAULT_ENHANCEMENT_PRESET = "seedvr2-blend"
DEFAULT_PROFILE = "balanced"
DEFAULT_PROFILE_REVISION = 1


def _sampling(descriptor: BackendDescriptor, model: str) -> dict[str, Any]:
    """Base-profile sampling values taken from ``model``'s own preset."""
    return {
        "dit-model": model,
        **descriptor.sampling_preset(),
        "prompt-adherence-strength": descriptor.default_prompt_adherence_strength,
    }


_DEFAULT_BUNDLE = default_bundle()
#: The default model's own refine preset.
_DEFAULT_REFINE = descriptor_for(_DEFAULT_BUNDLE.backend).refine_defaults
#: The default model's first declared visual relay mode.
_DEFAULT_VISUAL_RELAY_MODE = next(iter(descriptor_for(_DEFAULT_BUNDLE.backend).visual_relay_modes))
#: SeedVR2's own defaults.
_SEEDVR2 = SeedVR2Config()
#: Profile keys whose ``WorkflowConfig`` field is not the key spelled with
#: underscores; tests check every key against the CLI option table.
_FIELD_FOR_KEY = {
    "upscale-model": "upscale_model_name",
    "blend-upscale-model": "blend_upscale_model_name",
    "blend-refiner-model": "blend_refiner_model_name",
    "model-upscale-model": "model_upscale_name",
}


def _field(key: str) -> str:
    """The ``WorkflowConfig`` field a profile ``key`` sets."""
    return _FIELD_FOR_KEY.get(key, key.replace("-", "_"))


def _defaults(*keys: str) -> dict[str, Any]:
    """The generic pipeline defaults for the profile ``keys``."""
    return {key: PIPELINE_DEFAULTS[_field(key)] for key in keys}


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
    **_defaults(
        "aspect-ratio",
        "megapixels",
        "multiple-of",
        "acceleration-mode",
        "workflow",
        "prompt-style",
        "prompt-prefix",
    ),
    **_sampling(descriptor_for(_DEFAULT_BUNDLE.backend), _DEFAULT_BUNDLE.model),
    **_defaults(
        "seed-variance-strength",
        "seed-variance-percent",
        "seed-variance-distribution",
        "seed-variance-granularity",
        "seed-variance-mask-percent",
        "seed-variance-mask-starts-at",
        "prompt-adherence-text-scale",
        "negative-guidance-strength",
        "negative-guidance-steps",
    ),
    "text-encoder-model": _DEFAULT_BUNDLE.component("text_encoder").name,
    "vae": _DEFAULT_BUNDLE.component("vae").name,
    **_defaults("fp8-backend", "int8-backend"),
    "loras": [{"name": name, "strength": strength} for name, strength in default_loras(_DEFAULT_BUNDLE.model)],
    **_defaults(
        "visual-relay-mode",
        "visual-relay-source-prefix",
        "visual-relay-target-prefix",
        "visual-relay-source-longest-side",
        "visual-relay-grounding-px",
        "visual-relay-grounding-system-prompt",
        "visual-relay-depth-strength",
        "visual-relay-clean-reference-boost",
    ),
}

_ENHANCEMENT_VALUES = {
    **_defaults("upscale-model"),
    # The default model's refine preset; a job refining with another model
    # takes that model's preset instead.
    "tiled-redraw-upscale-by": _DEFAULT_REFINE.upscale_by,
    "tiled-redraw-steps": _DEFAULT_REFINE.steps,
    "tiled-redraw-sampler": _DEFAULT_REFINE.sampler,
    "tiled-redraw-scheduler": _DEFAULT_REFINE.scheduler,
    "tiled-redraw-denoise": _DEFAULT_REFINE.denoise,
    **_defaults(
        "tiled-redraw-traversal",
        "run-tiled-redraw",
        "run-color-match",
        "color-match-method",
        "color-match-strength",
    ),
    # Off here, unlike WorkflowConfig: each preset enables its own stages.
    "run-seedvr2": False,
    "seedvr2-resolution": _SEEDVR2.resolution,
    "seedvr2-max-resolution": _SEEDVR2.max_resolution,
    "seedvr2-model": _SEEDVR2.dit_model,
    "seedvr2-fp8-backend": _SEEDVR2.fp8_backend,
    "seedvr2-color-correction": _SEEDVR2.color_correction,
    "run-blend": False,
    **_defaults(
        "blend-upscale-model",
        "blend-refiner-model",
        "blend-factor",
        "blend-mode",
        "run-model-upscale",
        "model-upscale-model",
        "model-upscale-resolution",
        "run-dlss5",
        "dlss5-position",
        "dlss5-intensity",
        "dlss5-style",
        "dlss5-tone",
        "dlss5-structure",
        "dlss5-skin",
        "dlss5-auto-mask",
        "dlss5-seed",
    ),
}

#: Every enhancement stage setting a preset may set.
ENHANCEMENT_SETTING_KEYS = frozenset(_ENHANCEMENT_VALUES)

#: Grounded-edit tunables shared by every profile; a model's reference mode
#: declares the sampling and adapters it needs.
_GROUNDED_EDIT = {
    **_defaults("edit-subject-boost", "edit-scene-boost"),
    "edit-grounding-px": EDIT_GROUNDING_PX,
    **_defaults("edit-system-prompt"),
    # None prepends the reference mode's own prefix.
    "edit-prompt-prefix": None,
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
                "prompt-adherence-strength": 0.0,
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
    BASE_ONLY_PRESET: {
        1: EnhancementPreset(
            name=BASE_ONLY_PRESET,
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
            enhancement_preset=BASE_ONLY_PRESET,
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
            enhancement_preset=BASE_ONLY_PRESET,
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
                enhancement_preset=BASE_ONLY_PRESET,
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
