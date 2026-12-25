"""Versioned, composable pipeline profiles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .backends.registry import descriptor_for, model_settings
from .backends.base import BackendDescriptor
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


#: The profile keys of a model's refine preset, by ``RefineDefaults`` field.
_REFINE_KEYS = {
    "tiled-redraw-steps": "steps",
    "tiled-redraw-sampler": "sampler",
    "tiled-redraw-scheduler": "scheduler",
    "tiled-redraw-denoise": "denoise",
    "tiled-redraw-upscale-by": "upscale_by",
}


def model_values(descriptor: BackendDescriptor, model: str) -> dict[str, Any]:
    """The profile values that belong to ``model`` (of ``descriptor``'s
    backend): its own sampling preset, prompt adherence strength and default
    LoRAs, and its refine preset when the backend publishes one."""
    refine = descriptor.refine_defaults
    return {
        "dit-model": model,
        **{key: value for key, value in descriptor.sampling_preset().items() if value is not None},
        "prompt-adherence-strength": descriptor.default_prompt_adherence_strength,
        "loras": [{"name": name, "strength": strength} for name, strength in default_loras(model)],
        **({key: getattr(refine, name) for key, name in _REFINE_KEYS.items()} if refine is not None else {}),
    }


_DEFAULT_BUNDLE = default_bundle()
#: The default model's own profile values.
_DEFAULT_MODEL_VALUES = model_values(descriptor_for(_DEFAULT_BUNDLE.backend), _DEFAULT_BUNDLE.model)
#: The default model's first declared visual relay mode.
_DEFAULT_VISUAL_RELAY_MODE = next(iter(descriptor_for(_DEFAULT_BUNDLE.backend).visual_relay_modes))
#: SeedVR2's own defaults.
_SEEDVR2 = SeedVR2Config()
#: Profile keys whose ``WorkflowConfig`` field is not the key spelled with
#: underscores; tests check every key against the CLI option table.
_FIELD_FOR_KEY = {
    "dit-model": "dit_model_name",
    "text-encoder-model": "text_encoder_model_name",
    "vae": "vae_name",
    "sampler": "sampler_name",
    "tiled-redraw-sampler": "tiled_redraw_sampler_name",
    "upscale-model": "upscale_model_name",
    "blend-upscale-model": "blend_upscale_model_name",
    "blend-refiner-model": "blend_refiner_model_name",
    "model-upscale-model": "model_upscale_name",
}
#: The prefix of the profile keys that set ``WorkflowConfig.seedvr2``.
_SEEDVR2_PREFIX = "seedvr2-"
#: SeedVR2 profile keys whose ``SeedVR2Config`` field is not the rest of the
#: key spelled with underscores.
_SEEDVR2_FIELD_FOR_KEY = {"seedvr2-model": "dit_model"}


def profile_field(key: str) -> str:
    """The ``WorkflowConfig`` field a profile ``key`` sets, as
    ``seedvr2.<field>`` for a SeedVR2 setting."""
    if key.startswith(_SEEDVR2_PREFIX):
        name = _SEEDVR2_FIELD_FOR_KEY.get(key, key.removeprefix(_SEEDVR2_PREFIX).replace("-", "_"))
        return f"seedvr2.{name}"
    return _FIELD_FOR_KEY.get(key, key.replace("-", "_"))


def _defaults(*keys: str) -> dict[str, Any]:
    """The generic pipeline defaults for the profile ``keys``."""
    return {key: PIPELINE_DEFAULTS[profile_field(key)] for key in keys}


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
    base_profile: str
    base_revision: int
    enhancement_preset: str
    enhancement_revision: int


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
    **_DEFAULT_MODEL_VALUES,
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
    **_defaults(
        "visual-relay-mode",
        "visual-relay-source-prefix",
        "visual-relay-target-prefix",
    ),
}

_ENHANCEMENT_VALUES = {
    **_defaults("upscale-model"),
    # The default model's refine preset; a profile's base model, and a job
    # refining with another model, take that model's preset instead.
    **{key: _DEFAULT_MODEL_VALUES[key] for key in _REFINE_KEYS},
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

#: Model settings and the edit prompt prefix, shared by every profile; a
#: model's reference mode declares the sampling and adapters it needs.
_GROUNDED_EDIT = {
    **{setting.option: setting.default for setting in model_settings().values()},
    # None prepends the reference mode's own prefix.
    "edit-prompt-prefix": None,
}

_BASE_PROFILES: dict[str, BaseProfile] = {
    DEFAULT_BASE_PROFILE: BaseProfile(
        name=DEFAULT_BASE_PROFILE,
        revision=1,
        description="Default-bundle base generation tuned for the installed model library",
        values=_BASE_VALUES,
    ),
    ORIGINAL_WORKFLOW_BASE_PROFILE: BaseProfile(
        name=ORIGINAL_WORKFLOW_BASE_PROFILE,
        revision=1,
        description="Original workflow 1.5 MP base generation",
        values={**_BASE_VALUES, "megapixels": 1.5},
    ),
    VISUAL_RELAY_BASE_PROFILE: BaseProfile(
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
}


def _enhancement(**updates: Any) -> dict[str, Any]:
    return {**_ENHANCEMENT_VALUES, **updates}


_ENHANCEMENT_PRESETS: dict[str, EnhancementPreset] = {
    "model-upscale": EnhancementPreset(
        name="model-upscale",
        revision=1,
        label="Model upscale",
        description="Upscale with a dedicated model, without diffusion redraw",
        values=_enhancement(**{"run-model-upscale": True}),
    ),
    BASE_ONLY_PRESET: EnhancementPreset(
        name=BASE_ONLY_PRESET,
        revision=1,
        label="None",
        description="Return the base render without enhancement",
        values=_enhancement(),
    ),
    "seedvr2": EnhancementPreset(
        name="seedvr2",
        revision=1,
        label="SeedVR2",
        description="Upscale the base render with SeedVR2",
        values=_enhancement(**{"run-seedvr2": True}),
    ),
    "seedvr2-blend": EnhancementPreset(
        name="seedvr2-blend",
        revision=1,
        label="SeedVR2 + Blend",
        description="Upscale with SeedVR2, then blend conventional detail",
        values=_enhancement(
            **{"run-seedvr2": True, "run-blend": True},
        ),
    ),
    "tiled-redraw": EnhancementPreset(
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
    "tiled-redraw-seedvr2-blend": EnhancementPreset(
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
}

_SERVICE_PROFILES: dict[str, ServiceProfile] = {
    "visual-relay": ServiceProfile(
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
    "visual-relay-4k": ServiceProfile(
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
    "fast": ServiceProfile(
        name="fast",
        revision=1,
        description="Base generation without enhancement",
        base_profile=DEFAULT_BASE_PROFILE,
        base_revision=1,
        enhancement_preset=BASE_ONLY_PRESET,
        enhancement_revision=1,
    ),
    "balanced": ServiceProfile(
        name="balanced",
        revision=1,
        description="Base generation with SeedVR2 and final detail blend",
        base_profile=DEFAULT_BASE_PROFILE,
        base_revision=1,
        enhancement_preset="seedvr2-blend",
        enhancement_revision=1,
    ),
    "maximum-detail": ServiceProfile(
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
}


def _bundle_profiles() -> None:
    """Every other declared bundle gets a profile named after it: its own
    models and sampling preset at native size, without enhancement."""
    for bundle in declared_bundles():
        if bundle.default:
            continue
        if bundle.bundle_id in _BASE_PROFILES or bundle.bundle_id in _SERVICE_PROFILES:
            raise ValueError(f"bundle {bundle.bundle_id!r} collides with a profile name")
        _BASE_PROFILES[bundle.bundle_id] = BaseProfile(
            name=bundle.bundle_id,
            revision=1,
            description=f"{bundle.name} with its own sampling preset",
            values={
                **_BASE_VALUES,
                **model_values(descriptor_for(bundle.backend), bundle.model),
                "megapixels": 1.0,
            },
        )
        _SERVICE_PROFILES[bundle.bundle_id] = ServiceProfile(
            name=bundle.bundle_id,
            revision=1,
            description=f"{bundle.name} without enhancement",
            base_profile=bundle.bundle_id,
            base_revision=1,
            enhancement_preset=BASE_ONLY_PRESET,
            enhancement_revision=1,
        )


_bundle_profiles()


def _get_revision(
    registry: dict[str, Any],
    kind: str,
    name: str,
    revision: int | None,
) -> Any:
    """``name``'s packaged entry; a stored ``revision`` must be its own."""
    value = registry.get(name)
    if value is None:
        choices = ", ".join(sorted(registry))
        raise ValueError(f"unknown {kind} {name!r}; choose one of: {choices}")
    if revision is not None and revision != value.revision:
        raise ValueError(f"{kind} {name!r} is at revision {value.revision}, not {revision}")
    return value


def enhancement_preset_names() -> tuple[str, ...]:
    return tuple(_ENHANCEMENT_PRESETS)


def profile_names() -> tuple[str, ...]:
    """The packaged service profile names, sorted."""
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


def latest_revision(name: str) -> int:
    """Return the newest packaged service profile revision for ``name``."""
    return get_service_profile(name).revision


def get_profile(name: str, revision: int | None = None) -> ResolvedProfile:
    """Resolve a service bundle into concrete pipeline settings."""
    service = get_service_profile(name, revision)
    base = get_base_profile(service.base_profile, service.base_revision)
    enhancement = get_enhancement_preset(
        service.enhancement_preset,
        service.enhancement_revision,
    )
    # The base profile's model keeps its own refine preset.
    model_refine = {key: base.values[key] for key in _REFINE_KEYS if key in base.values}
    return ResolvedProfile(
        name=service.name,
        revision=service.revision,
        description=service.description,
        values={**base.values, **enhancement.values, **model_refine},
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
            for profile in _BASE_PROFILES.values()
            for key in profile.values
        },
        *{
            key
            for preset in _ENHANCEMENT_PRESETS.values()
            for key in preset.values
        },
        *_GROUNDED_EDIT.keys(),
    }
)
