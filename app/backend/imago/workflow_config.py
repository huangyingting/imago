"""The workflow configuration: every setting a render, its enhancements and
the service read, with the defaults the profiles and presets resolve to."""

from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, Optional, Sequence

import torch

from .limits import MAX_PROMPT_LENGTH
from .model_layout import SEEDVR2_DIR
from . import dlss5, final_cleanup, loaders, resolution, restoration, tonal_balance
from .defaults import PIPELINE_DEFAULTS
from .image_output import DEFAULT_OUTPUT_FORMAT
from .profiles import CONFIG_SCHEMA, DEFAULT_ENHANCEMENT_PRESET, DEFAULT_PROFILE, DEFAULT_PROFILE_REVISION
from .seedvr2 import SeedVR2Config
from .bundles import backend_for_model, default_bundle
from .backends.base import BACKEND_TOGGLES, FEATURE_SETTINGS
from .backends.registry import descriptor_for, expansion_prompt, model_settings as declared_model_settings
from .prompt_styles import (
    apply_prompt_negative_append,
    apply_prompt_style,
    resolve_structured_style,
)

if TYPE_CHECKING:
    from .backends.base import BackendDescriptor, ReferenceMode


#: The model compute precisions a configuration may name, by name.
DTYPES: dict[str, torch.dtype] = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}

#: Prompt used when no direct prompt or batch source is given.
DEFAULT_PROMPT = (
    "A moody cinematic portrait of a red fox in a misty pine forest at dawn, "
    "volumetric god rays, shallow depth of field, 85mm lens, rich film grain"
)


@dataclass(frozen=True)
class LoraTriggerBucket:
    """Ordered automatic prompt triggers owned by one LoRA."""

    name: str
    triggers: tuple[str, ...] = ()


def assemble_effective_prompt(
    user_prompt: str,
    buckets: tuple[LoraTriggerBucket, ...],
) -> str:
    """Prepend stable-deduplicated automatic triggers to the user prompt."""

    prompt = user_prompt.strip()
    seen: set[str] = set()
    triggers: list[str] = []
    for bucket in buckets:
        for trigger in bucket.triggers:
            if trigger not in seen:
                seen.add(trigger)
                triggers.append(trigger)
    parts = [*triggers]
    if prompt:
        parts.append(prompt)
    effective = ", ".join(parts)
    if len(effective) > MAX_PROMPT_LENGTH:
        raise ValueError(
            f"effective prompt must be at most {MAX_PROMPT_LENGTH} characters"
        )
    return effective


def _default_component(role: str) -> str:

    bundle = default_bundle()
    return bundle.model if role == "dit" else bundle.component(role).name


def _default_expansion_instructions() -> str:
    """The expanding model's declared instructions ("" when none can expand)."""

    declared = expansion_prompt()
    return declared.text if declared is not None else ""


def _default_sampling(key: str) -> Any:
    """The default bundle's own sampling preset value for ``key``."""

    bundle = default_bundle()
    return descriptor_for(bundle.backend).sampling_preset()[key]


def _default_prompt_adherence() -> float:
    """The default bundle's own prompt adherence strength."""

    return descriptor_for(default_bundle().backend).default_prompt_adherence_strength


def _default_refine(key: str) -> Any:
    """The default bundle's refine preset value for ``key``."""

    return getattr(descriptor_for(default_bundle().backend).refine_defaults, key)


@dataclass
class WorkflowConfig:
    """Configuration for every standalone pipeline stage."""

    # --- profile provenance ---
    config_schema: int = CONFIG_SCHEMA
    pipeline_profile: str = DEFAULT_PROFILE
    profile_revision: int = DEFAULT_PROFILE_REVISION
    enhancement_preset: str = DEFAULT_ENHANCEMENT_PRESET
    enhancement_revision: int = 1
    default_recipe_id: str = "default"

    # --- prompt ---
    prompt: Optional[str] = None
    draft: bool = False
    promote_job_id: str | None = None
    promote_image: str | None = None
    job_id: str | None = None
    negative_prompt: str = ""
    prompt_style: str = PIPELINE_DEFAULTS["prompt_style"]
    prompt_prefix: str = PIPELINE_DEFAULTS["prompt_prefix"]
    prompt_theme: Optional[str] = None
    prompt_index: Optional[int] = None
    prompt_seed: Optional[int] = None
    # The vision-language model's declared expansion instructions.
    theme_system_prompt: str = field(default_factory=_default_expansion_instructions)

    # --- models ---
    model_root: str = loaders.DEFAULT_MODEL_ROOT
    # The declared default bundle (infra/models.yml) supplies every default model.
    dit_model_name: str = field(default_factory=lambda: _default_component("dit"))
    text_encoder_model_name: str = field(default_factory=lambda: _default_component("text_encoder"))
    vae_name: str = field(default_factory=lambda: _default_component("vae"))
    decode_vae_name: str | None = None
    # Backend toggles (``BACKEND_TOGGLES``), defaulting as they declare.
    vae_degrid: bool = FEATURE_SETTINGS["vae_degrid"].default
    magic_prompt: bool = FEATURE_SETTINGS["magic_prompt"].default
    snapback: bool = FEATURE_SETTINGS["snapback"].default
    # A model's default LoRAs are its bundle's (bundles.default_loras), applied
    # by the profile or config that selects it, never to another model.
    loras: list[tuple[str, float]] = field(default_factory=list)
    lora_trigger_buckets: tuple[LoraTriggerBucket, ...] = ()
    upscale_model_name: str = PIPELINE_DEFAULTS["upscale_model_name"]
    blend_upscale_model_name: str = PIPELINE_DEFAULTS["blend_upscale_model_name"]
    blend_refiner_model_name: str | None = PIPELINE_DEFAULTS["blend_refiner_model_name"]
    model_upscale_name: str = PIPELINE_DEFAULTS["model_upscale_name"]
    model_upscale_resolution: int = PIPELINE_DEFAULTS["model_upscale_resolution"]
    run_model_upscale: bool = PIPELINE_DEFAULTS["run_model_upscale"]
    run_dlss5: bool = PIPELINE_DEFAULTS["run_dlss5"]
    dlss5_position: str = PIPELINE_DEFAULTS["dlss5_position"]
    dlss5_intensity: float = PIPELINE_DEFAULTS["dlss5_intensity"]
    dlss5_style: int = PIPELINE_DEFAULTS["dlss5_style"]
    dlss5_tone: float = PIPELINE_DEFAULTS["dlss5_tone"]
    dlss5_structure: float = PIPELINE_DEFAULTS["dlss5_structure"]
    dlss5_skin: float = PIPELINE_DEFAULTS["dlss5_skin"]
    dlss5_auto_mask: bool = PIPELINE_DEFAULTS["dlss5_auto_mask"]
    dlss5_seed: int | Literal["generation"] = PIPELINE_DEFAULTS["dlss5_seed"]

    # --- visual relay ---
    visual_relay_mode: str = PIPELINE_DEFAULTS["visual_relay_mode"]
    visual_relay_source_prefix: str = PIPELINE_DEFAULTS["visual_relay_source_prefix"]
    visual_relay_target_prefix: str = PIPELINE_DEFAULTS["visual_relay_target_prefix"]

    # --- reference images ---
    #: One of the selected model's reference modes, or ``None``.
    reference_mode: str | None = None
    #: ``(role, path, id)`` per image, in order within each role.
    references: tuple[tuple[str, str, str], ...] = ()
    reference_strength: float = 1.0
    reference_variant: str = ""
    #: Resolution references are encoded at (source-canvas modes).
    reference_resolution: int | None = None
    #: Render at the source image's size (source-canvas modes).
    reference_source_size: bool = False
    #: Optional grayscale brush mask composited over the base edit output.
    edit_mask_path: str | None = None

    # --- resolution ---
    aspect_ratio: str = PIPELINE_DEFAULTS["aspect_ratio"]
    megapixels: float = PIPELINE_DEFAULTS["megapixels"]
    multiple_of: int = PIPELINE_DEFAULTS["multiple_of"]
    batch_size: int = 1
    width: Optional[int] = None
    height: Optional[int] = None

    # --- base sampling ---
    seed: int = 1099257494857840
    acceleration_mode: str = PIPELINE_DEFAULTS["acceleration_mode"]
    workflow: str = PIPELINE_DEFAULTS["workflow"]
    # Sampling and refine defaults are the default model's own presets.
    steps: int = field(default_factory=lambda: _default_sampling("steps"))
    cfg: float = field(default_factory=lambda: _default_sampling("cfg"))
    sampler_name: str = field(default_factory=lambda: _default_sampling("sampler"))
    scheduler: str = field(default_factory=lambda: _default_sampling("scheduler"))

    # --- conditioning enhancers ---
    seed_variance_strength: float = PIPELINE_DEFAULTS["seed_variance_strength"]
    seed_variance_percent: float = PIPELINE_DEFAULTS["seed_variance_percent"]
    seed_variance_distribution: str = PIPELINE_DEFAULTS["seed_variance_distribution"]
    seed_variance_granularity: str = PIPELINE_DEFAULTS["seed_variance_granularity"]
    seed_variance_mask_percent: float = PIPELINE_DEFAULTS["seed_variance_mask_percent"]
    seed_variance_mask_starts_at: str = PIPELINE_DEFAULTS["seed_variance_mask_starts_at"]
    prompt_adherence_strength: float = field(default_factory=_default_prompt_adherence)
    prompt_adherence_text_scale: float = PIPELINE_DEFAULTS["prompt_adherence_text_scale"]
    negative_guidance_strength: float = PIPELINE_DEFAULTS["negative_guidance_strength"]
    negative_guidance_steps: int = PIPELINE_DEFAULTS["negative_guidance_steps"]

    # --- model settings and grounded edit ---
    #: Every declared model setting's value as ``(name, value)`` pairs
    #: (``ModelSetting``; read with :meth:`setting`).
    model_settings: tuple[tuple[str, Any], ...] = field(
        default_factory=lambda: tuple((name, item.default) for name, item in declared_model_settings().items()),
    )
    # None prepends the reference mode's own prefix; "" prepends none.
    edit_prompt_prefix: str | None = None

    # --- tiled diffusion upscale ---
    tiled_redraw_model_name: str | None = None
    tiled_redraw_loras: tuple[tuple[str, float], ...] = ()
    tiled_redraw_seed: int = 82616517812345
    tiled_redraw_steps: int = field(default_factory=lambda: _default_refine("steps"))
    tiled_redraw_cfg: float = field(default_factory=lambda: _default_refine("cfg"))
    tiled_redraw_sampler_name: str = field(default_factory=lambda: _default_refine("sampler"))
    tiled_redraw_scheduler: str = field(default_factory=lambda: _default_refine("scheduler"))
    tiled_redraw_denoise: float = field(default_factory=lambda: _default_refine("denoise"))
    tiled_redraw_upscale_by: float = field(default_factory=lambda: _default_refine("upscale_by"))
    tiled_redraw_traversal: str = PIPELINE_DEFAULTS["tiled_redraw_traversal"]

    # --- color match ---
    color_match_method: str = PIPELINE_DEFAULTS["color_match_method"]
    color_match_strength: float = PIPELINE_DEFAULTS["color_match_strength"]
    run_color_match: bool = PIPELINE_DEFAULTS["run_color_match"]

    # --- SeedVR2 ---
    seedvr2: SeedVR2Config = field(default_factory=SeedVR2Config)

    # --- final blend ---
    blend_factor: float = PIPELINE_DEFAULTS["blend_factor"]
    blend_mode: str = PIPELINE_DEFAULTS["blend_mode"]

    # --- edge-aware final cleanup ---
    run_final_cleanup: bool = False
    final_cleanup_strength: float = final_cleanup.DEFAULT_STRENGTH

    # --- selectable final restoration ---
    restoration_mode: str = restoration.DEFAULT_MODE
    restoration_strength: float = restoration.DEFAULT_STRENGTH

    # --- final tonal balance ---
    run_tonal_balance: bool = False
    tonal_balance_black_percentile: float = (
        tonal_balance.DEFAULT_BLACK_PERCENTILE
    )
    tonal_balance_white_percentile: float = (
        tonal_balance.DEFAULT_WHITE_PERCENTILE
    )
    tonal_balance_neutral_strength: float = (
        tonal_balance.DEFAULT_NEUTRAL_STRENGTH
    )

    # --- image output ---
    state_dir: str = "state"
    output_dir: str = "media/source"
    job_output_dir: str = "media/jobs"
    filename: str = "%time"
    subdir: str = "%hostname"
    extension: str = DEFAULT_OUTPUT_FORMAT
    quality: int = 100
    time_format: str = "%Y-%m-%d-%H%M%S"
    save_intermediates: bool = False

    # --- local HTTP service ---
    service_mode: bool = False
    api_host: str = "127.0.0.1"
    api_port: int = 8787
    mcp_enabled: bool = True
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8790
    database_url: str | None = None
    storage_config: dict[str, Any] = field(default_factory=dict)
    auth_config: dict[str, Any] = field(default_factory=dict)

    # --- stage toggles / runtime ---
    run_tiled_redraw: bool = PIPELINE_DEFAULTS["run_tiled_redraw"]
    # On, as in the default enhancement preset; the profiles' shared
    # enhancement values leave them off for each preset to enable.
    run_seedvr2: bool = True
    run_blend: bool = True
    save: bool = True
    device: str = "cuda"
    dtype: torch.dtype = torch.bfloat16
    fp8_backend: str = PIPELINE_DEFAULTS["fp8_backend"]
    int8_backend: str = PIPELINE_DEFAULTS["int8_backend"]

    def resolve_user_prompt(self) -> str:
        return (
            self.prompt if self.prompt is not None else DEFAULT_PROMPT
        ).strip()

    def resolve_edit_prompt_prefix(self) -> str:
        """The prefix the selected reference mode prepends ("" for none)."""
        mode = self.reference_spec()
        if mode is None or not mode.prompt_prefix:
            return ""
        prefix = mode.prompt_prefix if self.edit_prompt_prefix is None else self.edit_prompt_prefix
        return prefix.strip()

    def apply_edit_prompt_prefix(self, prompt: str) -> str:
        prefix = self.resolve_edit_prompt_prefix()
        if (
            not prefix
            or prompt.lstrip().casefold().startswith(prefix.casefold())
        ):
            return prompt
        separator = "" if prefix.endswith((".", "!", "?", ":", ";")) else "."
        return f"{prefix}{separator} {prompt.lstrip()}".rstrip()

    def _backend_descriptor(self) -> BackendDescriptor | None:
        if not self.dit_model_name:
            return None
        try:
            return descriptor_for(
                backend_for_model(self.model_root, self.dit_model_name)
            )
        except (FileNotFoundError, KeyError, ValueError):
            return None

    def resolve_effective_prompt(self) -> str:
        mode = self.reference_spec()
        user_prompt = self.resolve_user_prompt()
        # A mode that declares its own prompt renders with it when the
        # request gives none.
        if not user_prompt and mode is not None and mode.default_prompt:
            user_prompt = mode.default_prompt
        effective = assemble_effective_prompt(
            user_prompt,
            self.resolve_lora_trigger_buckets(),
        )
        # A prompt that instructs an operation on the source takes no style.
        if mode is None or not mode.instructs:
            descriptor = self._backend_descriptor()
            if descriptor is not None and descriptor.prompt_style_formatter and mode is None:
                # A toggle that rewrites the raw prompt first leaves a
                # structured style to the backend, which applies it afterwards.
                if not (
                    resolve_structured_style(self.prompt_style) is not None
                    and any(
                        FEATURE_SETTINGS[name].styles_prompt and getattr(self, name) and descriptor.takes(name)
                        for name in BACKEND_TOGGLES
                    )
                ):
                    effective = descriptor.format_prompt_style(
                        effective,
                        self.prompt_style,
                        self.prompt_prefix,
                    )
            else:
                effective = apply_prompt_style(
                    effective,
                    self.prompt_style,
                    self.prompt_prefix,
                )
        effective = self.apply_edit_prompt_prefix(effective)
        if len(effective) > MAX_PROMPT_LENGTH:
            raise ValueError(
                f"effective prompt must be at most "
                f"{MAX_PROMPT_LENGTH} characters"
            )
        return effective

    def resolve_effective_negative_prompt(
        self,
        base_negative: str | None = None,
        *,
        cfg_scale: float | None = None,
        negative_guidance_strength: float | None = None,
    ) -> str:
        """Negative prompt with any style-level negative terms appended.

        Style negative terms are only appended when the render actually uses
        negative conditioning (``cfg != 1.0`` or positive negative guidance)
        and does not instruct an edit of the source, so CFG-free models and
        distilled programs stay untouched.
        """
        negative = self.negative_prompt if base_negative is None else base_negative
        mode = self.reference_spec()
        if mode is not None and mode.instructs:
            return negative
        effective_cfg = self.cfg if cfg_scale is None else cfg_scale
        effective_neg_guidance = (
            self.negative_guidance_strength
            if negative_guidance_strength is None
            else negative_guidance_strength
        )
        if float(effective_cfg) == 1.0 and float(effective_neg_guidance) <= 0.0:
            return negative
        return apply_prompt_negative_append(negative, self.prompt_style)

    def resolve_size(self) -> tuple[int, int]:
        if self.width and self.height:
            return self.width, self.height
        return resolution.resolve_dimensions(
            self.aspect_ratio,
            self.megapixels,
            self.multiple_of,
        )

    def resolve_loras(self) -> list[tuple[str, float]]:
        return [
            (name, strength)
            for name, strength in self.loras
            if strength
        ]

    def resolve_lora_catalog(self) -> dict[str, loaders.LoraCatalogEntry]:
        """Return trusted catalog contracts for configured LoRAs."""

        selected = {name for name, _strength in self.resolve_loras()}
        return loaders.lora_catalog_entries(selected, self.model_root)

    def resolve_lora_trigger_buckets(self) -> tuple[LoraTriggerBucket, ...]:
        by_name = {
            bucket.name: bucket
            for bucket in self.lora_trigger_buckets
        }
        return tuple(
            by_name.get(name, LoraTriggerBucket(name))
            for name, _strength in self.resolve_loras()
        )

    def resolve_lora_entries(
        self,
    ) -> list[tuple[str, float, tuple[str, ...]]]:
        buckets = {
            bucket.name: bucket.triggers
            for bucket in self.resolve_lora_trigger_buckets()
        }
        return [
            (name, strength, buckets.get(name, ()))
            for name, strength in self.resolve_loras()
        ]

    def reference_spec(self) -> ReferenceMode | None:
        """The selected model's declaration of ``reference_mode``."""
        if self.reference_mode is None:
            return None

        mode = descriptor_for(
            backend_for_model(self.model_root, self.dit_model_name)
        ).reference_mode(self.reference_mode)
        if mode is None:
            raise ValueError(
                f"model {self.dit_model_name!r} does not offer the "
                f"{self.reference_mode!r} reference mode"
            )
        return mode

    def reference_paths(self, role: str) -> tuple[str, ...]:
        return tuple(path for name, path, _id in self.references if name == role)

    def snapshot(self) -> WorkflowConfig:
        """A copy of this live configuration taken under its defaults lock
        (so a default-recipe update cannot tear it), keeping the recipe
        revision that identifies its generation defaults."""
        lock = getattr(self, "_generation_defaults_lock", None)
        with lock if lock is not None else nullcontext():
            copy = replace(self, loras=list(self.loras))
            revision = getattr(self, "_generation_recipe_revision", None)
            if revision is not None:
                copy._generation_recipe_revision = revision
            return copy

    def setting(self, name: str) -> Any:
        """The value of model setting ``name``."""
        return dict(self.model_settings)[name]

    def with_settings(self, **values: Any) -> WorkflowConfig:
        """This configuration with model settings replaced by ``values``."""
        settings = dict(self.model_settings)
        if unknown := set(values) - set(settings):
            raise ValueError(f"unknown model settings: {sorted(unknown)}")
        return replace(self, model_settings=tuple({**settings, **values}.items()))

    def with_references(
        self,
        mode_id: str,
        references: Sequence[tuple[str, str | os.PathLike, str]],
        *,
        strength: float | None = None,
        variant: str | None = None,
        resolution: int | None = None,
        source_size: bool = False,
        edit_mask_path: str | os.PathLike | None = None,
    ) -> WorkflowConfig:
        """Apply one of the model's reference modes to a render snapshot:
        the images by role and the settings and LoRAs the mode fixes."""
        selected = replace(self, reference_mode=mode_id)
        mode = selected.reference_spec()
        changes: dict[str, Any] = dict(mode.settings)
        if mode.keeps_lora is not None:
            catalog = self.resolve_lora_catalog()
            kept = {name for name, _strength in self.loras if mode.keeps_lora(catalog.get(name))}
            changes["loras"] = [(name, strength) for name, strength in self.loras if name in kept]
            changes["lora_trigger_buckets"] = tuple(
                bucket for bucket in self.lora_trigger_buckets if bucket.name in kept
            )
        return replace(
            selected,
            **changes,
            references=tuple(
                (role, os.fspath(path), reference_id)
                for role, path, reference_id in references
            ),
            reference_strength=1.0 if strength is None else float(strength),
            reference_variant=variant or (mode.variants[0] if mode.variants else ""),
            reference_resolution=resolution,
            reference_source_size=source_size,
            edit_mask_path=os.fspath(edit_mask_path) if edit_mask_path is not None else None,
        )

    def without_references(self) -> WorkflowConfig:
        """The configuration without per-job uploaded images."""
        return replace(
            self,
            reference_mode=None,
            references=(),
            reference_strength=1.0,
            reference_variant="",
            reference_resolution=None,
            reference_source_size=False,
            edit_mask_path=None,
        )

    def resolve_seedvr2(self) -> SeedVR2Config:
        model_dir = self.seedvr2.model_dir or os.path.join(
            self.model_root, SEEDVR2_DIR
        )
        return replace(
            self.seedvr2,
            model_dir=model_dir,
            device=self.device,
            dtype=str(self.dtype).removeprefix("torch."),
            acceleration_mode=self.acceleration_mode,
        )

    def resolve_dlss5_seed(self) -> int:
        seed = dlss5.parse_seed(self.dlss5_seed)
        return self.seed if seed == "generation" else seed

    def dlss5_controls(self) -> dict[str, Any]:
        """The DLSS 5 controls, as ``dlss5.enhance`` and
        ``dlss5.validate_controls`` take them."""
        return {
            "intensity": self.dlss5_intensity,
            "style": self.dlss5_style,
            "tone": self.dlss5_tone,
            "structure": self.dlss5_structure,
            "skin": self.dlss5_skin,
            "auto_mask": self.dlss5_auto_mask,
        }
