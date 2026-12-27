"""Backend-neutral contracts shared by every model family."""

from __future__ import annotations

import importlib
import re
import threading
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Protocol, Sequence, runtime_checkable

import torch
from torch import Tensor

from ..limits import MAX_SAMPLING_STEPS
from .training import TrainingProfile

if TYPE_CHECKING:
    from ..planning import ExecutionPlan
    from ..workflow_config import WorkflowConfig
    from ..tiled_redraw import TiledRedrawParams
    from .render_planning import GuidancePlan

#: ``stage(name)`` returns a context manager that records one timed stage.
StageTimer = Callable[[str], AbstractContextManager[None]]
#: The grad mode every model runs its renders, encodes and redraws in
#: (``@model_grad_mode()`` or ``with model_grad_mode():``). Compiled graphs
#: guard on the grad mode, so one mode for every family and stage compiles
#: one set of graphs per model, and no stage leaves inference tensors in a
#: cache another stage reads.
model_grad_mode = torch.no_grad
#: Steps of a render's progress: conditioning, sampling, redraw, color
#: match, SeedVR2, upscale and blend, final cleanup, tonal balance.
PROGRESS_STEPS = 8


def progress_label(step: int, message: str) -> str:
    """A progress line for render step ``step`` of :data:`PROGRESS_STEPS`."""
    return f"[{step}/{PROGRESS_STEPS}] {message}"

TASKS = frozenset({
    "text_to_image",
    "edit",
    "style_reference",
    "visual_relay",
    "structure_control",
    "refine",
})
#: Optional generation features a backend may implement. Requests that use a
#: feature the selected backend does not declare are rejected generically.
FEATURES = frozenset({
    "loras",
    "decode_vae",
    "seed_variance",
    "prompt_adherence",
    "negative_guidance",
})


@dataclass(frozen=True)
class FeatureSettings:
    """The configuration one optional feature or backend toggle owns."""

    label: str
    #: Each configuration field with the value that leaves the feature off.
    off: Mapping[str, Any]
    #: Whether a configuration uses the feature (by default, whether a field
    #: differs from ``off``); a backend that does not take it rejects it.
    used: Callable[[Any], bool] | None = field(default=None, compare=False)
    #: Whether a redraw pass keeps the job's value instead of turning it off.
    redraw_keeps: bool = field(default=False, compare=False)
    #: A backend toggle's configuration default (its field has its name).
    default: Any = None
    #: What a backend toggle does, as its option and TOML key document it.
    help: str = ""
    #: Whether a backend honouring the toggle applies a structured prompt
    #: style itself once the toggle has rewritten the prompt, so the shared
    #: prompt assembly leaves the style out.
    styles_prompt: bool = False

    def in_use(self, cfg: Any) -> bool:
        if self.used is not None:
            return self.used(cfg)
        return any(getattr(cfg, name, value) != value for name, value in self.off.items())


#: The configuration each of :data:`FEATURES` and each backend toggle
#: (``backend_params``) owns. Planning rejects what the selected backend does
#: not take, a job switching models turns off what the new one lacks, and a
#: redraw pass turns off all but what it keeps (``redraw_keeps``).
FEATURE_SETTINGS: Mapping[str, FeatureSettings] = {
    "loras": FeatureSettings(
        "LoRAs", {"loras": [], "lora_trigger_buckets": ()},
        used=lambda cfg: any(strength for _, strength in cfg.loras),
    ),
    "decode_vae": FeatureSettings("a separate decode VAE", {"decode_vae_name": None}),
    "seed_variance": FeatureSettings("seed variance", {"seed_variance_strength": 0.0}),
    "prompt_adherence": FeatureSettings(
        "prompt adherence", {"prompt_adherence_strength": 0.0, "prompt_adherence_text_scale": 1.0},
    ),
    "negative_guidance": FeatureSettings(
        "negative-conditioning guidance", {"negative_guidance_strength": 0.0},
    ),
    # Models without the toggle decode as they always do, so it is never rejected.
    "vae_degrid": FeatureSettings(
        "VAE degridding", {"vae_degrid": True}, used=lambda _cfg: False, redraw_keeps=True,
        default=True,
        help=(
            "MODELS WITH VAE DEGRIDDING ONLY: suppress the faint 2px Nyquist lattice their "
            "VAE decoders produce before upscaling"
        ),
    ),
    "magic_prompt": FeatureSettings(
        "Magic Prompt", {"magic_prompt": False}, default=False, styles_prompt=True,
        help=(
            "MODELS WITH MAGIC PROMPT ONLY: expand the prompt into the model's own structured "
            "caption with its Magic Prompt adapter before encoding"
        ),
    ),
    # Models without diff snapback never run it, so a default True is never rejected.
    "snapback": FeatureSettings(
        "Diff snapback", {"snapback": True}, used=lambda _cfg: False, default=True,
        help=(
            "MODELS WITH DIFF SNAPBACK ONLY: blend untouched source pixels back after "
            "single-image same-size edits; disable for global restyling, colorization, "
            "or scene replacement"
        ),
    ),
}
#: Request toggles a backend may honour through ``backend_params``, in
#: declaration order. Each is a boolean job parameter and configuration field
#: of the same name, defaulting to the configuration's own default.
BACKEND_TOGGLES: tuple[str, ...] = tuple(name for name in FEATURE_SETTINGS if name not in FEATURES)


def redraw_features_off() -> dict[str, Any]:
    """The configuration turning off every feature and toggle a redraw pass
    does not keep from the job."""
    return features_off(name for name, settings in FEATURE_SETTINGS.items() if not settings.redraw_keeps)


def features_off(names: Iterable[str]) -> dict[str, Any]:
    """The configuration that turns the named features and toggles off."""
    return {
        # Each configuration gets its own list.
        field_name: list(value) if isinstance(value, list) else value
        for name in names
        for field_name, value in FEATURE_SETTINGS[name].off.items()
    }

CAPABILITY_SLOTS = frozenset({
    "conditioning", "denoise", "render", "guidance", "finish",
})


@dataclass(frozen=True)
class CapabilityContract:
    """One explicitly registered capability and its composition slot."""

    capability_id: str
    revision: int
    slot: str
    description: str
    allowed_conditioning: tuple[str, ...] = ()
    exact_sampler: str | None = None
    exact_scheduler: str | None = None
    exact_steps: int | None = None
    allows_creative_adapters: bool = True

    def __post_init__(self) -> None:
        if self.slot not in CAPABILITY_SLOTS:
            raise ValueError(f"unknown capability slot {self.slot!r}")

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.capability_id,
            "revision": self.revision,
            "slot": self.slot,
            "description": self.description,
            "allowed_conditioning": list(self.allowed_conditioning),
            "exact_sampler": self.exact_sampler,
            "exact_scheduler": self.exact_scheduler,
            "exact_steps": self.exact_steps,
            "allows_creative_adapters": self.allows_creative_adapters,
        }


def guidance_contracts(*modes: tuple[str, str]) -> tuple[CapabilityContract, ...]:
    """``guidance.<mode>`` contracts for ``(mode, description)`` pairs."""
    return tuple(
        CapabilityContract(f"guidance.{mode.replace('_', '-')}", 1, "guidance", description)
        for mode, description in modes
    )


GUIDANCE_NONE = ("none", "Positive prediction only")
GUIDANCE_CFG = ("cfg", "Classifier-free guidance")
#: The ``negative_guidance`` feature: guidance away from the negative
#: conditioning over the first sampling steps.
GUIDANCE_EARLY_NEGATIVE = ("early_negative", "Negative-conditioning guidance on early steps")
REFINE_CAPABILITIES = (
    CapabilityContract("finish.tiled-redraw", 1, "finish", "Tiled latent redraw"),
    CapabilityContract("finish.color-match", 1, "finish", "Base-to-redraw color matching"),
)


@dataclass(frozen=True)
class CheckpointSignature:
    """Safetensors key layout that identifies one family's diffusion checkpoints.

    ``any_key`` is a regular expression one key must match; ``all_keys`` must
    all be present and, when given, at least one of ``any_of``.
    """

    any_key: str | None = None
    all_keys: frozenset[str] = frozenset()
    any_of: frozenset[str] = frozenset()

    def matches(self, keys: frozenset[str]) -> bool:
        if self.any_key is not None:
            pattern = re.compile(self.any_key)
            if not any(pattern.match(key) for key in keys):
                return False
        if not self.all_keys <= keys:
            return False
        return not self.any_of or bool(self.any_of & keys)


@dataclass(frozen=True)
class ResolutionPolicy:
    """Canvas constraints for a model family's native renderer."""

    multiple: int = 8
    min_dimension: int = 0
    max_dimension: int = 4_096
    max_pixels: int = 16_777_216
    #: Longest over shortest side; ``None`` allows any aspect ratio.
    max_aspect: float | None = None
    task_max_pixels: Mapping[str, int] = field(default_factory=dict)
    #: How a reference mode that keeps the source canvas sizes it from the
    #: source and a reference resolution (``None`` for models without such
    #: modes): ``"area"`` keeps the aspect at ``resolution`` squared pixels,
    #: ``"longest_side"`` scales the longest side to ``resolution``; see
    #: :func:`imago.resolution.source_canvas_dimensions`.
    source_fit: str | None = None
    #: The reference resolution when a request names none.
    default_source_resolution: int | None = None

    def as_json(self) -> dict[str, Any]:
        return {
            "multiple": self.multiple,
            "min_dimension": self.min_dimension,
            "max_dimension": self.max_dimension,
            "max_pixels": self.max_pixels,
            "max_aspect": self.max_aspect,
            "task_max_pixels": dict(self.task_max_pixels),
        }


@dataclass(frozen=True)
class LicensePolicy:
    """Weights licence facts shared by descriptors and model bundles."""

    license_id: str | None = None
    commercial_use: bool | None = None
    url: str | None = None
    terms: str | None = None

    def as_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.license_id,
            "commercial_use": self.commercial_use,
            "url": self.url,
        }
        if self.terms is not None:
            payload["terms"] = self.terms
        return payload


@dataclass(frozen=True)
class WorkflowOption:
    id: str
    label: str
    description: str = ""
    steps: int | None = None
    sampler: str | None = None
    scheduler: str | None = None
    cfg: float | None = None
    fixed_steps: bool = False
    #: Whether the workflow keeps creative LoRAs; a job selecting one that
    #: does not drops the LoRAs it would otherwise inherit.
    creative_adapters: bool = True
    #: Features (:data:`FEATURE_SETTINGS` names) a job on this workflow may
    #: not use, though the model takes them.
    unsupported: frozenset[str] = frozenset()

    def preset(self) -> dict[str, Any]:
        """The sampling settings the workflow declares (selecting it applies them)."""
        return {
            name: value
            for name, value in (
                ("steps", self.steps), ("cfg", self.cfg),
                ("sampler", self.sampler), ("scheduler", self.scheduler),
            )
            if value is not None
        }

    def preset_fields(self) -> dict[str, Any]:
        """The workflow and sampling a :class:`ModelPreset` selects to run it."""
        return {"workflow": self.id, **self.preset()}

    def as_json(self) -> dict[str, Any]:
        return {"id": self.id, "label": self.label, "description": self.description,
                "steps": self.steps, "sampler": self.sampler, "scheduler": self.scheduler,
                "cfg": self.cfg, "fixed_steps": self.fixed_steps,
                "creative_adapters": self.creative_adapters,
                "unsupported": sorted(self.unsupported)}


@dataclass(frozen=True)
class ImageRole:
    """One kind of input image a reference mode takes."""

    role: str
    min: int = 0
    max: int = 1
    #: Loaded as a single-channel mask rather than an image.
    mask: bool = False

    def as_json(self) -> dict[str, Any]:
        return {"role": self.role, "min": self.min, "max": self.max, "mask": self.mask}


@dataclass(frozen=True)
class ReferenceMode:
    """A way a model conditions on uploaded images.

    ``roles`` lists the images the mode takes in the order the backend
    conditions on them. Everything else a mode implies is declared here, so
    requests, validation, provenance and the Studio treat every model's
    modes alike.
    """

    id: str
    #: The descriptor task this mode performs (``edit``, ``style_reference``...).
    task: str
    label: str
    roles: tuple[ImageRole, ...]
    #: Inclusive range of the mode's strength, when it takes one.
    strength: tuple[float, float] | None = None
    #: Named variants of the mode; the first is the default.
    variants: tuple[str, ...] = ()
    #: Label and description the Studio shows for each variant.
    variant_text: Mapping[str, tuple[str, str]] = field(default_factory=dict)
    #: The first role is the image being edited: requests may render at its
    #: size or choose the resolution references are encoded at.
    source_canvas: bool = False
    #: Text prepended once to the prompt (the configuration's edit prompt
    #: prefix replaces it); empty when the mode takes no prefix.
    prompt_prefix: str = ""
    #: Prompt used when the request leaves the prompt empty.
    default_prompt: str = ""
    #: How the model expects numbered references to be cited inside prompts
    #: (for example ``"<image{index}>"`` or ``"image {index}"``), or empty when
    #: references are implicit.
    prompt_reference_template: str = ""
    #: The result keeps an alpha channel, so it is saved as PNG.
    alpha_output: bool = False
    #: Reference images are encoded through a multimodal vision encoder in
    #: addition to latent tokens (stronger semantic/multi-subject grounding).
    vision_conditioned: bool = False
    #: Configuration the mode fixes when a request selects it.
    settings: Mapping[str, Any] = field(default_factory=dict)
    #: Which configured LoRAs the mode keeps, judged by their catalog entry;
    #: ``None`` keeps them all.
    keeps_lora: Callable[[Any], bool] | None = field(default=None, compare=False, repr=False)

    def role(self, name: str) -> ImageRole | None:
        return next((item for item in self.roles if item.role == name), None)

    @property
    def image_roles(self) -> tuple[ImageRole, ...]:
        """The roles that take images (not masks), in declared order."""
        return tuple(role for role in self.roles if not role.mask)

    @property
    def free_form(self) -> bool:
        """Whether the mode edits the source image as a prompt instructs."""
        return self.source_canvas and not self.default_prompt

    @property
    def instructs(self) -> bool:
        """Whether the prompt instructs an operation on the source rather
        than describing a picture, so prompt styles do not wrap it."""
        return self.source_canvas or bool(self.default_prompt)

    def cite(self, index: int, implicit: str) -> str:
        """How a prompt names the ``index``-th reference image (from 1): the
        declared template, or ``implicit`` when the mode takes references
        implicitly."""
        return self.prompt_reference_template.format(index=index) if self.prompt_reference_template else implicit

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "task": self.task,
            "label": self.label,
            "roles": [item.as_json() for item in self.roles],
            "strength": list(self.strength) if self.strength is not None else None,
            "variants": list(self.variants),
            "variant_text": {
                variant: {"label": label, "description": description}
                for variant, (label, description) in self.variant_text.items()
            },
            "source_canvas": self.source_canvas,
            "default_prompt": self.default_prompt,
            "instructs": self.instructs,
            "prompt_reference_template": self.prompt_reference_template,
            "alpha_output": self.alpha_output,
            "vision_conditioned": self.vision_conditioned,
            "keeps_loras": self.keeps_lora is None,
            # What selecting the mode fixes, so clients apply and check it.
            "settings": dict(self.settings),
        }


@dataclass(frozen=True)
class ComposerPolicy:
    steps_min: int = 1
    steps_max: int = MAX_SAMPLING_STEPS
    fixed_steps: int | None = None
    workflow_param: str | None = None
    workflow_label: str = "Workflow"
    workflow_hint: str = ""
    workflows: tuple[WorkflowOption, ...] = ()
    steps_hint: str = ""
    steps_hints: Mapping[str, str] = field(default_factory=dict)

    def as_json(self) -> dict[str, Any]:
        return {"steps_min": self.steps_min, "steps_max": self.steps_max,
                "fixed_steps": self.fixed_steps, "workflow_param": self.workflow_param,
                "workflow_label": self.workflow_label, "workflow_hint": self.workflow_hint,
                "workflows": [option.as_json() for option in self.workflows],
                "steps_hint": self.steps_hint, "steps_hints": dict(self.steps_hints)}


@dataclass(frozen=True)
class RefineTiling:
    """How a backend refines a canvas larger than one pass
    (:func:`imago.backends.refine_tiling.refine_tiled`). Every field shapes the
    output, so each backend declares exactly what its images were made with."""

    #: Canvases up to this many pixels are refined in one pass.
    whole_frame_max_pixels: int = 4_200_000
    max_tile: int = 1536
    #: Tile sides are multiples of this (the latent patch).
    multiple: int = 16
    #: Tiles are half the side plus this many pixels, up to ``max_tile``.
    tile_from_half: int | None = None
    #: Tiles stop at the side rounded down to ``multiple`` (else at the side).
    align_side: bool = True
    overlap: int = 256
    #: Overlap a quarter of the tile, within ``(low, high)``, instead.
    overlap_quarter: tuple[int, int] | None = None
    min_step: int = 16
    #: Blend ramp across overlaps: ``cosine`` (inside the overlap),
    #: ``cosine-full`` (end to end) or ``linear``.
    feather: str = "cosine"
    seed_modulus: int = 1 << 64
    #: Follows the requested tile traversal (linear or checkerboard).
    honors_traversal: bool = False


_GIB = 1 << 30


@dataclass(frozen=True)
class MemoryProfile:
    """The working memory a render needs beyond its weights, from measured
    H100 peaks with headroom (issue #220). The first image carries the
    denoiser and VAE-decode peak (``decode_per_pixel``, which also decides
    when a decode must tile); further batch images add only their own
    latents and activations; each reference image adds its encoding."""

    decode_per_pixel: int
    base_bytes: int = 2 * _GIB
    extra_per_pixel: int = 0
    extra_per_image: int = 0
    min_bytes: int = 0
    reference_bytes: int = _GIB
    reference_per_pixel: int = 0
    #: Share of the DiT's stored weights that turbo (INT8) keeps on the GPU;
    #: 1 for loaders that quantize there, which peak at the full weights.
    turbo_dit_weight_fraction: float = 1.0

    def activation_bytes(
        self, width: int, height: int, batch: int, reference_pixels: Sequence[int] = (),
    ) -> int:
        """The working set of a ``batch`` at ``width`` x ``height`` with one
        reference image encoded at each of ``reference_pixels``."""
        pixels = width * height
        activations = max(
            self.min_bytes,
            self.base_bytes
            + pixels * self.decode_per_pixel
            + max(0, batch - 1) * (pixels * self.extra_per_pixel + self.extra_per_image),
        )
        return activations + sum(
            max(self.reference_bytes, reference * self.reference_per_pixel) for reference in reference_pixels
        )


@dataclass(frozen=True)
class SizePresets:
    """The framings the Studio offers for a model: every aspect ratio at
    ``megapixels``, with sides rounded to ``multiple``."""

    megapixels: float
    multiple: int


@dataclass(frozen=True)
class VisualRelayMode:
    """One visual relay mode a backend offers."""

    label: str
    description: str
    #: The target also conditions on a clean latent of the source.
    clean_latent: bool = False
    #: Configuration the mode fixes when a request selects it.
    settings: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelPresetLora:
    """One LoRA adapter attached by a :class:`ModelPreset`."""

    name: str
    strength: float

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ModelPresetLora requires a non-empty name")
        if self.strength == 0:
            raise ValueError("ModelPresetLora strength must be non-zero")

    def as_json(self) -> dict[str, Any]:
        return {"name": self.name, "strength": float(self.strength)}


@dataclass(frozen=True)
class ModelPreset:
    """A curated, empirically validated technical preset for one model family.

    Selecting a preset in the Studio patches only the non-``None`` fields while
    preserving the user's prompt, aspect ratio, style look, seed, and DLSS 5
    settings.
    """

    id: str
    label: str
    description: str = ""
    workflow: str | None = None
    steps: int | None = None
    cfg: float | None = None
    sampler: str | None = None
    scheduler: str | None = None
    #: Target pixel budget for resolved framing presets; mutually exclusive with ``long_side``.
    megapixels: float | None = None
    #: Target long side (px) for resolved framing presets; mutually exclusive with ``megapixels``.
    long_side: int | None = None
    #: Dimension rounding multiple for resolved framing presets; ``None`` uses
    #: the backend's size preset multiple (or 32).
    size_multiple: int | None = None
    #: Negative prompt text for CFG-capable backends.
    negative_prompt: str | None = None
    #: Zero-cost prompt adherence conditioning strength for backends that support it.
    prompt_adherence_strength: float | None = None
    #: ``None`` leaves the user's LoRA stack untouched; ``()`` clears it;
    #: non-empty attaches the entries installed on the worker.
    loras: tuple[ModelPresetLora, ...] | None = None
    #: Enhancement preset ID (e.g. ``"base-only"`` or ``"seedvr2-blend"``).
    enhancement_preset: str | None = None
    #: Backend toggle overrides (e.g. ``{"magic_prompt": True}``).
    toggles: Mapping[str, bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id or not self.label:
            raise ValueError("ModelPreset requires non-empty id and label")
        if self.megapixels is not None and self.long_side is not None:
            raise ValueError(f"ModelPreset {self.id!r} cannot set both megapixels and long_side")
        if self.megapixels is not None and self.megapixels <= 0:
            raise ValueError(f"ModelPreset {self.id!r} megapixels must be positive")
        if self.long_side is not None and self.long_side <= 0:
            raise ValueError(f"ModelPreset {self.id!r} long_side must be positive")
        if self.size_multiple is not None and self.size_multiple <= 0:
            raise ValueError(f"ModelPreset {self.id!r} size_multiple must be positive")
        if self.steps is not None and self.steps < 1:
            raise ValueError(f"ModelPreset {self.id!r} steps must be at least 1")
        if self.cfg is not None and self.cfg < 1:
            raise ValueError(f"ModelPreset {self.id!r} cfg must be at least 1")
        if self.prompt_adherence_strength is not None and not 0.0 <= self.prompt_adherence_strength <= 2.0:
            raise ValueError(
                f"ModelPreset {self.id!r} prompt_adherence_strength must be between 0 and 2"
            )

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "description": self.description,
            "workflow": self.workflow,
            "steps": self.steps,
            "cfg": None if self.cfg is None else float(self.cfg),
            "sampler": self.sampler,
            "scheduler": self.scheduler,
            "megapixels": None if self.megapixels is None else float(self.megapixels),
            "long_side": self.long_side,
            "negative_prompt": self.negative_prompt,
            "prompt_adherence_strength": (
                None
                if self.prompt_adherence_strength is None
                else float(self.prompt_adherence_strength)
            ),
            "loras": None if self.loras is None else [item.as_json() for item in self.loras],
            "enhancement_preset": self.enhancement_preset,
            "toggles": dict(self.toggles),
        }


@dataclass(frozen=True)
class SamplingPreset:
    """A sampler, scheduler and size benchmarked on this model, offered as
    a comparison's tested combination."""

    preset_id: str
    label: str
    native_label: str
    description: str
    native_description: str
    sampler: str
    scheduler: str
    size: int

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.preset_id, "label": self.label, "native_label": self.native_label,
            "description": self.description, "native_description": self.native_description,
            "sampler": self.sampler, "scheduler": self.scheduler, "size": self.size,
        }


@dataclass(frozen=True)
class RefineDefaults:
    """The refine preset a backend publishes for redrawing as the second stage."""

    steps: int
    denoise: float
    sampler: str
    scheduler: str
    cfg: float = 1.0
    upscale_by: float = 1.5
    large_canvas_upscale_by: float = 1.0
    large_canvas_threshold: int = 1536
    color_match: bool = True

    def upscale_for(self, width: int, height: int) -> float:
        """Redraw scale for a ``width`` x ``height`` base."""
        if max(width, height) >= self.large_canvas_threshold:
            return self.large_canvas_upscale_by
        return self.upscale_by

    def as_json(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "denoise": self.denoise,
            "sampler": self.sampler,
            "scheduler": self.scheduler,
            "cfg": self.cfg,
            "upscale_by": self.upscale_by,
            "large_canvas_upscale_by": self.large_canvas_upscale_by,
            "large_canvas_threshold": self.large_canvas_threshold,
            "color_match": self.color_match,
        }


@dataclass(frozen=True)
class ModelSetting:
    """An operator setting a model's own runtime reads, declared by its
    descriptor: the configuration carries it (``WorkflowConfig.setting``),
    as the ``--<name with dashes>`` option and TOML key, typed like its
    default. A numeric setting declares its range, which shared validation
    enforces."""

    name: str
    default: int | float | str
    help: str
    #: Inclusive bounds of a numeric setting (the lower one exclusive when
    #: ``above_minimum``), and a step its value must be a multiple of.
    minimum: float | None = None
    maximum: float | None = None
    above_minimum: bool = False
    multiple: int | None = None

    def __post_init__(self) -> None:
        if not self.name.isidentifier() or not self.help:
            raise ValueError(f"model setting {self.name!r} needs an identifier name and help")
        if type(self.default) not in {int, float, str}:
            raise ValueError(f"model setting {self.name!r} defaults to an int, float or string")
        if isinstance(self.default, str) != (self.minimum is None and self.maximum is None):
            raise ValueError(f"model setting {self.name!r}: numeric settings declare a range, strings none")

    def check(self, value: int | float) -> None:
        """Reject ``value`` outside the declared range."""
        low_ok = self.minimum is None or (value > self.minimum if self.above_minimum else value >= self.minimum)
        if not low_ok or (self.maximum is not None and value > self.maximum):
            low = "greater than" if self.above_minimum else "at least"
            raise ValueError(f"{self.option} must be {low} {self.minimum:g} and at most {self.maximum:g}")
        if self.multiple and value % self.multiple:
            raise ValueError(f"{self.option} must be divisible by {self.multiple}")

    @property
    def option(self) -> str:
        return self.name.replace("_", "-")


@dataclass(frozen=True)
class ExpansionPrompt:
    """The instructions a vision-language backend expands prompt themes with."""

    text: str
    #: Where the instructions come from, recorded with expanded prompts.
    source: str = ""

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("an expansion prompt must not be empty")


@dataclass(frozen=True)
class BackendDescriptor:
    """Static facts a planner, validator, or client may rely on."""

    backend_id: str
    family: str
    display_name: str
    tasks: frozenset[str]
    guidance_modes: tuple[str, ...]
    latent_channels: int
    latent_downsample: int
    #: Tasks of ``tasks`` the backend renders without classifier-free
    #: guidance (``visual_relay`` or a reference mode's task): a request
    #: performing one must use CFG 1.
    cfg_free_tasks: frozenset[str] = frozenset()
    #: Share of the executed steps classifier-free guidance applies to; the
    #: remaining steps run the conditional prediction alone (1: every step).
    cfg_cutoff: float = 1.0
    latent_arch: str = ""
    lora_formats: tuple[str, ...] = ()
    output_alpha: bool = False
    schema_version: int = 1
    variant: str = ""
    version: str = "1"
    resolution: ResolutionPolicy = field(default_factory=ResolutionPolicy)
    #: Request toggles from :data:`BACKEND_TOGGLES` the backend honours.
    backend_params: tuple[str, ...] = ()
    samplers: tuple[str, ...] = ()
    schedulers: tuple[str, ...] = ()
    default_sampler: str | None = None
    default_scheduler: str | None = None
    default_steps: int | None = None
    default_cfg: float | None = None
    minimum_cfg: float | None = None
    lora_families: tuple[str, ...] = ()
    license: LicensePolicy = field(default_factory=LicensePolicy)
    composer: ComposerPolicy = field(default_factory=ComposerPolicy)
    #: The ways the model conditions on uploaded images.
    reference_modes: tuple[ReferenceMode, ...] = ()
    required_roles: tuple[str, ...] = ("dit",)
    refine_defaults: RefineDefaults | None = None
    refine_tiling: RefineTiling = field(default_factory=RefineTiling)
    #: Working memory beyond the weights (:meth:`MemoryProfile.activation_bytes`).
    memory: MemoryProfile | None = None
    #: Negative prompt applied when a job switches to this backend without one.
    default_negative_prompt: str = ""
    #: Visual relay modes by id for a backend whose
    #: tasks include ``visual_relay``; ``off`` is always available.
    visual_relay_modes: Mapping[str, VisualRelayMode] = field(default_factory=dict, compare=False)
    #: Benchmarked sampling combinations a comparison may offer.
    sampling_presets: tuple[SamplingPreset, ...] = ()
    #: Curated technical presets offered right below Model in the Studio.
    model_presets: tuple[ModelPreset, ...] = ()
    #: ``(sampler, scheduler)`` pairs a robustness comparison rotates through.
    robustness_pairs: tuple[tuple[str, str], ...] = ()
    #: The shared auxiliary models (by kind, such as ``"depth"``) each of the
    #: backend's render strategies loads besides the model itself.
    strategy_auxiliary_models: Mapping[str, tuple[str, ...]] = field(
        default_factory=dict, compare=False,
    )
    #: Framings offered at the model's own pixel budget; ``None`` offers the
    #: deployment's.
    size_presets: SizePresets | None = None
    #: Adapter roles the backend manages itself (validated as bundle assets,
    #: not as user LoRAs).
    builtin_adapter_roles: tuple[str, ...] = ()
    #: Where an undeclared local checkpoint gets its other components:
    #: ``"configured"`` (the service's text encoder / VAE settings) or
    #: ``"template"`` (the family's first declared bundle).
    local_finetune_assets: str = "template"
    #: Whether undeclared local checkpoints of this family may resolve here.
    #: Variants that need a specific adapter (e.g. 8-step DMD) opt out.
    local_finetunes: bool = True
    #: Human name of the model family (shared by its variants).
    family_label: str = ""
    #: Concise capability summary shown when selecting this model in the Studio
    #: and APIs (strengths, caveats, and prompting tips).
    description: str = ""
    #: Optional generation features from :data:`FEATURES` this backend implements.
    features: frozenset[str] = frozenset()
    #: Capability contracts this backend owns; shared finishing contracts are
    #: added by the planner.
    capabilities: tuple[CapabilityContract, ...] = ()
    #: ``"module:Class"`` constructing the backend runtime (a ``ModelBackend``).
    runtime: str = ""
    #: Whether the runtime's text encoder is a vision-language model that
    #: describes images and expands prompt themes for the service
    #: (``ComponentRuntime.analyze_images`` and ``expand_theme``).
    vision_language: bool = False
    #: Instructions the vision-language runtime expands prompt themes with;
    #: theme expansion is unavailable without them.
    expansion_prompt: ExpansionPrompt | None = field(default=None, compare=False)
    #: Operator settings only this model's runtime reads.
    settings: tuple[ModelSetting, ...] = ()
    #: Whether the model reads ``(concept:weight)`` negative-prompt syntax;
    #: other models reject it rather than encode it as literal text.
    weighted_negative_prompt: bool = False
    #: ``"module:function"`` compiling a ``WorkflowConfig`` into a ``CompiledRender``.
    #: Required: every backend owns how its requests compile.
    render_compiler: str = ""
    #: ``"module:function"`` formatting a user prompt + curated prompt style
    #: into the backend's native text-to-image caption format (e.g. structured
    #: JSON captions). Signature: ``(prompt, style_id, custom_prefix) -> str``.
    prompt_style_formatter: str = ""
    #: Translations of the labels and hints this descriptor publishes, by
    #: locale and then by the English text; clients show them in place of
    #: the English, so no client keeps a model's text.
    translations: Mapping[str, Mapping[str, str]] = field(default_factory=dict, compare=False)
    #: Key layout identifying this family's single-file checkpoints.
    checkpoint_signature: CheckpointSignature | None = field(default=None, compare=False)
    #: Diffusers ``_class_name`` values identifying this family's checkpoint folders.
    checkpoint_class_names: tuple[str, ...] = ()
    #: Checkpoint file-name prefixes trimmed when labelling models.
    checkpoint_prefixes: tuple[str, ...] = ()
    #: VAE file-name prefixes whose latents this backend decodes.
    vae_prefixes: tuple[str, ...] = ()
    #: Default zero-cost prompt adherence conditioning strength for backends
    #: implementing ``prompt_adherence``.
    default_prompt_adherence_strength: float = 0.0
    #: How adapters for this family are trained (:mod:`.training`); ``None``
    #: when the training pipeline does not support the family.
    training: TrainingProfile | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        unknown_tasks = set(self.tasks) - TASKS
        if unknown_tasks:
            raise ValueError(f"unknown backend tasks: {sorted(unknown_tasks)}")
        undeclared = {mode.task for mode in self.reference_modes} - set(self.tasks)
        if undeclared:
            raise ValueError(f"reference modes perform undeclared tasks: {sorted(undeclared)}")
        unknown_features = set(self.features) - FEATURES
        if unknown_features:
            raise ValueError(f"unknown backend features: {sorted(unknown_features)}")
        if self.implements("negative_guidance") != (GUIDANCE_EARLY_NEGATIVE[0] in self.guidance_modes):
            raise ValueError(
                f"backend {self.backend_id!r}: the negative_guidance feature and the "
                f"{GUIDANCE_EARLY_NEGATIVE[0]} guidance mode must be declared together"
            )
        if not self.samplers or not self.schedulers:
            raise ValueError(f"backend {self.backend_id!r} must declare its samplers and schedulers")
        for sampler, scheduler in (
            *((preset.sampler, preset.scheduler) for preset in self.sampling_presets),
            *self.robustness_pairs,
        ):
            if not self.accepts_sampling(sampler, scheduler):
                raise ValueError(f"{self.backend_id} does not take {sampler}/{scheduler}")
        if bool(self.visual_relay_modes) != ("visual_relay" in self.tasks):
            raise ValueError("a backend declares visual relay modes exactly when it performs visual_relay")
        if set(self.backend_params) & FEATURES:
            raise ValueError("generation features are declared in features, not backend_params")
        unknown_toggles = set(self.backend_params).difference(BACKEND_TOGGLES)
        if unknown_toggles:
            raise ValueError(f"unknown backend toggles: {sorted(unknown_toggles)}")
        if not self.backend_id or not self.family:
            raise ValueError("backend_id and family are required")
        if not self.render_compiler:
            raise ValueError(f"backend {self.backend_id!r} must declare its render compiler")
        if self.local_finetune_assets not in {"configured", "template"}:
            raise ValueError("local_finetune_assets must be 'configured' or 'template'")
        if self.capabilities:
            declared = {contract.capability_id for contract in self.capabilities}
            if len(declared) != len(self.capabilities):
                raise ValueError(f"backend {self.backend_id!r} declares a capability twice")
            missing = {
                f"guidance.{mode.replace('_', '-')}" for mode in self.guidance_modes
            } - declared
            if missing:
                raise ValueError(
                    f"backend {self.backend_id!r} declares guidance without contracts: {sorted(missing)}"
                )
            if self.supports("refine") != ("finish.tiled-redraw" in declared):
                raise ValueError(
                    f"backend {self.backend_id!r}: the refine task and the "
                    "finish.tiled-redraw capability must be declared together"
                )
        for option in self.composer.workflows:
            if unknown := option.unsupported - set(FEATURE_SETTINGS):
                raise ValueError(f"workflow {option.id!r} names unknown features: {sorted(unknown)}")
        standard = self.workflow_option("standard")
        if standard is not None and any(
            standard.preset().get(name, default) != default
            for name, default in (
                ("steps", self.default_steps), ("cfg", self.default_cfg),
                ("sampler", self.default_sampler), ("scheduler", self.default_scheduler),
            )
        ):
            raise ValueError(f"backend {self.backend_id!r}: the standard workflow must declare the default sampling")
        if self.supports("refine") and self.refine_defaults is None:
            raise ValueError(f"backend {self.backend_id!r} refines without a refine preset")
        if self.expansion_prompt is not None and not self.vision_language:
            raise ValueError(f"backend {self.backend_id!r} declares an expansion prompt without a vision-language runtime")
        if not self.cfg_free_tasks <= self.tasks:
            raise ValueError(f"backend {self.backend_id!r} declares CFG-free tasks it does not perform")
        if not 0.0 <= self.default_prompt_adherence_strength <= 2.0:
            raise ValueError(
                f"backend {self.backend_id!r} default_prompt_adherence_strength must be between 0 and 2"
            )
        if self.default_prompt_adherence_strength > 0 and not self.implements("prompt_adherence"):
            raise ValueError(
                f"backend {self.backend_id!r} sets default_prompt_adherence_strength "
                "without implementing prompt_adherence"
            )
        if self.training is not None:
            # A trained adapter must pass the family's own LoRA validation.
            adapter = self.training.adapter
            if "loras" not in self.features or adapter.format not in self.lora_formats:
                raise ValueError(
                    f"backend {self.backend_id!r} trains {adapter.format!r} adapters it does not load"
                )
            if adapter.targets != ("dit",):
                raise ValueError(f"backend {self.backend_id!r} trains adapters that target more than the DiT")
        if self.model_presets:
            seen_presets: set[str] = set()
            valid_workflows = set(self.workflow_ids())
            for preset in self.model_presets:
                if preset.id in seen_presets:
                    raise ValueError(f"backend {self.backend_id!r} declares duplicate model_preset {preset.id!r}")
                seen_presets.add(preset.id)
                if preset.workflow is not None and preset.workflow not in valid_workflows:
                    raise ValueError(
                        f"backend {self.backend_id!r} model_preset {preset.id!r} "
                        f"references unknown workflow {preset.workflow!r}"
                    )
                if preset.sampler is not None and preset.sampler not in self.samplers:
                    raise ValueError(
                        f"backend {self.backend_id!r} model_preset {preset.id!r} "
                        f"references unsupported sampler {preset.sampler!r}"
                    )
                if preset.scheduler is not None and preset.scheduler not in self.schedulers:
                    raise ValueError(
                        f"backend {self.backend_id!r} model_preset {preset.id!r} "
                        f"references unsupported scheduler {preset.scheduler!r}"
                    )
                if preset.cfg is not None and preset.cfg != 1.0 and "cfg" not in self.guidance_modes:
                    raise ValueError(
                        f"backend {self.backend_id!r} model_preset {preset.id!r} "
                        f"sets cfg={preset.cfg} on a non-CFG backend"
                    )
                if preset.negative_prompt is not None and "cfg" not in self.guidance_modes:
                    raise ValueError(
                        f"backend {self.backend_id!r} model_preset {preset.id!r} "
                        "sets negative_prompt on a non-CFG backend"
                    )
                if preset.prompt_adherence_strength:
                    if not self.implements("prompt_adherence"):
                        raise ValueError(
                            f"backend {self.backend_id!r} model_preset {preset.id!r} "
                            "sets prompt_adherence_strength on a backend that does not implement prompt_adherence"
                        )
                    preset_workflow = self.workflow_option(preset.workflow or "standard")
                    if preset_workflow is not None and "prompt_adherence" in preset_workflow.unsupported:
                        raise ValueError(
                            f"backend {self.backend_id!r} model_preset {preset.id!r} "
                            f"sets prompt_adherence_strength on unsupported workflow {preset_workflow.id!r}"
                        )
                if preset.loras and not self.implements("loras"):
                    raise ValueError(
                        f"backend {self.backend_id!r} model_preset {preset.id!r} "
                        "declares loras on a backend that does not implement loras"
                    )
                unsupported_toggles = set(preset.toggles) - set(self.backend_params)
                if unsupported_toggles:
                    raise ValueError(
                        f"backend {self.backend_id!r} model_preset {preset.id!r} "
                        f"sets unsupported toggles: {sorted(unsupported_toggles)}"
                    )

    def supports(self, task: str) -> bool:
        return task in self.tasks

    def implements(self, feature: str) -> bool:
        return feature in self.features

    def takes(self, name: str) -> bool:
        """Whether the backend implements feature ``name`` or honours the toggle."""
        return name in self.features or name in self.backend_params

    def toggle_settings(
        self, base: Mapping[str, Any] | None, requested: object, *, field: str, error: type[Exception],
    ) -> dict[str, bool]:
        """The backend toggles a request sets: ``base``'s, overridden by the
        ``requested`` object's, keeping those this backend honours. ``error``
        names ``field`` for a malformed or unknown toggle."""
        merged = {name: bool(value) for name, value in (base or {}).items() if name in self.backend_params}
        if requested is None:
            return merged
        if not isinstance(requested, Mapping):
            raise error(f"{field} must be an object")
        for name, value in requested.items():
            if name not in BACKEND_TOGGLES:
                raise error(f"unknown backend toggle: {name}")
            if value is not None and not isinstance(value, bool):
                raise error(f"{field}.{name} must be a boolean")
            if name in self.backend_params:
                merged[name] = bool(value)
        return merged

    def settings_it_lacks(self) -> dict[str, Any]:
        """The configuration turning off every feature and toggle the backend
        does not take (:data:`FEATURE_SETTINGS`)."""
        return features_off(name for name in FEATURE_SETTINGS if not self.takes(name))

    def compiler(self) -> Callable[[Any], Any]:
        """The backend's render compiler, imported on first use."""
        module, _, name = self.render_compiler.partition(":")
        return getattr(importlib.import_module(module), name)

    def format_prompt_style(
        self,
        prompt: str,
        style_id: str,
        custom_prefix: str = "",
    ) -> str:
        """Apply a prompt style using the backend's native formatter if declared."""
        if not self.prompt_style_formatter:
            from ..prompt_styles import apply_prompt_style
            return apply_prompt_style(prompt, style_id, custom_prefix)
        module, _, name = self.prompt_style_formatter.partition(":")
        formatter = getattr(importlib.import_module(module), name)
        return str(formatter(prompt, style_id, custom_prefix))

    def decodes_vae(self, name: str | None) -> bool:
        """Whether VAE asset ``name`` decodes this backend's latents."""
        if not name:
            return False
        leaf = name.replace("\\", "/").rsplit("/", 1)[-1].casefold()
        return leaf.startswith(self.vae_prefixes) if self.vae_prefixes else False

    def workflow_ids(self) -> tuple[str, ...]:
        """Model workflows a request may select (always including ``standard``)."""
        return tuple(dict.fromkeys(("standard", *(option.id for option in self.composer.workflows))))

    def reference_mode(self, mode_id: str | None) -> ReferenceMode | None:
        return next((mode for mode in self.reference_modes if mode.id == mode_id), None)

    def workflow_option(self, workflow_id: str) -> WorkflowOption | None:
        return next((option for option in self.composer.workflows if option.id == workflow_id), None)

    def sampling_preset(self, workflow: str = "standard") -> dict[str, Any]:
        """Steps, CFG, sampler and scheduler of ``workflow``: what its
        :class:`WorkflowOption` declares over the descriptor defaults."""
        preset = {
            "steps": self.default_steps,
            "cfg": self.default_cfg,
            "sampler": self.default_sampler,
            "scheduler": self.default_scheduler,
        }
        option = self.workflow_option(workflow)
        if option is not None:
            preset.update(option.preset())
        if preset["cfg"] is not None:
            preset["cfg"] = float(preset["cfg"])
        return preset

    def accepts_sampling(self, sampler: str, scheduler: str) -> bool:
        """Whether the backend samples with ``sampler`` and ``scheduler``.
        The descriptor's lists are the only source of what a model takes."""
        return sampler in self.samplers and scheduler in self.schedulers

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.backend_id,
            "family": self.family,
            "family_label": self.family_label or self.display_name,
            "display_name": self.display_name,
            "description": self.description,
            "variant": self.variant,
            "version": self.version,
            "schema_version": self.schema_version,
            "tasks": sorted(self.tasks),
            "features": sorted(self.features),
            "guidance_modes": list(self.guidance_modes),
            "latent": {
                "channels": self.latent_channels,
                "downsample": self.latent_downsample,
            },
            "latent_arch": self.latent_arch,
            "resolution": self.resolution.as_json(),
            "lora_formats": list(self.lora_formats),
            "lora_families": list(self.lora_families),
            "backend_params": list(self.backend_params),
            "samplers": list(self.samplers),
            "schedulers": list(self.schedulers),
            "default_sampler": self.default_sampler,
            "default_scheduler": self.default_scheduler,
            "default_steps": self.default_steps,
            "default_cfg": None if self.default_cfg is None else float(self.default_cfg),
            "minimum_cfg": self.minimum_cfg,
            "license": self.license.as_json(),
            "output_alpha": self.output_alpha,
            "composer": self.composer.as_json(),
            "reference_modes": [mode.as_json() for mode in self.reference_modes],
            "visual_relay_modes": list(self.visual_relay_modes),
            "required_roles": list(self.required_roles),
            "refine_defaults": (
                self.refine_defaults.as_json()
                if self.refine_defaults is not None
                else None
            ),
            # A redraw on this model scales to multiples of its tile multiple.
            "redraw_multiple": self.refine_tiling.multiple,
            "cfg_free_tasks": sorted(self.cfg_free_tasks),
            "default_negative_prompt": self.default_negative_prompt,
            "default_prompt_adherence_strength": float(self.default_prompt_adherence_strength),
            "weighted_negative_prompt": self.weighted_negative_prompt,
            "workflows": list(self.workflow_ids()),
            "model_presets": [preset.as_json() for preset in self.model_presets],
            "translations": {locale: dict(text) for locale, text in self.translations.items()},
        }


@dataclass(frozen=True)
class RenderInputs:
    """The request settings a backend renders with, read from the
    configuration (:meth:`from_config`)."""

    batch_size: int
    seed: int
    negative_prompt: str
    workflow: str
    #: The plan's conditioning protocol. Steps, sampler, scheduler and CFG
    #: are the plan's denoise program's, never the request's: a fixed
    #: workflow replaces them.
    conditioning: str
    negative_guidance_strength: float
    negative_guidance_steps: int
    prompt_adherence_strength: float
    prompt_adherence_text_scale: float
    seed_variance_strength: float
    seed_variance_percent: float
    seed_variance_distribution: str
    seed_variance_granularity: str
    seed_variance_mask_percent: float
    seed_variance_mask_starts_at: str
    #: Every declared model setting's value (``ModelSetting``).
    model_settings: tuple[tuple[str, Any], ...]
    reference_mode: str | None
    reference_resolution: int | None
    reference_source_size: bool
    vae_degrid: bool
    magic_prompt: bool
    snapback: bool
    prompt_style: str = "off"

    @classmethod
    def from_config(cls, cfg: WorkflowConfig, conditioning: str) -> RenderInputs:
        """``cfg``'s settings, rendered with the plan's ``conditioning``."""
        values = {
            name: getattr(cfg, name)
            for name in cls.__dataclass_fields__
            if name != "conditioning"
        }
        values["negative_prompt"] = cfg.resolve_effective_negative_prompt()
        return cls(conditioning=conditioning, **values)

    def setting(self, name: str) -> Any:
        """The value of model setting ``name``."""
        return dict(self.model_settings)[name]


@dataclass(frozen=True)
class RenderRequest:
    """Typed single-pass inputs."""

    plan: ExecutionPlan
    prompt: str
    width: int
    height: int
    inputs: RenderInputs
    #: Images in the order the reference mode declares their roles.
    references: tuple[Tensor, ...] = ()
    reference_keys: tuple[str, ...] = ()
    #: Mask roles of the reference mode, by role.
    masks: Mapping[str, Tensor] = field(default_factory=dict)

    @property
    def uses_negative(self) -> bool:
        """Whether the plan's guidance reads the negative prompt."""
        return self.plan.render.denoise.guidance.uses_negative


@dataclass(frozen=True)
class MultipassRender:
    """The base image of a backend's multi-pass render strategy, with the
    intermediate images it saves as stages."""

    image: Tensor
    stages: Mapping[str, Tensor]
    rendered_prompt: str


@dataclass(frozen=True)
class RedrawRequest:
    """One redraw of ``image``, the same for every model: ``conditioning``
    and ``negative`` come from the refine runtime's own encoders."""

    image: Tensor
    conditioning: Any
    negative: Any
    upscale_model: Any
    params: TiledRedrawParams
    #: The guidance of ``params.cfg`` on the refine model (its ``cfg_cutoff``).
    guidance: GuidancePlan
    vae_degrid: bool = True


@dataclass(frozen=True)
class RefineSettings:
    """What one refined frame needs from a :class:`RedrawRequest`."""

    steps: int
    denoise: float
    guidance: GuidancePlan
    sampler: str
    scheduler: str
    degrid: bool = True

    @classmethod
    def from_request(cls, request: RedrawRequest) -> RefineSettings:
        params = request.params
        return cls(
            steps=params.steps, denoise=params.denoise, guidance=request.guidance,
            sampler=params.sampler_name, scheduler=params.scheduler,
            degrid=request.vae_degrid,
        )


@runtime_checkable
class ModelRuntime(Protocol):
    """Uniform runtime contract shared by every model family.

    A runtime declares its model parts in ``components`` (role ->
    :class:`imago.components.Component`) and loads them through the shared
    component cache, which owns residency, eviction and host-memory parking
    (see :class:`imago.components.ComponentRuntime`).
    """

    components: dict[str, Any]

    def encode_prompt(self, prompt: str) -> Any:
        """Encode a literal text prompt into backend-specific conditioning."""

    def encode_negative(self, prompt: str) -> Any:
        """Encode a negative prompt (``encode_prompt`` unless the model
        weighs negative text its own way)."""

    def release(self) -> None:
        """Drop runtime-local caches; shared components stay until evicted."""


@runtime_checkable
class RenderSession(Protocol):
    """Encoded conditioning that can render several seeds without
    re-encoding, through the render stages: ``sample_latent`` then ``decode``."""

    runtime: Any
    rendered_prompt: str

    def sample_latent(self, seed: int) -> Tensor: ...
    def decode(self, latent: Tensor) -> Tensor: ...


@runtime_checkable
class ModelBackend(Protocol):
    """One model family's unified runtime and planning adapter."""

    descriptor: BackendDescriptor

    def runtime(self, cfg: Any, plan: ExecutionPlan | None = None) -> Any:
        """Return the cached resident runtime for ``plan``'s foundation."""

    def isolated_runtime(self, cfg: Any, plan: ExecutionPlan) -> Any:
        """Return an uncached runtime for multi-pass strategies."""

    def prepare_render(
        self,
        runtime: Any,
        request: RenderRequest,
        *,
        stage: StageTimer,
        say: Callable[[str], None],
    ) -> RenderSession:
        """Encode conditioning and references for ``request``."""

    def release(self) -> None:
        """Drop every resident component owned by this backend."""


@runtime_checkable
class AssetCheckingBackend(Protocol):
    """A backend that checks its installed files beyond their presence
    (which :func:`imago.backends.registry.validate_bundle` checks for all)."""

    def validate_assets(self, model_root: str, bundle: Any) -> None:
        """Reject files of ``bundle`` this backend cannot load."""


@runtime_checkable
class LoraBackend(Protocol):
    """A backend whose descriptor implements ``loras``."""

    def validate_lora(
        self,
        name: str,
        model_root: str,
        *,
        model_path: str | Path | None = None,
    ) -> Path:
        """Validate a LoRA reference against this backend's compatibility rules."""


@runtime_checkable
class SourceCanvasBackend(Protocol):
    """A backend with reference modes that keep the source canvas."""

    def edit_canvas_dimensions(self, width: int, height: int, resolution: int | None) -> tuple[int, int]:
        """The output canvas for a ``width`` x ``height`` source."""


@runtime_checkable
class PlanAssetBackend(Protocol):
    """A backend whose render strategies or reference modes need deployment
    assets beyond its bundle and adapters."""

    def validate_plan_assets(self, cfg: Any, plan: ExecutionPlan) -> None:
        """Reject ``plan`` when an asset it needs is not installed."""


@runtime_checkable
class MetadataBackend(Protocol):
    """A backend that records model-specific generation details."""

    def generation_metadata(self, cfg: Any, plan: ExecutionPlan) -> dict[str, Any]:
        """``{"models": {...}, "base": {...}}`` merged into the image manifest."""


@runtime_checkable
class MultipassBackend(Protocol):
    """A backend with render strategies other than ``single-pass``."""

    def render_multipass(
        self, runtime: Any, request: RenderRequest, *, cfg: Any, say: Callable[[str], None],
    ) -> MultipassRender:
        """Render ``request`` with its plan's multi-pass strategy."""


@runtime_checkable
class RefineRuntime(Protocol):
    """A runtime that can redraw: everything else about a redraw (canvas,
    tiling, seeds, traversal) is shared (:func:`imago.backends.refine_tiling.redraw`)."""

    device: Any

    def refine_frame(
        self, frame: Tensor, conditioning: Any, negative: Any, seed: int, settings: RefineSettings,
    ) -> Tensor:
        """Partially denoise one BHWC ``[0, 1]`` RGB frame at its size;
        redraws split alpha off before and re-attach it after."""


def import_model_libraries() -> None:
    """Finish importing transformers on the calling thread.

    Its top-level module initializes lazily and is not safe to import from two
    threads at once: the loser sees a partially initialized ``transformers``
    and fails with "cannot import name ... (most likely due to a circular
    import)". Call this before starting threads that may load models.
    """
    import transformers  # noqa: F401


def prefetch(fn: Callable[[], object]) -> Callable[[], None]:
    """Run ``fn`` on a worker and return a waiter that re-raises its failure."""
    import_model_libraries()
    failure: list[BaseException] = []

    def run() -> None:
        try:
            fn()
        except BaseException as exc:
            failure.append(exc)

    thread = threading.Thread(target=run, name="imago-prefetch", daemon=True)
    thread.start()

    def wait() -> None:
        thread.join()
        if failure:
            raise failure[0]

    return wait
