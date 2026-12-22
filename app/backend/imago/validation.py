"""Fail-fast validation for standalone pipeline configuration and resources."""

from __future__ import annotations

import functools
import ipaddress
import math
import os
import tempfile
from dataclasses import replace
from numbers import Integral, Real
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors import SafetensorError, safe_open

from . import (
    blend,
    color_match,
    dlss5,
    enhancers,
    final_cleanup,
    restoration,
    image_output,
    loaders,
    resolution,
    sampling,
    tonal_balance,
    visual_relay,
)
from .anatomy_review import ON_REJECT_ACTIONS as ANATOMY_ON_REJECT_ACTIONS
from .int8 import INT8_BACKENDS
from .marlin import WEIGHT_ONLY_FP8_BACKENDS
from .negative_prompt import validate_negative_prompt
from .backends.registry import descriptor_for
from .bundles import backend_for_model
from .backends.krea2_contract import STYLE_REFERENCE_ADAPTER
from .planning import ACCELERATION_MODES, resolve_execution_plan
from .profiles import CONFIG_SCHEMA
from .seedvr2 import FP8_BACKENDS

if TYPE_CHECKING:
    from .backends.base import BackendDescriptor
    from .workflow import WorkflowConfig


class DeviceConfigurationError(RuntimeError):
    """Raised when the requested compute device cannot run the pipeline."""


def _positive(value: int | float, option: str) -> None:
    _number(value, option)
    if value <= 0:
        raise ValueError(f"{option} must be greater than zero")


def _number(value: object, option: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{option} must be a finite number")


def _integer(value: object, option: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{option} must be an integer")


def _string(value: object, option: str, *, allow_empty: bool = False) -> None:
    if not isinstance(value, str) or (not allow_empty and not value):
        suffix = "" if allow_empty else " non-empty"
        raise ValueError(f"{option} must be a{suffix} string")


def _paths_overlap(first: Path, second: Path) -> bool:
    return (
        first == second
        or first.is_relative_to(second)
        or second.is_relative_to(first)
    )


def _validate_names_and_text(cfg: WorkflowConfig) -> None:
    """Model names, free text, references, and prompt expansion fields."""
    from .prompt_styles import validate_prompt_style

    if cfg.config_schema != CONFIG_SCHEMA:
        raise ValueError(f"config-schema must be {CONFIG_SCHEMA}")
    validate_prompt_style(cfg.prompt_style, cfg.prompt_prefix)
    for option, value in (
        ("model-root", cfg.model_root),
        ("dit-model", cfg.dit_model_name),
        ("text-encoder-model", cfg.text_encoder_model_name),
        ("vae", cfg.vae_name),
        ("upscale-model", cfg.upscale_model_name),
        ("blend-upscale-model", cfg.blend_upscale_model_name),
        ("aspect-ratio", cfg.aspect_ratio),
        ("sampler", cfg.sampler_name),
        ("scheduler", cfg.scheduler),
        ("tiled-redraw-sampler", cfg.tiled_redraw_sampler_name),
        ("tiled-redraw-scheduler", cfg.tiled_redraw_scheduler),
        ("tiled-redraw-traversal", cfg.tiled_redraw_traversal),
        ("color-match-method", cfg.color_match_method),
        ("blend-mode", cfg.blend_mode),
        ("edit-lora", cfg.edit_lora_name),
        ("visual-relay-mode", cfg.visual_relay_mode),
        ("visual-relay-control", cfg.visual_relay_control_name),
        ("visual-relay-depth-model", cfg.visual_relay_depth_model_name),
        ("structure-control-type", cfg.structure_control_type),
        ("structure-control-mode", cfg.structure_control_mode),
        ("state-dir", cfg.state_dir),
        ("output-dir", cfg.output_dir),
        ("job-output-dir", cfg.job_output_dir),
        ("filename", cfg.filename),
        ("extension", cfg.extension),
        ("time-format", cfg.time_format),
        ("api-host", cfg.api_host),
        ("mcp-host", cfg.mcp_host),
        ("device", cfg.device),
        ("SeedVR2 checkpoint", cfg.seedvr2.dit_model),
        ("SeedVR2 VAE", cfg.seedvr2.vae_model),
    ):
        _string(value, option)
    if cfg.decode_vae_name is not None:
        _string(cfg.decode_vae_name, "decode-vae")
    if cfg.blend_refiner_model_name is not None:
        _string(cfg.blend_refiner_model_name, "blend-refiner-model")
    _string(cfg.subdir, "subdir", allow_empty=True)
    _string(cfg.edit_system_prompt, "edit-system-prompt", allow_empty=True)
    _string(
        cfg.visual_relay_source_prefix,
        "visual-relay-source-prefix",
        allow_empty=True,
    )
    _string(
        cfg.visual_relay_target_prefix,
        "visual-relay-target-prefix",
        allow_empty=True,
    )
    if len(cfg.visual_relay_source_prefix) > visual_relay.MAX_PREFIX_LENGTH:
        raise ValueError(
            "visual-relay-source-prefix must be at most "
            f"{visual_relay.MAX_PREFIX_LENGTH} characters"
        )
    if len(cfg.visual_relay_target_prefix) > visual_relay.MAX_PREFIX_LENGTH:
        raise ValueError(
            "visual-relay-target-prefix must be at most "
            f"{visual_relay.MAX_PREFIX_LENGTH} characters"
        )
    _string(
        cfg.visual_relay_grounding_system_prompt,
        "visual-relay-grounding-system-prompt",
        allow_empty=True,
    )
    for option, value in (
        ("edit-subject-image", cfg.edit_subject_image),
        ("edit-scene-image", cfg.edit_scene_image),
        ("edit-subject-boost-mask", cfg.edit_subject_boost_mask),
        ("structure-control-image", cfg.structure_control_image),
    ):
        if value is not None:
            _string(value, option)
    if not isinstance(cfg.style_reference_images, tuple):
        raise ValueError("style-reference-images must be an immutable tuple")
    if not isinstance(cfg.style_reference_ids, tuple):
        raise ValueError("style-reference-ids must be an immutable tuple")
    for index, image in enumerate(cfg.style_reference_images, start=1):
        _string(image, f"style-reference-image {index}")
    for index, reference_id in enumerate(cfg.style_reference_ids, start=1):
        _string(reference_id, f"style-reference-id {index}")
    if cfg.style_reference_ids and (
        len(cfg.style_reference_ids) != len(cfg.style_reference_images)
    ):
        raise ValueError(
            "style-reference IDs must match the configured images"
        )
    if len(set(cfg.style_reference_ids)) != len(cfg.style_reference_ids):
        raise ValueError("style-reference IDs must be unique")
    if (
        not isinstance(cfg.default_recipe_id, str)
        or not cfg.default_recipe_id
        or not cfg.default_recipe_id.isascii()
        or not all(
            character.isalnum() or character in "-_"
            for character in cfg.default_recipe_id
        )
    ):
        raise ValueError("default-recipe-id is invalid")
    if cfg.prompt is not None:
        _string(cfg.prompt, "prompt", allow_empty=True)
    _string(cfg.negative_prompt, "negative-prompt", allow_empty=True)
    expansion_values = (cfg.prompt_theme, cfg.prompt_index, cfg.prompt_seed)
    if any(value is not None for value in expansion_values):
        if any(value is None for value in expansion_values):
            raise ValueError("prompt theme, index, and seed must be configured together")
        _string(cfg.prompt_theme, "prompt theme")
        _string(cfg.theme_system_prompt, "theme system prompt")
        _integer(cfg.prompt_index, "prompt index")
        _integer(cfg.prompt_seed, "prompt seed")
        if cfg.prompt_index < 0:
            raise ValueError("prompt index must be non-negative")
        if not 0 <= cfg.prompt_seed <= (1 << 64) - 1:
            raise ValueError("prompt seed must be an unsigned 64-bit integer")
    if "/" in cfg.time_format or "\\" in cfg.time_format:
        raise ValueError("time-format must not contain path separators")


def _validate_lora_entries(cfg: WorkflowConfig) -> None:
    """LoRA entries and their trigger buckets."""
    if not isinstance(cfg.loras, list):
        raise ValueError("loras must be a list of (name, strength) pairs")
    for index, item in enumerate(cfg.loras, start=1):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"LoRA {index} must be a (name, strength) pair")
        _string(item[0], f"LoRA {index} name")
        _number(item[1], f"LoRA {index} strength")
    if not isinstance(cfg.lora_trigger_buckets, tuple):
        raise ValueError("LoRA trigger buckets must be an immutable tuple")
    lora_names = {item[0] for item in cfg.loras}
    bucket_names: set[str] = set()
    for index, bucket in enumerate(cfg.lora_trigger_buckets, start=1):
        name = getattr(bucket, "name", None)
        triggers = getattr(bucket, "triggers", None)
        _string(name, f"LoRA trigger bucket {index} name")
        if name not in lora_names:
            raise ValueError(
                f"LoRA trigger bucket {index} does not own a configured LoRA"
            )
        if name in bucket_names:
            raise ValueError(
                f"LoRA trigger bucket {index} duplicates LoRA {name!r}"
            )
        bucket_names.add(name)
        if not isinstance(triggers, tuple):
            raise ValueError(
                f"LoRA trigger bucket {index} triggers must be an immutable tuple"
            )
        seen_triggers: set[str] = set()
        for trigger_index, trigger in enumerate(triggers, start=1):
            _string(
                trigger,
                f"LoRA trigger bucket {index} trigger {trigger_index}",
            )
            if trigger != trigger.strip():
                raise ValueError(
                    f"LoRA trigger bucket {index} trigger {trigger_index} "
                    "must be trimmed"
                )
            if len(trigger) > 32_768:
                raise ValueError(
                    f"LoRA trigger bucket {index} trigger {trigger_index} "
                    "must be at most 32768 characters"
                )
            if trigger in seen_triggers:
                raise ValueError(
                    f"LoRA trigger bucket {index} contains duplicate triggers"
                )
            seen_triggers.add(trigger)


def _validate_value_types(cfg: WorkflowConfig) -> None:
    """Numeric and boolean option types."""
    for option, value in (
        ("batch-size", cfg.batch_size),
        ("steps", cfg.steps),
        ("multiple-of", cfg.multiple_of),
        ("quality", cfg.quality),
        ("seed", cfg.seed),
        ("api-port", cfg.api_port),
        ("mcp-port", cfg.mcp_port),
        ("edit-grounding-px", cfg.edit_grounding_px),
        ("visual-relay-source-longest-side", cfg.visual_relay_source_longest_side),
        ("visual-relay-grounding-px", cfg.visual_relay_grounding_px),
        ("negative-guidance-steps", cfg.negative_guidance_steps),
    ):
        _integer(value, option)
    for option, value in (
        ("megapixels", cfg.megapixels),
        ("cfg", cfg.cfg),
        ("seed-variance-strength", cfg.seed_variance_strength),
        ("seed-variance-percent", cfg.seed_variance_percent),
        ("seed-variance-mask-percent", cfg.seed_variance_mask_percent),
        ("prompt-adherence-strength", cfg.prompt_adherence_strength),
        ("prompt-adherence-text-scale", cfg.prompt_adherence_text_scale),
        ("negative-guidance-strength", cfg.negative_guidance_strength),
        ("edit-lora-strength", cfg.edit_lora_strength),
        ("edit-subject-boost", cfg.edit_subject_boost),
        ("edit-scene-boost", cfg.edit_scene_boost),
        ("visual-relay-depth-strength", cfg.visual_relay_depth_strength),
        ("structure-control-strength", cfg.structure_control_strength),
        (
            "visual-relay-clean-reference-boost",
            cfg.visual_relay_clean_reference_boost,
        ),
        ("color-match-strength", cfg.color_match_strength),
        ("blend-factor", cfg.blend_factor),
        ("dlss5-intensity", cfg.dlss5_intensity),
        ("final-cleanup-strength", cfg.final_cleanup_strength),
        ("restoration-strength", cfg.restoration_strength),
        ("tonal-balance-black-percentile", cfg.tonal_balance_black_percentile),
        ("tonal-balance-white-percentile", cfg.tonal_balance_white_percentile),
        ("tonal-balance-neutral-strength", cfg.tonal_balance_neutral_strength),
    ):
        _number(value, option)
    for option, value in (
        ("run-tiled-redraw", cfg.run_tiled_redraw),
        ("run-color-match", cfg.run_color_match),
        ("run-seedvr2", cfg.run_seedvr2),
        ("run-blend", cfg.run_blend),
        ("run-model-upscale", cfg.run_model_upscale),
        ("run-dlss5", cfg.run_dlss5),
        ("final-cleanup", cfg.run_final_cleanup),
        ("tonal-balance", cfg.run_tonal_balance),
        ("save", cfg.save),
        ("save-intermediates", cfg.save_intermediates),
        ("service-mode", cfg.service_mode),
        ("mcp-enabled", cfg.mcp_enabled),
        ("anatomy-review", cfg.anatomy_review),
        ("vae-degrid", cfg.vae_degrid),
        ("seedvr2-degrid", cfg.seedvr2.degrid),
    ):
        if not isinstance(value, bool):
            raise ValueError(f"{option} must be true or false")


def _validate_backend_inputs(cfg: WorkflowConfig, descriptor: BackendDescriptor) -> None:
    """Inputs the selected backend must declare support for."""
    if cfg.edit_source_image:
        if cfg.edit_mode == "inpaint" and not cfg.edit_mask_image:
            raise ValueError("inpaint requires an edit mask")
        if not 0 <= cfg.edit_strength <= 1:
            raise ValueError("edit strength must be between 0 and 1")
    if descriptor.implements("negative_guidance"):
        validate_negative_prompt(cfg.negative_prompt)


def validate_param_assets(cfg: WorkflowConfig) -> None:
    """Enabled backend parameters need the bundle component their backend
    names for them (``BackendDescriptor.param_roles``) to be installed."""
    from .backends.configuration import RuntimeEnvironment
    from .backends.registry import descriptor_for
    from .bundles import resolve_bundle

    foundation = resolve_execution_plan(cfg).render.foundation
    descriptor = descriptor_for(foundation.backend_id)
    enabled = [(param, role) for param, role in descriptor.param_roles.items() if getattr(cfg, param, False)]
    if not enabled:
        return
    bundle = resolve_bundle(RuntimeEnvironment.from_config(cfg), foundation.model, foundation.backend_id)
    for param, role in enabled:
        component = next((c for c in bundle.components if c.role == role), None)
        if component is None or not component.installed(cfg.model_root):
            asset = f" ({component.asset})" if component is not None else ""
            raise ValueError(f"{param} needs the {descriptor.display_name} {role} asset{asset}")


def _validate_runtime_settings(cfg: WorkflowConfig) -> None:
    """Ranges, numeric backends, output format, and service addresses."""
    loaders.normalize_model_root(cfg.model_root)
    _positive(cfg.batch_size, "batch-size")
    _positive(cfg.steps, "steps")
    _positive(cfg.negative_guidance_steps, "negative-guidance-steps")
    _positive(cfg.megapixels, "megapixels")
    _positive(cfg.multiple_of, "multiple-of")
    if cfg.multiple_of % 8:
        raise ValueError("multiple-of must be divisible by 8")
    if cfg.anatomy_review:
        _positive(cfg.anatomy_review_attempts, "anatomy-review-attempts")
        _positive(cfg.anatomy_review_grounding_px, "anatomy-review-grounding-px")
        _positive(
            cfg.anatomy_review_max_new_tokens,
            "anatomy-review-max-new-tokens",
        )
        if cfg.anatomy_review_on_reject not in ANATOMY_ON_REJECT_ACTIONS:
            choices = ", ".join(ANATOMY_ON_REJECT_ACTIONS)
            raise ValueError(
                f"anatomy-review-on-reject must be one of: {choices}"
            )
        if not cfg.anatomy_review_instruction.strip():
            raise ValueError("anatomy-review-instruction must not be empty")
    _positive(cfg.quality, "quality")
    if cfg.quality > 100:
        raise ValueError("quality must be between 1 and 100")
    _positive(cfg.cfg, "cfg")
    if not 0 <= cfg.negative_guidance_strength <= 1:
        raise ValueError(
            "negative-guidance-strength must be between 0 and 1"
        )
    if cfg.negative_guidance_strength:
        if cfg.cfg != 1.0:
            raise ValueError(
                "negative-guidance-strength requires cfg=1"
            )
        if cfg.run_tiled_redraw and cfg.tiled_redraw_cfg != 1.0:
            raise ValueError(
                "negative-guidance-strength requires tiled-redraw-cfg=1"
            )
        if not cfg.negative_prompt.strip():
            raise ValueError(
                "negative-guidance-strength requires a negative prompt"
            )
    if cfg.dtype not in {torch.bfloat16, torch.float16, torch.float32}:
        raise ValueError(f"unsupported model dtype {cfg.dtype}")
    if cfg.fp8_backend not in WEIGHT_ONLY_FP8_BACKENDS:
        raise ValueError(f"unsupported weight-only FP8 backend {cfg.fp8_backend!r}")
    if cfg.int8_backend not in INT8_BACKENDS:
        raise ValueError(f"unsupported INT8 ConvRot backend {cfg.int8_backend!r}")
    if cfg.acceleration_mode not in ACCELERATION_MODES:
        raise ValueError(
            f"unsupported acceleration mode {cfg.acceleration_mode!r}"
        )
    if cfg.extension not in {"png", "jpg", "jpeg", "webp"}:
        raise ValueError("extension must be png, jpg, jpeg, or webp")
    try:
        api_address = ipaddress.ip_address(cfg.api_host)
    except ValueError as exc:
        raise ValueError("api-host must be a loopback IP address") from exc
    if not api_address.is_loopback:
        raise ValueError("api-host must be a loopback IP address")
    if not 1 <= cfg.api_port <= 65535:
        raise ValueError("api-port must be between 1 and 65535")
    try:
        mcp_address = ipaddress.ip_address(cfg.mcp_host)
    except ValueError as exc:
        raise ValueError("mcp-host must be a loopback IP address") from exc
    if not mcp_address.is_loopback:
        raise ValueError("mcp-host must be a loopback IP address")
    if not 1 <= cfg.mcp_port <= 65535:
        raise ValueError("mcp-port must be between 1 and 65535")
    if cfg.service_mode and cfg.mcp_enabled and cfg.batch_size != 1:
        raise ValueError(
            "MCP service mode requires batch-size=1 so each generation "
            "produces exactly one image"
        )
    if (
        cfg.service_mode
        and cfg.mcp_enabled
        and mcp_address == api_address
        and cfg.mcp_port == cfg.api_port
    ):
        raise ValueError("mcp-port must differ from api-port on the same host")
    if cfg.service_mode:
        output_root = Path(
            os.path.abspath(os.path.expanduser(cfg.output_dir))
        )
        job_output_root = Path(
            os.path.abspath(os.path.expanduser(cfg.job_output_dir))
        )
        if _paths_overlap(output_root, job_output_root):
            raise ValueError(
                "output-dir and job-output-dir must be separate, "
                "non-overlapping directories"
            )


def _validate_sampling_and_edit(cfg: WorkflowConfig, descriptor: BackendDescriptor) -> None:
    """Sampler, seed variance, prompt adherence, and identity edit settings."""
    if cfg.sampler_name not in sampling.SAMPLERS:
        raise ValueError(f"unsupported sampler {cfg.sampler_name!r}")
    if cfg.scheduler not in descriptor.schedulers:
        raise ValueError(f"unsupported scheduler {cfg.scheduler!r}")
    if not 0 <= cfg.seed_variance_strength <= 100:
        raise ValueError("seed-variance-strength must be between 0 and 100")
    if not 0 < cfg.seed_variance_percent <= 100:
        raise ValueError("seed-variance-percent must be greater than 0 and at most 100")
    if not 0 <= cfg.seed_variance_mask_percent < 100:
        raise ValueError("seed-variance-mask-percent must be at least 0 and below 100")
    if cfg.seed_variance_distribution not in enhancers.SEED_VARIANCE_DISTRIBUTIONS:
        raise ValueError(
            "seed-variance-distribution must be uniform or gaussian"
        )
    if cfg.seed_variance_granularity not in enhancers.SEED_VARIANCE_GRANULARITIES:
        raise ValueError("seed-variance-granularity must be values or tokens")
    if cfg.seed_variance_mask_starts_at not in enhancers.SEED_VARIANCE_MASK_POSITIONS:
        raise ValueError(
            "seed-variance-mask-starts-at must be beginning or end"
        )
    if not 0 <= cfg.prompt_adherence_strength <= 2:
        raise ValueError("prompt-adherence-strength must be between 0 and 2")
    if not 0.25 <= cfg.prompt_adherence_text_scale <= 4:
        raise ValueError("prompt-adherence-text-scale must be between 0.25 and 4")
    if not 0 <= cfg.edit_grounding_px <= 4096:
        raise ValueError("edit-grounding-px must be between 0 and 4096")
    if cfg.edit_lora_strength < 0:
        raise ValueError("edit-lora-strength must be non-negative")
    if cfg.edit_enabled and cfg.edit_lora_strength == 0:
        raise ValueError(
            "edit-lora-strength must be greater than zero in edit mode"
        )
    if not 0 <= cfg.edit_subject_boost <= 1000:
        raise ValueError("edit-subject-boost must be between 0 and 1000")
    if not 0 <= cfg.edit_scene_boost <= 1000:
        raise ValueError("edit-scene-boost must be between 0 and 1000")
    if cfg.edit_scene_image is not None and not cfg.edit_enabled:
        raise ValueError("edit-scene-image requires edit-subject-image")
    if cfg.edit_subject_boost_mask is not None and not cfg.edit_enabled:
        raise ValueError(
            "edit-subject-boost-mask requires edit-subject-image"
        )
    if cfg.edit_enabled and cfg.run_tiled_redraw:
        raise ValueError(
            "tiled redraw is not supported in identity edit mode"
        )


def _validate_visual_guidance(cfg: WorkflowConfig) -> None:
    """Visual relay and structure control."""
    if cfg.visual_relay_mode not in visual_relay.MODES:
        raise ValueError(
            "visual-relay-mode must be off, fast, or fidelity"
        )
    if cfg.visual_relay_mode != "off":
        if cfg.edit_enabled:
            raise ValueError(
                "visual relay cannot be combined with uploaded Identity Edit "
                "references"
            )
        if cfg.batch_size != 1:
            raise ValueError("visual relay requires batch-size=1")
        if cfg.cfg != 1.0:
            raise ValueError("visual relay requires cfg=1")
        if cfg.negative_guidance_strength:
            raise ValueError(
                "visual relay does not support negative-conditioning guidance"
            )
        if cfg.seed_variance_strength:
            raise ValueError("visual relay does not support seed variance")
        if (
            cfg.prompt_adherence_strength
            or cfg.prompt_adherence_text_scale != 1.0
        ):
            raise ValueError("visual relay requires prompt adherence to be disabled")
        if cfg.anatomy_review:
            raise ValueError("visual relay does not support anatomy review")
        if cfg.run_tiled_redraw:
            raise ValueError("visual relay does not support tiled redraw")
        if not 256 <= cfg.visual_relay_source_longest_side <= 2048:
            raise ValueError(
                "visual-relay-source-longest-side must be between 256 and 2048"
            )
        if cfg.visual_relay_source_longest_side % 32:
            raise ValueError(
                "visual-relay-source-longest-side must be divisible by 32"
            )
        if not 0 <= cfg.visual_relay_grounding_px <= 4096:
            raise ValueError(
                "visual-relay-grounding-px must be between 0 and 4096"
            )
        if not 0 < cfg.visual_relay_depth_strength <= 2:
            raise ValueError(
                "visual-relay-depth-strength must be greater than 0 and at most 2"
            )
        if not 0 <= cfg.visual_relay_clean_reference_boost <= 1000:
            raise ValueError(
                "visual-relay-clean-reference-boost must be between 0 and 1000"
            )
        if (
            cfg.visual_relay_mode == "fidelity"
            and cfg.visual_relay_clean_reference_boost == 0
        ):
            raise ValueError(
                "visual relay fidelity requires a positive clean-reference boost"
            )
    if cfg.structure_control_type != "depth":
        raise ValueError("structure-control-type must be depth")
    if cfg.structure_control_mode not in visual_relay.MODES - {"off"}:
        raise ValueError(
            "structure-control-mode must be fast or fidelity"
        )
    if not 0 < cfg.structure_control_strength <= 2:
        raise ValueError(
            "structure-control-strength must be greater than 0 and at most 2"
        )
    if cfg.structure_control_enabled:
        if cfg.edit_enabled:
            raise ValueError(
                "structure control cannot be combined with uploaded Identity "
                "Edit references"
            )
        if cfg.visual_relay_mode != "off":
            raise ValueError(
                "structure control cannot be combined with visual relay"
            )
        if cfg.batch_size != 1:
            raise ValueError("structure control requires batch-size=1")
        if cfg.cfg != 1.0:
            raise ValueError("structure control requires cfg=1")
        if cfg.negative_guidance_strength:
            raise ValueError(
                "structure control does not support negative-conditioning "
                "guidance"
            )
        if cfg.seed_variance_strength:
            raise ValueError(
                "structure control does not support seed variance"
            )
        if (
            cfg.prompt_adherence_strength
            or cfg.prompt_adherence_text_scale != 1.0
        ):
            raise ValueError(
                "structure control requires prompt adherence to be disabled"
            )
        if cfg.anatomy_review:
            raise ValueError(
                "structure control does not support anatomy review"
            )
        if cfg.run_tiled_redraw:
            raise ValueError(
                "structure control does not support tiled redraw"
            )
        if (
            cfg.structure_control_mode == "fidelity"
            and cfg.visual_relay_clean_reference_boost == 0
        ):
            raise ValueError(
                "structure control fidelity requires a positive "
                "clean-reference boost"
            )


def _validate_style_reference(cfg: WorkflowConfig) -> None:
    """Style reference settings."""
    if cfg.style_reference_enabled:
        reference_count = len(cfg.style_reference_images)
        if not 1 <= reference_count <= 2:
            raise ValueError("Style Reference requires one or two images")
        if cfg.steps != 8:
            raise ValueError("Style Reference requires exactly 8 steps")
        if cfg.cfg != 1.0:
            raise ValueError("Style Reference requires CFG 1")
        if cfg.edit_enabled:
            raise ValueError(
                "Style Reference cannot be combined with Identity Edit"
            )
        if cfg.structure_control_enabled:
            raise ValueError(
                "Style Reference cannot be combined with structure control"
            )
        if cfg.visual_relay_mode != "off":
            raise ValueError(
                "Style Reference cannot be combined with visual relay"
            )
        if cfg.performance_mode != "standard":
            raise ValueError(
                "Style Reference requires Standard performance"
            )
        if cfg.variation_mode != "stable":
            raise ValueError("Style Reference requires Stable variation")
        if cfg.batch_size != 1:
            raise ValueError("Style Reference requires batch-size=1")
        loras = cfg.resolve_loras()
        lora_catalog = cfg.resolve_lora_catalog()
        compatible_names = {
            name
            for name, entry in lora_catalog.items()
            if (
                entry.kind == "character"
                or entry.style_reference_compatible
            )
        }
        character_count = sum(
            lora_catalog.get(name) is not None
            and lora_catalog[name].kind == "character"
            for name, _strength in loras
        )
        if character_count > 1 or any(
            name not in compatible_names for name, _strength in loras
        ):
            raise ValueError(
                "Style Reference supports at most one catalogued character "
                "and only explicitly compatible LoRAs"
            )
        if cfg.negative_guidance_strength:
            raise ValueError(
                "Style Reference does not support negative-conditioning "
                "guidance"
            )
        if cfg.seed_variance_strength:
            raise ValueError(
                "Style Reference does not support seed variance"
            )
        if (
            cfg.prompt_adherence_strength
            or cfg.prompt_adherence_text_scale != 1.0
        ):
            raise ValueError(
                "Style Reference requires prompt adherence to be disabled"
            )
        if cfg.anatomy_review:
            raise ValueError(
                "Style Reference does not support anatomy review"
            )
        if cfg.run_tiled_redraw:
            raise ValueError(
                "Style Reference does not support tiled redraw"
            )


def _validate_canvas_and_loras(cfg: WorkflowConfig) -> None:
    """Stage prerequisites, seed, active LoRAs, and canvas size."""
    if cfg.run_color_match and not cfg.run_tiled_redraw:
        raise ValueError("ColorMatch requires tiled redraw")
    if cfg.run_blend and not cfg.run_seedvr2:
        raise ValueError("blend requires SeedVR2")
    if not 0 <= cfg.seed <= (1 << 64) - 1:
        raise ValueError("seed must be an unsigned 64-bit integer")
    for index, (name, strength) in enumerate(cfg.resolve_loras(), start=1):
        _string(name, f"LoRA {index} name")
        _number(strength, f"LoRA {index} strength")
    if (cfg.width is None) != (cfg.height is None):
        raise ValueError("width and height must be configured together")
    if cfg.width is not None:
        _integer(cfg.width, "width")
        _integer(cfg.height, "height")
        _positive(cfg.width, "width")
        _positive(cfg.height, "height")
        if cfg.width % 8 or cfg.height % 8:
            raise ValueError("width and height must be multiples of 8")
    else:
        cfg.resolve_size()


def _validate_enhancements(cfg: WorkflowConfig) -> None:
    """Tiled redraw, upscalers, DLSS5, SeedVR2, and finishing stages."""
    if cfg.run_tiled_redraw:
        _integer(cfg.tiled_redraw_steps, "tiled-redraw-steps")
        _integer(cfg.tiled_redraw_seed, "tiled-redraw-seed")
        _integer(cfg.tiled_redraw_mask_blur, "tiled redraw mask blur")
        _integer(cfg.tiled_redraw_tile_padding, "tiled redraw tile padding")
        _number(cfg.tiled_redraw_upscale_by, "tiled-redraw-upscale-by")
        _number(cfg.tiled_redraw_denoise, "tiled-redraw-denoise")
        _number(cfg.tiled_redraw_cfg, "tiled redraw cfg")
        _positive(cfg.tiled_redraw_steps, "tiled-redraw-steps")
        _positive(cfg.tiled_redraw_upscale_by, "tiled-redraw-upscale-by")
        refine = descriptor_for(backend_for_model(
            cfg.model_root, cfg.tiled_redraw_model_name or cfg.dit_model_name,
        ))
        if not refine.supports("refine") or refine.refine_defaults is None:
            raise ValueError(f"{refine.display_name} does not support refinement")
        if cfg.tiled_redraw_sampler_name not in refine.samplers:
            raise ValueError(
                f"{refine.display_name} refine does not support sampler "
                f"{cfg.tiled_redraw_sampler_name!r}; choose one of: {', '.join(refine.samplers)}"
            )
        if cfg.tiled_redraw_scheduler not in refine.schedulers:
            raise ValueError(
                f"{refine.display_name} refine does not support scheduler "
                f"{cfg.tiled_redraw_scheduler!r}; choose one of: {', '.join(refine.schedulers)}"
            )
        if cfg.tiled_redraw_cfg != 1.0 and not refine.refine_defaults.guidance:
            raise ValueError(f"{refine.display_name} refine requires CFG 1")
        if cfg.tiled_redraw_cfg < 1.0:
            raise ValueError("tiled redraw cfg must be at least 1")
        if cfg.tiled_redraw_traversal not in {
            "checkerboard",
            "linear",
            "disabled",
        }:
            raise ValueError(
                "unsupported tiled redraw traversal "
                f"{cfg.tiled_redraw_traversal!r}"
            )
        if not 0 <= cfg.tiled_redraw_denoise <= 1:
            raise ValueError("tiled-redraw-denoise must be between 0 and 1")
        if not 0 <= cfg.tiled_redraw_seed <= (1 << 64) - 1:
            raise ValueError("tiled-redraw-seed must be an unsigned 64-bit integer")
        if cfg.tiled_redraw_mask_blur < 0:
            raise ValueError("tiled redraw mask blur must be non-negative")
        if cfg.tiled_redraw_tile_padding < 0:
            raise ValueError("tiled redraw tile padding must be non-negative")
    if cfg.run_model_upscale:
        _string(cfg.model_upscale_name, "model-upscale-model")
        _integer(cfg.model_upscale_resolution, "model-upscale-resolution")
        if not 64 <= cfg.model_upscale_resolution <= 4096:
            raise ValueError("model-upscale-resolution must be between 64 and 4096")
        if cfg.run_seedvr2 or cfg.run_tiled_redraw or cfg.run_blend:
            raise ValueError(
                "model upscale cannot be combined with tiled redraw, SeedVR2, or blend"
            )
    dlss5.validate_controls(
        intensity=cfg.dlss5_intensity,
        style=cfg.dlss5_style,
        tone=cfg.dlss5_tone,
        structure=cfg.dlss5_structure,
        skin=cfg.dlss5_skin,
        auto_mask=cfg.dlss5_auto_mask,
    )
    dlss5.parse_seed(cfg.dlss5_seed)
    if cfg.dlss5_position not in dlss5.POSITIONS:
        raise ValueError("dlss5-position must be 'before-upscale' or 'final'")
    if cfg.run_dlss5 and torch.device(cfg.device).type not in {"cpu", "cuda"}:
        raise ValueError("DLSS 5 requires a CPU or CUDA device")
    if cfg.run_seedvr2:
        _integer(cfg.seedvr2.resolution, "seedvr2-resolution")
        _integer(cfg.seedvr2.max_resolution, "seedvr2-max-resolution")
        _integer(cfg.seedvr2.sample_steps, "SeedVR2 sample steps")
        _integer(cfg.seedvr2.seed, "seedvr2-seed")
        _integer(cfg.seedvr2.vae_tile, "SeedVR2 VAE tile")
        _integer(cfg.seedvr2.vae_tile_overlap, "SeedVR2 VAE tile overlap")
        if cfg.seedvr2.model_dir is not None:
            _string(cfg.seedvr2.model_dir, "SeedVR2 model_dir")
        if cfg.seedvr2.embeds_dir is not None:
            _string(cfg.seedvr2.embeds_dir, "SeedVR2 embeds_dir")
        _positive(cfg.seedvr2.resolution, "seedvr2-resolution")
        _positive(cfg.seedvr2.max_resolution, "seedvr2-max-resolution")
        _positive(cfg.seedvr2.sample_steps, "SeedVR2 sample steps")
        if not 0 <= cfg.seedvr2.seed <= (1 << 32) - 1:
            raise ValueError("seedvr2-seed must be an unsigned 32-bit integer")
        if cfg.seedvr2.color_correction not in {"none", "wavelet", "adain", "lab"}:
            raise ValueError(
                f"unsupported SeedVR2 color correction {cfg.seedvr2.color_correction!r}"
            )
        if cfg.seedvr2.dtype not in {"bfloat16", "float16", "float32"}:
            raise ValueError(f"unsupported SeedVR2 dtype {cfg.seedvr2.dtype!r}")
        if cfg.seedvr2.fp8_backend not in FP8_BACKENDS:
            raise ValueError(
                f"unsupported SeedVR2 FP8 backend {cfg.seedvr2.fp8_backend!r}"
            )
        if cfg.seedvr2.vae_tile:
            _positive(cfg.seedvr2.vae_tile, "seedvr2 vae_tile")
            if not 0 <= cfg.seedvr2.vae_tile_overlap < cfg.seedvr2.vae_tile:
                raise ValueError(
                    "SeedVR2 VAE tile overlap must be non-negative and smaller than the tile"
                )
    if not 0 <= cfg.color_match_strength <= 1:
        raise ValueError("color-match-strength must be between 0 and 1")
    if cfg.color_match_method not in color_match.METHODS:
        raise ValueError(f"unsupported color-match method {cfg.color_match_method!r}")
    if not 0 <= cfg.blend_factor <= 1:
        raise ValueError("blend-factor must be between 0 and 1")
    if cfg.blend_mode not in blend.MODES:
        raise ValueError(f"unsupported blend mode {cfg.blend_mode!r}")
    final_cleanup.validate_strength(cfg.final_cleanup_strength)
    restoration.validate_mode(cfg.restoration_mode)
    restoration.validate_strength(cfg.restoration_strength)
    tonal_balance.validate_percentiles(
        cfg.tonal_balance_black_percentile,
        cfg.tonal_balance_white_percentile,
    )
    if not 0 <= cfg.tonal_balance_neutral_strength <= 1:
        raise ValueError(
            "tonal-balance-neutral-strength must be between 0 and 1"
        )


def _validate_mode_combinations(cfg: WorkflowConfig) -> None:
    """Fast/Explore and DLSS5 combinations with other features."""
    if cfg.performance_mode == "fast" or cfg.variation_mode == "explore":
        if cfg.negative_guidance_strength:
            raise ValueError(
                "Fast performance and Explore variation do not support "
                "negative guidance"
            )
        if cfg.seed_variance_strength:
            raise ValueError(
                "Fast performance and Explore variation do not support "
                "seed variance"
            )
        if cfg.prompt_adherence_strength:
            raise ValueError(
                "Fast performance and Explore variation do not support "
                "prompt-adherence shaping"
            )
    if cfg.run_dlss5 and cfg.dlss5_intensity > 0:
        output_size = resolution.expected_output_dimensions(
            *cfg.resolve_size(),
            tiled_redraw_enabled=cfg.run_tiled_redraw,
            tiled_redraw_upscale_by=cfg.tiled_redraw_upscale_by,
            seedvr2_enabled=cfg.run_seedvr2,
            seedvr2_resolution=cfg.seedvr2.resolution,
            seedvr2_max_resolution=cfg.seedvr2.max_resolution,
            model_upscale_enabled=cfg.run_model_upscale,
            model_upscale_resolution=cfg.model_upscale_resolution,
        )
        if cfg.dlss5_position == "before-upscale":
            output_size = cfg.resolve_size()
        if min(output_size) < 33:
            raise ValueError("DLSS 5 needs at least 33 pixels on each input side")


def validate_settings(cfg: WorkflowConfig) -> None:
    """Validate values without touching the filesystem or loading models."""
    _validate_names_and_text(cfg)
    _validate_lora_entries(cfg)
    _validate_value_types(cfg)
    descriptor = descriptor_for(backend_for_model(cfg.model_root, cfg.dit_model_name))
    _validate_backend_inputs(cfg, descriptor)
    _validate_runtime_settings(cfg)
    _validate_sampling_and_edit(cfg, descriptor)
    _validate_visual_guidance(cfg)
    _validate_style_reference(cfg)
    _validate_canvas_and_loras(cfg)
    _validate_enhancements(cfg)
    _validate_mode_combinations(cfg)
    resolve_execution_plan(cfg)


def _required_model(cfg: WorkflowConfig, kind: str, name: str, label: str) -> Path:
    if kind == "diffusion_models":
        return Path(loaders.require_generation_model(name, cfg.model_root))
    return Path(loaders.require_model(kind, name, cfg.model_root, label))


def _required_seedvr2_model(cfg: WorkflowConfig, name: str, label: str) -> Path:
    path = Path(name).expanduser()
    if not path.is_absolute():
        model_dir = cfg.seedvr2.model_dir or os.path.join(cfg.model_root, "SEEDVR2")
        model_dir_path = Path(model_dir).expanduser()
        if not model_dir_path.is_absolute():
            raise ValueError("SeedVR2 model_dir must be an absolute path")
        path = model_dir_path / path
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    if not os.access(path, os.R_OK):
        raise PermissionError(f"{label} is not readable: {path}")
    return path


def _required_input_file(name: str, label: str) -> Path:
    path = Path(name).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    if not os.access(path, os.R_OK):
        raise PermissionError(f"{label} is not readable: {path}")
    return path


@functools.lru_cache(maxsize=128)
def _inspect_edit_vision_weights(
    path: str, mtime_ns: int, size: int,
) -> str | None:
    del mtime_ns, size
    prefix = "model.visual."
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        visual_keys = [
            key for key in checkpoint.keys()
            if key.startswith(prefix)
        ]
        if not visual_keys:
            return (
                "identity edit requires a Qwen3-VL checkpoint with vision weights"
            )
        quantized = any(
            key.endswith(".comfy_quant")
            or checkpoint.get_slice(key).get_dtype().startswith("F8")
            for key in visual_keys
        )
    if quantized:
        return (
            "grounded editing currently requires compute-dtype Qwen "
            "vision weights"
        )
    return None


def _validate_edit_vision_weights(text_encoder: Path) -> None:
    st = text_encoder.stat()
    error = _inspect_edit_vision_weights(
        str(text_encoder), st.st_mtime_ns, st.st_size
    )
    if error is not None:
        raise ValueError(error)


@functools.lru_cache(maxsize=128)
def _inspect_depth_control_dit_weights(
    path: str, mtime_ns: int, size: int,
) -> str | None:
    del mtime_ns, size
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        keys = set(checkpoint.keys())
    has_first = any(
        key == "first.weight" or key.endswith(".first.weight")
        for key in keys
    )
    has_block_q = any(
        key == "blocks.0.attn.wq.weight"
        or key.endswith(".blocks.0.attn.wq.weight")
        for key in keys
    )
    if not (has_first and has_block_q):
        return "depth control requires a Krea 2 DiT checkpoint"
    return None


def _validate_depth_control_dit_weights(dit: Path) -> None:
    """Ensure the DiT checkpoint is a Krea 2 model (any supported precision)."""
    st = dit.stat()
    error = _inspect_depth_control_dit_weights(
        str(dit), st.st_mtime_ns, st.st_size
    )
    if error is not None:
        raise ValueError(error)


def validate_identity_edit_models(cfg: WorkflowConfig) -> None:
    """Validate the deployment resources required before queuing an edit."""
    _required_model(
        cfg,
        "loras",
        cfg.edit_lora_name,
        "Identity Edit adapter",
    )
    text_encoder = _required_model(
        cfg,
        "text_encoders",
        cfg.text_encoder_model_name,
        "text encoder",
    )
    _validate_edit_vision_weights(text_encoder)


def identity_edit_models_available(cfg: WorkflowConfig) -> bool:
    """Return whether this deployment can execute Identity Edit jobs."""
    try:
        validate_identity_edit_models(cfg)
    except (
        FileNotFoundError,
        PermissionError,
        OSError,
        SafetensorError,
        ValueError,
    ):
        return False
    return True


def validate_visual_relay_models(cfg: WorkflowConfig) -> None:
    """Validate the deployment resources required by the selected relay mode."""
    dit = _required_model(
        cfg,
        "diffusion_models",
        cfg.dit_model_name,
        "Krea 2 checkpoint",
    )
    _validate_depth_control_dit_weights(dit)
    _required_model(
        cfg,
        "controlnet",
        cfg.visual_relay_control_name,
        "visual relay depth ControlNet-LoRA",
    )
    visual_relay.validate_depth_model(
        cfg.model_root,
        cfg.visual_relay_depth_model_name,
    )
    text_encoder = _required_model(
        cfg,
        "text_encoders",
        cfg.text_encoder_model_name,
        "text encoder",
    )
    _validate_edit_vision_weights(text_encoder)
    if cfg.visual_relay_mode == "fidelity":
        _required_model(
            cfg,
            "loras",
            cfg.edit_lora_name,
            "visual relay Identity Edit adapter",
        )


def visual_relay_models_available(
    cfg: WorkflowConfig,
    mode: str,
) -> bool:
    """Return whether this deployment can execute one visual relay mode."""
    try:
        validate_visual_relay_models(
            replace(cfg, visual_relay_mode=mode)
        )
    except (
        FileNotFoundError,
        PermissionError,
        OSError,
        SafetensorError,
        ValueError,
    ):
        return False
    return True


def validate_structure_control_models(cfg: WorkflowConfig) -> None:
    """Validate resources shared by uploaded depth-control jobs."""
    dit = _required_model(
        cfg,
        "diffusion_models",
        cfg.dit_model_name,
        "Krea 2 checkpoint",
    )
    _validate_depth_control_dit_weights(dit)
    _required_model(
        cfg,
        "controlnet",
        cfg.visual_relay_control_name,
        "structure depth ControlNet-LoRA",
    )
    visual_relay.validate_depth_model(
        cfg.model_root,
        cfg.visual_relay_depth_model_name,
    )
    text_encoder = _required_model(
        cfg,
        "text_encoders",
        cfg.text_encoder_model_name,
        "text encoder",
    )
    _validate_edit_vision_weights(text_encoder)
    if cfg.structure_control_mode == "fidelity":
        _required_model(
            cfg,
            "loras",
            cfg.edit_lora_name,
            "structure control Identity Edit adapter",
        )


def structure_control_models_available(
    cfg: WorkflowConfig,
    mode: str = "fast",
) -> bool:
    """Return whether uploaded depth control can execute on this deployment."""
    try:
        validate_structure_control_models(
            replace(cfg, structure_control_mode=mode)
        )
    except (
        FileNotFoundError,
        PermissionError,
        OSError,
        SafetensorError,
        ValueError,
    ):
        return False
    return True


def validate_style_reference_models(cfg: WorkflowConfig) -> None:
    """Validate deployment assets used by Ostris Style Reference."""

    _required_model(
        cfg,
        "diffusion_models",
        cfg.dit_model_name,
        "Style Reference checkpoint",
    )
    _required_model(
        cfg,
        "loras",
        STYLE_REFERENCE_ADAPTER,
        "Ostris Style Reference adapter",
    )
    for name, strength in cfg.resolve_loras():
        if strength:
            _required_model(
                cfg,
                "loras",
                name,
                "Style Reference character adapter",
            )
    text_encoder = _required_model(
        cfg,
        "text_encoders",
        cfg.text_encoder_model_name,
        "text encoder",
    )
    _validate_edit_vision_weights(text_encoder)
    _required_model(cfg, "vae", cfg.vae_name, "image VAE")
    _required_model(
        cfg,
        "vae",
        cfg.decode_vae_name or cfg.vae_name,
        "decode VAE",
    )


def style_reference_models_available(cfg: WorkflowConfig) -> bool:
    """Return whether the deployment can execute Style Reference jobs."""

    try:
        validate_style_reference_models(cfg)
    except (
        FileNotFoundError,
        PermissionError,
        OSError,
        SafetensorError,
        ValueError,
    ):
        return False
    return True


def validate_models(cfg: WorkflowConfig) -> None:
    """Ensure every checkpoint needed by enabled stages exists and is readable."""
    from .backends.registry import resolve_backend
    from .bundles import resolve_bundle

    plan = resolve_execution_plan(cfg)
    backend = resolve_backend(plan)
    foundation = plan.render.foundation
    adapters = (
        *foundation.static_adapters,
        *foundation.runtime_adapters,
    )
    relative_models = [
        foundation.model,
        foundation.text_encoder,
        foundation.vae,
        *(adapter.model for adapter in adapters if adapter.strength),
    ]
    if cfg.run_tiled_redraw:
        relative_models.append(cfg.upscale_model_name)
    if cfg.run_blend and cfg.run_seedvr2:
        relative_models.append(cfg.blend_upscale_model_name)
        if cfg.blend_refiner_model_name:
            relative_models.append(cfg.blend_refiner_model_name)
    if any(not Path(name).expanduser().is_absolute() for name in relative_models):
        root = Path(loaders.normalize_model_root(cfg.model_root))
        if not root.is_dir():
            raise FileNotFoundError(f"model-root directory not found: {root}")

    bundle = resolve_bundle(cfg, foundation.model, foundation.backend_id)
    backend.validate_assets(cfg.model_root, bundle)

    dit_path = Path(
        loaders.resolve_model("diffusion_models", bundle.component("dit").name, cfg.model_root)
    )
    text_encoder: Path | None = None
    descriptor = backend.descriptor
    if descriptor.local_finetune_assets == "configured":
        # Configured components are outside the bundle completeness check.
        text_encoder = _required_model(
            cfg, "text_encoders", foundation.text_encoder, "text encoder",
        )
        _required_model(cfg, "vae", foundation.vae, "image VAE")
        _required_model(cfg, "vae", foundation.decode_vae, "decode VAE")
    else:
        if cfg.edit_enabled:
            text_encoder = _required_model(
                cfg, "text_encoders", foundation.text_encoder, "text encoder",
            )
        if foundation.decode_vae != foundation.vae:
            _required_model(cfg, "vae", foundation.decode_vae, "decode VAE")

    for adapter in adapters:
        if not adapter.strength:
            continue
        _required_model(
            cfg, "loras", adapter.model,
            f"{adapter.role} adapter {adapter.model!r}",
        )
        if adapter.role not in descriptor.builtin_adapter_roles:
            backend.validate_lora(
                adapter.model, cfg.model_root, model_path=dit_path,
            )

    if cfg.edit_source_image:
        _required_input_file(cfg.edit_source_image, "edit source image")
        for idx, ref_path in enumerate(cfg.edit_reference_images, start=2):
            _required_input_file(ref_path, f"edit reference image {idx}")
        if cfg.edit_mask_image:
            _required_input_file(cfg.edit_mask_image, "edit mask image")
    if cfg.edit_enabled:
        _required_input_file(cfg.edit_subject_image, "edit subject image")
        if cfg.edit_scene_image is not None:
            _required_input_file(cfg.edit_scene_image, "edit scene image")
        if cfg.edit_subject_boost_mask is not None:
            _required_input_file(
                cfg.edit_subject_boost_mask,
                "edit subject boost mask",
            )
        if text_encoder is not None:
            _validate_edit_vision_weights(text_encoder)
    if cfg.visual_relay_mode != "off":
        validate_visual_relay_models(cfg)
    if cfg.structure_control_enabled:
        _required_input_file(
            cfg.structure_control_image,
            "structure control image",
        )
        validate_structure_control_models(cfg)
    if cfg.style_reference_enabled:
        for index, image in enumerate(
            cfg.style_reference_images,
            start=1,
        ):
            _required_input_file(
                image,
                f"style reference image {index}",
            )
        validate_style_reference_models(cfg)
    validate_enhancement_models(cfg)


def validate_enhancement_models(cfg: WorkflowConfig) -> None:
    """Ensure every resource referenced by enabled enhancement stages exists."""
    if cfg.run_dlss5:
        dlss5.require_models(cfg.model_root)
    restoration_model = restoration.required_model_name(
        cfg.restoration_mode
    )
    if restoration_model is not None:
        _required_model(
            cfg,
            "restoration_models",
            restoration_model,
            f"{cfg.restoration_mode} restoration model",
        )
    if cfg.run_model_upscale:
        _required_model(
            cfg, "upscale_models", cfg.model_upscale_name, "direct upscale model"
        )
    if cfg.run_tiled_redraw:
        _required_model(
            cfg,
            "upscale_models",
            cfg.upscale_model_name,
            "tiled redraw upscale model",
        )
        if cfg.tiled_redraw_model_name:
            from .backends.registry import descriptor_for
            from .bundles import backend_for_model

            refine_backend_id = backend_for_model(
                cfg.model_root, cfg.tiled_redraw_model_name
            )
            if not descriptor_for(refine_backend_id).supports("refine"):
                raise ValueError(
                    f"tiled redraw model {cfg.tiled_redraw_model_name!r} "
                    f"({refine_backend_id}) does not support refinement"
                )
            loaders.require_generation_model(
                cfg.tiled_redraw_model_name, cfg.model_root
            )
        active_refine_loras = [
            (name, strength) for name, strength in cfg.tiled_redraw_loras if strength
        ]
        if active_refine_loras:
            from .backends.registry import descriptor_for, get_backend
            from .bundles import backend_for_model

            refine_model = cfg.tiled_redraw_model_name or cfg.dit_model_name
            refine_backend_id = backend_for_model(cfg.model_root, refine_model)
            refine_desc = descriptor_for(refine_backend_id)
            if not refine_desc.lora_formats:
                raise ValueError(
                    f"tiled redraw model {refine_model!r} ({refine_backend_id}) does not support LoRAs"
                )
            refine_backend = get_backend(refine_backend_id)
            model_path = loaders.require_generation_model(refine_model, cfg.model_root)
            for name, _strength in active_refine_loras:
                refine_backend.validate_lora(name, cfg.model_root, model_path=model_path)
    if cfg.run_seedvr2:
        _required_seedvr2_model(
            cfg,
            cfg.seedvr2.dit_model,
            "SeedVR2 checkpoint",
        )
        _required_seedvr2_model(cfg, cfg.seedvr2.vae_model, "SeedVR2 VAE")
        if not cfg.seedvr2.config_path().is_file():
            raise FileNotFoundError(
                f"SeedVR2 configuration not found: {cfg.seedvr2.config_path()}"
            )
        from .seedvr2.runner import resolve_embeddings

        resolve_embeddings(cfg.seedvr2)
    if cfg.run_blend:
        _required_model(
            cfg,
            "upscale_models",
            cfg.blend_upscale_model_name,
            "blend upscale model",
        )
        if cfg.blend_refiner_model_name:
            _required_model(
                cfg,
                "upscale_models",
                cfg.blend_refiner_model_name,
                "blend refiner model",
            )
            scale = loaders.upscale_model_scale(cfg.blend_refiner_model_name, cfg.model_root)
            if scale != 1:
                raise ValueError(
                    f"blend refiner model must have a 1x scale; "
                    f"{cfg.blend_refiner_model_name!r} is {scale:g}x"
                )


def validate_device(device_name: str) -> None:
    """Validate the configured torch device before loading any checkpoints."""
    try:
        device = torch.device(device_name)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"invalid device {device_name!r}: {exc}") from exc
    if device.type != "cuda":
        return
    if not torch.cuda.is_available():
        raise DeviceConfigurationError(
            f"device {device_name!r} requires CUDA, but CUDA is unavailable"
        )
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index >= torch.cuda.device_count():
        raise DeviceConfigurationError(
            f"device {device_name!r} does not exist; found "
            f"{torch.cuda.device_count()} CUDA device(s)"
        )


def prepare_writable_directory(value: str, option: str) -> Path:
    path = Path(value).expanduser()
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OSError(f"cannot create {option} {path}: {exc}") from exc
    if not path.is_dir():
        raise NotADirectoryError(f"{option} is not a directory: {path}")
    if not os.access(path, os.W_OK):
        raise PermissionError(f"{option} is not writable: {path}")
    try:
        with tempfile.NamedTemporaryFile(dir=path):
            pass
    except OSError as exc:
        raise OSError(f"cannot write to {option} {path}: {exc}") from exc
    return path


def prepare_output(cfg: WorkflowConfig) -> None:
    """Create state and image destinations before expensive inference begins."""
    if not cfg.save:
        return
    prepare_writable_directory(cfg.state_dir, "state-dir")
    path = prepare_writable_directory(cfg.output_dir, "output-dir")
    if cfg.service_mode:
        job_path = prepare_writable_directory(
            cfg.job_output_dir,
            "job-output-dir",
        )
        if _paths_overlap(path.resolve(), job_path.resolve()):
            raise ValueError(
                "output-dir and job-output-dir must resolve to separate, "
                "non-overlapping directories"
            )
    width, height = cfg.resolve_size()
    target, _basename = image_output.resolve_output_target(
        str(path),
        cfg.filename,
        cfg.subdir,
        cfg.time_format,
        0,
        width,
        height,
    )
    try:
        target.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target):
            pass
    except OSError as exc:
        raise OSError(f"cannot write to output destination {target}: {exc}") from exc


def preflight(cfg: WorkflowConfig) -> None:
    validate_settings(cfg)
    validate_device(cfg.device)
    device = torch.device(cfg.device)
    if device.type == "cuda":
        with torch.cuda.device(device):
            if (
                cfg.dtype == torch.bfloat16
                or (cfg.run_seedvr2 and cfg.seedvr2.dtype == "bfloat16")
            ) and not torch.cuda.is_bf16_supported():
                raise DeviceConfigurationError(
                    f"device {cfg.device!r} does not support bfloat16; use float16"
                )
    if cfg.run_seedvr2 and cfg.seedvr2.device != cfg.device:
        raise DeviceConfigurationError(
            "SeedVR2 device must match the pipeline device "
            f"({cfg.seedvr2.device!r} != {cfg.device!r})"
        )
    validate_models(cfg)
    prepare_output(cfg)
