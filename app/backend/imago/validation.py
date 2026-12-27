"""Fail-fast validation for standalone pipeline configuration and resources."""

from __future__ import annotations

import ipaddress
import os
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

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
    tiled_redraw,
    tonal_balance,
    visual_relay,
)
from .quantization.int8 import INT8_BACKENDS
from .defaults import PIPELINE_DEFAULTS
from .fields import identifier_field, int_field, number_field
from .limits import (
    MAX_BATCH_SIZE,
    MAX_LORA_STRENGTH,
    MAX_LORAS,
    MAX_PROMPT_LENGTH,
    MAX_SAMPLING_STEPS,
    MAX_SEED,
    MAX_SEED_32,
    NEGATIVE_GUIDANCE_CFG,
)
from .model_layout import SEEDVR2_DIR
from .quantization.marlin import WEIGHT_ONLY_FP8_BACKENDS
from .negative_prompt import validate_negative_prompt
from .backends.registry import (
    descriptor_for,
    model_settings,
    require_expansion_prompt,
    resolve_backend,
    validate_bundle,
    validate_lora,
)
from .bundles import backend_for_model, resolve_bundle
from .planning import ACCELERATION_MODES, reject_unread_negative_weights, resolve_execution_plan
from .profiles import CONFIG_SCHEMA
from .seedvr2.color_fix import COLOR_CORRECTIONS
from .prompt_styles import validate_prompt_style
from .backends.base import BACKEND_TOGGLES, FEATURE_SETTINGS, PlanAssetBackend, features_off
from .workflow_config import DTYPES

if TYPE_CHECKING:
    from .backends.base import BackendDescriptor, ReferenceMode
    from .planning import ExecutionPlan
    from .workflow_config import WorkflowConfig


# Request bounds this module enforces. composer_options.composer_limits() publishes
# them so the Studio checks a submission against the same numbers.
MAX_REFERENCE_RESOLUTION = 4096
REFERENCE_RESOLUTION_MULTIPLE = 32
NEGATIVE_GUIDANCE_STRENGTH_RANGE = (0.0, 1.0)
TILED_REDRAW_DENOISE_RANGE = (0.0, 1.0)
MIN_TILED_REDRAW_CFG = 1.0
COLOR_MATCH_STRENGTH_RANGE = (0.0, 1.0)
BLEND_FACTOR_RANGE = (0.0, 1.0)
MODEL_UPSCALE_RESOLUTION_RANGE = (64, 4096)
PROMPT_ADHERENCE_STRENGTH_RANGE = (0.0, 2.0)
PROMPT_ADHERENCE_TEXT_SCALE_RANGE = (0.25, 4.0)


def _within(value: float, bounds: tuple[float, float], option: str) -> None:
    low, high = bounds
    if not low <= value <= high:
        raise ValueError(f"{option} must be between {low:g} and {high:g}")


class DeviceConfigurationError(RuntimeError):
    """Raised when the requested compute device cannot run the pipeline."""


def _positive(value: int | float, option: str) -> None:
    _number(value, option)
    if value <= 0:
        raise ValueError(f"{option} must be greater than zero")


def _number(value: object, option: str) -> None:
    number_field(value, option)


def _integer(value: object, option: str) -> None:
    int_field(value, option, minimum=None, maximum=None)


def _steps(value: object, option: str) -> None:
    int_field(value, option, minimum=1, maximum=MAX_SAMPLING_STEPS)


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
        ("visual-relay-mode", cfg.visual_relay_mode),
        ("state-dir", cfg.state_dir),
        ("media-dir/source", cfg.output_dir),
        ("media-dir/jobs", cfg.job_output_dir),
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
    if cfg.reference_mode is not None:
        _string(cfg.reference_mode, "reference-mode")
    if not isinstance(cfg.references, tuple):
        raise ValueError("references must be an immutable tuple")
    for index, reference in enumerate(cfg.references, start=1):
        if not isinstance(reference, tuple) or len(reference) != 3:
            raise ValueError(f"reference {index} must be (role, path, id)")
        role, path, reference_id = reference
        _string(role, f"reference {index} role")
        _string(path, f"reference {index} path")
        _string(reference_id, f"reference {index} id", allow_empty=True)
    _string(cfg.reference_variant, "reference-variant", allow_empty=True)
    if cfg.reference_resolution is not None:
        _integer(cfg.reference_resolution, "reference-resolution")
        if (
            not 0 <= cfg.reference_resolution <= MAX_REFERENCE_RESOLUTION
            or cfg.reference_resolution % REFERENCE_RESOLUTION_MULTIPLE
        ):
            raise ValueError(
                "reference-resolution must be a multiple of "
                f"{REFERENCE_RESOLUTION_MULTIPLE} between 0 and {MAX_REFERENCE_RESOLUTION}"
            )
    identifier_field(cfg.default_recipe_id, "default-recipe-id")
    if cfg.prompt is not None:
        _string(cfg.prompt, "prompt", allow_empty=True)
    _string(cfg.negative_prompt, "negative-prompt", allow_empty=True)
    expansion_values = (cfg.prompt_theme, cfg.prompt_index, cfg.prompt_seed)
    if any(value is not None for value in expansion_values):
        if any(value is None for value in expansion_values):
            raise ValueError("prompt theme, index, and seed must be configured together")
        require_expansion_prompt()
        _string(cfg.prompt_theme, "prompt theme")
        _string(cfg.theme_system_prompt, "theme system prompt")
        _integer(cfg.prompt_index, "prompt index")
        _integer(cfg.prompt_seed, "prompt seed")
        if cfg.prompt_index < 0:
            raise ValueError("prompt index must be non-negative")
        if not 0 <= cfg.prompt_seed <= MAX_SEED:
            raise ValueError("prompt seed must be an unsigned 64-bit integer")
    if "/" in cfg.time_format or "\\" in cfg.time_format:
        raise ValueError("time-format must not contain path separators")


def _validate_lora_stack(stack: object, kind: type, label: str) -> None:
    """A ``kind`` (list or tuple) of at most :data:`MAX_LORAS` (name,
    strength) pairs, each strength within :data:`MAX_LORA_STRENGTH`."""
    if not isinstance(stack, kind):
        raise ValueError(f"{label}s must be a {kind.__name__} of (name, strength) pairs")
    if len(stack) > MAX_LORAS:
        raise ValueError(f"{label}s must hold at most {MAX_LORAS} adapters")
    for index, item in enumerate(stack, start=1):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"{label} {index} must be a (name, strength) pair")
        _string(item[0], f"{label} {index} name")
        number_field(item[1], f"{label} {index} strength", (-MAX_LORA_STRENGTH, MAX_LORA_STRENGTH))


def _validate_lora_entries(cfg: WorkflowConfig) -> None:
    """LoRA entries, the refine pass's, and their trigger buckets."""
    _validate_lora_stack(cfg.loras, list, "LoRA")
    _validate_lora_stack(cfg.tiled_redraw_loras, tuple, "refine LoRA")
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
            if len(trigger) > MAX_PROMPT_LENGTH:
                raise ValueError(
                    f"LoRA trigger bucket {index} trigger {trigger_index} "
                    f"must be at most {MAX_PROMPT_LENGTH} characters"
                )
            if trigger in seen_triggers:
                raise ValueError(
                    f"LoRA trigger bucket {index} contains duplicate triggers"
                )
            seen_triggers.add(trigger)


def _validate_model_settings(cfg: WorkflowConfig) -> None:
    """Every declared model setting, typed like its default (the model
    checks its range)."""
    declared = model_settings()
    values = dict(cfg.model_settings)
    if set(values) != set(declared):
        raise ValueError(f"model settings must be exactly the declared ones: {sorted(declared)}")
    for name, setting in declared.items():
        if isinstance(setting.default, str):
            _string(values[name], setting.option, allow_empty=True)
            continue
        if isinstance(setting.default, bool):
            if not isinstance(values[name], bool):
                raise ValueError(f"{setting.option} must be true or false")
            continue
        if isinstance(setting.default, int):
            _integer(values[name], setting.option)
        else:
            _number(values[name], setting.option)
        setting.check(values[name])


def _validate_value_types(cfg: WorkflowConfig) -> None:
    """Numeric and boolean option types."""
    _validate_model_settings(cfg)
    for option, value in (
        ("batch-size", cfg.batch_size),
        ("steps", cfg.steps),
        ("multiple-of", cfg.multiple_of),
        ("quality", cfg.quality),
        ("seed", cfg.seed),
        ("api-port", cfg.api_port),
        ("mcp-port", cfg.mcp_port),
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
        ("reference-strength", cfg.reference_strength),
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
        ("reference-source-size", cfg.reference_source_size),
        ("draft", cfg.draft),
        *((name.replace("_", "-"), getattr(cfg, name)) for name in BACKEND_TOGGLES),
    ):
        if not isinstance(value, bool):
            raise ValueError(f"{option} must be true or false")


def _validate_backend_inputs(cfg: WorkflowConfig, descriptor: BackendDescriptor) -> None:
    """Inputs the selected backend must declare support for."""
    if descriptor.weighted_negative_prompt:
        validate_negative_prompt(cfg.negative_prompt)


def _validate_runtime_settings(cfg: WorkflowConfig) -> None:
    """Ranges, numeric backends, output format, and service addresses."""
    loaders.normalize_model_root(cfg.model_root)
    int_field(cfg.batch_size, "batch-size", minimum=1, maximum=MAX_BATCH_SIZE)
    _steps(cfg.steps, "steps")
    _steps(cfg.negative_guidance_steps, "negative-guidance-steps")
    _positive(cfg.megapixels, "megapixels")
    _positive(cfg.multiple_of, "multiple-of")
    if cfg.multiple_of % 8:
        raise ValueError("multiple-of must be divisible by 8")
    if not image_output.QUALITY_RANGE[0] <= cfg.quality <= image_output.QUALITY_RANGE[1]:
        raise ValueError("quality must be between {} and {}".format(*image_output.QUALITY_RANGE))
    _positive(cfg.cfg, "cfg")
    _within(
        cfg.negative_guidance_strength,
        NEGATIVE_GUIDANCE_STRENGTH_RANGE,
        "negative-guidance-strength",
    )
    if cfg.negative_guidance_strength:
        if cfg.cfg != NEGATIVE_GUIDANCE_CFG:
            raise ValueError(
                f"negative-guidance-strength requires cfg={NEGATIVE_GUIDANCE_CFG:g}"
            )
        if cfg.run_tiled_redraw and cfg.tiled_redraw_cfg != NEGATIVE_GUIDANCE_CFG:
            raise ValueError(
                f"negative-guidance-strength requires tiled-redraw-cfg={NEGATIVE_GUIDANCE_CFG:g}"
            )
        if not cfg.resolve_effective_negative_prompt().strip():
            raise ValueError(
                "negative-guidance-strength requires a negative prompt"
            )
    if cfg.dtype not in DTYPES.values():
        raise ValueError(f"unsupported model dtype {cfg.dtype}")
    if cfg.fp8_backend not in WEIGHT_ONLY_FP8_BACKENDS:
        raise ValueError(f"unsupported weight-only FP8 backend {cfg.fp8_backend!r}")
    if cfg.int8_backend not in INT8_BACKENDS:
        raise ValueError(f"unsupported INT8 ConvRot backend {cfg.int8_backend!r}")
    if cfg.acceleration_mode not in ACCELERATION_MODES:
        raise ValueError(
            f"unsupported acceleration mode {cfg.acceleration_mode!r}"
        )
    if cfg.extension not in image_output.OUTPUT_EXTENSIONS:
        raise ValueError(f"extension must be one of: {', '.join(image_output.OUTPUT_EXTENSIONS)}")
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
                "media-dir/source and media-dir/jobs must be separate, "
                "non-overlapping directories"
            )


def _validate_sampling_and_edit(cfg: WorkflowConfig) -> None:
    """Seed variance, prompt adherence, and identity edit settings (the
    sampler and scheduler are the backend's, checked when planning)."""
    if not 0 <= cfg.seed_variance_strength <= 100:
        raise ValueError("seed-variance-strength must be between 0 and 100")
    if not 0 < cfg.seed_variance_percent <= 100:
        raise ValueError("seed-variance-percent must be greater than 0 and at most 100")
    if not 0 <= cfg.seed_variance_mask_percent < 100:
        raise ValueError("seed-variance-mask-percent must be at least 0 and below 100")
    for option, value, choices in (
        ("seed-variance-distribution", cfg.seed_variance_distribution, enhancers.SEED_VARIANCE_DISTRIBUTIONS),
        ("seed-variance-granularity", cfg.seed_variance_granularity, enhancers.SEED_VARIANCE_GRANULARITIES),
        ("seed-variance-mask-starts-at", cfg.seed_variance_mask_starts_at, enhancers.SEED_VARIANCE_MASK_POSITIONS),
    ):
        if value not in choices:
            raise ValueError(f"{option} must be one of: {', '.join(sorted(choices))}")
    _within(
        cfg.prompt_adherence_strength,
        PROMPT_ADHERENCE_STRENGTH_RANGE,
        "prompt-adherence-strength",
    )
    _within(
        cfg.prompt_adherence_text_scale,
        PROMPT_ADHERENCE_TEXT_SCALE_RANGE,
        "prompt-adherence-text-scale",
    )


def _validate_visual_guidance(cfg: WorkflowConfig) -> None:
    """Visual relay mode; the backend offering relay validates the rest."""
    if cfg.visual_relay_mode not in visual_relay.modes():
        raise ValueError(f"visual-relay-mode must be one of: {', '.join(visual_relay.modes())}")


def _validate_canvas_and_loras(cfg: WorkflowConfig) -> None:
    """Stage prerequisites, seed, active LoRAs, and canvas size."""
    if cfg.run_color_match and not cfg.run_tiled_redraw:
        raise ValueError("ColorMatch requires tiled redraw")
    if cfg.run_blend and not cfg.run_seedvr2:
        raise ValueError("blend requires SeedVR2")
    if not 0 <= cfg.seed <= MAX_SEED:
        raise ValueError("seed must be an unsigned 64-bit integer")
    if (cfg.width is None) != (cfg.height is None):
        raise ValueError("width and height must be configured together")
    if cfg.width is not None:
        _integer(cfg.width, "width")
        _integer(cfg.height, "height")
        _positive(cfg.width, "width")
        _positive(cfg.height, "height")
    else:
        cfg.resolve_size()


def _validate_enhancements(cfg: WorkflowConfig) -> None:
    """Tiled redraw, upscalers, DLSS5, SeedVR2, and finishing stages."""
    _steps(cfg.tiled_redraw_steps, "tiled-redraw-steps")
    if cfg.run_tiled_redraw:
        _integer(cfg.tiled_redraw_seed, "tiled-redraw-seed")
        _number(cfg.tiled_redraw_upscale_by, "tiled-redraw-upscale-by")
        _number(cfg.tiled_redraw_denoise, "tiled-redraw-denoise")
        _number(cfg.tiled_redraw_cfg, "tiled redraw cfg")
        _positive(cfg.tiled_redraw_upscale_by, "tiled-redraw-upscale-by")
        refine = descriptor_for(backend_for_model(
            cfg.model_root, cfg.tiled_redraw_model_name or cfg.dit_model_name,
        ))
        if not refine.supports("refine"):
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
        if cfg.tiled_redraw_cfg != MIN_TILED_REDRAW_CFG and "cfg" not in refine.guidance_modes:
            raise ValueError(f"{refine.display_name} refine requires CFG {MIN_TILED_REDRAW_CFG:g}")
        if cfg.tiled_redraw_cfg != MIN_TILED_REDRAW_CFG:
            # The redraw encodes the job's negative prompt with its own model.
            reject_unread_negative_weights(refine, cfg.negative_prompt)
        if cfg.tiled_redraw_cfg < MIN_TILED_REDRAW_CFG:
            raise ValueError(f"tiled redraw cfg must be at least {MIN_TILED_REDRAW_CFG:g}")
        if cfg.tiled_redraw_traversal not in tiled_redraw.TRAVERSALS:
            raise ValueError(
                "unsupported tiled redraw traversal "
                f"{cfg.tiled_redraw_traversal!r}"
            )
        _within(cfg.tiled_redraw_denoise, TILED_REDRAW_DENOISE_RANGE, "tiled-redraw-denoise")
        if not 0 <= cfg.tiled_redraw_seed <= MAX_SEED:
            raise ValueError("tiled-redraw-seed must be an unsigned 64-bit integer")
    if cfg.run_model_upscale:
        _string(cfg.model_upscale_name, "model-upscale-model")
        _integer(cfg.model_upscale_resolution, "model-upscale-resolution")
        _within(
            cfg.model_upscale_resolution,
            MODEL_UPSCALE_RESOLUTION_RANGE,
            "model-upscale-resolution",
        )
        if cfg.run_seedvr2 or cfg.run_tiled_redraw or cfg.run_blend:
            raise ValueError(
                "model upscale cannot be combined with tiled redraw, SeedVR2, or blend"
            )
    dlss5.validate_controls(**cfg.dlss5_controls())
    dlss5.parse_seed(cfg.dlss5_seed)
    if cfg.dlss5_position not in dlss5.POSITIONS:
        raise ValueError(f"dlss5-position must be one of: {', '.join(dlss5.POSITIONS)}")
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
        if not 0 <= cfg.seedvr2.seed <= MAX_SEED_32:
            raise ValueError("seedvr2-seed must be an unsigned 32-bit integer")
        if cfg.seedvr2.color_correction not in COLOR_CORRECTIONS:
            raise ValueError(
                f"unsupported SeedVR2 color correction {cfg.seedvr2.color_correction!r}"
            )
        if cfg.seedvr2.dtype not in DTYPES:
            raise ValueError(f"unsupported SeedVR2 dtype {cfg.seedvr2.dtype!r}")
        if cfg.seedvr2.fp8_backend not in WEIGHT_ONLY_FP8_BACKENDS:
            raise ValueError(
                f"unsupported SeedVR2 FP8 backend {cfg.seedvr2.fp8_backend!r}"
            )
        if cfg.seedvr2.vae_tile:
            _positive(cfg.seedvr2.vae_tile, "seedvr2 vae_tile")
            if not 0 <= cfg.seedvr2.vae_tile_overlap < cfg.seedvr2.vae_tile:
                raise ValueError(
                    "SeedVR2 VAE tile overlap must be non-negative and smaller than the tile"
                )
    _within(cfg.color_match_strength, COLOR_MATCH_STRENGTH_RANGE, "color-match-strength")
    if cfg.color_match_method not in color_match.METHODS:
        raise ValueError(f"unsupported color-match method {cfg.color_match_method!r}")
    _within(cfg.blend_factor, BLEND_FACTOR_RANGE, "blend-factor")
    if cfg.blend_mode not in blend.MODES:
        raise ValueError(f"unsupported blend mode {cfg.blend_mode!r}")
    final_cleanup.validate_strength(cfg.final_cleanup_strength)
    restoration.validate_mode(cfg.restoration_mode)
    restoration.validate_strength(cfg.restoration_strength)
    tonal_balance.validate_percentiles(
        cfg.tonal_balance_black_percentile,
        cfg.tonal_balance_white_percentile,
    )
    tonal_balance.validate_neutral_strength(cfg.tonal_balance_neutral_strength)


def expected_output_size(cfg: WorkflowConfig) -> tuple[int, int]:
    """The pixel dimensions the configured pipeline writes. A tiled redraw
    scales to its refine model's tile multiple."""
    redraw_multiple = (
        descriptor_for(backend_for_model(
            cfg.model_root, cfg.tiled_redraw_model_name or cfg.dit_model_name,
        )).refine_tiling.multiple
        if cfg.run_tiled_redraw
        else 1
    )
    return resolution.expected_output_dimensions(
        *cfg.resolve_size(),
        tiled_redraw_enabled=cfg.run_tiled_redraw,
        tiled_redraw_upscale_by=cfg.tiled_redraw_upscale_by,
        tiled_redraw_multiple=redraw_multiple,
        seedvr2_enabled=cfg.run_seedvr2,
        seedvr2_resolution=cfg.seedvr2.resolution,
        seedvr2_max_resolution=cfg.seedvr2.max_resolution,
        model_upscale_enabled=cfg.run_model_upscale,
        model_upscale_resolution=cfg.model_upscale_resolution,
    )


def _validate_mode_combinations(cfg: WorkflowConfig) -> None:
    """DLSS5 combinations with other features."""
    if cfg.run_dlss5 and cfg.dlss5_intensity > 0:
        output_size = (
            cfg.resolve_size()
            if cfg.dlss5_position == "before-upscale"
            else expected_output_size(cfg)
        )
        if min(output_size) < dlss5.MIN_INPUT_SIDE:
            raise ValueError(
                f"DLSS 5 needs at least {dlss5.MIN_INPUT_SIDE} pixels on each input side"
            )


def validate_settings(cfg: WorkflowConfig) -> ExecutionPlan:
    """Validate values without touching the filesystem or loading models;
    the execution plan they resolve to, for callers that go on to use it."""
    _validate_names_and_text(cfg)
    _validate_lora_entries(cfg)
    _validate_value_types(cfg)
    descriptor = descriptor_for(backend_for_model(cfg.model_root, cfg.dit_model_name))
    _validate_backend_inputs(cfg, descriptor)
    _validate_runtime_settings(cfg)
    _validate_sampling_and_edit(cfg)
    _validate_visual_guidance(cfg)
    _validate_canvas_and_loras(cfg)
    _validate_enhancements(cfg)
    _validate_mode_combinations(cfg)
    return resolve_execution_plan(cfg)


def _required_model(cfg: WorkflowConfig, kind: str, name: str, label: str) -> Path:
    if kind == "diffusion_models":
        return Path(loaders.require_generation_model(name, cfg.model_root))
    return Path(loaders.require_model(kind, name, cfg.model_root, label))


def _required_seedvr2_model(cfg: WorkflowConfig, name: str, label: str) -> Path:
    path = Path(name).expanduser()
    if not path.is_absolute():
        model_dir = cfg.seedvr2.model_dir or os.path.join(cfg.model_root, SEEDVR2_DIR)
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


def validate_models(cfg: WorkflowConfig) -> None:
    """Ensure every checkpoint needed by enabled stages exists and is readable."""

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
    validate_bundle(cfg.model_root, bundle)

    dit_path = Path(
        loaders.resolve_model("diffusion_models", bundle.component("dit").name, cfg.model_root)
    )
    descriptor = backend.descriptor
    if descriptor.local_finetune_assets == "configured":
        # Configured components are outside the bundle completeness check.
        _required_model(cfg, "text_encoders", foundation.text_encoder, "text encoder")
        _required_model(cfg, "vae", foundation.vae, "image VAE")
        _required_model(cfg, "vae", foundation.decode_vae, "decode VAE")
    elif foundation.decode_vae != foundation.vae:
        _required_model(cfg, "vae", foundation.decode_vae, "decode VAE")

    for adapter in adapters:
        if not adapter.strength:
            continue
        _required_model(
            cfg, "loras", adapter.model,
            f"{adapter.role} adapter {adapter.model!r}",
        )
        if adapter.role not in descriptor.builtin_adapter_roles:
            validate_lora(
                foundation.backend_id, adapter.model, cfg.model_root, model_path=dit_path,
            )

    for role, path, _reference_id in cfg.references:
        _required_input_file(path, f"{role} reference image")
    validate_reference_models(cfg, plan, backend)
    validate_enhancement_models(cfg)


def validate_reference_models(
    cfg: WorkflowConfig,
    plan: ExecutionPlan | None = None,
    backend: object | None = None,
) -> None:
    """Deployment assets the planned conditioning needs beyond the model
    bundle and its adapters, as the rendering backend declares them."""

    plan = plan or resolve_execution_plan(cfg)
    if not plan.render.conditioning.reference_roles:
        return
    backend = backend or resolve_backend(plan)
    if isinstance(backend, PlanAssetBackend):
        backend.validate_plan_assets(cfg, plan)


def conditioning_available(cfg: WorkflowConfig) -> bool:
    """Whether ``cfg``'s model plans its conditioning and this deployment
    holds the assets that conditioning needs."""
    from safetensors import SafetensorError

    try:
        validate_reference_models(cfg)
    except (OSError, SafetensorError, ValueError):
        return False
    return True


def reference_mode_available(cfg: WorkflowConfig, model: str, mode: ReferenceMode, variant: str | None = None) -> bool:
    """Whether this deployment renders ``model``'s reference ``mode`` (its
    first variant unless ``variant``), with one image in each role so every
    role's assets are checked."""
    return conditioning_available(_capability_probe(
        cfg,
        model,
        **mode.settings,
        reference_mode=mode.id,
        reference_variant=variant if variant is not None else (mode.variants[0] if mode.variants else ""),
        reference_strength=1.0,
        references=tuple(
            (role.role, f"{role.role}-{index}", "") for role in mode.roles for index in range(max(role.min, 1))
        ),
    ))


def visual_relay_available(cfg: WorkflowConfig, model: str, mode: str) -> bool:
    """Whether this deployment renders ``model`` with visual relay ``mode``."""
    descriptor = descriptor_for(backend_for_model(cfg.model_root, model))
    relay = descriptor.visual_relay_modes.get(mode)
    return conditioning_available(_capability_probe(
        cfg, model, **(relay.settings if relay is not None else {}), visual_relay_mode=mode,
    ))


def _capability_probe(base: WorkflowConfig, model: str, /, **feature: Any) -> WorkflowConfig:
    """``base`` on ``model`` at its standard sampling, one 1024 px image and
    every optional feature off, so the current recipe cannot fail a
    capability probe; ``feature`` is the one under test."""
    preset = descriptor_for(backend_for_model(base.model_root, model)).sampling_preset()
    return replace(base.without_references(), **{
        **features_off(FEATURE_SETTINGS),
        "dit_model_name": model,
        "workflow": PIPELINE_DEFAULTS["workflow"],
        "width": 1024,
        "height": 1024,
        "batch_size": 1,
        "steps": int(preset["steps"] or base.steps),
        "cfg": float(preset["cfg"]) if preset["cfg"] is not None else base.cfg,
        "sampler_name": preset["sampler"] or base.sampler_name,
        "scheduler": preset["scheduler"] or base.scheduler,
        "run_tiled_redraw": False,
        "visual_relay_mode": PIPELINE_DEFAULTS["visual_relay_mode"],
        **feature,
    })


def validate_enhancement_models(cfg: WorkflowConfig) -> None:
    """Ensure every resource referenced by enabled enhancement stages exists."""
    if cfg.run_dlss5:
        dlss5.require_model(cfg.model_root)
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
            refine_model = cfg.tiled_redraw_model_name or cfg.dit_model_name
            refine_backend_id = backend_for_model(cfg.model_root, refine_model)
            if not descriptor_for(refine_backend_id).implements("loras"):
                raise ValueError(
                    f"tiled redraw model {refine_model!r} ({refine_backend_id}) does not support LoRAs"
                )
            model_path = loaders.require_generation_model(refine_model, cfg.model_root)
            for name, _strength in active_refine_loras:
                validate_lora(refine_backend_id, name, cfg.model_root, model_path=model_path)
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
    path = prepare_writable_directory(cfg.output_dir, "media-dir/source")
    if cfg.service_mode:
        job_path = prepare_writable_directory(
            cfg.job_output_dir,
            "media-dir/jobs",
        )
        if _paths_overlap(path.resolve(), job_path.resolve()):
            raise ValueError(
                "media-dir/source and media-dir/jobs must resolve to separate, "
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
