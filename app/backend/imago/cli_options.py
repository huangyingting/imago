"""The command line's options: the argument parser, the TOML configuration
it layers under the flags, and the WorkflowConfig both resolve to."""

from __future__ import annotations

import argparse
import math
import os
import secrets
from collections.abc import Callable, Collection
from pathlib import Path

import torch

from . import blend, color_match, dlss5, enhancers, final_cleanup, loaders, restoration, tonal_balance, visual_relay
from .backends.registry import known_samplers, known_schedulers
from .bundles import default_loras
from .config import DEFAULT_SOURCE_RECONCILE_INTERVAL, config_options, load_config
from .int8 import INT8_BACKENDS
from .marlin import WEIGHT_ONLY_FP8_BACKENDS
from .planning import ACCELERATION_MODES
from .profiles import CONFIG_SCHEMA, get_profile
from .seedvr2 import FP8_BACKENDS, SeedVR2Config
from .seedvr2.color_fix import COLOR_CORRECTIONS
from .resolution import ASPECT_RATIOS
from .validation import BLEND_FACTOR_RANGE, COLOR_MATCH_STRENGTH_RANGE, MODEL_UPSCALE_RESOLUTION_RANGE, PROMPT_ADHERENCE_STRENGTH_RANGE, PROMPT_ADHERENCE_TEXT_SCALE_RANGE, TILED_REDRAW_DENOISE_RANGE, validate_settings
from .defaults import DLSS5_BRIGHT_NATURAL
from .image_output import OUTPUT_EXTENSIONS, QUALITY_RANGE
from .limits import MAX_PROMPT_LENGTH, MAX_SEED, MAX_SEEDVR2_SEED
from .model_layout import SEEDVR2_DIR
from .tiled_redraw import TRAVERSALS
from .workflow_config import LoraTriggerBucket, WorkflowConfig


DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def _seed_value(value: object) -> int | str:
    if isinstance(value, str) and value.strip().lower() == "random":
        return "random"
    if isinstance(value, bool):
        raise ValueError("must be an integer or 'random'")
    try:
        seed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("must be an integer or 'random'") from exc
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"must be between 0 and {MAX_SEED}")
    return seed


def _seed_argument(value: str) -> int | str:
    try:
        return _seed_value(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def resolve_seed(value: object, option: str, max_seed: int = MAX_SEED) -> int:
    try:
        parsed = _seed_value(value)
    except ValueError as exc:
        raise SystemExit(f"{option}: {exc}") from exc
    if parsed == "random":
        return secrets.randbits(max_seed.bit_length())
    if parsed > max_seed:
        raise SystemExit(f"{option}: must be between 0 and {max_seed}")
    return parsed


def parse_lora_config(
    value: object,
) -> tuple[list[tuple[str, float]], tuple[LoraTriggerBucket, ...]] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise SystemExit("loras: expected an array of { name, strength } entries")
    result: list[tuple[str, float]] = []
    buckets: list[LoraTriggerBucket] = []
    for index, item in enumerate(value, start=1):
        if isinstance(item, dict):
            extra = set(item) - {"name", "strength", "triggers"}
            if extra or "name" not in item or "strength" not in item:
                raise SystemExit(
                    f"loras[{index}]: expected 'name', 'strength', and "
                    "optional 'triggers'"
                )
            name, strength = item["name"], item["strength"]
            raw_triggers = item.get("triggers", [])
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            name, strength = item
            raw_triggers = []
        else:
            raise SystemExit(f"loras[{index}]: expected {{ name, strength }}")
        if not isinstance(name, str) or not name.strip():
            raise SystemExit(f"loras[{index}].name: expected a non-empty string")
        if isinstance(strength, bool):
            raise SystemExit(f"loras[{index}].strength: expected a number")
        try:
            numeric_strength = float(strength)
        except (TypeError, ValueError) as exc:
            raise SystemExit(f"loras[{index}].strength: expected a number") from exc
        if not math.isfinite(numeric_strength):
            raise SystemExit(f"loras[{index}].strength: expected a finite number")
        if not isinstance(raw_triggers, list):
            raise SystemExit(f"loras[{index}].triggers: expected an array")
        triggers: list[str] = []
        seen: set[str] = set()
        for trigger_index, raw_trigger in enumerate(raw_triggers, start=1):
            if not isinstance(raw_trigger, str) or not raw_trigger.strip():
                raise SystemExit(
                    f"loras[{index}].triggers[{trigger_index}]: expected a "
                    "non-empty string"
                )
            trigger = raw_trigger.strip()
            if len(trigger) > MAX_PROMPT_LENGTH:
                raise SystemExit(
                    f"loras[{index}].triggers[{trigger_index}]: must be at "
                    f"most {MAX_PROMPT_LENGTH} characters"
                )
            if trigger in seen:
                raise SystemExit(
                    f"loras[{index}].triggers: duplicate trigger {trigger!r}"
                )
            seen.add(trigger)
            triggers.append(trigger)
        result.append((name, numeric_strength))
        buckets.append(LoraTriggerBucket(name, tuple(triggers)))
    return result, tuple(buckets)


class _AppendLoRA(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if not getattr(namespace, "_cli_loras", False):
            setattr(namespace, self.dest, [])
            namespace._cli_loras = True
        getattr(namespace, self.dest).append(values)


def require_choice(value: str, choices: Collection[str], option: str) -> str:
    if not isinstance(value, str) or value not in choices:
        allowed = ", ".join(sorted(choices))
        raise SystemExit(f"{option}: unsupported value {value!r}; choose one of: {allowed}")
    return value


def _unit_float(value: object, option: str) -> float:
    if isinstance(value, bool):
        raise SystemExit(f"{option}: expected a number from 0 to 1")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"{option}: expected a number from 0 to 1") from exc
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise SystemExit(f"{option}: expected a number from 0 to 1")
    return number


def _add_pipeline_profile_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--config-schema", type=int, default=d.config_schema,
                   help=f"configuration schema version; must be {CONFIG_SCHEMA}")
    g.add_argument("--pipeline-profile", default=d.pipeline_profile,
                   help="versioned packaged profile controlling pixel-affecting settings")
    g.add_argument("--profile-revision", type=int, default=d.profile_revision,
                   help="pinned packaged profile revision")
    g.add_argument(
        "--default-recipe-id",
        default=d.default_recipe_id,
        help="stable internal ID of the immutable Original recipe",
    )


def _add_input_mode_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--prompt-mode", default="source",
                   help="Select source or theme mode; ignored by CLI --prompt")
    g.add_argument("--sources", default=None, metavar="PATHS",
                   help="SOURCE MODE: Git-style include and !exclude glob list")
    g.add_argument("--reconcile-interval", default=None, metavar="SECONDS",
                   help="SOURCE MODE ONLY: full-scan safety interval; omitted uses {:g} "
                        "seconds, while 0 processes the current queue and exits".format(
                            DEFAULT_SOURCE_RECONCILE_INTERVAL))
    g.add_argument("--theme", default=None,
                   help="THEME MODE: use the resident vision-language encoder to expand this theme into prompts")
    g.add_argument("--theme-system-prompt", default=d.theme_system_prompt,
                   help="THEME MODE ONLY: system instructions used to expand themes; "
                        "defaults to the vision-language model's declared expansion prompt")
    g.add_argument("--prompt-count", default=None,
                   help="THEME MODE ONLY: prompt limit; omitted or 0 runs continuously")
    g.add_argument(
        "--negative-prompt",
        default=d.negative_prompt,
        help="weighted concepts for negative conditioning",
    )


def _add_idle_generation_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument(
        "--idle-generation",
        action="store_true",
        help="generate bundled wildcard prompts only while every work queue is empty",
    )
    g.add_argument(
        "--idle-prompt-seed",
        type=_seed_argument,
        default="random",
        help="integer seed or 'random' for the reproducible wildcard prompt sequence",
    )


def _add_resolution_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--aspect-ratio", default=d.aspect_ratio,
                   help=", ".join(label.split(" ", 1)[0] for label in ASPECT_RATIOS))
    g.add_argument("--megapixels", type=float, default=d.megapixels,
                   help="approximate base-image area before tiled redraw and SeedVR2 upscaling")
    g.add_argument("--multiple-of", type=int, default=d.multiple_of,
                   help="round computed width and height to this model-safe multiple")
    g.add_argument("--width", type=int, default=None,
                   help="exact base width override; set height as well")
    g.add_argument("--height", type=int, default=None,
                   help="exact base height override; set width as well")
    g.add_argument("--batch-size", type=int, default=d.batch_size,
                   help="number of independent images generated for each prompt")


def _add_sampling_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--seed", type=_seed_argument, default="random",
                   help="integer seed or 'random' (chosen once at startup)")
    g.add_argument(
        "--acceleration-mode",
        default=d.acceleration_mode,
        choices=sorted(ACCELERATION_MODES),
        help="compute acceleration mode: standard (lossless) or turbo (INT8 ConvRot + INT8 attention)",
    )
    g.add_argument("--steps", type=int, default=d.steps,
                   help="base diffusion steps (each model publishes its default)")
    g.add_argument("--workflow", default=d.workflow,
                   help="model workflow ID the selected model offers (standard for all; "
                        "see /v1/defaults model_backends workflows)")
    g.add_argument("--prompt-style", default=d.prompt_style,
                   help="optional style prefix preset (off, custom, or a curated preset id)")
    g.add_argument("--prompt-prefix", default=d.prompt_prefix,
                   help="custom style prompt prefix used when --prompt-style=custom")
    g.add_argument("--cfg", type=float, default=d.cfg,
                   help="base guidance scale; 1 skips the negative-conditioning pass")
    g.add_argument("--sampler", dest="sampler_name", default=d.sampler_name,
                   choices=sorted(known_samplers()),
                   help="base sampler; each model accepts the samplers its preset lists")
    g.add_argument("--scheduler", default=d.scheduler,
                   choices=sorted(known_schedulers()),
                   help="base scheduler; each model accepts the schedulers its preset lists")


def _add_conditioning_enhancers_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--seed-variance-strength", type=float,
                   default=d.seed_variance_strength,
                   help="conditioning-noise strength as a multiple of its measured standard "
                        "deviation; 0 disables it")
    g.add_argument("--seed-variance-percent", type=float,
                   default=d.seed_variance_percent,
                   help="percentage of conditioning values or tokens to perturb")
    g.add_argument("--seed-variance-distribution",
                   default=d.seed_variance_distribution,
                   choices=sorted(enhancers.SEED_VARIANCE_DISTRIBUTIONS),
                   help="uniform or variance-matched gaussian conditioning noise")
    g.add_argument("--seed-variance-granularity",
                   default=d.seed_variance_granularity,
                   choices=sorted(enhancers.SEED_VARIANCE_GRANULARITIES),
                   help="perturb independent values or whole token vectors")
    g.add_argument("--seed-variance-mask-percent", type=float,
                   default=d.seed_variance_mask_percent,
                   help="percentage of real tokens protected from perturbation")
    g.add_argument("--seed-variance-mask-starts-at",
                   default=d.seed_variance_mask_starts_at,
                   choices=sorted(enhancers.SEED_VARIANCE_MASK_POSITIONS),
                   help="protect tokens at the beginning or end of the prompt")
    g.add_argument("--prompt-adherence-strength", type=float,
                   default=d.prompt_adherence_strength,
                   help="text-fusion enhancement from {:g} (off) to {:g}, for models with "
                        "text fusion".format(*PROMPT_ADHERENCE_STRENGTH_RANGE))
    g.add_argument("--prompt-adherence-text-scale", type=float,
                   default=d.prompt_adherence_text_scale,
                   help="post-fusion text scale from {:g} to {:g}".format(
                       *PROMPT_ADHERENCE_TEXT_SCALE_RANGE))
    g.add_argument(
        "--negative-guidance-strength",
        type=float,
        default=d.negative_guidance_strength,
        help="negative-conditioning guidance strength; 0 disables",
    )
    g.add_argument(
        "--negative-guidance-steps",
        type=int,
        default=d.negative_guidance_steps,
        help="number of initial sampling steps that evaluate negative conditioning",
    )


def _add_reference_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument(
        "--reference-mode",
        default=d.reference_mode,
        help="one of the selected model's reference modes; omitted renders from text alone",
    )
    g.add_argument(
        "--reference",
        dest="references",
        action="append",
        default=None,
        metavar="ROLE=PATH",
        help="reference image for a role the reference mode takes; repeat for several",
    )
    g.add_argument("--reference-strength", type=float, default=None,
                   help="strength for reference modes that take one")
    g.add_argument("--reference-variant", default=None,
                   help="variant for reference modes that offer several")
    g.add_argument(
        "--edit-subject-boost",
        type=float,
        default=d.edit_subject_boost,
        help="target-to-subject-reference attention multiplier",
    )
    g.add_argument(
        "--edit-scene-boost",
        type=float,
        default=d.edit_scene_boost,
        help="target-to-scene-reference multiplier in two-reference edits",
    )
    g.add_argument("--edit-grounding-px", type=int,
                   default=d.edit_grounding_px,
                   help="image-grounding longest-side cap; 0 keeps native resolution")
    g.add_argument("--edit-system-prompt", default=d.edit_system_prompt,
                   help="optional image-grounding system prompt override")
    g.add_argument("--edit-prompt-prefix", default=d.edit_prompt_prefix,
                   help="text prepended once to prompts while edit mode is enabled")


def _add_visual_relay_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument(
        "--visual-relay-mode",
        default=d.visual_relay_mode,
        choices=visual_relay.modes(),
        help="two-stage visual translation through a model that declares relay modes",
    )
    g.add_argument(
        "--visual-relay-source-prefix",
        default=d.visual_relay_source_prefix,
        help="source-medium instructions prepended to the single user prompt",
    )
    g.add_argument(
        "--visual-relay-target-prefix",
        default=d.visual_relay_target_prefix,
        help="target-medium instructions prepended to the same user prompt",
    )
    g.add_argument(
        "--visual-relay-source-longest-side",
        type=int,
        default=d.visual_relay_source_longest_side,
        help="maximum source-intermediate side length",
    )
    g.add_argument(
        "--visual-relay-grounding-px",
        type=int,
        default=d.visual_relay_grounding_px,
        help="image-grounding longest-side cap for the source intermediate",
    )
    g.add_argument(
        "--visual-relay-grounding-system-prompt",
        default=d.visual_relay_grounding_system_prompt,
        help="system instruction for target-medium grounding",
    )
    g.add_argument(
        "--visual-relay-depth-strength",
        type=float,
        default=d.visual_relay_depth_strength,
        help="depth control adapter strength",
    )
    g.add_argument(
        "--visual-relay-clean-reference-boost",
        type=float,
        default=d.visual_relay_clean_reference_boost,
        help="fidelity-mode attention multiplier for the clean source latent",
    )


def _add_models_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--model-root", default=d.model_root,
                   help="absolute root containing diffusion_models, text_encoders, "
                        "vae, loras, upscale_models, and SEEDVR2")
    g.add_argument(
        "--dit-model",
        dest="dit_model_name",
        default=d.dit_model_name,
        help="diffusion checkpoint under model-root/diffusion_models; its weights select the backend",
    )
    g.add_argument(
        "--text-encoder-model",
        dest="text_encoder_model_name",
        default=d.text_encoder_model_name,
        help="text encoder under model-root/text_encoders",
    )
    g.add_argument("--vae", dest="vae_name", default=d.vae_name,
                   help="VAE used for encoding under model-root/vae")
    g.add_argument(
        "--decode-vae",
        dest="decode_vae_name",
        default=d.decode_vae_name,
        help="VAE used for final image decoding under model-root/vae",
    )
    g.add_argument(
        "--vae-degrid",
        action=argparse.BooleanOptionalAction,
        default=d.vae_degrid,
        help="suppress the faint 2px Nyquist grid some VAE decodes leave",
    )
    g.add_argument(
        "--magic-prompt",
        action=argparse.BooleanOptionalAction,
        default=d.magic_prompt,
        help="expand the prompt into the model's own structured caption with its Magic Prompt adapter (models that declare magic_prompt)",
    )
    g.add_argument(
        "--snapback",
        action=argparse.BooleanOptionalAction,
        default=d.snapback,
        help="blend untouched source pixels back after single-image same-size edits (models that declare snapback)",
    )
    g.add_argument("--fp8-backend", default=d.fp8_backend,
                   choices=WEIGHT_ONLY_FP8_BACKENDS,
                   help="weight-only FP8 execution: auto uses "
                        "native FP8 on supported GPUs and compute-dtype "
                        "conversion elsewhere")
    g.add_argument("--int8-backend", default=d.int8_backend,
                   choices=INT8_BACKENDS,
                   help="INT8 ConvRot execution: auto uses optimized W8A8 kernels "
                        "when supported and compute-dtype conversion elsewhere")
    g.add_argument(
        "--add-lora", dest="loras", action=_AppendLoRA, nargs=2,
        metavar=("FILE", "STRENGTH"), default=None,
        help="LoRAs under model-root/loras; add entries with individual strengths",
    )
    g.add_argument("--upscale-model", dest="upscale_model_name",
                   default=d.upscale_model_name,
                   help="model under model-root/upscale_models used by tiled redraw")


def _add_tiled_redraw_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--tiled-redraw-upscale-by", type=float, default=d.tiled_redraw_upscale_by,
                   help="tiled redraw output scale relative to the base image")
    g.add_argument("--tiled-redraw-seed", type=_seed_argument, default="random",
                   help="integer seed or 'random' (chosen once at startup)")
    g.add_argument("--tiled-redraw-steps", type=int, default=d.tiled_redraw_steps,
                   help="diffusion steps per redraw tile")
    g.add_argument("--tiled-redraw-sampler", dest="tiled_redraw_sampler_name",
                   default=d.tiled_redraw_sampler_name, choices=sorted(known_samplers()),
                   help="upscale sampler; each model accepts the samplers its preset lists")
    g.add_argument("--tiled-redraw-scheduler", default=d.tiled_redraw_scheduler,
                   choices=sorted(known_schedulers()),
                   help="upscale scheduler; each model accepts the schedulers its preset lists")
    g.add_argument("--tiled-redraw-denoise", type=float, default=d.tiled_redraw_denoise,
                   help="tile denoise strength from {:g} to {:g}; higher values alter more detail".format(
                       *TILED_REDRAW_DENOISE_RANGE))
    g.add_argument(
        "--tiled-redraw-traversal",
        default=d.tiled_redraw_traversal,
        choices=TRAVERSALS,
        help="tile traversal order; disabled performs only the initial whole-image upscale",
    )


def _add_colormatch_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--no-color-match", dest="run_color_match", action="store_false",
                   default=d.run_color_match,
                   help="skip the standalone ColorMatch stage")
    g.add_argument("--color-match-method", default=d.color_match_method,
                   choices=color_match.METHODS,
                   help="color transfer: %(choices)s")
    g.add_argument("--color-match-strength", type=float, default=d.color_match_strength,
                   help="transfer strength from {:g} (off) to {:g} (full)".format(
                       *COLOR_MATCH_STRENGTH_RANGE))


def _add_seedvr2_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--seedvr2-resolution", type=int, default=d.seedvr2.resolution,
                   help="target short-edge pixels; aspect ratio is preserved")
    g.add_argument("--seedvr2-max-resolution", type=int, default=d.seedvr2.max_resolution,
                   help="long-edge pixel cap used to limit VRAM")
    g.add_argument("--seedvr2-seed", type=_seed_argument, default="random",
                   help="32-bit integer seed or 'random' (chosen once at startup)")
    g.add_argument("--seedvr2-model", default=d.seedvr2.dit_model,
                   help="SeedVR2 DiT checkpoint under model-root/SEEDVR2")
    g.add_argument("--seedvr2-fp8-backend", default=d.seedvr2.fp8_backend,
                   choices=FP8_BACKENDS,
                   help="mixed-FP8 execution: auto selects native FP8 on CUDA "
                        "capability 8.9+, otherwise conversion when memory safely "
                        "fits it and Marlin as the lower-memory fallback")
    g.add_argument("--seedvr2-color-correction", default=d.seedvr2.color_correction,
                   choices=COLOR_CORRECTIONS,
                   help="SeedVR2-internal correction: %(choices)s")


def _add_upscale_blend_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--no-blend", dest="run_blend", action="store_false",
                   default=d.run_blend,
                   help="skip the separate model-upscale/Lanczos/blend stage")
    g.add_argument("--blend-upscale-model", dest="blend_upscale_model_name",
                   default=d.blend_upscale_model_name,
                   help="model under model-root/upscale_models used only by final blend")
    g.add_argument("--blend-refiner-model", dest="blend_refiner_model_name",
                   default=d.blend_refiner_model_name,
                   help="optional 1x model applied to the resized blend reference; "
                        "use an empty string to disable")
    g.add_argument("--blend-factor", type=float, default=d.blend_factor,
                   help="blend strength from {:g} to {:g}".format(*BLEND_FACTOR_RANGE))
    g.add_argument("--blend-mode", default=d.blend_mode, choices=blend.MODES,
                   help="blend mode: %(choices)s")


def _add_model_upscale_and_dlss_5_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--run-model-upscale", action="store_true",
                   default=d.run_model_upscale,
                   help="direct model upscale without diffusion redraw or SeedVR2")
    g.add_argument("--model-upscale-model", dest="model_upscale_name",
                   default=d.model_upscale_name,
                   help="direct upscaler under model-root/upscale_models")
    g.add_argument("--model-upscale-resolution", type=int,
                   default=d.model_upscale_resolution,
                   help="direct upscale output longest side ({} to {})".format(
                       *MODEL_UPSCALE_RESOLUTION_RANGE))
    g.add_argument("--run-dlss5", action="store_true", default=d.run_dlss5,
                   help="apply DLSS5NR same-resolution enhancement")
    g.add_argument("--dlss5-position", choices=dlss5.POSITIONS, default=d.dlss5_position,
                   help="run DLSS5NR before upscaling or after all processing (default: %(default)s)")
    g.add_argument("--dlss5-intensity", type=float, default=d.dlss5_intensity,
                   help="DLSS5NR residual strength from {:g} to {:g}".format(*dlss5.INTENSITY_RANGE))
    g.add_argument("--dlss5-style", type=int, choices=dlss5.STYLES, default=d.dlss5_style,
                   help="DLSS5NR learned style index")
    g.add_argument("--dlss5-tone", type=float, default=d.dlss5_tone,
                   help="DLSS5NR tone conditioning from {:g} to {:g}; bright-natural uses {:g}".format(
                       *dlss5.CONTROL_RANGES["tone"], DLSS5_BRIGHT_NATURAL["tone"]))
    g.add_argument("--dlss5-structure", type=float, default=d.dlss5_structure,
                   help="DLSS5NR structure conditioning from {:g} to {:g}".format(
                       *dlss5.CONTROL_RANGES["structure"]))
    g.add_argument("--dlss5-skin", type=float, default=d.dlss5_skin,
                   help="DLSS5NR skin response from {:g} (automatic) to {:g}; not exposure".format(
                       *dlss5.CONTROL_RANGES["skin"]))
    g.add_argument("--dlss5-auto-mask", action=argparse.BooleanOptionalAction,
                   default=d.dlss5_auto_mask, help="automatic DLSS5NR mask conditioning")
    g.add_argument("--dlss5-seed", default=d.dlss5_seed,
                   help="DLSS5NR uint32 seed; 'generation' follows the generation seed")


def _add_output_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument(
        "--final-cleanup",
        dest="run_final_cleanup",
        action="store_true",
        default=d.run_final_cleanup,
        help="suppress low-contrast artifacts while protecting structural edges",
    )
    g.add_argument(
        "--final-cleanup-strength",
        type=float,
        default=d.final_cleanup_strength,
        help="edge-aware cleanup strength from {:g} to {:g}".format(*final_cleanup.STRENGTH_RANGE),
    )
    g.add_argument(
        "--restoration-mode",
        choices=restoration.MODES,
        default=d.restoration_mode,
        help="same-resolution restoration mode",
    )
    g.add_argument(
        "--restoration-strength",
        type=float,
        default=d.restoration_strength,
        help="restoration blend strength from {:g} to {:g}".format(*restoration.STRENGTH_RANGE),
    )
    g.add_argument(
        "--tonal-balance",
        dest="run_tonal_balance",
        action="store_true",
        default=d.run_tonal_balance,
        help="expand tonal range and correct a conservative global color cast",
    )
    g.add_argument(
        "--tonal-balance-black-percentile",
        type=float,
        default=d.tonal_balance_black_percentile,
        help="per-image perceptual percentile mapped to black ({:g} to {:g})".format(
            *tonal_balance.BLACK_PERCENTILE_RANGE),
    )
    g.add_argument(
        "--tonal-balance-white-percentile",
        type=float,
        default=d.tonal_balance_white_percentile,
        help="per-image perceptual percentile mapped to white ({:g} to {:g})".format(
            *tonal_balance.WHITE_PERCENTILE_RANGE),
    )
    g.add_argument(
        "--tonal-balance-neutral-strength",
        type=float,
        default=d.tonal_balance_neutral_strength,
        help="neutral color-cast correction strength from {:g} to {:g}".format(
            *tonal_balance.NEUTRAL_STRENGTH_RANGE),
    )
    g.add_argument("--state-dir", default=d.state_dir,
                   help="persistent queue, progress, and process-lock directory")
    g.add_argument("--media-dir", default="media",
                   help="single media root; source, jobs, idle, and evaluations use separate subdirectories")
    g.add_argument("--filename", default=d.filename,
                   help="filename template; supports %%time, %%date, %%width, %%height, %%counter")
    g.add_argument("--subdir", default=d.subdir,
                   help="subdirectory below media-dir/source; supports %%hostname; empty writes to the source root")
    g.add_argument("--extension", default=d.extension,
                   choices=OUTPUT_EXTENSIONS,
                   help="output image format: %(choices)s")
    g.add_argument("--quality", type=int, default=d.quality,
                   help="JPEG/WebP quality from {} to {}".format(*QUALITY_RANGE))
    g.add_argument("--save-intermediates", action="store_true",
                   help="also write the base / tiled redraw / ColorMatch / SeedVR2 stages")
    g.add_argument("--no-save", dest="save", action="store_false",
                   help="do not write files; incompatible with resumable batch/service mode")


def _add_http_service_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--service-mode", action="store_true",
                   help="serve the loopback monitoring and image-management API")
    g.add_argument("--api-host", default=d.api_host,
                   help="loopback IP address used by the HTTP API")
    g.add_argument("--api-port", type=int, default=d.api_port,
                   help="TCP port used by the HTTP API")
    g.add_argument(
        "--no-mcp",
        dest="mcp_enabled",
        action="store_false",
        default=d.mcp_enabled,
        help="disable the first-party Streamable HTTP MCP endpoint",
    )
    g.add_argument(
        "--mcp-host",
        default=d.mcp_host,
        help="loopback IP address used by the MCP endpoint",
    )
    g.add_argument(
        "--mcp-port",
        type=int,
        default=d.mcp_port,
        help="TCP port used by the Streamable HTTP MCP endpoint",
    )


def _add_stages_runtime_options(g: argparse._ArgumentGroup, d: WorkflowConfig) -> None:
    g.add_argument("--no-tiled-redraw", dest="run_tiled_redraw", action="store_false",
                   default=d.run_tiled_redraw,
                   help="skip tiled redraw")
    g.add_argument("--no-seedvr2", dest="run_seedvr2", action="store_false",
                   default=d.run_seedvr2,
                   help="skip the SeedVR2 upscaler (and the blend)")
    g.add_argument("--device", default=d.device,
                   help="PyTorch device; use cuda for the supported production path")
    g.add_argument("--dtype", default="bfloat16", choices=sorted(DTYPES),
                   help="model compute precision; keep bfloat16 unless debugging "
                        "or using hardware without bfloat16 support")
    g.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                   help="minimum severity written to the console and log file")
    g.add_argument("--log-file", default=None,
                   help="optional rotating log file (10 MiB, five backups)")
    g.add_argument("--verbose", "-v", action="store_true",
                   help="enable DEBUG logging, overriding log-level")


# Settings sections in the order --help, the generated TOML template, and
# the effective-config report list them.
_CONFIG_OPTION_GROUPS: tuple[
    tuple[str, Callable[[argparse._ArgumentGroup, WorkflowConfig], None]], ...
] = (
    ("pipeline profile", _add_pipeline_profile_options),
    ("input mode", _add_input_mode_options),
    ("idle generation", _add_idle_generation_options),
    ("resolution", _add_resolution_options),
    ("sampling", _add_sampling_options),
    ("conditioning enhancers", _add_conditioning_enhancers_options),
    ("Reference images", _add_reference_options),
    ("visual relay", _add_visual_relay_options),
    ("models", _add_models_options),
    ("Tiled redraw", _add_tiled_redraw_options),
    ("ColorMatch", _add_colormatch_options),
    ("SeedVR2", _add_seedvr2_options),
    ("Upscale blend", _add_upscale_blend_options),
    ("Model upscale and DLSS 5", _add_model_upscale_and_dlss_5_options),
    ("output", _add_output_options),
    ("HTTP service", _add_http_service_options),
    ("stages / runtime", _add_stages_runtime_options),
)


def build_config_parser() -> argparse.ArgumentParser:
    """Build the internal parser that defines TOML settings and defaults."""
    p = argparse.ArgumentParser(
        prog="imago",
        add_help=False,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    d = WorkflowConfig()
    for title, add_options in _CONFIG_OPTION_GROUPS:
        add_options(p.add_argument_group(title), d)
    return p


def build_parser() -> argparse.ArgumentParser:
    """Build the public command-line interface."""
    p = argparse.ArgumentParser(
        prog="imago",
        description="Standalone image-generation and upscaling pipeline.",
    )
    p.add_argument(
        "--config",
        "-c",
        default=None,
        metavar="FILE",
        help="TOML generation configuration",
    )
    action = p.add_mutually_exclusive_group()
    action.add_argument(
        "--generate-config",
        nargs="?",
        const="imago.toml",
        default=None,
        metavar="FILE",
        help="write a complete default TOML config and exit "
             "(default file: imago.toml)",
    )
    action.add_argument(
        "--prompt",
        "-p",
        default=None,
        help="generate this prompt once, ignoring the configured source or theme",
    )
    action.add_argument("--backup", metavar="DIR", help="back up configuration, durable state, and favorited originals")
    action.add_argument("--restore-backup", metavar="DIR", help="restore a backup while the service is stopped")
    action.add_argument(
        "--reset-status",
        action="store_true",
        help="clear completion state for the configured source or theme and exit",
    )
    action.add_argument(
        "--list-profiles",
        action="store_true",
        help="list packaged pipeline profiles and exit",
    )
    action.add_argument(
        "--show-profile",
        metavar="NAME",
        help="show the latest packaged revision of a pipeline profile and exit",
    )
    action.add_argument(
        "--show-effective-config",
        action="store_true",
        help="print the fully merged configuration and exit",
    )
    action.add_argument(
        "--check-source-drained",
        action="store_true",
        help="print whether the running source service has no queued, running, "
             "or unindexed work as JSON {\"empty\": bool, \"instance_id\": str} and exit",
    )
    action.add_argument(
        "--apply-profile",
        metavar="NAME",
        help="atomically apply the latest profile revision to --config and exit",
    )
    action.add_argument(
        "--upgrade-profile",
        action="store_true",
        help="upgrade the configured profile to its latest revision and exit",
    )
    p.add_argument(
        "--negative-prompt",
        default=argparse.SUPPRESS,
        help="override the configured global negative prompt",
    )
    p.add_argument(
        "--keep-pipeline-overrides",
        action="store_true",
        help="retain [pipeline-overrides] while applying or upgrading a profile",
    )
    return p


def _resolve_media_dir(args: argparse.Namespace) -> None:
    if not isinstance(args.media_dir, str) or not args.media_dir.strip():
        raise SystemExit("media-dir must be a non-empty directory")
    if any(character in args.media_dir for character in "\0\r\n"):
        raise SystemExit("media-dir contains an invalid character")
    media = Path(args.media_dir).expanduser()
    media_root = media.resolve()
    if media_root == Path(media_root.anchor):
        raise SystemExit("media-dir must not be the filesystem root")
    state_root = Path(args.state_dir).expanduser().resolve()
    if (
        media_root == state_root
        or media_root.is_relative_to(state_root)
        or state_root.is_relative_to(media_root)
    ):
        raise SystemExit("media-dir and state-dir must not overlap")
    args.output_dir = os.fspath(media / "source")
    args.job_output_dir = os.fspath(media / "jobs")
    args.idle_output_dir = os.fspath(media / "idle")
    args.probe_output_dir = os.fspath(media / "evaluations")


def config_from_args(args: argparse.Namespace) -> WorkflowConfig:
    _resolve_media_dir(args)
    defaults = WorkflowConfig()
    profile = get_profile(args.pipeline_profile, args.profile_revision)
    references = []
    for entry in args.references or ():
        role, separator, path = str(entry).partition("=")
        if not separator or not role or not path:
            raise SystemExit(f"reference must be ROLE=PATH (got {entry!r})")
        references.append((role, path, ""))
    if references and not args.reference_mode:
        raise SystemExit("reference images require reference-mode")
    try:
        model_root = loaders.normalize_model_root(args.model_root)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    parsed_loras = parse_lora_config(args.loras)
    if parsed_loras is None:
        # Without configured LoRAs, the selected model's bundle defaults apply.
        loras = list(default_loras(args.dit_model_name))
        lora_trigger_buckets = defaults.lora_trigger_buckets
    else:
        loras, lora_trigger_buckets = parsed_loras
    sampler_name = require_choice(args.sampler_name, known_samplers(), "sampler")
    scheduler = require_choice(args.scheduler, known_schedulers(), "scheduler")
    tiled_redraw_sampler = require_choice(
        args.tiled_redraw_sampler_name, known_samplers(), "tiled-redraw-sampler"
    )
    tiled_redraw_scheduler = require_choice(
        args.tiled_redraw_scheduler, known_schedulers(), "tiled-redraw-scheduler"
    )
    color_method = require_choice(
        args.color_match_method, color_match.METHODS, "color-match-method"
    )
    color_strength = _unit_float(args.color_match_strength, "color-match-strength")
    blend_mode = require_choice(args.blend_mode, blend.MODES, "blend-mode")
    blend_factor = _unit_float(args.blend_factor, "blend-factor")
    final_cleanup_strength = _unit_float(
        args.final_cleanup_strength,
        "final-cleanup-strength",
    )
    restoration_strength = _unit_float(
        args.restoration_strength,
        "restoration-strength",
    )
    dtype_name = require_choice(args.dtype, DTYPES, "dtype")
    seedvr2 = SeedVR2Config(
        dit_model=args.seedvr2_model,
        fp8_backend=args.seedvr2_fp8_backend,
        model_dir=os.path.join(model_root, SEEDVR2_DIR),
        seed=resolve_seed(args.seedvr2_seed, "seedvr2-seed", MAX_SEEDVR2_SEED),
        resolution=args.seedvr2_resolution,
        max_resolution=args.seedvr2_max_resolution,
        color_correction=args.seedvr2_color_correction,
        device=args.device,
        dtype=dtype_name,
    )
    cfg = WorkflowConfig(
        config_schema=args.config_schema,
        pipeline_profile=args.pipeline_profile,
        profile_revision=args.profile_revision,
        enhancement_preset=profile.enhancement_preset,
        enhancement_revision=profile.enhancement_revision,
        default_recipe_id=args.default_recipe_id,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        prompt_style=args.prompt_style,
        prompt_prefix=args.prompt_prefix,
        theme_system_prompt=args.theme_system_prompt,
        model_root=model_root,
        dit_model_name=args.dit_model_name,
        text_encoder_model_name=args.text_encoder_model_name,
        vae_name=args.vae_name,
        decode_vae_name=args.decode_vae_name,
        vae_degrid=args.vae_degrid,
        magic_prompt=args.magic_prompt,
        snapback=args.snapback,
        fp8_backend=args.fp8_backend,
        int8_backend=args.int8_backend,
        loras=loras,
        lora_trigger_buckets=lora_trigger_buckets,
        upscale_model_name=args.upscale_model_name,
        blend_upscale_model_name=args.blend_upscale_model_name,
        blend_refiner_model_name=args.blend_refiner_model_name or None,
        aspect_ratio=args.aspect_ratio,
        megapixels=args.megapixels,
        multiple_of=args.multiple_of,
        batch_size=args.batch_size,
        width=args.width,
        height=args.height,
        seed=resolve_seed(args.seed, "seed"),
        acceleration_mode=args.acceleration_mode,
        workflow=args.workflow,
        steps=args.steps,
        cfg=args.cfg,
        sampler_name=sampler_name,
        scheduler=scheduler,
        seed_variance_strength=args.seed_variance_strength,
        seed_variance_percent=args.seed_variance_percent,
        seed_variance_distribution=args.seed_variance_distribution,
        seed_variance_granularity=args.seed_variance_granularity,
        seed_variance_mask_percent=args.seed_variance_mask_percent,
        seed_variance_mask_starts_at=args.seed_variance_mask_starts_at,
        prompt_adherence_strength=args.prompt_adherence_strength,
        prompt_adherence_text_scale=args.prompt_adherence_text_scale,
        negative_guidance_strength=args.negative_guidance_strength,
        negative_guidance_steps=args.negative_guidance_steps,
        edit_subject_boost=args.edit_subject_boost,
        edit_scene_boost=args.edit_scene_boost,
        edit_grounding_px=args.edit_grounding_px,
        edit_system_prompt=args.edit_system_prompt,
        edit_prompt_prefix=args.edit_prompt_prefix,
        visual_relay_mode=args.visual_relay_mode,
        visual_relay_source_prefix=args.visual_relay_source_prefix,
        visual_relay_target_prefix=args.visual_relay_target_prefix,
        visual_relay_source_longest_side=args.visual_relay_source_longest_side,
        visual_relay_grounding_px=args.visual_relay_grounding_px,
        visual_relay_grounding_system_prompt=(
            args.visual_relay_grounding_system_prompt
        ),
        visual_relay_depth_strength=args.visual_relay_depth_strength,
        visual_relay_clean_reference_boost=(
            args.visual_relay_clean_reference_boost
        ),
        tiled_redraw_seed=resolve_seed(args.tiled_redraw_seed, "tiled-redraw-seed"),
        tiled_redraw_steps=args.tiled_redraw_steps,
        tiled_redraw_sampler_name=tiled_redraw_sampler,
        tiled_redraw_scheduler=tiled_redraw_scheduler,
        tiled_redraw_denoise=args.tiled_redraw_denoise,
        tiled_redraw_upscale_by=args.tiled_redraw_upscale_by,
        tiled_redraw_traversal=args.tiled_redraw_traversal,
        color_match_method=color_method,
        color_match_strength=color_strength,
        run_color_match=args.run_color_match,
        seedvr2=seedvr2,
        blend_factor=blend_factor,
        blend_mode=blend_mode,
        run_final_cleanup=args.run_final_cleanup,
        run_model_upscale=args.run_model_upscale,
        model_upscale_name=args.model_upscale_name,
        model_upscale_resolution=args.model_upscale_resolution,
        run_dlss5=args.run_dlss5,
        dlss5_position=args.dlss5_position,
        dlss5_intensity=args.dlss5_intensity,
        dlss5_style=args.dlss5_style,
        dlss5_tone=args.dlss5_tone,
        dlss5_structure=args.dlss5_structure,
        dlss5_skin=args.dlss5_skin,
        dlss5_auto_mask=args.dlss5_auto_mask,
        dlss5_seed=dlss5.parse_seed(args.dlss5_seed),
        final_cleanup_strength=final_cleanup_strength,
        restoration_mode=args.restoration_mode,
        restoration_strength=restoration_strength,
        run_tonal_balance=args.run_tonal_balance,
        tonal_balance_black_percentile=args.tonal_balance_black_percentile,
        tonal_balance_white_percentile=args.tonal_balance_white_percentile,
        tonal_balance_neutral_strength=args.tonal_balance_neutral_strength,
        state_dir=args.state_dir,
        output_dir=args.output_dir,
        job_output_dir=args.job_output_dir,
        filename=args.filename,
        subdir=args.subdir,
        extension=args.extension,
        quality=args.quality,
        save_intermediates=args.save_intermediates,
        service_mode=args.service_mode,
        api_host=args.api_host,
        api_port=args.api_port,
        mcp_enabled=args.mcp_enabled,
        mcp_host=args.mcp_host,
        mcp_port=args.mcp_port,
        run_tiled_redraw=args.run_tiled_redraw,
        run_seedvr2=args.run_seedvr2,
        run_blend=args.run_blend,
        save=args.save,
        device=args.device,
        dtype=DTYPES[dtype_name],
    )
    try:
        if args.reference_mode:
            cfg = cfg.with_references(
                args.reference_mode, references,
                strength=args.reference_strength, variant=args.reference_variant,
            )
        validate_settings(cfg)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    return cfg


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the small public CLI and merge it over the TOML-backed defaults."""
    cli_args = build_parser().parse_args(argv)
    if (
        cli_args.list_profiles
        or cli_args.show_profile
        or cli_args.apply_profile
        or cli_args.upgrade_profile
    ):
        return cli_args
    settings_parser = build_config_parser()
    if cli_args.config and not cli_args.generate_config:
        if cli_args.restore_backup:
            if Path(cli_args.config).exists():
                try:
                    configured = load_config(
                        cli_args.config,
                        config_options(settings_parser),
                    )
                    settings_parser.set_defaults(**configured)
                except (OSError, ValueError, SystemExit):
                    cli_args._restore_config_unreadable = True
        else:
            configured = load_config(
                cli_args.config,
                config_options(settings_parser),
            )
            settings_parser.set_defaults(**configured)
    args = settings_parser.parse_args([])
    vars(args).update(vars(cli_args))
    _resolve_media_dir(args)
    return args
