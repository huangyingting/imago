"""Configuration files, versioned pipeline profiles, and template generation.

A config file keeps operational settings at the top level and may contain one
``[pipeline-overrides]`` table for explicit deviations from its selected
versioned profile, e.g.::

    config-schema = 3
    pipeline-profile = "balanced"
    profile-revision = 1
    sources = ["/data/prompts/**/*.txt", "!/data/prompts/archive/**"]
    state-dir = "/data/state"
    media-dir = "/data/media"
    reconcile-interval = 300 # Safety scan every five minutes

    [pipeline-overrides]
    steps = 8

Schema 3 is mandatory. Applying a profile replaces versioned profile intent
while preserving operational values.
``imago --generate-config`` derives a complete template from the same
argument parser, keeping the template and runtime defaults in sync.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tomllib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from textwrap import wrap
from typing import Any

from .profiles import (
    CONFIG_SCHEMA,
    DEFAULT_PROFILE,
    DEFAULT_PROFILE_REVISION,
    PROFILE_MANAGED_KEYS,
    get_profile,
    identity_edit_values,
    latest_revision,
    resolve_profile,
    validate_identity_edit_profile,
)
from .state import atomic_write_text, fsync_directory

__all__ = [
    "AppliedProfile",
    "apply_pipeline_profile",
    "config_options",
    "load_config",
    "prune_recipe_generation_settings",
    "render_config_template",
    "render_effective_config",
    "write_config_template",
]

_RECIPE_PARAMETER_KEYS = {
    "seed": "seed",
    "width": "width",
    "height": "height",
    "steps": "steps",
    "workflow": "workflow",
    "model": "dit-model",
    "decode_vae": "decode-vae",
    "vae_degrid": "vae-degrid",
    "magic_prompt": "magic-prompt",
    "negative_prompt": "negative-prompt",
    "negative_guidance_strength": "negative-guidance-strength",
    "negative_guidance_steps": "negative-guidance-steps",
    "cfg": "cfg",
    "sampler": "sampler",
    "scheduler": "scheduler",
    "anatomy_review": "anatomy-review",
    "visual_relay_mode": "visual-relay-mode",
    "visual_relay_source_prefix": "visual-relay-source-prefix",
    "visual_relay_target_prefix": "visual-relay-target-prefix",
    "final_cleanup": "final-cleanup",
    "final_cleanup_strength": "final-cleanup-strength",
    "restoration_mode": "restoration-mode",
    "restoration_strength": "restoration-strength",
    "tonal_balance": "tonal-balance",
    "prompt_style": "prompt-style",
    "prompt_prefix": "prompt-prefix",
    "loras": "loras",
}
_RECIPE_OWNED_CONFIG_KEYS = frozenset(
    {
        *_RECIPE_PARAMETER_KEYS.values(),
        "aspect-ratio",
        "megapixels",
        "multiple-of",
        "run-tiled-redraw",
        "upscale-model",
        "tiled-redraw-upscale-by",
        "tiled-redraw-seed",
        "tiled-redraw-steps",
        "tiled-redraw-sampler",
        "tiled-redraw-scheduler",
        "tiled-redraw-denoise",
        "tiled-redraw-traversal",
        "run-color-match",
        "color-match-method",
        "color-match-strength",
        "run-seedvr2",
        "seedvr2-model",
        "seedvr2-resolution",
        "seedvr2-max-resolution",
        "seedvr2-color-correction",
        "seedvr2-degrid",
        "seedvr2-seed",
        "run-blend",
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
    }
)

_TEMPLATE_SKIP = {
    "help",
    "config",
    "generate_config",
    "list_profiles",
    "show_profile",
    "show_effective_config",
    "apply_profile",
    "upgrade_profile",
    "identity_reference",
    "enable_identity_edit",
    "disable_identity_edit",
    "keep_pipeline_overrides",
}
_TEMPLATE_HIDE: set[str] = {
    "seed",
    "tiled_redraw_seed",
    "seedvr2_seed",
    "anatomy_review",
}
_TEMPLATE_COMMENTED_DEFAULTS: set[str] = {"anatomy_review_instruction"}
_PLACEHOLDERS: dict[str, Any] = {
    "sources": [
        "/data/imago/prompts/**/*.txt",
        "/data/imago/special.prompts",
        "!/data/imago/prompts/archive/**",
        "!/data/imago/prompts/**/draft-?.txt",
    ],
    "theme": "A visual theme for Qwen to expand into varied prompts",
    "prompt_count": 0,
    "reconcile_interval": 300,
    "width": 1248,
    "height": 1248,
    "log_file": "/data/imago/runtime/logs/imago.log",
    "edit_subject_image": "/data/imago/subject.jpg",
    "edit_scene_image": "/data/imago/scene.jpg",
    "edit_subject_boost_mask": "/data/imago/subject-boost-mask.png",
}
_TEMPLATE_DEFAULTS: dict[str, Any] = {
    "config_schema": CONFIG_SCHEMA,
    "pipeline_profile": DEFAULT_PROFILE,
    "profile_revision": DEFAULT_PROFILE_REVISION,
    "default_recipe_id": "default",
    "media_dir": "media",
}
_HELP_OVERRIDES = {
    "prompt_mode": "Select the active source or theme block; CLI --prompt ignores both",
    "idle_generation": "SERVICE MODE ONLY: generate one bundled wildcard job whenever both source/theme work and submitted jobs are empty",
    "idle_prompt_seed": "Random seed for the wildcard/template sequence; use an integer for repeatable prompt order or 'random' at each service start",
    "sources": "SOURCE MODE: Git-style glob list where normal entries include and leading ! entries exclude; supports *, **, ?, and character classes; regex is not supported; concrete folders recursively include .txt, .text, .prompt, and .prompts files; concrete files are included regardless of extension; relative entries resolve from the process working directory",
    "reconcile_interval": "SOURCE MODE ONLY: filesystem events ingest new files immediately; this full metadata scan recovers missed events, and 0 consumes current files then exits",
    "theme": "THEME MODE: subject and requirements that resident Qwen expands into image prompts",
    "theme_system_prompt": "THEME MODE ONLY: editable Qwen expansion instructions; the generated value is Krea 2's official system prompt",
    "negative_prompt": "Global weighted negative concepts applied to every prompt; comma, semicolon, or newline separates concepts",
    "negative_guidance_strength": "Negative-conditioning guidance strength; 0 disables and 0.2 adds 20% of the direction away from negative conditioning",
    "negative_guidance_steps": "Number of initial sampling steps that evaluate negative conditioning; values above total steps cover the full schedule",
    "prompt_count": "THEME MODE ONLY: total expansion count; omitted or 0 continues until interrupted, while a positive value is resumable and finite",
    "batch_size": "Number of independent images generated together for each prompt; larger values increase VRAM usage",
    "performance_mode": "Semantic render performance intent; standard uses the configured schedule and fast uses the validated four-step distilled kernel",
    "acceleration_mode": "Compute acceleration mode; standard uses lossless compute precision and turbo enables dynamic ConvRot INT8 and INT8 attention on supported GPUs",
    "variation_mode": "Semantic composition intent; stable preserves the configured model behavior and explore uses the validated early-step SDA program",
    "model_root": "Absolute model-library root containing diffusion_models, text_encoders, vae, loras, controlnet, depth_anything, upscale_models, restoration_models, SEEDVR2, and optional DLSS5NR",
    "decode_vae_name": "VAE used only for final image decoding; encoding continues to use vae",
    "vae_degrid": "Suppress the faint 2px Nyquist lattice produced by Wan/Qwen-Image VAE decoders before upscaling",
    "magic_prompt": "MODELS WITH MAGIC PROMPT ONLY: expand the prompt into the model's own structured caption with its Magic Prompt adapter before encoding",
    "loras": "LoRAs under model-root/loras, applied in listed order with independent strengths; use an empty array to disable all LoRAs",
    "edit_subject_image": "IDENTITY EDIT ONLY: subject image used for both clean VAE reference tokens and Qwen3-VL grounding; omitted disables edit mode",
    "edit_scene_image": "IDENTITY EDIT ONLY: optional scene image placed before the required subject reference",
    "edit_subject_boost_mask": "IDENTITY EDIT ONLY: optional grayscale mask limiting the subject-reference fidelity boost",
    "edit_prompt_prefix": "IDENTITY EDIT ONLY: text prepended once to identify the reference person as the main character; an empty string disables it",
    "state_dir": "Persistent operational state root containing the SQLite source queue, theme progress, and process lock; keep it separate from disposable image output; relative paths resolve from the working directory",
    "media_dir": "Media root: source, jobs, idle, and uncatalogued evaluations live in separate managed subdirectories; relative paths resolve from the working directory",
    "filename": "Filename template supporting %time, %date, %width, %height, and %counter; collisions are resolved safely",
    "subdir": "Subdirectory below media-dir/source; supports %hostname; an empty string writes directly to the source root",
    "quality": "JPEG/WebP quality from 1 to 100; PNG ignores this value",
    "run_tonal_balance": "After every enhancement stage, expand CIELAB lightness and correct a conservative global color cast without removing color",
    "run_final_cleanup": "After blend, suppress low-contrast high-frequency artifacts while protecting structural edges",
    "final_cleanup_strength": "Edge-aware final cleanup strength from 0 to 1; 0.4 is the validated 4096-pixel default",
    "restoration_mode": "Optional same-resolution restoration: off, smart-sharpen, scunet-real-psnr, scunet-real-gan, or dncnn-color-blind",
    "restoration_strength": "Restoration blend strength from 0 to 1; neural modes blend their restored output with the source",
    "tonal_balance_black_percentile": "Per-image CIELAB lightness percentile mapped to black, from 0 to 5",
    "tonal_balance_white_percentile": "Per-image CIELAB lightness percentile mapped to white, from 95 to 100",
    "tonal_balance_neutral_strength": "Global cast-correction strength from 0 to 1; zero keeps chroma unchanged",
    "save": "Write generated images to disk; source and theme modes require this for resumable completion state",
    "service_mode": "Run the loopback service API alongside persistent source or theme processing; CLI --prompt and --reset-status do not start it",
    "api_host": "Numeric loopback IP address for the HTTP API, normally 127.0.0.1; hostnames and non-loopback bindings are rejected",
    "api_port": "Unused TCP port from 1 to 65535 for the HTTP API",
    "mcp_enabled": "Expose the first-party Streamable HTTP MCP endpoint while service mode is running; enabled MCP requires batch-size=1 because each generation returns one image",
    "mcp_host": "Numeric loopback IP address for MCP; expose it only through an authenticated HTTPS reverse proxy",
    "mcp_port": "Unused TCP port from 1 to 65535 for MCP; it must differ from api-port",
    "run_tiled_redraw": "Run tiled redraw after base generation",
    "run_color_match": "Run ColorMatch after tiled redraw",
    "run_seedvr2": "Run the SeedVR2 diffusion upscaler",
    "run_blend": "Run the separate model-upscale/Lanczos blend after SeedVR2",
    "dtype": "Model compute precision; bfloat16 is recommended for the target A100, float16 improves compatibility, and float32 is for debugging",
}
_GROUP_INTROS = {
    "pipeline profile": (
        "Profiles own pixel-affecting generation and enhancement settings.",
        "Identity Edit is an independent layer and requires edit-subject-image when enabled.",
        "Use [pipeline-overrides] at the end of this file for intentional deviations.",
    ),
    "input mode": (
        "Only the block selected by prompt-mode is validated and used.",
        "Source entries include paths; entries beginning with ! exclude paths and never re-include them.",
        "Source mode stores its queue in state-dir/.imago-source-queue.sqlite3 using WAL synchronous=NORMAL.",
        "Use `imago --config FILE --reset-status` to clear completion state without deleting images.",
    ),
    "idle generation": (
        "Idle generation is opt-in and uses the bundled wldga seed archive and wildcard catalogs.",
        "Submitted jobs and source/theme work always take priority; one idle job is held in a separate lowest-priority queue and written under media-dir/idle.",
        "A running render finishes safely, then newly arrived foreground work runs before the next idle job.",
        "Failed idle jobs use exponential backoff instead of creating a tight retry loop.",
    ),
    "anatomy review": (
        "The review reuses the Qwen3-VL text encoder already resident for prompt encoding, so it costs a short generation rather than a model load.",
        "It runs on the base render only, before tiled redraw, SeedVR2 and blend, so a rejected image is discarded before the expensive stages run.",
        "A first-pass flag is re-checked with a stricter verification prompt and only a confirmed flag rejects the candidate.",
    ),
    "resolution": (
        "Width and height override aspect-ratio and megapixels only when both are set.",
        "Base dimensions are rounded to multiple-of before upscaling.",
    ),
    "sampling": (
        "Configured random seeds resolve once per process; a per-job random seed resolves at submission.",
        "File prompts receive durable source/content identities; theme seeds resume from the atomic theme progress file; submitted jobs inherit the service seed unless they override it.",
    ),
    "conditioning enhancers": (
        "Both enhancers are opt-in; their zero-strength defaults preserve the original conditioning exactly.",
        "Seed variance derives a separate deterministic conditioning-noise seed for every batch image.",
        "Prompt adherence strengthens Krea 2's text-fusion path and can be combined cautiously with seed variance.",
        "Negative-conditioning guidance evaluates an independent weighted negative-conditioning branch.",
    ),
    "Identity edit": (
        "Edit mode is opt-in and automatically adds the configured identity-edit adapter.",
        "The subject image enters both Qwen3-VL for semantic grounding and the DiT as clean RoPE-frame reference tokens.",
        "Add edit-scene-image for two-reference placement; runtime ordering is scene first, subject last.",
    ),
    "visual relay": (
        "Visual relay uses one unchanged user prompt for both source- and target-medium stages.",
        "Fast uses grounded reference plus Depth; Fidelity atomically adds Identity Edit and a clean source latent.",
        "Source and target prefixes are deployment presets, not additional user prompts.",
    ),
    "models": (
        "Model-root must be absolute; individual checkpoint values may be absolute or relative to their category folder.",
    ),
    "output": (
        "PNG, JPEG, and WebP include the versioned generation manifest and A1111-compatible parameters.",
        "Set media-dir once; source, jobs, idle, and uncatalogued evaluations live in separate managed subdirectories.",
        "Relative state and output paths resolve from the process working directory, not from the TOML file location.",
    ),
    "HTTP service": (
        "The API provides health, runtime status, durable job submission/status, image listing/download, thumbnails, embedded generation data, and deletion.",
        "The companion MCP endpoint exposes only generation submission and job/image retrieval through the same validated API and durable queues.",
        "Submitted jobs run FIFO before the next source/theme item and may override the documented generation parameters without interrupting an active render.",
        "Both listeners deliberately accept only numeric loopback IP addresses; put MCP behind authenticated HTTPS before remote use.",
        "Source service mode requires a positive reconcile-interval so file watching remains active; a finite theme remains available for image management after reaching prompt-count.",
        "Thumbnail cache files live under state-dir/thumbnails and never pollute media output.",
    ),
    "stages / runtime": (
        "Disabled stages are skipped entirely, including their model validation and loading.",
    ),
}


def _canonical_key(dest: str) -> str:
    return dest.replace("_", "-")


def _preferred_key(action: argparse.Action) -> str:
    """Use the positive long CLI spelling, or the destination for ``--no-*``."""
    if action.dest == "loras":
        return "loras"
    if getattr(action, "const", None) is not False:
        long_options = [item[2:] for item in action.option_strings if item.startswith("--")]
        if long_options:
            return long_options[0]
    return _canonical_key(action.dest)


def config_options(parser: argparse.ArgumentParser) -> dict[str, str]:
    """Map canonical TOML keys to argparse destination names."""
    options: dict[str, str] = {}
    for action in parser._actions:
        if action.dest in _TEMPLATE_SKIP:
            continue
        options[_preferred_key(action)] = action.dest
    return options


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        if "\n" in value and "'''" not in value:
            return f"'''\n{value}'''"
        return json.dumps(value, ensure_ascii=True)
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(item, dict) for item in value):
            entries = "\n".join(f"  {_toml_value(item)}," for item in value)
            return f"[\n{entries}\n]"
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        fields = ", ".join(f"{key} = {_toml_value(item)}" for key, item in value.items())
        return f"{{ {fields} }}"
    raise TypeError(f"cannot write {type(value).__name__} as a TOML setting")


def _comment_lines(text: object) -> list[str]:
    value = str(text)
    value = value[:1].upper() + value[1:]
    return [f"# {line}" for line in wrap(value, width=84)]


def render_config_template(parser: argparse.ArgumentParser) -> str:
    """Return a documented one-file config using the default profile."""
    lines = [
        "# Imago configuration",
        "#",
        "# Quick start:",
        "#   1. Select `prompt-mode = \"source\"` or `prompt-mode = \"theme\"`.",
        "#   2. Configure the matching source or theme block below.",
        "#   3. Keep `state-dir` persistent and set `media-dir` for images.",
        "#   4. Run: imago --config imago.toml",
        "#",
        "# Only settings for the selected mode are used; the other mode is ignored.",
        "# For a one-time prompt, pass `--prompt` on the CLI to ignore both modes.",
        "# Source mode uses filesystem events; theme mode is continuous by default.",
        "# A full source reconciliation runs every 300 seconds as a safety net.",
        "#",
        "# Path resolution:",
        "#   - Relative source, state, and output paths use the process working directory.",
        "#   - The TOML file's directory does not affect relative paths.",
        "#   - Model-root must be absolute; checkpoint names may be relative to it.",
        "#   - The supplied systemd unit uses WorkingDirectory=/data/imago.",
        "#",
        "# Operational state:",
        "#   - Source queue: STATE_DIR/.imago-source-queue.sqlite3.",
        "#   - Submitted-job queue: STATE_DIR/.imago-submitted-job-queue.sqlite3.",
        "#   - Idle-job queue: STATE_DIR/.imago-idle-job-queue.sqlite3.",
        "#   - Theme progress: STATE_DIR/.imago-theme-progress.json.",
        "#   - Idle retry state: STATE_DIR/.imago-idle-generation.json.",
        "#   - Process lock: STATE_DIR/.imago.lock.",
        "#   - Thumbnail cache: STATE_DIR/thumbnails/.",
        "#   - WAL NORMAL avoids per-image fsync; abrupt power loss may replay work.",
        "#",
        "# Keep operational settings at the top level. The only supported table is",
        "# [pipeline-overrides], which must appear at the end of this file.",
    ]
    seen: set[str] = set()
    for group in parser._action_groups:
        actions = [
            action for action in group._group_actions
            if action.dest not in _TEMPLATE_SKIP
            and action.dest not in _TEMPLATE_HIDE
            and action.dest not in seen
            and _preferred_key(action) not in PROFILE_MANAGED_KEYS
        ]
        if not actions:
            continue
        title = group.title[:1].upper() + group.title[1:]
        lines.extend(("", f"# --- {title} ---"))
        introductions = _GROUP_INTROS.get(group.title, ())
        for introduction in introductions:
            lines.extend(_comment_lines(introduction))
        if introductions:
            lines.append("#")
        for action in actions:
            if action.dest in {"sources", "theme"}:
                lines.append("")
            seen.add(action.dest)
            key = _preferred_key(action)
            help_text = _HELP_OVERRIDES.get(action.dest, action.help)
            if help_text and help_text is not argparse.SUPPRESS:
                lines.extend(_comment_lines(help_text))
            value = action.default
            if action.dest in _TEMPLATE_DEFAULTS:
                value = _TEMPLATE_DEFAULTS[action.dest]
            if value is None:
                placeholder = _PLACEHOLDERS.get(action.dest)
                if placeholder is not None:
                    if action.dest == "sources":
                        lines.append(f"# {key} = [")
                        lines.extend(
                            f"#   {_toml_value(item)},"
                            for item in placeholder
                        )
                        lines.append("# ]")
                    else:
                        lines.append(f"# {key} = {_toml_value(placeholder)}")
                continue
            if action.dest in _TEMPLATE_COMMENTED_DEFAULTS:
                lines.append(f"# {key} = {_toml_value(value)}")
                continue
            lines.append(f"{key} = {_toml_value(value)}")
    profile = get_profile(DEFAULT_PROFILE, DEFAULT_PROFILE_REVISION)
    lines.extend(
        (
            "",
            "# --- Pipeline overrides ---",
            f"# Effective packaged profile: {profile.name}@{profile.revision}.",
            f"# {profile.description}.",
            "# Uncomment only settings that should intentionally differ from the profile.",
            "# Run `imago --config FILE --show-effective-config` to inspect the merge.",
            "# [pipeline-overrides]",
            "# steps = 8",
            "# sampler = \"er_sde\"",
            "# run-tiled-redraw = false",
        )
    )
    return "\n".join(lines) + "\n"


def write_config_template(path: str, parser: argparse.ArgumentParser) -> Path:
    """Create ``path`` with defaults, refusing to overwrite an existing file."""
    file = Path(path).expanduser()
    if file.suffix.lower() != ".toml":
        raise SystemExit(f"{file}: generated configuration must use a .toml filename")
    try:
        with file.open("x", encoding="utf-8") as fh:
            fh.write(render_config_template(parser))
    except FileExistsError as exc:
        raise SystemExit(f"refusing to overwrite existing config: {file}") from exc
    except OSError as exc:
        raise SystemExit(f"could not write config {file}: {exc}") from exc
    return file


def _read(path: Path) -> dict[str, Any]:
    if path.suffix.lower() != ".toml":
        raise SystemExit(f"{path}: configuration must be a .toml file")
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def _map_entries(
    entries: dict[str, Any],
    options: dict[str, str],
    file: Path,
    *,
    context: str,
) -> dict[str, Any]:
    mapped: dict[str, Any] = {}
    for key, value in entries.items():
        if key == "prompt":
            raise SystemExit(
                f"{file}: 'prompt' is CLI-only; pass it with --prompt"
            )
        dest = options.get(key)
        if dest is None:
            raise SystemExit(f"{file}: unknown option '{key}' in {context}")
        mapped[dest] = value
    return mapped


def load_config(path: str, valid: dict[str, str]) -> dict[str, Any]:
    """Read ``path`` and return it keyed by argparse destination names.

    ``valid`` maps known TOML keys to destinations; anything else is rejected
    so a typo in a service config fails loudly instead of being ignored.
    """
    file = Path(path).expanduser()
    if not file.exists():
        raise SystemExit(f"config file not found: {file}")
    raw = _read(file)
    if not isinstance(raw, dict):
        raise SystemExit(f"{file}: expected a table of options at the top level")

    overrides = raw.pop("pipeline-overrides", None)
    unexpected_tables = [
        key for key, value in raw.items() if isinstance(value, dict)
    ]
    if unexpected_tables:
        key = unexpected_tables[0]
        raise SystemExit(
            f"{file}: unsupported table [{key}]; only [pipeline-overrides] is allowed"
        )

    profile_metadata: dict[str, Any] = {}
    metadata_keys = {
        "config-schema",
        "pipeline-profile",
        "profile-revision",
        "identity-edit",
    }
    for key in tuple(raw):
        if key not in metadata_keys:
            continue
        profile_metadata[key] = raw.pop(key)

    profile_name = profile_metadata.get("pipeline-profile")
    required_metadata = {
        "config-schema",
        "pipeline-profile",
        "profile-revision",
        "identity-edit",
    }
    missing_metadata = required_metadata - profile_metadata.keys()
    if missing_metadata:
        missing = ", ".join(sorted(missing_metadata))
        raise SystemExit(
            f"{file}: schema-3 configuration requires {missing}"
        )

    schema = profile_metadata.get("config-schema")
    revision = profile_metadata.get("profile-revision")
    configured_identity = profile_metadata["identity-edit"]
    if schema != CONFIG_SCHEMA:
        raise SystemExit(
            f"{file}: config-schema must be {CONFIG_SCHEMA}"
        )
    if not isinstance(profile_name, str) or not profile_name:
        raise SystemExit(f"{file}: pipeline-profile must be a non-empty string")
    if isinstance(revision, bool) or not isinstance(revision, int):
        raise SystemExit(f"{file}: profile-revision must be an integer")
    if not isinstance(configured_identity, bool):
        raise SystemExit(f"{file}: identity-edit must be true or false")
    try:
        identity_edit = configured_identity
        profile_values = resolve_profile(profile_name, revision)
        profile_values.update(
            {
                key: value
                for key, value in identity_edit_values().items()
                if key not in {"sampler", "scheduler", "loras"}
            }
        )
        if identity_edit:
            validate_identity_edit_profile(profile_name, revision)
    except ValueError as exc:
        raise SystemExit(f"{file}: {exc}") from exc

    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict):
        raise SystemExit(f"{file}: pipeline-overrides must be a table")
    for key, value in overrides.items():
        if key not in PROFILE_MANAGED_KEYS:
            raise SystemExit(
                f"{file}: '{key}' is not a pipeline setting and cannot appear "
                "in [pipeline-overrides]"
            )
        if isinstance(value, dict):
            raise SystemExit(
                f"{file}: nested tables are not allowed in [pipeline-overrides]"
            )
    for key in raw:
        if key in PROFILE_MANAGED_KEYS:
            raise SystemExit(
                f"{file}: profile-owned setting '{key}' must be moved to "
                "[pipeline-overrides]"
            )

    out = _map_entries(profile_values, valid, file, context="pipeline profile")
    out.update(
        _map_entries(overrides, valid, file, context="pipeline-overrides")
    )
    out.update(_map_entries(raw, valid, file, context="top level"))
    out.update(
        {
            "config_schema": schema,
            "pipeline_profile": profile_name,
            "profile_revision": revision,
            "identity_edit": identity_edit,
        }
    )
    return out


@dataclass(frozen=True)
class AppliedProfile:
    """Result of atomically applying profile intent to one TOML file."""

    path: Path
    backup: Path
    profile: str
    revision: int
    identity_edit: bool
    removed_pipeline_keys: tuple[str, ...]


def _render_mapping(
    values: dict[str, Any],
    overrides: dict[str, Any] | None = None,
) -> str:
    lines = [
        "# Imago configuration. Profile intent is resolved by the installed code.",
    ]
    for key, value in values.items():
        lines.append(f"{key} = {_toml_value(value)}")
    if overrides:
        lines.extend(("", "[pipeline-overrides]"))
        for key, value in overrides.items():
            lines.append(f"{key} = {_toml_value(value)}")
    return "\n".join(lines) + "\n"


def _backup_config(file: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup = file.with_name(f"{file.name}.bak.{stamp}")
    shutil.copy2(file, backup)
    with backup.open("rb") as handle:
        os.fsync(handle.fileno())
    fsync_directory(file.parent)
    return backup


def prune_recipe_generation_settings(
    path: str | os.PathLike[str],
    valid: dict[str, str],
    default_recipe_id: str = "default",
) -> tuple[str, ...]:
    """Remove recipe-owned generation values from an operational TOML."""

    file = Path(path).expanduser()
    raw = _read(file)
    overrides = raw.pop("pipeline-overrides", {})
    if not isinstance(overrides, dict):
        raise ValueError("pipeline-overrides must be a table")
    removed = tuple(
        sorted(
            key
            for key in _RECIPE_OWNED_CONFIG_KEYS
            if key in raw or key in overrides
        )
    )
    added_reference = "default-recipe-id" not in raw
    if not removed and not added_reference:
        return ()
    for key in removed:
        raw.pop(key, None)
        overrides.pop(key, None)
    raw["default-recipe-id"] = default_recipe_id
    rendered = _render_mapping(raw, overrides or None)
    mode = file.stat().st_mode
    backup: Path | None = None

    def backup_current(_temporary: Path) -> None:
        nonlocal backup
        backup = _backup_config(file)

    atomic_write_text(
        file,
        rendered,
        mode=mode,
        validate=lambda temporary: load_config(str(temporary), valid),
        before_replace=backup_current,
    )
    return (
        *removed,
        *((f"default-recipe-id={default_recipe_id}",) if added_reference else ()),
    )


def apply_pipeline_profile(
    path: str,
    valid: dict[str, str],
    *,
    profile_name: str | None = None,
    revision: int | None = None,
    identity_reference: str | None = None,
    enable_identity_edit: bool = False,
    disable_identity_edit: bool = False,
    keep_overrides: bool = False,
) -> AppliedProfile:
    """Atomically apply profile intent while preserving operational values."""
    file = Path(path).expanduser()
    raw = _read(file)
    if enable_identity_edit and disable_identity_edit:
        raise SystemExit("cannot enable and disable Identity Edit together")
    if identity_reference is not None and disable_identity_edit:
        raise SystemExit(
            "identity-reference cannot be combined with disable-identity-edit"
        )

    profile_requested = profile_name is not None
    if profile_name is None:
        configured = load_config(str(file), valid)
        profile_name = configured["pipeline_profile"]
        existing_identity = configured["identity_edit"]
    else:
        required_metadata = {
            "config-schema",
            "pipeline-profile",
            "profile-revision",
            "identity-edit",
        }
        if not required_metadata.issubset(raw):
            load_config(str(file), valid)
        existing_identity = False

    enable_requested = identity_reference is not None or enable_identity_edit
    try:
        if enable_requested:
            validate_identity_edit_profile(profile_name, revision)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    if revision is None:
        revision = latest_revision(profile_name)
    if enable_requested:
        identity_edit = True
    elif disable_identity_edit:
        identity_edit = False
    elif profile_requested:
        identity_edit = False
    else:
        identity_edit = existing_identity
    if identity_edit and resolve_profile(
        profile_name,
        revision,
    )["run-tiled-redraw"]:
        raise SystemExit(
            f"pipeline profile {profile_name!r} does not support Identity Edit"
        )

    if identity_reference is not None:
        reference = Path(identity_reference).expanduser()
        if not reference.is_file():
            raise SystemExit(f"identity reference not found: {reference}")
        raw["edit-subject-image"] = str(reference)
    if identity_edit and not isinstance(raw.get("edit-subject-image"), str):
        raise SystemExit(
            f"pipeline profile {profile_name!r} requires edit-subject-image "
            "or --identity-reference"
        )

    removed = tuple(
        key
        for key in raw
        if key in PROFILE_MANAGED_KEYS
    )
    for key in removed:
        raw.pop(key, None)

    existing_overrides = raw.pop("pipeline-overrides", None)
    overrides = existing_overrides if keep_overrides else None
    if existing_overrides is not None and not isinstance(
        existing_overrides,
        dict,
    ):
        raise SystemExit(f"{file}: pipeline-overrides must be a table")

    for key in (
        "config-schema",
        "pipeline-profile",
        "profile-revision",
        "identity-edit",
    ):
        raw.pop(key, None)
    rendered_values = {
        "config-schema": CONFIG_SCHEMA,
        "pipeline-profile": profile_name,
        "profile-revision": revision,
        "identity-edit": identity_edit,
        **raw,
    }
    rendered = _render_mapping(rendered_values, overrides)

    file.parent.mkdir(parents=True, exist_ok=True)
    mode = file.stat().st_mode

    def backup_current(_temporary: Path) -> None:
        nonlocal backup
        backup = _backup_config(file)

    backup: Path | None = None
    atomic_write_text(
        file,
        rendered,
        mode=mode,
        validate=lambda temporary: load_config(str(temporary), valid),
        before_replace=backup_current,
    )
    assert backup is not None
    return AppliedProfile(
        path=file,
        backup=backup,
        profile=profile_name,
        revision=revision,
        identity_edit=identity_edit,
        removed_pipeline_keys=removed,
    )


def render_effective_config(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> str:
    """Render the effective argparse-backed configuration as TOML."""
    values: dict[str, Any] = {}
    seen: set[str] = set()
    for action in parser._actions:
        if action.dest in _TEMPLATE_SKIP or action.dest in _TEMPLATE_HIDE:
            continue
        if action.dest in seen or not hasattr(args, action.dest):
            continue
        seen.add(action.dest)
        value = getattr(args, action.dest)
        if value is None:
            continue
        if action.dest == "loras" and value is not None:
            value = [
                (
                    item
                    if isinstance(item, dict)
                    else {"name": item[0], "strength": item[1]}
                )
                for item in value
            ]
        values[_preferred_key(action)] = value
    return _render_mapping(values)
