"""Configuration files, versioned pipeline profiles, and template generation.

A config file keeps operational settings at the top level and may contain one
``[pipeline-overrides]`` table for explicit deviations from its selected
versioned profile, e.g.::

    config-schema = 3
    pipeline-profile = "seedvr2-blend"
    profile-revision = 1
    sources = ["/data/prompts/**/*.txt", "!/data/prompts/archive/**"]
    state-dir = "/data/state"
    output-dir = "/data/renders"
    job-output-dir = "/data/job-renders"
    reconcile-interval = 300 # Safety scan every five minutes

    [pipeline-overrides]
    steps = 8

Schema 3 is mandatory. Applying a profile replaces versioned profile intent
while preserving operational values.
``krea2pipe --generate-config`` derives a complete template from the same
argument parser, keeping the template and runtime defaults in sync.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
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
    profile_uses_identity_edit,
    profile_with_identity_edit,
    resolve_profile,
)

__all__ = [
    "AppliedProfile",
    "AppliedGenerationDefaults",
    "apply_generation_defaults",
    "apply_pipeline_profile",
    "config_options",
    "load_config",
    "migrate_service_config",
    "render_config_template",
    "render_effective_config",
    "write_config_template",
]

_GENERATION_DEFAULT_KEYS = {
    "seed": "seed",
    "width": "width",
    "height": "height",
    "steps": "steps",
    "model": "dit-model",
    "negative_prompt": "negative-prompt",
    "negative_guidance_strength": "negative-guidance-strength",
    "negative_guidance_steps": "negative-guidance-steps",
    "cfg": "cfg",
    "sampler": "sampler",
    "scheduler": "scheduler",
    "anatomy_review": "anatomy-review",
    "loras": "loras",
}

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
_TEMPLATE_HIDE: set[str] = set()
_TEMPLATE_COMMENTED_DEFAULTS: set[str] = {"anatomy_review_instruction"}
_PLACEHOLDERS: dict[str, Any] = {
    "sources": [
        "/data/krea2/prompts/**/*.txt",
        "/data/krea2/special.prompts",
        "!/data/krea2/prompts/archive/**",
        "!/data/krea2/prompts/**/draft-?.txt",
    ],
    "theme": "A visual theme for Qwen to expand into varied prompts",
    "prompt_count": 0,
    "reconcile_interval": 300,
    "width": 1248,
    "height": 1248,
    "log_file": "/data/krea2/logs/krea2pipe.log",
    "edit_subject_image": "/data/krea2/subject.jpg",
    "edit_scene_image": "/data/krea2/scene.jpg",
    "edit_subject_boost_mask": "/data/krea2/subject-boost-mask.png",
}
_TEMPLATE_DEFAULTS: dict[str, Any] = {
    "config_schema": CONFIG_SCHEMA,
    "pipeline_profile": DEFAULT_PROFILE,
    "profile_revision": DEFAULT_PROFILE_REVISION,
}
_HELP_OVERRIDES = {
    "prompt_mode": "Select the active source or theme block; CLI --prompt ignores both",
    "sources": "SOURCE MODE: Git-style glob list where normal entries include and leading ! entries exclude; supports *, **, ?, and character classes; regex is not supported; concrete folders recursively include .txt, .text, .prompt, and .prompts files; concrete files are included regardless of extension; relative entries resolve from the process working directory",
    "reconcile_interval": "SOURCE MODE ONLY: filesystem events ingest new files immediately; this full metadata scan recovers missed events, and 0 consumes current files then exits",
    "theme": "THEME MODE: subject and requirements that resident Qwen expands into image prompts",
    "theme_system_prompt": "THEME MODE ONLY: editable Qwen expansion instructions; the generated value is Krea 2's official system prompt",
    "negative_prompt": "Global weighted negative concepts applied to every prompt; comma, semicolon, or newline separates concepts",
    "negative_guidance_strength": "Negative-conditioning guidance strength; 0 disables and 0.2 adds 20% of the direction away from negative conditioning",
    "negative_guidance_steps": "Number of initial sampling steps that evaluate negative conditioning; values above total steps cover the full schedule",
    "prompt_count": "THEME MODE ONLY: total expansion count; omitted or 0 continues until interrupted, while a positive value is resumable and finite",
    "batch_size": "Number of independent images generated together for each prompt; larger values increase VRAM usage",
    "model_root": "Absolute model-library root containing diffusion_models, text_encoders, vae, loras, upscale_models, and SEEDVR2",
    "loras": "LoRAs under model-root/loras, applied in listed order with independent strengths; use an empty array to disable all LoRAs",
    "edit_subject_image": "IDENTITY EDIT ONLY: subject image used for both clean VAE reference tokens and Qwen3-VL grounding; omitted disables edit mode",
    "edit_scene_image": "IDENTITY EDIT ONLY: optional scene image placed before the required subject reference",
    "edit_subject_boost_mask": "IDENTITY EDIT ONLY: optional grayscale mask limiting the subject-reference fidelity boost",
    "edit_prompt_prefix": "IDENTITY EDIT ONLY: text prepended once to identify the reference person as the main character; an empty string disables it",
    "state_dir": "Persistent operational state root containing the SQLite source queue, theme progress, and process lock; keep it separate from disposable image output; relative paths resolve from the working directory",
    "output_dir": "Source and theme image output root; it must not equal, contain, or be contained by job-output-dir; relative paths resolve from the working directory",
    "job_output_dir": "Submitted-job image output root; it must not overlap output-dir, request subdirectories are contained below it, and relative paths resolve from the working directory",
    "filename": "Filename template supporting %time, %date, %width, %height, and %counter; collisions are resolved safely",
    "subdir": "Subdirectory below output-dir; supports %hostname; an empty string writes directly to the output root",
    "quality": "JPEG/WebP quality from 1 to 100; PNG ignores this value",
    "save": "Write generated images to disk; source and theme modes require this for resumable completion state",
    "service_mode": "Run the loopback service API alongside persistent source or theme processing; CLI --prompt and --reset-status do not start it",
    "api_host": "Numeric loopback IP address for the HTTP API, normally 127.0.0.1; hostnames and non-loopback bindings are rejected",
    "api_port": "Unused TCP port from 1 to 65535 for the HTTP API",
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
        "Source mode stores its queue in state-dir/.krea2pipe-source-queue.sqlite3 using WAL synchronous=NORMAL.",
        "Use `krea2pipe --config FILE --reset-status` to clear completion state without deleting images.",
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
    "models": (
        "Model-root must be absolute; individual checkpoint values may be absolute or relative to their category folder.",
    ),
    "output": (
        "PNG, JPEG, and WebP include the versioned generation manifest and A1111-compatible parameters.",
        "Source/theme images use output-dir; submitted jobs use job-output-dir.",
        "The two output roots must be separate and neither may contain the other.",
        "Relative state and output paths resolve from the process working directory, not from the TOML file location.",
    ),
    "HTTP service": (
        "The API provides health, runtime status, durable job submission/status, image listing/download, thumbnails, embedded generation data, and deletion.",
        "Submitted jobs run FIFO before the next source/theme item and may override the documented generation parameters without interrupting an active render.",
        "No authentication or TLS is provided, so the server deliberately accepts only numeric loopback IP addresses.",
        "Source service mode requires a positive reconcile-interval so file watching remains active; a finite theme remains available for image management after reaching prompt-count.",
        "Thumbnail cache files live under state-dir/thumbnails and never pollute either output root.",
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
        "# Krea2pipe configuration",
        "#",
        "# Quick start:",
        "#   1. Select `prompt-mode = \"source\"` or `prompt-mode = \"theme\"`.",
        "#   2. Configure the matching source or theme block below.",
        "#   3. Keep `state-dir` persistent and set `output-dir` for images.",
        "#   4. Run: krea2pipe --config krea2pipe.toml",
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
        "#   - The supplied systemd unit uses WorkingDirectory=/data/krea2.",
        "#",
        "# Operational state:",
        "#   - Source queue: STATE_DIR/.krea2pipe-source-queue.sqlite3.",
        "#   - Submitted-job queue: STATE_DIR/.krea2pipe-submitted-job-queue.sqlite3.",
        "#   - Theme progress: STATE_DIR/.krea2pipe-theme-progress.json.",
        "#   - Process lock: STATE_DIR/.krea2pipe.lock.",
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
            "# Run `krea2pipe --config FILE --show-effective-config` to inspect the merge.",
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


def migrate_service_config(path: str | os.PathLike[str]) -> tuple[str, ...]:
    """Atomically add settings required by newer service deployments."""
    file = Path(path).expanduser()
    text = file.read_text(encoding="utf-8")
    config = tomllib.loads(text)
    changes: list[str] = []

    if config.get("config-schema") == 2:
        pattern = r"(?m)^(\s*config-schema\s*=\s*)2(\s*(?:#.*)?)$"
        text, count = re.subn(pattern, r"\g<1>3\g<2>", text, count=1)
        if count != 1:
            raise ValueError(f"cannot upgrade config-schema header in {file}")
        changes.append("upgraded config schema to 3")

    if "job-output-dir" not in config:
        output = re.search(r"(?m)^\s*output-dir\s*=\s*[^\n]+$", text)
        if output is not None:
            position = output.end()
            text = (
                text[:position]
                + '\njob-output-dir = "job-output"'
                + text[position:]
            )
        else:
            table = re.search(
                r"(?m)^\s*\[pipeline-overrides\]\s*(?:#.*)?$",
                text,
            )
            position = table.start() if table else len(text)
            prefix = text[:position]
            separator = "" if not prefix or prefix.endswith("\n") else "\n"
            text = (
                prefix
                + separator
                + 'job-output-dir = "job-output"\n'
                + text[position:]
            )
        changes.append("added job-output-dir")

    if not changes:
        return ()

    tomllib.loads(text)
    mode = file.stat().st_mode
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{file.stem}.",
        suffix=".config-migration.toml",
        dir=file.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, mode)
        temporary.replace(file)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return tuple(changes)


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
        profile_identity = profile_uses_identity_edit(profile_name, revision)
        if profile_identity and not configured_identity:
            raise SystemExit(
                f"{file}: identity-edit must be true for pipeline-profile "
                f"{profile_name!r}"
            )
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
            if profile_values["run-tiled-redraw"]:
                raise SystemExit(
                    f"{file}: pipeline-profile {profile_name!r} does not "
                    "support Identity Edit"
                )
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


@dataclass(frozen=True)
class AppliedGenerationDefaults:
    """Result of atomically replacing the UI-managed generation defaults."""

    path: Path
    backup: Path


def _render_mapping(
    values: dict[str, Any],
    overrides: dict[str, Any] | None = None,
) -> str:
    lines = [
        "# Krea2Pipe configuration. Profile intent is resolved by the installed code.",
    ]
    for key, value in values.items():
        lines.append(f"{key} = {_toml_value(value)}")
    if overrides:
        lines.extend(("", "[pipeline-overrides]"))
        for key, value in overrides.items():
            lines.append(f"{key} = {_toml_value(value)}")
    return "\n".join(lines) + "\n"


def apply_generation_defaults(
    path: str | os.PathLike[str],
    valid: dict[str, str],
    params: dict[str, Any],
    enhancement: dict[str, Any] | None = None,
    extension: str | None = None,
) -> AppliedGenerationDefaults:
    """Atomically replace the UI-managed generation defaults in one TOML.

    Named recipes are intentionally not stored here: unlike the service
    configuration they may contain prompts, and ``prompt`` is CLI-only by
    design. Only the recipe's validated generation parameters become durable
    defaults.
    """
    unknown = set(params) - _GENERATION_DEFAULT_KEYS.keys()
    if unknown:
        raise ValueError(
            f"unknown generation default: {sorted(unknown)[0]}"
        )
    file = Path(path).expanduser()
    raw = _read(file)
    overrides = raw.pop("pipeline-overrides", {})
    if not isinstance(overrides, dict):
        raise ValueError("pipeline-overrides must be a table")

    managed_keys = set(_GENERATION_DEFAULT_KEYS.values())
    for key in managed_keys:
        raw.pop(key, None)
        overrides.pop(key, None)
    for api_key, value in params.items():
        key = _GENERATION_DEFAULT_KEYS[api_key]
        target = overrides if key in PROFILE_MANAGED_KEYS else raw
        target[key] = value
    if extension is not None:
        if extension not in {"png", "jpg", "jpeg", "webp"}:
            raise ValueError("extension must be png, jpg, jpeg, or webp")
        overrides.pop("extension", None)
        raw["extension"] = extension
    if enhancement is not None:
        unknown_enhancement = set(enhancement) - PROFILE_MANAGED_KEYS
        if unknown_enhancement:
            raise ValueError(
                "unknown enhancement default: "
                f"{sorted(unknown_enhancement)[0]}"
            )
        for key, value in enhancement.items():
            overrides[key] = value

    rendered = _render_mapping(raw, overrides)
    file.parent.mkdir(parents=True, exist_ok=True)
    mode = file.stat().st_mode
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{file.stem}.",
        suffix=".defaults.tmp.toml",
        dir=file.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, mode)
        load_config(str(temporary), valid)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = file.with_name(f"{file.name}.bak.{stamp}")
        shutil.copy2(file, backup)
        os.replace(temporary, file)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return AppliedGenerationDefaults(path=file, backup=backup)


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
    configured = load_config(str(file), valid)
    raw = _read(file)
    if enable_identity_edit and disable_identity_edit:
        raise SystemExit("cannot enable and disable Identity Edit together")
    if identity_reference is not None and disable_identity_edit:
        raise SystemExit(
            "identity-reference cannot be combined with disable-identity-edit"
        )

    existing_profile = configured["pipeline_profile"]
    existing_identity = configured["identity_edit"]
    profile_requested = profile_name is not None
    if profile_name is None:
        profile_name = existing_profile

    enable_requested = identity_reference is not None or enable_identity_edit
    profile_before_identity = profile_name
    try:
        if enable_requested:
            profile_name = profile_with_identity_edit(profile_name, True)
        elif disable_identity_edit:
            profile_name = profile_with_identity_edit(profile_name, False)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    if profile_name != profile_before_identity:
        revision = None
    if revision is None:
        revision = latest_revision(profile_name)
    try:
        intrinsic_identity = profile_uses_identity_edit(profile_name, revision)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if enable_requested:
        identity_edit = True
    elif disable_identity_edit:
        identity_edit = False
    elif profile_requested:
        identity_edit = intrinsic_identity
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
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{file.stem}.",
        suffix=".tmp.toml",
        dir=file.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(rendered)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(temporary, mode)
        load_config(str(temporary), valid)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = file.with_name(f"{file.name}.bak.{stamp}")
        shutil.copy2(file, backup)
        temporary.replace(file)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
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
