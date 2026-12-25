"""Portable, versioned generation metadata for saved images."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from struct import error as StructError
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import torch
from PIL import Image

from . import __version__, dlss5, enhancers, restoration, visual_relay
from .bundles import bundle_id_for_model, declared_bundle, resolve_bundle
from .image_description import open_image
from .backends.registry import descriptor_for, expansion_prompt, get_backend
from .sampling import item_seed
from .backends.base import BACKEND_TOGGLES, MetadataBackend

if TYPE_CHECKING:
    from .planning import ExecutionPlan
    from .workflow_config import WorkflowConfig

SCHEMA = "imago.generation"
SCHEMA_VERSION = 20
PNG_KEY = "imago"


def _model_id(name: str) -> str:
    """Keep relative model identifiers but do not expose machine-local absolute paths."""
    expanded = Path(name).expanduser()
    return expanded.name if expanded.is_absolute() else name


def _portable(value: Any) -> Any:
    """``value`` with machine-local absolute paths, bare or after an ID
    prefix such as ``local:``, reduced to their file names."""
    if isinstance(value, dict):
        return {key: _portable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_portable(item) for item in value]
    if isinstance(value, str):
        prefix, separator, rest = value.partition(":")
        if separator and rest.startswith(("/", "~")):
            return f"{prefix}:{_model_id(rest)}"
        return _model_id(value) if value.startswith(("/", "~")) else value
    return value


def input_id(name: str, data: bytes | None = None) -> dict[str, str]:
    """Identify input bytes without embedding their machine-specific path."""
    path = Path(name).expanduser()
    digest = hashlib.sha256()
    if data is None:
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    else:
        digest.update(data)
    return {
        "name": path.name,
        "sha256": digest.hexdigest(),
    }


def build_generation_manifest(
    cfg: WorkflowConfig,
    prompt: str,
    width: int,
    height: int,
    *,
    execution_plan: ExecutionPlan,
    reference_ids: Mapping[str, Mapping[str, str]] | None = None,
    rendered_prompt: str | None = None,
) -> dict[str, Any]:
    """Capture all settings that affect generated pixels in a JSON-safe mapping."""
    manifest = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "draft": cfg.draft,
        **({"job_id": cfg.job_id} if cfg.job_id else {}),
        **({"promoted_from": cfg.promote_job_id} if cfg.promote_job_id else {}),
        "profile": {
            "config_schema": cfg.config_schema,
            "name": cfg.pipeline_profile,
            "revision": cfg.profile_revision,
            "enhancement_preset": cfg.enhancement_preset,
            "enhancement_revision": cfg.enhancement_revision,
        },
        "software": {
            "imago": __version__,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": cfg.device,
        },
        "prompt": _prompt_metadata(cfg, prompt, rendered_prompt),
        "models": _model_metadata(cfg, execution_plan),
        "base": _base_metadata(
            cfg,
            execution_plan,
            prompt,
            width,
            height,
            reference_ids,
        ),
        "stages": _stage_metadata(cfg),
        "output": {
            "format": cfg.extension,
            "quality": cfg.quality,
        },
    }
    _attach_backend_metadata(manifest, cfg, execution_plan)
    return manifest


def _prompt_metadata(
    cfg: WorkflowConfig,
    prompt: str,
    rendered_prompt: str | None,
) -> dict[str, Any]:
    prompt_metadata: dict[str, Any] = {
        "positive": prompt,
        "user": cfg.resolve_user_prompt(),
        "negative": cfg.negative_prompt,
    }
    if cfg.prompt_style != "off":
        prompt_metadata["style"] = cfg.prompt_style
    # Only the custom style renders the custom prefix.
    if cfg.prompt_style == "custom" and cfg.prompt_prefix:
        prompt_metadata["prefix"] = cfg.prompt_prefix
    if rendered_prompt is not None and rendered_prompt != prompt:
        prompt_metadata["rendered_positive"] = rendered_prompt
    if cfg.prompt_theme is not None:

        declared = expansion_prompt()
        prompt_metadata["expansion"] = {
            "theme": cfg.prompt_theme,
            "index": cfg.prompt_index,
            "seed": cfg.prompt_seed,
            "system_prompt": cfg.theme_system_prompt,
            "system_prompt_source": (
                declared.source or None
                if declared is not None and cfg.theme_system_prompt == declared.text
                else None
            ),
        }
    return prompt_metadata


def _model_metadata(cfg: WorkflowConfig, plan: ExecutionPlan) -> dict[str, Any]:
    """The models that render the image: the planned foundation (the
    selected model's own text encoder and VAEs) and the finish models."""
    seedvr2 = cfg.resolve_seedvr2()
    foundation = plan.render.foundation
    return {
        "diffusion": _model_id(foundation.model),
        "text_encoder": _model_id(foundation.text_encoder),
        "vae": _model_id(foundation.vae),
        "decode_vae": _model_id(foundation.decode_vae),
        "loras": [
            {
                "name": _model_id(name),
                "strength": strength,
                "triggers": list(triggers),
            }
            for name, strength, triggers in cfg.resolve_lora_entries()
        ],
        "tiled_redraw_upscaler": _model_id(cfg.upscale_model_name),
        "blend_upscaler": _model_id(cfg.blend_upscale_model_name),
        "blend_refiner": (
            _model_id(cfg.blend_refiner_model_name)
            if cfg.blend_refiner_model_name
            else None
        ),
        "seedvr2_dit": _model_id(seedvr2.dit_model),
        "seedvr2_vae": _model_id(seedvr2.vae_model),
    }


def _base_metadata(
    cfg: WorkflowConfig,
    plan: ExecutionPlan,
    prompt: str,
    width: int,
    height: int,
    reference_ids: Mapping[str, Mapping[str, str]] | None,
) -> dict[str, Any]:
    """Base-render settings, including every conditioning layer. Sampling is
    the plan's denoise program, which a fixed workflow sets."""
    denoise = plan.render.denoise
    honoured = descriptor_for(plan.render.foundation.backend_id).backend_params
    return {
        "aspect_ratio": cfg.aspect_ratio,
        "megapixels": cfg.megapixels,
        "multiple_of": cfg.multiple_of,
        "width": width,
        "height": height,
        "batch_size": cfg.batch_size,
        "seed": cfg.seed,
        "steps": denoise.steps,
        "cfg": denoise.cfg,
        "sampler": denoise.sampler,
        "scheduler": denoise.scheduler,
        # The backend toggles the rendering model honours.
        **{name: getattr(cfg, name) for name in BACKEND_TOGGLES if name in honoured},
        "dtype": str(cfg.dtype).removeprefix("torch."),
        "fp8_backend": cfg.fp8_backend,
        "int8_backend": cfg.int8_backend,
        "acceleration_mode": cfg.acceleration_mode,
        "seed_variance": {
            "enabled": bool(cfg.seed_variance_strength),
            "strength": cfg.seed_variance_strength,
            "randomize_percent": cfg.seed_variance_percent,
            "distribution": cfg.seed_variance_distribution,
            "granularity": cfg.seed_variance_granularity,
            "mask_percent": cfg.seed_variance_mask_percent,
            "mask_starts_at": cfg.seed_variance_mask_starts_at,
            "batch_seeds": (
                enhancers.seed_variance_seeds(cfg.seed, cfg.batch_size)
                if cfg.seed_variance_strength
                else []
            ),
        },
        "prompt_adherence": {
            "enabled": bool(
                cfg.prompt_adherence_strength
                or cfg.prompt_adherence_text_scale != 1.0
            ),
            "strength": cfg.prompt_adherence_strength,
            "text_scale": cfg.prompt_adherence_text_scale,
        },
        "negative_guidance": {
            "enabled": bool(cfg.negative_guidance_strength),
            "strength": cfg.negative_guidance_strength,
            "steps": cfg.negative_guidance_steps,
            "effective_steps": (
                min(cfg.negative_guidance_steps, denoise.steps)
                if cfg.negative_guidance_strength
                else 0
            ),
        },
        "references": _references_metadata(cfg, reference_ids),
        "visual_relay": _visual_relay_metadata(cfg, plan, prompt),
    }


def _references_metadata(
    cfg: WorkflowConfig,
    reference_ids: Mapping[str, Mapping[str, str]] | None,
) -> dict[str, Any] | None:
    """The reference mode and the provenance of each image by its role."""
    mode = cfg.reference_spec()
    if mode is None:
        return None
    images: dict[str, Any] = {}
    for role in mode.roles:
        for index, path in enumerate(cfg.reference_paths(role.role), start=1):
            label = role.role if role.max == 1 else f"{role.role}-{index}"
            loaded = (reference_ids or {}).get(label)
            images[label] = dict(loaded) if loaded is not None else input_id(path)
    return {
        "mode": mode.id,
        "task": mode.task,
        "label": mode.label,
        "images": images,
        **({"strength": cfg.reference_strength} if mode.strength is not None else {}),
        **({"variant": cfg.reference_variant} if mode.variants else {}),
        **({"resolution": cfg.reference_resolution} if cfg.reference_resolution is not None else {}),
        **({"use_source_size": True} if cfg.reference_source_size else {}),
    }


def _visual_relay_metadata(cfg: WorkflowConfig, plan: ExecutionPlan, prompt: str) -> dict[str, Any]:
    declared = descriptor_for(plan.render.foundation.backend_id).visual_relay_modes.get(cfg.visual_relay_mode)
    clean_latent = declared is not None and declared.clean_latent
    return {
        "enabled": cfg.visual_relay_mode != "off",
        "mode": cfg.visual_relay_mode,
        "source_preset": visual_relay.matching_preset_id(
            cfg.visual_relay_source_prefix,
            visual_relay.SOURCE_PRESETS,
        ),
        "source_prefix": cfg.visual_relay_source_prefix,
        "target_preset": visual_relay.matching_preset_id(
            cfg.visual_relay_target_prefix,
            visual_relay.TARGET_PRESETS,
        ),
        "target_prefix": cfg.visual_relay_target_prefix,
        "source_prompt": (
            f"{cfg.visual_relay_source_prefix.strip()} {prompt}".strip()
            if cfg.visual_relay_mode != "off"
            else None
        ),
        "target_prompt": (
            f"{cfg.visual_relay_target_prefix.strip()} {prompt}".strip()
            if cfg.visual_relay_mode != "off"
            else None
        ),
        "clean_latent": clean_latent,
    }


def _stage_metadata(cfg: WorkflowConfig) -> dict[str, Any]:
    """Post-base stages in pipeline order. SeedVR2 records the settings it
    runs with (``resolve_seedvr2``), whose dtype is the run's."""
    seedvr2 = cfg.resolve_seedvr2()
    return {
        "model_upscale": {
            "enabled": cfg.run_model_upscale,
            "model": _model_id(cfg.model_upscale_name),
            "resolution": cfg.model_upscale_resolution,
        },
        "dlss5": {
            "enabled": cfg.run_dlss5,
            "position": cfg.dlss5_position,
            "intensity": cfg.dlss5_intensity,
            "model": dlss5.MODEL_NAME,
            "seed": cfg.resolve_dlss5_seed() & 0xFFFFFFFF,
            "configured_seed": cfg.dlss5_seed,
            "seed_policy": "(resolved_dlss5_seed + batch_index) mod 2^32",
            "style": cfg.dlss5_style,
            "tone": cfg.dlss5_tone,
            "structure": cfg.dlss5_structure,
            "skin": cfg.dlss5_skin,
            "auto_mask": cfg.dlss5_auto_mask,
            "quantize_activations": False,
        },
        "tiled_redraw": {
            "enabled": cfg.run_tiled_redraw,
            **(
                {"model": cfg.tiled_redraw_model_name}
                if cfg.tiled_redraw_model_name
                else {}
            ),
            **(
                {
                    "loras": [
                        {"name": name, "strength": strength}
                        for name, strength in cfg.tiled_redraw_loras
                    ]
                }
                if cfg.tiled_redraw_loras
                else {}
            ),
            "seed": cfg.tiled_redraw_seed,
            "steps": cfg.tiled_redraw_steps,
            "cfg": cfg.tiled_redraw_cfg,
            "sampler": cfg.tiled_redraw_sampler_name,
            "scheduler": cfg.tiled_redraw_scheduler,
            "denoise": cfg.tiled_redraw_denoise,
            "upscale_by": cfg.tiled_redraw_upscale_by,
            "traversal": cfg.tiled_redraw_traversal,
        },
        "color_match": {
            "enabled": cfg.run_color_match,
            "method": cfg.color_match_method,
            "strength": cfg.color_match_strength,
        },
        "seedvr2": {
            "enabled": cfg.run_seedvr2,
            "variant": seedvr2.variant,
            "seed": seedvr2.seed,
            "resolution": seedvr2.resolution,
            "max_resolution": seedvr2.max_resolution,
            "sample_steps": seedvr2.sample_steps,
            "cfg_scale": seedvr2.cfg_scale,
            "cfg_rescale": seedvr2.cfg_rescale,
            "color_correction": seedvr2.color_correction,
            "cond_noise_scale": seedvr2.cond_noise_scale,
            "dtype": seedvr2.dtype,
            "fp8_backend": seedvr2.fp8_backend,
            "keep_dit_resident": seedvr2.keep_dit_resident,
            "vae_tile": seedvr2.vae_tile,
            "vae_tile_overlap": seedvr2.vae_tile_overlap,
        },
        "blend": {
            "enabled": cfg.run_blend and cfg.run_seedvr2 and cfg.blend_factor != 0,
            "refiner_enabled": bool(
                cfg.run_blend
                and cfg.run_seedvr2
                and cfg.blend_factor != 0
                and cfg.blend_refiner_model_name
            ),
            "factor": cfg.blend_factor,
            "mode": cfg.blend_mode,
        },
        "final_cleanup": {
            "enabled": cfg.run_final_cleanup and cfg.final_cleanup_strength != 0,
            "strength": cfg.final_cleanup_strength,
            "color_space": "cielab-d65",
            "filter": "edge-aware-bilateral",
        },
        "restoration": {
            "mode": cfg.restoration_mode,
            "strength": cfg.restoration_strength,
            "model": restoration.required_model_name(
                cfg.restoration_mode
            ),
        },
        "tonal_balance": {
            "enabled": cfg.run_tonal_balance,
            "black_percentile": cfg.tonal_balance_black_percentile,
            "white_percentile": cfg.tonal_balance_white_percentile,
            "neutral_strength": cfg.tonal_balance_neutral_strength,
            "color_space": "cielab-d65",
        },
    }


def _attach_backend_metadata(
    manifest: dict[str, Any],
    cfg: WorkflowConfig,
    execution_plan: ExecutionPlan,
) -> None:
    """Record the rendering backend, its model bundle, backend-specific model
    and base settings, and the resolved execution plan."""

    foundation = execution_plan.render.foundation
    backend_id = foundation.backend_id
    backend = get_backend(backend_id)
    manifest["backend"] = {
        "id": backend_id,
        "family": backend.descriptor.family,
        "version": backend.descriptor.version,
    }
    bundle = declared_bundle(bundle_id_for_model(foundation.model))
    if bundle is None and backend.descriptor.local_finetune_assets == "template":
        bundle = resolve_bundle(cfg, _model_id(foundation.model), backend_id)
    if bundle is not None:
        manifest["model_bundle"] = bundle.as_json()
    if isinstance(backend, MetadataBackend):
        metadata = backend.generation_metadata(cfg, execution_plan)
        manifest["models"].update(metadata["models"])
        manifest["base"].update(metadata["base"])
    manifest["execution_plan"] = _portable(execution_plan.as_json())


def manifest_for_image(
    manifest: Mapping[str, Any],
    *,
    stage: str,
    batch_index: int,
    width: int,
    height: int,
    image_format: str,
) -> dict[str, Any]:
    """Add file-specific details without mutating the shared run manifest.

    Batch item ``i`` was rendered from ``seed + i`` in every seeded sampling
    stage, so its manifest records those seeds and reproduces it alone.
    """

    manifest = dict(manifest)
    if batch_index:
        base = manifest.get("base")
        if isinstance(base, Mapping) and isinstance(base.get("seed"), int):
            manifest["base"] = {**base, "seed": item_seed(base["seed"], batch_index)}
        stages = manifest.get("stages")
        redraw = stages.get("tiled_redraw") if isinstance(stages, Mapping) else None
        if isinstance(redraw, Mapping) and isinstance(redraw.get("seed"), int):
            manifest["stages"] = {
                **stages,
                "tiled_redraw": {**redraw, "seed": item_seed(redraw["seed"], batch_index)},
            }
    return {
        **manifest,
        "image": {
            "stage": stage,
            "batch_index": batch_index,
            "width": width,
            "height": height,
            "format": image_format,
        },
    }


def encode_manifest(manifest: Mapping[str, Any]) -> str:
    return json.dumps(manifest, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def manifest_from_image(image: Image.Image) -> dict[str, Any] | None:
    """Read metadata already fetched by Pillow, without reopening the image."""
    if image.format == "PNG":
        raw = image.info.get(PNG_KEY)
    else:
        import piexif

        exif_bytes = image.info.get("exif")
        if not exif_bytes:
            return None
        try:
            exif = piexif.load(exif_bytes)
        except StructError as exc:
            raise ValueError(f"invalid {PNG_KEY} EXIF metadata: {exc}") from exc
        raw = exif.get("0th", {}).get(piexif.ImageIFD.ImageDescription)
        if isinstance(raw, bytes):
            raw = raw.rstrip(b"\0").decode("utf-8")
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError(f"invalid {PNG_KEY} metadata")
    manifest = json.loads(raw)
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema") != SCHEMA
        or manifest.get("schema_version") != SCHEMA_VERSION
    ):
        raise ValueError(f"unsupported {PNG_KEY} metadata")
    return manifest


def region_redraw_manifest(
    source_image_id: str | None,
    source_prompt: str,
    rounds: Sequence[Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """The manifest of an image saved from region redraws: its source, the
    source's prompt, and every redraw round applied to it, oldest first,
    each with the regions it redrew and what each ran with. ``prompt``
    holds the prompts that conditioned the redraws, not the source's."""
    prompts = {"positive": [], "negative": []}
    for round_regions in rounds:
        for region in round_regions:
            for key, field in (("positive", "prompt"), ("negative", "negative_prompt")):
                value = region.get(field)
                if isinstance(value, str) and value and value not in prompts[key]:
                    prompts[key].append(value)
    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "kind": "region_redraw",
        "source_image_id": source_image_id,
        "source_prompt": source_prompt,
        "prompt": {key: "\n".join(values) for key, values in prompts.items() if values},
        "rounds": [[dict(region) for region in round_regions] for round_regions in rounds],
    }


def read_generation_manifest(path: str | os.PathLike) -> dict[str, Any] | None:
    """Read a imago manifest from PNG, JPEG, or WebP. An image Pillow refuses
    to open raises OSError; invalid metadata raises ValueError."""
    with open_image(path) as image:
        return manifest_from_image(image)
