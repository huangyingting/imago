"""Portable, versioned generation metadata for saved images."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from struct import error as StructError
from typing import TYPE_CHECKING, Any, Mapping, Protocol, Sequence, runtime_checkable

import torch
from PIL import Image

from . import __version__, enhancers, restoration, visual_relay
from .anatomy_review import AnatomyVerdict
from .backends import krea2_contract
from .prompting import EXPANSION_SOURCE, EXPANSION_SYSTEM_PROMPT

if TYPE_CHECKING:
    from .planning import ExecutionPlan
    from .workflow import WorkflowConfig

SCHEMA = "imago.generation"
SCHEMA_VERSION = 16
PNG_KEY = "imago"


@runtime_checkable
class _BackendMetadata(Protocol):
    def generation_metadata(
        self, cfg: WorkflowConfig, plan: ExecutionPlan | None = None,
    ) -> dict[str, Any]: ...


def _model_id(name: str) -> str:
    """Keep relative model identifiers but do not expose machine-local absolute paths."""
    expanded = Path(name).expanduser()
    return expanded.name if expanded.is_absolute() else name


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
    execution_plan: ExecutionPlan | None = None,
    edit_reference_ids: Mapping[str, Mapping[str, str]] | None = None,
    edit_mask_id: Mapping[str, str] | None = None,
    rendered_prompt: str | None = None,
    anatomy_verdicts: Sequence[AnatomyVerdict] = (),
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
        "models": _model_metadata(cfg),
        "base": _base_metadata(
            cfg,
            prompt,
            width,
            height,
            edit_reference_ids,
            edit_mask_id,
            anatomy_verdicts,
        ),
        "stages": _stage_metadata(cfg),
        **_edit_source_metadata(cfg, edit_reference_ids),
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
        prompt_metadata["expansion"] = {
            "theme": cfg.prompt_theme,
            "index": cfg.prompt_index,
            "seed": cfg.prompt_seed,
            "system_prompt": cfg.theme_system_prompt,
            "system_prompt_source": (
                EXPANSION_SOURCE
                if cfg.theme_system_prompt == EXPANSION_SYSTEM_PROMPT
                else None
            ),
        }
    return prompt_metadata


def _model_metadata(cfg: WorkflowConfig) -> dict[str, Any]:
    seedvr2 = cfg.seedvr2
    return {
        "diffusion": _model_id(cfg.dit_model_name),
        "text_encoder": _model_id(cfg.text_encoder_model_name),
        "vae": _model_id(cfg.vae_name),
        "decode_vae": _model_id(
            cfg.decode_vae_name or cfg.vae_name
        ),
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
    prompt: str,
    width: int,
    height: int,
    edit_reference_ids: Mapping[str, Mapping[str, str]] | None,
    edit_mask_id: Mapping[str, str] | None,
    anatomy_verdicts: Sequence[AnatomyVerdict],
) -> dict[str, Any]:
    """Base-render settings, including every conditioning layer."""
    return {
        "aspect_ratio": cfg.aspect_ratio,
        "megapixels": cfg.megapixels,
        "multiple_of": cfg.multiple_of,
        "width": width,
        "height": height,
        "batch_size": cfg.batch_size,
        "seed": cfg.seed,
        "steps": cfg.steps,
        "cfg": cfg.cfg,
        "sampler": cfg.sampler_name,
        "scheduler": cfg.scheduler,
        "vae_degrid": cfg.vae_degrid,
        "magic_prompt": cfg.magic_prompt,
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
        "anatomy_review": {
            "enabled": cfg.anatomy_review,
            "attempts": cfg.anatomy_review_attempts,
            "on_reject": cfg.anatomy_review_on_reject,
            "head_match": cfg.anatomy_review_head_match,
            "verdicts": [
                verdict.as_json() for verdict in anatomy_verdicts
            ],
        },
        "negative_guidance": {
            "enabled": bool(cfg.negative_guidance_strength),
            "strength": cfg.negative_guidance_strength,
            "steps": cfg.negative_guidance_steps,
            "effective_steps": (
                min(cfg.negative_guidance_steps, cfg.steps)
                if cfg.negative_guidance_strength
                else 0
            ),
        },
        "edit": _identity_edit_metadata(cfg, edit_reference_ids, edit_mask_id),
        "style_reference": _style_reference_metadata(cfg, edit_reference_ids),
        "visual_relay": _visual_relay_metadata(cfg, prompt),
        "structure_control": _structure_control_metadata(cfg),
    }


def _identity_edit_metadata(
    cfg: WorkflowConfig,
    edit_reference_ids: Mapping[str, Mapping[str, str]] | None,
    edit_mask_id: Mapping[str, str] | None,
) -> dict[str, Any]:
    edit_system_prompt = cfg.edit_system_prompt
    if cfg.edit_enabled and not edit_system_prompt.strip():
        from .models.text_encoder import IDENTITY_EDIT_SYSTEM_PROMPT

        edit_system_prompt = IDENTITY_EDIT_SYSTEM_PROMPT
    return {
        "enabled": cfg.edit_enabled,
        "references": (
            {
                "subject": (
                    dict(edit_reference_ids["subject"])
                    if edit_reference_ids is not None
                    else input_id(cfg.edit_subject_image)
                ),
                "scene": (
                    dict(edit_reference_ids["scene"])
                    if (
                        edit_reference_ids is not None
                        and "scene" in edit_reference_ids
                    )
                    else (
                        input_id(cfg.edit_scene_image)
                        if cfg.edit_scene_image is not None
                        else None
                    )
                ),
            }
            if cfg.edit_enabled
            else {"subject": None, "scene": None}
        ),
        "grounding_px": cfg.edit_grounding_px,
        "prompt_prefix": cfg.edit_prompt_prefix,
        "system_prompt": edit_system_prompt,
        "system_prompt_source": (
            "imago"
            if cfg.edit_enabled and not cfg.edit_system_prompt.strip()
            else None
        ),
        "subject_boost": cfg.edit_subject_boost,
        "scene_boost": cfg.edit_scene_boost,
        "subject_boost_mask": (
            (
                dict(edit_mask_id)
                if edit_mask_id is not None
                else input_id(cfg.edit_subject_boost_mask)
            )
            if cfg.edit_subject_boost_mask is not None
            else None
        ),
    }


def _style_reference_metadata(
    cfg: WorkflowConfig,
    edit_reference_ids: Mapping[str, Mapping[str, str]] | None,
) -> dict[str, Any]:
    return {
        "enabled": cfg.style_reference_enabled,
        "protocol": (
            "ostris-krea2-style-reference"
            if cfg.style_reference_enabled
            else None
        ),
        "adapter": (
            {
                "name": _model_id(krea2_contract.bundled_adapter("style_reference")),
                "strength": 1.0,
            }
            if cfg.style_reference_enabled
            else None
        ),
        "references": [
            (
                dict(
                    edit_reference_ids[
                        f"style-reference-{index}"
                    ]
                )
                if edit_reference_ids is not None
                else input_id(image)
            )
            for index, image in enumerate(
                cfg.style_reference_images,
                start=1,
            )
        ],
    }


def _visual_relay_metadata(cfg: WorkflowConfig, prompt: str) -> dict[str, Any]:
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
        "source_longest_side": cfg.visual_relay_source_longest_side,
        "grounding_px": cfg.visual_relay_grounding_px,
        "grounding_system_prompt": (
            cfg.visual_relay_grounding_system_prompt
        ),
        "control_model": _model_id(
            cfg.visual_relay_control_name
        ),
        "depth_model": _model_id(
            cfg.visual_relay_depth_model_name
        ),
        "depth_strength": cfg.visual_relay_depth_strength,
        "identity_edit": cfg.visual_relay_mode == "fidelity",
        "identity_adapter": (
            {
                "name": _model_id(cfg.edit_lora_name),
                "strength": 1.0,
            }
            if cfg.visual_relay_mode == "fidelity"
            else None
        ),
        "clean_latent": cfg.visual_relay_mode == "fidelity",
        "clean_reference_boost": (
            cfg.visual_relay_clean_reference_boost
            if cfg.visual_relay_mode == "fidelity"
            else 0.0
        ),
    }


def _structure_control_metadata(cfg: WorkflowConfig) -> dict[str, Any]:
    return {
        "enabled": cfg.structure_control_enabled,
        "type": cfg.structure_control_type,
        "mode": cfg.structure_control_mode,
        "strength": cfg.structure_control_strength,
        "input": (
            input_id(cfg.structure_control_image)
            if cfg.structure_control_enabled
            else None
        ),
        "control_model": _model_id(
            cfg.visual_relay_control_name
        ),
        "depth_model": _model_id(
            cfg.visual_relay_depth_model_name
        ),
        "grounding_px": cfg.visual_relay_grounding_px,
        "grounding_system_prompt": (
            cfg.visual_relay_grounding_system_prompt
        ),
        "identity_edit": (
            cfg.structure_control_enabled
            and cfg.structure_control_mode == "fidelity"
        ),
        "identity_adapter": (
            {
                "name": _model_id(cfg.edit_lora_name),
                "strength": 1.0,
            }
            if (
                cfg.structure_control_enabled
                and cfg.structure_control_mode == "fidelity"
            )
            else None
        ),
        "clean_latent": (
            cfg.structure_control_enabled
            and cfg.structure_control_mode == "fidelity"
        ),
        "clean_reference_boost": (
            cfg.visual_relay_clean_reference_boost
            if (
                cfg.structure_control_enabled
                and cfg.structure_control_mode == "fidelity"
            )
            else 0.0
        ),
        "clean_reference_longest_side": (
            cfg.visual_relay_source_longest_side
        ),
    }


def _stage_metadata(cfg: WorkflowConfig) -> dict[str, Any]:
    """Post-base stages in pipeline order."""
    seedvr2 = cfg.seedvr2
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
            "model": "dlss5nr.safetensors",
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
            "mask_blur": cfg.tiled_redraw_mask_blur,
            "tile_padding": cfg.tiled_redraw_tile_padding,
            "force_uniform_tiles": cfg.tiled_redraw_force_uniform_tiles,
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
            "degrid": seedvr2.degrid,
            "cond_noise_scale": seedvr2.cond_noise_scale,
            "dtype": seedvr2.dtype,
            "fp8_backend": seedvr2.fp8_backend,
            "keep_dit_resident": seedvr2.keep_dit_resident,
            "vae_tile": seedvr2.vae_tile,
            "vae_tile_overlap": seedvr2.vae_tile_overlap,
        },
        "blend": {
            "enabled": cfg.run_blend and cfg.run_seedvr2,
            "refiner_enabled": bool(
                cfg.run_blend
                and cfg.run_seedvr2
                and cfg.blend_refiner_model_name
            ),
            "factor": cfg.blend_factor,
            "mode": cfg.blend_mode,
        },
        "final_cleanup": {
            "enabled": cfg.run_final_cleanup,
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


def _edit_source_metadata(
    cfg: WorkflowConfig,
    edit_reference_ids: Mapping[str, Mapping[str, str]] | None,
) -> dict[str, Any]:
    """Source-image edit inputs; empty unless the job edits a source image."""
    if not cfg.edit_source_image:
        return {}
    return {"edit": {
        "mode": cfg.edit_mode, "strength": cfg.edit_strength,
        "source": dict(edit_reference_ids.get("source", {})) if edit_reference_ids else {},
        **(
            {
                "references": [
                    dict(edit_reference_ids[key])
                    for key in sorted(
                        (k for k in edit_reference_ids if k.startswith("reference-")),
                        key=lambda k: int(k.split("-", 1)[1]),
                    )
                ]
            }
            if edit_reference_ids and any(k.startswith("reference-") for k in edit_reference_ids)
            else {}
        ),
        **({"resolution": cfg.edit_resolution} if cfg.edit_resolution is not None else {}),
        **({"use_source_size": True} if cfg.edit_use_source_size else {}),
        "mask": dict(edit_reference_ids.get("mask", {})) if edit_reference_ids else {},
    }}


def _attach_backend_metadata(
    manifest: dict[str, Any],
    cfg: WorkflowConfig,
    execution_plan: ExecutionPlan | None,
) -> None:
    """Record the rendering backend, its model bundle, backend-specific model
    and base settings, and the resolved execution plan."""
    from .backends.registry import get_backend
    from .bundles import backend_for_model, bundle_id_for_model, declared_bundle, resolve_bundle

    backend_id = (
        execution_plan.render.foundation.backend_id
        if execution_plan is not None
        else backend_for_model(cfg.model_root, cfg.dit_model_name)
    )
    backend = get_backend(backend_id)
    manifest["backend"] = {
        "id": backend_id,
        "family": backend.descriptor.family,
        "version": backend.descriptor.version,
    }
    bundle = declared_bundle(bundle_id_for_model(cfg.dit_model_name))
    if bundle is None and backend.descriptor.local_finetune_assets == "template":
        bundle = resolve_bundle(cfg, _model_id(cfg.dit_model_name), backend_id)
    if bundle is not None:
        manifest["model_bundle"] = bundle.as_json()
    if isinstance(backend, _BackendMetadata):
        metadata = backend.generation_metadata(cfg, execution_plan)
        manifest["models"].update(metadata["models"])
        manifest["base"].update(metadata["base"])
    if execution_plan is not None:
        manifest["execution_plan"] = execution_plan.as_json()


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
    from .sampling import item_seed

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


def read_generation_manifest(path: str | os.PathLike) -> dict[str, Any] | None:
    """Read a imago manifest from PNG, JPEG, or WebP."""
    with Image.open(path) as image:
        return manifest_from_image(image)
