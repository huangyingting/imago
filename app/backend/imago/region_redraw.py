"""Crop-upscale-redraw-blend engine for targeted region detailing and editing.

Supports three redraw modes across all installed Imago model backends without
hardcoding model families:
- ``refine``: partial denoising via ``RefineRuntime.refine_frame`` (every backend).
- ``edit``: semantic instruction editing on the padded crop (any backend with an
  ``instruction`` reference mode).
- ``identity``: identity-locked face rescue on the padded crop (any backend with
  an ``identity`` or ``instruction`` reference mode, given a reference image).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
import hashlib
import logging
import math
import secrets
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
from torch import Tensor

from . import color_match as color_match_mod, image_ops
from .backends.base import RefineSettings, RenderInputs, RenderRequest
from .backends.registry import descriptor_for, get_backend, resolve_backend
from .backends.render_planning import guidance_plan
from .bundles import descriptor_for_model
from .limits import MAX_PROMPT_LENGTH, MAX_SEED
from .planning import resolve_execution_plan
from .image_description import decode_upload
from .region_detection import InvalidRegionRequest, clamp_bbox, decode_mask_data_url, mask_bbox
from .workflow import _INFERENCE_COORDINATOR, _cached_pipeline, redraw_settings, refine_runtime
from .workflow_config import WorkflowConfig

logger = logging.getLogger(__name__)

REDRAW_MODES = ("refine", "edit", "identity")
MAX_REDRAW_REGIONS = 12
MIN_GUIDE_SIZE = 384
MAX_GUIDE_SIZE = 1536
DEFAULT_GUIDE_SIZE = 768
DEFAULT_CONTEXT_SCALE = 2.0
DEFAULT_DILATE_PX = 8
DEFAULT_FEATHER_PX = 16
DEFAULT_COLOR_MATCH_METHOD = "mkl"
DEFAULT_COLOR_MATCH_STRENGTH = 0.65

DEFAULT_REGION_PROMPTS: dict[str, dict[str, str]] = {
    "refine": {
        "face": (
            "detailed natural human face, clear realistic eyes, natural skin texture, "
            "consistent lighting and photographic grain"
        ),
        "hand": (
            "natural human hand with five well-proportioned fingers, realistic skin texture, "
            "natural joints and nails, consistent lighting"
        ),
        "person": (
            "sharp natural photographic details, realistic textures, consistent lighting"
        ),
        "custom": (
            "clean realistic details, consistent lighting, textures, and photographic style"
        ),
    },
    "edit": {
        "face": (
            "Refine and restore natural facial details, clear realistic eyes, and authentic skin texture "
            "while preserving the person's identity, expression, pose, and lighting."
        ),
        "hand": (
            "Fix the hand anatomy so it has five natural well-proportioned fingers with realistic joints "
            "and nails while keeping the exact pose, wrist, clothing, and lighting."
        ),
        "person": (
            "Refine natural anatomical and clothing details cleanly while preserving the exact pose, "
            "composition, and lighting."
        ),
        "custom": (
            "Refine and cleanly repair the region while seamlessly matching the surrounding lighting, "
            "color palette, and photographic texture."
        ),
    },
    "identity": {
        "face": (
            "Keep the exact pose, framing, lighting, hair, clothing, and background while restoring "
            "the person's natural facial identity cleanly and realistically."
        ),
        "hand": (
            "Preserve the scene, pose, and lighting while matching the reference details naturally."
        ),
        "person": (
            "Keep the exact scene, pose, and lighting while matching the subject's identity faithfully."
        ),
        "custom": (
            "Keep the exact scene, pose, and lighting while faithfully transferring the reference identity."
        ),
    },
}


class InvalidRedrawRequest(InvalidRegionRequest):
    """Raised when a region redraw request is malformed or unsupported."""


@dataclass(frozen=True)
class CropGeometry:
    """Pixel crop inside the source image and aligned diffusion target dimensions."""

    x0: int
    y0: int
    x1: int
    y1: int
    target_w: int
    target_h: int

    @property
    def crop_w(self) -> int:
        return self.x1 - self.x0

    @property
    def crop_h(self) -> int:
        return self.y1 - self.y0

    def as_json(self) -> dict[str, int]:
        return {
            "x0": self.x0,
            "y0": self.y0,
            "x1": self.x1,
            "y1": self.y1,
            "target_w": self.target_w,
            "target_h": self.target_h,
        }


@dataclass(frozen=True)
class RegionRedrawSpec:
    """Settings for redrawing one masked region."""

    mask: np.ndarray  # HxW float32 in [0, 1]
    label: str = "custom"
    mode: str = "refine"
    model: str | None = None
    prompt: str = ""
    negative_prompt: str = ""
    reference_image: Tensor | None = None  # optional BHWC [0, 1] RGB tensor
    reference_key: str | None = None
    denoise: float | None = None
    steps: int | None = None
    cfg: float | None = None
    sampler: str | None = None
    scheduler: str | None = None
    seed: int | None = None
    context_scale: float = DEFAULT_CONTEXT_SCALE
    guide_size: int = DEFAULT_GUIDE_SIZE
    dilate_px: int = DEFAULT_DILATE_PX
    feather_px: int = DEFAULT_FEATHER_PX
    color_match: bool = True
    color_match_strength: float = DEFAULT_COLOR_MATCH_STRENGTH


@dataclass(frozen=True)
class AppliedRegionSummary:
    """What one region redraw ran with: enough to reproduce it."""

    index: int
    label: str
    mode: str
    model: str
    seed: int
    crop: CropGeometry
    mask_coverage: float
    elapsed_ms: float
    #: The prompt that conditioned the redraw, after defaults.
    prompt: str = ""
    #: The resolved sampling: steps, cfg, sampler, scheduler, negative
    #: prompt, and the refine denoise or the edit workflow and mode.
    sampling: tuple[tuple[str, Any], ...] = ()
    spec: RegionRedrawSpec | None = None

    def as_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "index": self.index,
            "label": self.label,
            "mode": self.mode,
            "model": self.model,
            "seed": self.seed,
            "crop": self.crop.as_json(),
            "mask_coverage": round(self.mask_coverage, 6),
            "elapsed_ms": round(self.elapsed_ms, 1),
            "prompt": self.prompt,
            **dict(self.sampling),
        }
        if self.spec is not None:
            payload.update({
                "guide_size": self.spec.guide_size,
                "context_scale": self.spec.context_scale,
                "dilate_px": self.spec.dilate_px,
                "feather_px": self.spec.feather_px,
                "color_match": {
                    "enabled": self.spec.color_match,
                    "method": DEFAULT_COLOR_MATCH_METHOD,
                    "strength": self.spec.color_match_strength,
                },
                "reference": self.spec.reference_key,
            })
        return payload


@dataclass(frozen=True)
class RegionRedrawResult:
    image: Tensor  # BHWC [0, 1] RGB
    width: int
    height: int
    regions_applied: tuple[AppliedRegionSummary, ...]
    total_ms: float

    def preview_png_data_url(self) -> str:
        return image_ops.png_data_url(image_ops.tensor_to_pil(self.image))


def _align_dimension(value: float, multiple: int, minimum: int, maximum: int) -> int:
    mult = max(1, int(multiple))
    min_aligned = max(mult, ((int(minimum) + mult - 1) // mult) * mult)
    max_aligned = max(min_aligned, (int(maximum) // mult) * mult)
    rounded = int(round(value / mult)) * mult
    return max(min_aligned, min(max_aligned, rounded))


def compute_crop_geometry(
    mask_hw: np.ndarray,
    image_w: int,
    image_h: int,
    *,
    context_scale: float = DEFAULT_CONTEXT_SCALE,
    dilate_px: int = DEFAULT_DILATE_PX,
    feather_px: int = DEFAULT_FEATHER_PX,
    guide_size: int = DEFAULT_GUIDE_SIZE,
    multiple: int = 16,
    min_dimension: int = 256,
    max_dimension: int = MAX_GUIDE_SIZE,
) -> CropGeometry:
    """Compute an aspect-preserving padded crop and aligned model resolution."""
    if mask_hw.ndim != 2 or mask_hw.shape != (image_h, image_w):
        raise InvalidRedrawRequest(
            f"mask shape {mask_hw.shape} does not match image dimensions ({image_h}, {image_w})"
        )
    bounds = mask_bbox(mask_hw, threshold=0.05)
    if bounds is None:
        raise InvalidRedrawRequest("redraw mask is empty; paint or select a region first")

    mx0, my0, mx1, my1 = bounds
    mw = max(1, mx1 - mx0)
    mh = max(1, my1 - my0)

    scale = max(1.1, min(4.0, float(context_scale)))
    min_pad = max(24, int(dilate_px) + int(feather_px) * 2)
    crop_w = max(int(round(mw * scale)), mw + min_pad * 2, min(image_w, 128))
    crop_h = max(int(round(mh * scale)), mh + min_pad * 2, min(image_h, 128))

    max_ratio = 1.6
    if crop_w > crop_h * max_ratio:
        crop_h = int(round(crop_w / max_ratio))
    elif crop_h > crop_w * max_ratio:
        crop_w = int(round(crop_h / max_ratio))

    crop_w = min(image_w, crop_w)
    crop_h = min(image_h, crop_h)

    cx = (mx0 + mx1) * 0.5
    cy = (my0 + my1) * 0.5
    x0 = int(round(cx - crop_w * 0.5))
    y0 = int(round(cy - crop_h * 0.5))
    x0 = max(0, min(image_w - crop_w, x0))
    y0 = max(0, min(image_h - crop_h, y0))
    x1 = x0 + crop_w
    y1 = y0 + crop_h

    guide = max(MIN_GUIDE_SIZE, min(MAX_GUIDE_SIZE, int(guide_size)))
    long_side = max(crop_w, crop_h)
    resize_ratio = guide / float(long_side)
    target_w = _align_dimension(
        crop_w * resize_ratio,
        multiple=multiple,
        minimum=min_dimension,
        maximum=max_dimension,
    )
    target_h = _align_dimension(
        crop_h * resize_ratio,
        multiple=multiple,
        minimum=min_dimension,
        maximum=max_dimension,
    )
    return CropGeometry(
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        target_w=target_w,
        target_h=target_h,
    )


def prepare_blend_mask(
    mask_crop_hw: np.ndarray,
    *,
    dilate_px: int = DEFAULT_DILATE_PX,
    feather_px: int = DEFAULT_FEATHER_PX,
    crop_touches_edges: tuple[bool, bool, bool, bool] = (False, False, False, False),
) -> np.ndarray:
    """Dilate and smoothly feather a cropped ``[0, 1]`` float32 mask.

    ``crop_touches_edges`` is ``(left, top, right, bottom)``. Interior edges
    that do not touch the full image boundary are ramped to 0 to guarantee
    zero rectangular crop-box seams.
    """
    h, w = mask_crop_hw.shape
    work = np.clip(mask_crop_hw.astype(np.float32), 0.0, 1.0)

    dilate = max(0, min(64, int(dilate_px)))
    feather = max(0, min(96, int(feather_px)))

    # Expand outward by dilate + half-feather so the original defect stays at
    # full weight 1.0 after Gaussian smoothing rather than fading to 0.5.
    expand_radius = dilate + (feather // 2)
    if expand_radius > 0:
        k = expand_radius * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        work = cv2.dilate(work, kernel)

    if feather > 0:
        sigma = max(1.0, feather / 2.2)
        ksize = int(math.ceil(sigma * 3.0)) * 2 + 1
        work = cv2.GaussianBlur(work, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)

    work = np.clip(work, 0.0, 1.0)

    # Smoothly fade out near interior crop edges so the paste box can never show a hard line.
    ramp = max(4, min(feather if feather > 0 else 8, min(h, w) // 4))
    touch_left, touch_top, touch_right, touch_bottom = crop_touches_edges
    if ramp > 0:
        fade = np.linspace(0.0, 1.0, ramp, dtype=np.float32)
        fade = 0.5 - 0.5 * np.cos(math.pi * fade)
        if not touch_left and w >= ramp:
            work[:, :ramp] *= fade[None, :]
        if not touch_right and w >= ramp:
            work[:, -ramp:] *= fade[::-1][None, :]
        if not touch_top and h >= ramp:
            work[:ramp, :] *= fade[:, None]
        if not touch_bottom and h >= ramp:
            work[-ramp:, :] *= fade[::-1, None]

    return np.clip(work, 0.0, 1.0)


def composite_redrawn_crop(
    base_bhwc: Tensor,
    redrawn_crop_bhwc: Tensor,
    mask_full_hw: np.ndarray,
    crop: CropGeometry,
    *,
    dilate_px: int = DEFAULT_DILATE_PX,
    feather_px: int = DEFAULT_FEATHER_PX,
    apply_color_match: bool = True,
    color_match_method: str = DEFAULT_COLOR_MATCH_METHOD,
    color_match_strength: float = DEFAULT_COLOR_MATCH_STRENGTH,
) -> Tensor:
    """Resize, color-match, and feather-composite a redrawn crop into ``base_bhwc``."""
    base = base_bhwc[:1, :, :, :3].detach().float().cpu()
    _, img_h, img_w, _ = base.shape
    orig_crop = base[:, crop.y0:crop.y1, crop.x0:crop.x1, :]

    patch = redrawn_crop_bhwc[:1, :, :, :3].detach().float().cpu()
    if patch.shape[1] != crop.crop_h or patch.shape[2] != crop.crop_w:
        patch = image_ops.resize_bhwc(patch, "lanczos", crop.crop_w, crop.crop_h)

    if apply_color_match and float(color_match_strength) > 0:
        strength = max(0.0, min(1.0, float(color_match_strength)))
        try:
            patch = color_match_mod.color_match(
                orig_crop,
                patch,
                method=color_match_method,
                strength=strength,
            )
        except Exception:
            logger.warning("region color match failed; falling back to unmatched patch", exc_info=True)

    mask_crop = mask_full_hw[crop.y0:crop.y1, crop.x0:crop.x1]
    touches = (crop.x0 == 0, crop.y0 == 0, crop.x1 >= img_w, crop.y1 >= img_h)
    alpha_hw = prepare_blend_mask(
        mask_crop,
        dilate_px=dilate_px,
        feather_px=feather_px,
        crop_touches_edges=touches,
    )
    alpha = torch.from_numpy(alpha_hw)[None, :, :, None]

    blended_crop = orig_crop * (1.0 - alpha) + patch * alpha
    result = base.clone()
    result[:, crop.y0:crop.y1, crop.x0:crop.x1, :] = blended_crop.clamp(0.0, 1.0)
    return result


#: The redraw modes a reference mode serves.
_REGION_REFERENCE_MODES = ("edit", "identity")


def _region_mode(descriptor: Any, mode: str) -> Any:
    """The reference mode ``descriptor`` redraws a region with in redraw
    ``mode``: the image being edited fills its first image role, and an
    identity redraw's reference photo its second. An edit takes a free-form
    edit of the source; an identity redraw prefers a mode that conditions on
    the subject directly over an instruction editor told which image carries
    the identity. ``None`` when it has none."""
    edits = [found for found in descriptor.reference_modes if found.task == "edit"]
    if mode == "edit":
        return next((found for found in edits if found.free_form), None)
    if mode == "identity":
        return next(
            (found for found in sorted(edits, key=lambda found: found.source_canvas)
             if len(found.image_roles) >= 2),
            None,
        )
    return None


def supported_modes_for_descriptor(descriptor: Any) -> list[str]:
    """Which redraw modes one backend descriptor supports."""
    modes = ["refine"] if "refine" in descriptor.tasks else []
    return modes + [mode for mode in _REGION_REFERENCE_MODES if _region_mode(descriptor, mode) is not None]


def redraw_capabilities(
    model_root: str,
    installed_models: Sequence[str],
    *,
    default_model: str | None = None,
) -> dict[str, Any]:
    """Describe available redraw models, supported modes, and recommended defaults."""
    models_info: list[dict[str, Any]] = []
    recommended: dict[str, str | None] = {mode: None for mode in REDRAW_MODES}

    for model_name in installed_models:
        descriptor = descriptor_for_model(model_root, model_name)
        if descriptor is None:
            # A checkpoint no backend renders is not a redraw model.
            continue
        modes = supported_modes_for_descriptor(descriptor)
        if not modes:
            continue
        refine_defaults = descriptor.refine_defaults
        models_info.append(
            {
                "model": model_name,
                "backend": descriptor.backend_id,
                "family_label": descriptor.family_label,
                "display_name": descriptor.display_name,
                "modes": modes,
                "default_steps": int(descriptor.default_steps),
                "refine_steps": int(refine_defaults.steps) if refine_defaults else int(descriptor.default_steps),
                "refine_denoise": float(refine_defaults.denoise) if refine_defaults else 0.38,
                "multiple": int(descriptor.resolution.multiple),
            }
        )

    # Pick sensible defaults per mode without hardcoding model families.
    if default_model and any(m["model"] == default_model and "refine" in m["modes"] for m in models_info):
        recommended["refine"] = default_model
    else:
        recommended["refine"] = next((m["model"] for m in models_info if "refine" in m["modes"]), None)

    # Prefer models that declare dedicated edit / identity reference modes.
    recommended["edit"] = next((m["model"] for m in models_info if "edit" in m["modes"]), None)
    # A mode conditioning on the subject directly beats an instruction editor.
    recommended["identity"] = next(
        (
            m["model"]
            for m in sorted(
                (m for m in models_info if "identity" in m["modes"]),
                key=lambda m: _region_mode(descriptor_for(m["backend"]), "identity").source_canvas,
            )
        ),
        None,
    )

    return {
        "modes": list(REDRAW_MODES),
        "models": models_info,
        "recommended": recommended,
        "defaults": {
            "guide_size": DEFAULT_GUIDE_SIZE,
            "context_scale": DEFAULT_CONTEXT_SCALE,
            "dilate_px": DEFAULT_DILATE_PX,
            "feather_px": DEFAULT_FEATHER_PX,
            "color_match": True,
            "color_match_strength": DEFAULT_COLOR_MATCH_STRENGTH,
        },
        "max_regions": MAX_REDRAW_REGIONS,
    }


def _resolve_region_prompt(
    spec: RegionRedrawSpec,
    *,
    source_prompt: str = "",
    descriptor: Any = None,
) -> str:
    label_key = spec.label if spec.label in ("face", "hand", "person") else "custom"
    user_prompt = spec.prompt.strip()

    region_mode = _region_mode(descriptor, "identity") if descriptor is not None else None
    if spec.mode == "identity" and region_mode is not None:
        if region_mode.source_canvas:
            # An instruction editor acting as identity rescue: cite image 1
            # (the cropped scene) and image 2 (the identity photo).
            img1 = region_mode.cite(1, "image 1")
            img2 = region_mode.cite(2, "image 2")
            base_instruction = (
                f"Keep {img1}'s exact pose, framing, lighting, hair, clothing, and background, "
                f"and restore the person's facial identity to accurately match the person in {img2}."
            )
            prompt = f"{base_instruction} {user_prompt}".strip() if user_prompt else base_instruction
        else:
            prompt = user_prompt or DEFAULT_REGION_PROMPTS["identity"][label_key]
    elif user_prompt:
        prompt = user_prompt
    elif spec.mode == "refine" and label_key == "custom" and source_prompt.strip():
        prompt = source_prompt.strip()
    else:
        prompt = DEFAULT_REGION_PROMPTS.get(spec.mode, DEFAULT_REGION_PROMPTS["refine"])[label_key]

    if len(prompt) > MAX_PROMPT_LENGTH:
        prompt = prompt[:MAX_PROMPT_LENGTH]
    return prompt


def _refine_sampling(descriptor: Any, spec: RegionRedrawSpec) -> dict[str, Any]:
    """The sampling a region refine runs with: the request over the model's
    refine preset, clamped to what the model accepts."""
    # A model offering region refine refines, so it declares its refine preset.
    refine_defaults = descriptor.refine_defaults
    steps = int(spec.steps if spec.steps is not None else refine_defaults.steps)
    steps = max(descriptor.composer.steps_min, min(descriptor.composer.steps_max, steps))
    default_denoise = 0.45 if spec.label == "hand" else float(refine_defaults.denoise)
    denoise = float(spec.denoise if spec.denoise is not None else default_denoise)
    denoise = max(0.05, min(1.0, denoise))
    # A region refine samples like the tiled redraw: with the refine preset.
    cfg_scale = float(spec.cfg) if spec.cfg is not None else float(refine_defaults.cfg)
    if "cfg" not in descriptor.guidance_modes:
        cfg_scale = 1.0
    return {
        "steps": steps,
        "cfg": cfg_scale,
        "sampler": spec.sampler or refine_defaults.sampler,
        "scheduler": spec.scheduler or refine_defaults.scheduler,
        "denoise": denoise,
        "negative_prompt": spec.negative_prompt.strip() or descriptor.default_negative_prompt,
    }


def _edit_sampling(descriptor: Any, spec: RegionRedrawSpec) -> dict[str, Any]:
    """The sampling a region edit or identity redraw runs with: the request
    over its reference mode's settings and the workflow preset."""
    ref_mode = _region_mode(descriptor, spec.mode)
    mode_settings = dict(ref_mode.settings)
    workflow = mode_settings.get("workflow", "standard")
    preset = descriptor.sampling_preset(workflow)
    steps = int(
        spec.steps
        if spec.steps is not None
        else mode_settings.get("steps", preset["steps"])
    )
    steps = max(
        descriptor.composer.steps_min,
        min(descriptor.composer.steps_max, steps),
    )
    default_cfg = float(preset["cfg"]) if preset.get("cfg") is not None else 1.0
    cfg_scale = float(spec.cfg) if spec.cfg is not None else default_cfg
    if "cfg" not in descriptor.guidance_modes or "edit" in descriptor.cfg_free_tasks:
        cfg_scale = 1.0
    return {
        "steps": steps,
        "cfg": cfg_scale,
        "sampler": spec.sampler or mode_settings.get("sampler_name") or preset["sampler"],
        "scheduler": spec.scheduler or mode_settings.get("scheduler") or preset["scheduler"],
        "negative_prompt": spec.negative_prompt.strip() or descriptor.default_negative_prompt,
        "workflow": workflow,
        "reference_mode": ref_mode.id,
    }


def _run_crop_refine(
    base_cfg: WorkflowConfig,
    descriptor: Any,
    model_name: str,
    crop_bhwc: Tensor,
    prompt: str,
    spec: RegionRedrawSpec,
    seed: int,
) -> Tensor:
    _, target_h, target_w, _ = crop_bhwc.shape
    sampling = _refine_sampling(descriptor, spec)
    steps = sampling["steps"]
    denoise = sampling["denoise"]
    sampler = sampling["sampler"]
    scheduler = sampling["scheduler"]
    cfg_scale = sampling["cfg"]
    neg_prompt = sampling["negative_prompt"]

    refine_cfg, runtime = refine_runtime(base_cfg, descriptor, model_name, {
        "width": target_w,
        "height": target_h,
        "steps": steps,
        "cfg": cfg_scale,
        "sampler_name": sampler,
        "scheduler": scheduler,
        "negative_prompt": neg_prompt,
    })

    guidance = guidance_plan(cfg_scale, cutoff=descriptor.cfg_cutoff)
    conditioning = runtime.encode_prompt(prompt)
    negative = runtime.encode_negative(neg_prompt) if guidance.uses_negative else None
    settings = RefineSettings(
        steps=steps,
        guidance=guidance,
        sampler=sampler,
        scheduler=scheduler,
        denoise=denoise,
        degrid=refine_cfg.vae_degrid,
    )
    return runtime.refine_frame(crop_bhwc, conditioning, negative, seed, settings)


def _run_crop_edit(
    base_cfg: WorkflowConfig,
    descriptor: Any,
    model_name: str,
    crop_bhwc: Tensor,
    prompt: str,
    spec: RegionRedrawSpec,
    seed: int,
) -> Tensor:
    _, target_h, target_w, _ = crop_bhwc.shape
    ref_mode = _region_mode(descriptor, spec.mode)
    if ref_mode is None:
        raise InvalidRedrawRequest(f"model {model_name!r} does not support {spec.mode} redraw")
    if spec.mode == "identity" and spec.reference_image is None:
        raise InvalidRedrawRequest("identity redraw mode requires a reference image")
    # Keys name the pixels: cached reference encodings must never serve
    # another crop of the same size.
    cfg_refs: tuple[tuple[str, str, str], ...] = ((ref_mode.roles[0].role, "<region-crop>", "crop"),)
    ref_tensors: tuple[Tensor, ...] = (crop_bhwc,)
    ref_keys: tuple[str, ...] = (image_ops.content_key(crop_bhwc),)
    if spec.reference_image is not None:
        cfg_refs += ((ref_mode.roles[1].role, "<region-ref>", "ref"),)
        ref_tensors += (spec.reference_image,)
        ref_keys += (spec.reference_key or image_ops.content_key(spec.reference_image),)

    # A mode that keeps the source canvas renders the crop at the canvas
    # its backend sizes for a source of the crop's size.
    width, height = (
        get_backend(descriptor.backend_id).edit_canvas_dimensions(target_w, target_h, None)
        if ref_mode.source_canvas
        else (target_w, target_h)
    )

    sampling = _edit_sampling(descriptor, spec)
    workflow = sampling["workflow"]
    steps = sampling["steps"]
    sampler = sampling["sampler"]
    scheduler = sampling["scheduler"]
    cfg_scale = sampling["cfg"]
    neg_prompt = sampling["negative_prompt"]

    edit_settings: dict[str, Any] = {
        **redraw_settings(descriptor, model_name),
        "workflow": workflow,
        "reference_mode": ref_mode.id,
        "references": cfg_refs,
        "reference_source_size": ref_mode.source_canvas,
        "reference_resolution": None,
        "width": width,
        "height": height,
        "batch_size": 1,
        "steps": steps,
        "cfg": cfg_scale,
        "sampler_name": sampler,
        "scheduler": scheduler,
        "seed": seed,
        "negative_prompt": neg_prompt,
    }

    edit_cfg = replace(base_cfg.without_references(), **edit_settings)
    effective_prompt = edit_cfg.apply_edit_prompt_prefix(prompt)
    plan = resolve_execution_plan(edit_cfg)
    backend = resolve_backend(plan)
    pipe = _cached_pipeline(
        edit_cfg, plan, reference_sizes=tuple((int(t.shape[2]), int(t.shape[1])) for t in ref_tensors),
    )
    session = backend.prepare_render(
        pipe,
        RenderRequest(
            plan=plan,
            prompt=effective_prompt,
            width=width,
            height=height,
            references=ref_tensors,
            reference_keys=ref_keys,
            inputs=RenderInputs.from_config(edit_cfg, plan.render.conditioning.protocol),
        ),
        stage=lambda _name: nullcontext(),
        say=lambda _msg: None,
    )
    latent = session.sample_latent(seed)
    return session.decode(latent)


def redraw_regions(
    config: WorkflowConfig,
    source_image: Image.Image,
    regions: Sequence[RegionRedrawSpec],
    *,
    source_prompt: str = "",
    installed_models: Sequence[str] = (),
    patch_runner: Callable[[WorkflowConfig, Any, str, Tensor, str, RegionRedrawSpec, int], Tensor] | None = None,
) -> RegionRedrawResult:
    """Apply one or more masked crop-and-stitch region redraws to ``source_image``."""
    if not regions:
        raise InvalidRedrawRequest("at least one region is required for redraw")
    if len(regions) > MAX_REDRAW_REGIONS:
        raise InvalidRedrawRequest(f"at most {MAX_REDRAW_REGIONS} regions may be redrawn at once")

    rgb = source_image.convert("RGB")
    img_w, img_h = rgb.size
    current = image_ops.pil_to_tensor(rgb)  # BHWC [0, 1] RGB
    caps = redraw_capabilities(
        config.model_root,
        installed_models or (config.dit_model_name,),
        default_model=config.dit_model_name,
    )
    total_t0 = time.perf_counter()
    applied: list[AppliedRegionSummary] = []

    with _INFERENCE_COORDINATOR.acquire(interactive=True):
        for idx, spec in enumerate(regions):
            t0 = time.perf_counter()
            mode = str(spec.mode).strip().lower()
            if mode not in REDRAW_MODES:
                raise InvalidRedrawRequest(
                    f"unsupported redraw mode {spec.mode!r}; choose from {', '.join(REDRAW_MODES)}"
                )
            model_name = (
                spec.model.strip()
                if spec.model and spec.model.strip()
                else (caps["recommended"].get(mode) or config.dit_model_name)
            )
            if not model_name:
                raise InvalidRedrawRequest(f"no installed model supports redraw mode {mode!r}")

            descriptor = descriptor_for_model(config.model_root, model_name)
            if descriptor is None:
                raise InvalidRedrawRequest(f"model {model_name!r} is not recognized by any installed backend")
            if mode not in supported_modes_for_descriptor(descriptor):
                raise InvalidRedrawRequest(
                    f"model {model_name!r} ({descriptor.display_name}) does not support {mode!r} redraw"
                )

            crop = compute_crop_geometry(
                spec.mask,
                img_w,
                img_h,
                context_scale=spec.context_scale,
                dilate_px=spec.dilate_px,
                feather_px=spec.feather_px,
                guide_size=spec.guide_size,
                multiple=descriptor.resolution.multiple,
                min_dimension=descriptor.resolution.min_dimension,
                max_dimension=min(MAX_GUIDE_SIZE, descriptor.resolution.max_dimension),
            )
            crop_bhwc = current[:, crop.y0:crop.y1, crop.x0:crop.x1, :]
            if crop_bhwc.shape[1] != crop.target_h or crop_bhwc.shape[2] != crop.target_w:
                crop_input = image_ops.resize_bhwc(crop_bhwc, "lanczos", crop.target_w, crop.target_h)
            else:
                crop_input = crop_bhwc

            seed = (
                int(spec.seed)
                if spec.seed is not None
                else secrets.randbelow(MAX_SEED + 1)
            )
            if not (0 <= seed <= MAX_SEED):
                raise InvalidRedrawRequest(f"seed must be between 0 and {MAX_SEED}")

            effective_prompt = _resolve_region_prompt(
                spec,
                source_prompt=source_prompt,
                descriptor=descriptor,
            )

            if patch_runner is not None:
                redrawn_patch = patch_runner(
                    config, descriptor, model_name, crop_input, effective_prompt, spec, seed
                )
            elif mode == "refine":
                redrawn_patch = _run_crop_refine(
                    config, descriptor, model_name, crop_input, effective_prompt, spec, seed
                )
            else:
                redrawn_patch = _run_crop_edit(
                    config, descriptor, model_name, crop_input, effective_prompt, spec, seed
                )

            current = composite_redrawn_crop(
                current,
                redrawn_patch,
                spec.mask,
                crop,
                dilate_px=spec.dilate_px,
                feather_px=spec.feather_px,
                apply_color_match=bool(spec.color_match),
                color_match_strength=spec.color_match_strength,
            )
            coverage = float((spec.mask > 0.05).sum()) / float(max(1, img_w * img_h))
            sampling = (
                _refine_sampling(descriptor, spec)
                if mode == "refine"
                else _edit_sampling(descriptor, replace(spec, mode=mode))
            )
            applied.append(
                AppliedRegionSummary(
                    index=idx,
                    label=spec.label,
                    mode=mode,
                    model=model_name,
                    seed=seed,
                    crop=crop,
                    mask_coverage=coverage,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    prompt=effective_prompt,
                    sampling=tuple(sampling.items()),
                    spec=spec,
                )
            )

    return RegionRedrawResult(
        image=current,
        width=img_w,
        height=img_h,
        regions_applied=tuple(applied),
        total_ms=(time.perf_counter() - total_t0) * 1000.0,
    )


def parse_region_redraw_payload(
    item: dict[str, Any],
    *,
    image_size: tuple[int, int],
    load_reference: Callable[[str | None, str | None], tuple[Tensor | None, str | None]] | None = None,
) -> RegionRedrawSpec:
    """Validate and parse one JSON region specification for ``/v1/regions/redraw``."""
    if not isinstance(item, dict):
        raise InvalidRedrawRequest("each region entry must be a JSON object")
    mask_png = item.get("mask_png")
    bbox_raw = item.get("bbox")
    if isinstance(mask_png, str) and mask_png.strip():
        mask_hw = decode_mask_data_url(mask_png, expected_size=image_size)
    elif isinstance(bbox_raw, list) and len(bbox_raw) == 4:
        img_w, img_h = image_size
        try:
            x0, y0, x1, y1 = clamp_bbox(bbox_raw, img_w, img_h)
        except InvalidRegionRequest as exc:
            raise InvalidRedrawRequest(f"bbox: {exc}") from exc
        mask_hw = np.zeros((img_h, img_w), dtype=np.float32)
        mask_hw[y0:y1, x0:x1] = 1.0
    else:
        raise InvalidRedrawRequest("each region requires a non-empty mask_png or bbox")

    label = str(item.get("label") or "custom").strip().lower()
    if label not in ("face", "hand", "person", "custom"):
        label = "custom"
    mode = str(item.get("mode") or "refine").strip().lower()
    if mode not in REDRAW_MODES:
        raise InvalidRedrawRequest(
            f"unsupported redraw mode {mode!r}; choose from {', '.join(REDRAW_MODES)}"
        )

    model = item.get("model")
    if model is not None and not isinstance(model, str):
        raise InvalidRedrawRequest("model must be a string")

    prompt = str(item.get("prompt") or "")
    negative_prompt = str(item.get("negative_prompt") or "")

    ref_id = item.get("reference_id")
    ref_image_id = item.get("reference_image_id")
    if load_reference is not None:
        ref_tensor, ref_key = load_reference(
            str(ref_id).strip() if isinstance(ref_id, str) and ref_id.strip() else None,
            str(ref_image_id).strip() if isinstance(ref_image_id, str) and ref_image_id.strip() else None,
        )
    else:
        ref_tensor, ref_key = None, None
    if mode == "identity" and ref_tensor is None:
        raise InvalidRedrawRequest("identity redraw mode requires a reference image")

    def _opt_float(key: str, lo: float, hi: float, default: float | None) -> float | None:
        raw = item.get(key)
        if raw is None or raw == "":
            return default
        try:
            val = float(raw)
        except (TypeError, ValueError) as exc:
            raise InvalidRedrawRequest(f"{key} must be a number") from exc
        if not math.isfinite(val) or not (lo <= val <= hi):
            raise InvalidRedrawRequest(f"{key} must be between {lo} and {hi}")
        return val

    color_match = item.get("color_match", True)
    if not isinstance(color_match, bool):
        raise InvalidRedrawRequest("color_match must be true or false")

    def _opt_int(key: str, lo: int, hi: int, default: int | None) -> int | None:
        raw = item.get(key)
        if raw is None or raw == "":
            return default
        if isinstance(raw, bool):
            raise InvalidRedrawRequest(f"{key} must be an integer")
        try:
            val = int(raw)
        except (TypeError, ValueError) as exc:
            raise InvalidRedrawRequest(f"{key} must be an integer") from exc
        if not (lo <= val <= hi):
            raise InvalidRedrawRequest(f"{key} must be between {lo} and {hi}")
        return val

    return RegionRedrawSpec(
        mask=mask_hw,
        label=label,
        mode=mode,
        model=model,
        prompt=prompt,
        negative_prompt=negative_prompt,
        reference_image=ref_tensor,
        reference_key=ref_key,
        denoise=_opt_float("denoise", 0.05, 1.0, None),
        steps=_opt_int("steps", 1, 50, None),
        cfg=_opt_float("cfg", 1.0, 20.0, None),
        sampler=str(item["sampler"]).strip() if isinstance(item.get("sampler"), str) and item["sampler"].strip() else None,
        scheduler=str(item["scheduler"]).strip() if isinstance(item.get("scheduler"), str) and item["scheduler"].strip() else None,
        seed=_opt_int("seed", 0, MAX_SEED, None),
        context_scale=_opt_float("context_scale", 1.1, 4.0, DEFAULT_CONTEXT_SCALE),
        guide_size=_opt_int("guide_size", MIN_GUIDE_SIZE, MAX_GUIDE_SIZE, DEFAULT_GUIDE_SIZE),
        dilate_px=_opt_int("dilate_px", 0, 64, DEFAULT_DILATE_PX),
        feather_px=_opt_int("feather_px", 0, 96, DEFAULT_FEATHER_PX),
        color_match=color_match,
        # An explicit 0 turns matching off; only a missing value takes the default.
        color_match_strength=_opt_float("color_match_strength", 0.0, 1.0, DEFAULT_COLOR_MATCH_STRENGTH),
    )


def decode_image_data_url(data_url: str, *, max_bytes: int = 32 * 1024 * 1024) -> tuple[Image.Image, str]:
    """Decode a PNG/JPEG/WebP data URL into an RGB PIL image plus a stable content digest."""
    raw = image_ops.data_url_bytes(data_url, "image_data_url", InvalidRedrawRequest)
    img = decode_upload(raw, None, error=InvalidRedrawRequest, max_bytes=max_bytes).convert("RGB")
    digest = hashlib.blake2b(raw, digest_size=16).hexdigest()
    return img, f"data:{digest}"
