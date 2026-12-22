"""Generic pipeline defaults, declared once.

``WorkflowConfig`` field defaults and the packaged profiles' base and
enhancement values both read this table, keyed by ``WorkflowConfig`` field
name. Defaults that belong to a model (checkpoints, sampling and refine
presets, LoRAs) come from the default bundle instead, and SeedVR2's from
``SeedVR2Config``.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any

from .visual_relay import (
    DEFAULT_GROUNDING_SYSTEM_PROMPT,
    DEFAULT_SOURCE_PREFIX,
    DEFAULT_TARGET_PREFIX,
)

_UPSCALE_MODEL = "4x-UltraSharpV2_Lite.pth"

#: DLSS 5's recommended "bright natural" response, keyed like a request's
#: ``enhancement.dlss5`` fields. The pipeline defaults use it, and the Studio
#: restores it on request.
DLSS5_BRIGHT_NATURAL: MappingProxyType[str, Any] = MappingProxyType({
    "intensity": 0.5,
    "style": 0,
    "tone": 1.5,
    "structure": 1.0,
    "skin": -1.0,
    "auto_mask": True,
    "seed": 0,
})

PIPELINE_DEFAULTS: MappingProxyType[str, Any] = MappingProxyType({
    # --- prompt ---
    "prompt_style": "off",
    "prompt_prefix": "",
    # --- upscale models and DLSS 5 ---
    "upscale_model_name": _UPSCALE_MODEL,
    "blend_upscale_model_name": _UPSCALE_MODEL,
    "blend_refiner_model_name": None,
    "model_upscale_name": _UPSCALE_MODEL,
    "model_upscale_resolution": 4096,
    "run_model_upscale": False,
    "run_dlss5": False,
    "dlss5_position": "final",
    **{f"dlss5_{name}": value for name, value in DLSS5_BRIGHT_NATURAL.items()},
    # --- visual relay ---
    "visual_relay_mode": "off",
    "visual_relay_source_prefix": DEFAULT_SOURCE_PREFIX,
    "visual_relay_target_prefix": DEFAULT_TARGET_PREFIX,
    "visual_relay_source_longest_side": 1024,
    "visual_relay_grounding_px": 1024,
    "visual_relay_grounding_system_prompt": DEFAULT_GROUNDING_SYSTEM_PROMPT,
    "visual_relay_depth_strength": 1.0,
    "visual_relay_clean_reference_boost": 0.5,
    # --- resolution ---
    "aspect_ratio": "1:1",
    "megapixels": 4.0,
    "multiple_of": 32,
    # --- base sampling ---
    "acceleration_mode": "standard",
    "workflow": "standard",
    # --- conditioning enhancers ---
    "seed_variance_strength": 0.0,
    "seed_variance_percent": 50.0,
    "seed_variance_distribution": "uniform",
    "seed_variance_granularity": "values",
    "seed_variance_mask_percent": 0.0,
    "seed_variance_mask_starts_at": "beginning",
    "prompt_adherence_strength": 0.0,
    "prompt_adherence_text_scale": 1.0,
    "negative_guidance_strength": 0.0,
    "negative_guidance_steps": 5,
    # --- grounded edit ---
    "edit_subject_boost": 1.0,
    "edit_scene_boost": 1.0,
    "edit_system_prompt": "",
    "edit_prompt_prefix": (
        "Use only the reference person's facial identity for the main female character"
    ),
    # --- tiled redraw ---
    "run_tiled_redraw": False,
    "tiled_redraw_traversal": "checkerboard",
    # --- color match ---
    "run_color_match": False,
    "color_match_method": "hm-mkl-hm",
    "color_match_strength": 0.22,
    # --- final blend ---
    "blend_factor": 0.4,
    "blend_mode": "normal",
    # --- runtime ---
    "fp8_backend": "auto",
    "int8_backend": "auto",
})
