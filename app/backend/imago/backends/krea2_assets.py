"""Deployment assets Krea 2 needs for its reference modes and visual relay:
depth control, vision weights for grounding, and its bundled adapters."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import TYPE_CHECKING

from safetensors import safe_open

from .. import depth_estimation
from ..validation import _required_model
from .krea2_contract import bundled_asset

if TYPE_CHECKING:
    from ..workflow import WorkflowConfig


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
        bundled_asset("identity"),
        "Identity Edit adapter",
    )
    text_encoder = _required_model(
        cfg,
        "text_encoders",
        cfg.text_encoder_model_name,
        "text encoder",
    )
    _validate_edit_vision_weights(text_encoder)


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
        bundled_asset("depth_control"),
        "visual relay depth ControlNet-LoRA",
    )
    depth_estimation.validate_depth_model(
        cfg.model_root,
        bundled_asset("depth_estimator"),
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
            bundled_asset("identity"),
            "visual relay Identity Edit adapter",
        )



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
        bundled_asset("depth_control"),
        "structure depth ControlNet-LoRA",
    )
    depth_estimation.validate_depth_model(
        cfg.model_root,
        bundled_asset("depth_estimator"),
    )
    text_encoder = _required_model(
        cfg,
        "text_encoders",
        cfg.text_encoder_model_name,
        "text encoder",
    )
    _validate_edit_vision_weights(text_encoder)
    if cfg.reference_variant == "fidelity":
        _required_model(
            cfg,
            "loras",
            bundled_asset("identity"),
            "structure control Identity Edit adapter",
        )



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
        bundled_asset("style_reference"),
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
