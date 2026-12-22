"""Depth Anything estimation for depth-conditioned rendering, as a shared
auxiliary component."""

from __future__ import annotations

import gc
import logging
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from . import image_ops, loaders
from .components import COMPONENTS, Component

logger = logging.getLogger(__name__)


DEPTH_MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "preprocessor_config.json",
)


def depth_model_path(model_root: str, name: str) -> Path:
    """Resolve the local Hugging Face directory used by Depth Anything."""
    path = Path(name).expanduser()
    if not path.is_absolute():
        path = Path(loaders.normalize_model_root(model_root)) / "depth_anything" / path
    return path


def validate_depth_model(model_root: str, name: str) -> Path:
    """Require the complete pinned local Depth Anything snapshot."""
    path = depth_model_path(model_root, name)
    if not path.is_dir():
        raise FileNotFoundError(f"Depth Anything model directory not found: {path}")
    for filename in DEPTH_MODEL_FILES:
        candidate = path / filename
        if not candidate.is_file():
            raise FileNotFoundError(
                f"Depth Anything model file not found: {candidate}"
            )
        if not os.access(candidate, os.R_OK):
            raise PermissionError(
                f"Depth Anything model file is not readable: {candidate}"
            )
    return path


DEPTH_OWNER = "aux:depth"


def release_depth_model() -> None:
    """Drop the optional depth estimator and release its CUDA allocation."""
    COMPONENTS.drop(DEPTH_OWNER)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _depth_estimator(model_path: Path, device: str):
    """The depth processor and model, one shared component."""

    def load():
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        processor = AutoImageProcessor.from_pretrained(
            model_path,
            local_files_only=True,
            use_fast=False,
        )
        dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
        model = AutoModelForDepthEstimation.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=dtype,
        ).to(device)
        model.eval().requires_grad_(False)
        return processor, model

    return COMPONENTS.get(Component(DEPTH_OWNER, "model", (model_path,), (), device), load)


@torch.no_grad()
def estimate_depth(
    image: Tensor,
    model_path: Path,
    device: str,
) -> Tensor:
    """Return normalized RGB depth in BHWC layout at the source resolution."""
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] != 3:
        raise ValueError("visual relay depth input must be one BHWC RGB image")
    processor, model = _depth_estimator(model_path, device)
    inputs = processor(
        images=image_ops.tensor_to_pil(image),
        return_tensors="pt",
    )
    pixel_values = inputs["pixel_values"].to(
        device=device,
        dtype=next(model.parameters()).dtype,
    )
    predicted = model(pixel_values=pixel_values).predicted_depth.unsqueeze(1)
    predicted = F.interpolate(
        predicted,
        size=(image.shape[1], image.shape[2]),
        mode="bicubic",
        align_corners=False,
    )
    minimum = predicted.amin(dim=(-2, -1), keepdim=True)
    maximum = predicted.amax(dim=(-2, -1), keepdim=True)
    normalized = (predicted - minimum) / (maximum - minimum).clamp_min(1e-6)
    return normalized.expand(-1, 3, -1, -1).movedim(1, -1).float()

