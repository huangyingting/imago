"""Ostris Krea 2 style-reference conditioning.

The reference-token protocol is derived from the Ostris Krea 2 edit
implementation pinned in ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from .edit import PreparedSources, project_edit_sources
from .models.dit import SingleStreamDiT, timestep_embedding

VLM_MAX_PIXELS = 384 * 384
REFERENCE_MAX_PIXELS = 1024 * 1024
REFERENCE_SNAP = 16


def fit_area_pixels(
    image: Tensor,
    max_pixels: int,
    snap: int = 1,
) -> Tensor:
    """Downscale one BHWC RGB image to an area budget without stretching it."""
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] < 3:
        raise ValueError("each style reference must be one BHWC RGB image")
    if max_pixels < 1 or snap < 1:
        raise ValueError("reference pixel budget and snap must be positive")

    samples = image[..., :3].movedim(-1, 1)
    height, width = samples.shape[-2:]
    if width * height <= max_pixels:
        return image[..., :3]
    if min(width, height) < snap or max_pixels < snap * snap:
        snap = 1
    scale = min(1.0, math.sqrt(max_pixels / (width * height)))
    resized_width = max(round(width * scale / snap) * snap, snap)
    resized_height = max(round(height * scale / snap) * snap, snap)
    resized_width = min(resized_width, (width // snap) * snap)
    resized_height = min(resized_height, (height // snap) * snap)
    while resized_width * resized_height > max_pixels:
        if (
            resized_width > snap
            and resized_width / width >= resized_height / height
        ):
            resized_width -= snap
        elif resized_height > snap:
            resized_height -= snap
        else:
            resized_width -= snap
    if (resized_height, resized_width) == (height, width):
        return image[..., :3]
    return F.interpolate(
        samples.float(),
        size=(resized_height, resized_width),
        mode="area",
    ).movedim(1, -1).clamp(0, 1)


def _image_ids(
    batch_size: int,
    frame: int,
    height: int,
    width: int,
    device: torch.device | str,
) -> Tensor:
    ids = torch.zeros(height, width, 3, device=device, dtype=torch.float32)
    ids[..., 0] = frame
    ids[..., 1] = torch.arange(
        height,
        device=device,
        dtype=torch.float32,
    )[:, None]
    ids[..., 2] = torch.arange(
        width,
        device=device,
        dtype=torch.float32,
    )[None, :]
    return ids.reshape(1, height * width, 3).expand(batch_size, -1, -1)


def style_reference_positions(
    batch_size: int,
    text_length: int,
    target_grid: tuple[int, int],
    reference_grids: Sequence[tuple[int, int]],
    device: torch.device | str,
) -> Tensor:
    """Return ``[text | target | references]`` three-axis RoPE positions."""
    text_ids = torch.zeros(
        batch_size,
        text_length,
        3,
        device=device,
        dtype=torch.float32,
    )
    target_ids = _image_ids(
        batch_size,
        0,
        *target_grid,
        device,
    )
    reference_ids = [
        _image_ids(
            batch_size,
            index + 1,
            height,
            width,
            device,
        )
        for index, (height, width) in enumerate(reference_grids)
    ]
    return torch.cat([text_ids, target_ids, *reference_ids], dim=1)


@dataclass(frozen=True)
class PreparedStyleReference:
    """Static reference inputs reused by every denoising step."""

    source_tokens: tuple[Tensor, ...]
    source_length: int
    target_tokens: int
    target_grid: tuple[int, int]
    frequencies: Tensor


@torch.no_grad()
def prepare_style_reference(
    model: SingleStreamDiT,
    source_latents: Sequence[Tensor],
    target_latent: Tensor,
    text_length: int,
    *,
    prepared_sources: PreparedSources | None = None,
) -> PreparedStyleReference:
    """Build the token layout expected by Ostris edit-trained LoRAs."""
    if not 1 <= len(source_latents) <= 2:
        raise ValueError("style reference requires one or two source images")
    sources = prepared_sources or project_edit_sources(
        model,
        source_latents,
        target_latent,
    )
    positions = style_reference_positions(
        target_latent.shape[0],
        text_length,
        sources.target_grid,
        sources.source_grids,
        target_latent.device,
    )
    return PreparedStyleReference(
        source_tokens=sources.source_tokens,
        source_length=sum(tokens.shape[1] for tokens in sources.source_tokens),
        target_tokens=sources.target_tokens,
        target_grid=sources.target_grid,
        frequencies=model.pe_embedder(positions),
    )


def style_reference_forward(
    model: SingleStreamDiT,
    x: Tensor,
    timesteps: Tensor,
    context: Tensor,
    prepared: PreparedStyleReference,
) -> Tensor:
    """Run ``[text | noisy target | clean references]`` with references at t=0."""
    batch_size, _, original_height, original_width = x.shape
    patch = model.config.patch
    patches, grid_height, grid_width = model.process_img(
        x,
        padding_mode="replicate",
    )
    target = model.first(patches)
    if (
        target.shape[1] != prepared.target_tokens
        or (grid_height, grid_width) != prepared.target_grid
    ):
        raise ValueError(
            "sampled latent resolution changed after style-reference preparation"
        )
    if context.shape[0] != batch_size:
        raise ValueError(
            "style-reference conditioning must match the latent batch"
        )

    target_time = model.tmlp(
        timestep_embedding(
            timesteps,
            model.config.tdim,
        ).unsqueeze(1).to(target.dtype)
    )
    reference_time = model.tmlp(
        timestep_embedding(
            torch.zeros_like(timesteps),
            model.config.tdim,
        ).unsqueeze(1).to(target.dtype)
    )
    target_vector = model.tproj(target_time)
    reference_vector = model.tproj(reference_time)
    target_end = context.shape[1] + prepared.target_tokens
    vectors = torch.cat(
        [
            target_vector.expand(-1, target_end, -1),
            reference_vector.expand(-1, prepared.source_length, -1),
        ],
        dim=1,
    )

    combined = torch.cat(
        [context, target, *prepared.source_tokens],
        dim=1,
    )
    for block in model.blocks:
        combined = block(
            combined,
            vectors,
            prepared.frequencies,
        )

    output = model.last(
        combined[:, context.shape[1] : target_end],
        target_time,
    )
    output = rearrange(
        output,
        "b (h w) (c ph pw) -> b c (h ph) (w pw)",
        h=grid_height,
        w=grid_width,
        ph=patch,
        pw=patch,
        c=model.config.channels,
    )
    return output[:, :, :original_height, :original_width]
