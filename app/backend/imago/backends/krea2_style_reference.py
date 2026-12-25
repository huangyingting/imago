"""Ostris Krea 2 style-reference conditioning.

The reference-token protocol is derived from the Ostris Krea 2 edit
implementation pinned in ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor

from .base import model_grad_mode
from .krea2_edit import PreparedSources, prepared_target, project_edit_sources
from ..models.krea2_dit import SingleStreamDiT, image_position_ids

REFERENCE_MAX_PIXELS = 1024 * 1024
REFERENCE_SNAP = 16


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
    target_ids = image_position_ids(batch_size, 0, *target_grid, device)
    reference_ids = [
        image_position_ids(batch_size, index + 1, height, width, device)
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


@model_grad_mode()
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
    _, _, original_height, original_width = x.shape
    target, grid_height, grid_width = prepared_target(model, x, context, prepared, "style-reference")
    target_time = model.embed_time(timesteps, target.dtype)
    reference_time = model.embed_time(torch.zeros_like(timesteps), target.dtype)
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
    return model.unpatchify(output, grid_height, grid_width, original_height, original_width)
