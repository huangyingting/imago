"""Krea2 identity-edit conditioning and diffusion helpers.

Adapted from ComfyUI-Krea2Edit by lbouaraba at commit
86f886dac23013d88996e3a2e99093ba44d322fb. This standalone port replaces
ComfyUI model wrappers with explicit pipeline inputs and precomputes the
reference-token projections used by every denoising step.

Copyright 2026 lbouaraba
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from .models.dit import SingleStreamDiT, timestep_embedding

FIT_MODES = {"fit", "crop"}


@dataclass(frozen=True)
class ReferenceGeometry:
    """Pixel-space crop and resize shared by a reference and its boost mask."""

    source_height: int
    source_width: int
    crop_top: int
    crop_left: int
    crop_height: int
    crop_width: int
    resized_height: int
    resized_width: int
    native_fit: bool


@dataclass(frozen=True)
class PreparedSources:
    """Projected source tokens that can be shared by CFG layouts."""

    source_tokens: tuple[Tensor, ...]
    source_grids: tuple[tuple[int, int], ...]
    target_tokens: int
    target_grid: tuple[int, int]


def _image_ids(
    batch_size: int,
    frame: int,
    height: int,
    width: int,
    device: torch.device | str,
) -> Tensor:
    ids = torch.zeros(height, width, 3, device=device, dtype=torch.float32)
    ids[..., 0] = frame
    ids[..., 1] = torch.arange(height, device=device, dtype=torch.float32)[:, None]
    ids[..., 2] = torch.arange(width, device=device, dtype=torch.float32)[None, :]
    return ids.reshape(1, height * width, 3).expand(batch_size, -1, -1)


def _offset_image_ids(
    batch_size: int,
    frame: int,
    height: int,
    width: int,
    target_height: int,
    target_width: int,
    device: torch.device | str,
) -> Tensor:
    """Place a fit-inside reference at its exact centered target-grid offset."""
    # v1.2.4 uses half-token positions when an odd grid gap has no integer center.
    offset_h = max(0.0, (target_height - height) / 2)
    offset_w = max(0.0, (target_width - width) / 2)
    ids = torch.zeros(height, width, 3, device=device, dtype=torch.float32)
    ids[..., 0] = frame
    ids[..., 1] = (
        torch.arange(height, device=device, dtype=torch.float32) + offset_h
    )[:, None]
    ids[..., 2] = (
        torch.arange(width, device=device, dtype=torch.float32) + offset_w
    )[None, :]
    return ids.reshape(1, height * width, 3).expand(batch_size, -1, -1)


def fit_source_latent(source: Tensor, height: int, width: int) -> Tensor:
    """Legacy fallback: center-crop a source latent before resizing it."""
    source_height, source_width = source.shape[-2:]
    if (source_height, source_width) == (height, width):
        return source
    scale = max(height / source_height, width / source_width)
    crop_height = min(source_height, int(round(height / scale)))
    crop_width = min(source_width, int(round(width / scale)))
    y = (source_height - crop_height) // 2
    x = (source_width - crop_width) // 2
    source = source[..., y : y + crop_height, x : x + crop_width]
    return F.interpolate(source.float(), size=(height, width), mode="bilinear")


def _reference_geometry(
    image_height: int,
    image_width: int,
    pixel_height: int,
    pixel_width: int,
    fit_mode: str,
) -> ReferenceGeometry:
    if fit_mode not in FIT_MODES:
        raise ValueError(f"unsupported edit fit mode {fit_mode!r}")
    if min(image_height, image_width, pixel_height, pixel_width) <= 0:
        raise ValueError("reference and target dimensions must be positive")

    if fit_mode == "fit":
        scale = min(pixel_height / image_height, pixel_width / image_width)
        crop_tolerance = 0.08
        if (
            image_height * scale >= pixel_height * (1 - crop_tolerance)
            and image_width * scale >= pixel_width * (1 - crop_tolerance)
        ):
            fill_scale = max(
                pixel_height / image_height,
                pixel_width / image_width,
            )
            crop_height = min(
                image_height,
                int(round(pixel_height / fill_scale)),
            )
            crop_width = min(
                image_width,
                int(round(pixel_width / fill_scale)),
            )
            resized_height, resized_width = pixel_height, pixel_width
        else:
            resized_height = min(
                max(16, int(image_height * scale) // 16 * 16),
                max(16, pixel_height // 16 * 16),
            )
            resized_width = min(
                max(16, int(image_width * scale) // 16 * 16),
                max(16, pixel_width // 16 * 16),
            )
            crop_height = min(
                image_height,
                max(1, int(round(resized_height / scale))),
            )
            crop_width = min(
                image_width,
                max(1, int(round(resized_width / scale))),
            )
    else:
        scale = max(pixel_height / image_height, pixel_width / image_width)
        crop_height = min(image_height, int(round(pixel_height / scale)))
        crop_width = min(image_width, int(round(pixel_width / scale)))
        resized_height, resized_width = pixel_height, pixel_width

    return ReferenceGeometry(
        source_height=image_height,
        source_width=image_width,
        crop_top=(image_height - crop_height) // 2,
        crop_left=(image_width - crop_width) // 2,
        crop_height=crop_height,
        crop_width=crop_width,
        resized_height=resized_height,
        resized_width=resized_width,
        native_fit=fit_mode == "fit",
    )


def fit_reference_pixels(
    image: Tensor,
    latent_height: int,
    latent_width: int,
    fit_mode: str = "fit",
) -> tuple[Tensor, bool]:
    """Prepare BHWC source pixels with the geometry used to train edit v1.2."""
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] < 3:
        raise ValueError("each edit reference must be one BHWC RGB image")

    pixel_height, pixel_width = latent_height * 8, latent_width * 8
    samples = image[..., :3].movedim(-1, 1)
    image_height, image_width = samples.shape[-2:]
    geometry = _reference_geometry(
        image_height,
        image_width,
        pixel_height,
        pixel_width,
        fit_mode,
    )
    y, x = geometry.crop_top, geometry.crop_left
    samples = samples[
        ...,
        y : y + geometry.crop_height,
        x : x + geometry.crop_width,
    ]

    samples = F.interpolate(
        samples.float(),
        size=(geometry.resized_height, geometry.resized_width),
        mode="bicubic",
        antialias=True,
    )
    return samples.movedim(1, -1).clamp(0, 1), geometry.native_fit


def fit_reference_mask(
    mask: Tensor,
    reference: Tensor,
    latent_height: int,
    latent_width: int,
    fit_mode: str = "fit",
) -> Tensor:
    """Apply the reference's exact fit/crop geometry to a BHW boost mask."""
    if reference.ndim != 4 or reference.shape[0] != 1:
        raise ValueError("the masked edit reference must be one BHWC image")
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim != 3 or mask.shape[0] != 1:
        raise ValueError("edit reference mask must be one BHW grayscale image")

    image_height, image_width = reference.shape[1:3]
    geometry = _reference_geometry(
        image_height,
        image_width,
        latent_height * 8,
        latent_width * 8,
        fit_mode,
    )
    mask_height, mask_width = mask.shape[-2:]
    y0 = round(geometry.crop_top * mask_height / image_height)
    y1 = round(
        (geometry.crop_top + geometry.crop_height)
        * mask_height
        / image_height
    )
    x0 = round(geometry.crop_left * mask_width / image_width)
    x1 = round(
        (geometry.crop_left + geometry.crop_width)
        * mask_width
        / image_width
    )
    cropped = mask[..., y0:max(y0 + 1, y1), x0:max(x0 + 1, x1)]
    return F.interpolate(
        cropped.unsqueeze(1).float(),
        size=(geometry.resized_height, geometry.resized_width),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )[:, 0].clamp(0, 1)


def _reference_attention_bias(
    boosts: Sequence[float],
    boost_mask: Tensor | None,
    text_length: int,
    source_lengths: Sequence[int],
    target_length: int,
    source_grids: Sequence[tuple[int, int]],
    device: torch.device | str,
    dtype: torch.dtype,
) -> Tensor:
    offsets = [text_length]
    for source_length in source_lengths:
        offsets.append(offsets[-1] + source_length)
    target_start = offsets[-1]
    sequence_length = target_start + target_length
    bias = torch.zeros(
        1,
        1,
        sequence_length,
        sequence_length,
        device=device,
        dtype=dtype,
    )
    for index, boost in enumerate(boosts):
        if boost == 1.0:
            continue
        start = offsets[index]
        source_length = source_lengths[index]
        if (
            boost_mask is not None
            and index == len(source_lengths) - 1
        ):
            mask = boost_mask[:1]
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
            mask = F.interpolate(
                mask.unsqueeze(0).float(),
                size=source_grids[index],
                mode="area",
            )[0, 0]
            columns = start + torch.nonzero(
                mask.reshape(-1) > 0.5,
                as_tuple=True,
            )[0].to(device)
        else:
            columns = torch.arange(
                start,
                start + source_length,
                device=device,
            )
        bias[:, :, target_start:, columns] = math.log(max(boost, 1e-4))
    return bias


@dataclass(frozen=True)
class PreparedEdit:
    """Static edit inputs reused by every denoising step."""

    source_tokens: tuple[Tensor, ...]
    source_length: int
    target_tokens: int
    target_grid: tuple[int, int]
    frequencies: Tensor
    attention_bias: Tensor | None


@torch.no_grad()
def project_edit_sources(
    model: SingleStreamDiT,
    source_latents: Sequence[Tensor],
    target_latent: Tensor,
    *,
    native_fit: bool,
) -> PreparedSources:
    """Project clean source latents once for positive and negative CFG layouts."""
    if not source_latents:
        raise ValueError("Krea2 Edit requires at least one source latent")
    batch_size = target_latent.shape[0]
    target_height, target_width = target_latent.shape[-2:]
    compute_dtype = model.first.weight.dtype
    _, grid_height, grid_width = model.process_img(
        target_latent,
        padding_mode="replicate",
    )
    target_tokens = grid_height * grid_width

    source_tokens: list[Tensor] = []
    source_grids: list[tuple[int, int]] = []
    for source_latent in source_latents:
        source = source_latent.to(
            target_latent.device,
            compute_dtype,
        )
        if source.shape[0] != batch_size:
            source = source[:1].expand(batch_size, *source.shape[1:])
        if not native_fit and source.shape[-2:] != (
            target_height,
            target_width,
        ):
            source = fit_source_latent(
                source,
                target_height,
                target_width,
            ).to(compute_dtype)
        patches, source_height, source_width = model.process_img(
            source,
            padding_mode="replicate",
        )
        source_tokens.append(model.first(patches))
        source_grids.append((source_height, source_width))

    return PreparedSources(
        source_tokens=tuple(source_tokens),
        source_grids=tuple(source_grids),
        target_tokens=target_tokens,
        target_grid=(grid_height, grid_width),
    )


@torch.no_grad()
def prepare_edit(
    model: SingleStreamDiT,
    source_latents: Sequence[Tensor],
    target_latent: Tensor,
    text_length: int,
    *,
    native_fit: bool,
    ref_boost: float = 1.0,
    ref_boost_a: float = 1.0,
    ref_boost_mask: Tensor | None = None,
    prepared_sources: PreparedSources | None = None,
) -> PreparedEdit:
    """Build an edit layout, optionally reusing projected source tokens."""
    sources = prepared_sources or project_edit_sources(
        model,
        source_latents,
        target_latent,
        native_fit=native_fit,
    )
    batch_size = target_latent.shape[0]
    grid_height, grid_width = sources.target_grid
    device = target_latent.device
    if native_fit:
        reference_ids = [
            _offset_image_ids(
                batch_size,
                index + 1,
                height,
                width,
                grid_height,
                grid_width,
                device,
            )
            for index, (height, width) in enumerate(sources.source_grids)
        ]
    else:
        reference_ids = [
            _image_ids(
                batch_size,
                index + 1,
                height,
                width,
                device,
            )
            for index, (height, width) in enumerate(sources.source_grids)
        ]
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
        grid_height,
        grid_width,
        device,
    )
    frequencies = model.pe_embedder(
        torch.cat([text_ids, *reference_ids, target_ids], dim=1)
    )

    source_lengths = [tokens.shape[1] for tokens in sources.source_tokens]
    attention_bias = None
    if ref_boost != 1.0 or (
        len(sources.source_tokens) > 1 and ref_boost_a != 1.0
    ):
        boosts = (
            [ref_boost_a] * (len(sources.source_tokens) - 1)
            + [ref_boost]
        )
        attention_bias = _reference_attention_bias(
            boosts,
            ref_boost_mask,
            text_length,
            source_lengths,
            sources.target_tokens,
            sources.source_grids,
            device,
            model.first.weight.dtype,
        )

    return PreparedEdit(
        source_tokens=sources.source_tokens,
        source_length=sum(source_lengths),
        target_tokens=sources.target_tokens,
        target_grid=sources.target_grid,
        frequencies=frequencies,
        attention_bias=attention_bias,
    )


def edit_forward(
    model: SingleStreamDiT,
    x: Tensor,
    timesteps: Tensor,
    context: Tensor,
    prepared: PreparedEdit,
) -> Tensor:
    """Run Krea2 as ``[text | clean references | noisy target]``."""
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
        raise ValueError("sampled latent resolution changed after edit preparation")
    if context.shape[0] != batch_size:
        raise ValueError("prepared edit conditioning must match the latent batch")

    time = model.tmlp(
        timestep_embedding(
            timesteps,
            model.config.tdim,
        ).unsqueeze(1).to(target.dtype)
    )
    time_vector = model.tproj(time)
    combined = torch.cat(
        [context, *prepared.source_tokens, target],
        dim=1,
    )
    for block in model.blocks:
        combined = block(
            combined,
            time_vector,
            prepared.frequencies,
            prepared.attention_bias,
        )

    final = model.last(combined, time)
    text_length = context.shape[1]
    start = text_length + prepared.source_length
    output = final[:, start : start + prepared.target_tokens]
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
