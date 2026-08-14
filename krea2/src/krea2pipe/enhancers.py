"""Deterministic conditioning variance and Krea 2 text-fusion enhancement."""

from __future__ import annotations

# Seed variance adapts harukimix/KreaSeedVarianceEnhancer (MIT-0, 1515d23).
# Text fusion adapts capitan01R/ComfyUI-Krea2T-Enhancer (MIT, 6666ffb);
# see third_party/ComfyUI-Krea2T-Enhancer.LICENSE.

import math

import torch
from torch import Tensor, nn

MAX_SEED = (1 << 64) - 1
_SEED_VARIANCE_STREAMS_PER_ITEM = 2
_SEED_VARIANCE_NOISE_STREAM = 0
_SEED_VARIANCE_MASK_STREAM = 1
SEED_VARIANCE_DISTRIBUTIONS = frozenset({"uniform", "gaussian"})
SEED_VARIANCE_GRANULARITIES = frozenset({"values", "tokens"})
SEED_VARIANCE_MASK_POSITIONS = frozenset({"beginning", "end"})
KREA2_ENHANCER_PROFILE_12 = (
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    2.5,
    5.0,
    1.1,
    4.0,
    1.0,
)
KREA2_ENHANCER_CHUNK_PROFILE = (
    KREA2_ENHANCER_PROFILE_12 + KREA2_ENHANCER_PROFILE_12
)


def seed_variance_seeds(seed: int, batch_size: int) -> list[int]:
    """Return stable per-image conditioning seeds for a latent batch."""
    return [(seed + index) & MAX_SEED for index in range(batch_size)]


def _seed_variance_stream_seed(seed: int, index: int, stream: int) -> int:
    """Return a stable, non-overlapping seed slot for one item stream."""
    return (
        seed
        + index * _SEED_VARIANCE_STREAMS_PER_ITEM
        + stream
    ) & MAX_SEED


def apply_seed_variance(
    conditioning: Tensor,
    *,
    batch_size: int,
    seed: int,
    strength: float,
    randomize_percent: float = 50.0,
    distribution: str = "uniform",
    granularity: str = "values",
    mask_percent: float = 0.0,
    mask_starts_at: str = "beginning",
) -> Tensor:
    """Add independent, deterministic perturbations to each batch item's conditioning."""
    if strength == 0:
        return conditioning
    if conditioning.ndim != 3:
        raise ValueError("conditioning must have shape (batch, tokens, features)")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")
    if not 0 <= seed <= MAX_SEED:
        raise ValueError("seed must be an unsigned 64-bit integer")
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("strength must be a non-negative finite number")
    if not math.isfinite(randomize_percent) or not 0 < randomize_percent <= 100:
        raise ValueError("randomize_percent must be greater than 0 and at most 100")
    if distribution not in SEED_VARIANCE_DISTRIBUTIONS:
        raise ValueError(f"unsupported noise distribution {distribution!r}")
    if granularity not in SEED_VARIANCE_GRANULARITIES:
        raise ValueError(f"unsupported noise granularity {granularity!r}")
    if not math.isfinite(mask_percent) or not 0 <= mask_percent < 100:
        raise ValueError("mask_percent must be at least 0 and below 100")
    if mask_starts_at not in SEED_VARIANCE_MASK_POSITIONS:
        raise ValueError(f"unsupported mask position {mask_starts_at!r}")
    if conditioning.shape[0] not in (1, batch_size):
        raise ValueError(
            f"conditioning batch {conditioning.shape[0]} cannot drive latent batch "
            f"{batch_size}"
        )

    varied = (
        conditioning.expand(batch_size, -1, -1).clone()
        if conditioning.shape[0] == 1 and batch_size != 1
        else conditioning.clone()
    )
    non_padding = conditioning.abs().ge(1e-6).any(dim=-1).any(dim=0)
    real_indices = torch.nonzero(non_padding, as_tuple=False).flatten()
    if real_indices.numel() == 0:
        return varied

    real_token_count = int(real_indices[-1].item()) + 1
    measured_std = conditioning[:, :real_token_count].float().std()
    effective_strength = measured_std * strength
    density = randomize_percent / 100.0
    feature_count = conditioning.shape[-1]

    protected = torch.zeros(
        conditioning.shape[1],
        dtype=torch.bool,
        device=conditioning.device,
    )
    protected_count = int(real_token_count * mask_percent / 100.0)
    if protected_count:
        if mask_starts_at == "beginning":
            protected[:protected_count] = True
        else:
            protected[real_token_count - protected_count:real_token_count] = True
    eligible = non_padding & ~protected

    for index in range(batch_size):
        noise_generator = torch.Generator(device=conditioning.device)
        noise_generator.manual_seed(
            _seed_variance_stream_seed(
                seed,
                index,
                _SEED_VARIANCE_NOISE_STREAM,
            )
        )
        shape = varied[index:index + 1].shape
        if distribution == "gaussian":
            noise = torch.randn(
                shape,
                dtype=conditioning.dtype,
                device=conditioning.device,
                generator=noise_generator,
            ) * (effective_strength / math.sqrt(3.0))
        else:
            noise = (
                torch.rand(
                    shape,
                    dtype=conditioning.dtype,
                    device=conditioning.device,
                    generator=noise_generator,
                )
                * 2.0
                - 1.0
            ) * effective_strength

        mask_generator = torch.Generator(device=conditioning.device)
        mask_generator.manual_seed(
            _seed_variance_stream_seed(
                seed,
                index,
                _SEED_VARIANCE_MASK_STREAM,
            )
        )
        mask_shape = (
            (1, conditioning.shape[1], 1)
            if granularity == "tokens"
            else shape
        )
        noise_mask = torch.rand(
            mask_shape,
            dtype=torch.float32,
            device=conditioning.device,
            generator=mask_generator,
        ) < density
        if granularity == "tokens":
            noise_mask = noise_mask.expand(-1, -1, feature_count)
        noise_mask = noise_mask & eligible.view(1, -1, 1)
        varied[index:index + 1].add_(noise * noise_mask)

    return varied


def enhanced_text_context(
    txtfusion: nn.Module,
    txtmlp: nn.Module,
    context: Tensor,
    *,
    strength: float,
    text_scale: float,
    chunk_profile: tuple[float, ...] = KREA2_ENHANCER_CHUNK_PROFILE,
    global_multiplier: float = 15.0,
    relative_delta_cap: float = 0.75,
) -> Tensor:
    """Fuse text taps with an optional capped activation enhancement."""
    reference = txtfusion(context)
    if strength:
        chunk_count = len(chunk_profile)
        if context.shape[-2] * context.shape[-1] % chunk_count:
            raise ValueError(
                f"conditioning taps cannot be divided into {chunk_count} enhancer chunks"
            )
        chunk_dim = context.shape[-2] * context.shape[-1] // chunk_count
        gains = torch.tensor(
            chunk_profile,
            dtype=context.dtype,
            device=context.device,
        )
        gains = 1.0 + strength * (gains - 1.0)
        global_gain = 1.0 + strength * (global_multiplier - 1.0)
        scaled = (
            context.reshape(*context.shape[:2], chunk_count, chunk_dim)
            * gains.view(1, 1, chunk_count, 1)
            * global_gain
        ).reshape_as(context)
        candidate = txtfusion(scaled)

        reference_float = reference.float()
        delta = candidate.float() - reference_float
        reference_rms = reference_float.square().mean(dim=-1, keepdim=True).sqrt()
        delta_rms = delta.square().mean(dim=-1, keepdim=True).sqrt()
        relative_delta = delta_rms / reference_rms.clamp_min(1e-8)
        blend = (relative_delta_cap / relative_delta.clamp_min(1e-8)).clamp(max=1.0)
        reference = (reference_float + delta * blend).to(reference.dtype)

    return txtmlp(reference) * text_scale
