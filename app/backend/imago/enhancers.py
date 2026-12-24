"""Deterministic conditioning variance (seed variance)."""

from __future__ import annotations

# Third-party provenance and licenses are recorded in THIRD_PARTY_NOTICES.md.

import math
from typing import Any

import torch
from torch import Tensor

from .limits import MAX_SEED
from .sampling import item_seed

_SEED_VARIANCE_NOISE_STREAM = 0
_SEED_VARIANCE_MASK_STREAM = 1
#: XOR-ed into an item's seed for its mask stream, so no item's mask reuses
#: a neighbouring item's noise seed.
_SEED_VARIANCE_STREAM_DOMAINS = (0, 0x9E3779B97F4A7C15)
SEED_VARIANCE_DISTRIBUTIONS = frozenset({"uniform", "gaussian"})
SEED_VARIANCE_GRANULARITIES = frozenset({"values", "tokens"})
SEED_VARIANCE_MASK_POSITIONS = frozenset({"beginning", "end"})
def seed_variance_seeds(seed: int, batch_size: int) -> list[int]:
    """Return stable per-image conditioning seeds for a latent batch."""
    return [item_seed(seed, index) for index in range(batch_size)]


def _seed_variance_stream_seed(seed: int, index: int, stream: int) -> int:
    """The seed of one batch item's noise or mask stream: its own item seed's
    (:func:`sampling.item_seed`), so each image's variance equals the single
    render of its seed."""
    return item_seed(seed, index) ^ _SEED_VARIANCE_STREAM_DOMAINS[stream]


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


def vary_conditioning(conditioning: Any, inputs: Any) -> Any:
    """``conditioning`` with the request's seed variance, one entry per batch
    item: a ``(1, tokens, features)`` tensor becomes one row per item and a
    one-prompt list of ``(tokens, features)`` tensors one entry per item.
    Without seed variance it is returned unchanged."""
    if not inputs.seed_variance_strength:
        return conditioning

    def vary(value: Tensor) -> Tensor:
        return apply_seed_variance(
            value,
            batch_size=inputs.batch_size,
            seed=inputs.seed,
            strength=inputs.seed_variance_strength,
            randomize_percent=inputs.seed_variance_percent,
            distribution=inputs.seed_variance_distribution,
            granularity=inputs.seed_variance_granularity,
            mask_percent=inputs.seed_variance_mask_percent,
            mask_starts_at=inputs.seed_variance_mask_starts_at,
        )

    if isinstance(conditioning, Tensor):
        return vary(conditioning)
    if isinstance(conditioning, list) and len(conditioning) == 1:
        return list(vary(conditioning[0].unsqueeze(0)).unbind(0))
    raise ValueError("seed variance needs one prompt's conditioning")
