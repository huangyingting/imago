"""Conditioning variance and Krea 2 text-fusion enhancer tests."""

from __future__ import annotations

import torch

from imago import enhancers
from imago.models.krea2_dit import enhanced_text_context


def test_seed_variance_is_deterministic_and_independent_per_batch_item():
    conditioning = torch.linspace(-1, 1, 4 * 24).reshape(1, 4, 24)

    first = enhancers.apply_seed_variance(
        conditioning,
        batch_size=3,
        seed=123,
        strength=1.0,
    )
    second = enhancers.apply_seed_variance(
        conditioning,
        batch_size=3,
        seed=123,
        strength=1.0,
    )
    prefix = enhancers.apply_seed_variance(
        conditioning,
        batch_size=2,
        seed=123,
        strength=1.0,
    )

    assert torch.equal(first, second)
    assert torch.equal(first[:2], prefix)
    assert first.shape == (3, 4, 24)
    assert not torch.equal(first[0], first[1])
    assert not torch.equal(first[1], first[2])


def test_seed_variance_domain_separates_adjacent_noise_and_mask_streams(
    monkeypatch,
):
    conditioning = torch.linspace(-1, 1, 3 * 8).reshape(1, 3, 8)
    observed_seeds = []
    original_rand = torch.rand

    def recording_rand(*args, **kwargs):
        observed_seeds.append(kwargs["generator"].initial_seed())
        return original_rand(*args, **kwargs)

    monkeypatch.setattr(enhancers.torch, "rand", recording_rand)

    enhancers.apply_seed_variance(
        conditioning,
        batch_size=2,
        seed=123,
        strength=1.0,
    )

    # Each item's noise stream is its own item seed; its mask stream is a
    # separate domain no neighbouring item reuses.
    mask = enhancers._SEED_VARIANCE_STREAM_DOMAINS[1]
    assert observed_seeds == [123, 123 ^ mask, 124, 124 ^ mask]
    assert len(set(observed_seeds)) == 4


def test_a_seed_variance_batch_item_equals_the_single_render_of_its_seed():
    conditioning = torch.linspace(-1, 1, 4 * 24).reshape(1, 4, 24)
    batch = enhancers.apply_seed_variance(conditioning, batch_size=3, seed=500, strength=1.0)
    for index in range(3):
        alone = enhancers.apply_seed_variance(conditioning, batch_size=1, seed=500 + index, strength=1.0)
        assert torch.equal(batch[index:index + 1], alone)


def test_seed_variance_preserves_global_rng_padding_and_protected_tokens():
    real = torch.linspace(-1, 1, 4 * 12).reshape(1, 4, 12)
    conditioning = torch.cat((real, torch.zeros(1, 2, 12)), dim=1)
    torch.manual_seed(9)
    expected_rng = torch.rand(4)
    torch.manual_seed(9)

    varied = enhancers.apply_seed_variance(
        conditioning,
        batch_size=2,
        seed=(1 << 64) - 1,
        strength=1.0,
        randomize_percent=100,
        granularity="tokens",
        mask_percent=50,
        mask_starts_at="beginning",
    )

    assert torch.equal(torch.rand(4), expected_rng)
    assert torch.equal(varied[:, :2], conditioning.expand(2, -1, -1)[:, :2])
    assert torch.equal(varied[:, 4:], torch.zeros(2, 2, 12))
    assert not torch.equal(varied[0, 2:4], varied[1, 2:4])


def test_zero_seed_variance_is_an_exact_noop():
    conditioning = torch.randn(1, 3, 8)

    varied = enhancers.apply_seed_variance(
        conditioning,
        batch_size=4,
        seed=1,
        strength=0.0,
    )

    assert varied is conditioning


class _SumFusion(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, context):
        self.calls += 1
        return context.sum(dim=2)


def test_prompt_adherence_is_capped_and_text_scale_is_applied():
    fusion = _SumFusion()
    context = torch.linspace(0.1, 2.4, 24).reshape(1, 1, 12, 2)
    reference = context.sum(dim=2)

    enhanced = enhanced_text_context(
        fusion,
        torch.nn.Identity(),
        context,
        strength=1.0,
        text_scale=1.5,
    )

    unscaled = enhanced / 1.5
    delta_rms = (unscaled - reference).float().square().mean(dim=-1).sqrt()
    reference_rms = reference.float().square().mean(dim=-1).sqrt()
    assert fusion.calls == 2
    assert not torch.equal(unscaled, reference)
    assert torch.all(delta_rms / reference_rms <= 0.750001)


def test_disabled_prompt_adherence_runs_one_exact_fusion_pass():
    fusion = _SumFusion()
    context = torch.randn(2, 3, 12, 2)

    result = enhanced_text_context(
        fusion,
        torch.nn.Identity(),
        context,
        strength=0.0,
        text_scale=1.0,
    )

    assert fusion.calls == 1
    assert torch.equal(result, context.sum(dim=2))


def test_vary_conditioning_gives_every_model_one_entry_per_batch_item():
    from types import SimpleNamespace

    inputs = SimpleNamespace(
        seed_variance_strength=0.5, seed_variance_percent=50.0, seed_variance_distribution="uniform",
        seed_variance_granularity="values", seed_variance_mask_percent=0.0, seed_variance_mask_starts_at="beginning",
        batch_size=3, seed=7,
    )
    tensor = torch.randn(1, 4, 8)
    varied = enhancers.vary_conditioning(tensor, inputs)
    assert varied.shape == (3, 4, 8)
    listed = enhancers.vary_conditioning([tensor[0]], inputs)
    assert len(listed) == 3 and all(torch.equal(row, item) for row, item in zip(varied, listed))
    off = SimpleNamespace(**{**vars(inputs), "seed_variance_strength": 0.0})
    assert enhancers.vary_conditioning(tensor, off) is tensor


def test_every_model_declares_seed_variance():
    from imago.backends.registry import registered_descriptors

    assert all("seed_variance" in descriptor.features for descriptor in registered_descriptors())
