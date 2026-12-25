"""Tests for the sampling / scheduler / LoRA maths (``imago.sampling``, ``lora``)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from imago import lora, sampling
from imago.backends.render_planning import GuidancePlan, guidance_plan
from imago.models.krea2_dit import Attention, Krea2Config, SingleStreamDiT


# --- flow model sampling -------------------------------------------------------------


def test_krea_attention_uses_native_grouped_query_attention(monkeypatch):
    calls = []
    original = F.scaled_dot_product_attention

    def record(query, key, value, **kwargs):
        calls.append((query.shape[1], key.shape[1], kwargs))
        return original(query, key, value, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", record)
    attention = Attention(dim=128, heads=4, kvheads=1)
    attention(torch.randn(2, 5, 128))

    assert calls == [(4, 1, {"attn_mask": None, "enable_gqa": True})]


def test_prepared_krea_inputs_match_direct_forward():
    model = SingleStreamDiT(Krea2Config(
        features=128,
        tdim=32,
        txtdim=128,
        heads=4,
        kvheads=1,
        multiplier=1,
        layers=1,
        patch=2,
        channels=16,
        txtlayers=2,
        txtheads=4,
        txtkvheads=1,
    )).eval()
    latent = torch.randn(2, 16, 4, 4)
    timesteps = torch.tensor([0.2, 0.7])
    raw_context = torch.randn(1, 3, 2 * 128)

    with torch.no_grad():
        direct = model(latent, timesteps, raw_context)
        context = model.prepare_context(raw_context, batch_size=2)
        freqs = model.prepare_frequencies(2, 4, 4, context.shape[1], "cpu")
        prepared = model(
            latent,
            timesteps,
            context,
            context_is_prepared=True,
            freqs=freqs,
        )

    assert torch.equal(direct, prepared)


def test_krea_process_img_defaults_to_replicate_padding_for_odd_latents():
    model = SingleStreamDiT(Krea2Config(
        features=64,
        tdim=32,
        txtdim=64,
        heads=4,
        kvheads=1,
        multiplier=1,
        layers=1,
        patch=2,
        channels=4,
        txtlayers=1,
        txtheads=4,
        txtkvheads=1,
    )).eval()
    # Odd spatial size (3x3) requires 1px padding on the right and bottom.
    # Replicate padding repeats the edge values (10.0) instead of wrapping
    # the opposite-edge values (99.0) as circular padding would.
    latent = torch.full((1, 4, 3, 3), 10.0)
    latent[:, :, 0, :] = 99.0
    latent[:, :, :, 0] = 99.0

    default_tokens, h_tok, w_tok = model.process_img(latent)
    replicate_tokens, _, _ = model.process_img(latent, padding_mode="replicate")
    circular_tokens, _, _ = model.process_img(latent, padding_mode="circular")

    assert (h_tok, w_tok) == (2, 2)
    assert torch.equal(default_tokens, replicate_tokens)
    assert not torch.equal(default_tokens, circular_tokens)


def test_model_sampling_flux_range():
    ms = sampling.FlowModelSampling(shift=1.15)
    assert float(ms.sigma_min) == pytest.approx(0.0, abs=1e-3)
    assert float(ms.sigma_max) == pytest.approx(1.0, abs=1e-6)
    assert ms.sigmas.shape == (10000,)
    assert torch.all(ms.sigmas[1:] >= ms.sigmas[:-1])  # monotonically increasing


def test_model_sampling_flux_percent_to_sigma():
    ms = sampling.FlowModelSampling(shift=1.15)
    assert ms.percent_to_sigma(0.0) == 1.0
    assert ms.percent_to_sigma(1.0) == 0.0
    assert ms.percent_to_sigma(1e-4) == pytest.approx(0.999968, abs=1e-6)


def test_flux_time_shift_matches_reference_formula():
    mu, sigma, t = 1.15, 1.0, 0.5
    expected = math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)
    assert sampling.flux_time_shift(mu, sigma, t) == pytest.approx(expected)


def test_const_noise_scaling_round_trip():
    ms = sampling.FlowModelSampling(shift=1.15)
    latent = torch.randn(1, 16, 8, 8)
    noise = torch.randn_like(latent)
    sigma = torch.tensor([0.3])
    noised = ms.noise_scaling(sigma, noise, latent)
    assert torch.allclose(noised, 0.3 * noise + 0.7 * latent, atol=1e-6)


def test_ancestral_sampler_uses_precomputed_zero_steps(monkeypatch):
    class NoBoolTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, value):
            return torch.Tensor._make_subclass(cls, torch.tensor(value), False)

        def __bool__(self):
            raise AssertionError("sampler synchronized a sigma tensor")

    sigmas = torch.stack([
        NoBoolTensor(1.0),
        NoBoolTensor(0.5),
        NoBoolTensor(0.0),
    ])
    output = sampling.sample_euler_ancestral_rf(
        lambda x, sigma: torch.zeros_like(x),
        torch.ones(1),
        sigmas,
        seed=1,
        disable=True,
        zero_steps=(False, True),
    )

    assert output.shape == (1,)


def test_calculate_denoised_is_a_flow_step():
    ms = sampling.FlowModelSampling(shift=1.15)
    x = torch.randn(1, 16, 4, 4)
    v = torch.randn_like(x)
    out = ms.calculate_denoised(torch.tensor([0.25]), v, x)
    assert torch.allclose(out, x - 0.25 * v, atol=1e-6)


# --- schedulers ---------------------------------------------------------------------

@pytest.mark.parametrize("scheduler", sorted(sampling.SCHEDULERS))
def test_scheduler_shapes_and_endpoints(scheduler):
    ms = sampling.FlowModelSampling(shift=1.15)
    sigmas = sampling.calculate_sigmas(ms, scheduler, 8)
    assert sigmas.shape == (9,)                       # steps + 1
    assert float(sigmas[0]) == pytest.approx(1.0, abs=1e-3)
    assert float(sigmas[-1]) == 0.0                   # sgm/simple both end at zero
    assert torch.all(sigmas[1:] <= sigmas[:-1])       # decreasing


def test_sgm_uniform_matches_reference_values():
    """Eight-step flow-model sigmas with shift 1.15."""
    sigmas = sampling.calculate_sigmas(
        sampling.FlowModelSampling(shift=1.15),
        "sgm_uniform",
        8,
    )
    # Golden values for shift=1.15 with sgm_uniform and eight steps.
    expected = torch.tensor([1.0000, 0.9567, 0.9046, 0.8404, 0.7596, 0.6548, 0.5132, 0.3114, 0.0])
    assert torch.allclose(sigmas, expected, atol=1e-3)


def test_beta_matches_reference_scheduler_values():
    sigmas = sampling.calculate_sigmas(
        sampling.FlowModelSampling(shift=1.15),
        "beta",
        8,
    )
    expected = torch.tensor(
        [1.0000, 0.9812, 0.9368, 0.8655, 0.7596, 0.6080, 0.4025, 0.1610, 0.0]
    )
    assert torch.allclose(sigmas, expected, atol=1e-3)


def test_denoise_shortens_the_schedule():
    ms = sampling.FlowModelSampling(shift=1.15)
    full = sampling.calculate_sigmas(ms, "simple", 2, denoise=1.0)
    partial = sampling.calculate_sigmas(ms, "simple", 2, denoise=0.1)
    assert partial.shape == (3,)
    assert float(partial[0]) < float(full[0])         # starts much closer to the image
    # denoise=0.1 with 2 steps equals the last 3 sigmas of a 20-step schedule.
    reference = sampling.calculate_sigmas(ms, "simple", 20)[-3:]
    assert torch.allclose(partial, reference, atol=1e-4)
    assert float(partial[0]) == pytest.approx(0.2598, abs=1e-3)


# --- noise ---------------------------------------------------------------------------

def test_seeded_noise_is_seed_deterministic():
    shape = (1, 16, 8, 8)
    a = sampling.seeded_noise(shape, 1099257494857840)
    b = sampling.seeded_noise(shape, 1099257494857840)
    c = sampling.seeded_noise(shape, 42)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)
    assert a.shape == shape


def test_seeded_noise_is_cpu_generated_and_batch_wise():
    """Noise is generated per batch item on the CPU."""
    single = sampling.seeded_noise((1, 16, 4, 4), 7)
    batch = sampling.seeded_noise((3, 16, 4, 4), 7)
    assert batch.device.type == "cpu"
    assert torch.equal(batch[:1], single)


def test_batch_noise_matches_each_items_own_seed():
    """Item i of a batch is the noise a single render with seed + i draws, so
    each batch image is reproducible alone; batch 1 keeps its historical noise."""
    seed = 1099257494857840
    batch = sampling.seeded_noise((4, 16, 4, 4), seed)
    for index in range(4):
        alone = sampling.seeded_noise((1, 16, 4, 4), seed + index)
        assert torch.equal(batch[index : index + 1], alone)
    legacy = torch.randn(
        (1, 16, 4, 4), dtype=torch.float32, generator=torch.manual_seed(seed)
    )
    assert torch.equal(sampling.seeded_noise((1, 16, 4, 4), seed), legacy)


def test_sample_items_runs_each_item_alone_inside_its_denoiser_context():
    """Every model samples through ``sample_items``: an item starts from its
    own seed's noise and init latent, and the denoiser's context (step state,
    adapter gates) stays open for exactly its run."""
    from contextlib import contextmanager

    events = []
    init = torch.arange(3.0).reshape(3, 1, 1, 1).expand(3, 1, 2, 2)

    @contextmanager
    def denoiser(index, latent):
        events.append(("enter", index, float(latent.mean())))
        yield lambda x, _sigma: torch.zeros_like(x)
        events.append(("exit", index))

    sigmas = torch.tensor([0.5, 0.0])
    out = sampling.sample_items(
        3, 7, (1, 1, 2, 2), device="cpu", sigmas=sigmas, sampler_name="euler",
        model_sampling=sampling.FlowModelSampling(shift=1.0), denoiser=denoiser, init_latent=init,
    )
    assert events == [e for index in range(3) for e in (("enter", index, float(index)), ("exit", index))]
    for index in range(3):
        alone = sampling.sample(
            lambda x, _sigma: torch.zeros_like(x), sampling.seeded_noise((1, 1, 2, 2), 7 + index),
            init[index : index + 1], sigmas, "euler", sampling.FlowModelSampling(shift=1.0), seed=7 + index,
        )
        assert torch.equal(out[index : index + 1], alone)


@pytest.mark.parametrize("brownian", [False, True])
def test_step_noise_matches_each_items_own_seed(brownian):
    x = torch.zeros(3, 4, 4, 4)

    def draws(latent, seed):
        if brownian:
            sampler = sampling._BrownianTreeNoiseSampler(
                latent, torch.tensor(0.1), torch.tensor(1.0), seed
            )
            return [sampler(torch.tensor(1.0), torch.tensor(0.5)) for _ in range(2)]
        sampler = sampling.default_noise_sampler(latent, seed=seed)
        return [sampler(None, None) for _ in range(2)]

    batch = draws(x, 11)
    for index in range(3):
        alone = draws(torch.zeros(1, 4, 4, 4), 11 + index)
        for step in range(2):
            torch.testing.assert_close(batch[step][index : index + 1], alone[step])


# --- samplers -------------------------------------------------------------------------

def test_euler_matches_an_analytic_denoiser():
    """With a constant-velocity model, euler integrates exactly."""
    velocity = torch.randn(1, 4, 2, 2)

    def model(x, sigma):
        return x - sigma.view(-1, 1, 1, 1) * velocity  # denoised = x - sigma * v

    sigmas = torch.tensor([1.0, 0.5, 0.0])
    x = torch.randn(1, 4, 2, 2)
    out = sampling.sample_euler(model, x.clone(), sigmas)
    assert torch.allclose(out, x - velocity, atol=1e-5)


def test_euler_ancestral_is_seed_deterministic():
    def model(x, sigma):
        return x * 0.5

    sigmas = torch.tensor([1.0, 0.6, 0.3, 0.0])
    x = torch.randn(1, 4, 4, 4)
    a = sampling.sample_euler_ancestral_rf(model, x.clone(), sigmas, seed=3)
    b = sampling.sample_euler_ancestral_rf(model, x.clone(), sigmas, seed=3)
    c = sampling.sample_euler_ancestral_rf(model, x.clone(), sigmas, seed=4)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_heunpp2_matches_an_analytic_denoiser():
    velocity = torch.randn(1, 4, 2, 2)

    def model(x, sigma):
        return x - sigma.view(-1, 1, 1, 1) * velocity

    sigmas = torch.tensor([1.0, 0.7, 0.4, 0.0])
    x = torch.randn(1, 4, 2, 2)
    out = sampling.sample_heunpp2(model, x.clone(), sigmas, disable=True)

    assert torch.allclose(out, x - velocity, atol=1e-5)


def test_heunpp2_uses_heunpp_heun_then_euler_stages():
    calls = []
    callbacks = []

    def model(x, sigma):
        calls.append(float(sigma[0]))
        return x * 0.5

    sampling.sample_heunpp2(
        model,
        torch.ones(1, 2),
        torch.tensor([1.0, 0.7, 0.4, 0.0]),
        disable=True,
        callback=lambda i, sigma, denoised: callbacks.append(i),
    )

    assert calls == pytest.approx([1.0, 0.7, 0.4, 0.7, 0.4, 0.4])
    assert callbacks == [0, 1, 2]


def test_er_sde_is_seed_deterministic_and_finite():
    def model(x, sigma):
        return x * 0.5

    sigmas = torch.tensor([1.0, 0.7, 0.4, 0.0])
    x = torch.randn(1, 4, 4, 4)
    kwargs = {"model_sampling": sampling.FlowModelSampling(shift=1.15)}
    a = sampling.sample_er_sde(
        model, x.clone(), sigmas, seed=3, disable=True, **kwargs
    )
    b = sampling.sample_er_sde(
        model, x.clone(), sigmas, seed=3, disable=True, **kwargs
    )
    c = sampling.sample_er_sde(
        model, x.clone(), sigmas, seed=4, disable=True, **kwargs
    )

    assert torch.isfinite(a).all()
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_er_sde_does_not_convert_sigma_to_host_scalar():
    class NoFloatTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, value):
            return torch.Tensor._make_subclass(
                cls, torch.tensor(value), False
            )

        def __float__(self):
            raise AssertionError("ER-SDE synchronized the first sigma")

    sigmas = torch.stack([
        NoFloatTensor(1.0),
        NoFloatTensor(0.5),
        NoFloatTensor(0.0),
    ])
    output = sampling.sample_er_sde(
        lambda x, sigma: x * 0.5,
        torch.ones(1),
        sigmas,
        seed=3,
        disable=True,
        model_sampling=sampling.FlowModelSampling(shift=1.15),
    )

    assert torch.isfinite(output).all()


def test_er_sde_rejects_invalid_stage():
    with pytest.raises(ValueError, match="max_stage"):
        sampling.sample_er_sde(
            lambda x, sigma: x,
            torch.ones(1),
            torch.tensor([1.0, 0.0]),
            model_sampling=sampling.FlowModelSampling(shift=1.15),
            max_stage=4,
        )


@pytest.mark.parametrize(
    "sampler_name",
    [
        "dpm_2_ancestral",
        "dpmpp_2s_ancestral",
        "dpmpp_sde_gpu",
        "exp_heun_2_x0",
        "heun",
        "res_multistep",
        "sa_solver_pece",
    ],
)
def test_native_finalist_samplers_are_finite_and_repeatable(sampler_name):
    sigmas = torch.tensor([1.0, 0.7, 0.4, 0.0])
    x = torch.randn(1, 4, 4, 4)
    kwargs = {"model_sampling": sampling.FlowModelSampling(shift=1.15)}

    first = sampling.SAMPLERS[sampler_name](
        lambda value, sigma: value * 0.5,
        x.clone(),
        sigmas,
        seed=13,
        disable=True,
        **kwargs,
    )
    second = sampling.SAMPLERS[sampler_name](
        lambda value, sigma: value * 0.5,
        x.clone(),
        sigmas,
        seed=13,
        disable=True,
        **kwargs,
    )

    assert torch.isfinite(first).all()
    assert torch.equal(first, second)


@pytest.mark.parametrize(
    "sampler_name",
    [
        "dpm_2_ancestral",
        "dpmpp_2s_ancestral",
        "dpmpp_sde_gpu",
        "sa_solver_pece",
    ],
)
def test_native_stochastic_finalists_use_the_seed(sampler_name):
    sigmas = torch.tensor([1.0, 0.7, 0.4, 0.0])
    x = torch.randn(1, 4, 4, 4)
    kwargs = {"model_sampling": sampling.FlowModelSampling(shift=1.15)}

    first = sampling.SAMPLERS[sampler_name](
        lambda value, sigma: value * 0.5,
        x.clone(),
        sigmas,
        seed=13,
        disable=True,
        **kwargs,
    )
    second = sampling.SAMPLERS[sampler_name](
        lambda value, sigma: value * 0.5,
        x.clone(),
        sigmas,
        seed=14,
        disable=True,
        **kwargs,
    )

    assert not torch.equal(first, second)


def test_sa_solver_supports_partial_schedule_without_zero_endpoint():
    output = sampling.sample_sa_solver_pece(
        lambda value, sigma: value * 0.5,
        torch.ones(1, 4, 4, 4),
        torch.tensor([0.9, 0.7, 0.5]),
        seed=13,
        disable=True,
        model_sampling=sampling.FlowModelSampling(shift=1.15),
    )

    assert torch.isfinite(output).all()


def test_samplers_registry():
    assert {
        "dpm_2_ancestral",
        "dpmpp_2s_ancestral",
        "dpmpp_sde_gpu",
        "er_sde",
        "euler",
        "euler_ancestral",
        "exp_heun_2_x0",
        "heun",
        "heunpp2",
        "res_multistep",
        "sa_solver_pece",
    } == set(sampling.SAMPLERS)


# --- LoRA ------------------------------------------------------------------------------

def _native_key(stem):
    return stem.removeprefix("diffusion_model.")


def apply_lora(model, tensors, strength, normalize_key=_native_key, **kwargs):
    return lora.apply_lora(model, lora.LoraFile(tensors), strength, normalize_key, **kwargs)


@pytest.mark.parametrize("strength", [-0.6, 0.6])
def test_apply_lora_merges_b_times_a(strength):
    linear = torch.nn.Linear(4, 6, bias=False)
    before = linear.weight.detach().clone()
    down = torch.randn(2, 4)   # lora_A / lora_down: (rank, in)
    up = torch.randn(6, 2)     # lora_B / lora_up:   (out, rank)
    patched = apply_lora(torch.nn.Sequential(), {}, 0.0)
    assert patched == 0        # strength 0 is a no-op

    model = torch.nn.Module()
    model.layer = linear
    patched = apply_lora(
        model,
        {"diffusion_model.layer.lora_down.weight": down,
         "diffusion_model.layer.lora_up.weight": up},
        strength=strength,
    )
    assert patched == 1
    assert torch.allclose(linear.weight, before + strength * (up @ down), atol=1e-6)


def test_apply_lora_honours_alpha():
    linear = torch.nn.Linear(4, 4, bias=False)
    before = linear.weight.detach().clone()
    model = torch.nn.Module()
    model.layer = linear
    rank = 2
    down, up = torch.randn(rank, 4), torch.randn(4, rank)
    apply_lora(model, {
        "diffusion_model.layer.lora_A.weight": down,
        "diffusion_model.layer.lora_B.weight": up,
        "diffusion_model.layer.alpha": torch.tensor(float(rank)),
    }, strength=1.0)
    assert torch.allclose(linear.weight, before + (up @ down), atol=1e-6)


@pytest.mark.parametrize(
    ("source", "target"),
    [
        ("transformer.img_in", "first"),
        ("transformer.final_layer.linear", "last.linear"),
        ("transformer.time_embed.linear_1", "tmlp.0"),
        ("transformer.time_embed.linear_2", "tmlp.2"),
        ("transformer.time_mod_proj", "tproj.1"),
        ("transformer.txt_in.linear_1", "txtmlp.1"),
        ("transformer.txt_in.linear_2", "txtmlp.3"),
        ("transformer.transformer_blocks.2.attn.to_gate", "blocks.2.attn.gate"),
        ("transformer.transformer_blocks.2.attn.to_k", "blocks.2.attn.wk"),
        ("transformer.transformer_blocks.2.attn.to_out.0", "blocks.2.attn.wo"),
        ("transformer.transformer_blocks.2.attn.to_q", "blocks.2.attn.wq"),
        ("transformer.transformer_blocks.2.attn.to_v", "blocks.2.attn.wv"),
        ("transformer.transformer_blocks.2.ff.down", "blocks.2.mlp.down"),
        (
            "transformer.text_fusion.layerwise_blocks.0.ff.gate",
            "txtfusion.layerwise_blocks.0.mlp.gate",
        ),
        (
            "diffusion_model.txtfusion.layerwise.blocks.0.mlp.gate",
            "txtfusion.layerwise_blocks.0.mlp.gate",
        ),
        (
            "diffusion_model.txtfusion.refiner.blocks.1.attn.wq",
            "txtfusion.refiner_blocks.1.attn.wq",
        ),
    ],
)
def test_krea2_lora_keys_map_to_native_modules(source, target):
    from imago.backends.krea2_loading import lora_target

    assert lora_target(source) == target


def test_apply_lora_accepts_diffusers_transformer_keys():
    from imago.backends.krea2_loading import lora_target

    model = torch.nn.Module()
    model.first = torch.nn.Linear(4, 6, bias=False)
    before = model.first.weight.detach().clone()
    down = torch.randn(2, 4)
    up = torch.randn(6, 2)

    patched = apply_lora(
        model,
        {
            "transformer.img_in.lora_A.weight": down,
            "transformer.img_in.lora_B.weight": up,
        },
        strength=1.0,
        normalize_key=lora_target,
    )

    assert patched == 1
    assert torch.allclose(model.first.weight, before + up @ down, atol=1e-6)


def test_apply_lora_accepts_legacy_comfy_unet_keys():
    model = torch.nn.Module()
    model.txtfusion = torch.nn.Module()
    model.txtfusion.layerwise_blocks = torch.nn.ModuleList([
        torch.nn.Module()
    ])
    block = model.txtfusion.layerwise_blocks[0]
    block.attn = torch.nn.Module()
    block.attn.wq = torch.nn.Linear(4, 6, bias=False)
    before = block.attn.wq.weight.detach().clone()
    down = torch.randn(2, 4)
    up = torch.randn(6, 2)

    patched = apply_lora(
        model,
        {
            (
                "lora_unet_txtfusion_layerwise_blocks_0_attn_wq."
                "lora_down.weight"
            ): down,
            (
                "lora_unet_txtfusion_layerwise_blocks_0_attn_wq."
                "lora_up.weight"
            ): up,
        },
        strength=1.0,
    )

    assert patched == 1
    assert torch.allclose(
        block.attn.wq.weight,
        before + up @ down,
        atol=1e-6,
    )


def test_runtime_lora_uses_a_shared_gate_without_mutating_the_weight():
    model = torch.nn.Module()
    model.layer = torch.nn.Linear(3, 2, bias=False)
    before = model.layer.weight.detach().clone()
    inputs = torch.randn(4, 3)
    baseline = model.layer(inputs)
    down = torch.randn(1, 3)
    up = torch.randn(2, 1)
    gate = torch.tensor(0.0)

    patched = apply_lora(
        model,
        {
            "diffusion_model.layer.lora_A.weight": down,
            "diffusion_model.layer.lora_B.weight": up,
        },
        strength=0.75,
        runtime_gate=gate,
        adapter_id="test.adapter",
    )

    assert patched == 1
    assert torch.equal(model.layer.weight, before)
    assert torch.allclose(model.layer(inputs), baseline)
    gate.fill_(1)
    assert torch.allclose(
        model.layer(inputs),
        baseline + 0.75 * ((inputs @ down.T) @ up.T),
        atol=1e-6,
    )


def test_runtime_lora_rejects_lokr():
    model = torch.nn.Module()
    model.layer = torch.nn.Linear(4, 4, bias=False)

    with pytest.raises(RuntimeError, match="runtime-gated LoKR"):
        apply_lora(
            model,
            {
                "diffusion_model.layer.lokr_w1": torch.ones(2, 2),
                "diffusion_model.layer.lokr_w2": torch.ones(2, 2),
            },
            strength=1.0,
            runtime_gate=torch.tensor(0.0),
            adapter_id="test.adapter",
        )


@pytest.mark.parametrize("strength", [-0.75, 0.75])
def test_apply_lokr_merges_kronecker_product(strength):
    linear = torch.nn.Linear(6, 4, bias=False)
    before = linear.weight.detach().clone()
    model = torch.nn.Module()
    model.layer = linear
    w1 = torch.randn(2, 3)
    w2 = torch.randn(2, 2)

    patched = apply_lora(model, {
        "diffusion_model.layer.lokr_w1": w1,
        "diffusion_model.layer.lokr_w2": w2,
        "diffusion_model.layer.alpha": torch.tensor(99840.0),
    }, strength=strength)

    assert patched == 1
    assert torch.allclose(
        linear.weight,
        before + strength * torch.kron(w1, w2),
        atol=1e-6,
    )


def test_apply_lokr_rejects_wrong_target_shape():
    model = torch.nn.Module()
    model.layer = torch.nn.Linear(4, 4, bias=False)

    with pytest.raises(ValueError, match="produced shape"):
        apply_lora(model, {
            "diffusion_model.layer.lokr_w1": torch.ones(2, 2),
            "diffusion_model.layer.lokr_w2": torch.ones(3, 3),
        }, strength=1.0)


@pytest.mark.parametrize("backend", ["native", "marlin", "kernel"])
@pytest.mark.parametrize("strength", [-0.75, 0.75])
def test_apply_lokr_retains_packed_base_and_factorized_update(backend, strength):
    from imago.int8 import ConvRotSpec
    from imago.loaders import FP8LoadPlan, Int8LoadPlan

    model = torch.nn.Module()
    model.layer = torch.nn.Linear(6, 8, bias=False)
    dtype = torch.int8 if backend == "kernel" else torch.float8_e4m3fn
    model.layer.weight = torch.nn.Parameter(
        torch.ones(8, 6, dtype=dtype), requires_grad=False,
    )
    if backend == "kernel":
        model._int8_load_plan = Int8LoadPlan(
            backend, torch.float32,
            {"layer.weight": ConvRotSpec(torch.ones(8), 2)},
        )
    else:
        model._fp8_load_plan = FP8LoadPlan(backend, torch.float32, {}, False)
    before = model.layer.weight.detach().clone()
    w1, w2 = torch.randn(4, 2), torch.randn(2, 3)

    patched = apply_lora(model, {
        "diffusion_model.layer.lokr_w1": w1,
        "diffusion_model.layer.lokr_w2": w2,
        "diffusion_model.layer.alpha": torch.tensor(99840.0),
    }, strength=strength)

    assert patched == 1
    assert model.layer.weight.dtype == dtype
    assert torch.equal(model.layer.weight, before)
    adapters = model.layer._quant_lora_adapters
    assert len(adapters) == 1
    assert sum(buffer.numel() for buffer in adapters[0].buffers()) == 14
    for shape in [(6,), (5, 6), (2, 5, 6)]:
        inputs = torch.randn(*shape)
        expected = strength * torch.nn.functional.linear(inputs, torch.kron(w1, w2))
        assert torch.allclose(adapters[0](inputs), expected, atol=1e-5)


@pytest.mark.parametrize(
    ("w1", "w2"),
    [
        (torch.ones(2, 2), torch.ones(3, 3)),
        (torch.ones(2), torch.ones(2, 2)),
    ],
)
def test_packed_lokr_rejects_invalid_factors_without_attaching(w1, w2):
    from imago.loaders import FP8LoadPlan

    model = torch.nn.Module()
    model.layer = torch.nn.Linear(4, 4, bias=False)
    model.layer.weight = torch.nn.Parameter(
        torch.ones(4, 4, dtype=torch.float8_e4m3fn), requires_grad=False,
    )
    model._fp8_load_plan = FP8LoadPlan("native", torch.bfloat16, {}, False)

    with pytest.raises(ValueError, match="produced shape"):
        apply_lora(model, {
            "diffusion_model.layer.lokr_w1": w1,
            "diffusion_model.layer.lokr_w2": w2,
        }, strength=1.0)

    assert not hasattr(model.layer, "_quant_lora_adapters")


@pytest.mark.parametrize("backend", ["native", "marlin"])
def test_packed_lokr_merges_when_fp8_linear_falls_back_to_compute(backend):
    from imago.loaders import FP8LoadPlan, finalize_dit_quantization

    model = torch.nn.Module()
    model.layer = torch.nn.Linear(6, 8, bias=False)
    model.layer.weight = torch.nn.Parameter(
        torch.ones(8, 6, dtype=torch.float8_e4m3fn), requires_grad=False,
    )
    model._fp8_load_plan = FP8LoadPlan(backend, torch.bfloat16, {}, False)
    w1, w2 = torch.randn(4, 2), torch.randn(2, 3)
    apply_lora(model, {
        "diffusion_model.layer.lokr_w1": w1,
        "diffusion_model.layer.lokr_w2": w2,
    }, strength=0.5)
    adapter = model.layer._quant_lora_adapters[0]
    expected = model.layer.weight.to(torch.bfloat16) + adapter.weight_delta().to(
        torch.bfloat16
    )

    finalize_dit_quantization(model, label="test")

    assert model.layer.weight.dtype == torch.bfloat16
    assert torch.equal(model.layer.weight, expected)
    assert not hasattr(model.layer, "_quant_lora_adapters")
    inputs = torch.randn(2, 6, dtype=torch.bfloat16)
    assert torch.equal(model.layer(inputs), torch.nn.functional.linear(inputs, expected))


def test_adapter_merge_dtype_preserves_supported_storage_dtype(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)

    assert lora._merge_dtype(
        torch.ones(1, dtype=torch.bfloat16),
        torch.ones(1, dtype=torch.bfloat16),
        torch.device("cuda"),
    ) == torch.bfloat16
    assert lora._merge_dtype(
        torch.ones(1, dtype=torch.float16),
        torch.ones(1, dtype=torch.float16),
        torch.device("cuda"),
    ) == torch.float16


def test_adapter_merge_dtype_falls_back_for_unsupported_bf16(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)

    assert lora._merge_dtype(
        torch.ones(1, dtype=torch.bfloat16),
        torch.ones(1, dtype=torch.bfloat16),
        torch.device("cuda"),
    ) == torch.float32


def test_apply_lora_rejects_unknown_keys():
    model = torch.nn.Module()
    model.layer = torch.nn.Linear(4, 4, bias=False)
    with pytest.raises(ValueError, match="patched zero model weights"):
        apply_lora(model, {
            "diffusion_model.nope.lora_A.weight": torch.randn(2, 4),
            "diffusion_model.nope.lora_B.weight": torch.randn(4, 2),
        }, strength=1.0)


@pytest.mark.parametrize("backend", ["native", "marlin"])
def test_apply_lora_keeps_fp8_base_and_registers_packed_adapter(backend):
    from imago.loaders import FP8LoadPlan

    model = torch.nn.Module()
    model.layer = torch.nn.Linear(128, 128, bias=False)
    model.layer.weight = torch.nn.Parameter(
        model.layer.weight.detach().to(torch.float8_e4m3fn),
        requires_grad=False,
    )
    model._fp8_load_plan = FP8LoadPlan(
        backend,
        torch.bfloat16,
        {},
        False,
    )
    before = model.layer.weight.detach().clone()
    down = torch.randn(4, 128)
    up = torch.randn(128, 4)

    patched = apply_lora(
        model,
        {
            "diffusion_model.layer.lora_A.weight": down,
            "diffusion_model.layer.lora_B.weight": up,
        },
        strength=0.6,
    )

    assert patched == 1
    assert torch.equal(model.layer.weight, before)
    adapters = model.layer._quant_lora_adapters
    assert len(adapters) == 1
    assert adapters[0].down.dtype == torch.bfloat16


def test_apply_lora_reuses_quantized_adapter_for_int8_base():
    from imago.int8 import ConvRotSpec
    from imago.loaders import Int8LoadPlan

    model = torch.nn.Module()
    model.layer = torch.nn.Linear(4, 4, bias=False)
    model.layer.weight = torch.nn.Parameter(
        torch.ones(4, 4, dtype=torch.int8),
        requires_grad=False,
    )
    model._int8_load_plan = Int8LoadPlan(
        "kernel",
        torch.bfloat16,
        {"layer.weight": ConvRotSpec(torch.ones(4), 4)},
    )

    patched = apply_lora(
        model,
        {
            "diffusion_model.layer.lora_A.weight": torch.ones(1, 4),
            "diffusion_model.layer.lora_B.weight": torch.ones(4, 1),
        },
        strength=0.5,
    )

    assert patched == 1
    adapters = model.layer._quant_lora_adapters
    assert len(adapters) == 1
    assert adapters[0].down.dtype == torch.bfloat16


def test_step_bounds_count_steps_not_denoiser_calls():
    sigmas = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0])
    first_two = sampling.step_bounds(sigmas, 0, 2)
    # Each step's calls, including one inside a step as two-stage samplers make.
    inside = [s for s in (1.0, 0.9, 0.75, 0.6, 0.5, 0.25) if sampling.within_step_bounds(torch.tensor(s), first_two)]
    assert inside == [1.0, 0.9, 0.75, 0.6]
    assert sampling.step_bounds(sigmas, 0, 4) == (None, None)
    assert sampling.step_bounds(sigmas, 2, 4) == (0.5, None)


def test_guided_steps_keep_the_first_share_of_the_steps():
    sigmas = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0])
    assert sampling.guided_steps(sigmas, 1.0) == (None, None)
    three = sampling.guided_steps(sigmas, 0.75)
    assert [s for s in (1.0, 0.75, 0.5, 0.25) if sampling.within_step_bounds(torch.tensor(s), three)] == [1.0, 0.75, 0.5]
    # At least one step stays guided.
    assert sampling.guided_steps(sigmas, 0.01) == (None, 0.75)


def _counted(value: float, calls: dict[str, int], name: str):
    def denoise(x, _sigma):
        calls[name] += 1
        return torch.full_like(x, value)

    return denoise


def test_cfg_runs_the_negative_prediction_only_on_guided_steps():
    calls = {"positive": 0, "negative": 0}
    denoiser = sampling.guided(
        _counted(1.0, calls, "positive"), _counted(0.0, calls, "negative"),
        guidance_plan(3.0, cutoff=0.5), torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0]),
    )
    outputs = [denoiser(torch.zeros(1), torch.tensor(sigma)).item() for sigma in (1.0, 0.75, 0.5, 0.25)]

    assert outputs == [3.0, 3.0, 1.0, 1.0]
    assert calls == {"positive": 4, "negative": 2}


def test_negative_conditioning_guidance_pushes_away_from_the_negative_on_its_first_steps():
    calls = {"positive": 0, "negative": 0}
    denoiser = sampling.guided(
        _counted(3.0, calls, "positive"), _counted(1.0, calls, "negative"),
        guidance_plan(1.0, negative_strength=0.2, negative_steps=2), torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0]),
    )
    # Steps, not calls: the second step is evaluated twice (as a two-stage
    # sampler does), and both calls are guided.
    outputs = [denoiser(torch.zeros(1), torch.tensor(sigma)).item() for sigma in (1.0, 0.75, 0.6, 0.5, 0.25)]

    # The positive prediction plus 0.2 of its distance from the negative one.
    assert outputs == pytest.approx([3.4, 3.4, 3.4, 3.0, 3.0])
    assert calls == {"positive": 5, "negative": 3}


def test_unguided_sampling_never_reads_a_negative_and_guidance_requires_one():
    positive = _counted(1.0, {"positive": 0}, "positive")
    sigmas = torch.tensor([1.0, 0.0])
    assert sampling.guided(positive, None, GuidancePlan(), sigmas) is positive
    with pytest.raises(ValueError, match="requires negative conditioning"):
        sampling.guided(positive, None, guidance_plan(2.0), sigmas)


def test_a_denoiser_call_that_compiled_graphs_runs_again(monkeypatch):
    """The settled graphs give a call's result, so a process's first render
    matches its later ones."""
    import torch
    from imago import accel, sampling

    counts = iter([0, 1, 1, 1, 1, 1])
    monkeypatch.setattr(accel, "compiled_graphs", lambda: next(counts))
    calls = []

    def denoise(x, sigma):
        calls.append(float(sigma.reshape(-1)[0]))
        return torch.zeros_like(x)

    sigmas = torch.tensor([1.0, 0.5, 0.0])
    sampling.sample(denoise, torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 2, 2), sigmas, "euler",
                    sampling.FlowModelSampling(shift=1.0), seed=1)
    # The first call compiled a graph and ran twice; the second compiled none.
    assert calls == [1.0, 1.0, 0.5]


def test_a_rerun_starts_from_the_step_state_its_call_started_with(monkeypatch):
    """A prefix a compiling call cached must not steer its re-run onto the
    cached path a warm process takes only from the next step on."""
    import torch
    from imago import accel, sampling

    counts = iter([0, 1, 1, 1, 1, 1])
    monkeypatch.setattr(accel, "compiled_graphs", lambda: next(counts))

    class Prefix:
        def __init__(self):
            self.entries = {}

        def checkpoint(self):
            return dict(self.entries)

        def restore(self, saved):
            self.entries = dict(saved)

    prefix = Prefix()
    paths = []

    def denoise(x, sigma):
        paths.append("cached" if "pos" in prefix.entries else "full")
        prefix.entries["pos"] = True
        return torch.zeros_like(x)

    with sampling.step_state(prefix):
        sampling.sample(denoise, torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 2, 2), torch.tensor([1.0, 0.5, 0.0]),
                        "euler", sampling.FlowModelSampling(shift=1.0), seed=1)
    assert paths == ["full", "full", "cached"]
