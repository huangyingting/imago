"""CPU-only equivalence and cache-lifetime tests for SeedVR2 fast paths."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from imago.seedvr2 import color_fix, infer, runner
from imago.seedvr2.cache import Cache
from imago.seedvr2.dit import attention
from imago.seedvr2.dit.modulation import AdaSingle
from imago.seedvr2.dit.normalization import FusedRMSNormCompat
from imago.seedvr2.dit.rope import RotaryEmbeddingBase
from imago.seedvr2.parallel import ensure_model_device
from imago.seedvr2.vae import tiling


def _prefix(lengths):
    return torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)


def _old_grouped_attention(q, k, v, cu_q, cu_k, *, causal=False, scale=None):
    lengths_q = cu_q.diff().tolist()
    lengths_k = cu_k.diff().tolist()
    qs, ks, vs = q.split(lengths_q), k.split(lengths_k), v.split(lengths_k)
    groups = {}
    for index, lengths in enumerate(zip(lengths_q, lengths_k)):
        groups.setdefault(lengths, []).append(index)
    output = torch.empty_like(q)
    for (lq, lk), indices in groups.items():
        size = (
            2 * lq * q[0].numel() * q.element_size()
            + lk * k[0].numel() * k.element_size()
            + lk * v[0].numel() * v.element_size()
        )
        chunk_size = min(
            max(1, attention.SDPA_VARLEN_MAX_GROUP_BYTES // size),
            attention.SDPA_VARLEN_MAX_GROUP_SEQUENCES,
        )
        for start in range(0, len(indices), chunk_size):
            chunk = indices[start:start + chunk_size]
            result = attention._sdpa(
                torch.stack([qs[i] for i in chunk]),
                torch.stack([ks[i] for i in chunk]),
                torch.stack([vs[i] for i in chunk]),
                scale, causal,
            )
            for index, sequence in enumerate(chunk):
                output[cu_q[sequence]:cu_q[sequence + 1]].copy_(result[index])
    return output


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("cross", [False, True])
@pytest.mark.parametrize("causal", [False, True])
def test_attention_batched_scatter_preserves_grouped_numerics(
    monkeypatch, dtype, cross, causal, device="cpu"
):
    torch.manual_seed(7)
    lengths_q = [3, 3, 3, 4, 2]
    lengths_k = [5, 5, 5, 2, 4] if cross else lengths_q
    q = torch.randn(sum(lengths_q), 4, 2, dtype=dtype, device=device).transpose(1, 2)
    k = torch.randn(sum(lengths_k), 4, 2, dtype=dtype, device=device).transpose(1, 2)
    v = torch.randn_like(k)
    cu_q, cu_k = _prefix(lengths_q), _prefix(lengths_k)
    monkeypatch.setattr(attention, "SDPA_VARLEN_MAX_GROUP_SEQUENCES", 2)
    monkeypatch.setattr(attention, "SDPA_VARLEN_MAX_GROUP_BYTES", 1024)
    expected = _old_grouped_attention(q, k, v, cu_q, cu_k, causal=causal, scale=0.3)
    actual = attention.sdpa_varlen_func(
        q, k, v, cu_q, cu_k, causal=causal, softmax_scale=0.3, cache=Cache()
    )
    assert torch.equal(actual, expected)


def test_attention_plan_reuses_metadata_but_not_activations_and_tracks_mutations(monkeypatch):
    q = torch.randn(8, 2, 4)
    k, v = torch.randn_like(q), torch.randn_like(q)
    cu = _prefix([3, 3, 2])
    cache = Cache()
    builds = []
    original = attention._build_attention_plan

    def build(*args):
        builds.append(True)
        return original(*args)

    monkeypatch.setattr(attention, "_build_attention_plan", build)
    for offset in (0, 1, 2):
        actual = attention.sdpa_varlen_func(q + offset, k, v, cu, cu, cache=cache)
        assert torch.equal(actual, _old_grouped_attention(q + offset, k, v, cu, cu))
    assert len(builds) == 1

    cu[1] += 1
    actual = attention.sdpa_varlen_func(q, k, v, cu, cu, cache=cache)
    assert torch.equal(actual, _old_grouped_attention(q, k, v, cu, cu))
    assert len(builds) == 2

    attention.sdpa_varlen_func(q.double(), k.double(), v.double(), cu, cu, cache=cache)
    assert len(builds) == 3
    monkeypatch.setattr(attention, "SDPA_VARLEN_MAX_GROUP_BYTES", 128)
    attention.sdpa_varlen_func(q.double(), k.double(), v.double(), cu, cu, cache=cache)
    assert len(builds) == 4
    new_cu = cu.clone()
    attention.sdpa_varlen_func(q.double(), k.double(), v.double(), new_cu, new_cu, cache=cache)
    assert len(builds) == 5
    assert len(cache.cache) == 1
    assert cache.get("sdpa_plan")["prefix_sums"][0] is new_cu
    meta = q.to("meta")
    plan = attention._attention_plan(meta, meta, meta, new_cu, new_cu, cache)
    assert len(builds) == 6 and plan.chunks[0].indices_q.device.type == "meta"


def test_attention_does_not_cache_unversioned_inference_metadata(monkeypatch):
    cache = Cache()
    with torch.inference_mode():
        q = torch.randn(8, 2, 4)
        cu = _prefix([3, 3, 2])
        for delta in (0, 1):
            cu[1] += delta
            actual = attention.sdpa_varlen_func(q, q, q, cu, cu, cache=cache)
            assert torch.equal(actual, _old_grouped_attention(q, q, q, cu, cu))
    assert not cache.cache


def test_real_window_attention_reuses_plan_under_inference_mode(monkeypatch):
    from imago.seedvr2.dit.nablocks.mmsr_block import NaSwinAttention
    from imago.seedvr2.dit.normalization import get_norm_layer

    block = NaSwinAttention(
        vid_dim=24, txt_dim=24, heads=1, head_dim=24,
        qk_bias=False, qk_rope=True, qk_norm=get_norm_layer("fusedrms"),
        qk_norm_eps=1e-5, window=(4, 20, 20),
        window_method="720pwin_by_size_bysize", shared_qkv=False,
    ).eval().requires_grad_(False)
    original = attention._build_attention_plan
    builds = []

    def build(*args):
        assert not args[3].is_inference()
        builds.append(True)
        return original(*args)

    monkeypatch.setattr(attention, "_build_attention_plan", build)
    cache = Cache()
    with torch.inference_mode():
        args = (
            torch.randn(64, 24), torch.randn(2, 24),
            torch.tensor([[1, 8, 8]]), torch.tensor([[2]]),
        )
        first = block(*args, cache)
        second = block(*args, cache)
        uncached = block(*args, Cache(disable=True))
    assert len(builds) == 2
    assert all(torch.equal(a, b) for a, b in zip(first, second))
    assert all(torch.equal(a, b) for a, b in zip(first, uncached))


def test_tiny_dit_preserves_full_forward_with_broadcast_and_grouped_scatter(
    monkeypatch, device="cpu"
):
    from imago.seedvr2.dit.nadit import NaDiT

    torch.manual_seed(8)
    model = NaDiT(
        vid_in_channels=5, vid_out_channels=2, vid_dim=24,
        txt_in_dim=48, txt_dim=24, emb_dim=144, heads=1, head_dim=24,
        expand_ratio=2, norm="fusedrms", norm_eps=1e-5, ada="single",
        qk_bias=False, qk_rope=True, qk_norm="fusedrms", patch_size=(1, 2, 2),
        num_layers=2, block_type="mmdit_sr", window=(4, 20, 20),
        window_method=("720pwin_by_size_bysize", "720pswin_by_size_bysize"),
    ).to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    args = {
        "vid": torch.randn(256, 5, dtype=torch.bfloat16, device=device),
        "txt": torch.randn(2, 48, dtype=torch.bfloat16, device=device),
        "vid_shape": torch.tensor([[1, 16, 16]], device=device),
        "txt_shape": torch.tensor([[2]], device=device),
        "timestep": torch.tensor([1000.0], device=device),
    }
    with torch.no_grad():
        actual = model(**args).vid_sample

    def old_attention(q, k, v, cu_seqlens_q, cu_seqlens_k, **kwargs):
        return _old_grouped_attention(
            q, k, v, cu_seqlens_q, cu_seqlens_k,
            causal=kwargs.get("causal", False), scale=kwargs.get("softmax_scale"),
        )

    def repeated_modulation(self, hid, emb, layer, mode, hid_len=None, **kwargs):
        expanded = emb.reshape(emb.shape[0], self.dim, len(self.layers), 3)
        expanded = expanded[:, :, self.layers.index(layer)]
        repeated = torch.cat([e.repeat(length, 1, 1) for e, length in zip(expanded, hid_len)])
        shift, scale, gate = repeated.unbind(-1)
        if mode == "in":
            return hid.mul_(scale + getattr(self, f"{layer}_scale")).add_(
                shift + getattr(self, f"{layer}_shift")
            )
        return hid.mul_(gate + getattr(self, f"{layer}_gate"))

    monkeypatch.setattr(attention, "sdpa_varlen_func", old_attention)
    monkeypatch.setattr(AdaSingle, "forward", repeated_modulation)
    with torch.no_grad():
        expected = model(**args).vid_sample
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("lengths", [[7], [7, 5]])
def test_modulation_broadcast_matches_repeated_tables(dtype, lengths):
    torch.manual_seed(4)
    ada = AdaSingle(dim=8, emb_dim=48, layers=["attn", "mlp"]).to(dtype=dtype)
    embedding = torch.randn(len(lengths), 48, dtype=dtype)
    hidden = torch.randn(sum(lengths), 8, dtype=dtype)
    cache = Cache()
    for index, layer in enumerate(ada.layers):
        expanded = embedding.reshape(len(lengths), 8, 2, 3)[:, :, index]
        repeated = torch.cat([e.repeat(length, 1, 1) for e, length in zip(expanded, lengths)])
        shift, scale, gate = repeated.unbind(-1)
        for mode in ("in", "out"):
            expected = hidden.clone()
            if mode == "in":
                expected.mul_(scale + getattr(ada, f"{layer}_scale"))
                expected.add_(shift + getattr(ada, f"{layer}_shift"))
            else:
                expected.mul_(gate + getattr(ada, f"{layer}_gate"))
            actual = ada(
                hidden.clone(), embedding, layer=layer, mode=mode,
                hid_len=torch.tensor(lengths), cache=cache,
            )
            assert torch.equal(actual, expected)
    assert bool(cache.cache) == (len(lengths) > 1)


@pytest.mark.parametrize("source_size,reference_size", [(63, 63), (63, 19), (19, 63)])
@pytest.mark.parametrize("reference_dtype", [torch.float32, torch.float64])
def test_histogram_scatter_exactly_preserves_sort_order_and_reference_dtype(
    source_size, reference_size, reference_dtype, device="cpu"
):
    torch.manual_seed(9)
    source = torch.randint(0, 8, (source_size,), device=device).float()
    reference = torch.randn(reference_size, dtype=reference_dtype, device=device)
    _, index = torch.sort(source)
    sorted_reference = reference.sort().values
    if source_size != reference_size:
        quantiles = torch.linspace(0, 1, source_size, device=device)
        indices = (quantiles * (reference_size - 1)).long().clamp_(0, reference_size - 1)
        sorted_reference = sorted_reference[indices]
    expected = sorted_reference[index.argsort()]
    actual = color_fix.match_histogram(source, reference)
    assert actual.dtype == expected.dtype
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("reference_dtype", [torch.float32, torch.float64])
def test_fast_histogram_reads_its_range_in_one_sync_with_the_same_result(reference_dtype):
    torch.manual_seed(4)
    source = torch.randn(300, 300) * 30
    reference = (torch.rand(256, 300) * 90 - 40).to(reference_dtype)
    # The previous implementation read each extreme with its own .item().
    s_min, s_max = source.min().item(), source.max().item()
    r_min, r_max = reference.min().item(), reference.max().item()
    bins = 1024
    src_cdf = torch.histc(source.flatten(), bins=bins, min=s_min, max=s_max).cumsum(0)
    src_cdf = src_cdf / src_cdf[-1].clamp_min(1.0)
    ref_cdf = torch.histc(reference.flatten(), bins=bins, min=r_min, max=r_max).cumsum(0)
    ref_cdf = ref_cdf / ref_cdf[-1].clamp_min(1.0)
    mapped = torch.searchsorted(ref_cdf, src_cdf).clamp_(0, bins - 1)
    lut = torch.linspace(r_min, r_max, steps=bins, dtype=source.dtype)[mapped]
    idx = ((source.flatten() - s_min) * ((bins - 1) / (s_max - s_min))).long().clamp_(0, bins - 1)
    expected = lut[idx].reshape(source.shape)
    assert torch.equal(color_fix.match_histogram(source, reference, fast=True), expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_wavelet_reference_lowpass_is_exact(dtype, monkeypatch, device="cpu"):
    content = torch.randn(2, 3, 24, 20, dtype=dtype, device=device)
    style = torch.randn_like(content)
    expected = (
        color_fix.wavelet_decomposition(content)[0]
        + color_fix.wavelet_decomposition(style)[1]
    )
    original = color_fix.wavelet_decomposition
    calls = []

    def decompose(image):
        calls.append(image)
        return original(image)

    monkeypatch.setattr(color_fix, "wavelet_decomposition", decompose)
    actual = color_fix.wavelet_reconstruction(content, style)
    assert torch.equal(actual, expected)
    assert len(calls) == 1 and calls[0] is content


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_rmsnorm_preserves_accumulation_and_affine_rounding(dtype):
    norm = FusedRMSNormCompat(8).to(dtype=dtype)
    x = torch.randn(3, 5, 8, dtype=dtype)
    variance = x.float().pow(2).mean(-1, keepdim=True)
    expected = (x.float() * torch.rsqrt(variance + norm.eps)).to(dtype) * norm.weight
    assert torch.equal(norm(x), expected)


def test_rope_noop_moves_preserve_cache_and_real_changes_invalidate():
    rope = RotaryEmbeddingBase(dim=12, rope_dim=3)
    rope.get_axial_freqs.cache_clear()
    cached = rope.get_axial_freqs(1, 2, 2)
    rope.to(device="cpu", dtype=rope.rope.freqs.dtype)
    assert rope.get_axial_freqs(1, 2, 2) is cached
    rope.double()
    assert rope.get_axial_freqs.cache_info().currsize == 0
    rope.get_axial_freqs(1, 2, 2)
    rope._apply(lambda tensor: tensor.zero_())
    assert rope.get_axial_freqs.cache_info().currsize == 0


def test_resident_model_guard_checks_buffers_and_preserves_dtype():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1, dtype=torch.float64))
            self.register_buffer("probe", torch.ones(1))
            self.moves = []

        def to(self, device):
            self.moves.append(device)
            return self

    model = Model()
    assert ensure_model_device(model, "cpu") is model
    assert model.moves == []
    model.probe = torch.empty(1, device="meta")
    ensure_model_device(model, "cpu")
    assert model.moves == [torch.device("cpu")]
    assert model.weight.dtype == torch.float64


def test_runtime_settings_reconfigure_without_reloading_models():
    cfg = runner.SeedVR2Config(device="cpu")
    upscaler = runner.SeedVR2Upscaler(cfg)
    config = OmegaConf.create({
        "diffusion": {"cfg": {"scale": 1.0, "rescale": 0.0}, "timesteps": {"sampling": {"steps": 1}}},
    })
    rebuilds = []
    fake = SimpleNamespace(config=config, configure_diffusion=lambda: rebuilds.append(config.diffusion.timesteps.sampling.steps))
    upscaler.runner = fake
    assert upscaler.load() is fake
    assert rebuilds == [1]
    assert fake.vae_tiling == ((1088, 1088), (64, 64))
    upscaler.cfg = replace(cfg, seed=77, resolution=2048, cfg_scale=2.0, cfg_rescale=0.2)
    assert upscaler.load() is fake
    assert rebuilds == [1]
    assert config.diffusion.cfg.scale == 2.0
    assert config.diffusion.cfg.rescale == 0.2
    upscaler.cfg.sample_steps = 3
    upscaler.cfg.vae_tile = 0
    assert upscaler.load() is fake
    assert rebuilds == [1, 3]
    assert fake.vae_tiling is None
    upscaler.load()
    assert rebuilds == [1, 3]


def test_failed_runtime_reconfiguration_is_retried_without_reloading_models():
    upscaler = runner.SeedVR2Upscaler(runner.SeedVR2Config(device="cpu"))
    config = OmegaConf.create({
        "diffusion": {"cfg": {}, "timesteps": {"sampling": {}}},
    })
    rebuilds = []

    def configure():
        rebuilds.append(config.diffusion.timesteps.sampling.steps)
        if rebuilds[-1] == 0:
            raise ValueError("invalid steps")

    fake = SimpleNamespace(config=config, configure_diffusion=configure)
    upscaler.runner = fake
    upscaler.load()
    upscaler.cfg.sample_steps = 0
    with pytest.raises(ValueError, match="invalid steps"):
        upscaler.load()
    assert upscaler._runtime_settings is None
    upscaler.cfg.sample_steps = 1
    assert upscaler.load() is fake
    assert rebuilds == [1, 0, 1]
    assert config.diffusion.timesteps.sampling.steps == 1


def test_model_cache_key_excludes_runtime_settings_but_keeps_model_identity(monkeypatch):
    created, unloaded = [], []

    class FakeUpscaler:
        def __init__(self, cfg):
            self.cfg = cfg
            created.append(self)

        def upscale_images(self, image):
            return image + self.cfg.sample_steps

        def unload(self):
            unloaded.append(self)

    runner.release_upscaler()
    monkeypatch.setattr(runner, "SeedVR2Upscaler", FakeUpscaler)
    cfg = runner.SeedVR2Config(device="cpu")
    image = torch.zeros(1, 1, 1, 1)
    for steps, tile in [(1, 1024), (2, 768), (3, 0)]:
        actual = runner.seedvr2_upscale(image, replace(cfg, sample_steps=steps, vae_tile=tile))
        assert actual.item() == steps
    assert len(created) == 1 and not unloaded
    for changes in ({"dit_model": "other.safetensors"}, {"dtype": "float32"}, {"fp8_backend": "convert"}):
        runner.seedvr2_upscale(image, replace(cfg, **changes))
    # Other models are separate components, kept until memory pressure.
    assert len(created) == 4 and not unloaded
    runner.release_upscaler()
    assert len(unloaded) == 4


def test_fixed_embeddings_cache_is_lazy_and_tracks_file_dtype_and_directory_changes(monkeypatch):
    cfg = runner.SeedVR2Config(device="cpu", dtype="float32", embeds_dir="test-embeddings")
    upscaler = runner.SeedVR2Upscaler(cfg)
    version = [1]
    reads = []
    original_stat = Path.stat

    def stat(path, *args, **kwargs):
        if path.name in runner.EMBED_FILES:
            return SimpleNamespace(st_dev=1, st_ino=2, st_size=10, st_mtime_ns=version[0], st_ctime_ns=version[0])
        return original_stat(path, *args, **kwargs)

    def load(path, **kwargs):
        reads.append(path)
        assert kwargs == {"weights_only": True, "map_location": "cpu"}
        return torch.full((2, 4), float(version[0]))

    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr(torch, "load", load)
    monkeypatch.setattr(runner, "resolve_embeddings", lambda cfg, **kwargs: tuple(Path(cfg.embeds_dir) / name for name in runner.EMBED_FILES))
    first = upscaler._text_embeds()
    assert first["texts_neg"] == []
    assert upscaler._text_embeds()["texts_pos"][0] is first["texts_pos"][0]
    assert len(reads) == 1
    cfg.cfg_scale = 2.0
    second = upscaler._text_embeds()
    assert second["texts_pos"][0] is first["texts_pos"][0]
    assert len(second["texts_neg"]) == 1 and len(reads) == 2
    version[0] += 1
    assert upscaler._text_embeds()["texts_pos"][0][0, 0] == 2
    assert len(reads) == 4
    upscaler.dtype = torch.float64
    assert upscaler._text_embeds()["texts_pos"][0].dtype == torch.float64
    assert len(reads) == 6
    cfg.embeds_dir = "other-test-embeddings"
    upscaler._text_embeds()
    assert len(reads) == 8 and len(upscaler._embedding_cache) == 2
    upscaler.device = torch.device("meta")
    assert upscaler._text_embeds()["texts_pos"][0].device.type == "meta"
    assert len(reads) == 10
    version[0] += 1

    def failed_load(*args, **kwargs):
        raise OSError("cannot read changed embeddings")

    monkeypatch.setattr(torch, "load", failed_load)
    with pytest.raises(OSError, match="changed embeddings"):
        upscaler._text_embeds()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    rope = RotaryEmbeddingBase(dim=12, rope_dim=3)
    rope.get_axial_freqs(1, 2, 2)
    upscaler.unload()
    assert not upscaler._embedding_cache and upscaler._runtime_settings is None
    assert rope.get_axial_freqs.cache_info().currsize == 0


def test_positive_only_embeddings_do_not_require_negative_file(monkeypatch):
    directory = Path.cwd() / "only-positive-test-embeddings"
    cfg = runner.SeedVR2Config(embeds_dir=str(directory), device="cpu")
    monkeypatch.setattr(Path, "is_file", lambda path: path == directory / runner.EMBED_FILES[0])
    pos, neg = runner.resolve_embeddings(cfg, require_negative=False)
    assert pos.parent == neg.parent == directory
    with pytest.raises(FileNotFoundError):
        runner.resolve_embeddings(cfg)


@pytest.mark.parametrize("cfg_scale,partial,negative,expected_calls", [
    (1.0, 1.0, False, 1),
    (2.0, 0.0, False, 1),
    (2.0, 1.0, True, 2),
])
def test_inference_prepares_negative_text_only_when_cfg_uses_it(
    monkeypatch, cfg_scale, partial, negative, expected_calls
):
    from imago.seedvr2.diffusion.samplers.base import SamplerModelArgs

    calls, flattened = [], []

    class DiT(nn.Module):
        def forward(self, **kwargs):
            calls.append(kwargs["txt"])
            return SimpleNamespace(vid_sample=torch.ones_like(kwargs["vid"][..., :2]))

    config = OmegaConf.create({"diffusion": {"cfg": {"scale": cfg_scale, "rescale": 0, "partial": partial}}})
    worker = infer.VideoDiffusionInfer(config, device="cpu")
    worker.dit = DiT()
    worker.sampler = SimpleNamespace(
        timesteps=[1],
        sample=lambda x, f: f(SamplerModelArgs(x, torch.tensor(1000.0), 0)),
    )
    original_flatten = infer.na.flatten

    def flatten(values):
        flattened.append(values)
        return original_flatten(values)

    monkeypatch.setattr(infer.na, "flatten", flatten)
    latent = torch.zeros(1, 2, 2, 2)
    worker.inference_latents(
        [latent], [latent], [torch.ones(2, 2)],
        [torch.zeros(2, 2)] if negative else None,
    )
    assert len(calls) == expected_calls
    assert len(flattened) == 3 + int(negative)
    if not negative:
        config.diffusion.cfg.scale = 2.0
        config.diffusion.cfg.partial = 1.0
        with pytest.raises(ValueError, match="negative text embeddings"):
            worker.inference_latents([latent], [latent], [torch.ones(2, 2)])


def test_independent_image_generation_accepts_lazy_negative_embeddings():
    cfg = runner.SeedVR2Config(device="cpu", dtype="float32")
    upscaler = runner.SeedVR2Upscaler(cfg)
    negatives = []

    def inference_latents(**kwargs):
        negatives.append(kwargs["texts_neg"])
        return kwargs["noises"]

    upscaler.runner = SimpleNamespace(
        vae=nn.Identity(),
        timestep_transform=lambda t, shape: t,
        schedule=SimpleNamespace(forward=lambda x, noise, t: x),
        get_condition=lambda noise, latent_blur: torch.zeros_like(noise),
        inference_latents=inference_latents,
        vae_decode=lambda values: [torch.zeros(3, 1, 4, 4) for _ in values],
    )
    outputs = upscaler._generation_step(
        [torch.zeros(1, 2, 2, 2), torch.zeros(1, 2, 2, 2)],
        {"texts_pos": [torch.ones(2, 2)], "texts_neg": []},
    )
    assert negatives == [[], []]
    assert len(outputs) == 2 and outputs[0].shape == (1, 3, 4, 4)


def test_single_image_output_does_not_copy_and_batches_still_concatenate(monkeypatch):
    upscaler = runner.SeedVR2Upscaler(runner.SeedVR2Config(device="cpu"))
    first, second = torch.rand(1, 4, 4, 3), torch.rand(1, 4, 4, 3)
    monkeypatch.setattr(upscaler, "_upscale_videos", lambda images: [first] if len(images) == 1 else [first, second])
    assert upscaler.upscale_images(first) is first
    assert torch.equal(upscaler.upscale_images(torch.cat([first, second])), torch.cat([first, second]))


@pytest.mark.parametrize("native", [False, True])
def test_fp8_auto_native_hardware_precedes_conversion_reservation(monkeypatch, native):
    import imago.native_fp8 as native_fp8
    import imago.quantization as quantization

    class TinyDiT(nn.Linear):
        def set_gradient_checkpointing(self, enabled):
            pass

    reserved, released, converted = [], [], []

    def reserve(*args, **kwargs):
        reserved.append(True)
        return SimpleNamespace(release=lambda: released.append(True))

    monkeypatch.setattr(quantization, "cuda_free_memory", lambda device: 1 << 40)
    monkeypatch.setattr(quantization, "try_reserve_conversion", reserve)
    monkeypatch.setattr(
        native_fp8,
        "convert_native_fp8_linears",
        lambda model, dtype: (
            converted.append((model, dtype)) or SimpleNamespace(converted=1, skipped=())
        ),
    )
    monkeypatch.setattr(infer, "device_supports_float8", lambda device, dtype=None: native)
    monkeypatch.setattr(infer, "create_object", lambda config: TinyDiT(2, 2))
    monkeypatch.setattr(infer, "load_checkpoint_state", lambda *args, **kwargs: {
        "weight": torch.ones(2, 2).to(torch.float8_e4m3fn),
        "bias": torch.ones(2).to(torch.float8_e4m3fn),
    })
    config = OmegaConf.create({"dit": {"dtype": "bfloat16", "gradient_checkpoint": False, "model": {}}})
    worker = infer.VideoDiffusionInfer(config, device="cpu")
    worker.configure_dit_model(checkpoint="fake.safetensors")
    assert worker.dit.weight.dtype == (torch.float8_e4m3fn if native else torch.bfloat16)
    assert len(reserved) == len(released) == int(not native)
    assert len(converted) == int(native)
    if native:
        assert converted == [(worker.dit, torch.bfloat16)]


def test_native_fp8_respects_compute_dtype_and_explicit_backend(monkeypatch):
    monkeypatch.setattr(
        infer,
        "device_supports_float8",
        lambda device, dtype=None: dtype in {None, torch.float16, torch.bfloat16},
    )
    with pytest.raises(RuntimeError, match="native FP8 is not supported.*torch.float32"):
        infer.resolve_float8_backend("native", "cpu", torch.float32, 16)
    assert infer.resolve_float8_backend(
        "auto", "cpu", torch.float32, 16, available_bytes=1 << 40
    ) == "convert"
    assert infer.resolve_float8_backend("convert", "cpu", torch.bfloat16, 16) == "convert"


@pytest.mark.parametrize("capability,dtype,native", [
    ((8, 9), torch.bfloat16, True),
    ((8, 9), torch.float16, False),
    ((9, 0), torch.bfloat16, True),
    ((9, 0), torch.float16, True),
])
@pytest.mark.parametrize("conversion_fits", [False, True])
def test_fp8_backend_selection_uses_shared_dtype_aware_capability(
    monkeypatch, capability, dtype, native, conversion_fits
):
    import imago.marlin as marlin
    import imago.quantization as quantization

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    monkeypatch.setattr(
        quantization, "conversion_fits_device", lambda *args, **kwargs: conversion_fits
    )
    monkeypatch.setattr(marlin, "device_supports_marlin", lambda *args: True)

    assert infer.device_supports_float8("cuda:0", dtype) is native
    expected = "native" if native else "convert" if conversion_fits else "marlin"
    assert infer.resolve_float8_backend("auto", "cuda:0", dtype, 16) == expected
    if native:
        assert infer.resolve_float8_backend("native", "cuda:0", dtype, 16) == "native"
    else:
        with pytest.raises(RuntimeError, match=r"native FP8 is not supported.*torch.float16"):
            infer.resolve_float8_backend("native", "cuda:0", dtype, 16)


@pytest.mark.parametrize("capability,dtype,native", [
    ((8, 9), torch.bfloat16, True),
    ((8, 9), torch.float16, False),
    ((9, 0), torch.bfloat16, True),
    ((9, 0), torch.float16, True),
])
def test_native_auto_reservation_gate_passes_compute_dtype(
    monkeypatch, capability, dtype, native
):
    import imago.marlin as marlin
    import imago.native_fp8 as native_fp8
    import imago.quantization as quantization

    class TinyDit(nn.Linear):
        def set_gradient_checkpointing(self, enabled):
            pass

    supports_native = native_fp8.device_supports_native_fp8
    checked_dtypes, reservations, releases, conversions = [], [], [], []

    def capability_for_cpu_stub(device, input_dtype=None):
        checked_dtypes.append(input_dtype)
        return supports_native("cuda:0", input_dtype)

    def reserve(*args, **kwargs):
        reservations.append(True)
        return SimpleNamespace(release=lambda: releases.append(True))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    monkeypatch.setattr(native_fp8, "device_supports_native_fp8", capability_for_cpu_stub)
    monkeypatch.setattr(
        native_fp8, "convert_native_fp8_linears",
        lambda model, input_dtype: (
            conversions.append(input_dtype) or SimpleNamespace(converted=1, skipped=())
        ),
    )
    monkeypatch.setattr(marlin, "device_supports_marlin", lambda *args: True)
    monkeypatch.setattr(quantization, "cuda_free_memory", lambda device: 1 << 40)
    monkeypatch.setattr(quantization, "try_reserve_conversion", reserve)
    monkeypatch.setattr(infer, "create_object", lambda config: TinyDit(2, 2))
    monkeypatch.setattr(infer, "load_checkpoint_state", lambda *args, **kwargs: {
        "weight": torch.ones(2, 2).to(torch.float8_e4m3fn),
        "bias": torch.ones(2).to(torch.float8_e4m3fn),
    })
    config = OmegaConf.create({
        "dit": {"dtype": str(dtype).removeprefix("torch."), "gradient_checkpoint": False, "model": {}},
    })
    worker = infer.VideoDiffusionInfer(config, device="cpu")
    worker.configure_dit_model(checkpoint="fake.safetensors")

    assert checked_dtypes and all(value is dtype for value in checked_dtypes)
    assert len(reservations) == len(releases) == int(not native)
    assert conversions == ([dtype] if native else [])
    assert worker.dit.weight.dtype == (torch.float8_e4m3fn if native else dtype)


def test_explicit_native_fp16_on_ada_rejects_before_model_or_checkpoint_loading(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))

    def unexpected_load(*args, **kwargs):
        pytest.fail("unsupported explicit native requests must fail before loading")

    monkeypatch.setattr(infer, "create_object", unexpected_load)
    monkeypatch.setattr(infer, "load_checkpoint_state", unexpected_load)
    config = OmegaConf.create({
        "dit": {"dtype": "float16", "gradient_checkpoint": False, "model": {}},
    })
    worker = infer.VideoDiffusionInfer(config, device="cuda:0")
    with pytest.raises(RuntimeError, match=r"native FP8 is not supported.*torch.float16"):
        worker.configure_dit_model(checkpoint="unused.safetensors", fp8_backend="native")
    assert not hasattr(worker, "dit")


class _TileVAE:
    spatial_downsample_factor = 2

    def __init__(self, dtype):
        self.dtype = dtype

    def slicing_encode(self, x):
        return (x[..., ::2, ::2] * 0.73 + x.mean() * 0.1).to(self.dtype)

    def slicing_decode(self, x):
        return (x.repeat_interleave(2, -2).repeat_interleave(2, -1) * 0.73 + x.mean() * 0.1).to(self.dtype)


def _reference_tile_blend(vae, x, *, encode, tile_size=(16, 16), tile_overlap=(4, 4)):
    """Raised-cosine blend of the tiles, summed in float32 and cast once."""
    scale = vae.spatial_downsample_factor
    size_h, size_w = (n // scale for n in tile_size)
    ov_h, ov_w = (n // scale for n in tile_overlap)
    height, width = x.shape[-2:]
    if encode:
        height, width = (height + scale - 1) // scale, (width + scale - 1) // scale
    output_h, output_w = (height, width) if encode else (height * scale, width * scale)
    overlap_h, overlap_w = (ov_h, ov_w) if encode else tile_overlap

    def ramp(steps):
        return 0.5 - 0.5 * torch.cos(torch.linspace(0, 1, steps=steps) * math.pi)

    def edge(length, overlap, start, end):
        weights = torch.ones(length)
        ov = max(0, min(overlap, length - 1))
        if start:
            weights[:ov] = ramp(overlap)[:ov]
        if end:
            weights[length - ov:] = 1 - ramp(overlap)[:ov]
        return weights

    result = count = None
    for y in range(0, height, size_h - ov_h):
        end_y = min(y + size_h, height)
        if y and end_y - y <= ov_h:
            continue
        for z in range(0, width, size_w - ov_w):
            end_z = min(z + size_w, width)
            if z and end_z - z <= ov_w:
                continue
            if encode:
                tile = vae.slicing_encode(x[..., y * scale:end_y * scale, z * scale:end_z * scale])
                y0, y1, x0, x1 = y, end_y, z, end_z
            else:
                tile = vae.slicing_decode(x[..., y:end_y, z:end_z])
                y0, y1, x0, x1 = y * scale, end_y * scale, z * scale, end_z * scale
            if result is None:
                result = torch.zeros(*tile.shape[:3], output_h, output_w)
                count = torch.zeros(1, 1, 1, output_h, output_w)
                dtype = tile.dtype
            mask = (
                edge(y1 - y0, overlap_h, y > 0, end_y < height)[:, None]
                * edge(x1 - x0, overlap_w, z > 0, end_z < width)[None, :]
            )
            result[..., y0:y1, x0:x1] += tile * mask
            count[..., y0:y1, x0:x1] += mask
    result = result.div_(count.clamp(min=1e-6)).to(dtype)
    return result.squeeze(2) if x.shape[2] == 1 else result


@pytest.mark.parametrize("encode", [False, True])
@pytest.mark.parametrize("frames", [1, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_vae_tile_weight_reuse_preserves_nonconstant_batch_blending(monkeypatch, encode, frames, dtype):
    x = torch.randn(2, 3, frames, 42, 38)
    vae = _TileVAE(dtype)
    expected = _reference_tile_blend(vae, x, encode=encode)
    original = tiling._edge_weights
    builds = []

    def edge_weights(*args):
        builds.append(args[:4])
        return original(*args)

    monkeypatch.setattr(tiling, "_edge_weights", edge_weights)
    operation = tiling.tiled_encode if encode else tiling.tiled_decode
    actual = operation(vae, x, tile_size=(16, 16), tile_overlap=(4, 4))
    assert torch.equal(actual, expected)
    assert len(builds) <= 8
    assert len(builds) == len(set(builds))


def test_vae_conv_footprint_uses_no_shape_tensors_and_retains_padding(monkeypatch):
    from imago.seedvr2.vae.causal_inflation_lib import InflatedCausalConv3d

    conv = InflatedCausalConv3d(2, 3, 3, padding=1, inflation_mode="none")
    conv.set_memory_limit(0.5)
    x = torch.randn(1, 2, 3, 10, 8)
    previous = torch.randn(1, 2, 2, 10, 8)
    padding = (1, 1, 1, 1, 0, 0)
    expected = torch.nn.functional.conv3d(
        torch.nn.functional.pad(torch.cat([previous, x], dim=2), padding),
        conv.weight, conv.bias,
    )

    def forbidden_shape_tensor(*args, **kwargs):
        pytest.fail("convolution footprint must not allocate shape tensors")

    monkeypatch.setattr(torch, "tensor", forbidden_shape_tensor)
    actual = conv.memory_limit_conv(x, padding=padding, prev_cache=previous)
    assert torch.equal(actual, expected)
    assert conv.padding == (0, 1, 1)


def test_vae_zero_padding_fast_path_retains_noncontiguous_materialization(monkeypatch):
    from imago.seedvr2.vae.causal_inflation_lib import InflatedCausalConv3d

    conv = InflatedCausalConv3d(1, 1, 1, inflation_mode="none")
    conv.set_memory_limit(0.5)
    x = torch.randn(1, 1, 1, 6, 8)
    original = torch.nn.functional.pad
    calls = []

    def pad(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "pad", pad)
    first = conv.memory_limit_conv(x)
    assert not calls
    second = conv.memory_limit_conv(x.transpose(-1, -2))
    assert len(calls) == 1
    assert torch.equal(first, second.transpose(-1, -2))


def test_seedvr2_vae_memory_limit_scales_on_high_vram_gpus(monkeypatch):
    from types import SimpleNamespace
    from imago.seedvr2 import runner as seedvr2_runner

    cfg = seedvr2_runner.SeedVR2Config()
    assert cfg.vae_tile - cfg.vae_tile_overlap == 1024

    base = {"conv_max_mem": 0.5, "norm_max_mem": 0.5}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(total_memory=80 * (1024 ** 3)),
    )
    assert seedvr2_runner._vae_memory_limit(torch.device("cuda"), base) == {
        "conv_max_mem": 4.0,
        "norm_max_mem": 4.0,
    }

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(total_memory=24 * (1024 ** 3)),
    )
    assert seedvr2_runner._vae_memory_limit(torch.device("cuda"), base) == base
    assert seedvr2_runner._vae_memory_limit(torch.device("cpu"), base) == base
