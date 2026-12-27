"""Unit tests for Plan A / Plan B A100 optimizations and acceleration_mode."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from imago.quantization.int8 import ConvRotInt8Linear, ConvRotSpec, device_supports_int8_attention
from imago.job_requests import JobParameters
from imago.models.krea2_dit import Attention, SwiGLU
from imago.planning import (
    ACCELERATION_MODES,
    resolve_execution_plan,
    validate_execution_plan,
)
from imago.quantization import LowRankAdapter
from imago.residency import device_budget
from imago.seedvr2.color_fix import lab_color_transfer
from imago.seedvr2.vae.tiling import tiled_decode, tiled_encode
from imago.workflow_config import WorkflowConfig


def test_gpu_budget_fraction_uses_90_percent_on_large_gpus(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev=None: 0)

    total_80g = 80 * 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (79 * 1024**3, total_80g))
    assert device_budget("cuda") == pytest.approx(total_80g * 0.90)

    total_24g = 24 * 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (23 * 1024**3, total_24g))
    assert device_budget("cuda") == pytest.approx(total_24g * 0.85)


def test_bf16_swiglu_and_attention_projection_fusion_matches_unfused():
    torch.manual_seed(0)
    mlp = SwiGLU(features=64, multiplier=2, multiple=64).eval()
    x = torch.randn(2, 16, 64)
    with torch.no_grad():
        ref = mlp(x)
        mlp.fuse_projections()
        out = mlp(x)
    assert mlp._fused_gate_up is not None
    assert torch.allclose(ref, out, atol=1e-5, rtol=1e-5)

    attn = Attention(dim=64, heads=4).eval()
    pe = torch.zeros(1, 1, 16, 8, 2, 2)
    pe[..., 0, 0] = 1.0
    pe[..., 1, 1] = 1.0
    with torch.no_grad():
        ref_a = attn(x, pe)
        attn.fuse_projections()
        out_a = attn(x, pe)
    assert attn._fused_qkvg is not None
    assert torch.allclose(ref_a, out_a, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_convrot_batches_multiple_static_low_rank_adapters():
    dev = torch.device("cuda")
    dtype = torch.bfloat16
    spec = ConvRotSpec(scale=torch.ones(32, dtype=torch.float32, device=dev), group_size=64)
    a1 = LowRankAdapter(
        down=torch.randn(4, 64, device=dev) * 0.1, up=torch.randn(32, 4, device=dev) * 0.1, scale=0.5,
        dtype=dtype, device=dev,
    )
    a2 = LowRankAdapter(
        down=torch.randn(8, 64, device=dev) * 0.1, up=torch.randn(32, 8, device=dev) * 0.1, scale=1.25,
        dtype=dtype, device=dev,
    )
    mod = ConvRotInt8Linear(
        weight=torch.zeros(32, 64, dtype=torch.int8, device=dev),
        spec=spec,
        input_dtype=dtype,
        bias=None,
        adapters=nn.ModuleList([a1, a2]),
    )

    x = torch.randn(2, 5, 64, dtype=dtype, device=dev)
    expected = (
        torch.nn.functional.linear(torch.nn.functional.linear(x, a1.down), a1.up) * a1.scale
        + torch.nn.functional.linear(torch.nn.functional.linear(x, a2.down), a2.up) * a2.scale
    )
    out = mod(x)
    assert mod._merged_down is not None
    assert mod._merged_up is not None
    assert torch.allclose(out, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_convrot_add_adapter_merges_incrementally_added_adapters():
    dev = torch.device("cuda")
    dtype = torch.bfloat16
    spec = ConvRotSpec(scale=torch.ones(32, dtype=torch.float32, device=dev), group_size=64)
    mod = ConvRotInt8Linear(
        weight=torch.zeros(32, 64, dtype=torch.int8, device=dev),
        spec=spec,
        input_dtype=dtype,
        bias=None,
    )
    adapters = [
        LowRankAdapter(
            down=torch.randn(4, 64, device=dev) * 0.1, up=torch.randn(32, 4, device=dev) * 0.1,
            scale=scale, dtype=dtype, device=dev,
        )
        for scale in (0.5, 1.0, 1.25)
    ]
    for adapter in adapters:
        mod.add_adapter(adapter)

    x = torch.randn(2, 5, 64, dtype=dtype, device=dev)
    expected = sum(
        torch.nn.functional.linear(torch.nn.functional.linear(x, a.down), a.up) * a.scale
        for a in adapters
    )
    assert mod._merged_down is not None
    assert torch.allclose(mod(x), expected, atol=2e-2, rtol=2e-2)


class _DummyVAE(nn.Module):
    spatial_downsample_factor = 8

    def slicing_encode(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, :, ::8, ::8] * 0.5 + 0.1

    def slicing_decode(self, z: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.interpolate(
            z.squeeze(2), scale_factor=8, mode="nearest"
        ).unsqueeze(2) * 2.0 - 0.2


def test_seedvr2_tiled_vae_microbatching_matches_single_tile():
    torch.manual_seed(1)
    vae = _DummyVAE().eval()
    img = torch.randn(1, 3, 1, 256, 256)
    with torch.no_grad():
        enc_1 = tiled_encode(vae, img, tile_size=(128, 128), tile_overlap=(16, 16), tile_batch_size=1)
        enc_2 = tiled_encode(vae, img, tile_size=(128, 128), tile_overlap=(16, 16), tile_batch_size=2)
        enc_4 = tiled_encode(vae, img, tile_size=(128, 128), tile_overlap=(16, 16), tile_batch_size=4)
    assert torch.allclose(enc_1, enc_2, atol=1e-6, rtol=1e-6)
    assert torch.allclose(enc_1, enc_4, atol=1e-6, rtol=1e-6)

    with torch.no_grad():
        dec_1 = tiled_decode(vae, enc_1, tile_size=(128, 128), tile_overlap=(16, 16), tile_batch_size=1)
        dec_2 = tiled_decode(vae, enc_1, tile_size=(128, 128), tile_overlap=(16, 16), tile_batch_size=2)
    assert torch.allclose(dec_1, dec_2, atol=1e-6, rtol=1e-6)


def test_fast_lab_color_transfer_closely_matches_exact():
    torch.manual_seed(7)
    target = torch.rand(1, 3, 128, 128) * 2.0 - 1.0
    source = (target + 0.15).clamp(-1.0, 1.0)
    exact = lab_color_transfer(source, target, fast=False)
    fast = lab_color_transfer(source, target, fast=True)
    assert exact.shape == fast.shape == source.shape
    mae = (exact - fast).abs().mean().item()
    assert mae < 0.01


def test_acceleration_mode_planning_and_job_params():
    assert ACCELERATION_MODES == frozenset({"standard", "turbo"})

    base_cfg = WorkflowConfig(acceleration_mode="standard")
    turbo_cfg = WorkflowConfig(acceleration_mode="turbo")

    plan_std = resolve_execution_plan(base_cfg)
    plan_turbo = resolve_execution_plan(turbo_cfg)
    validate_execution_plan(plan_std)
    validate_execution_plan(plan_turbo)

    assert plan_std.render.foundation.acceleration_mode == "standard"
    assert plan_turbo.render.foundation.acceleration_mode == "turbo"
    assert plan_std.render.foundation.as_json()["acceleration_mode"] == "standard"
    assert plan_turbo.render.foundation.as_json()["acceleration_mode"] == "turbo"
    assert plan_std.fingerprint != plan_turbo.fingerprint

    # SeedVR2 resolved config carries acceleration_mode
    sv_std = base_cfg.resolve_seedvr2()
    sv_turbo = turbo_cfg.resolve_seedvr2()
    assert sv_std.acceleration_mode == "standard"
    assert sv_turbo.acceleration_mode == "turbo"

    # JobParameters validation and effective_json
    parsed = JobParameters.from_json({"acceleration_mode": "turbo"})
    assert parsed.acceleration_mode == "turbo"
    with pytest.raises(Exception):
        JobParameters.from_json({"acceleration_mode": "invalid"})

    eff = JobParameters.effective_json(turbo_cfg)
    assert eff["acceleration_mode"] == "turbo"


def test_int8_attention_enabled_on_ampere_ada_and_disabled_on_hopper(monkeypatch):
    import sys
    import types

    fake_ck = types.SimpleNamespace(list_backends=lambda: {"cuda": {"available": True}})
    monkeypatch.setitem(sys.modules, "comfy_kitchen", fake_ck)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    fake_ops = types.SimpleNamespace(int8_attention=lambda *a, **kw: None)
    monkeypatch.setattr(torch.ops, "comfy_kitchen", fake_ops, raising=False)

    for cap, expected in (
        ((7, 5), False),
        ((8, 0), True),
        ((8, 6), True),
        ((8, 9), True),
        ((9, 0), False),
        ((10, 0), False),
    ):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None, c=cap: c)
        assert device_supports_int8_attention("cuda", torch.bfloat16) is expected


@pytest.mark.parametrize("kernel", [1, 3])
def test_wanvae_causal_conv_on_a_still_frame_matches_the_3d_checkpoint_layer(kernel):
    from imago.models.krea2_vae import CausalConv3d

    torch.manual_seed(11)
    weight, bias = torch.randn(6, 4, kernel, kernel, kernel), torch.randn(6)
    conv = CausalConv3d(4, 6, kernel_size=kernel, padding=kernel // 2).eval()
    conv.load_state_dict({"weight": weight, "bias": bias})
    x = torch.randn(2, 4, 1, 16, 16)
    with torch.no_grad():
        still = conv(x)
        # The checkpoint's causal 3D layer: zero frames before, then conv3d.
        padded = torch.nn.functional.pad(x, (0, 0, 0, 0, kernel - 1, 0))
        reference = torch.nn.functional.conv3d(padded, weight, bias, padding=(0, kernel // 2, kernel // 2))
    assert torch.allclose(still, reference, atol=1e-5, rtol=1e-5)


def test_seedvr2_inflated_causal_conv3d_still_frame_fast_path_matches_3d():
    from imago.seedvr2.vae.causal_inflation_lib import (
        InflatedCausalConv3d,
        MemoryState,
    )

    torch.manual_seed(13)
    x = torch.randn(2, 4, 1, 12, 12)
    for cls in (InflatedCausalConv3d,):
        conv = cls(4, 6, kernel_size=3, padding=1, inflation_mode="tail").eval()
        with torch.no_grad():
            fast = conv(x, memory_state=MemoryState.DISABLED)
            ref = conv.basic_forward(x, memory_state=MemoryState.DISABLED)
        assert torch.allclose(fast, ref, atol=1e-5, rtol=1e-5)

        # In-place weight update invalidates cached temporal sum
        with torch.no_grad():
            conv.weight.add_(0.25)
            fast2 = conv(x, memory_state=MemoryState.DISABLED)
            padded2 = torch.cat([x[:, :, :1], x[:, :, :1], x], dim=2)
            ref2 = torch.nn.functional.conv3d(
                padded2, conv.weight, conv.bias, conv.stride, conv.padding, conv.dilation, conv.groups
            )
        assert torch.allclose(fast2, ref2, atol=1e-5, rtol=1e-5)


def test_zimage_real_rope_and_fused_qkv_matches_diffusers():
    from diffusers.models.attention_processor import Attention as DiffusersAttention
    from diffusers.models.transformers.transformer_z_image import ZSingleStreamAttnProcessor
    from imago.backends.z_image import (
        _apply_rotary_emb_real,
        _optimize_z_image_transformer,
    )

    torch.manual_seed(17)
    b, seq, heads, dim = 2, 16, 4, 16
    x = torch.randn(b, seq, heads, dim)
    angles = torch.randn(b, seq, dim // 2)
    freqs_cis = torch.polar(torch.ones_like(angles), angles)

    # Complex RoPE reference
    x_c = torch.view_as_complex(x.float().reshape(b, seq, heads, dim // 2, 2))
    ref_rope = torch.view_as_real(x_c * freqs_cis.unsqueeze(2)).flatten(3).type_as(x)
    fast_rope = _apply_rotary_emb_real(x, freqs_cis)
    assert torch.allclose(fast_rope, ref_rope, atol=1e-5, rtol=1e-5)

    # Full attention processor parity (with fused QKV)
    attn = DiffusersAttention(
        query_dim=heads * dim,
        heads=heads,
        dim_head=dim,
        bias=False,
        out_bias=False,
        qk_norm="rms_norm",
    ).eval()
    hidden = torch.randn(b, seq, heads * dim)
    with torch.no_grad():
        ref_proc = ZSingleStreamAttnProcessor()
        ref_out = ref_proc(attn, hidden, freqs_cis=freqs_cis)
        fused = _optimize_z_image_transformer(attn, use_int8_attention=False)
        assert fused == 1
        fast_out = attn(hidden, freqs_cis=freqs_cis)
    assert torch.allclose(fast_out, ref_out, atol=1e-5, rtol=1e-5)


def test_moss_qkv_fusion_and_batched_forward_matches_unfused():
    from imago.models.moss_image import MOSSImageTransformer

    torch.manual_seed(19)
    model = MOSSImageTransformer(
        dim=64,
        ffn_dim=128,
        num_heads=4,
        num_layers=2,
        text_dim=32,
        freq_dim=16,
        latent_channels=4,
    ).eval()
    img = torch.randn(2, 4, 4, 4)
    t = torch.tensor([0.5, 0.25])
    txt = torch.randn(2, 6, 32)
    with torch.no_grad():
        ref = model(img, t, txt)
        model.optimize_for_inference()
        out_fused = model(img, t, txt)
        # Cached conditioning path must match full forward
        cond = model.prepare_conditioning(txt, 4, 4)
        out_cached = model(img, t, txt, prepared=cond)
    assert torch.allclose(out_fused, ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_cached, ref, atol=1e-5, rtol=1e-5)



def test_seedvr2_adaptive_tile_batch_follows_free_memory(monkeypatch):
    from imago.seedvr2 import infer

    gib = 1024**3
    device = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (9, 0))
    for free_gib, expected in ((60, 4), (20, 2), (12, 1), (2, 1)):
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None, f=free_gib: (f * gib, 96 * gib))
        assert infer.adaptive_tile_batch_size(device, (1088, 1088)) == expected
    # Ampere is slower with 4 tiles, so A100s cap at 2 even with free memory.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (8, 0))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (60 * gib, 80 * gib))
    assert infer.adaptive_tile_batch_size(device, (1088, 1088)) == 2
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (9, 0))
    # Larger tiles cost proportionally more memory per tile.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (30 * gib, 96 * gib))
    assert infer.adaptive_tile_batch_size(device, (2176, 2176)) == 1
    assert infer.adaptive_tile_batch_size(torch.device("cpu"), (1088, 1088)) == 1


def test_seedvr2_tiled_vae_halves_batch_after_oom(monkeypatch):
    from imago.seedvr2.infer import VideoDiffusionInfer

    runner = VideoDiffusionInfer.__new__(VideoDiffusionInfer)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    seen = []

    def call(**kwargs):
        seen.append(kwargs["tile_batch_size"])
        if kwargs["tile_batch_size"] > 1:
            raise torch.cuda.OutOfMemoryError("simulated")
        return "ok"

    assert runner._run_tiled(call, {"tiled": True, "tile_batch_size": 4}) == "ok"
    assert seen == [4, 2, 1]
    with pytest.raises(torch.cuda.OutOfMemoryError):
        runner._run_tiled(lambda **_k: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("x")),
                          {"tiled": True, "tile_batch_size": 1})


def test_seedvr2_inflated_causal_conv3d_uses_2d_fast_path_with_finite_memory_limit(monkeypatch):
    from imago.seedvr2.vae.causal_inflation_lib import (
        InflatedCausalConv3d as LibInflatedCausalConv3d,
        MemoryState,
    )

    torch.manual_seed(23)
    conv = LibInflatedCausalConv3d(4, 6, kernel_size=3, padding=1, inflation_mode="tail").eval()
    conv.set_memory_limit(0.5)
    x = torch.randn(2, 4, 1, 16, 16)

    orig_conv2d = torch.nn.functional.conv2d
    conv2d_calls = 0

    def spy_conv2d(*args, **kwargs):
        nonlocal conv2d_calls
        conv2d_calls += 1
        return orig_conv2d(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "conv2d", spy_conv2d)
    with torch.no_grad():
        fast = conv(x, memory_state=MemoryState.DISABLED)
        ref = conv.basic_forward(x, memory_state=MemoryState.DISABLED)
    assert conv2d_calls == 1
    assert torch.allclose(fast, ref, atol=1e-5, rtol=1e-5)

    # Tight memory limit smaller than the single frame must fall back safely to sliced 3D path.
    conv2d_calls = 0
    conv.set_memory_limit(6e-6)
    with torch.no_grad():
        sliced = conv(x, memory_state=MemoryState.DISABLED)
    assert conv2d_calls == 0
    assert torch.allclose(sliced, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_seedvr2_fused_rmsnorm_compat_matches_reference(dtype):
    from imago.seedvr2.dit.normalization import FusedRMSNormCompat

    torch.manual_seed(29)
    norm = FusedRMSNormCompat(16, eps=1e-6).to(dtype=dtype)
    assert norm.weight is not None
    norm.weight.data.uniform_(0.5, 1.5)
    x = torch.randn(2, 7, 16, dtype=dtype)
    x_float = x.float()
    expected = (
        x_float * torch.rsqrt(x_float.pow(2).mean((-1,), keepdim=True) + 1e-6)
    ).to(dtype) * norm.weight
    assert torch.allclose(norm(x), expected, atol=1e-4, rtol=1e-4)


def test_zimage_feedforward_fusion_matches_diffusers():
    from diffusers.models.transformers.transformer_z_image import FeedForward
    from imago.backends.z_image import _FusedZFeedForward, _optimize_z_image_transformer

    torch.manual_seed(31)
    container = nn.Module()
    container.feed_forward = FeedForward(dim=64, hidden_dim=128).eval()
    x = torch.randn(2, 16, 64)
    with torch.no_grad():
        ref = container.feed_forward(x)
        fused = _optimize_z_image_transformer(container, use_int8_attention=False)
        out = container.feed_forward(x)
    assert fused == 1
    assert isinstance(container.feed_forward, _FusedZFeedForward)
    assert container.feed_forward._fused_swiglu_down is False
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)

    if torch.cuda.is_available():
        dev = torch.device("cuda")
        spec = ConvRotSpec(scale=torch.ones(64, dtype=torch.float32, device=dev), group_size=64)
        q_container = nn.Module()
        q_ff = FeedForward(dim=64, hidden_dim=128).eval()
        q_ff.w1 = ConvRotInt8Linear(
            torch.zeros(128, 64, dtype=torch.int8, device=dev),
            ConvRotSpec(torch.ones(128, device=dev), 64),
            torch.bfloat16,
            bias=None,
        )
        q_ff.w3 = ConvRotInt8Linear(
            torch.zeros(128, 64, dtype=torch.int8, device=dev),
            ConvRotSpec(torch.ones(128, device=dev), 64),
            torch.bfloat16,
            bias=None,
        )
        q_ff.w2 = ConvRotInt8Linear(
            torch.zeros(64, 128, dtype=torch.int8, device=dev),
            spec,
            torch.bfloat16,
            bias=None,
        )
        q_container.feed_forward = q_ff
        assert _optimize_z_image_transformer(q_container, use_int8_attention=False) == 1
        assert isinstance(q_container.feed_forward, _FusedZFeedForward)
        assert isinstance(q_container.feed_forward.gate_up, ConvRotInt8Linear)
        assert q_container.feed_forward._fused_swiglu_down is True


def test_qwen_image21_swiglu_fuses_unfused_and_enables_prequantized_int8():
    from imago.models.qwen_image21 import QwenImage21Transformer2DModel

    torch.manual_seed(37)
    model = QwenImage21Transformer2DModel(
        in_channels=16,
        out_channels=16,
        num_layers=1,
        attention_head_dim=16,
        num_attention_heads=4,
        context_in_dim=32,
        axes_dims_rope=(4, 6, 6),
        mlp_ratio=2,
        fused_mlp=False,
    ).eval()
    mlp = model.transformer_blocks[0].img_mlp
    x = torch.randn(2, 8, 64)
    with torch.no_grad():
        ref = mlp(x)
        model.optimize_for_inference(int8_turbo=False)
        out = mlp(x)
    assert mlp.fused is True
    assert not hasattr(mlp, "gate_layer")
    assert not hasattr(mlp, "proj")
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)

    # Pre-quantized ConvRot INT8 out projection activates fused SwiGLU even with int8_turbo=False.
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        model = model.to(dev)
        mlp = model.transformer_blocks[0].img_mlp
        mlp.out = ConvRotInt8Linear(
            torch.zeros(64, 128, dtype=torch.int8, device=dev),
            ConvRotSpec(torch.ones(64, dtype=torch.float32, device=dev), 64),
            torch.bfloat16,
            bias=None,
        )
        model.optimize_for_inference(int8_turbo=False)
        assert mlp._fused_swiglu_down is True


def test_int8_attention_sequence_length_guard(monkeypatch):
    from imago.quantization import int8 as int8_mod
    from imago.seedvr2.dit.attention import _sdpa

    calls: list[tuple[str, float | None]] = []

    def fake_int8(q, k, v, *, scale=None):
        calls.append(("int8", scale))
        return torch.zeros_like(q)

    def fake_sdpa(q, k, v, attn_mask=None, **options):
        calls.append(("sdpa", options.get("scale")))
        return torch.zeros_like(q)

    monkeypatch.setattr(int8_mod, "int8_attention", fake_int8)
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", fake_sdpa)

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    def make(seq_len: int, head_dim: int = 128) -> torch.Tensor:
        return torch.empty(1, 2, seq_len, head_dim, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)

    min_len = int8_mod.INT8_ATTENTION_MIN_SEQ_LEN
    # Short sequences (e.g. SeedVR2 Swin windows, Z-Image context_refiner) stay on SDPA.
    int8_mod.scaled_dot_product_attention(make(min_len - 1), make(min_len - 1), make(min_len - 1), use_int8=True)
    # Asymmetric short query + long key also stays on SDPA.
    int8_mod.scaled_dot_product_attention(make(128), make(min_len), make(min_len), use_int8=True)
    # Causal attention or unsupported options fall back to SDPA.
    int8_mod.scaled_dot_product_attention(make(min_len), make(min_len), make(min_len), use_int8=True, is_causal=True)
    int8_mod.scaled_dot_product_attention(make(min_len), make(min_len), make(min_len), use_int8=True, dropout_p=0.1)
    # Sequences >= threshold use INT8 attention and forward scale.
    int8_mod.scaled_dot_product_attention(make(min_len), make(min_len), make(min_len), use_int8=True, scale=0.125)
    # SeedVR2 _sdpa short window delegates through the same threshold.
    short_bshd = torch.empty(1, 256, 2, 128, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    _sdpa(short_bshd, short_bshd, short_bshd, softmax_scale=0.1, use_int8_attention=True)

    assert calls == [
        ("sdpa", None),
        ("sdpa", None),
        ("sdpa", None),
        ("sdpa", None),
        ("int8", 0.125),
        ("sdpa", 0.1),
    ]




def test_qwen_image21_optimize_for_inference_does_not_double_compile():
    from imago.models.qwen_image21 import QwenImage21Transformer2DModel

    model = QwenImage21Transformer2DModel(
        in_channels=16,
        out_channels=16,
        num_layers=1,
        attention_head_dim=32,
        num_attention_heads=2,
        context_in_dim=64,
        axes_dims_rope=(8, 12, 12),
    ).eval()
    block = model.transformer_blocks[0]
    original_bound = block.forward_cached
    model.optimize_for_inference(int8_turbo=False)
    assert block.forward_cached == original_bound


def test_qwen3vl_text_encoder_auto_int8_prefers_kernel_over_bf16_conversion(monkeypatch):
    import json
    import transformers
    import imago.quantization.int8 as int8_mod
    import imago.loaders as loaders_mod
    import imago.models.text_encoder as te_mod
    import imago.quantization as quant_mod

    class _DummyRotary(nn.Module):
        def __init__(self, _cfg):
            super().__init__()

    class _TinyTextModel(nn.Module):
        def __init__(self, _cfg):
            super().__init__()
            self.proj = nn.Linear(64, 64, bias=False)
            self.rotary_emb = _DummyRotary(_cfg)

    state = {
        "model.proj.weight": torch.ones((64, 64), dtype=torch.int8),
        "model.proj.weight_scale": torch.ones((64,), dtype=torch.float32),
        "model.proj.comfy_quant": torch.tensor(
            list(
                json.dumps(
                    {
                        "format": "int8_tensorwise",
                        "convrot": True,
                        "convrot_groupsize": 64,
                    }
                ).encode()
            ),
            dtype=torch.uint8,
        ),
    }
    calls: list[str] = []

    monkeypatch.setattr(
        te_mod.Qwen2Tokenizer, "from_pretrained", classmethod(lambda cls, _p: object())
    )
    monkeypatch.setattr(transformers, "Qwen3VLTextModel", _TinyTextModel)
    monkeypatch.setattr(te_mod, "load_file", lambda _p: dict(state))
    monkeypatch.setattr(loaders_mod, "attach_checkpoint_metadata", lambda _p, sd: sd)
    monkeypatch.setattr(
        int8_mod,
        "resolve_int8_backend",
        lambda *_args, **_kwargs: (calls.append("resolve"), "kernel")[1],
    )
    monkeypatch.setattr(
        quant_mod,
        "try_reserve_conversion",
        lambda *_args, **_kwargs: (calls.append("reserve"), True)[1],
    )
    monkeypatch.setattr(
        int8_mod,
        "convert_int8_linears",
        lambda model, specs, *_args, **_kwargs: (calls.append(f"convert:{len(specs)}"), 1)[1],
    )

    te_mod.Qwen3VLTextEncoder(
        checkpoint="fake.safetensors",
        device="cpu",
        dtype=torch.bfloat16,
        int8_backend="auto",
    )
    assert calls == ["resolve", "convert:1"]


def test_detect_gpu_acceleration_profile_adapts_to_hardware(monkeypatch):
    import types
    from imago import accel
    from imago.quantization import int8, marlin, native_fp8

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cpu_profile = accel.detect_gpu_acceleration_profile("cuda")
    assert cpu_profile["cuda"] is False
    assert cpu_profile["recommended_quantization"] == "none"
    assert "CPU mode" in accel.format_gpu_acceleration_summary(cpu_profile)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.setenv("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")

    # Simulated A100 80GB (SM 8.0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _i: types.SimpleNamespace(name="NVIDIA A100 80GB PCIe", total_memory=80 * 1024**3),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _i: (8, 0))
    monkeypatch.setattr(native_fp8, "device_supports_native_fp8", lambda *_a: False)
    monkeypatch.setattr(int8, "device_supports_int8", lambda *_a: True)
    monkeypatch.setattr(int8, "device_supports_int8_attention", lambda *_a: True)
    monkeypatch.setattr(marlin, "device_supports_marlin", lambda *_a: True)

    a100 = accel.detect_gpu_acceleration_profile("cuda")
    assert a100["arch"] == "sm_80"
    assert a100["recommended_quantization"] == "int8_convrot"
    assert a100["expandable_segments"] is True
    assert a100["fx_graph_cache"] is True
    summary_a100 = accel.format_gpu_acceleration_summary(a100)
    assert "int8-convrot" in summary_a100 and "int8-attn" in summary_a100

    # Simulated H100 80GB (SM 9.0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _i: types.SimpleNamespace(name="NVIDIA H100 80GB HBM3", total_memory=80 * 1024**3),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _i: (9, 0))
    monkeypatch.setattr(native_fp8, "device_supports_native_fp8", lambda *_a: True)
    monkeypatch.setattr(int8, "device_supports_int8_attention", lambda *_a: False)

    h100 = accel.detect_gpu_acceleration_profile("cuda")
    assert h100["arch"] == "sm_90"
    assert h100["recommended_quantization"] == "native_fp8"
    assert "native-fp8" in accel.format_gpu_acceleration_summary(h100)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_seedvr2_inflated_causal_conv3d_channels_last_fast_path_on_cuda():
    from imago.seedvr2.vae.causal_inflation_lib import (
        InflatedCausalConv3d as LibInflatedCausalConv3d,
        MemoryState,
    )

    torch.manual_seed(31)
    dev = torch.device("cuda")
    conv = (
        LibInflatedCausalConv3d(16, 24, kernel_size=3, padding=1, inflation_mode="tail")
        .to(dev, dtype=torch.bfloat16)
        .eval()
    )
    conv.set_memory_limit(4.0)
    x_nchw = torch.randn(2, 16, 1, 32, 32, device=dev, dtype=torch.bfloat16)
    x_nhwc = x_nchw.squeeze(2).to(memory_format=torch.channels_last).unsqueeze(2)
    with torch.no_grad():
        ref = conv.basic_forward(x_nchw, memory_state=MemoryState.DISABLED)
        out_nchw = conv(x_nchw, memory_state=MemoryState.DISABLED)
        out_nhwc = conv(x_nhwc, memory_state=MemoryState.DISABLED)
    assert torch.allclose(out_nchw, ref, atol=2e-2, rtol=2e-2)
    assert torch.allclose(out_nhwc, ref, atol=2e-2, rtol=2e-2)
    assert conv._weight_2d_channels_last is True
    # Switching back to contiguous NCHW invalidates the cached NHWC weight layout.
    with torch.no_grad():
        out_nchw_again = conv(x_nchw, memory_state=MemoryState.DISABLED)
    assert conv._weight_2d_channels_last is False
    assert torch.allclose(out_nchw_again, ref, atol=2e-2, rtol=2e-2)


