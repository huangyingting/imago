"""Unit tests for Plan A / Plan B A100 optimizations and acceleration_mode."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from imago.int8 import ConvRotInt8Linear, ConvRotSpec, device_supports_int8_attention
from imago.jobs import JobParameters
from imago.models.dit import Attention, SwiGLU
from imago.planning import (
    ACCELERATION_MODES,
    resolve_execution_plan,
    validate_execution_plan,
)
from imago.quantization import LowRankAdapter
from imago.residency import _device_budget
from imago.seedvr2.color_fix import lab_color_transfer
from imago.seedvr2.vae.tiling import tiled_decode, tiled_encode
from imago.workflow import WorkflowConfig


def test_gpu_budget_fraction_uses_90_percent_on_large_gpus(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev=None: 0)

    total_80g = 80 * 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (79 * 1024**3, total_80g))
    assert _device_budget("cuda") == pytest.approx(total_80g * 0.90)

    total_24g = 24 * 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (23 * 1024**3, total_24g))
    assert _device_budget("cuda") == pytest.approx(total_24g * 0.85)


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
    # Standard omits acceleration_mode from serialized JSON to preserve legacy fingerprints
    assert "acceleration_mode" not in plan_std.render.foundation.as_json()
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
