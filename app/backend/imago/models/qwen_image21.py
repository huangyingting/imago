"""Native Qwen-Image-2.1 single-stream DiT with 3-axis RoPE and Prefix KV Cache.

Native Qwen-Image-2.1 DiT architecture (Apache 2.0):
* 32 transformer blocks, ``inner_dim=4096`` (32 heads x 128), ``mlp_ratio=3``
  with fused ``gate_up`` SwiGLU projections (also supports unfused checkpoints).
* 64-channel latent space (16x spatial downscale, 4-channel RGBA VAE).
* Shared 4-way modulation across all blocks with ``t=0`` applied to text +
  reference tokens and sampled ``t`` applied to target image tokens.
* Block-causal attention over ``[text, ref_1, text, ref_2, ..., target]`` with
  step-independent Prefix KV Caching for fast text-to-image and multi-image editing.
"""

from __future__ import annotations

import contextlib
import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .. import accel
from ..int8 import (
    ConvRotInt8Linear,
    device_supports_int8,
    device_supports_int8_attention,
    int8_attention,
    quantize_blocks_to_int8_convrot,
)

# 64-channel latent normalization constants from Qwen-Image-2.1 VAE.
QWEN_IMAGE21_LATENTS_MEAN: tuple[float, ...] = (
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722,
    1.8873, -1.7177, -0.6510, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363,
    2.0210, 0.0472, 0.9320, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464,
    -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955,
    -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376,
    -1.0914, -1.9435, -0.2784, -1.3680, 0.4809, -0.4433, 0.3764, 0.5729,
    -2.0595, 1.0960, -1.3260, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505,
    0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
)
QWEN_IMAGE21_LATENTS_STD: tuple[float, ...] = (
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910,
    3.0785, 3.6500, 3.9308, 3.0904, 2.8778, 3.7675, 3.7320, 5.0756,
    3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
    3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.2830, 3.5694, 4.2467,
    3.9037, 3.2947, 5.0770, 3.5075, 3.2700, 3.4767, 2.8063, 5.1125,
    3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
    3.9624, 4.0168, 3.5643, 4.0550, 5.5614, 4.2963, 4.4080, 3.4959,
    3.8747, 3.7608, 3.5735, 3.1490, 3.7662, 3.6746, 3.4563, 3.8161,
)

# Official 8-step ManualSigmas schedule for Qwen-Image-2.1 Turbo checkpoints.
QWEN_IMAGE21_TURBO_SIGMAS: tuple[float, ...] = (
    1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0,
)


def process_latent_in(latent: Tensor) -> Tensor:
    mean = torch.tensor(QWEN_IMAGE21_LATENTS_MEAN, device=latent.device, dtype=latent.dtype).view(1, 64, 1, 1)
    std = torch.tensor(QWEN_IMAGE21_LATENTS_STD, device=latent.device, dtype=latent.dtype).view(1, 64, 1, 1)
    return (latent - mean) / std


def process_latent_out(latent: Tensor) -> Tensor:
    mean = torch.tensor(QWEN_IMAGE21_LATENTS_MEAN, device=latent.device, dtype=latent.dtype).view(1, 64, 1, 1)
    std = torch.tensor(QWEN_IMAGE21_LATENTS_STD, device=latent.device, dtype=latent.dtype).view(1, 64, 1, 1)
    return latent * std + mean


def _rope_1d(pos: Tensor, dim: int, theta: float) -> tuple[Tensor, Tensor]:
    scale = torch.linspace(0, (dim - 2) / dim, steps=dim // 2, dtype=torch.float64, device=pos.device)
    omega = 1.0 / (theta ** scale)
    out = torch.einsum("...n,d->...nd", pos.to(dtype=torch.float64), omega)
    return torch.cos(out).to(dtype=torch.float32), torch.sin(out).to(dtype=torch.float32)


class EmbedND(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0, axes_dim: Sequence[int] = (16, 56, 56)):
        super().__init__()
        self.dim = dim
        self.theta = theta
        self.axes_dim = tuple(axes_dim)

    def forward(self, ids: Tensor) -> tuple[Tensor, Tensor]:
        # ids: (B, N, 3) -> cos, sin each (B, 1, N, D/2)
        parts = [_rope_1d(ids[..., i], self.axes_dim[i], self.theta) for i in range(len(self.axes_dim))]
        cos = torch.cat([p[0] for p in parts], dim=-1).unsqueeze(1)
        sin = torch.cat([p[1] for p in parts], dim=-1).unsqueeze(1)
        return cos, sin


def _apply_rope_bhnd(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply paired 2D rotary embeddings ``(cos, sin)`` (1, 1, N, D/2) to ``x`` (B, H, N, D)."""
    orig_dtype = x.dtype
    x_pair = x.reshape(*x.shape[:-1], -1, 2)
    x0 = x_pair[..., 0]
    x1 = x_pair[..., 1]
    c = cos.to(dtype=orig_dtype)
    s = sin.to(dtype=orig_dtype)
    out0 = x0 * c - x1 * s
    out1 = x0 * s + x1 * c
    return torch.stack((out0, out1), dim=-1).reshape_as(x)


def _timestep_embedding(t: Tensor, dim: int = 256, max_period: float = 10000.0, time_factor: float = 1000.0) -> Tensor:
    t = t.float() * time_factor
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = t[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class ZeroCenteredRMSNorm(nn.Module):
    """RMSNorm where stored weight is ``scale - 1``, computed in FP32."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        w = self.weight.float() + 1.0
        return F.rms_norm(x.float(), (x.shape[-1],), w, self.eps).to(x.dtype)


class TextProjection(nn.Module):
    def __init__(self, in_dim: int, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.text_norm = ZeroCenteredRMSNorm(in_dim, eps=eps)
        self.in_layer = nn.Linear(in_dim, hidden_size, bias=False)
        self.out_layer = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.out_layer(F.gelu(self.in_layer(self.text_norm(x)), approximate="tanh"))


class TimestepEmbedding(nn.Module):
    def __init__(self, in_channels: int, time_embed_dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim, bias=False)
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim, bias=False)

    def forward(self, sample: Tensor) -> Tensor:
        return self.linear_2(F.silu(self.linear_1(sample)))


class TimestepProjEmbeddings(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.timestep_embedder = TimestepEmbedding(256, embedding_dim)

    def forward(self, timestep: Tensor, dtype: torch.dtype) -> Tensor:
        return self.timestep_embedder(_timestep_embedding(timestep, 256).to(dtype))


class SwiGLUFeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, fused: bool = True):
        super().__init__()
        self.fused = fused
        self._fused_swiglu_down = False
        if fused:
            self.gate_up = nn.Linear(dim, 2 * hidden_dim, bias=False)
        else:
            self.proj = nn.Linear(dim, hidden_dim, bias=False)
            self.gate_layer = nn.Linear(dim, hidden_dim, bias=False)
        self.out = nn.Linear(hidden_dim, dim, bias=False)

    def update_int8_flags(self) -> None:
        self._fused_swiglu_down = (
            self.fused
            and isinstance(self.out, ConvRotInt8Linear)
            and len(self.out.adapters) == 0
            and self.out.convrot
            and self.out.group_size > 0
            and self.out.in_features % self.out.group_size == 0
        )

    def forward(self, x: Tensor) -> Tensor:
        if self.fused:
            gate_up = self.gate_up(x)
            if self._fused_swiglu_down:
                return self.out(gate_up, input_act="swiglu")
            gate, up = gate_up.chunk(2, dim=-1)
            return self.out(F.silu(gate).mul_(up))
        return self.out(F.silu(self.gate_layer(x)).mul_(self.proj(x)))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        if x.is_cuda:
            return F.rms_norm(x, (x.shape[-1],), self.weight.to(dtype=x.dtype), self.eps)
        return F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, eps: float = 1e-6):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        inner_dim = heads * dim_head
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.to_qkv: nn.Linear | None = None
        self.to_out = nn.ModuleList([nn.Linear(inner_dim, dim, bias=False)])
        self.norm_q = RMSNorm(dim_head, eps=eps)
        self.norm_k = RMSNorm(dim_head, eps=eps)
        self._use_int8_attention = False

    def fuse_qkv(self) -> bool:
        """Fuse ``to_q``, ``to_k``, ``to_v`` into a single ``to_qkv`` projection."""
        if self.to_qkv is not None:
            return False
        if not (
            isinstance(self.to_q, nn.Linear)
            and isinstance(self.to_k, nn.Linear)
            and isinstance(self.to_v, nn.Linear)
        ):
            return False
        in_features = self.to_q.in_features
        inner_dim = self.heads * self.dim_head
        w = torch.cat((self.to_q.weight.data, self.to_k.weight.data, self.to_v.weight.data), dim=0)
        fused = nn.Linear(in_features, 3 * inner_dim, bias=False, device=w.device, dtype=w.dtype)
        fused.weight.data.copy_(w)
        self.to_qkv = fused
        # Free separate weights so quantize_blocks_to_int8_convrot only quantizes to_qkv once.
        self.to_q = None  # type: ignore[assignment]
        self.to_k = None  # type: ignore[assignment]
        self.to_v = None  # type: ignore[assignment]
        return True

    def _project_qkv(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        bsz, seqlen, _ = x.shape
        if self.to_qkv is not None:
            qkv = self.to_qkv(x).view(bsz, seqlen, 3, self.heads, self.dim_head)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            return q, k, v
        q = self.to_q(x).view(bsz, seqlen, self.heads, self.dim_head).transpose(1, 2)
        k = self.to_k(x).view(bsz, seqlen, self.heads, self.dim_head).transpose(1, 2)
        v = self.to_v(x).view(bsz, seqlen, self.heads, self.dim_head).transpose(1, 2)
        return q, k, v

    def _sdpa(self, q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None) -> Tensor:
        if (
            self._use_int8_attention
            and mask is None
            and q.is_cuda
            and q.dtype in (torch.bfloat16, torch.float16)
            and self.dim_head in (64, 128)
        ):
            return int8_attention(q, k, v)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    def forward_cached(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        pk: Tensor,
        pv: Tensor,
    ) -> Tensor:
        bsz, seqlen, _ = x.shape
        q, k, v = self._project_qkv(x)
        q = _apply_rope_bhnd(self.norm_q(q), cos, sin)
        k = _apply_rope_bhnd(self.norm_k(k), cos, sin)
        k_full = torch.cat((pk, k), dim=2)
        v_full = torch.cat((pv, v), dim=2)
        out = self._sdpa(q, k_full, v_full, None)
        out = out.transpose(1, 2).reshape(bsz, seqlen, self.heads * self.dim_head)
        return self.to_out[0](out)

    def forward(
        self,
        x: Tensor,
        pe: tuple[Tensor, Tensor],
        segments: list[tuple[int, int, Tensor | None]] | None = None,
        *,
        cached_kv: tuple[Tensor, Tensor] | None = None,
        save_prefix_len: int = 0,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        cos, sin = pe
        if cached_kv is not None:
            return self.forward_cached(x, cos, sin, cached_kv[0], cached_kv[1]), None
        bsz, seqlen, _ = x.shape
        q, k, v = self._project_qkv(x)
        q = _apply_rope_bhnd(self.norm_q(q), cos, sin)
        k = _apply_rope_bhnd(self.norm_k(k), cos, sin)

        saved_kv: tuple[Tensor, Tensor] | None = None
        if save_prefix_len > 0:
            saved_kv = (
                k[:, :, :save_prefix_len].contiguous(),
                v[:, :, :save_prefix_len].contiguous(),
            )
        assert segments is not None
        if len(segments) == 1:
            _, _, mask = segments[0]
            out = self._sdpa(q, k, v, mask)
        else:
            outs = []
            for start, end, mask in segments:
                outs.append(self._sdpa(q[:, :, start:end], k[:, :, :end], v[:, :, :end], mask))
            out = torch.cat(outs, dim=2)

        out = out.transpose(1, 2).reshape(bsz, seqlen, self.heads * self.dim_head)
        return self.to_out[0](out), saved_kv


def _split_rows(p: Tensor) -> tuple[Tensor, Tensor]:
    return p[-1:].unsqueeze(1), p[:-1].unsqueeze(1)


def _modulated_norm(norm: nn.LayerNorm, x: Tensor, scale: tuple[Tensor, Tensor], prefix_len: int) -> Tensor:
    s_prefix, s_target = scale
    out = norm(x)
    if prefix_len == 0:
        return out * (1.0 + s_target)
    if prefix_len == x.shape[1]:
        return out * (1.0 + s_prefix)
    return torch.cat(
        [out[:, :prefix_len] * (1.0 + s_prefix), out[:, prefix_len:] * (1.0 + s_target)],
        dim=1,
    )


def _gated_residual(x: Tensor, y: Tensor, gate: tuple[Tensor, Tensor], prefix_len: int) -> Tensor:
    g_prefix, g_target = gate
    if prefix_len == 0:
        return x + y * g_target
    if prefix_len == x.shape[1]:
        return x + y * g_prefix
    out = x.clone()
    out[:, :prefix_len].addcmul_(y[:, :prefix_len], g_prefix)
    out[:, prefix_len:].addcmul_(y[:, prefix_len:], g_target)
    return out


class QwenImage21TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_attention_heads: int, attention_head_dim: int, mlp_ratio: int = 3, eps: float = 1e-6, fused_mlp: bool = True):
        super().__init__()
        self.img_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = Attention(dim, num_attention_heads, attention_head_dim, eps=eps)
        self.img_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.img_mlp = SwiGLUFeedForward(dim, dim * mlp_ratio, fused=fused_mlp)

    def _forward_cached_impl(
        self,
        x: Tensor,
        s1: Tensor,
        g1: Tensor,
        s2: Tensor,
        g2: Tensor,
        cos: Tensor,
        sin: Tensor,
        pk: Tensor,
        pv: Tensor,
    ) -> Tensor:
        attn_out = self.attn.forward_cached(self.img_norm1(x) * (1.0 + s1), cos, sin, pk, pv)
        x = x + attn_out * g1
        mlp_out = self.img_mlp(self.img_norm2(x) * (1.0 + s2))
        x = x + mlp_out * g2
        if x.dtype == torch.float16:
            x = x.clamp(-65504, 65504)
        return x

    def forward_cached(
        self,
        x: Tensor,
        s1: Tensor,
        g1: Tensor,
        s2: Tensor,
        g2: Tensor,
        cos: Tensor,
        sin: Tensor,
        pk: Tensor,
        pv: Tensor,
    ) -> Tensor:
        fn = getattr(self, "_compiled_cached", None)
        if fn is not None:
            return fn(x, s1, g1, s2, g2, cos, sin, pk, pv)
        return self._forward_cached_impl(x, s1, g1, s2, g2, cos, sin, pk, pv)

    def forward(
        self,
        x: Tensor,
        mod: tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor], tuple[Tensor, Tensor], tuple[Tensor, Tensor]],
        pe: tuple[Tensor, Tensor],
        segments: list[tuple[int, int, Tensor | None]] | None,
        prefix_len: int,
        *,
        cached_kv: tuple[Tensor, Tensor] | None = None,
        save_prefix_len: int = 0,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        scale1, gate1, scale2, gate2 = mod
        if cached_kv is not None:
            return (
                self.forward_cached(
                    x,
                    scale1[1],
                    gate1[1],
                    scale2[1],
                    gate2[1],
                    pe[0],
                    pe[1],
                    cached_kv[0],
                    cached_kv[1],
                ),
                None,
            )
        attn_out, saved_kv = self.attn(
            _modulated_norm(self.img_norm1, x, scale1, prefix_len),
            pe,
            segments,
            cached_kv=None,
            save_prefix_len=save_prefix_len,
        )
        x = _gated_residual(x, attn_out, gate1, prefix_len)
        mlp_out = self.img_mlp(_modulated_norm(self.img_norm2, x, scale2, prefix_len))
        x = _gated_residual(x, mlp_out, gate2, prefix_len)
        if x.dtype == torch.float16:
            x = x.clamp(-65504, 65504)
        return x, saved_kv


class LastLayer(nn.Module):
    """Scale-only adaptive LayerNorm at the transformer output."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.linear = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)

    def forward(self, x: Tensor, temb: Tensor) -> Tensor:
        scale = self.linear(F.silu(temb)).unsqueeze(1)
        return self.norm(x) * (1.0 + scale)


class PrefixKVCache:
    """Step-independent K/V prefix cache + target RoPE scoped to one sampling call."""

    def __init__(self) -> None:
        self._slots: dict[str, tuple[list[tuple[Tensor, Tensor]], tuple[Tensor, Tensor]]] = {}

    def get(self, slot_key: str) -> tuple[list[tuple[Tensor, Tensor]], tuple[Tensor, Tensor]] | None:
        return self._slots.get(slot_key)

    def set(self, slot_key: str, layers: list[tuple[Tensor, Tensor]], target_pe: tuple[Tensor, Tensor]) -> None:
        self._slots[slot_key] = (layers, target_pe)

    def clear(self) -> None:
        self._slots.clear()


class QwenImage21Transformer2DModel(nn.Module):
    def __init__(
        self,
        in_channels: int = 64,
        out_channels: int = 64,
        num_layers: int = 32,
        attention_head_dim: int = 128,
        num_attention_heads: int = 32,
        context_in_dim: int = 4096,
        mlp_ratio: int = 3,
        axes_dims_rope: tuple[int, int, int] = (16, 56, 56),
        eps: float = 1e-6,
        fused_mlp: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.inner_dim = num_attention_heads * attention_head_dim

        self.pe_embedder = EmbedND(dim=attention_head_dim, theta=10000.0, axes_dim=axes_dims_rope)
        self.time_text_embed = TimestepProjEmbeddings(self.inner_dim)
        self.txt_in = TextProjection(context_in_dim, self.inner_dim, eps=eps)
        self.img_in = nn.Linear(in_channels, self.inner_dim, bias=False)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(self.inner_dim, 4 * self.inner_dim, bias=False))
        self.transformer_blocks = nn.ModuleList([
            QwenImage21TransformerBlock(
                self.inner_dim,
                num_attention_heads,
                attention_head_dim,
                mlp_ratio=mlp_ratio,
                eps=eps,
                fused_mlp=fused_mlp,
            )
            for _ in range(num_layers)
        ])
        self.norm_out = LastLayer(self.inner_dim, eps=eps)
        self.proj_out = nn.Linear(self.inner_dim, out_channels, bias=False)
        self._uses_int8 = False

    def optimize_for_inference(self, *, int8_turbo: bool = False) -> int:
        # Fuse to_q/to_k/to_v into a single to_qkv GEMM before optional INT8 quantization
        # so input Hadamard rotation + activation quantization runs once per block instead of 3x.
        for block in self.transformer_blocks:
            block.attn.fuse_qkv()
        param = next(self.parameters(), None)
        if param is None or not param.is_cuda:
            return 0
        dtype = param.dtype
        converted = 0
        if int8_turbo:
            if not self._uses_int8 and device_supports_int8(param.device, dtype):
                converted = quantize_blocks_to_int8_convrot(self.transformer_blocks)
                if converted > 0:
                    self._uses_int8 = True
                    for block in self.transformer_blocks:
                        block.img_mlp.update_int8_flags()
                    torch.cuda.empty_cache()
            if device_supports_int8_attention(param.device, dtype):
                for block in self.transformer_blocks:
                    block.attn._use_int8_attention = True
        for block in self.transformer_blocks:
            block.forward_cached = accel.compile_module(block.forward_cached, dynamic=True)
        return converted

    def build_sequence(
        self,
        x: Tensor,
        context: Tensor,
        ref_latents: Sequence[Tensor],
        image_slots: Sequence[int],
    ) -> tuple[Tensor, Tensor, list[tuple[int, int, Tensor | None]]]:
        txt = self.txt_in(context)
        slots = (list(image_slots) + [txt.shape[1]] * len(ref_latents))[: len(ref_latents)]
        bounds = [0] + slots + [txt.shape[1]]

        parts: list[Tensor] = []
        ids: list[Tensor] = []
        segments: list[tuple[int, int, Tensor | None]] = []
        pos = 0
        length = 0
        target_h, target_w = x.shape[-2], x.shape[-1]

        for (start, end), img in zip(zip(bounds[:-1], bounds[1:]), list(ref_latents) + [x]):
            n = end - start
            if n > 0:
                parts.append(txt[:, start:end])
                ids.append(
                    torch.arange(pos, pos + n, device=x.device, dtype=torch.float32)
                    .unsqueeze(1)
                    .expand(n, 3)
                )
                mask = torch.ones((n, length + n), dtype=torch.bool, device=x.device).tril(length)
                segments.append((length, length + n, mask))
                pos += n
                length += n

            h, w = img.shape[-2], img.shape[-1]
            tokens = img.flatten(2).transpose(1, 2)
            if tokens.shape[0] != x.shape[0]:
                tokens = tokens.expand(x.shape[0], -1, -1)
            parts.append(self.img_in(tokens))
            hh = torch.arange(h, device=x.device, dtype=torch.float32) - (h - h // 2) + 0.5 * (h % 2 - target_h % 2)
            ww = torch.arange(w, device=x.device, dtype=torch.float32) - (w - w // 2) + 0.5 * (w % 2 - target_w % 2)
            grid_ids = torch.stack(
                [
                    torch.full((h, w), float(pos), device=x.device, dtype=torch.float32),
                    hh[:, None].expand(h, w),
                    ww[None, :].expand(h, w),
                ],
                dim=-1,
            ).flatten(0, 1)
            ids.append(grid_ids)
            segments.append((length, length + h * w, None))
            pos += max(h, w)
            length += h * w

        # pe shape: (1, 1, N, D/2, 2, 2) matching _apply_rope_bhnd
        pe = self.pe_embedder(torch.cat(ids, dim=0).unsqueeze(0))
        return torch.cat(parts, dim=1), pe, segments

    def forward(
        self,
        x: Tensor,
        timesteps: Tensor,
        context: Tensor,
        *,
        ref_latents: Sequence[Tensor] = (),
        image_slots: Sequence[int] = (),
        prefix_cache: PrefixKVCache | None = None,
        cache_key: str = "cond",
    ) -> Tensor:
        bsz, _c, height, width = x.shape
        dtype = x.dtype
        target_tokens = height * width

        # Pipeline rounds t*1000 and t to compute dtype; prefix uses t=0 modulation.
        t = ((timesteps * 1000).to(dtype) / 1000).to(dtype)
        temb = self.time_text_embed(torch.cat([t, t.new_zeros(1)]), dtype)
        scale1, gate1, scale2, gate2 = self.modulation(temb).chunk(4, dim=-1)
        mod = (
            _split_rows(scale1),
            _split_rows(gate1.tanh()),
            _split_rows(scale2),
            _split_rows(gate2.tanh()),
        )

        cached_entry = prefix_cache.get(cache_key) if prefix_cache is not None else None
        if cached_entry is not None:
            cached_layers, (cos_t, sin_t) = cached_entry
            s1, g1, s2, g2 = mod[0][1], mod[1][1], mod[2][1], mod[3][1]
            # Fast cached step: embed target image only and attend over [cached prefix, target].
            hidden_states = self.img_in(x.flatten(2).transpose(1, 2))
            for i, block in enumerate(self.transformer_blocks):
                pk, pv = cached_layers[i]
                hidden_states = block.forward_cached(
                    hidden_states, s1, g1, s2, g2, cos_t, sin_t, pk, pv
                )
            output = self.norm_out(hidden_states, temb[:-1])
        else:
            hidden_states, pe, segments = self.build_sequence(x, context, ref_latents, image_slots)
            prefix_len = hidden_states.shape[1] - target_tokens
            save_len = prefix_len if (prefix_cache is not None and prefix_len > 0) else 0
            new_cache: list[tuple[Tensor, Tensor]] = []
            for block in self.transformer_blocks:
                hidden_states, saved_kv = block(
                    hidden_states,
                    mod,
                    pe,
                    segments,
                    prefix_len=prefix_len,
                    save_prefix_len=save_len,
                )
                if saved_kv is not None:
                    new_cache.append(saved_kv)
            if prefix_cache is not None and len(new_cache) == len(self.transformer_blocks):
                cos, sin = pe
                target_pe = (
                    cos[:, :, -target_tokens:].to(dtype=dtype).contiguous(),
                    sin[:, :, -target_tokens:].to(dtype=dtype).contiguous(),
                )
                prefix_cache.set(cache_key, new_cache, target_pe)
            output = self.norm_out(hidden_states[:, prefix_len:], temb[:-1])

        output = self.proj_out(output)
        return output.transpose(1, 2).reshape(bsz, self.out_channels, height, width)


@contextlib.contextmanager
def prefix_kv_cache():
    cache = PrefixKVCache()
    try:
        yield cache
    finally:
        cache.clear()
