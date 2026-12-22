"""Ideogram 4.6 DiT model, latent normalization, logit-normal schedule, and snapback.

Implements the ``ideogram-ai/Ideogram-4.6-dev-Comfy`` diffusion transformer
architecture (34 sandwich-norm blocks, hidden dim 4608, 18 heads, shared
512-dim AdaLN projection with tanh gates, interleaved 3D MRoPE, 13-layer
Qwen3-VL-8B conditioning, 4x4 reference latent tokens, and 2x2 output latent
tokens on top of the shared 32-channel Flux2 VAE).

Supports single-file BF16 (``ideogram_4.6_bf16.safetensors``), pre-quantized
INT8 ConvRot (``ideogram_4.6_int8_convrot.safetensors``), FP8, and sharded
checkpoints.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from scipy.ndimage import distance_transform_edt
from scipy.special import expit, ndtri

from .. import accel
from ..loaders import attach_checkpoint_metadata
from ..quantization import FLOAT8_DTYPES, parse_quantized_checkpoint

# Sequence token indicators (matches ideogram-oss/ideogram4.6).
SEQUENCE_PADDING_INDICATOR = -1
OUTPUT_IMAGE_INDICATOR = 2
LLM_TOKEN_INDICATOR = 3
INPUT_IMAGE_LATENT_INDICATOR = 5
IMAGE_POSITION_OFFSET = 65536

# Qwen3-VL-8B decoder layers tapped for text conditioning (13 x 4096 = 53248).
QWEN3_VL_ACTIVATION_LAYERS: tuple[int, ...] = (
    0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35,
)
IDEOGRAM46_MAX_TEXT_TOKENS = 2048

# Default V4_6_TURBO_12 sampling configuration.
DEFAULT_STEPS = 12
DEFAULT_MU = 1.25
DEFAULT_STD = 2.25
DEFAULT_ALPHA = 0.25
DEFAULT_T_MIN = float(1.0 / (1.0 + math.exp(9.0)))
DEFAULT_T_MAX = float(1.0 / (1.0 + math.exp(-7.5)))
MAX_REFERENCE_TOKENS = 20480

# Exact per-channel 2x2-patched (32 * 4 = 128) latent normalization constants
# from ideogram-ai/Ideogram-4.6-dev (ideogram4/latent_norm.py).
LATENT_SHIFT: tuple[float, ...] = (
    0.01984364, 0.10149707, 0.29689495, 0.27188619,
    -0.21445648, -0.15979549, 0.05021099, -0.15083604,
    -0.15360136, -0.20131799, 0.01922352, 0.0622626,
    0.10140969, -0.06739428, 0.3758261, -0.233712,
    0.35164491, -0.02590912, -0.0271935, -0.10833897,
    -0.1476848, -0.01130957, -0.2298372, 0.23526423,
    -0.10893522, 0.11957631, 0.04047799, 0.3134589,
    -0.17225064, -0.18646109, -0.34691978, -0.03571246,
    0.02583857, 0.10190072, 0.28402294, 0.26952152,
    -0.21634675, -0.17938656, 0.04358909, -0.15007621,
    -0.1548502, -0.18971131, 0.02710861, 0.05609494,
    0.10697846, -0.06854968, 0.38167698, -0.24269937,
    0.35705471, -0.03063305, -0.02946109, -0.11244286,
    -0.14336038, -0.01362137, -0.21863696, 0.23228983,
    -0.11739769, 0.11693044, 0.02563311, 0.31356594,
    -0.17420591, -0.19006285, -0.34905377, -0.04025005,
    0.01924137, 0.07652984, 0.2995608, 0.2628057,
    -0.22011674, -0.12715361, 0.04879879, -0.14075719,
    -0.15935895, -0.2123584, 0.01974813, 0.05523547,
    0.10011992, -0.06428964, 0.37781868, -0.21491644,
    0.34254215, -0.03153528, -0.0310082, -0.10761415,
    -0.14730405, -0.02475182, -0.2285588, 0.2515081,
    -0.10445128, 0.12446, 0.07062869, 0.30880162,
    -0.18016875, -0.18869164, -0.34533499, -0.0129177,
    0.02578168, 0.07993659, 0.28642181, 0.26038408,
    -0.22459419, -0.14820155, 0.04059549, -0.14043529,
    -0.16111187, -0.2020305, 0.02602069, 0.04852717,
    0.10432153, -0.06309942, 0.38402443, -0.22397003,
    0.34814481, -0.03774432, -0.03381438, -0.11245691,
    -0.14128767, -0.02853208, -0.21752016, 0.24872463,
    -0.11399775, 0.1222687, 0.05620835, 0.309178,
    -0.18065738, -0.19401479, -0.34495114, -0.01760592,
)

LATENT_SCALE: tuple[float, ...] = (
    1.63933691, 1.70204478, 1.73642566, 1.90004803,
    1.6675316, 1.69059584, 1.56853198, 1.62314944,
    1.89106626, 1.58086668, 1.60822129, 1.60962993,
    1.63322129, 1.56074359, 1.73419528, 1.7919265,
    1.64040632, 1.66802808, 1.60390303, 1.75480492,
    1.63187587, 1.64334594, 1.61722884, 1.60146046,
    1.63459219, 1.55291476, 1.68771497, 1.68415657,
    1.78966054, 1.66631641, 1.65626686, 1.65976433,
    1.63487607, 1.69513249, 1.72933756, 1.91310663,
    1.67035057, 1.72286863, 1.56719251, 1.61934825,
    1.88628859, 1.56911539, 1.59455129, 1.60829869,
    1.62470611, 1.56052853, 1.73677003, 1.77563606,
    1.63732541, 1.66370527, 1.59508952, 1.75153949,
    1.63029275, 1.64517667, 1.61659342, 1.59722044,
    1.64103121, 1.5408531, 1.68610394, 1.67772755,
    1.78998563, 1.66621713, 1.65458955, 1.66041308,
    1.64710857, 1.68163503, 1.74000294, 1.92784786,
    1.67411194, 1.67395548, 1.57406532, 1.62199356,
    1.87618195, 1.5584375, 1.57438785, 1.61711053,
    1.63094305, 1.55644029, 1.73124302, 1.80666627,
    1.6463621, 1.65932006, 1.60816188, 1.75682671,
    1.64695873, 1.63121722, 1.61380832, 1.60478651,
    1.63396035, 1.53505068, 1.65534289, 1.67132281,
    1.80317197, 1.6767314, 1.65700938, 1.68426259,
    1.65339716, 1.67540638, 1.73298504, 1.94067348,
    1.67893609, 1.70635117, 1.5730906, 1.61928553,
    1.87148809, 1.56244866, 1.56697152, 1.61584394,
    1.62759496, 1.55480378, 1.73484107, 1.79055143,
    1.64688773, 1.66121492, 1.60135887, 1.75254572,
    1.64798332, 1.62989921, 1.61381592, 1.60792883,
    1.63939668, 1.53075757, 1.65371318, 1.66801185,
    1.80029087, 1.67591476, 1.65655173, 1.68533454,
)


@dataclass(frozen=True)
class Ideogram46Config:
    emb_dim: int = 4608
    num_layers: int = 34
    num_heads: int = 18
    intermediate_size: int = 12288
    adaln_dim: int = 512
    in_channels: int = 128
    ref_in_channels: int = 512
    llm_features_dim: int = 4096 * len(QWEN3_VL_ACTIVATION_LAYERS)
    rope_theta: float = 5_000_000.0
    mrope_section: tuple[int, int, int] = (24, 20, 20)
    norm_eps: float = 1e-5
    llm_norm_eps: float = 1e-6

    @property
    def head_dim(self) -> int:
        return self.emb_dim // self.num_heads


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: (B, H, L, D); cos, sin: (B, L, D)
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    q_rot = (q.float() * cos_u + _rotate_half(q.float()) * sin_u).to(q.dtype)
    k_rot = (k.float() * cos_u + _rotate_half(k.float()) * sin_u).to(k.dtype)
    return q_rot, k_rot


class Ideogram46MRoPE(nn.Module):
    """Interleaved 3D MRoPE with float32 ``inv_freq`` preserved across dtype casts.

    Output image coordinates carry ``IMAGE_POSITION_OFFSET = 65536``; computing
    frequencies in bf16 would lose precision on the position-angle product.
    """

    def __init__(
        self,
        head_dim: int,
        rope_theta: float = 5_000_000.0,
        mrope_section: tuple[int, int, int] = (24, 20, 20),
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.rope_theta = float(rope_theta)
        self.mrope_section = tuple(int(v) for v in mrope_section)
        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply(self, fn):
        super()._apply(fn)
        if self.inv_freq.dtype != torch.float32:
            self.inv_freq = self.inv_freq.to(torch.float32)
        return self

    def _interleave(self, freqs: torch.Tensor) -> torch.Tensor:
        # freqs: (3, B, L, head_dim // 2)
        freqs_t = freqs[0].clone()
        for dim, offset in enumerate((1, 2), start=1):
            length = self.mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        return freqs_t

    @torch.no_grad()
    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: (3, B, L)
        inv_freq = self.inv_freq.to(device=position_ids.device, dtype=torch.float32)
        inv_freq_exp = inv_freq[None, None, :, None].expand(3, position_ids.shape[1], -1, 1)
        pos_exp = position_ids[:, :, None, :].float()
        freqs = (inv_freq_exp @ pos_exp).transpose(2, 3)  # (3, B, L, head_dim // 2)
        interleaved = self._interleave(freqs)
        emb = torch.cat((interleaved, interleaved), dim=-1)
        return emb.cos(), emb.sin()


class Ideogram46RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


class Ideogram46EmbedScalar(nn.Module):
    """Sinusoidal scalar timestep embedding + 2-layer SiLU MLP.

    Matches the exact ``Ideogram-4.6-dev-Comfy`` parameterization:
    ``scaled = 1e4 * t``, ``freq = exp(arange(half) * -(log(1e4) / (half - 1)))``,
    ``[sin, cos]`` ordering, followed by ``mlp_out(silu(mlp_in(emb)))``.
    """

    def __init__(
        self,
        hidden_dim: int,
        min_val: float = 0.0,
        max_val: float = 1.0,
        max_period: float = 10000.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        self.max_period = float(max_period)
        self.mlp_in = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.mlp_out = nn.Linear(hidden_dim, hidden_dim, bias=True)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        scaled = self.max_period * (t.float() - self.min_val) / (self.max_val - self.min_val)
        half = self.hidden_dim // 2
        denom = max(half - 1, 1)
        freqs = torch.exp(
            torch.arange(half, dtype=torch.float32, device=t.device)
            * -(math.log(self.max_period) / denom)
        )
        args = scaled[:, None] * freqs[None, :]
        emb = torch.cat((torch.sin(args), torch.cos(args)), dim=-1)
        if self.hidden_dim % 2:
            emb = F.pad(emb, (0, 1))
        emb = emb.to(self.mlp_in.weight.dtype)
        return self.mlp_out(F.silu(self.mlp_in(emb)))


class Ideogram46Attention(nn.Module):
    def __init__(self, emb_dim: int, num_heads: int, norm_eps: float = 1e-5) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads
        self.qkv = nn.Linear(emb_dim, 3 * emb_dim, bias=False)
        self.norm_q = Ideogram46RMSNorm(self.head_dim, eps=norm_eps)
        self.norm_k = Ideogram46RMSNorm(self.head_dim, eps=norm_eps)
        self.o = nn.Linear(emb_dim, emb_dim, bias=False)
        self._use_int8_attention = False

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.norm_q(q).transpose(1, 2)
        k = self.norm_k(k).transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if self._use_int8_attention and attn_mask is None:
            from ..int8 import int8_attention

            out = int8_attention(q, k, v)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(bsz, seq_len, self.emb_dim)
        return self.o(out)


class Ideogram46MLP(nn.Module):
    def __init__(self, emb_dim: int, intermediate_size: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(emb_dim, intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, emb_dim, bias=False)
        self.w3 = nn.Linear(emb_dim, intermediate_size, bias=False)
        self._gate_up: nn.Module | None = None
        self._fused_swiglu_down = False

    def fuse_projections(self) -> bool:
        """Run the gate (``w1``) and up (``w3``) projections as one GEMM and,
        on ConvRot INT8, fold SwiGLU into the down projection. Call after
        quantizing, so the fused layer is quantized too."""
        from ..int8 import ConvRotInt8Linear, fuse_parallel_linears

        if self._gate_up is None:
            fused = fuse_parallel_linears((self.w1, self.w3))
            if fused is None:
                return False
            self._gate_up = fused
            del self.w1, self.w3
        down = self.w2
        self._fused_swiglu_down = (
            isinstance(down, ConvRotInt8Linear)
            and len(down.adapters) == 0
            and down.convrot
            and down.group_size > 0
            and down.in_features % down.group_size == 0
        )
        return True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._gate_up is not None:
            gate_up = self._gate_up(x)
            if self._fused_swiglu_down:
                return self.w2(gate_up, input_act="swiglu")
            gate, up = gate_up.chunk(2, dim=-1)
            return self.w2(F.silu(gate).mul_(up))
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Ideogram46TransformerBlock(nn.Module):
    """Sandwich-norm transformer block with 4-way AdaLN scale/tanh-gate modulation."""

    def __init__(self, config: Ideogram46Config) -> None:
        super().__init__()
        self.attention = Ideogram46Attention(
            config.emb_dim, config.num_heads, norm_eps=config.norm_eps,
        )
        self.feed_forward = Ideogram46MLP(config.emb_dim, config.intermediate_size)
        self.attention_norm1 = Ideogram46RMSNorm(config.emb_dim, eps=config.norm_eps)
        self.attention_norm2 = Ideogram46RMSNorm(config.emb_dim, eps=config.norm_eps)
        self.ffn_norm1 = Ideogram46RMSNorm(config.emb_dim, eps=config.norm_eps)
        self.ffn_norm2 = Ideogram46RMSNorm(config.emb_dim, eps=config.norm_eps)
        self.adaln_modulation = nn.Linear(config.adaln_dim, 4 * config.emb_dim, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        adaln_input: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mod = self.adaln_modulation(adaln_input)
        scale_msa, gate_msa, scale_mlp, gate_mlp = mod.chunk(4, dim=-1)
        gate_msa = torch.tanh(gate_msa)
        gate_mlp = torch.tanh(gate_mlp)
        h = self.attention_norm1(x) * (1.0 + scale_msa)
        x = x + gate_msa * self.attention_norm2(self.attention(h, cos, sin, attn_mask=attn_mask))
        h = self.ffn_norm1(x) * (1.0 + scale_mlp)
        x = x + gate_mlp * self.ffn_norm2(self.feed_forward(h))
        return x


class Ideogram46FinalLayer(nn.Module):
    def __init__(self, emb_dim: int, adaln_dim: int, out_channels: int) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(emb_dim, eps=1e-6, elementwise_affine=False)
        self.linear = nn.Linear(emb_dim, out_channels, bias=True)
        self.adaln_modulation = nn.Linear(adaln_dim, emb_dim, bias=True)

    def forward(self, x: torch.Tensor, adaln_input: torch.Tensor) -> torch.Tensor:
        scale = 1.0 + self.adaln_modulation(F.silu(adaln_input))
        return self.linear(self.norm_final(x) * scale)


class Ideogram46Transformer(nn.Module):
    """Ideogram 4.6 dev Diffusion Transformer (461-tensor layout).

    Exposes both the reference full-sequence ``forward(...)`` signature and a
    pre-projected ``project_conditioning(...)`` + ``forward_step(...)`` fast
    path that projects text and reference latents once per render instead of
    once per denoising step.
    """

    def __init__(self, config: Ideogram46Config | None = None) -> None:
        super().__init__()
        self.config = config or Ideogram46Config()
        c = self.config
        self.rotary_emb = Ideogram46MRoPE(
            c.head_dim, rope_theta=c.rope_theta, mrope_section=c.mrope_section,
        )
        self.t_embedding = Ideogram46EmbedScalar(c.emb_dim)
        self.adaln_proj = nn.Linear(c.emb_dim, c.adaln_dim, bias=True)
        self.input_proj = nn.Linear(c.in_channels, c.emb_dim, bias=True)
        self.ref_latent_proj = nn.Linear(c.ref_in_channels, c.emb_dim, bias=True)
        self.llm_cond_norm = Ideogram46RMSNorm(c.llm_features_dim, eps=c.llm_norm_eps)
        self.llm_cond_proj = nn.Linear(c.llm_features_dim, c.emb_dim, bias=True)
        self.embed_image_indicator = nn.Embedding(2, c.emb_dim)
        self.reference_latent_indicator = nn.Embedding(2, c.emb_dim)
        self.layers = nn.ModuleList(
            [Ideogram46TransformerBlock(c) for _ in range(c.num_layers)]
        )
        self.final_layer = Ideogram46FinalLayer(
            c.emb_dim, c.adaln_dim, c.in_channels,
        )
        self._compiled_blocks = False
        self._prequantized_int8 = False
        self._checkpoint_int8_attention = False

    def _build_attn_mask(self, segment_ids: torch.Tensor | None) -> torch.Tensor | None:
        if segment_ids is None:
            return None
        # Unpadded single-segment sequence needs no mask (allows FlashAttention).
        if bool((segment_ids > 0).all()) and bool((segment_ids == segment_ids[:, :1]).all()):
            return None
        valid = segment_ids > 0
        same_seg = segment_ids[:, :, None] == segment_ids[:, None, :]
        mask = same_seg & valid[:, :, None] & valid[:, None, :]
        # Keep self-attention unmasked on padding rows to avoid NaN softmax.
        diag = torch.eye(segment_ids.shape[1], dtype=torch.bool, device=segment_ids.device)
        mask = mask | (diag.unsqueeze(0) & ~valid[:, :, None])
        return mask.unsqueeze(1)

    def _embed_timestep(self, t: torch.Tensor) -> torch.Tensor:
        t_cond = self.t_embedding(t).unsqueeze(1)
        return F.silu(self.adaln_proj(t_cond))

    def _run_blocks(
        self,
        h: torch.Tensor,
        adaln_input: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        for layer in self.layers:
            h = layer(h, adaln_input, cos, sin, attn_mask=attn_mask)
        return h

    def _compute_dtype_and_device(self) -> tuple[torch.dtype, torch.device]:
        """Return compute dtype and device from an unquantized embedding parameter."""
        ref = self.embed_image_indicator.weight
        return ref.dtype, ref.device

    def project_conditioning(
        self,
        llm_features: torch.Tensor,
        ref_latents: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Pre-project text and reference tokens once per render.

        Matches the exact per-modality projection + indicator embeddings:
        - text tokens: ``llm_cond_proj(llm_cond_norm(llm)) + img_ind[0] + ref_ind[0]``
        - ref tokens:  ``ref_latent_proj(ref) + img_ind[0] + ref_ind[1]``
        """
        dtype, device = self._compute_dtype_and_device()
        img_ind_0 = self.embed_image_indicator.weight[0]
        ref_ind_0 = self.reference_latent_indicator.weight[0]
        ref_ind_1 = self.reference_latent_indicator.weight[1]

        llm_h = self.llm_cond_proj(
            self.llm_cond_norm(llm_features.to(device=device, dtype=dtype))
        )
        llm_h = llm_h + img_ind_0 + ref_ind_0

        ref_h: torch.Tensor | None = None
        if ref_latents is not None and ref_latents.shape[1] > 0:
            ref_h = self.ref_latent_proj(ref_latents.to(device=device, dtype=dtype))
            ref_h = ref_h + img_ind_0 + ref_ind_1
        return llm_h, ref_h

    def forward_step(
        self,
        x_img: torch.Tensor,
        llm_embeds: torch.Tensor,
        ref_embeds: torch.Tensor | None,
        t: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        segment_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fast single-step forward using pre-projected conditioning and RoPE.

        Returns velocity prediction for the ``N_img`` output image tokens only:
        shape ``(B, N_img, in_channels)``.
        """
        dtype, _ = self._compute_dtype_and_device()
        img_ind_1 = self.embed_image_indicator.weight[1]
        ref_ind_0 = self.reference_latent_indicator.weight[0]

        img_h = self.input_proj(x_img.to(dtype)) + img_ind_1 + ref_ind_0
        parts = [llm_embeds]
        if ref_embeds is not None:
            parts.append(ref_embeds)
        parts.append(img_h)
        h = torch.cat(parts, dim=1)
        adaln_input = self._embed_timestep(t.to(dtype=torch.float32, device=h.device))
        attn_mask = self._build_attn_mask(segment_ids)
        h = self._run_blocks(h, adaln_input, cos, sin, attn_mask)
        n_img = x_img.shape[1]
        return self.final_layer(h[:, -n_img:], adaln_input)

    def forward(
        self,
        llm_features: torch.Tensor,
        x: torch.Tensor,
        ref_latents: torch.Tensor,
        t: torch.Tensor,
        position_ids: torch.Tensor,
        segment_ids: torch.Tensor,
        indicator: torch.Tensor,
    ) -> torch.Tensor:
        """Full-sequence forward returning ``(B, L, in_channels)``."""
        dtype, _ = self._compute_dtype_and_device()
        is_img = indicator == OUTPUT_IMAGE_INDICATOR
        is_ref = indicator == INPUT_IMAGE_LATENT_INDICATOR
        is_llm = indicator == LLM_TOKEN_INDICATOR

        h = torch.zeros(
            (x.shape[0], x.shape[1], self.config.emb_dim),
            device=x.device,
            dtype=dtype,
        )
        if bool(is_llm.any()):
            h = torch.where(
                is_llm.unsqueeze(-1),
                self.llm_cond_proj(self.llm_cond_norm(llm_features.to(dtype))),
                h,
            )
        if bool(is_ref.any()):
            h = torch.where(
                is_ref.unsqueeze(-1),
                self.ref_latent_proj(ref_latents.to(dtype)),
                h,
            )
        if bool(is_img.any()):
            h = torch.where(
                is_img.unsqueeze(-1),
                self.input_proj(x.to(dtype)),
                h,
            )

        img_ind = self.embed_image_indicator(is_img.long())
        ref_ind = self.reference_latent_indicator(is_ref.long())
        h = h + img_ind + ref_ind

        adaln_input = self._embed_timestep(t.to(dtype=torch.float32, device=h.device))
        cos, sin = self.rotary_emb(position_ids)
        attn_mask = self._build_attn_mask(segment_ids)
        h = self._run_blocks(h, adaln_input, cos, sin, attn_mask)
        return self.final_layer(h, adaln_input)

    def optimize_for_inference(self, *, int8_turbo: bool = False) -> None:
        dtype, device = self._compute_dtype_and_device()
        if int8_turbo and not self._prequantized_int8:
            from ..int8 import device_supports_int8, quantize_blocks_to_int8_convrot

            if device_supports_int8(device, dtype):
                quantize_blocks_to_int8_convrot(self.layers)
        if int8_turbo or self._checkpoint_int8_attention:
            from ..int8 import device_supports_int8_attention

            use_int8_attn = device_supports_int8_attention(device, dtype)
            for layer in self.layers:
                layer.attention._use_int8_attention = use_int8_attn
        # Quantize first, then fuse, so the fused projection is quantized too.
        for layer in self.layers:
            layer.feed_forward.fuse_projections()
        if not self._compiled_blocks and device.type == "cuda":
            accel.compile_repeated_blocks(self.layers)
            self._compiled_blocks = True


# ---------------------------------------------------------------------------
# Checkpoint resolution & diffusers -> fused weight normalization
# ---------------------------------------------------------------------------

def resolve_dit_dir(path: Path) -> Path:
    """Resolve either a transformer directory or a full HF repo directory."""
    if path.is_dir() and (path / "transformer").is_dir():
        return path / "transformer"
    return path


def resolve_dit_files(path: Path) -> tuple[Path, ...]:
    """Return ordered ``.safetensors`` file(s) for a single-file or sharded DiT."""
    if path.is_file():
        return (path,)
    base = resolve_dit_dir(path)
    if not base.is_dir():
        raise FileNotFoundError(f"Ideogram 4.6 checkpoint not found: {path}")
    for index_name in (
        "diffusion_pytorch_model.safetensors.index.json",
        "model.safetensors.index.json",
    ):
        index_path = base / index_name
        if index_path.is_file():
            payload = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = payload.get("weight_map")
            if isinstance(weight_map, dict) and weight_map:
                shards: list[Path] = []
                seen: set[str] = set()
                for rel in weight_map.values():
                    if isinstance(rel, str) and rel not in seen:
                        seen.add(rel)
                        shards.append(base / rel)
                if shards:
                    return tuple(shards)
    for single_name in ("diffusion_pytorch_model.safetensors", "model.safetensors"):
        single = base / single_name
        if single.is_file():
            return (single,)
    found = sorted(base.glob("*.safetensors"))
    if found:
        return tuple(found)
    raise FileNotFoundError(f"No .safetensors weights found in {base}")


def _strip_prefix(key: str) -> str:
    for prefix in ("model.diffusion_model.", "diffusion_model.", "transformer."):
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


def fuse_diffusers_attention_keys(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Normalize diffusers split Q/K/V/O keys into fused ``qkv`` / ``o`` keys."""
    out: dict[str, torch.Tensor] = {}
    q_parts: dict[str, torch.Tensor] = {}
    k_parts: dict[str, torch.Tensor] = {}
    v_parts: dict[str, torch.Tensor] = {}

    for raw_key, tensor in state_dict.items():
        key = _strip_prefix(raw_key)
        if key.endswith(".attention.to_q.weight"):
            q_parts[key[: -len(".to_q.weight")]] = tensor
        elif key.endswith(".attention.to_k.weight"):
            k_parts[key[: -len(".to_k.weight")]] = tensor
        elif key.endswith(".attention.to_v.weight"):
            v_parts[key[: -len(".to_v.weight")]] = tensor
        elif key.endswith(".attention.to_out.0.weight"):
            out[key[: -len(".to_out.0.weight")] + ".o.weight"] = tensor
        else:
            out[key] = tensor

    for prefix in sorted(q_parts):
        if prefix not in k_parts or prefix not in v_parts:
            raise KeyError(f"Incomplete split QKV weights for {prefix}")
        out[f"{prefix}.qkv.weight"] = torch.cat(
            (q_parts[prefix], k_parts[prefix], v_parts[prefix]), dim=0,
        )
    return out


def detect_ideogram46_config(
    state_dict: dict[str, torch.Tensor],
    config_json: dict[str, Any] | None = None,
) -> Ideogram46Config:
    """Infer ``Ideogram46Config`` from checkpoint weights and optional ``config.json``."""
    cfg = config_json or {}
    emb_dim = int(state_dict["input_proj.weight"].shape[0])
    in_channels = int(state_dict["input_proj.weight"].shape[1])
    ref_in_channels = int(state_dict["ref_latent_proj.weight"].shape[1])
    llm_features_dim = int(state_dict["llm_cond_proj.weight"].shape[1])
    layer_indices = {
        int(k.split(".")[1])
        for k in state_dict
        if k.startswith("layers.") and len(k.split(".")) > 2 and k.split(".")[1].isdigit()
    }
    num_layers = max(layer_indices) + 1 if layer_indices else int(cfg.get("num_layers", 34))
    head_dim = int(state_dict["layers.0.attention.norm_q.weight"].shape[0])
    num_heads = emb_dim // head_dim
    intermediate_size = int(state_dict["layers.0.feed_forward.w1.weight"].shape[0])
    adaln_dim = int(state_dict["adaln_proj.weight"].shape[0])
    rope_theta = float(cfg.get("rope_theta", 5_000_000.0))
    raw_section = cfg.get("mrope_section", (24, 20, 20))
    mrope_section = (int(raw_section[0]), int(raw_section[1]), int(raw_section[2]))
    norm_eps = float(cfg.get("norm_eps", 1e-5))
    llm_norm_eps = float(cfg.get("llm_norm_eps", 1e-6))
    return Ideogram46Config(
        emb_dim=emb_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        intermediate_size=intermediate_size,
        adaln_dim=adaln_dim,
        in_channels=in_channels,
        ref_in_channels=ref_in_channels,
        llm_features_dim=llm_features_dim,
        rope_theta=rope_theta,
        mrope_section=mrope_section,
        norm_eps=norm_eps,
        llm_norm_eps=llm_norm_eps,
    )


def checkpoint_is_quantized(path: Path | str) -> bool:
    """Return True when the first shard contains quantized (INT8/FP8) DiT weights."""
    try:
        shards = resolve_dit_files(Path(path))
    except FileNotFoundError:
        return False
    if not shards:
        return False
    try:
        with safe_open(shards[0], framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key.endswith(".comfy_quant"):
                    return True
                sl = handle.get_slice(key)
                if sl.get_dtype() in {"I8", "F8_E4M3", "F8_E5M2"}:
                    return True
    except OSError:
        return False
    return False


def load_ideogram46_transformer(
    path: Path | str,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    int8_turbo: bool = False,
    int8_backend: str = "auto",
    fp8_backend: str = "auto",
) -> Ideogram46Transformer:
    """Load an Ideogram 4.6 DiT from a single ``.safetensors`` file or sharded directory.

    Supports BF16, pre-quantized INT8 ConvRot (``.comfy_quant`` + ``.weight_scale``),
    weight-only FP8, and diffusers split-QKV checkpoints.
    """
    p = Path(path)
    target_device = torch.device(device)
    config_json: dict[str, Any] | None = None
    if p.is_dir():
        cfg_file = resolve_dit_dir(p) / "config.json"
        if cfg_file.is_file():
            try:
                config_json = json.loads(cfg_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                config_json = None

    raw_sd: dict[str, torch.Tensor] = {}
    checkpoint_int8_attention = False
    shards = resolve_dit_files(p)
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                stripped = _strip_prefix(key)
                if stripped.endswith(".comfy_attention.config"):
                    raw_cfg = handle.get_tensor(key)
                    try:
                        cfg_text = bytes(raw_cfg.tolist()).decode("utf-8")
                        if "int8" in cfg_text:
                            checkpoint_int8_attention = True
                    except (ValueError, UnicodeDecodeError):
                        pass
                    continue
                raw_sd[stripped] = handle.get_tensor(key)

    sd = fuse_diffusers_attention_keys(raw_sd)
    del raw_sd

    metadata_path = shards[0] if len(shards) == 1 else None
    state_with_meta = (
        attach_checkpoint_metadata(str(metadata_path), sd)
        if metadata_path is not None
        else sd
    )
    checkpoint = parse_quantized_checkpoint(state_with_meta, label="Ideogram 4.6")
    del state_with_meta

    int8_specs = checkpoint.int8_specs
    fp8_scales = checkpoint.fp8_scales
    uses_int8 = bool(int8_specs)
    uses_fp8 = checkpoint.kind == "fp8"

    selected_int8_backend: str | None = None
    if uses_int8:
        from ..int8 import resolve_int8_backend

        selected_int8_backend = resolve_int8_backend(int8_backend, target_device, dtype)

    selected_fp8_backend = "convert"
    if uses_fp8:
        from .. import loaders

        selected_fp8_backend = loaders._resolve_weight_only_fp8_backend(
            fp8_backend,
            target_device,
            dtype,
            checkpoint.converted_nbytes(dtype),
        )

    prepared: dict[str, torch.Tensor] = {}
    if uses_int8:
        from ..int8 import dequantize_int8_convrot

        for key, value in checkpoint.state.items():
            if key in int8_specs and selected_int8_backend == "convert":
                prepared[key] = dequantize_int8_convrot(
                    value, int8_specs[key], dtype, target_device,
                )
            elif key in int8_specs:
                prepared[key] = value.to(target_device)
            elif value.is_floating_point():
                prepared[key] = value.to(device=target_device, dtype=dtype)
            else:
                prepared[key] = value.to(device=target_device)
    elif uses_fp8:
        from ..marlin import dequantize_fp8_weight

        for key, value in checkpoint.state.items():
            if value.dtype in FLOAT8_DTYPES and selected_fp8_backend in {"native", "marlin"}:
                prepared[key] = value.to(target_device)
            elif value.dtype in FLOAT8_DTYPES:
                prepared[key] = dequantize_fp8_weight(
                    value, fp8_scales.get(key), dtype,
                ).to(target_device)
            elif value.is_floating_point():
                prepared[key] = value.to(device=target_device, dtype=dtype)
            else:
                prepared[key] = value.to(device=target_device)
    else:
        for key, value in checkpoint.state.items():
            if value.is_floating_point() and value.dtype != dtype:
                prepared[key] = value.to(device=target_device, dtype=dtype)
            else:
                prepared[key] = value.to(device=target_device)
    del checkpoint

    config = detect_ideogram46_config(prepared, config_json)
    with torch.device("meta"):
        model = Ideogram46Transformer(config)
    model.requires_grad_(False)
    missing, unexpected = model.load_state_dict(prepared, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(
            f"Ideogram 4.6 checkpoint mismatch (missing={missing[:5]}, unexpected={unexpected[:5]})"
        )
    del prepared

    if uses_int8 and selected_int8_backend == "kernel":
        from ..int8 import convert_int8_linears

        converted = convert_int8_linears(model, int8_specs, dtype)
        if not converted:
            raise RuntimeError(
                "INT8 ConvRot selected but no compatible Ideogram 4.6 linear layers were found"
            )
        model._prequantized_int8 = True
    elif uses_fp8 and selected_fp8_backend in {"native", "marlin"}:
        if selected_fp8_backend == "native":
            from ..native_fp8 import convert_native_fp8_linears

            convert_native_fp8_linears(model, dtype, fp8_scales)
        else:
            from ..marlin import convert_fp8_linears

            convert_fp8_linears(model, dtype, fp8_scales)

    model._checkpoint_int8_attention = checkpoint_int8_attention

    # Materialize non-persistent float32 inv_freq buffer on the target device.
    inv_freq = 1.0 / (
        config.rope_theta
        ** (
            torch.arange(0, config.head_dim, 2, dtype=torch.float32, device=target_device)
            / config.head_dim
        )
    )
    model.rotary_emb.register_buffer("inv_freq", inv_freq, persistent=False)
    model = model.eval()
    model.optimize_for_inference(int8_turbo=int8_turbo)
    return model


# ---------------------------------------------------------------------------
# Latent normalization & packing helpers (2x2 output, 4x4 reference)
# ---------------------------------------------------------------------------

def _shift_scale(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    shift = torch.tensor(LATENT_SHIFT, device=device, dtype=dtype)
    scale = torch.tensor(LATENT_SCALE, device=device, dtype=dtype)
    return shift, scale


def unpatch_and_denormalize_latent(
    z_tokens: torch.Tensor,
    grid_h: int,
    grid_w: int,
) -> torch.Tensor:
    """Convert normalized output tokens ``(B, H*W, 128)`` to VAE latents ``(B, 32, 2H, 2W)``."""
    bsz = z_tokens.shape[0]
    shift, scale = _shift_scale(z_tokens.device, torch.float32)
    z = z_tokens.float() * scale + shift
    return (
        z.view(bsz, grid_h, grid_w, 2, 2, 32)
        .permute(0, 5, 1, 3, 2, 4)
        .reshape(bsz, 32, grid_h * 2, grid_w * 2)
    )


def patch_and_normalize_latent(z_mean: torch.Tensor) -> torch.Tensor:
    """Convert VAE latents ``(B, 32, 2H, 2W)`` to normalized output tokens ``(B, H*W, 128)``."""
    bsz, channels, lat_h, lat_w = z_mean.shape
    if channels != 32 or lat_h % 2 != 0 or lat_w % 2 != 0:
        raise ValueError(f"Expected (B, 32, 2H, 2W) latent, got {tuple(z_mean.shape)}")
    grid_h, grid_w = lat_h // 2, lat_w // 2
    shift, scale = _shift_scale(z_mean.device, torch.float32)
    tokens = (
        z_mean.float()
        .view(bsz, 32, grid_h, 2, grid_w, 2)
        .permute(0, 2, 4, 3, 5, 1)
        .reshape(bsz, grid_h * grid_w, 128)
    )
    return (tokens - shift) / scale


def normalize_and_pack_reference_latent(z_mean: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    """Normalize a reference VAE latent ``(1, 32, H_lat, W_lat)`` and pack 4x4 -> ``(N_ref, 512)``.

    ``H_lat`` and ``W_lat`` must be divisible by 4 (pixel sides divisible by 32).
    """
    bsz, channels, lat_h, lat_w = z_mean.shape
    if bsz != 1 or channels != 32 or lat_h % 4 != 0 or lat_w % 4 != 0:
        raise ValueError(f"Expected (1, 32, 4H, 4W) reference latent, got {tuple(z_mean.shape)}")
    shift, scale = _shift_scale(z_mean.device, torch.float32)
    shift_tile = shift.view(2, 2, 32).permute(2, 0, 1).unsqueeze(0)
    scale_tile = scale.view(2, 2, 32).permute(2, 0, 1).unsqueeze(0)
    shift_map = shift_tile.repeat(1, 1, lat_h // 2, lat_w // 2)
    scale_map = scale_tile.repeat(1, 1, lat_h // 2, lat_w // 2)
    z_norm = (z_mean.float() - shift_map) / scale_map
    grid_h, grid_w = lat_h // 4, lat_w // 4
    tokens = (
        z_norm.view(1, 32, grid_h, 4, grid_w, 4)
        .permute(0, 2, 4, 3, 5, 1)
        .reshape(grid_h * grid_w, 512)
    )
    return tokens, (grid_h, grid_w)


# ---------------------------------------------------------------------------
# 3D MRoPE position builders
# ---------------------------------------------------------------------------

def reference_position_ids(
    ref_grids: list[tuple[int, int]],
    start_position: int,
    *,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Compute ``(3, total_ref_tokens)`` MRoPE positions for reference images."""
    if not ref_grids:
        return torch.empty((3, 0), dtype=torch.long, device=device)
    chunks: list[torch.Tensor] = []
    next_start = 0
    for grid_h, grid_w in ref_grids:
        offset = next_start + 1
        next_start = offset + max(grid_h, grid_w)
        t_pos = torch.full((grid_h * grid_w,), offset, dtype=torch.long, device=device)
        h_pos = (
            torch.arange(grid_h, dtype=torch.long, device=device)
            .unsqueeze(1)
            .expand(grid_h, grid_w)
            .reshape(-1)
            + offset
        )
        w_pos = (
            torch.arange(grid_w, dtype=torch.long, device=device)
            .unsqueeze(0)
            .expand(grid_h, grid_w)
            .reshape(-1)
            + offset
        )
        chunks.append(torch.stack((t_pos, h_pos, w_pos), dim=0))
    pos = torch.cat(chunks, dim=1)
    return pos - int(pos.min().item()) + int(start_position)


def build_sequence_positions(
    num_text: int,
    ref_grids: list[tuple[int, int]],
    grid_h: int,
    grid_w: int,
    *,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build ``(3, 1, L_total)`` MRoPE positions for ``[text, refs..., output]``."""
    text_pos = (
        torch.arange(num_text, dtype=torch.long, device=device)
        .unsqueeze(0)
        .expand(3, num_text)
    )
    ref_pos = reference_position_ids(ref_grids, start_position=num_text, device=device)
    out_t = torch.full((grid_h * grid_w,), IMAGE_POSITION_OFFSET, dtype=torch.long, device=device)
    out_h = (
        torch.arange(grid_h, dtype=torch.long, device=device)
        .unsqueeze(1)
        .expand(grid_h, grid_w)
        .reshape(-1)
        + IMAGE_POSITION_OFFSET
    )
    out_w = (
        torch.arange(grid_w, dtype=torch.long, device=device)
        .unsqueeze(0)
        .expand(grid_h, grid_w)
        .reshape(-1)
        + IMAGE_POSITION_OFFSET
    )
    out_pos = torch.stack((out_t, out_h, out_w), dim=0)
    return torch.cat((text_pos, ref_pos, out_pos), dim=1).unsqueeze(1)


# ---------------------------------------------------------------------------
# Logit-normal resolution-shifted schedule
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LogitNormalSchedule:
    """Resolution-shifted logit-normal time schedule (``t=0`` noise -> ``t=1`` clean)."""

    mean: float
    std: float
    t_min: float = DEFAULT_T_MIN
    t_max: float = DEFAULT_T_MAX

    def __call__(self, u: np.ndarray | float) -> np.ndarray:
        u_arr = np.asarray(u, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            raw = 1.0 - expit(self.mean + self.std * ndtri(u_arr))
        clamped = np.clip(raw, self.t_min, self.t_max)
        # Preserve exact endpoints u=0 -> t=1 (or clamped) / u=1 -> t=0 when used on intervals
        # Matches ideogram4/scheduler.py: clip after 1 - expit(mean + std * ndtri(u)).
        return clamped.astype(np.float32)


def get_schedule_for_resolution(
    height: int,
    width: int,
    *,
    mu: float = DEFAULT_MU,
    std: float = DEFAULT_STD,
    alpha: float = DEFAULT_ALPHA,
) -> LogitNormalSchedule:
    area_ratio = float(height * width) / (512.0 * 512.0)
    mean = float(mu) + float(alpha) * math.log(max(area_ratio, 1e-6))
    return LogitNormalSchedule(mean=mean, std=float(std))


def compute_schedule_steps(
    height: int,
    width: int,
    num_steps: int,
    *,
    mu: float = DEFAULT_MU,
    std: float = DEFAULT_STD,
    alpha: float = DEFAULT_ALPHA,
    denoise: float = 1.0,
) -> tuple[list[tuple[float, float]], float]:
    """Return ``([(t_curr, t_next), ...], t_start)`` for Euler integration.

    ``t`` progresses from near ``0`` (noise) toward near ``1`` (clean data):
    at each step, ``z = z + v * (t_next - t_curr)``.
    For ``denoise < 1.0`` the schedule is stretched to ``num_steps / denoise``
    steps and integration runs its final ``num_steps`` steps from ``t_start``
    (:func:`imago.sampling.executed_sigmas`), so a step count means the same
    work on every model.
    """
    if float(denoise) <= 0.0:
        return [], 1.0
    total = num_steps if denoise >= 1.0 else max(num_steps, int(num_steps / float(denoise)))
    schedule = get_schedule_for_resolution(height, width, mu=mu, std=std, alpha=alpha)
    u = np.linspace(0.0, 1.0, total + 1, dtype=np.float64)
    ts = [float(v) for v in schedule(u)]
    # LogSNR clamp leaves ~6e-4 residual noise at u=0; force full denoise on the final step.
    ts[0] = 1.0
    # In Ideogram 4.6: u=1 -> t≈0 (noise), u=0 -> t=1 (clean).
    # Full loop runs i = num_steps - 1 down to 0: t_curr = ts[i + 1], t_next = ts[i].
    pairs = [(ts[i + 1], ts[i]) for i in range(num_steps - 1, -1, -1)]
    return pairs, ts[num_steps]


# ---------------------------------------------------------------------------
# Snapback (preserves untouched pixels during single-image edits)
# ---------------------------------------------------------------------------

def diff_snapback(
    source_bhwc: torch.Tensor,
    edited_bhwc: torch.Tensor,
    *,
    change_threshold: float = 15.0,
    blur: float = 8.0,
    feather: float = 60.0,
    shade_match: bool = True,
) -> torch.Tensor:
    """Blend unchanged pixels from ``source_bhwc`` back into ``edited_bhwc``.

    Matches Ideogram 4.6 diff snapback: mean RGB difference on the 0-255 scale,
    Gaussian smoothing, Euclidean distance transform + cubic smoothstep feather,
    and optional CIE LAB shade matching across the transition ring.
    Inputs are BHWC float32 tensors in ``[0, 1]``.
    """
    import cv2

    if source_bhwc.shape[1:] != edited_bhwc.shape[1:]:
        return edited_bhwc

    ref_np = source_bhwc[0].detach().cpu().float().clamp(0.0, 1.0).numpy()
    ref_lab = cv2.cvtColor(ref_np, cv2.COLOR_RGB2LAB) if shade_match else None

    out_frames: list[torch.Tensor] = []
    for idx in range(edited_bhwc.shape[0]):
        ed_np = edited_bhwc[idx].detach().cpu().float().clamp(0.0, 1.0).numpy()
        diff = np.abs(ed_np - ref_np).mean(axis=-1) * 255.0
        if blur > 0:
            k = int(round(blur * 8 + 1)) | 1
            diff = cv2.GaussianBlur(
                diff.astype(np.float32),
                (k, k),
                sigmaX=blur,
                sigmaY=blur,
                borderType=cv2.BORDER_REFLECT,
            )
        core = diff >= change_threshold
        if not np.any(core):
            out_frames.append(torch.from_numpy(ref_np.copy()))
            continue
        dist = distance_transform_edt(~core).astype(np.float32)
        if feather > 0:
            alpha = np.clip(1.0 - dist / float(feather), 0.0, 1.0)
            alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        else:
            alpha = core.astype(np.float32)
        frame = ed_np
        if shade_match and ref_lab is not None:
            ring = (dist > 0.0) & (dist <= max(round(feather), 1))
            if int(ring.sum()) > 50:
                ed_lab = cv2.cvtColor(ed_np, cv2.COLOR_RGB2LAB)
                shift = (ref_lab - ed_lab)[ring].mean(axis=0)
                frame = np.clip(
                    cv2.cvtColor(ed_lab + shift[None, None, :], cv2.COLOR_LAB2RGB),
                    0.0,
                    1.0,
                )
        blended = ref_np * (1.0 - alpha[..., None]) + frame * alpha[..., None]
        out_frames.append(torch.from_numpy(blended.astype(np.float32)))
    return torch.stack(out_frames, dim=0).to(device=edited_bhwc.device, dtype=edited_bhwc.dtype)
