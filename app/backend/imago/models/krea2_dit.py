"""Krea 2 (K2) single-stream MMDiT.

The architecture follows the official implementation
(https://github.com/krea-ai/krea-2, ``mmdit.py``): no attention mask, no
sequence padding, 3-axis RoPE, and a 12-layer Qwen3-VL text-fusion adapter.

Checkpoint layout (``model.diffusion_model.*`` keys of e.g.
``moodyKrea2Mix_v50BF16.safetensors``) is loaded verbatim - the module names here match
the checkpoint names exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from ..int8 import (
    ConvRotInt8Linear,
    device_supports_int8_attention,
    fuse_parallel_linears,
    int8_attention,
    quantize_turbo,
)
from ..native_fp8 import NativeFP8Linear, linear_group


# Prompt adherence: activation shaping of the stacked text taps before the
# text-fusion adapter. Third-party provenance and licenses are recorded in
# THIRD_PARTY_NOTICES.md.

#: Gains for 24 equal chunks of the stacked taps (12 layers x hidden).
PROMPT_ADHERENCE_PROFILE_12 = (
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
PROMPT_ADHERENCE_CHUNK_PROFILE = (
    PROMPT_ADHERENCE_PROFILE_12 + PROMPT_ADHERENCE_PROFILE_12
)


def enhanced_text_context(
    txtfusion: nn.Module,
    txtmlp: nn.Module,
    context: Tensor,
    *,
    strength: float,
    text_scale: float,
    chunk_profile: tuple[float, ...] = PROMPT_ADHERENCE_CHUNK_PROFILE,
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


@dataclass(frozen=True)
class ReferenceAttentionBias:
    """A reference-key bias applied only to the trailing target queries."""

    target_start: int
    key_bias: Tensor


def reference_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    bias: ReferenceAttentionBias,
) -> Tensor:
    prefix = F.scaled_dot_product_attention(
        q[:, :, :bias.target_start], k, v,
        enable_gqa=q.shape[1] != k.shape[1],
    )
    batch, heads, _, dim = q.shape
    kvheads = k.shape[1]
    groups = heads // kvheads
    target_q = q[:, :, bias.target_start:]
    # Broadcast K/V within each KV-head group without materializing repeats.
    # Equal head counts also keep masked memory-efficient SDPA eligible.
    target = F.scaled_dot_product_attention(
        target_q.reshape(batch * kvheads, groups, target_q.shape[2], dim),
        k.reshape(batch * kvheads, 1, k.shape[2], dim).expand(-1, groups, -1, -1),
        v.reshape(batch * kvheads, 1, v.shape[2], v.shape[3]).expand(-1, groups, -1, -1),
        attn_mask=bias.key_bias,
    ).reshape(batch, heads, target_q.shape[2], v.shape[3])
    return torch.cat((prefix, target), dim=2)


@dataclass
class Krea2Config:
    features: int = 6144
    tdim: int = 256
    txtdim: int = 2560
    heads: int = 48
    kvheads: int = 12
    multiplier: int = 4
    layers: int = 28
    patch: int = 2
    channels: int = 16
    bias: bool = False
    theta: float = 1e3
    txtlayers: int = 12
    txtheads: int = 20
    txtkvheads: int = 20

    @classmethod
    def from_state_dict(cls, sd: dict[str, Tensor]) -> "Krea2Config":
        """Infer architecture dimensions from checkpoint tensors."""
        head_dim = 128
        first_w = sd["first.weight"]
        patch = 2
        layers = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
        return cls(
            features=first_w.shape[0],
            channels=first_w.shape[1] // (patch * patch),
            patch=patch,
            layers=layers,
            heads=sd["blocks.0.attn.wq.weight"].shape[0] // head_dim,
            kvheads=sd["blocks.0.attn.wk.weight"].shape[0] // head_dim,
            txtlayers=sd["txtfusion.projector.weight"].shape[1],
            txtdim=sd["txtfusion.layerwise_blocks.0.prenorm.scale"].shape[0],
        )


def rope(pos: Tensor, dim: int, theta: float) -> Tensor:
    scale = torch.arange(0, dim, 2, dtype=torch.float64, device=pos.device) / dim
    omega = 1.0 / (theta**scale)
    out = torch.einsum("...n,d->...nd", pos.float(), omega.float())
    out = torch.stack([out.cos(), -out.sin(), out.sin(), out.cos()], dim=-1)
    return out.reshape(*out.shape[:-1], 2, 2).float()


def apply_rope(xq: Tensor, xk: Tensor, freqs: Tensor) -> tuple[Tensor, Tensor]:
    xq_ = xq.float().reshape(*xq.shape[:-1], -1, 1, 2)
    xk_ = xk.float().reshape(*xk.shape[:-1], -1, 1, 2)
    xq_out = freqs[..., 0] * xq_[..., 0] + freqs[..., 1] * xq_[..., 1]
    xk_out = freqs[..., 0] * xk_[..., 0] + freqs[..., 1] * xk_[..., 1]
    return xq_out.reshape(*xq.shape).type_as(xq), xk_out.reshape(*xk.shape).type_as(xk)


class EmbedND(nn.Module):
    def __init__(self, theta: float, axes_dim: list[int]):
        super().__init__()
        self.theta = theta
        self.axes_dim = axes_dim

    def forward(self, ids: Tensor) -> Tensor:
        emb = torch.cat(
            [rope(ids[..., i], self.axes_dim[i], self.theta) for i in range(ids.shape[-1])],
            dim=-3,
        )
        return emb.unsqueeze(1)


def image_position_ids(
    batch_size: int,
    frame: int,
    height: int,
    width: int,
    device: torch.device | str,
    offset: tuple[float, float] = (0.0, 0.0),
) -> Tensor:
    """``(batch, height * width, 3)`` RoPE positions of an image's token grid:
    ``(frame, row, column)``, rows and columns shifted by ``offset``."""
    ids = torch.zeros(height, width, 3, device=device, dtype=torch.float32)
    ids[..., 0] = frame
    ids[..., 1] = (torch.arange(height, device=device, dtype=torch.float32) + offset[0])[:, None]
    ids[..., 2] = (torch.arange(width, device=device, dtype=torch.float32) + offset[1])[None, :]
    return ids.reshape(1, height * width, 3).expand(batch_size, -1, -1)


def timestep_embedding(t: Tensor, dim: int, max_period: float = 1e4, time_factor: float = 1e3) -> Tensor:
    t = time_factor * t
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half
    )
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    return emb.to(t.dtype) if torch.is_floating_point(t) else emb


class RMSNorm(nn.Module):
    """RMSNorm with the reference ``(1 + scale)`` weight convention."""

    def __init__(self, features: int, eps: float = 1e-5):
        super().__init__()
        self.features = features
        self.eps = eps
        self.scale = nn.Parameter(torch.zeros(features))

    def forward(self, x: Tensor) -> Tensor:
        dtype = x.dtype
        weight = self.scale.to(device=x.device, dtype=torch.float32) + 1.0
        return F.rms_norm(x.float(), (x.shape[-1],), weight=weight, eps=self.eps).to(dtype)


class QKNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.qnorm = RMSNorm(dim)
        self.knorm = RMSNorm(dim)

    def forward(self, q: Tensor, k: Tensor) -> tuple[Tensor, Tensor]:
        return self.qnorm(q), self.knorm(k)


class SwiGLU(nn.Module):
    def __init__(self, features: int, multiplier: int, bias: bool = False, multiple: int = 128):
        super().__init__()
        mlpdim = int(2 * features / 3) * multiplier
        mlpdim = multiple * ((mlpdim + multiple - 1) // multiple)
        self.mlpdim = mlpdim
        self.gate = nn.Linear(features, mlpdim, bias=bias)
        self.up = nn.Linear(features, mlpdim, bias=bias)
        self.down = nn.Linear(mlpdim, features, bias=bias)
        self._fused_gate_up: nn.Module | None = None
        self._fused_swiglu_down: bool = False

    def fuse_projections(self) -> bool:
        if self._fused_gate_up is None and self.gate is not None and self.up is not None:
            fused = fuse_parallel_linears((self.gate, self.up))
            if fused is not None:
                self._fused_gate_up = fused
                self.gate = None  # type: ignore[assignment]
                self.up = None  # type: ignore[assignment]
        self._fused_swiglu_down = (
            self._fused_gate_up is not None
            and isinstance(self.down, ConvRotInt8Linear)
            and len(self.down.adapters) == 0
            and self.down.convrot
            and self.down.group_size > 0
            and self.down.in_features % self.down.group_size == 0
        )
        return self._fused_gate_up is not None

    def forward(self, x: Tensor) -> Tensor:
        if self._fused_gate_up is not None:
            gate_up = self._fused_gate_up(x)
            if self._fused_swiglu_down:
                return self.down(gate_up, input_act="swiglu")
            gate, up = gate_up.chunk(2, dim=-1)
            return self.down(F.silu(gate).mul_(up))
        if (
            isinstance(self.gate, NativeFP8Linear)
            and isinstance(self.up, NativeFP8Linear)
            and self.gate.input_dtype == self.up.input_dtype
            and self.gate.in_features == self.up.in_features
        ):
            prepared = self.gate.quantize_inputs(x)
            gate = F.silu(self.gate(x, quantized_inputs=prepared))
            gate.mul_(self.up(x, quantized_inputs=prepared))
            del prepared
            return self.down(gate)
        return self.down(F.silu(self.gate(x)).mul_(self.up(x)))


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, kvheads: int | None = None, bias: bool = False):
        super().__init__()
        self.heads = heads
        self.kvheads = kvheads if kvheads is not None else heads
        self.headdim = dim // self.heads
        self.wq = nn.Linear(dim, self.headdim * self.heads, bias=bias)
        self.wk = nn.Linear(dim, self.headdim * self.kvheads, bias=bias)
        self.wv = nn.Linear(dim, self.headdim * self.kvheads, bias=bias)
        self.gate = nn.Linear(dim, dim, bias=bias)
        self.qknorm = QKNorm(self.headdim)
        self.wo = nn.Linear(dim, dim, bias=bias)
        self._fused_qkvg: nn.Module | None = None
        self._qkvg_splits: tuple[int, int, int, int] = (
            self.headdim * self.heads,
            self.headdim * self.kvheads,
            self.headdim * self.kvheads,
            dim,
        )
        self._use_int8_attention: bool = False

    def fuse_projections(self) -> bool:
        if self._fused_qkvg is not None:
            return True
        if (
            self.wq is None
            or self.wk is None
            or self.wv is None
            or self.gate is None
        ):
            return False
        layers = (self.wq, self.wk, self.wv, self.gate)
        fused = fuse_parallel_linears(layers)
        if fused is None:
            return False
        self._fused_qkvg = fused
        self.wq = None  # type: ignore[assignment]
        self.wk = None  # type: ignore[assignment]
        self.wv = None  # type: ignore[assignment]
        self.gate = None  # type: ignore[assignment]
        return True

    def forward(
        self,
        x: Tensor,
        freqs: Tensor | None = None,
        attention_bias: Tensor | ReferenceAttentionBias | None = None,
    ) -> Tensor:
        if self._fused_qkvg is not None:
            q, k, v, gate = self._fused_qkvg(x).split(self._qkvg_splits, dim=-1)
        else:
            q, k, v, gate = linear_group(x, (self.wq, self.wk, self.wv, self.gate))
        q = rearrange(q, "B L (H D) -> B H L D", H=self.heads)
        k = rearrange(k, "B L (H D) -> B H L D", H=self.kvheads)
        v = rearrange(v, "B L (H D) -> B H L D", H=self.kvheads)
        q, k = self.qknorm(q, k)
        if freqs is not None:
            q, k = apply_rope(q, k, freqs)
        if isinstance(attention_bias, ReferenceAttentionBias):
            out = reference_attention(q, k, v, attention_bias)
        elif (
            self._use_int8_attention
            and attention_bias is None
            and q.is_cuda
            and q.dtype in (torch.bfloat16, torch.float16)
            and self.headdim in (64, 128)
        ):
            out = int8_attention(q, k, v)
        else:
            options = {"enable_gqa": self.kvheads != self.heads}
            if attention_bias is not None:
                options["attn_mask"] = attention_bias
            out = F.scaled_dot_product_attention(
                q, k, v, **options,
            )
        out = rearrange(out, "B H L D -> B L (H D)")
        return self.wo(out * F.sigmoid(gate))


class SimpleModulation(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.lin = nn.Parameter(torch.zeros(2, dim))

    def forward(self, vec: Tensor) -> tuple[Tensor, Tensor]:
        out = vec + self.lin.to(dtype=vec.dtype, device=vec.device).unsqueeze(0)
        scale, shift = out.chunk(2, dim=1)
        return scale, shift


class DoubleSharedModulation(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.lin = nn.Parameter(torch.zeros(6 * dim))

    def forward(self, vec: Tensor):
        return (vec + self.lin.to(dtype=vec.dtype, device=vec.device)).chunk(6, dim=-1)


class TextFusionBlock(nn.Module):
    def __init__(self, features, heads, multiplier, bias=False, kvheads=None):
        super().__init__()
        self.prenorm = RMSNorm(features)
        self.postnorm = RMSNorm(features)
        self.attn = Attention(features, heads, kvheads=kvheads, bias=bias)
        self.mlp = SwiGLU(features, multiplier, bias)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.prenorm(x))
        x = x + self.mlp(self.postnorm(x))
        return x


class TextFusionTransformer(nn.Module):
    """Fuses the 12 tapped Qwen3-VL hidden-state layers into a single token stream."""

    def __init__(self, num_txt_layers, txt_dim, heads, multiplier, bias=False, kvheads=None):
        super().__init__()
        self.layerwise_blocks = nn.ModuleList(
            [TextFusionBlock(txt_dim, heads, multiplier, bias, kvheads) for _ in range(2)]
        )
        self.projector = nn.Linear(num_txt_layers, 1, bias=False)
        self.refiner_blocks = nn.ModuleList(
            [TextFusionBlock(txt_dim, heads, multiplier, bias, kvheads) for _ in range(2)]
        )

    def forward(self, x: Tensor) -> Tensor:
        b, l, n, d = x.shape
        x = x.reshape(b * l, n, d)
        for block in self.layerwise_blocks:
            x = block(x.contiguous())
        x = rearrange(x, "(b l) n d -> b l d n", b=b, l=l)
        x = self.projector(x).squeeze(-1)
        for block in self.refiner_blocks:
            x = block(x)
        return x


class SingleStreamBlock(nn.Module):
    def __init__(self, features, heads, multiplier, bias=False, kvheads=None):
        super().__init__()
        self.mod = DoubleSharedModulation(features)
        self.prenorm = RMSNorm(features)
        self.postnorm = RMSNorm(features)
        self.attn = Attention(features, heads, kvheads=kvheads, bias=bias)
        self.mlp = SwiGLU(features, multiplier, bias)

    def forward(
        self,
        x: Tensor,
        vec: Tensor,
        freqs: Tensor,
        attention_bias: Tensor | ReferenceAttentionBias | None = None,
    ) -> Tensor:
        prescale, preshift, pregate, postscale, postshift, postgate = self.mod(vec)
        x = x + pregate * self.attn(
            (1 + prescale) * self.prenorm(x) + preshift,
            freqs,
            attention_bias,
        )
        x = x + postgate * self.mlp((1 + postscale) * self.postnorm(x) + postshift)
        return x


class LastLayer(nn.Module):
    def __init__(self, features, patch, channels):
        super().__init__()
        self.norm = RMSNorm(features)
        self.linear = nn.Linear(features, patch * patch * channels, bias=True)
        self.modulation = SimpleModulation(features)

    def forward(self, x: Tensor, tvec: Tensor) -> Tensor:
        scale, shift = self.modulation(tvec)
        x = (1 + scale) * self.norm(x) + shift
        return self.linear(x)


class SingleStreamDiT(nn.Module):
    def __init__(self, config: Krea2Config):
        super().__init__()
        self.config = config
        c = config
        headdim = c.features // c.heads
        axes = [headdim - 12 * (headdim // 16), 6 * (headdim // 16), 6 * (headdim // 16)]
        assert sum(axes) == headdim, f"axes {axes} sum != headdim {headdim}"
        self.pe_embedder = EmbedND(theta=int(c.theta), axes_dim=axes)

        self.first = nn.Linear(c.channels * c.patch**2, c.features, bias=True)
        self.blocks = nn.ModuleList(
            [
                SingleStreamBlock(c.features, c.heads, c.multiplier, c.bias, c.kvheads)
                for _ in range(c.layers)
            ]
        )
        self.tmlp = nn.Sequential(
            nn.Linear(c.tdim, c.features),
            nn.GELU(approximate="tanh"),
            nn.Linear(c.features, c.features),
        )
        self.txtfusion = TextFusionTransformer(
            c.txtlayers, c.txtdim, c.txtheads, c.multiplier, c.bias, c.txtkvheads
        )
        self.txtmlp = nn.Sequential(
            RMSNorm(c.txtdim),
            nn.Linear(c.txtdim, c.features),
            nn.GELU(approximate="tanh"),
            nn.Linear(c.features, c.features),
        )
        self.last = LastLayer(c.features, c.patch, c.channels)
        self.tproj = nn.Sequential(
            nn.GELU(approximate="tanh"), nn.Linear(c.features, c.features * 6)
        )

    def optimize_for_inference(self, *, int8_turbo: bool = False) -> None:
        """Fuse parallel block projections and optionally enable INT8 Turbo."""
        if int8_turbo:
            param = next(self.parameters(), None)
            if param is None:
                param = next(self.buffers(), None)
            if param is not None and param.is_cuda:
                compute_dtype = self.first.weight.dtype
                quantize_turbo(self, self.blocks, param.device, compute_dtype, label="Krea 2")
                if device_supports_int8_attention(param.device, compute_dtype):
                    for block in self.blocks:
                        block.attn._use_int8_attention = True

        for block in self.blocks:
            block.attn.fuse_projections()
            block.mlp.fuse_projections()

    def process_img(
        self,
        x: Tensor,
        padding_mode: str = "circular",
    ) -> tuple[Tensor, int, int]:
        patch = self.config.patch
        pad_h = (patch - x.shape[-2] % patch) % patch
        pad_w = (patch - x.shape[-1] % patch) % patch
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode=padding_mode)
        h, w = x.shape[-2] // patch, x.shape[-1] // patch
        img = rearrange(x, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch, pw=patch)
        return img, h, w

    def prepare_context(
        self,
        context: Tensor,
        batch_size: int,
        prompt_adherence_strength: float = 0.0,
        prompt_adherence_text_scale: float = 1.0,
    ) -> Tensor:
        """Fuse prompt features once for all denoising steps at this batch size."""
        context_batch, seq, fused = context.shape
        if context_batch not in (1, batch_size):
            raise ValueError(
                f"conditioning batch {context_batch} cannot drive latent batch {batch_size}"
            )
        expected = self.config.txtlayers * self.config.txtdim
        if fused != expected:
            raise ValueError(
                f"Krea2 expects conditioning with {self.config.txtlayers}x{self.config.txtdim}"
                f"={expected} features, got {fused}."
            )
        context = context.reshape(
            context_batch, seq, self.config.txtlayers, self.config.txtdim
        )
        context = enhanced_text_context(
            self.txtfusion,
            self.txtmlp,
            context,
            strength=prompt_adherence_strength,
            text_scale=prompt_adherence_text_scale,
        )
        if context_batch == 1 and batch_size != 1:
            context = context.expand(batch_size, -1, -1)
        return context

    def prepare_frequencies(
        self,
        batch_size: int,
        latent_height: int,
        latent_width: int,
        text_length: int,
        device: torch.device | str,
    ) -> Tensor:
        """Build resolution-dependent RoPE frequencies once per sampling call."""
        patch = self.config.patch
        h = (latent_height + patch - 1) // patch
        w = (latent_width + patch - 1) // patch
        imgpos = image_position_ids(batch_size, 0, h, w, device)
        txtpos = torch.zeros(
            batch_size,
            text_length,
            3,
            device=device,
            dtype=torch.float32,
        )
        return self.pe_embedder(torch.cat((txtpos, imgpos), dim=1))

    def forward(
        self,
        x: Tensor,
        timesteps: Tensor,
        context: Tensor,
        *,
        context_is_prepared: bool = False,
        freqs: Tensor | None = None,
    ) -> Tensor:
        """x: (B, C, H, W) latent; context: (B, seq, txtlayers*txtdim); timesteps: (B,)."""
        bs, _, h_orig, w_orig = x.shape

        img, h_, w_ = self.process_img(x)
        img_tokens = img.shape[1]
        img = self.first(img)

        t = self.embed_time(timesteps, img.dtype)
        tvec = self.tproj(t)

        if context_is_prepared:
            if context.shape[0] != bs or context.shape[-1] != self.config.features:
                raise ValueError(
                    "prepared conditioning must match the latent batch and model width"
                )
        else:
            context = self.prepare_context(context, bs)

        txtlen = context.shape[1]

        combined = torch.cat((context, img), dim=1)
        del context, img
        if freqs is None:
            freqs = self.prepare_frequencies(
                bs,
                h_orig,
                w_orig,
                txtlen,
                combined.device,
            )

        for block in self.blocks:
            combined = block(
                combined,
                tvec,
                freqs,
            )

        final = self.last(combined, t)
        del combined
        return self.unpatchify(final[:, txtlen : txtlen + img_tokens, :], h_, w_, h_orig, w_orig)

    def embed_time(self, timesteps: Tensor, dtype: torch.dtype) -> Tensor:
        """The timestep embedding every token stream conditions on."""
        return self.tmlp(timestep_embedding(timesteps, self.config.tdim).unsqueeze(1).to(dtype))

    def unpatchify(
        self, tokens: Tensor, grid_height: int, grid_width: int, height: int, width: int,
    ) -> Tensor:
        """Output tokens of one image back to its ``(B, C, height, width)`` latent."""
        patch = self.config.patch
        latent = rearrange(
            tokens,
            "b (h w) (c ph pw) -> b c (h ph) (w pw)",
            h=grid_height,
            w=grid_width,
            ph=patch,
            pw=patch,
            c=self.config.channels,
        )
        return latent[:, :, :height, :width]
