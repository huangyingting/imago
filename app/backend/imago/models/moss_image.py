# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 OpenMOSS Team.
"""Native MOSS-Image DiT, adapted from the official release.

Reference: OpenMOSS-Team/MOSS-Image-SFT, revision
fc5de0d56fc910cbca6f6625a70f5f582b26deb1, pipeline_moss_image.py.
Changes: local module names, typed inputs, tensor output, and standalone schedule.
"""

from __future__ import annotations

import torch
import diffusers  # Initialize the lazy package before any concurrent submodule import.
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin
from torch import Tensor, nn
from torch.nn import functional as F

from ..int8 import (
    ConvRotInt8Linear,
    device_supports_int8_attention,
    fuse_convrot_int8_linears,
    int8_attention,
)


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        return y.to(x.dtype) * self.weight


def situ(hidden: Tensor, gate: Tensor) -> Tensor:
    return (4 * torch.tanh(gate / 4) * torch.sigmoid(gate)) * (25 * torch.tanh(hidden / 25))


def rotate(x: Tensor, rope: Tensor) -> Tensor:
    sin, cos = rope.chunk(2, -1)
    sin, cos = torch.cat((sin, sin), -1).unsqueeze(-2), torch.cat((cos, cos), -1).unsqueeze(-2)
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    rope: Tensor,
    heads: int,
    *,
    use_int8_attention: bool = False,
) -> Tensor:
    shape = (*q.shape[:2], heads, q.shape[-1] // heads)
    q = rotate(q.reshape(shape), rope).transpose(1, 2).to(v.dtype)
    k = rotate(k.reshape(shape), rope).transpose(1, 2).to(v.dtype)
    v = v.reshape(shape).transpose(1, 2)
    if (
        use_int8_attention
        and q.is_cuda
        and v.dtype in (torch.bfloat16, torch.float16)
        and q.shape[-1] in (64, 128)
    ):
        out = int8_attention(q, k, v)
    else:
        out = F.scaled_dot_product_attention(q, k, v)
    return out.transpose(1, 2).flatten(2)


def _fuse_plain_linears(layers: tuple[nn.Linear, ...]) -> nn.Linear | None:
    first = layers[0]
    if any(
        type(layer) is not nn.Linear
        or layer.bias is not None
        or layer.in_features != first.in_features
        or layer.weight.dtype != first.weight.dtype
        or layer.weight.device != first.weight.device
        or hasattr(layer, "_moss_adapters")
        or bool(layer._forward_hooks)
        for layer in layers
    ):
        return None
    fused_weight = torch.cat([layer.weight.detach() for layer in layers], dim=0).contiguous()
    fused = nn.Linear(
        first.in_features,
        fused_weight.shape[0],
        bias=False,
        device=first.weight.device,
        dtype=first.weight.dtype,
    )
    fused.weight = nn.Parameter(fused_weight, requires_grad=False)
    return fused


class TextBlock(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.q_norm, self.k_norm = RMSNorm(dim // heads), RMSNorm(dim // heads)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ffn_gate, self.ffn_up = nn.Linear(dim, ffn_dim), nn.Linear(dim, ffn_dim)
        self.ffn_down = nn.Linear(ffn_dim, dim)

    def forward(self, x: Tensor, rope: Tensor) -> Tensor:
        q, k, v = self.qkv(self.norm1(x)).chunk(3, -1)
        q = self.q_norm(q.unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(k.unflatten(-1, (self.heads, -1))).flatten(2)
        x = x + self.proj(attention(q, k, v, rope, self.heads))
        y = self.norm2(x)
        return x + self.ffn_down(situ(self.ffn_up(y), self.ffn_gate(y)))


class TextProjection(nn.Module):
    def __init__(self, text_dim: int, dim: int, ffn_dim: int, heads: int):
        super().__init__()
        self.proj = nn.Linear(text_dim, dim)
        self.blocks = nn.ModuleList([TextBlock(dim, ffn_dim, heads) for _ in range(2)])

    def forward(self, x: Tensor, rope: Tensor) -> Tensor:
        x = self.proj(x.to(self.blocks[0].norm1.weight.dtype))
        for block in self.blocks:
            x = block(x, rope)
        return x


class Block(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.q_norm, self.k_norm = RMSNorm(dim // heads), RMSNorm(dim // heads)
        self.proj = nn.ModuleDict({
            name: nn.Linear(dim, dim, bias=False) for name in ("q", "k", "v", "o")
        })
        self.proj["ffn_up_gate"] = nn.Linear(dim, 2 * ffn_dim, bias=False)
        self.proj["ffn_down"] = nn.Linear(ffn_dim, dim, bias=False)
        self._qkv_fused: nn.Module | None = None
        self._use_int8_attention: bool = False

    def fuse_projections(self) -> bool:
        if self._qkv_fused is not None:
            return True
        if not all(name in self.proj for name in ("q", "k", "v")):
            return False
        layers = (self.proj["q"], self.proj["k"], self.proj["v"])
        if any(hasattr(layer, "_moss_adapters") or bool(layer._forward_hooks) for layer in layers):
            return False
        fused: nn.Module | None = None
        if all(isinstance(layer, ConvRotInt8Linear) for layer in layers):
            fused = fuse_convrot_int8_linears(layers)  # type: ignore[arg-type]
        elif all(type(layer) is nn.Linear for layer in layers):
            fused = _fuse_plain_linears(layers)  # type: ignore[arg-type]
        if fused is None:
            return False
        self._qkv_fused = fused
        del self.proj["q"]
        del self.proj["k"]
        del self.proj["v"]
        return True

    def forward(self, x: Tensor, rope: Tensor, modulation: Tensor) -> Tensor:
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
        y = self.norm1(x) * (1 + scale_a[:, None]) + shift_a[:, None]
        y = y.to(self.norm1.weight.dtype)
        if self._qkv_fused is not None:
            q_raw, k_raw, v_raw = self._qkv_fused(y).chunk(3, dim=-1)
        else:
            q_raw, k_raw, v_raw = self.proj["q"](y), self.proj["k"](y), self.proj["v"](y)
        q = self.q_norm(q_raw.unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(k_raw.unflatten(-1, (self.heads, -1))).flatten(2)
        x = x + self.proj["o"](
            attention(q, k, v_raw, rope, self.heads, use_int8_attention=self._use_int8_attention)
        ) * gate_a[:, None]
        y = self.norm2(x) * (1 + scale_f[:, None]) + shift_f[:, None]
        hidden, gate = self.proj["ffn_up_gate"](y.to(self.norm2.weight.dtype)).chunk(2, -1)
        return x + self.proj["ffn_down"](situ(hidden, gate)) * gate_f[:, None]


class RoPE(nn.Module):
    def __init__(self, head_dim: int, base: float):
        super().__init__()
        self.num_bands, self.base = head_dim // 8, base
        self.register_buffer("bands", self._default_bands(torch.device("cpu")))
        self._cache: dict[tuple[int, int, int, torch.device, torch.dtype], Tensor] = {}

    def _default_bands(self, device: torch.device) -> Tensor:
        exponent = torch.arange(self.num_bands, device="cpu", dtype=torch.float32) / self.num_bands
        return (1 / (self.base ** exponent)).to(device)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self.bands = self._default_bands(self.bands.device)
        self._cache.clear()
        return self

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self.bands = self._default_bands(self.bands.device)
        self._cache.clear()

    def forward(
        self,
        height: int,
        width: int,
        text_length: int,
        device: torch.device,
        *,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        out_dtype = dtype or torch.float32
        key = (height, width, text_length, device, out_dtype)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        if self.bands.dtype != torch.float32:
            self.bands = self._default_bands(device)
        h, w = torch.meshgrid(
            torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij",
        )
        image = torch.stack((torch.zeros_like(h), torch.full_like(h, text_length), h, w), -1).flatten(0, 1).float()
        image[:, 2] -= (height - 1) / 2
        image[:, 3] -= (width - 1) / 2
        text = torch.zeros(text_length, 4, device=device, dtype=torch.float32)
        text[:, 1] = torch.arange(text_length, device=device)
        phase = torch.cat((image, text), 0).unsqueeze(-1) * self.bands
        rope = torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).unsqueeze(0).to(out_dtype)
        if len(self._cache) >= 8:
            self._cache.clear()
        self._cache[key] = rope
        return rope


class MOSSImageTransformer(ModelMixin, ConfigMixin):
    _keep_in_fp32_modules = ["rope"]

    @register_to_config
    def __init__(
        self, dim=3072, ffn_dim=8192, num_heads=24, num_layers=42,
        text_dim=4096, freq_dim=256, latent_channels=128, rope_base=10000.0,
    ):
        super().__init__()
        if dim % num_heads or (dim // num_heads) % 8 or freq_dim % 2:
            raise ValueError("Invalid MOSS dimensions: head_dim must divide into eight bands; freq_dim must be even")
        self.video_embedder = nn.Linear(latent_channels, dim)
        self.text_embedder = TextProjection(text_dim, dim, ffn_dim, num_heads)
        self.rope = RoPE(dim // num_heads, rope_base)
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.shared_block_modulation = nn.Linear(dim, 6 * dim)
        self.layers = nn.ModuleList([Block(dim, ffn_dim, num_heads) for _ in range(num_layers)])
        self.final_norm_video = RMSNorm(dim)
        self.final_linear_video = nn.Linear(dim, latent_channels, bias=False)
        self.video_head_modulation = nn.Linear(dim, 2 * dim)

    def optimize_for_inference(self, *, int8_turbo: bool = False) -> None:
        """Fuse QKV projections, optionally quantize BF16 blocks to ConvRot INT8, and enable INT8 attention."""
        for layer in self.layers:
            layer.fuse_projections()
        prequantized = bool(
            getattr(self, "_uses_int8", False)
            or getattr(self, "_uses_native_fp8", False)
            or getattr(self, "_uses_marlin", False)
        )
        param = self.final_norm_video.weight
        if int8_turbo and not prequantized and param.is_cuda:
            from ..int8 import device_supports_int8, quantize_blocks_to_int8_convrot

            if device_supports_int8(param.device, param.dtype):
                converted = quantize_blocks_to_int8_convrot(self.layers)
                if converted > 0:
                    self._uses_int8 = True
                    torch.cuda.empty_cache()
        if not (int8_turbo or prequantized):
            return
        if device_supports_int8_attention(param.device, param.dtype):
            for layer in self.layers:
                layer._use_int8_attention = True

    def prepare_conditioning(
        self,
        encoder_hidden_states: Tensor,
        height: int,
        width: int,
        encoder_attention_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor] | None:
        """Precompute RoPE and projected text tokens once per denoising pass."""
        if encoder_hidden_states.ndim != 3 or not encoder_hidden_states.shape[1]:
            return None
        if encoder_attention_mask is not None:
            if encoder_attention_mask.shape != encoder_hidden_states.shape[:2]:
                return None
            if not bool(torch.all(encoder_attention_mask == 1)):
                return None
        dtype = self.final_norm_video.weight.dtype
        device = self.final_norm_video.weight.device
        text_length = encoder_hidden_states.shape[1]
        rope = self.rope(height, width, text_length, device, dtype=dtype)
        text_rope = rope[:, height * width:]
        batch = encoder_hidden_states.shape[0]
        if batch > 1 and encoder_hidden_states.stride(0) == 0:
            text = self.text_embedder(encoder_hidden_states[:1], text_rope).expand(batch, -1, -1)
        else:
            text = self.text_embedder(encoder_hidden_states, text_rope)
        return rope, text

    def _time_embed(self, timestep: Tensor, batch: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        times = torch.as_tensor(timestep, device=device, dtype=torch.float32).reshape(-1).expand(batch)
        half = self.config.freq_dim // 2
        freq = 10000 ** (-torch.arange(half, device=times.device, dtype=torch.float64) / half)
        phase = times.double()[:, None] * freq
        embedding = torch.cat((phase.cos(), phase.sin()), -1).float()
        return self.time_embedding(embedding.to(dtype)).float()

    def forward_head(
        self,
        video_hidden: Tensor,
        timestep: Tensor,
        height: int,
        width: int,
    ) -> Tensor:
        """Run only the timestep-conditioned output head on forecasted hidden tokens."""
        batch = video_hidden.shape[0]
        dtype = self.final_norm_video.weight.dtype
        time = self._time_embed(timestep, batch, video_hidden.device, dtype)
        head = self.video_head_modulation(time.to(dtype)).view(batch, 2, -1)
        x = self.final_norm_video(video_hidden.to(dtype))
        x = x * (1 + head[:, 1:2]) + head[:, 0:1]
        x = self.final_linear_video(x.to(dtype))
        return x.transpose(1, 2).reshape(batch, -1, height, width)

    def forward_features(
        self,
        hidden_states: Tensor,
        timestep: Tensor,
        encoder_hidden_states: Tensor,
        encoder_attention_mask: Tensor | None = None,
        *,
        skip_layers: tuple[int, ...] = (),
        prepared: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Run full transformer backbone and return ``(velocity_prediction, video_hidden)``."""
        if any(type(i) is not int or not 0 <= i < len(self.layers) for i in skip_layers):
            raise ValueError("MOSS skip_layers contains an invalid layer index")
        if hidden_states.ndim != 4 or hidden_states.shape[1] != self.config.latent_channels:
            raise ValueError("MOSS latents must be [B, latent_channels, H, W]")
        batch, _, height, width = hidden_states.shape
        if encoder_hidden_states.ndim != 3 or encoder_hidden_states.shape[0] != batch:
            raise ValueError("MOSS conditioning must be [B, S, text_dim]")
        mask = encoder_attention_mask
        all_valid = mask is None
        if mask is not None:
            if mask.shape != encoder_hidden_states.shape[:2] or not torch.all((mask == 0) | (mask == 1)):
                raise ValueError("MOSS attention mask must be binary [B, S]")
            all_valid = bool(torch.all(mask == 1))
        dtype = self.final_norm_video.weight.dtype
        time = self._time_embed(timestep, batch, hidden_states.device, dtype)
        mod = self.shared_block_modulation(time.to(dtype)).view(batch, 6, -1)
        head = self.video_head_modulation(time.to(dtype)).view(batch, 2, -1)

        if all_valid:
            if not encoder_hidden_states.shape[1]:
                raise ValueError("MOSS requires at least one valid text token")
            video = hidden_states.flatten(2).transpose(1, 2)
            video = self.video_embedder(video.to(dtype).contiguous())
            if prepared is not None:
                rope, text = prepared
            else:
                rope = self.rope(
                    height, width, encoder_hidden_states.shape[1], hidden_states.device, dtype=video.dtype
                )
                text_rope = rope[:, height * width:]
                if batch > 1 and encoder_hidden_states.stride(0) == 0:
                    text = self.text_embedder(encoder_hidden_states[:1], text_rope).expand(batch, -1, -1)
                else:
                    text = self.text_embedder(encoder_hidden_states, text_rope)
            x = torch.cat((video, text), 1)
            for layer_index, layer in enumerate(self.layers):
                if layer_index not in skip_layers:
                    x = layer(x, rope, mod)
            video_hidden = x[:, :height * width]
            out = self.final_norm_video(video_hidden.to(dtype))
            out = out * (1 + head[:, 1:2]) + head[:, 0:1]
            out = self.final_linear_video(out.to(dtype))
            return out.transpose(1, 2).reshape(batch, -1, height, width), video_hidden

        assert mask is not None
        outputs = []
        hiddens = []
        for index in range(batch):
            context = encoder_hidden_states[index:index + 1, mask[index].bool()]
            if not context.shape[1]:
                raise ValueError("MOSS requires at least one valid text token")
            video = hidden_states[index:index + 1].flatten(2).transpose(1, 2)
            video = self.video_embedder(video.to(dtype).contiguous())
            rope = self.rope(height, width, context.shape[1], hidden_states.device, dtype=video.dtype)
            text = self.text_embedder(context, rope[:, height * width:])
            x = torch.cat((video, text), 1)
            for layer_index, layer in enumerate(self.layers):
                if layer_index not in skip_layers:
                    x = layer(x, rope, mod[index:index + 1])
            vh = x[:, :height * width]
            hiddens.append(vh)
            out = self.final_norm_video(vh.to(dtype))
            out = out * (1 + head[index:index + 1, 1, None]) + head[index:index + 1, 0, None]
            out = self.final_linear_video(out.to(dtype))
            outputs.append(out.transpose(1, 2).reshape(1, -1, height, width))
        return torch.cat(outputs), torch.cat(hiddens)

    def forward(
        self,
        hidden_states: Tensor,
        timestep: Tensor,
        encoder_hidden_states: Tensor,
        encoder_attention_mask: Tensor | None = None,
        *,
        skip_layers: tuple[int, ...] = (),
        prepared: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        pred, _ = self.forward_features(
            hidden_states,
            timestep,
            encoder_hidden_states,
            encoder_attention_mask,
            skip_layers=skip_layers,
            prepared=prepared,
        )
        return pred


def moss_sigmas(steps: int, shift: float = 5.0, total: int = 1000) -> Tensor:
    """Official V2 shifted, nearest-training-grid schedule, followed by zero."""
    if steps < 1 or shift <= 0:
        raise ValueError("MOSS steps and shift must be positive")
    lower = shift / (total + shift - 1)
    values = torch.linspace(1, lower, steps)
    sigmas = shift * values / (1 + (shift - 1) * values)
    training = torch.linspace(1, 1 / total, total).flip(0)
    upper = torch.searchsorted(training, sigmas).clamp(max=total - 1)
    lower_index = (upper - 1).clamp(min=0)
    nearest = torch.where(
        (sigmas - training[lower_index]).abs() <= (training[upper] - sigmas).abs(),
        lower_index, upper,
    )
    return torch.cat((torch.unique_consecutive(training[nearest]), torch.zeros(1)))
