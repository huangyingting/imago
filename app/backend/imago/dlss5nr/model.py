from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from .. import accel
from ..gpu_memory import CudaMemorySnapshot, cuda_memory_snapshot
from .geometry import Geometry, WindowPhases
from .layout import inverse_tiled_token


def cuda_backend(capability: tuple[int, int]) -> str:
    if capability[0] < 8:
        raise RuntimeError("CUDA inference requires an Ampere or newer GPU")
    return "fp16"


def decode_e4m3(codes: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return codes.contiguous().view(torch.float8_e4m3fn).to(dtype)


def publish_e4m3(values: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    bounded = torch.nan_to_num(values, nan=0.0, posinf=448.0, neginf=-448.0).clamp(-448.0, 448.0)
    return bounded.to(torch.float8_e4m3fn).to(dtype)


def mp_cubic_silu(values: torch.Tensor) -> torch.Tensor:
    source = values.to(torch.float16)
    bounded = source.clamp(-4.0, 4.0)
    absolute = bounded.abs()
    inner = torch.addcmul(
        absolute.new_tensor(0.447265625),
        absolute,
        absolute.new_tensor(-0.055908203125),
    ).to(torch.float16)
    polynomial = torch.addcmul(
        bounded.new_tensor(0.89453125),
        bounded,
        inner,
    ).to(torch.float16)
    return (source * polynomial).to(torch.float16).to(values.dtype)


def _window_qkv_layout(values: torch.Tensor, channels: int) -> torch.Tensor:
    return values.reshape(*values.shape[:-1], channels // 32, 3, 32)


def _global_qkv_layout(values: torch.Tensor) -> torch.Tensor:
    return values.reshape(-1, 32, 3, 32).permute(1, 2, 0, 3)


def mp_half_tree_normalize(values: torch.Tensor) -> torch.Tensor:
    source = values.to(torch.float16)
    high_square = (source[..., 16:] * source[..., 16:]).to(torch.float16)
    reduction = torch.addcmul(
        high_square, source[..., :16], source[..., :16]
    ).to(torch.float16)
    for stride in (8, 4, 2, 1):
        reduction = (
            reduction[..., :stride] + reduction[..., stride : stride * 2]
        ).to(torch.float16)
    norm = torch.rsqrt(reduction[..., 0].float()).to(torch.float16)
    normalized = (source * norm.unsqueeze(-1)).to(torch.float16)
    return torch.nan_to_num(normalized, nan=0.0).to(values.dtype)


def mp_global_tree_normalize(values: torch.Tensor) -> torch.Tensor:
    source = values.to(torch.float16)
    high_square = (source[..., 16:] * source[..., 16:]).to(torch.float16)
    reduction = (
        source[..., :16].float().square() + high_square.float()
    ).to(torch.float16)
    for stride in (8, 4, 2, 1):
        reduction = (
            reduction[..., :stride] + reduction[..., stride : stride * 2]
        ).to(torch.float16)
    norm = torch.rsqrt(reduction[..., 0].float()).to(torch.float16)
    normalized = (source * norm.unsqueeze(-1)).to(torch.float16)
    return torch.nan_to_num(normalized, nan=0.0).to(values.dtype)


def mp_exp_weight(values: torch.Tensor) -> torch.Tensor:
    source = values.to(torch.float16)
    affine = torch.addcmul(
        source.float().new_tensor(1.30078125),
        source.float(),
        source.float().new_tensor(0.044921875),
    ).to(torch.float16)
    affine = affine.clamp(1.03125, 1.5693359375)
    bits = affine.view(torch.uint16).to(torch.int32)
    result = (((bits << 5) + 0x8000) & 0xFFFF).to(torch.uint16).view(torch.float16)
    return result.to(values.dtype)


def mp_global_exp_weight(values: torch.Tensor) -> torch.Tensor:
    source = values.to(torch.float16)
    affine = torch.addcmul(
        source.float().new_tensor(1.7093614339828491),
        source.float(),
        source.float().new_tensor(0.08953946828842163),
    ).to(torch.float16)
    affine = affine.clamp(1.439453125, 1.9775390625)
    bits = affine.view(torch.uint16).to(torch.int32)
    result = (((bits << 4) + 0x4000) & 0xFFFF).to(torch.uint16).view(torch.float16)
    return result.to(values.dtype)


def _window_softmax_core(
    logits: torch.Tensor, window_key_order: torch.Tensor
) -> torch.Tensor:
    exponentials = mp_exp_weight(logits)
    physical = exponentials.index_select(-1, window_key_order)
    parity_sums = []
    for parity in (0, 1):
        pair_sums = []
        for pair in range(4):
            key = pair * 2 + parity
            terms = [
                (
                    physical[..., key + offset]
                    + physical[..., key + offset + 8]
                ).to(torch.float16)
                for offset in (0, 16, 32, 48)
            ]
            pair_sums.append(
                (((terms[0] + terms[1]).to(torch.float16) + terms[2]).to(
                    torch.float16
                ) + terms[3]).to(torch.float16)
            )
        parity_sums.append(
            (((pair_sums[0] + pair_sums[1]).to(torch.float16) + pair_sums[2]).to(
                torch.float16
            ) + pair_sums[3]).to(torch.float16)
        )
    total = (parity_sums[0] + parity_sums[1]).to(torch.float16)
    reciprocal = (1.0 / total.float()).to(torch.float16)
    normalized = (exponentials * reciprocal.unsqueeze(-1)).to(torch.float16)
    return normalized.to(logits.dtype)


def _sum_softmax_block_core(values: torch.Tensor) -> torch.Tensor:
    pair_sums = []
    for parity in (0, 1):
        groups = []
        for pair in range(4):
            key = pair * 2 + parity
            terms = [
                (
                    values[..., key + offset]
                    + values[..., key + offset + 8]
                ).to(torch.float16)
                for offset in (0, 16, 32, 48)
            ]
            groups.append(
                (((terms[0] + terms[1]).to(torch.float16) + terms[2]).to(
                    torch.float16
                ) + terms[3]).to(torch.float16)
            )
        pair_sums.append(
            (((groups[0] + groups[1]).to(torch.float16) + groups[2]).to(
                torch.float16
            ) + groups[3]).to(torch.float16)
        )
    return (pair_sums[0] + pair_sums[1]).to(torch.float16)


@lru_cache(maxsize=1)
def _compiled_cuda_ops():
    """Fuse DLSS5NR's tree reductions & bit-level exp helpers into Triton kernels.

    The helpers reproduce a fixed FP16 rounding order with explicit casts;
    ``emulate_precision_casts`` keeps Inductor from eliding those roundings
    when it fuses the chain into one FP32 kernel. ``mp_cubic_silu`` stays eager:
    Inductor decomposes its FP16 ``addcmul`` into a separately rounded multiply
    and add, which cannot match the single-rounding eager kernel.
    """
    accel.tune_backends()
    options = {"emulate_precision_casts": True}

    def compiled(fn):
        return accel.compile_module(fn, dynamic=True, options=options)

    return {
        "cubic_silu": mp_cubic_silu,
        "half_tree_normalize": compiled(mp_half_tree_normalize),
        "global_tree_normalize": compiled(mp_global_tree_normalize),
        "global_exp_weight": compiled(mp_global_exp_weight),
        "window_softmax_core": compiled(_window_softmax_core),
        "sum_softmax_block": compiled(_sum_softmax_block_core),
    }


class WeightStore:
    def __init__(self, path: Path, device: torch.device, dtype: torch.dtype) -> None:
        self.path, self.device, self.dtype = path, device, dtype
        self.file = safe_open(str(path), framework="pt", device="cpu")
        self.keys = set(self.file.keys())
        self.cache: dict[str, torch.Tensor] = {}

    def get(self, key: str) -> torch.Tensor:
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        value = self.file.get_tensor(key)
        if value.dtype == torch.uint8:
            if self.device.type == "cuda":
                value = (
                    value.to(self.device)
                    .contiguous()
                    .view(torch.float8_e4m3fn)
                    .to(self.dtype)
                )
            else:
                value = decode_e4m3(value, self.dtype)
        elif value.is_floating_point():
            value = value.to(device=self.device, dtype=self.dtype)
        else:
            value = value.to(self.device)
        self.cache[key] = value
        return value

    def ndim(self, key: str) -> int:
        return len(self.file.get_slice(key).get_shape())


class DLSS5NR(torch.nn.Module):
    """Complete 71-index inference graph with architecture-native CUDA GEMMs."""

    def __init__(
        self,
        weights: str | Path,
        config: str | Path | None = None,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        quantize_activations: bool = False,
        attention_chunk_head_windows: int = 32768,
        block_chunk_windows: int = 2048,
        block_stream_threshold_bytes: int = 512 * 1024**2,
    ) -> None:
        super().__init__()
        self.device_ = torch.device(device)
        self.dtype = dtype or (torch.float16 if self.device_.type == "cuda" else torch.float32)
        self.cuda_backend = (
            cuda_backend(torch.cuda.get_device_capability(self.device_))
            if self.device_.type == "cuda"
            else "cpu"
        )
        self.weights = WeightStore(Path(weights), self.device_, self.dtype)
        self.config = json.loads(Path(config).read_text()) if config else {}
        self.quantize_activations = quantize_activations
        if attention_chunk_head_windows < 1:
            raise ValueError("attention_chunk_head_windows must be positive")
        if block_chunk_windows < 1:
            raise ValueError("block_chunk_windows must be positive")
        if block_stream_threshold_bytes < 0:
            raise ValueError("block_stream_threshold_bytes must not be negative")
        self.attention_chunk_head_windows = attention_chunk_head_windows
        self.block_chunk_windows = block_chunk_windows
        self.block_stream_threshold_bytes = block_stream_threshold_bytes
        self.mm_weights: dict[str, torch.Tensor] = {}
        self.fp8_scale = torch.ones((), dtype=torch.float32, device=self.device_)
        self.window_key_order = torch.tensor(
            [inverse_tiled_token(index) for index in range(64)],
            dtype=torch.long,
            device=self.device_,
        )
        if self.device_.type == "cuda":
            ops = _compiled_cuda_ops()
            self._cubic_silu = ops["cubic_silu"]
            self._half_tree_normalize = ops["half_tree_normalize"]
            self._global_tree_normalize = ops["global_tree_normalize"]
            self._global_exp_weight = ops["global_exp_weight"]
            self._window_softmax_fn = ops["window_softmax_core"]
            self._sum_softmax_fn = ops["sum_softmax_block"]
        else:
            self._cubic_silu = mp_cubic_silu
            self._half_tree_normalize = mp_half_tree_normalize
            self._global_tree_normalize = mp_global_tree_normalize
            self._global_exp_weight = mp_global_exp_weight
            self._window_softmax_fn = _window_softmax_core
            self._sum_softmax_fn = _sum_softmax_block_core

    def publish(self, x: torch.Tensor) -> torch.Tensor:
        if not self.quantize_activations:
            return x
        if self.device_.type == "cuda":
            from .kernels import round_e4m3_f16_cuda

            return round_e4m3_f16_cuda(x)
        bounded = torch.nan_to_num(x, nan=0.0, posinf=448.0, neginf=-448.0).clamp(-448.0, 448.0)
        quantized = bounded.to(torch.float8_e4m3fn)
        return quantized.to(self.dtype)

    def half(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(self.dtype) if x.dtype == torch.float8_e4m3fn else x

    def floating_weight(self, key: str) -> torch.Tensor:
        return self.weights.get(key)

    def _native_mm(
        self,
        x: torch.Tensor,
        key: str,
        initial: torch.Tensor | None = None,
        scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        source = self.half(x)
        weight = self.floating_weight(key)
        shape = (*source.shape[:-1], weight.shape[1])
        source_2d = source.reshape(-1, source.shape[-1])
        if initial is None:
            return torch.mm(source_2d, weight).reshape(shape)
        if scale is None:
            raise ValueError("scale is required with an initial residual")
        seed = self.half(initial).reshape(-1, weight.shape[1])
        scaled_seed = seed * scale.to(self.dtype).reshape(1, -1)
        return torch.addmm(scaled_seed, source_2d, weight).reshape(shape)

    def mm(
        self, x: torch.Tensor, key: str, partition: int | None = None
    ) -> torch.Tensor:
        return self._native_mm(x, key)

    def mm_residual(
        self,
        x: torch.Tensor,
        key: str,
        skip: torch.Tensor,
        scale: torch.Tensor,
        partition: int | None = None,
    ) -> torch.Tensor:
        return self._native_mm(x, key, skip, scale)

    def _expert_mm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return torch.einsum("...ec,ech->...eh", self.half(x), self.half(weight))

    def _shared_expert_mm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return torch.einsum("...c,ech->...eh", self.half(x), self.half(weight))

    def _window_softmax(self, logits: torch.Tensor) -> torch.Tensor:
        return self.publish(self._window_softmax_fn(logits, self.window_key_order))

    @staticmethod
    def _sum_softmax_block(values: torch.Tensor) -> torch.Tensor:
        return _sum_softmax_block_core(values)

    def _attention(
        self, x: torch.Tensor, block: int, width: int, height: int, phase: tuple[int, int]
    ) -> torch.Tensor:
        p, c = f"blocks.{block}.attn", x.shape[-1]
        heads = c // 32
        qkv = _window_qkv_layout(self.mm(x, f"{p}.qkv"), c)
        sx, sy = phase
        pad_r = ((width + sx + 7) // 8) * 8 - (width + sx)
        pad_b = ((height + sy + 7) // 8) * 8 - (height + sy)
        qkv = F.pad(qkv.permute(2, 3, 4, 0, 1), (sx, pad_r, sy, pad_b)).permute(
            3, 4, 0, 1, 2
        )
        ph, pw = qkv.shape[:2]
        windows = qkv.reshape(ph // 8, 8, pw // 8, 8, heads, 3, 32)
        windows = windows.permute(0, 2, 4, 5, 1, 3, 6).reshape(-1, heads, 3, 64, 32)
        scale = self.weights.get(f"{p}.head_scale").reshape(1, -1, 1, 1)
        prior = self.weights.get(f"{p}.prior").unsqueeze(0)
        attended = torch.empty(
            (windows.shape[0], heads, 64, 32), dtype=self.dtype, device=self.device_
        )
        chunk_windows = max(1, self.attention_chunk_head_windows // heads)
        for start in range(0, windows.shape[0], chunk_windows):
            chunk = windows[start : start + chunk_windows]
            q, k, v = chunk[:, :, 0], chunk[:, :, 1], chunk[:, :, 2]
            q = self._half_tree_normalize(q)
            q = self.publish((q.to(torch.float16) * scale.to(torch.float16)).to(q.dtype))
            k = self.publish(self._half_tree_normalize(k))
            v = self.publish(v)
            logits = torch.matmul(self.half(q), self.half(k).transpose(-1, -2)) + prior
            scores = self._window_softmax(logits)
            attended[start : start + chunk_windows] = torch.matmul(self.half(scores), self.half(v))
        attended = attended.permute(0, 2, 1, 3).reshape(-1, 64, c)
        attended = attended.reshape(ph // 8, pw // 8, 8, 8, c).permute(0, 2, 1, 3, 4).reshape(ph, pw, c)
        return self.publish(attended[sy : sy + height, sx : sx + width])

    def _global_attention(self, x: torch.Tensor, block: int) -> torch.Tensor:
        p, c = f"blocks.{block}.attn", 1024
        qkv = _global_qkv_layout(self.mm(x, f"{p}.qkv", partition=512))
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        scale = self.weights.get(f"{p}.head_scale").reshape(-1, 1, 1).to(torch.float16)
        q = self._global_tree_normalize(q)
        q = (q.to(torch.float16) * q.new_tensor(32.0**0.5).to(torch.float16)).to(
            torch.float16
        )
        q = self.publish((q * scale).to(torch.float16).to(q.dtype))
        k = self.publish(self._global_tree_normalize(k))
        v = self.publish(v)
        attention_dtype = torch.float16 if self.device_.type == "cuda" else self.dtype
        logits = torch.matmul(
            q.to(attention_dtype), k.to(attention_dtype).transpose(-1, -2)
        )
        exponentials = self._global_exp_weight(logits)
        tokens = exponentials.shape[-1]
        padded_tokens = ((tokens + 63) // 64) * 64
        if padded_tokens != tokens:
            exponentials = F.pad(
                exponentials,
                (0, padded_tokens - tokens),
                value=float(mp_global_exp_weight(logits.new_zeros(())).item()),
            )
            v = F.pad(v, (0, 0, 0, padded_tokens - tokens))
        total = exponentials.new_zeros(exponentials.shape[:-1], dtype=torch.float16)
        for start in range(0, padded_tokens, 64):
            block_sum = self._sum_softmax_fn(exponentials[..., start : start + 64])
            total = (total + block_sum).to(torch.float16)
        padding = padded_tokens - tokens
        if padding:
            correction = (
                mp_global_exp_weight(logits.new_zeros(())).float() * padding
            ).to(torch.float16)
            total = (total - correction).to(torch.float16)
        reciprocal = (1.0 / total.float()).to(torch.float16)
        weights = self.publish(exponentials.to(logits.dtype))
        out = torch.matmul(weights.to(attention_dtype), v.to(attention_dtype))
        out = (out.float() * reciprocal.unsqueeze(-1).float()).to(torch.float16)
        if self.device_.type != "cuda":
            out = out.to(self.dtype)
        return self.publish(out.permute(1, 0, 2).reshape(-1, c))

    def _block(
        self,
        x: torch.Tensor,
        block: int,
        width: int,
        height: int,
        phase: tuple[int, int],
        ffn_skip: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p, c = f"blocks.{block}", x.shape[-1]
        can_stream = (
            self.device_.type == "cuda"
            and self.weights.ndim(f"{p}.ffn.expand") == 2
        )
        expanded_channels = self.weights.get(f"{p}.ffn.expand").shape[-1]
        expanded_bytes = (
            x.numel() // c * expanded_channels * x.element_size()
        )
        if (
            can_stream
            and expanded_bytes >= self.block_stream_threshold_bytes
            and self._should_stream_block(x, expanded_bytes)
        ):
            return self._streamed_window_block(
                x,
                block,
                width,
                height,
                phase,
                ffn_skip,
            )
        try:
            return self._full_block(x, block, width, height, phase, ffn_skip)
        except torch.cuda.OutOfMemoryError:
            if not can_stream:
                raise
        # Leave the handler first so failed-frame tensors are no longer live.
        torch.cuda.empty_cache()
        return self._streamed_window_block(
            x,
            block,
            width,
            height,
            phase,
            ffn_skip,
        )

    def _full_block(
        self,
        x: torch.Tensor,
        block: int,
        width: int,
        height: int,
        phase: tuple[int, int],
        ffn_skip: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p, c = f"blocks.{block}", x.shape[-1]
        skip = x if ffn_skip is None else ffn_skip
        if f"{p}.ffn.initial" in self.weights.keys:
            y = self.publish(self.mm(x, f"{p}.ffn.initial")).reshape(*x.shape[:-1], 8, 64)
            w1 = self.weights.get(f"{p}.ffn.expand")
            w2 = self.weights.get(f"{p}.ffn.contract")
            y = self.publish(self._cubic_silu(self._expert_mm(y, w1)))
            y = self.publish(self._expert_mm(y, w2).reshape_as(x))
            ffn_raw = self.mm_residual(
                y,
                f"{p}.ffn.merge",
                skip,
                self.weights.get(f"{p}.ffn.scale"),
            )
            ffn = self.publish(ffn_raw)
        elif self.weights.ndim(f"{p}.ffn.expand") == 3:
            w1 = self.weights.get(f"{p}.ffn.expand")
            w2 = self.weights.get(f"{p}.ffn.contract")
            y = self.publish(self._cubic_silu(self._shared_expert_mm(x, w1)))
            y = self.publish(self._expert_mm(y, w2).reshape_as(x))
            ffn_raw = self.mm_residual(
                y,
                f"{p}.ffn.merge",
                skip,
                self.weights.get(f"{p}.ffn.scale"),
            )
            ffn = self.publish(ffn_raw)
        else:
            y = self.publish(self._cubic_silu(self.mm(x, f"{p}.ffn.expand")))
            ffn_raw = self.mm_residual(
                y,
                f"{p}.ffn.contract",
                skip,
                self.weights.get(f"{p}.ffn.scale"),
            )
            ffn = self.publish(ffn_raw)
        attended = self._attention(ffn, block, width, height, phase)
        attn_skip = ffn if c >= 64 else ffn_raw
        raw = self.mm_residual(
            attended,
            f"{p}.attn.projection",
            attn_skip,
            self.weights.get(f"{p}.attn.scale"),
        )
        return self.publish(raw), raw

    @staticmethod
    def _full_block_peak_bytes(
        x: torch.Tensor,
        expanded_bytes: int,
    ) -> int:
        feature_bytes = x.numel() * x.element_size()
        ffn_peak = 2 * expanded_bytes + 4 * feature_bytes
        attention_peak = 11 * feature_bytes
        return max(ffn_peak, attention_peak)

    def _should_stream_block(
        self,
        x: torch.Tensor,
        expanded_bytes: int,
        *,
        memory: CudaMemorySnapshot | None = None,
    ) -> bool:
        memory = memory if memory is not None else cuda_memory_snapshot(self.device_)
        if memory is None:
            return True
        required_bytes = self._full_block_peak_bytes(x, expanded_bytes)
        return not memory.fits(required_bytes)

    def _streamed_window_block(
        self,
        x: torch.Tensor,
        block: int,
        width: int,
        height: int,
        phase: tuple[int, int],
        ffn_skip: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p, c = f"blocks.{block}", x.shape[-1]
        heads = c // 32
        sx, sy = phase
        pad_r = ((width + sx + 7) // 8) * 8 - (width + sx)
        pad_b = ((height + sy + 7) // 8) * 8 - (height + sy)

        def windows(value: torch.Tensor) -> torch.Tensor:
            padded = F.pad(
                value.permute(2, 0, 1),
                (sx, pad_r, sy, pad_b),
            ).permute(1, 2, 0)
            ph, pw = padded.shape[:2]
            return (
                padded.reshape(ph // 8, 8, pw // 8, 8, c)
                .permute(0, 2, 1, 3, 4)
                .reshape(-1, 64, c)
            )

        x_windows = windows(x)
        skip_windows = (
            x_windows
            if ffn_skip is None or ffn_skip is x
            else windows(ffn_skip)
        )
        output = torch.empty_like(x_windows)
        scale = self.weights.get(f"{p}.attn.head_scale").reshape(
            1, heads, 1, 1
        )
        prior = self.weights.get(f"{p}.attn.prior").unsqueeze(0)
        ffn_scale = self.weights.get(f"{p}.ffn.scale")
        attn_scale = self.weights.get(f"{p}.attn.scale")

        for start in range(0, x_windows.shape[0], self.block_chunk_windows):
            stop = min(start + self.block_chunk_windows, x_windows.shape[0])
            source = x_windows[start:stop]
            skip = skip_windows[start:stop]
            y = self.publish(
                self._cubic_silu(self.mm(source, f"{p}.ffn.expand"))
            )
            ffn_raw = self.mm_residual(
                y,
                f"{p}.ffn.contract",
                skip,
                ffn_scale,
            )
            ffn = self.publish(ffn_raw)
            qkv = _window_qkv_layout(self.mm(ffn, f"{p}.attn.qkv"), c)
            q, k, v = qkv.permute(0, 2, 3, 1, 4).unbind(2)
            q = self._half_tree_normalize(q)
            q = self.publish(
                (q.to(torch.float16) * scale.to(torch.float16)).to(q.dtype)
            )
            k = self.publish(self._half_tree_normalize(k))
            v = self.publish(v)
            logits = (
                torch.matmul(
                    self.half(q),
                    self.half(k).transpose(-1, -2),
                )
                + prior
            )
            scores = self._window_softmax(logits)
            attended = torch.matmul(
                self.half(scores),
                self.half(v),
            ).permute(0, 2, 1, 3).reshape(stop - start, 64, c)
            attn_skip = ffn if c >= 64 else ffn_raw
            output[start:stop] = self.mm_residual(
                self.publish(attended),
                f"{p}.attn.projection",
                attn_skip,
                attn_scale,
            )

        ph = ((height + sy + 7) // 8) * 8
        pw = ((width + sx + 7) // 8) * 8
        raw = (
            output.reshape(ph // 8, pw // 8, 8, 8, c)
            .permute(0, 2, 1, 3, 4)
            .reshape(ph, pw, c)[sy : sy + height, sx : sx + width]
        )
        return self.publish(raw), raw

    def _vit_block(self, x: torch.Tensor, block: int) -> torch.Tensor:
        p = f"blocks.{block}"
        y = self.publish(self._cubic_silu(self.mm(x, f"{p}.ffn.expand")))
        y = self.publish(
            self.mm_residual(
                y,
                f"{p}.ffn.contract",
                x,
                self.weights.get(f"{p}.ffn.scale"),
                partition=1024,
            )
        )
        attended = self._global_attention(y, block)
        return self.publish(
            self.mm_residual(
                attended,
                f"{p}.attn.projection",
                y,
                self.weights.get(f"{p}.attn.scale"),
                partition=256,
            )
        )

    @staticmethod
    def _pool(raw: torch.Tensor, height: int, width: int) -> torch.Tensor:
        source = raw.permute(2, 0, 1).unsqueeze(0)
        if source.shape[-2] < 2 or source.shape[-1] < 2:
            pooled = source.new_zeros((1, source.shape[1], 0, 0))
        else:
            pooled = F.avg_pool2d(source, 2, 2)
        pad_h, pad_w = height - pooled.shape[-2], width - pooled.shape[-1]
        if pad_h < 0 or pad_w < 0:
            pooled = pooled[..., :height, :width]
        elif pad_h or pad_w:
            pooled = F.pad(pooled, (0, pad_w, 0, pad_h))
        return pooled.squeeze(0).permute(1, 2, 0)

    @staticmethod
    def _resize(x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        if x.dtype == torch.float8_e4m3fn:
            x = x.to(torch.float16)
        resized = x.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)
        resized = resized[:height, :width]
        pad_h, pad_w = height - resized.shape[0], width - resized.shape[1]
        if pad_h or pad_w:
            resized = F.pad(resized.permute(2, 0, 1), (0, pad_w, 0, pad_h)).permute(
                1, 2, 0
            )
        return resized

    def _upsample_residual(
        self,
        projected: torch.Tensor,
        skip: torch.Tensor,
        scale: torch.Tensor,
        height: int,
        width: int,
    ) -> torch.Tensor:
        upsampled = self._resize(projected, height, width).to(torch.float16)
        merged = torch.addcmul(
            upsampled.float(),
            skip.to(torch.float16).float(),
            scale.to(torch.float16).float(),
        ).to(torch.float16)
        return merged if self.device_.type == "cuda" else merged.to(self.dtype)

    @torch.inference_mode()
    def forward(self, features: torch.Tensor, geometry: Geometry) -> torch.Tensor:
        if features.shape != (geometry.full_height, geometry.full_width, 16):
            raise ValueError("features must have shape [full_height, full_width, 16]")
        phases = WindowPhases()
        x = features.to(self.device_, self.dtype)
        adapter_raw = self.mm(x, "input_adapter.weight")
        x = self.publish(adapter_raw)
        block0, block0_raw = self._block(x, 0, geometry.full_width, geometry.full_height, phases.take(6), adapter_raw)

        level = geometry.levels[0]
        x = self.publish(self._pool(block0_raw, level.height, level.width))
        for b in range(1, 5):
            x, raw = self._block(x, b, level.width, level.height, phases.take(0))
        skip32 = x
        next_level = geometry.levels[1]
        x = self.publish(self._pool(raw, next_level.height, next_level.width))
        x = self.publish(self.mm(x, "transitions.4_5.weight"))

        skips: dict[int, torch.Tensor] = {}
        stages = ((64, 5, 8, 1), (128, 9, 14, 2), (256, 15, 22, 3))
        for c, first, last, li in stages:
            level = geometry.levels[li]
            for b in range(first, last + 1):
                x, raw = self._block(x, b, level.width, level.height, phases.take(li))
            skips[c] = x
            next_level = geometry.levels[li + 1]
            x = self.publish(self._pool(raw, next_level.height, next_level.width))
            x = self.publish(self.mm(x, f"transitions.{last}_{last + 1}.weight"))

        level = geometry.levels[4]
        for b in range(23, 31):
            x, raw = self._block(x, b, level.width, level.height, phases.take(4))
        skip512 = x
        vit_level = geometry.levels[5]
        x = self.publish(self._pool(raw, vit_level.height, vit_level.width))
        x = self.publish(self.mm(x, "transitions.30_31.weight")).reshape(-1, 1024)
        for b in range(31, 39):
            x = self._vit_block(x, b)

        x = self.mm(x, "transitions.38_39.weight", partition=256).reshape(
            geometry.levels[5].height, geometry.levels[5].width, 512
        )
        x = self.publish(
            self._upsample_residual(
                x,
                skip512,
                self.weights.get("transitions.38_39.scale"),
                level.height,
                level.width,
            )
        )
        for b in range(40, 48):
            x, _ = self._block(x, b, level.width, level.height, phases.take(4))

        decoder = (
            (256, 48, 55, 3, skips[256]),
            (128, 56, 61, 2, skips[128]),
            (64, 62, 65, 1, skips[64]),
            (32, 66, 69, 0, skip32),
        )
        for c, first, last, li, skip in decoder:
            low, high = geometry.levels[li + 1], geometry.levels[li]
            projected = self.mm(x, f"transitions.{first - 1}_{first}.weight")
            merged_raw = self._upsample_residual(
                projected,
                skip,
                self.weights.get(f"transitions.{first - 1}_{first}.scale"),
                high.height,
                high.width,
            )
            x = self.publish(merged_raw)
            for b in range(first, last + 1):
                ffn_skip = merged_raw if b == first and c == 32 else None
                x, _ = self._block(x, b, high.width, high.height, phases.take(li), ffn_skip)

        merged_raw = self._resize(x, geometry.full_height, geometry.full_width) * self.weights.get(
            "transitions.69_70.input_scale"
        ) + self.half(block0) * self.weights.get("transitions.69_70.adapter_scale")
        x, raw = self._block(
            self.publish(merged_raw), 70, geometry.full_width, geometry.full_height, phases.take(6), merged_raw
        )
        del x
        head = self.mm(raw, "head.weight")
        if not torch.isfinite(head).all():
            raise RuntimeError("model head contains non-finite values")
        return head

    @torch.inference_mode()
    def render(self, image: torch.Tensor, head: torch.Tensor, geometry: Geometry, intensity: float = 1.0) -> torch.Tensor:
        rgb = image[..., :3].to(head)
        residual = head[: geometry.valid_height, : geometry.valid_width, :3]
        return torch.clamp(rgb + residual * (float(intensity) / 4.0), 0.0, 1.0)
