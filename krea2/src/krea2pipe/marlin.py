"""Shared FP8 weight-only Marlin layers for CUDA GPUs."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn


MARLIN_MIN_CAPABILITY = (7, 5)
MARLIN_INPUT_DTYPES = (torch.float16, torch.bfloat16)
MARLIN_MIN_THREAD_K = 128
MARLIN_MIN_THREAD_N = 64
MARLIN_MAX_PARALLEL = 16
AUTO_CONVERT_HEADROOM_BYTES = 12 * 1024**3
WEIGHT_ONLY_FP8_BACKENDS = ("auto", "marlin", "convert")
FLOAT8_DTYPES = tuple(
    dtype
    for name in (
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e4m3fnuz",
        "float8_e5m2fnuz",
    )
    if (dtype := getattr(torch, name, None)) is not None
)
_AUTO_MEMORY_LOCK = threading.RLock()
_AUTO_MEMORY_RESERVATIONS: dict[str, int] = {}


def _device_key(device: torch.device) -> str:
    if device.type != "cuda" or device.index is not None:
        return str(device)
    index = torch.cuda.current_device() if torch.cuda.is_available() else 0
    return f"cuda:{index}"


class ConversionMemoryReservation:
    """Process-local reservation held until converted weights reach the GPU."""

    def __init__(self, device_key: str | None, reserved_bytes: int):
        self.device_key = device_key
        self.reserved_bytes = reserved_bytes

    def release(self) -> None:
        if self.device_key is None or not self.reserved_bytes:
            return
        with _AUTO_MEMORY_LOCK:
            remaining = (
                _AUTO_MEMORY_RESERVATIONS.get(self.device_key, 0)
                - self.reserved_bytes
            )
            if remaining > 0:
                _AUTO_MEMORY_RESERVATIONS[self.device_key] = remaining
            else:
                _AUTO_MEMORY_RESERVATIONS.pop(self.device_key, None)
            self.reserved_bytes = 0

    def __del__(self):
        self.release()


def device_supports_marlin(
    device: str | torch.device,
    input_dtype: torch.dtype | None = None,
) -> bool:
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    if input_dtype is not None and input_dtype not in MARLIN_INPUT_DTYPES:
        return False
    try:
        capability = torch.cuda.get_device_capability(device)
    except (AssertionError, RuntimeError):
        return False
    if capability < MARLIN_MIN_CAPABILITY:
        return False
    return input_dtype != torch.bfloat16 or capability >= (8, 0)


def state_uses_float8(state: Mapping[str, Tensor]) -> bool:
    return any(tensor.dtype in FLOAT8_DTYPES for tensor in state.values())


def converted_state_nbytes(
    state: Mapping[str, Tensor],
    dtype: torch.dtype,
) -> int:
    """Estimate checkpoint storage after conversion to the compute dtype."""
    compute_element_size = torch.empty((), dtype=dtype).element_size()
    return sum(
        tensor.numel()
        * (
            compute_element_size
            if tensor.is_floating_point()
            else tensor.element_size()
        )
        for tensor in state.values()
    )


def cuda_free_memory(device: str | torch.device) -> int | None:
    """Return currently available CUDA memory, or ``None`` if unavailable."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    try:
        free, _total = torch.cuda.mem_get_info(device)
    except (AssertionError, RuntimeError):
        return None
    return free


def conversion_fits_device(
    device: str | torch.device,
    converted_bytes: int,
    *,
    available_bytes: int | None = None,
) -> bool:
    """Allow conversion only when weights plus runtime headroom fit on CUDA."""
    device = torch.device(device)
    if device.type != "cuda":
        return True
    if available_bytes is None:
        available_bytes = cuda_free_memory(device)
    with _AUTO_MEMORY_LOCK:
        reserved_bytes = _AUTO_MEMORY_RESERVATIONS.get(_device_key(device), 0)
    return (
        available_bytes is not None
        and available_bytes - reserved_bytes
        >= converted_bytes + AUTO_CONVERT_HEADROOM_BYTES
    )


def try_reserve_conversion(
    device: str | torch.device,
    converted_bytes: int,
    *,
    available_bytes: int | None = None,
) -> ConversionMemoryReservation | None:
    """Atomically reserve an auto-selected conversion against concurrent loads."""
    device = torch.device(device)
    if device.type != "cuda":
        return ConversionMemoryReservation(None, 0)
    with _AUTO_MEMORY_LOCK:
        if available_bytes is None:
            available_bytes = cuda_free_memory(device)
        device_key = _device_key(device)
        reserved_bytes = _AUTO_MEMORY_RESERVATIONS.get(device_key, 0)
        if (
            available_bytes is None
            or available_bytes - reserved_bytes
            < converted_bytes + AUTO_CONVERT_HEADROOM_BYTES
        ):
            return None
        _AUTO_MEMORY_RESERVATIONS[device_key] = (
            reserved_bytes + converted_bytes
        )
        return ConversionMemoryReservation(device_key, converted_bytes)


def extract_comfy_fp8_scales(
    state: Mapping[str, Tensor],
) -> tuple[dict[str, Tensor], dict[str, Tensor], bool]:
    """Remove ComfyUI scale tensors/metadata and map scales to weight keys."""
    cleaned: dict[str, Tensor] = {}
    scales: dict[str, Tensor] = {}
    scaled_checkpoint = any(
        key.endswith(("scaled_fp8", ".comfy_quant", ".scale_weight", ".weight_scale"))
        for key in state
    )
    for key, tensor in state.items():
        if key.endswith("scaled_fp8") or key.endswith(".scale_input"):
            continue
        if key.endswith(".comfy_quant"):
            config = json.loads(bytes(tensor.tolist()).decode())
            if config.get("format") != "float8_e4m3fn":
                raise RuntimeError(
                    f"unsupported ComfyUI quantization format in {key}: "
                    f"{config.get('format')!r}"
                )
            continue
        if key.endswith(".scale_weight"):
            scales[f"{key[:-len('.scale_weight')]}.weight"] = tensor
            continue
        if key.endswith(".weight_scale"):
            scales[key[:-len("_scale")]] = tensor
            continue
        if key.endswith(".input_scale"):
            continue
        cleaned[key] = tensor
    if scaled_checkpoint:
        missing = [
            key
            for key, tensor in cleaned.items()
            if tensor.dtype in FLOAT8_DTYPES
            and tensor.ndim == 2
            and key not in scales
        ]
        if missing:
            raise RuntimeError(
                "scaled FP8 checkpoint is missing weight scales for "
                f"{missing[:3]}"
            )
    return cleaned, scales, scaled_checkpoint


def _pack_fp8_weight(weight: Tensor) -> Tensor:
    """Pack a PyTorch ``(N, K)`` FP8 linear weight into GPTQ int32 layout."""
    if weight.dtype != torch.float8_e4m3fn or weight.ndim != 2:
        raise TypeError("Marlin requires a 2D float8_e4m3fn weight")
    return weight.contiguous().view(torch.int32).T.contiguous()


def _permute_scales(
    scales: Tensor,
    size_k: int,
    size_n: int,
    group_size: int,
) -> Tensor:
    if group_size != -1 and group_size < size_k:
        permutation = [i + 8 * j for i in range(8) for j in range(8)]
    else:
        permutation = [
            2 * i + j
            for i in range(4)
            for j in (0, 1, 8, 9, 16, 17, 24, 25)
        ]
    return (
        scales.reshape(-1, len(permutation))[:, permutation]
        .reshape(-1, size_n)
        .contiguous()
    )


def _fuse_fp8_exponent_bias(scales: Tensor) -> Tensor:
    target_exponent = 5 if scales.dtype == torch.float16 else 8
    exponent_bias = 2 ** (target_exponent - 1) - 2 ** (4 - 1)
    return scales * (torch.ones_like(scales) * 2) ** exponent_bias


def _channel_group_scales(
    scale: Tensor | None,
    size_k: int,
    size_n: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor, int]:
    if scale is None:
        return torch.ones((1, size_n), dtype=dtype, device=device), -1

    scale = scale.to(device=device, dtype=dtype)
    if scale.numel() == 1:
        return scale.reshape(1, 1).expand(1, size_n).contiguous(), -1
    if scale.ndim == 1 and scale.numel() == size_n:
        return scale.reshape(1, size_n).contiguous(), -1
    if scale.ndim != 2:
        raise ValueError(
            f"unsupported FP8 scale shape {tuple(scale.shape)} for "
            f"weight {(size_n, size_k)}"
        )

    if scale.shape[1] == size_n and size_k % scale.shape[0] == 0:
        group_scales = scale
    elif scale.shape[0] == size_n and size_k % scale.shape[1] == 0:
        group_scales = scale.T
    elif size_n % scale.shape[0] == 0 and size_k % scale.shape[1] == 0:
        block_n = size_n // scale.shape[0]
        group_scales = scale.T.repeat_interleave(block_n, dim=1)
    else:
        raise ValueError(
            f"unsupported FP8 scale shape {tuple(scale.shape)} for "
            f"weight {(size_n, size_k)}"
        )
    group_size = size_k // group_scales.shape[0]
    if group_size not in {32, 64, 128}:
        raise ValueError(f"Marlin does not support FP8 group size {group_size}")
    return group_scales.contiguous(), group_size


def dequantize_fp8_weight(
    weight: Tensor,
    scale: Tensor | None,
    dtype: torch.dtype,
) -> Tensor:
    output = weight.to(dtype)
    if scale is None:
        return output
    scale = scale.to(device=weight.device, dtype=dtype)
    if scale.numel() == 1:
        return output * scale
    if scale.ndim == 1 and scale.numel() == weight.shape[0]:
        return output * scale.reshape(-1, 1)
    if scale.ndim == 2:
        size_n, size_k = weight.shape
        if size_n % scale.shape[0] or size_k % scale.shape[1]:
            raise ValueError(
                f"unsupported FP8 block scale {tuple(scale.shape)} for "
                f"weight {tuple(weight.shape)}"
            )
        expanded = scale.repeat_interleave(
            size_n // scale.shape[0], dim=0
        ).repeat_interleave(size_k // scale.shape[1], dim=1)
        return output * expanded
    raise ValueError(
        f"unsupported FP8 scale shape {tuple(scale.shape)} for "
        f"weight {tuple(weight.shape)}"
    )


class LowRankAdapter(nn.Module):
    def __init__(
        self,
        down: Tensor,
        up: Tensor,
        scale: float,
        dtype: torch.dtype,
        device: torch.device,
    ):
        super().__init__()
        self.register_buffer("down", down.to(device=device, dtype=dtype))
        self.register_buffer("up", up.to(device=device, dtype=dtype))
        self.scale = scale

    def forward(self, inputs: Tensor) -> Tensor:
        return F.linear(F.linear(inputs, self.down), self.up) * self.scale


def add_lora_adapter(
    linear: nn.Linear,
    down: Tensor,
    up: Tensor,
    scale: float,
    dtype: torch.dtype,
) -> None:
    adapters = getattr(linear, "_fp8_lora_adapters", None)
    if adapters is None:
        adapters = nn.ModuleList()
        linear.add_module("_fp8_lora_adapters", adapters)
    adapters.append(
        LowRankAdapter(down, up, scale, dtype, linear.weight.device)
    )


class MarlinFP8Linear(nn.Module):
    """``nn.Linear`` replacement using FP8 weights and BF16/FP16 activations."""

    def __init__(
        self,
        qweight: Tensor,
        scales: Tensor,
        workspace: Tensor,
        in_features: int,
        out_features: int,
        bias: Tensor | None,
        adapters: nn.ModuleList | None = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("qweight", qweight)
        self.register_buffer("scales", scales)
        self.register_buffer("workspace", workspace)
        self.bias = (
            nn.Parameter(bias, requires_grad=False)
            if bias is not None
            else None
        )
        self.adapters = adapters or nn.ModuleList()

    @classmethod
    def from_weight(
        cls,
        weight: Tensor,
        input_dtype: torch.dtype,
        *,
        weight_scale: Tensor | None = None,
        bias: Tensor | None = None,
        adapters: nn.ModuleList | None = None,
    ) -> "MarlinFP8Linear":
        if input_dtype not in MARLIN_INPUT_DTYPES:
            raise TypeError(
                "Marlin FP8 requires float16 or bfloat16 activations, "
                f"got {input_dtype}"
            )
        if weight.device.type != "cuda":
            raise ValueError("Marlin FP8 weights must be loaded on CUDA")
        size_n, size_k = weight.shape
        if size_k % MARLIN_MIN_THREAD_K or size_n % MARLIN_MIN_THREAD_N:
            raise ValueError(
                "Marlin FP8 linear dimensions must be divisible by "
                f"K={MARLIN_MIN_THREAD_K} and N={MARLIN_MIN_THREAD_N}, "
                f"got K={size_k}, N={size_n}"
            )

        from sgl_kernel import gptq_marlin_repack

        qweight = gptq_marlin_repack(
            _pack_fp8_weight(weight),
            torch.empty(0, dtype=torch.int, device=weight.device),
            size_k,
            size_n,
            8,
        )
        scales, group_size = _channel_group_scales(
            weight_scale,
            size_k,
            size_n,
            input_dtype,
            weight.device,
        )
        scales = _fuse_fp8_exponent_bias(
            _permute_scales(scales, size_k, size_n, group_size)
        )
        workspace_size = max(
            torch.cuda.get_device_properties(weight.device).multi_processor_count,
            (size_n // MARLIN_MIN_THREAD_N) * MARLIN_MAX_PARALLEL,
        )
        workspace = torch.zeros(
            workspace_size,
            dtype=torch.int,
            device=weight.device,
        )
        converted_bias = (
            bias.detach().to(dtype=input_dtype) if bias is not None else None
        )
        return cls(
            qweight,
            scales,
            workspace,
            size_k,
            size_n,
            converted_bias,
            adapters,
        )

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        input_dtype: torch.dtype,
        weight_scale: Tensor | None = None,
    ) -> "MarlinFP8Linear":
        return cls.from_weight(
            linear.weight,
            input_dtype,
            weight_scale=weight_scale,
            bias=linear.bias,
            adapters=getattr(linear, "_fp8_lora_adapters", None),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.dtype not in MARLIN_INPUT_DTYPES:
            raise TypeError(
                "Marlin FP8 requires float16 or bfloat16 activations, "
                f"got {inputs.dtype}"
            )
        if inputs.shape[-1] != self.in_features:
            raise ValueError(
                f"expected input width {self.in_features}, got {inputs.shape[-1]}"
            )

        from sgl_kernel import gptq_marlin_gemm
        from sgl_kernel.scalar_type import scalar_types

        flat = inputs.reshape(-1, self.in_features)
        output = gptq_marlin_gemm(
            flat,
            None,
            self.qweight,
            self.scales,
            None,
            None,
            None,
            None,
            self.workspace,
            scalar_types.float8_e4m3fn,
            flat.shape[0],
            self.out_features,
            self.in_features,
            use_atomic_add=False,
            use_fp32_reduce=True,
        ).reshape(inputs.shape[:-1] + (self.out_features,))
        if self.bias is not None:
            output.add_(self.bias)
        for adapter in self.adapters:
            output.add_(adapter(inputs))
        return output

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, adapters={len(self.adapters)}"
        )


class ScaledFP8Embedding(nn.Module):
    """Embedding lookup that dequantizes only the selected FP8 rows."""

    def __init__(
        self,
        weight: Tensor,
        scale: Tensor | None,
        output_dtype: torch.dtype,
    ):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer(
            "scale",
            torch.ones((), device=weight.device, dtype=output_dtype)
            if scale is None
            else scale.to(device=weight.device, dtype=output_dtype),
        )
        self.output_dtype = output_dtype

    def forward(self, indices: Tensor) -> Tensor:
        selected = self.weight.view(torch.uint8)[indices].view(self.weight.dtype)
        output = selected.to(self.output_dtype)
        if self.scale.numel() == 1:
            return output * self.scale
        if self.scale.numel() == self.weight.shape[0]:
            return output * self.scale[indices].unsqueeze(-1)
        raise ValueError(
            f"unsupported embedding FP8 scale shape {tuple(self.scale.shape)}"
        )


@dataclass(frozen=True)
class MarlinConversion:
    converted: int
    skipped_unaligned: tuple[str, ...]


def convert_fp8_linears(
    model: nn.Module,
    input_dtype: torch.dtype,
    weight_scales: Mapping[str, Tensor] | None = None,
) -> MarlinConversion:
    """Replace aligned FP8 ``nn.Linear`` modules with Marlin implementations."""
    scales = weight_scales or {}
    skipped: list[str] = []
    converted = 0

    def recurse(parent: nn.Module, prefix: str = "") -> None:
        nonlocal converted
        for child_name, child in list(parent.named_children()):
            name = f"{prefix}.{child_name}" if prefix else child_name
            if not isinstance(child, nn.Linear):
                recurse(child, name)
                continue
            if child.weight.dtype != torch.float8_e4m3fn:
                continue
            scale = scales.get(f"{name}.weight")
            if (
                child.in_features % MARLIN_MIN_THREAD_K
                or child.out_features % MARLIN_MIN_THREAD_N
            ):
                child.weight = nn.Parameter(
                    dequantize_fp8_weight(child.weight, scale, input_dtype),
                    requires_grad=False,
                )
                if child.bias is not None:
                    child.bias = nn.Parameter(
                        child.bias.to(input_dtype),
                        requires_grad=False,
                    )
                adapters = getattr(child, "_fp8_lora_adapters", ())
                for adapter in adapters:
                    delta = torch.mm(
                        adapter.up.float(),
                        adapter.down.float(),
                    )
                    child.weight.add_(
                        (adapter.scale * delta).to(input_dtype)
                    )
                if adapters:
                    del child._modules["_fp8_lora_adapters"]
                skipped.append(name)
                continue
            setattr(
                parent,
                child_name,
                MarlinFP8Linear.from_linear(child, input_dtype, scale),
            )
            converted += 1

    recurse(model)
    return MarlinConversion(converted, tuple(skipped))
