"""Native CUDA FP8 linear layers with dynamic activation quantization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor, nn

from .marlin import dequantize_fp8_weight
from .quantization import (
    COMPUTE_DTYPES,
    FLOAT8_DTYPES,
    get_low_rank_adapters,
    pop_low_rank_adapters,
)

NATIVE_FP8_MIN_CAPABILITY = (8, 9)
NATIVE_FP8_DTYPES = tuple(
    dtype
    for dtype in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e5m2", None),
    )
    if dtype is not None
)
NATIVE_FP8_ALIGNMENT = 16


def device_supports_native_fp8(
    device: str | torch.device,
    input_dtype: torch.dtype | None = None,
) -> bool:
    """Return whether PyTorch can run scaled FP8 GEMMs on this CUDA device."""
    device = torch.device(device)
    if (
        device.type != "cuda"
        or not torch.cuda.is_available()
        or not hasattr(torch, "_scaled_mm")
        or not NATIVE_FP8_DTYPES
    ):
        return False
    if input_dtype is not None and input_dtype not in COMPUTE_DTYPES:
        return False
    try:
        capability = torch.cuda.get_device_capability(device)
    except (AssertionError, RuntimeError):
        return False
    if capability < NATIVE_FP8_MIN_CAPABILITY:
        return False
    return capability >= (9, 0) or input_dtype in {None, torch.bfloat16}


def _linear_weight_scale(
    scale: Tensor | None,
    out_features: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor | None:
    if scale is None:
        return torch.ones((1, out_features), dtype=dtype, device=device)
    scale = scale.to(device=device, dtype=dtype)
    if scale.numel() == 1:
        return scale.reshape(1, 1).expand(1, out_features).contiguous()
    if scale.ndim == 1 and scale.numel() == out_features:
        return scale.reshape(1, out_features)
    if scale.ndim == 2 and scale.shape in {(out_features, 1), (1, out_features)}:
        return scale.reshape(1, out_features)
    return None


def _dynamic_per_row_quantize(inputs: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    maximum = torch.finfo(dtype).max
    row_max = inputs.float().abs().amax(dim=1, keepdim=True)
    scale = torch.where(row_max > 0, row_max / maximum, torch.ones_like(row_max))
    quantized = (inputs.float() / scale).clamp(-maximum, maximum).to(dtype)
    return quantized, scale


class NativeFP8Linear(nn.Module):
    """``nn.Linear`` replacement using Hopper FP8 tensor cores."""

    def __init__(
        self,
        weight: Tensor,
        weight_scale: Tensor,
        input_dtype: torch.dtype,
        bias: Tensor | None,
        adapters: nn.ModuleList | None = None,
    ):
        super().__init__()
        self.in_features = weight.shape[1]
        self.out_features = weight.shape[0]
        self.input_dtype = input_dtype
        self.register_buffer("weight", weight)
        self.register_buffer("weight_scale", weight_scale)
        self.bias = (
            nn.Parameter(bias.to(input_dtype), requires_grad=False)
            if bias is not None
            else None
        )
        self.adapters = adapters or nn.ModuleList()

    def add_adapter(self, adapter: nn.Module) -> None:
        self.adapters.append(adapter)

    @classmethod
    def from_weight(
        cls,
        weight: Tensor,
        input_dtype: torch.dtype,
        *,
        weight_scale: Tensor | None = None,
        bias: Tensor | None = None,
        adapters: nn.ModuleList | None = None,
    ) -> "NativeFP8Linear":
        if input_dtype not in COMPUTE_DTYPES:
            raise TypeError(
                "native FP8 requires float16 or bfloat16 activations, "
                f"got {input_dtype}"
            )
        if weight.device.type != "cuda":
            raise ValueError("native FP8 weights must be loaded on CUDA")
        if weight.dtype not in NATIVE_FP8_DTYPES or weight.ndim != 2:
            raise TypeError("native FP8 requires a 2D E4M3FN or E5M2 weight")
        if (
            weight.shape[0] % NATIVE_FP8_ALIGNMENT
            or weight.shape[1] % NATIVE_FP8_ALIGNMENT
        ):
            raise ValueError(
                "native FP8 linear dimensions must be divisible by "
                f"{NATIVE_FP8_ALIGNMENT}, got {tuple(weight.shape)}"
            )
        scale = _linear_weight_scale(
            weight_scale,
            weight.shape[0],
            torch.float32,
            weight.device,
        )
        if scale is None:
            raise ValueError(
                f"native FP8 does not support weight scale shape "
                f"{tuple(weight_scale.shape)}"
            )
        return cls(weight, scale, input_dtype, bias, adapters)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        input_dtype: torch.dtype,
        weight_scale: Tensor | None = None,
    ) -> "NativeFP8Linear":
        return cls.from_weight(
            linear.weight,
            input_dtype,
            weight_scale=weight_scale,
            bias=linear.bias,
            adapters=get_low_rank_adapters(linear),
        )

    def quantize_inputs(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        if inputs.dtype != self.input_dtype:
            raise TypeError(
                f"native FP8 requires {self.input_dtype} activations, "
                f"got {inputs.dtype}"
            )
        if inputs.shape[-1] != self.in_features:
            raise ValueError(
                f"expected input width {self.in_features}, got {inputs.shape[-1]}"
            )
        flat = inputs.reshape(-1, self.in_features)
        return _dynamic_per_row_quantize(
            flat,
            torch.float8_e4m3fn,
        )

    def forward(
        self,
        inputs: Tensor,
        *,
        quantized_inputs: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        quantized, input_scale = (
            self.quantize_inputs(inputs)
            if quantized_inputs is None
            else quantized_inputs
        )
        output = torch._scaled_mm(
            quantized,
            self.weight.t(),
            scale_a=input_scale,
            scale_b=self.weight_scale,
            bias=None,
            out_dtype=self.input_dtype,
            use_fast_accum=True,
        ).reshape(inputs.shape[:-1] + (self.out_features,))
        # CUDA rowwise FP8 GEMMs do not support fused bias for every shape.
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


@dataclass(frozen=True)
class NativeFP8Conversion:
    converted: int
    skipped: tuple[str, ...]


def linear_group(inputs: Tensor, linears: tuple[nn.Module, ...]) -> tuple[Tensor, ...]:
    """Reuse activation quantization across projections of the same input."""
    prepared: dict[tuple, tuple[Tensor, Tensor]] = {}
    outputs = []
    for linear in linears:
        if isinstance(linear, NativeFP8Linear):
            key = (linear.in_features, linear.input_dtype)
            if key not in prepared:
                prepared[key] = linear.quantize_inputs(inputs)
            outputs.append(linear(inputs, quantized_inputs=prepared[key]))
        else:
            outputs.append(linear(inputs))
    return tuple(outputs)


def convert_native_fp8_linears(
    model: nn.Module,
    input_dtype: torch.dtype,
    weight_scales: Mapping[str, Tensor] | None = None,
) -> NativeFP8Conversion:
    """Replace compatible FP8 linears and dequantize unsupported ones."""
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
            if child.weight.dtype not in FLOAT8_DTYPES:
                continue
            scale = scales.get(f"{name}.weight")
            native_scale = _linear_weight_scale(
                scale,
                child.out_features,
                torch.float32,
                child.weight.device,
            )
            compatible = (
                child.weight.dtype in NATIVE_FP8_DTYPES
                and child.in_features % NATIVE_FP8_ALIGNMENT == 0
                and child.out_features % NATIVE_FP8_ALIGNMENT == 0
                and native_scale is not None
            )
            if compatible:
                setattr(
                    parent,
                    child_name,
                    NativeFP8Linear.from_linear(child, input_dtype, scale),
                )
                converted += 1
                continue

            child.weight = nn.Parameter(
                dequantize_fp8_weight(child.weight, scale, input_dtype),
                requires_grad=False,
            )
            if child.bias is not None:
                child.bias = nn.Parameter(
                    child.bias.to(input_dtype),
                    requires_grad=False,
                )
            adapters = pop_low_rank_adapters(child) or ()
            for adapter in adapters:
                child.weight.add_(adapter.weight_delta().to(input_dtype))
            skipped.append(name)

    recurse(model)
    return NativeFP8Conversion(converted, tuple(skipped))
