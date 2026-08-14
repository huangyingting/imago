"""INT8 ConvRot checkpoint parsing and accelerated linear layers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor, nn

from .quantization import COMPUTE_DTYPES, get_low_rank_adapters


INT8_BACKENDS = ("auto", "kernel", "convert")


@dataclass(frozen=True)
class ConvRotSpec:
    scale: Tensor
    group_size: int


def device_supports_int8(
    device: str | torch.device,
    input_dtype: torch.dtype | None = None,
) -> bool:
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    if input_dtype is not None and input_dtype not in COMPUTE_DTYPES:
        return False
    try:
        capability = torch.cuda.get_device_capability(device)
        if capability < (7, 5):
            return False
        if input_dtype == torch.bfloat16 and capability < (8, 0):
            return False
        import comfy_kitchen as kernel_library

        backends = kernel_library.list_backends()
    except (ImportError, AssertionError, RuntimeError):
        return False
    return any(
        backends.get(name, {}).get("available")
        and "int8_linear" in backends[name].get("capabilities", ())
        for name in ("cuda", "triton")
    )


def resolve_int8_backend(
    requested: str,
    device: str | torch.device,
    dtype: torch.dtype,
) -> str:
    if requested not in INT8_BACKENDS:
        raise ValueError(f"unsupported INT8 ConvRot backend {requested!r}")
    if requested == "convert":
        return requested
    if device_supports_int8(device, dtype):
        return "kernel"
    if requested == "kernel":
        raise RuntimeError(
            f"INT8 ConvRot kernels are not supported on "
            f"{torch.device(device)} with {dtype}"
        )
    return "convert"


def converted_int8_state_nbytes(
    state: Mapping[str, Tensor],
    specs: Mapping[str, ConvRotSpec],
    dtype: torch.dtype,
) -> int:
    """Estimate checkpoint storage after expanding marked weights."""
    compute_element_size = torch.empty((), dtype=dtype).element_size()
    return sum(
        tensor.numel()
        * (
            compute_element_size
            if key in specs
            else tensor.element_size()
        )
        for key, tensor in state.items()
    )


def _parse_quant_config(key: str, tensor: Tensor) -> dict:
    try:
        payload = bytes(tensor.to(torch.uint8).tolist()).decode().rstrip("\x00")
        config = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{key} is not valid UTF-8 JSON") from exc
    if not isinstance(config, dict):
        raise ValueError(f"{key} must contain a JSON object")
    return config


def _valid_group_size(group_size: int) -> bool:
    if group_size < 4:
        return False
    while group_size % 4 == 0:
        group_size //= 4
    return group_size == 1


def extract_int8_convrot(
    state: Mapping[str, Tensor],
) -> tuple[dict[str, Tensor], dict[str, ConvRotSpec]]:
    """Remove INT8 ConvRot metadata/scales and validate every marked weight."""
    cleaned = dict(state)
    specs: dict[str, ConvRotSpec] = {}
    for key, marker in state.items():
        if not key.endswith(".comfy_quant"):
            continue
        config = _parse_quant_config(key, marker)
        base = key[: -len(".comfy_quant")]
        weight_key = f"{base}.weight"
        weight = state.get(weight_key)
        quant_format = config.get("format")
        if (
            quant_format not in {None, "int8_tensorwise"}
            or (
                quant_format is None
                and (weight is None or weight.dtype != torch.int8)
            )
        ):
            continue
        params = config.get("params", {})
        if not isinstance(params, dict):
            params = {}
        if not config.get("convrot", params.get("convrot", False)):
            raise ValueError(f"{key} uses unsupported non-ConvRot INT8")
        group_size = config.get(
            "convrot_groupsize",
            params.get("convrot_groupsize", 256),
        )
        if not isinstance(group_size, int) or not _valid_group_size(group_size):
            raise ValueError(
                f"{key} has invalid ConvRot group size {group_size!r}"
            )

        scale_key = f"{base}.weight_scale"
        scale = state.get(scale_key)
        if weight is None or weight.dtype != torch.int8 or weight.ndim != 2:
            raise ValueError(
                f"{key} requires a 2D INT8 tensor at {weight_key}"
            )
        if weight.shape[1] % group_size:
            raise ValueError(
                f"{weight_key} width {weight.shape[1]} is not divisible by "
                f"ConvRot group size {group_size}"
            )
        if scale is None or scale.numel() != weight.shape[0]:
            raise ValueError(
                f"{key} requires {weight.shape[0]} row scales at {scale_key}"
            )

        specs[weight_key] = ConvRotSpec(scale.float(), group_size)
        cleaned.pop(key)
        cleaned.pop(scale_key)

    unmarked = [
        key
        for key, tensor in cleaned.items()
        if (
            key.endswith(".weight")
            and tensor.dtype == torch.int8
            and key not in specs
        )
    ]
    if unmarked:
        raise ValueError(
            f"INT8 weights are missing ConvRot metadata: {unmarked[:3]}"
        )
    return cleaned, specs


def regular_hadamard(
    size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Build the normalized regular Hadamard used by ConvRot."""
    if not _valid_group_size(size):
        raise ValueError(f"ConvRot group size must be a power of four, got {size}")
    base = torch.tensor(
        (
            (1, 1, 1, -1),
            (1, 1, -1, 1),
            (1, -1, 1, 1),
            (-1, 1, 1, 1),
        ),
        device=device,
        dtype=dtype,
    )
    output = base
    while output.shape[0] < size:
        output = torch.kron(output, base)
    return output / size**0.5


def dequantize_int8_convrot(
    weight: Tensor,
    spec: ConvRotSpec,
    dtype: torch.dtype,
    device: str | torch.device,
) -> Tensor:
    """Reconstruct a compute-dtype weight for the conversion fallback."""
    device = torch.device(device)
    weight = weight.to(device)
    scale = spec.scale.to(device=device, dtype=torch.float32).reshape(-1, 1)
    if device.type == "cuda" and dtype in COMPUTE_DTYPES:
        import comfy_kitchen as _kernel_library  # noqa: F401

        dtype_code = 1 if dtype == torch.float16 else 2
        return torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(
            weight,
            scale,
            spec.group_size,
            dtype_code,
        )
    dequantized = weight.float() * scale
    hadamard = regular_hadamard(
        spec.group_size,
        device=device,
        dtype=torch.float32,
    )
    shape = dequantized.shape
    return (
        torch.matmul(
            dequantized.reshape(shape[0], -1, spec.group_size),
            hadamard,
        )
        .reshape(shape)
        .to(dtype)
    )


class ConvRotInt8Linear(nn.Module):
    """W8A8 ConvRot linear backed by installed INT8 tensor-core kernels."""

    def __init__(
        self,
        weight: Tensor,
        spec: ConvRotSpec,
        input_dtype: torch.dtype,
        bias: Tensor | None,
        adapters: nn.ModuleList | None = None,
    ):
        super().__init__()
        if weight.device.type != "cuda":
            raise ValueError("INT8 ConvRot weights must be loaded on CUDA")
        if input_dtype not in COMPUTE_DTYPES:
            raise TypeError(
                "INT8 ConvRot requires float16 or bfloat16 activations"
            )
        self.in_features = weight.shape[1]
        self.out_features = weight.shape[0]
        self.group_size = spec.group_size
        self.input_dtype = input_dtype
        self.register_buffer("qweight", weight.detach().contiguous())
        self.register_buffer(
            "weight_scale",
            spec.scale.to(
                device=weight.device,
                dtype=torch.float32,
            ).reshape(-1, 1).contiguous(),
        )
        self.bias = (
            nn.Parameter(
                bias.detach().to(device=weight.device, dtype=input_dtype),
                requires_grad=False,
            )
            if bias is not None
            else None
        )
        self.adapters = adapters or nn.ModuleList()

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        spec: ConvRotSpec,
        input_dtype: torch.dtype,
    ) -> "ConvRotInt8Linear":
        return cls(
            linear.weight,
            spec,
            input_dtype,
            linear.bias,
            get_low_rank_adapters(linear),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.dtype != self.input_dtype:
            raise TypeError(
                f"INT8 ConvRot expected {self.input_dtype} activations, "
                f"got {inputs.dtype}"
            )
        import comfy_kitchen as kernel_library

        output = kernel_library.int8_linear(
            inputs,
            self.qweight,
            self.weight_scale,
            self.bias,
            inputs.dtype,
            True,
            self.group_size,
        )
        for adapter in self.adapters:
            output.add_(adapter(inputs))
        return output


def convert_int8_linears(
    model: nn.Module,
    specs: Mapping[str, ConvRotSpec],
    input_dtype: torch.dtype,
) -> int:
    """Replace every marked INT8 linear with its ConvRot kernel module."""
    converted = 0

    def recurse(parent: nn.Module, prefix: str = "") -> None:
        nonlocal converted
        for child_name, child in list(parent.named_children()):
            name = f"{prefix}.{child_name}" if prefix else child_name
            weight_key = f"{name}.weight"
            spec = specs.get(weight_key)
            if spec is None:
                recurse(child, name)
                continue
            if not isinstance(child, nn.Linear) or child.weight.dtype != torch.int8:
                raise RuntimeError(
                    f"INT8 ConvRot target {name!r} is not an INT8 linear"
                )
            setattr(
                parent,
                child_name,
                ConvRotInt8Linear.from_linear(child, spec, input_dtype),
            )
            converted += 1

    recurse(model)
    missing = set(specs) - {
        f"{name}.weight"
        for name, module in model.named_modules()
        if isinstance(module, ConvRotInt8Linear)
    }
    if missing:
        raise RuntimeError(
            f"INT8 ConvRot weights were not converted: {sorted(missing)[:3]}"
        )
    return converted
