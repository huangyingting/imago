"""INT8 ConvRot checkpoint parsing and accelerated linear layers."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import torch
from .. import cuda_capture
from torch import Tensor, nn

from . import (
    AdapterHost,
    CHECKPOINT_KEY_PREFIXES,
    COMPUTE_DTYPES,
    CheckpointState,
    LowRankAdapter,
    get_low_rank_adapters,
    strip_checkpoint_prefix,
)


INT8_BACKENDS = ("auto", "kernel", "convert")
_MISSING = object()
_OUTPUT_DTYPE_CODE = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
}


@dataclass(frozen=True)
class ConvRotSpec:
    scale: Tensor
    group_size: int = 256
    convrot: bool = True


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


def device_supports_int8_attention(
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
        # comfy_kitchen.int8_attention is tuned for Ampere/Ada (SM80-SM89).
        # On Hopper+ (SM90+, e.g. H100), native cuDNN WGMMA BF16 SDPA is
        # significantly faster and lossless, so skip INT8 attention there.
        if capability < (8, 0) or capability >= (9, 0):
            return False
        import comfy_kitchen as kernel_library

        backends = kernel_library.list_backends()
    except (ImportError, AssertionError, RuntimeError):
        return False
    return bool(
        backends.get("cuda", {}).get("available")
        and hasattr(torch.ops.comfy_kitchen, "int8_attention")
    )


#: Shortest query/key sequence length where SM80/SM89 INT8 attention beats
#: PyTorch FlashAttention on A100 (0.42x-0.87x slower for L <= 2048; >=1.04x
#: at L = 3072 and 1.18x-1.33x at L = 9216).
INT8_ATTENTION_MIN_SEQ_LEN = 3072
_INT8_ATTENTION_OPTION_KEYS = frozenset({"is_causal", "scale"})


def int8_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    scale: float | None = None,
) -> Tensor:
    """INT8-quantized flash attention (native GQA, torch.compile fullgraph-safe)."""
    import comfy_kitchen as _kernel_library  # noqa: F401

    return torch.ops.comfy_kitchen.int8_attention(q, k, v, scale)


def scaled_dot_product_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    use_int8: bool,
    attn_mask: Tensor | None = None,
    **options,
) -> Tensor:
    """Attention over ``(B, H, L, D)``: the INT8 kernel when ``use_int8`` is
    set and it takes the inputs (CUDA, BF16/FP16, head dim 64 or 128, no
    mask, non-causal, sequence length >= :data:`INT8_ATTENTION_MIN_SEQ_LEN`),
    else PyTorch's SDPA with ``attn_mask`` and ``options``."""
    if (
        use_int8
        and attn_mask is None
        and not options.get("is_causal", False)
        and (not options or _INT8_ATTENTION_OPTION_KEYS.issuperset(options))
        and q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.shape[-1] in (64, 128)
        and q.shape[-2] >= INT8_ATTENTION_MIN_SEQ_LEN
        and k.shape[-2] >= INT8_ATTENTION_MIN_SEQ_LEN
    ):
        return int8_attention(q, k, v, scale=options.get("scale"))
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, **options)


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


def _header_layer_configs(metadata: Mapping[str, object] | None) -> Mapping[str, object]:
    if not metadata:
        return {}
    payload = metadata.get("_quantization_metadata")
    if payload is None:
        if "layers" not in metadata:
            return {}
        payload = metadata
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ValueError("_quantization_metadata is not valid JSON") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("_quantization_metadata must contain a JSON object")
    layers = payload.get("layers")
    if layers is None:
        if payload.get("format") in ("int8_convrot", "int8_tensorwise"):
            raise ValueError("_quantization_metadata INT8 layers must be an object")
        return {}
    if not isinstance(layers, Mapping) or not all(
        isinstance(key, str) for key in layers
    ):
        raise ValueError("_quantization_metadata layers must be an object keyed by layer")
    return layers


def _header_config(
    layers: Mapping[str, object],
    base: str,
) -> object:
    base_key = strip_checkpoint_prefix(base)
    candidates = [base, base_key, *(prefix + base_key for prefix in CHECKPOINT_KEY_PREFIXES)]
    return next((layers[key] for key in candidates if key in layers), _MISSING)


def extract_int8_convrot(
    state: Mapping[str, Tensor],
    metadata: Mapping[str, object] | None = None,
) -> tuple[dict[str, Tensor], dict[str, ConvRotSpec]]:
    """Remove embedded or file-header ConvRot metadata and validate each weight."""
    if metadata is None and isinstance(state, CheckpointState):
        metadata = state.metadata
    cleaned = dict(state)
    specs: dict[str, ConvRotSpec] = {}
    header_layers = _header_layer_configs(metadata)

    def add_spec(base: str, config: object, marker_key: str | None = None) -> None:
        label = marker_key or f"_quantization_metadata layer {base!r}"
        if not isinstance(config, Mapping):
            raise ValueError(f"{label} must contain a JSON object")
        weight_key = f"{base}.weight"
        weight = state.get(weight_key)
        quant_format = config.get("format")
        if quant_format not in (None, "int8_tensorwise", "int8_convrot"):
            if weight is not None and weight.dtype == torch.int8:
                raise ValueError(f"{label} uses unsupported INT8 format {quant_format!r}")
            return
        if weight is None or weight.dtype != torch.int8:
            if marker_key is not None and quant_format is None:
                return
            if marker_key is None:
                return
        params = config.get("params", {})
        if not isinstance(params, dict):
            params = {}
        convrot = bool(config.get("convrot", params.get("convrot", False)))
        if not convrot and quant_format != "int8_tensorwise":
            raise ValueError(f"{label} uses unsupported non-ConvRot INT8")

        scale_key = f"{base}.weight_scale"
        scale = state.get(scale_key)
        if weight is None or weight.dtype != torch.int8 or weight.ndim != 2:
            raise ValueError(
                f"{label} requires a 2D INT8 tensor at {weight_key}"
            )
        if convrot:
            group_size = config.get(
                "convrot_groupsize",
                params.get("convrot_groupsize", 256),
            )
            if not isinstance(group_size, int) or not _valid_group_size(group_size):
                raise ValueError(
                    f"{label} has invalid ConvRot group size {group_size!r}"
                )
            if weight.shape[1] % group_size:
                raise ValueError(
                    f"{weight_key} width {weight.shape[1]} is not divisible by "
                    f"ConvRot group size {group_size}"
                )
            if scale is None or scale.numel() != weight.shape[0]:
                raise ValueError(
                    f"{label} requires {weight.shape[0]} row scales at {scale_key}"
                )
            row_scale = scale.float()
        else:
            group_size = 0
            if scale is None or scale.numel() not in (1, weight.shape[0]):
                raise ValueError(
                    f"{label} requires 1 scalar or {weight.shape[0]} row scales at {scale_key}"
                )
            row_scale = (
                scale.float().reshape(1).expand(weight.shape[0]).clone()
                if scale.numel() == 1
                else scale.float()
            )

        specs[weight_key] = ConvRotSpec(row_scale, group_size, convrot=convrot)
        if marker_key is not None:
            cleaned.pop(marker_key)
        cleaned.pop(scale_key)

    for key, marker in state.items():
        if key.endswith(".comfy_quant"):
            add_spec(
                key[: -len(".comfy_quant")],
                _parse_quant_config(key, marker),
                key,
            )
    for key, weight in state.items():
        if (
            not key.endswith(".weight")
            or weight.dtype != torch.int8
            or key in specs
        ):
            continue
        base = key[: -len(".weight")]
        if (config := _header_config(header_layers, base)) is not _MISSING:
            add_spec(base, config)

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
    if not spec.convrot:
        return (weight.float() * scale).to(dtype)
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


class ConvRotInt8Linear(AdapterHost):
    """W8A8 ConvRot linear backed by installed INT8 tensor-core kernels."""

    merges_static_adapters = True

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
        import comfy_kitchen as _kernel_library  # noqa: F401

        self.in_features = weight.shape[1]
        self.out_features = weight.shape[0]
        self.group_size = spec.group_size
        self.convrot = spec.convrot
        self.input_dtype = input_dtype
        self._dtype_code = _OUTPUT_DTYPE_CODE[input_dtype]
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
        self._init_adapters(adapters)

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

    def forward(
        self,
        inputs: Tensor,
        *,
        input_act: str | None = None,
    ) -> Tensor:
        if inputs.dtype != self.input_dtype:
            raise TypeError(
                f"INT8 ConvRot expected {self.input_dtype} activations, "
                f"got {inputs.dtype}"
            )
        output = torch.ops.comfy_kitchen.int8_linear(
            inputs,
            self.qweight,
            self.weight_scale,
            self.bias,
            self._dtype_code,
            self.convrot,
            self.group_size,
            input_act,
            None,
            0.0,
            None,
            None,
            False,
        )
        if input_act is not None:
            return output
        return self._add_adapter_outputs(output, inputs)


def quantize_linear_to_int8_convrot(
    linear: nn.Linear,
    *,
    group_size: int | None = None,
) -> ConvRotInt8Linear | None:
    """Dynamically quantize a CUDA compute-dtype nn.Linear to ConvRot INT8."""
    if type(linear) is not nn.Linear:
        return None
    weight = linear.weight
    if (
        not weight.is_cuda
        or weight.dtype not in COMPUTE_DTYPES
        or weight.ndim != 2
        or weight.shape[0] % 16 != 0
        or get_low_rank_adapters(linear) is not None
    ):
        return None
    if group_size is None:
        if weight.shape[1] % 256 == 0:
            resolved_group_size = 256
        elif weight.shape[1] % 64 == 0:
            resolved_group_size = 64
        else:
            return None
    else:
        if weight.shape[1] % group_size != 0:
            return None
        resolved_group_size = group_size
    import comfy_kitchen as _kernel_library  # noqa: F401

    if not hasattr(torch.ops.comfy_kitchen, "quantize_int8_convrot_weight"):
        return None
    with torch.no_grad():
        qweight, weight_scale = (
            torch.ops.comfy_kitchen.quantize_int8_convrot_weight(
                weight.detach().contiguous(),
                resolved_group_size,
            )
        )
    return ConvRotInt8Linear(
        qweight,
        ConvRotSpec(weight_scale.reshape(-1), resolved_group_size),
        weight.dtype,
        linear.bias,
    )


def quantize_blocks_to_int8_convrot(
    blocks: nn.ModuleList | Sequence[nn.Module],
    *,
    group_size: int | None = None,
    skip_names: frozenset[str] = frozenset(),
) -> int:
    """Replace eligible CUDA nn.Linear layers inside transformer blocks with INT8."""
    converted = 0

    def recurse(parent: nn.Module) -> None:
        nonlocal converted
        for child_name, child in list(parent.named_children()):
            if child_name in skip_names:
                continue
            if type(child) is nn.Linear:
                quantized = quantize_linear_to_int8_convrot(
                    child, group_size=group_size
                )
                if quantized is not None:
                    setattr(parent, child_name, quantized)
                    converted += 1
            else:
                recurse(child)

    for block in blocks:
        recurse(block)
    return converted


def prequantized(model: nn.Module) -> bool:
    """Whether ``model`` already runs quantized weights (INT8, native FP8 or Marlin)."""
    return any(getattr(model, flag, False) for flag in ("_uses_int8", "_uses_native_fp8", "_uses_marlin"))


def quantize_turbo(
    model: nn.Module,
    blocks: nn.ModuleList | Sequence[nn.Module],
    device: torch.device | str,
    dtype: torch.dtype,
    *,
    label: str,
) -> int:
    """The turbo acceleration mode for every model: ConvRot INT8 for the
    linears of ``blocks`` when ``model`` is not already quantized and the
    device supports INT8. Returns how many linears were converted."""
    if prequantized(model) or not device_supports_int8(device, dtype):
        return 0
    converted = quantize_blocks_to_int8_convrot(blocks)
    if converted:
        model._uses_int8 = True
        cuda_capture.empty_cache()
        logging.getLogger(__name__).info(
            "%s: quantized %d linears to ConvRot INT8 (turbo)", label, converted,
        )
    return converted


def enable_int8_attention(
    attentions: Iterable[nn.Module],
    device: torch.device | str,
    dtype: torch.dtype,
    *,
    label: str,
) -> int:
    """The attention half of turbo for every model: switch each module in
    ``attentions`` to INT8 attention when the device runs it. Returns how many
    modules were switched."""
    if not device_supports_int8_attention(device, dtype):
        return 0
    count = 0
    for module in attentions:
        module._use_int8_attention = True
        count += 1
    if count:
        logging.getLogger(__name__).info("%s: INT8 attention on %d layers (turbo)", label, count)
    return count


def fuse_convrot_int8_linears(
    linears: Sequence[ConvRotInt8Linear],
) -> ConvRotInt8Linear | None:
    """Concatenate parallel ConvRotInt8Linear layers that share the same input."""
    if len(linears) < 2 or not all(
        isinstance(layer, ConvRotInt8Linear) for layer in linears
    ):
        return None
    first = linears[0]
    if any(
        layer.in_features != first.in_features
        or layer.group_size != first.group_size
        or layer.convrot != first.convrot
        or layer.input_dtype != first.input_dtype
        or layer.qweight.device != first.qweight.device
        for layer in linears[1:]
    ):
        return None
    for layer in linears:
        for adapter in layer.adapters:
            if not (
                isinstance(adapter, LowRankAdapter) and adapter.gate is None
            ):
                return None

    qweight = torch.cat([layer.qweight for layer in linears], dim=0).contiguous()
    weight_scale = torch.cat(
        [layer.weight_scale for layer in linears], dim=0
    ).reshape(-1)
    if any(layer.bias is not None for layer in linears):
        bias = torch.cat(
            [
                layer.bias.detach()
                if layer.bias is not None
                else torch.zeros(
                    layer.out_features,
                    device=first.qweight.device,
                    dtype=first.input_dtype,
                )
                for layer in linears
            ],
            dim=0,
        )
    else:
        bias = None

    total_out = sum(layer.out_features for layer in linears)
    downs: list[Tensor] = []
    ups: list[Tensor] = []
    row_offset = 0
    for layer in linears:
        for adapter in layer.adapters:
            assert isinstance(adapter, LowRankAdapter)
            rank = adapter.down.shape[0]
            downs.append(adapter.down)
            padded_up = torch.zeros(
                total_out,
                rank,
                device=first.qweight.device,
                dtype=first.input_dtype,
            )
            padded_up[row_offset : row_offset + layer.out_features].copy_(
                adapter.up * adapter.scale
            )
            ups.append(padded_up)
        row_offset += layer.out_features

    adapters = nn.ModuleList()
    if downs:
        adapters.append(
            LowRankAdapter(
                torch.cat(downs, dim=0).contiguous(),
                torch.cat(ups, dim=1).contiguous(),
                1.0,
                first.input_dtype,
                first.qweight.device,
            )
        )
    return ConvRotInt8Linear(
        qweight,
        ConvRotSpec(weight_scale, first.group_size, convrot=first.convrot),
        first.input_dtype,
        bias,
        adapters=adapters,
    )


def takes_swiglu_input(down: nn.Module) -> bool:
    """Whether ``down`` applies SwiGLU to a fused gate/up output itself while
    quantizing it: a ConvRot INT8 layer without adapters whose groups tile
    its input."""
    return (
        isinstance(down, ConvRotInt8Linear)
        and len(down.adapters) == 0
        and down.convrot
        and down.group_size > 0
        and down.in_features % down.group_size == 0
    )


def swiglu_down(down: nn.Module, gate_up: Tensor, *, fused: bool) -> Tensor:
    """``down(silu(gate) * up)`` from a fused gate/up projection's output;
    ``fused`` when ``down`` :func:`takes_swiglu_input`."""
    if fused:
        return down(gate_up, input_act="swiglu")
    gate, up = gate_up.chunk(2, dim=-1)
    return down(torch.nn.functional.silu(gate).mul_(up))


def fuse_parallel_linears(linears: Sequence[nn.Module]) -> nn.Module | None:
    """One layer computing parallel projections that share an input, so they
    run as a single GEMM: ConvRot INT8 layers or compute-dtype ``nn.Linear``.
    ``None`` when they cannot fuse (mixed kinds, adapters, hooks, shapes)."""
    if len(linears) < 2:
        return None
    if all(isinstance(layer, ConvRotInt8Linear) for layer in linears):
        return fuse_convrot_int8_linears(linears)  # type: ignore[arg-type]
    first = linears[0]
    if any(
        type(layer) is not nn.Linear
        or get_low_rank_adapters(layer) is not None
        or bool(layer._forward_hooks)
        or layer.in_features != first.in_features
        or layer.weight.device != first.weight.device
        or layer.weight.dtype != first.weight.dtype
        for layer in linears
    ):
        return None
    has_bias = any(layer.bias is not None for layer in linears)
    fused = nn.Linear(
        first.in_features,
        sum(layer.out_features for layer in linears),
        bias=has_bias,
        device=first.weight.device,
        dtype=first.weight.dtype,
    )
    with torch.no_grad():
        fused.weight.copy_(torch.cat([layer.weight for layer in linears], dim=0))
        if fused.bias is not None:
            fused.bias.copy_(torch.cat([
                layer.bias if layer.bias is not None
                else torch.zeros(layer.out_features, device=first.weight.device, dtype=first.weight.dtype)
                for layer in linears
            ]))
    return fused.requires_grad_(False)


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
