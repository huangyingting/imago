"""Shared primitives for quantized model backends."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Collection, Literal, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

if TYPE_CHECKING:
    from .int8 import ConvRotSpec


COMPUTE_DTYPES = (torch.float16, torch.bfloat16)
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
#: FP8 backends that keep the weights in FP8 and run kernels on them.
FP8_KERNEL_BACKENDS = frozenset({"native", "marlin"})
AUTO_CONVERT_HEADROOM_BYTES = 12 * 1024**3
_ADAPTERS_NAME = "_quant_lora_adapters"
_AUTO_MEMORY_LOCK = threading.RLock()
_AUTO_MEMORY_RESERVATIONS: dict[str, int] = {}
QuantizationKind = Literal["compute", "fp8", "int8", "mixed"]
#: What checkpoints put before a diffusion model's own module names: single
#: file exports, bare ``diffusion_model`` and diffusers ``transformer``.
CHECKPOINT_KEY_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.")


def strip_checkpoint_prefix(key: str) -> str:
    """``key`` without its :data:`CHECKPOINT_KEY_PREFIXES` prefix."""
    for prefix in CHECKPOINT_KEY_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


def state_uses_float8(state: Mapping[str, Tensor]) -> bool:
    """Whether any tensor of a checkpoint state is stored in an FP8 dtype."""
    return any(tensor.dtype in FLOAT8_DTYPES for tensor in state.values())


class CheckpointState(dict[str, Tensor]):
    """Raw tensors with optional safetensors file metadata."""

    def __init__(
        self,
        state: Mapping[str, Tensor],
        metadata: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(state)
        self.metadata = metadata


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


@dataclass(frozen=True)
class QuantizedCheckpoint:
    """Normalized checkpoint tensors and backend-specific metadata."""

    state: dict[str, Tensor]
    kind: QuantizationKind
    fp8_scales: dict[str, Tensor]
    int8_specs: dict[str, ConvRotSpec]
    scaled_fp8: bool

    def select_prefix(
        self,
        prefix: str,
        expected_keys: Collection[str],
        *,
        label: str = "model",
    ) -> QuantizedCheckpoint:
        """Select model keys below a prefix and normalize their names."""

        def selected(mapping):
            return {
                key[len(prefix):]: value
                for key, value in mapping.items()
                if (
                    key.startswith(prefix)
                    and key[len(prefix):] in expected_keys
                )
            }

        return _build_quantized_checkpoint(
            selected(self.state),
            selected(self.fp8_scales),
            selected(self.int8_specs),
            self.scaled_fp8,
            label,
            reject_mixed=True,
        )

    def converted_nbytes(self, dtype: torch.dtype) -> int:
        """Estimate this checkpoint after compute-dtype conversion."""
        if self.kind == "mixed":
            raise RuntimeError(
                "select one model component before estimating a mixed checkpoint"
            )
        if self.kind == "int8":
            from .int8 import converted_int8_state_nbytes

            return converted_int8_state_nbytes(
                self.state,
                self.int8_specs,
                dtype,
            )
        return converted_state_nbytes(self.state, dtype)


def _build_quantized_checkpoint(
    state: dict[str, Tensor],
    fp8_scales: dict[str, Tensor],
    int8_specs: dict[str, ConvRotSpec],
    scaled_fp8: bool,
    label: str,
    *,
    reject_mixed: bool,
) -> QuantizedCheckpoint:
    uses_float8 = any(
        tensor.dtype in FLOAT8_DTYPES for tensor in state.values()
    )
    if int8_specs and uses_float8 and reject_mixed:
        raise ValueError(
            f"mixed INT8 ConvRot and FP8 {label} checkpoints are unsupported"
        )
    if int8_specs:
        kind: QuantizationKind = "mixed" if uses_float8 else "int8"
    else:
        kind = "fp8" if uses_float8 else "compute"
    return QuantizedCheckpoint(
        state,
        kind,
        fp8_scales,
        int8_specs,
        scaled_fp8 and uses_float8,
    )


def parse_quantized_checkpoint(
    state: Mapping[str, Tensor],
    *,
    label: str = "model",
    allow_mixed: bool = False,
    metadata: Mapping[str, object] | None = None,
) -> QuantizedCheckpoint:
    """Extract supported quantization metadata into one shared representation."""
    from .int8 import extract_int8_convrot
    from .marlin import extract_fp8_scale_metadata

    cleaned, int8_specs = extract_int8_convrot(state, metadata)
    cleaned, fp8_scales, scaled_fp8 = extract_fp8_scale_metadata(cleaned)
    return _build_quantized_checkpoint(
        cleaned,
        fp8_scales,
        int8_specs,
        scaled_fp8,
        label,
        reject_mixed=not allow_mixed,
    )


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


class LowRankAdapter(nn.Module):
    """Compute-dtype LoRA side adapter retained beside a base weight."""

    def __init__(
        self,
        down: Tensor,
        up: Tensor,
        scale: float,
        dtype: torch.dtype,
        device: torch.device,
        *,
        adapter_id: str | None = None,
        gate: Tensor | None = None,
    ):
        super().__init__()
        self.register_buffer("down", down.to(device=device, dtype=dtype))
        self.register_buffer("up", up.to(device=device, dtype=dtype))
        self.scale = scale
        self.adapter_id = adapter_id
        if gate is not None:
            if gate.numel() != 1:
                raise ValueError("runtime adapter gate must be a scalar")
            self.register_buffer("gate", gate, persistent=False)
        else:
            self.gate = None

    def forward(self, inputs: Tensor) -> Tensor:
        output = F.linear(F.linear(inputs, self.down), self.up) * self.scale
        if self.gate is not None:
            output.mul_(self.gate)
        return output

    def weight_delta(self) -> Tensor:
        return torch.mm(self.up.float(), self.down.float()) * self.scale


class KroneckerAdapter(nn.Module):
    """Apply a full-matrix LoKR without materializing its Kronecker product."""

    def __init__(
        self,
        w1: Tensor,
        w2: Tensor,
        scale: float,
        dtype: torch.dtype,
        device: torch.device,
    ):
        super().__init__()
        self.register_buffer("w1", w1.to(device=device, dtype=dtype))
        self.register_buffer("w2", w2.to(device=device, dtype=dtype))
        self.scale = scale

    def forward(self, inputs: Tensor) -> Tensor:
        split = inputs.reshape(*inputs.shape[:-1], self.w1.shape[1], self.w2.shape[1])
        output = F.linear(split, self.w2).transpose(-1, -2)
        output = F.linear(output, self.w1).transpose(-1, -2)
        return output.flatten(-2) * self.scale

    def weight_delta(self) -> Tensor:
        return torch.kron(self.w1.float(), self.w2.float()) * self.scale


def add_kronecker_adapter(
    linear: nn.Linear,
    w1: Tensor,
    w2: Tensor,
    scale: float,
    dtype: torch.dtype,
) -> None:
    """Attach a factorized LoKR to a packed linear backend."""
    expected = (linear.out_features, linear.in_features)
    actual = (
        (w1.shape[0] * w2.shape[0], w1.shape[1] * w2.shape[1])
        if w1.ndim == w2.ndim == 2
        else None
    )
    if actual != expected:
        raise ValueError(
            f"LoKR produced shape {actual} for weight {tuple(linear.weight.shape)}"
        )
    adapters = get_low_rank_adapters(linear)
    if adapters is None:
        adapters = nn.ModuleList()
        linear.add_module(_ADAPTERS_NAME, adapters)
    adapters.append(
        KroneckerAdapter(w1, w2, scale, dtype, linear.weight.device)
    )


def _apply_linear_adapters(
    module: nn.Module,
    inputs: tuple[Tensor, ...],
    output: Tensor,
) -> Tensor:
    adapters = get_low_rank_adapters(module)
    if adapters is None or not inputs:
        return output
    for adapter in adapters:
        output.add_(adapter(inputs[0]))
    return output


def add_low_rank_adapter(
    linear: nn.Linear,
    down: Tensor,
    up: Tensor,
    scale: float,
    dtype: torch.dtype,
    *,
    adapter_id: str | None = None,
    gate: Tensor | None = None,
) -> None:
    """Attach a side adapter to a compute or packed linear backend."""
    adapters = get_low_rank_adapters(linear)
    if adapters is None:
        adapters = nn.ModuleList()
        linear.add_module(_ADAPTERS_NAME, adapters)
    if gate is not None and not getattr(
        linear,
        "_runtime_adapter_hook",
        False,
    ):
        linear.register_forward_hook(_apply_linear_adapters)
        linear._runtime_adapter_hook = True
    adapters.append(
        LowRankAdapter(
            down,
            up,
            scale,
            dtype,
            linear.weight.device,
            adapter_id=adapter_id,
            gate=gate,
        )
    )


class AdapterHost(nn.Module):
    """A linear layer carrying unmerged adapters that it adds to its own
    output: the packed FP8/INT8 linears and :class:`AdaptedLinear`. With
    ``merges_static_adapters``, two or more ungated low-rank adapters run as
    one pair of GEMMs over their concatenated factors (a 3-adapter layer
    costs +26% over its base GEMM instead of +100% on an H100); the merged
    factors round differently, so a layer whose renders were made with
    separate adapters keeps them."""

    merges_static_adapters = False

    def _init_adapters(self, adapters: nn.ModuleList | None) -> None:
        self.adapters = adapters if adapters is not None else nn.ModuleList()
        self._refresh_adapters()

    def _refresh_adapters(self) -> None:
        static_low_rank = [
            adapter
            for adapter in self.adapters
            if isinstance(adapter, LowRankAdapter) and adapter.gate is None
        ]
        if self.merges_static_adapters and len(static_low_rank) >= 2:
            merged_down = torch.cat([adapter.down for adapter in static_low_rank], dim=0).contiguous()
            merged_up = torch.cat(
                [adapter.up * adapter.scale for adapter in static_low_rank], dim=1,
            ).contiguous()
            self.register_buffer("_merged_down", merged_down, persistent=False)
            self.register_buffer("_merged_up", merged_up, persistent=False)
            self._extra_adapters = nn.ModuleList(
                [adapter for adapter in self.adapters if not any(adapter is merged for merged in static_low_rank)]
            )
        else:
            # Registered (not plain attributes) so a later add_adapter can
            # re-register them with merged tensors.
            self.register_buffer("_merged_down", None, persistent=False)
            self.register_buffer("_merged_up", None, persistent=False)
            self._extra_adapters = self.adapters

    def add_adapter(self, adapter: nn.Module) -> None:
        self.adapters.append(adapter)
        self._refresh_adapters()

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, adapters={len(self.adapters)}"
        )

    def _add_adapter_outputs(self, output: Tensor, inputs: Tensor) -> Tensor:
        """``output`` plus every adapter's output for ``inputs``, in place."""
        if self._merged_down is not None:
            output.add_(F.linear(F.linear(inputs, self._merged_down), self._merged_up))
        for adapter in self._extra_adapters:
            output.add_(adapter(inputs))
        return output


class FP8Linear(AdapterHost):
    """A linear layer whose FP8 weights run on an FP8 kernel; each kernel
    implements ``from_weight``."""

    @classmethod
    def from_weight(
        cls,
        weight: Tensor,
        input_dtype: torch.dtype,
        *,
        weight_scale: Tensor | None = None,
        bias: Tensor | None = None,
        adapters: nn.ModuleList | None = None,
    ) -> "FP8Linear":
        raise NotImplementedError

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        input_dtype: torch.dtype,
        weight_scale: Tensor | None = None,
    ) -> "FP8Linear":
        """``linear``'s FP8 weight, bias and unmerged adapters on this kernel."""
        return cls.from_weight(
            linear.weight,
            input_dtype,
            weight_scale=weight_scale,
            bias=linear.bias,
            adapters=get_low_rank_adapters(linear),
        )


class AdaptedLinear(AdapterHost):
    """A compute-dtype ``nn.Linear`` carrying unmerged low-rank adapters the
    way the packed FP8/INT8 linears carry theirs: no forward hook, so
    ``torch.compile`` traces it, and the base weight is never rewritten. The
    base output and every adapter add up in ``input_dtype``."""

    def __init__(self, linear: nn.Linear, input_dtype: torch.dtype):
        super().__init__()
        self.linear = linear
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.input_dtype = input_dtype
        self._init_adapters(None)

    @property
    def weight(self) -> Tensor:
        return self.linear.weight

    @property
    def bias(self) -> Tensor | None:
        return self.linear.bias

    def forward(self, inputs: Tensor) -> Tensor:
        result = self.linear(inputs).to(self.input_dtype)
        return self._add_adapter_outputs(result, inputs.to(self.input_dtype)).to(inputs.dtype)


def attach_low_rank_adapter(
    model: nn.Module,
    path: str,
    down: Tensor,
    up: Tensor,
    scale: float,
    dtype: torch.dtype | None = None,
    *,
    adapter_id: str | None = None,
    gate: Tensor | None = None,
) -> None:
    """Run ``scale * up @ down`` beside the linear layer at ``path`` without
    rewriting its weight. A packed FP8/INT8 linear runs it in its own input
    dtype; a plain ``nn.Linear`` is wrapped once in :class:`AdaptedLinear`,
    running its adapters in ``dtype`` (by default its weight's)."""
    module = model.get_submodule(path)
    if not hasattr(module, "add_adapter"):
        if not isinstance(module, nn.Linear):
            raise TypeError(f"adapter target {path!r} is not a linear layer")
        module = AdaptedLinear(module, dtype or module.weight.dtype)
        parent, _, name = path.rpartition(".")
        setattr(model.get_submodule(parent) if parent else model, name, module)
    expected = (module.out_features, module.in_features)
    if (up.shape[0], down.shape[1]) != expected:
        raise ValueError(
            f"adapter target {path!r} produced shape {(up.shape[0], down.shape[1])} for weight {expected}"
        )
    device = next(tensor.device for tensor in (*module.parameters(), *module.buffers()))
    module.add_adapter(
        LowRankAdapter(down, up, scale, module.input_dtype, device, adapter_id=adapter_id, gate=gate)
    )


def get_low_rank_adapters(module: nn.Module) -> nn.ModuleList | None:
    adapters = getattr(module, _ADAPTERS_NAME, None)
    return adapters if isinstance(adapters, nn.ModuleList) else None


def pop_low_rank_adapters(module: nn.Module) -> nn.ModuleList | None:
    adapters = get_low_rank_adapters(module)
    if adapters is not None:
        del module._modules[_ADAPTERS_NAME]
    return adapters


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


def replace_fp8_linears(
    model: nn.Module,
    input_dtype: torch.dtype,
    weight_scales: Mapping[str, Tensor] | None,
    *,
    targets: Callable[[nn.Linear], bool],
    replacement: Callable[[nn.Linear, Tensor | None], nn.Module | None],
) -> tuple[int, tuple[str, ...]]:
    """Swap each FP8 linear ``targets`` accepts for ``replacement(linear,
    scale)``. A linear it has no replacement for is dequantized to
    ``input_dtype`` in place, its pending low-rank adapters merged into the
    weight. Returns the number replaced and the names dequantized."""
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
            if not targets(child):
                continue
            scale = scales.get(f"{name}.weight")
            replaced = replacement(child, scale)
            if replaced is not None:
                setattr(parent, child_name, replaced)
                converted += 1
                continue
            child.weight = nn.Parameter(
                dequantize_fp8_weight(child.weight, scale, input_dtype),
                requires_grad=False,
            )
            if child.bias is not None:
                child.bias = nn.Parameter(child.bias.to(input_dtype), requires_grad=False)
            for adapter in pop_low_rank_adapters(child) or ():
                child.weight.add_(adapter.weight_delta().to(input_dtype))
            skipped.append(name)

    recurse(model)
    return converted, tuple(skipped)
