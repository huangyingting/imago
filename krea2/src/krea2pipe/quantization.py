"""Shared primitives for quantized model backends."""

from __future__ import annotations

import threading
from typing import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn


COMPUTE_DTYPES = (torch.float16, torch.bfloat16)
AUTO_CONVERT_HEADROOM_BYTES = 12 * 1024**3
_ADAPTERS_NAME = "_quant_lora_adapters"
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
    """Compute-dtype LoRA side adapter retained beside a packed base weight."""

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


def add_low_rank_adapter(
    linear: nn.Linear,
    down: Tensor,
    up: Tensor,
    scale: float,
    dtype: torch.dtype,
) -> None:
    """Attach a LoRA adapter for transfer into any packed linear backend."""
    adapters = get_low_rank_adapters(linear)
    if adapters is None:
        adapters = nn.ModuleList()
        linear.add_module(_ADAPTERS_NAME, adapters)
    adapters.append(
        LowRankAdapter(down, up, scale, dtype, linear.weight.device)
    )


def get_low_rank_adapters(module: nn.Module) -> nn.ModuleList | None:
    adapters = getattr(module, _ADAPTERS_NAME, None)
    return adapters if isinstance(adapters, nn.ModuleList) else None


def pop_low_rank_adapters(module: nn.Module) -> nn.ModuleList | None:
    adapters = get_low_rank_adapters(module)
    if adapters is not None:
        del module._modules[_ADAPTERS_NAME]
    return adapters
