"""CUDA allocator-aware memory budgeting."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CudaMemorySnapshot:
    free_bytes: int
    total_bytes: int
    allocated_bytes: int
    reserved_bytes: int

    @property
    def reusable_reserved_bytes(self) -> int:
        return max(0, self.reserved_bytes - self.allocated_bytes)

    @property
    def available_bytes(self) -> int:
        return self.free_bytes + self.reusable_reserved_bytes

    def fits(
        self,
        required_bytes: int,
        *,
        safety_fraction: float = 0.08,
        minimum_safety_bytes: int = 2 * 1024**3,
    ) -> bool:
        safety_bytes = max(
            minimum_safety_bytes,
            int(self.total_bytes * safety_fraction),
        )
        return self.available_bytes >= required_bytes + safety_bytes


def cuda_memory_snapshot(
    device: str | torch.device,
) -> CudaMemorySnapshot | None:
    """Return driver and PyTorch allocator memory for a CUDA device."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        allocated_bytes = torch.cuda.memory_allocated(device)
        reserved_bytes = torch.cuda.memory_reserved(device)
    except (AssertionError, RuntimeError):
        return None
    return CudaMemorySnapshot(
        free_bytes=free_bytes,
        total_bytes=total_bytes,
        allocated_bytes=allocated_bytes,
        reserved_bytes=reserved_bytes,
    )
