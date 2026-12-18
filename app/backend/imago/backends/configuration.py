"""Shared execution environment and model precision."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..planning import ExecutionPlan
    from ..workflow import WorkflowConfig


@dataclass(frozen=True)
class RuntimeEnvironment:
    model_root: str
    device: str

    @classmethod
    def from_config(cls, cfg: WorkflowConfig) -> RuntimeEnvironment:
        return cls(cfg.model_root, cfg.device)


def model_dtype(plan: ExecutionPlan) -> torch.dtype:
    name = plan.render.foundation.dtype
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"invalid model dtype {name!r}")
    return dtype
