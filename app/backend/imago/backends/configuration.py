"""Shared execution environment, model precision and runtime settings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from ..planning import ExecutionPlan
    from ..workflow_config import WorkflowConfig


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


def runtime_settings(environment: RuntimeEnvironment, plan: ExecutionPlan) -> dict[str, Any]:
    """The device and numeric settings every family's runtime loads with."""
    foundation = plan.render.foundation
    return {
        "device": environment.device,
        "dtype": model_dtype(plan),
        "acceleration_mode": foundation.acceleration_mode,
        "fp8_backend": foundation.fp8_backend,
        "int8_backend": foundation.int8_backend,
    }


def settings_options(models: Any) -> tuple[str, str, str, str]:
    """The runtime settings that change how a model part is prepared, for
    its component identity: two runtimes share a loaded part only when
    these match."""
    return (str(models.dtype), models.fp8_backend, models.int8_backend, models.acceleration_mode)


def bundle_assets(environment: RuntimeEnvironment, plan: ExecutionPlan, *roles: str) -> dict[str, Path]:
    """The files of the plan's bundle that fill ``roles``, under the model root."""
    from ..bundles import resolve_bundle
    from ..loaders import normalize_model_root

    foundation = plan.render.foundation
    bundle = resolve_bundle(environment, foundation.model, foundation.backend_id)
    root = Path(normalize_model_root(environment.model_root))
    return {role: root / bundle.component(role).asset for role in roles}
