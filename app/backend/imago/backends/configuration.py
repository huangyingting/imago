"""Shared execution environment, model precision and runtime settings."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from ..components import Component
from ..loaders import normalize_model_root, resolve_model
from ..bundles import resolve_bundle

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


def dit_component(
    owner: str, models: Any, *extra_assets: Path, options: tuple[Hashable, ...] = (), loader: str = "",
) -> Component:
    """The DiT a runtime declares: ``models.dit`` and ``extra_assets`` (its
    adapters), prepared with the runtime settings and ``options``."""
    return Component(
        owner, "dit", (models.dit, *extra_assets), (*settings_options(models), *options), models.device,
        immutable=True, loader=loader,
    )


def vae_component(owner: str, models: Any) -> Component:
    """The VAE a runtime declares: ``models.vae`` in the runtime's dtype."""
    return Component(owner, "vae", (models.vae,), (str(models.dtype),), models.device, immutable=True)


def bundle_assets(environment: RuntimeEnvironment, plan: ExecutionPlan, *roles: str) -> dict[str, Path]:
    """The files of the plan's bundle that fill ``roles``, under the model root."""

    foundation = plan.render.foundation
    bundle = resolve_bundle(environment, foundation.model, foundation.backend_id)
    root = Path(normalize_model_root(environment.model_root))
    return {role: root / bundle.component(role).asset for role in roles}


def foundation_paths(environment: RuntimeEnvironment, plan: ExecutionPlan) -> dict[str, Path]:
    """The files the plan's foundation names under the model root: the DiT,
    the text encoder, the VAE that encodes and the one that decodes."""
    foundation = plan.render.foundation
    return {
        "dit": Path(resolve_model("diffusion_models", foundation.model, environment.model_root)),
        "text_encoder": Path(resolve_model("text_encoders", foundation.text_encoder, environment.model_root)),
        "vae": Path(resolve_model("vae", foundation.vae, environment.model_root)),
        "decode_vae": Path(resolve_model("vae", foundation.decode_vae, environment.model_root)),
    }


def adapter_path(environment: RuntimeEnvironment, name: str) -> Path:
    """The file of the LoRA ``name`` under the model root."""
    return Path(resolve_model("loras", name, environment.model_root))
