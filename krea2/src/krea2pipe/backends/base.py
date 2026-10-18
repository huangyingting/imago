"""Backend-neutral contracts shared by every model family."""

from __future__ import annotations

import threading
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Mapping, Protocol, runtime_checkable

from torch import Tensor

if TYPE_CHECKING:
    from ..planning import ExecutionPlan
    from ..residency import MemoryReservation
    from .configuration import RuntimeEnvironment

#: ``stage(name)`` returns a context manager that records one timed stage.
StageTimer = Callable[[str], AbstractContextManager[None]]

TASKS = frozenset({
    "text_to_image",
    "edit",
    "style_reference",
    "visual_relay",
    "structure_control",
    "refine",
})
GUIDANCE_MODES = frozenset({"none", "cfg", "true_cfg", "krea2_negative"})


@dataclass(frozen=True)
class ResolutionPolicy:
    """Canvas constraints for a model family's native renderer."""

    multiple: int = 8
    max_dimension: int = 4_096
    max_pixels: int = 16_777_216
    presets: tuple[tuple[int, int], ...] = ()
    task_max_pixels: Mapping[str, int] = field(default_factory=dict)
    preset_long_side: Mapping[str, int] = field(default_factory=dict)

    def as_json(self) -> dict[str, Any]:
        return {
            "multiple": self.multiple,
            "max_dimension": self.max_dimension,
            "max_pixels": self.max_pixels,
            "presets": [list(item) for item in self.presets],
            "task_max_pixels": dict(self.task_max_pixels),
            "preset_long_side": dict(self.preset_long_side),
        }


@dataclass(frozen=True)
class LicensePolicy:
    """Weights licence facts shared by descriptors and model bundles."""

    license_id: str | None = None
    commercial_use: bool | None = None
    url: str | None = None
    terms: str | None = None

    def as_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.license_id,
            "commercial_use": self.commercial_use,
            "url": self.url,
        }
        if self.terms is not None:
            payload["terms"] = self.terms
        return payload


@dataclass(frozen=True)
class BackendDescriptor:
    """Static facts a planner, validator, or client may rely on."""

    backend_id: str
    family: str
    display_name: str
    tasks: frozenset[str]
    guidance_modes: tuple[str, ...]
    latent_channels: int
    latent_downsample: int
    max_references: Mapping[str, int] = field(default_factory=dict)
    lora_formats: tuple[str, ...] = ()
    output_alpha: bool = False
    schema_version: int = 1
    variant: str = ""
    version: str = "1"
    resolution: ResolutionPolicy = field(default_factory=ResolutionPolicy)
    backend_params: tuple[str, ...] = ()
    samplers: tuple[str, ...] = ()
    schedulers: tuple[str, ...] = ()
    default_sampler: str | None = None
    default_scheduler: str | None = None
    default_steps: int | None = None
    default_cfg: float | None = None
    minimum_cfg: float | None = None
    lora_families: tuple[str, ...] = ()
    license: LicensePolicy = field(default_factory=LicensePolicy)

    def __post_init__(self) -> None:
        unknown_tasks = set(self.tasks) - TASKS
        if unknown_tasks:
            raise ValueError(f"unknown backend tasks: {sorted(unknown_tasks)}")
        unknown_guidance = set(self.guidance_modes) - GUIDANCE_MODES
        if unknown_guidance:
            raise ValueError(
                f"unknown guidance modes: {sorted(unknown_guidance)}"
            )
        if not self.backend_id or not self.family:
            raise ValueError("backend_id and family are required")

    def supports(self, task: str) -> bool:
        return task in self.tasks

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.backend_id,
            "family": self.family,
            "display_name": self.display_name,
            "variant": self.variant,
            "version": self.version,
            "schema_version": self.schema_version,
            "tasks": sorted(self.tasks),
            "guidance_modes": list(self.guidance_modes),
            "latent": {
                "channels": self.latent_channels,
                "downsample": self.latent_downsample,
            },
            "max_references": dict(self.max_references),
            "resolution": self.resolution.as_json(),
            "lora_formats": list(self.lora_formats),
            "lora_families": list(self.lora_families),
            "backend_params": list(self.backend_params),
            "samplers": list(self.samplers),
            "schedulers": list(self.schedulers),
            "default_sampler": self.default_sampler,
            "default_scheduler": self.default_scheduler,
            "default_steps": self.default_steps,
            "default_cfg": self.default_cfg,
            "minimum_cfg": self.minimum_cfg,
            "license": self.license.as_json(),
            "output_alpha": self.output_alpha,
        }


@dataclass(frozen=True)
class RenderRequest:
    """Everything a backend needs for one single-pass render.

    ``cfg`` remains the legacy ``WorkflowConfig`` until the typed request
    union replaces it; backends must treat it as read-only.
    """

    cfg: Any
    plan: ExecutionPlan
    prompt: str
    width: int
    height: int
    references: tuple[Tensor, ...] = ()
    reference_keys: tuple[str, ...] = ()
    subject_mask: Tensor | None = None


@runtime_checkable
class RenderSession(Protocol):
    """Encoded conditioning that can render several seeds without re-encoding."""

    runtime: Any
    conditioning: Any
    negative_conditioning: Any
    rendered_prompt: str

    def sample(self, seed: int) -> Tensor:
        """Return a BHWC float image in ``[0, 1]``."""


@runtime_checkable
class ModelBackend(Protocol):
    """One model family's runtime adapter."""

    descriptor: BackendDescriptor

    def runtime(self, cfg: Any, plan: ExecutionPlan | None = None) -> Any:
        """Return the cached resident runtime for ``plan``'s foundation."""

    def conditioning_runtime(self, cfg: Any) -> Any:
        """Return a runtime for text/VLM work without evicting the active DiT."""

    def isolated_runtime(self, cfg: Any, plan: ExecutionPlan) -> Any:
        """Return an uncached runtime for multi-pass strategies."""

    def prepare_render(
        self,
        runtime: Any,
        request: RenderRequest,
        *,
        stage: StageTimer,
        say: Callable[[str], None],
    ) -> RenderSession:
        """Encode conditioning and references for ``request``."""

    def release(self) -> None:
        """Drop every resident component owned by this backend."""


@runtime_checkable
class MemoryPlanningBackend(Protocol):
    """Optional native working-set estimate used before loading a runtime."""

    def memory_reservation(
        self,
        environment: RuntimeEnvironment,
        cfg: Any,
        plan: ExecutionPlan,
    ) -> MemoryReservation | None: ...


def prefetch(fn: Callable[[], object]) -> Callable[[], None]:
    """Run ``fn`` on a worker and return a waiter that re-raises its failure."""
    failure: list[BaseException] = []

    def run() -> None:
        try:
            fn()
        except BaseException as exc:
            failure.append(exc)

    thread = threading.Thread(target=run, name="krea2-prefetch", daemon=True)
    thread.start()

    def wait() -> None:
        thread.join()
        if failure:
            raise failure[0]

    return wait
