"""The part of a backend every model shares: its runtime for a plan."""

from __future__ import annotations

import time
from collections.abc import Callable, Hashable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

from torch import Tensor

from .. import performance, snapback
from ..components import COMPONENTS, ComponentCache, ComponentRuntime, RuntimeCache
from .base import StageTimer, prefetch, progress_label
from .configuration import RuntimeEnvironment
from ..planning import resolve_execution_plan

if TYPE_CHECKING:
    from ..planning import ExecutionPlan
    from .base import BackendDescriptor


@dataclass
class RuntimeSession:
    """A render session that forwards to its runtime: ``sample_latent``
    calls ``runtime.sample_latent(conditioning, seed=seed, **sample_args)``
    and ``decode`` calls ``runtime.decode_vae(latent, **decode_args)``. With a
    ``snapback_source`` of the decoded size, the decode keeps the source's
    pixels wherever the render left them unchanged."""

    runtime: Any
    conditioning: Any
    rendered_prompt: str
    sample_args: Mapping[str, Any] = field(default_factory=dict)
    decode_args: Mapping[str, Any] = field(default_factory=dict)
    snapback_source: Tensor | None = None

    def sample_latent(self, seed: int) -> Tensor:
        return self.runtime.sample_latent(self.conditioning, seed=seed, **self.sample_args)

    def decode(self, latent: Tensor) -> Tensor:
        decoded = self.runtime.decode_vae(latent, **self.decode_args)
        if self.snapback_source is not None and decoded.shape[1:3] == self.snapback_source.shape[1:3]:
            return snapback.diff_snapback(self.snapback_source, decoded)
        return decoded


class ComponentBackend:
    """A backend whose runtime is a :class:`ComponentRuntime` of the model
    configuration its ``model_config(environment, plan)`` projects from a
    plan. Caching the current runtime, isolated runtimes, model-switch
    records and release are shared; a backend declares its descriptor,
    ``model_config`` and ``runtime_class(models, components)``."""

    descriptor: ClassVar[BackendDescriptor]
    model_config: ClassVar[Callable[[RuntimeEnvironment, ExecutionPlan], Hashable]]
    runtime_class: ClassVar[Callable[..., ComponentRuntime]]

    def __init__(self, components: ComponentCache = COMPONENTS):
        self.components = components
        self.runtimes = RuntimeCache(self.new_runtime)

    @contextmanager
    def encoding_prompt(
        self, stage: StageTimer, say: Callable[[str], None], runtime: Any = None,
    ) -> Iterator[None]:
        """Announce and time the prompt encoding a render starts with. Given
        ``runtime``, its DiT loads on a worker meanwhile (file reads and copies
        that release the GIL) and is ready when encoding ends; pass it only
        when the DiT loader keeps meta-device construction thread-local."""
        # A resident DiT returns from the component cache at once.
        wait = prefetch(lambda: runtime.dit) if runtime is not None else None
        say(progress_label(1, f"encoding prompt ({self.descriptor.display_name})"))
        try:
            with stage("text_encode"):
                yield
        except BaseException:
            if wait is not None:
                with suppress(BaseException):
                    wait()
            raise
        if wait is not None:
            wait()

    def new_runtime(self, models: Hashable) -> Any:
        return self.runtime_class(models, self.components)

    def models_for(self, cfg: Any, plan: ExecutionPlan | None = None) -> Hashable:
        return self.model_config(RuntimeEnvironment.from_config(cfg), plan or resolve_execution_plan(cfg))

    def runtime(self, cfg: Any, plan: ExecutionPlan | None = None) -> Any:
        models = self.models_for(cfg, plan)
        previous = self.runtimes.current()
        started = time.perf_counter()
        runtime = self.runtimes.get(models)
        if previous is not None and previous is not runtime:
            performance.PERFORMANCE.record(
                "model_switch", self.descriptor.backend_id, time.perf_counter() - started,
                previous=previous.components["dit"].assets[0].name,
                model=runtime.components["dit"].assets[0].name,
                reused=",".join(sorted(
                    role for role, component in runtime.components.items()
                    if previous.components.get(role) == component
                )),
            )
        return runtime

    def isolated_runtime(self, cfg: Any, plan: ExecutionPlan) -> Any:
        return self.new_runtime(self.models_for(cfg, plan))

    def release(self) -> None:
        self.runtimes.clear()
        self.components.drop(self.descriptor.backend_id)
