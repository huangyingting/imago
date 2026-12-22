"""The part of a backend every model shares: its runtime for a plan."""

from __future__ import annotations

import time
from collections.abc import Callable, Hashable
from typing import TYPE_CHECKING, Any, ClassVar

from .. import performance
from ..components import COMPONENTS, ComponentCache, ComponentRuntime, RuntimeCache
from .configuration import RuntimeEnvironment

if TYPE_CHECKING:
    from ..planning import ExecutionPlan
    from .base import BackendDescriptor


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

    def new_runtime(self, models: Hashable) -> Any:
        return self.runtime_class(models, self.components)

    def models_for(self, cfg: Any, plan: ExecutionPlan | None = None) -> Hashable:
        from ..planning import resolve_execution_plan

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
