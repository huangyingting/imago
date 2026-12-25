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
from ..resolution import source_canvas_dimensions

if TYPE_CHECKING:
    from ..planning import ExecutionPlan
    from .base import BackendDescriptor, RenderRequest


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


class SourceCanvasSizing:
    """A backend whose reference modes keep the source canvas
    (:class:`~imago.backends.base.SourceCanvasBackend`): it sizes that
    canvas as its descriptor's resolution policy declares (``source_fit``)."""

    descriptor: ClassVar[BackendDescriptor]

    def edit_canvas_dimensions(self, width: int, height: int, resolution: int | None) -> tuple[int, int]:
        return source_canvas_dimensions(self.descriptor.resolution, width, height, resolution)


class BackendRuntime(ComponentRuntime):
    """A model family's runtime for the backend whose ``descriptor`` it is
    built with (:meth:`ComponentBackend.new_runtime`): that backend's ID owns
    its components, and its ``models`` are the backend's model configuration."""

    def __init__(self, models: Any, components: ComponentCache, descriptor: BackendDescriptor):
        super().__init__(components)
        self.models = models
        self.descriptor = descriptor

    @property
    def owner(self) -> str:
        """The backend that owns the runtime's components."""
        return self.descriptor.backend_id


class ComponentBackend:
    """A backend whose runtime is a :class:`BackendRuntime` of the model
    configuration its ``model_config(environment, plan)`` projects from a
    plan. Caching the current runtime, isolated runtimes, model-switch
    records and release are shared; a backend declares its descriptor,
    ``model_config`` and ``runtime_class(models, components, descriptor)``."""

    descriptor: ClassVar[BackendDescriptor]
    model_config: ClassVar[Callable[[RuntimeEnvironment, ExecutionPlan], Hashable]]
    runtime_class: ClassVar[Callable[..., BackendRuntime]]

    def __init__(self, components: ComponentCache = COMPONENTS):
        self.components = components
        self.runtimes = RuntimeCache(self.new_runtime)

    #: Whether the DiT loads on a worker while a render prepares; its loader
    #: must keep meta-device construction thread-local.
    loads_dit_while_preparing: ClassVar[bool] = True

    def prepare_render(
        self, runtime: Any, request: RenderRequest, *, stage: StageTimer, say: Callable[[str], None],
    ) -> RuntimeSession:
        """The backend's :meth:`prepare_session`, with the runtime's DiT
        loading on a worker meanwhile (file reads and host-to-device copies
        that release the GIL) behind its references, prompt expansion and
        encoding. A resident DiT returns from the component cache at once."""
        if not self.loads_dit_while_preparing:
            return self.prepare_session(runtime, request, stage=stage, say=say)
        wait = prefetch(lambda: runtime.dit)
        try:
            session = self.prepare_session(runtime, request, stage=stage, say=say)
        except BaseException:
            with suppress(BaseException):
                wait()
            raise
        wait()
        return session

    def prepare_session(
        self, runtime: Any, request: RenderRequest, *, stage: StageTimer, say: Callable[[str], None],
    ) -> RuntimeSession:
        """Encode ``request``'s conditioning and references for sampling."""
        raise NotImplementedError

    @contextmanager
    def encoding_prompt(self, stage: StageTimer, say: Callable[[str], None]) -> Iterator[None]:
        """Announce and time the prompt encoding a render starts with."""
        say(progress_label(1, f"encoding prompt ({self.descriptor.display_name})"))
        with stage("text_encode"):
            yield

    @contextmanager
    def encoding_references(self, stage: StageTimer, say: Callable[[str], None], count: int) -> Iterator[None]:
        """Announce and time the encoding of a render's ``count`` reference images."""
        plural = "s" if count != 1 else ""
        say(progress_label(1, f"encoding {count} reference image{plural} ({self.descriptor.display_name})"))
        with stage("edit_source_encode"):
            yield

    def new_runtime(self, models: Hashable) -> Any:
        return self.runtime_class(models, self.components, self.descriptor)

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
