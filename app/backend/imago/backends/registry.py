"""Process-wide backend registry."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Callable

from .base import BackendDescriptor, ModelBackend
from .descriptors import BUILTIN_DESCRIPTORS

if TYPE_CHECKING:
    from ..planning import ExecutionPlan

DEFAULT_BACKEND_ID = "krea2"

_LOCK = threading.Lock()
_FACTORIES: dict[str, Callable[[], ModelBackend]] = {}
_INSTANCES: dict[str, ModelBackend] = {}
_DESCRIPTORS: dict[str, BackendDescriptor] = {}


class UnknownBackend(ValueError):
    """Raised when a request names a backend that is not registered."""


def register_backend(
    backend_id: str,
    factory: Callable[[], ModelBackend],
    *,
    replace: bool = False,
    descriptor: BackendDescriptor | None = None,
) -> None:
    """Register a lazily constructed backend under ``backend_id``."""
    if descriptor is not None and descriptor.backend_id != backend_id:
        raise ValueError(
            f"descriptor {descriptor.backend_id!r} does not match {backend_id!r}"
        )
    _ensure_builtin()
    with _LOCK:
        if backend_id in _FACTORIES and not replace:
            raise ValueError(f"backend {backend_id!r} is already registered")
        _FACTORIES[backend_id] = factory
        _INSTANCES.pop(backend_id, None)
        if descriptor is None:
            _DESCRIPTORS.pop(backend_id, None)
        else:
            _DESCRIPTORS[backend_id] = descriptor


def unregister_backend(backend_id: str) -> None:
    if backend_id == DEFAULT_BACKEND_ID:
        raise ValueError("the default backend cannot be unregistered")
    with _LOCK:
        _FACTORIES.pop(backend_id, None)
        _INSTANCES.pop(backend_id, None)
        _DESCRIPTORS.pop(backend_id, None)


def registered_backends() -> tuple[str, ...]:
    _ensure_builtin()
    with _LOCK:
        return tuple(sorted(_FACTORIES))


def instantiated_backends() -> tuple[ModelBackend, ...]:
    """Backends that have been constructed and may hold resident models."""
    with _LOCK:
        return tuple(_INSTANCES.values())


def descriptor_for(backend_id: str = DEFAULT_BACKEND_ID) -> BackendDescriptor:
    """Describe built-in backends without importing their runtime modules."""
    with _LOCK:
        instance = _INSTANCES.get(backend_id)
        declared = _DESCRIPTORS.get(backend_id)
    if instance is not None:
        return instance.descriptor
    if declared is not None:
        return declared
    builtin = BUILTIN_DESCRIPTORS.get(backend_id)
    if builtin is not None:
        return builtin
    return get_backend(backend_id).descriptor


def registered_descriptors() -> tuple[BackendDescriptor, ...]:
    return tuple(descriptor_for(backend_id) for backend_id in registered_backends())


def get_backend(backend_id: str = DEFAULT_BACKEND_ID) -> ModelBackend:
    _ensure_builtin()
    with _LOCK:
        backend = _INSTANCES.get(backend_id)
        if backend is not None:
            return backend
        factory = _FACTORIES.get(backend_id)
        if factory is None:
            raise UnknownBackend(
                f"unknown backend {backend_id!r}; registered: "
                f"{', '.join(sorted(_FACTORIES)) or 'none'}"
            )
        backend = factory()
        if backend.descriptor.backend_id != backend_id:
            raise ValueError(
                f"backend factory for {backend_id!r} returned "
                f"{backend.descriptor.backend_id!r}"
            )
        _INSTANCES[backend_id] = backend
        return backend


def resolve_backend(plan: ExecutionPlan | None = None) -> ModelBackend:
    """Return the backend that must execute ``plan``."""
    backend_id = DEFAULT_BACKEND_ID
    if plan is not None:
        backend_id = getattr(
            plan.render.foundation,
            "backend_id",
            DEFAULT_BACKEND_ID,
        )
    return get_backend(backend_id)


def _ensure_builtin() -> None:
    with _LOCK:
        if DEFAULT_BACKEND_ID in _FACTORIES:
            return
    def krea2_backend() -> ModelBackend:
        from .krea2 import Krea2Backend

        return Krea2Backend()

    def moss_backend() -> ModelBackend:
        from .moss_image import MossBackend

        return MossBackend()

    def moss_dmd_backend() -> ModelBackend:
        from .moss_image import MossDmdBackend

        return MossDmdBackend()

    def z_image_backend() -> ModelBackend:
        from .z_image import ZImageBackend

        return ZImageBackend()

    def qwen_image_backend() -> ModelBackend:
        from .qwen_image import QwenImageBackend

        return QwenImageBackend()

    def ideogram46_backend() -> ModelBackend:
        from .ideogram46 import Ideogram46Backend

        return Ideogram46Backend()

    with _LOCK:
        _FACTORIES.setdefault(DEFAULT_BACKEND_ID, krea2_backend)
        _FACTORIES.setdefault("moss_image", moss_backend)
        _FACTORIES.setdefault("moss_image_dmd", moss_dmd_backend)
        _FACTORIES.setdefault("z_image", z_image_backend)
        _FACTORIES.setdefault("qwen_image", qwen_image_backend)
        _FACTORIES.setdefault("ideogram46", ideogram46_backend)
