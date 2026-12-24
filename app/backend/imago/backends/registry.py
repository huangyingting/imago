"""Process-wide backend registry."""

from __future__ import annotations

import importlib
import threading
from typing import TYPE_CHECKING, Callable

from pathlib import Path

from ..lru import LruCache
from .base import AssetCheckingBackend, BackendDescriptor, ExpansionPrompt, LoraBackend, ModelBackend, ModelSetting
from .descriptors import BUILTIN_DESCRIPTORS
from ..loaders import LORA_COLLECTION_MANIFEST, resolve_model

if TYPE_CHECKING:
    from ..planning import ExecutionPlan

_LOCK = threading.Lock()
_FACTORIES: dict[str, Callable[[], ModelBackend]] = {}
_INSTANCES: dict[str, ModelBackend] = {}
_DESCRIPTORS: dict[str, BackendDescriptor] = {}
_BUILTINS_LOADED = False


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
    if backend_id in BUILTIN_DESCRIPTORS:
        raise ValueError("built-in backends cannot be unregistered")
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


def descriptor_for(backend_id: str) -> BackendDescriptor:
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


def model_settings() -> dict[str, ModelSetting]:
    """Every registered model's declared settings by name; models declaring
    one name share it and must agree on its default."""
    declared: dict[str, ModelSetting] = {}
    for descriptor in registered_descriptors():
        for setting in descriptor.settings:
            if declared.setdefault(setting.name, setting).default != setting.default:
                raise ValueError(f"models declare setting {setting.name!r} with different defaults")
    return declared


def vision_language_descriptor() -> BackendDescriptor | None:
    """The vision-language model that describes images and expands prompt
    themes when the active model is not one: the one declaring expansion
    instructions, else the first registered."""
    models = [descriptor for descriptor in registered_descriptors() if descriptor.vision_language]
    return next((descriptor for descriptor in models if descriptor.expansion_prompt is not None), None) or next(
        iter(models), None,
    )


def expansion_prompt() -> ExpansionPrompt | None:
    """The instructions every vision-language runtime expands themes with
    (the provider's); ``None`` when no registered backend can expand them."""
    provider = vision_language_descriptor()
    return provider.expansion_prompt if provider is not None else None


def require_expansion_prompt() -> ExpansionPrompt:
    """:func:`expansion_prompt`, or a clear error for a theme request."""
    declared = expansion_prompt()
    if declared is None:
        provider = vision_language_descriptor()
        raise ValueError(
            "theme expansion is unavailable: "
            + (
                f"{provider.display_name} declares no expansion prompt"
                if provider is not None
                else "no registered model provides a vision-language runtime"
            )
        )
    return declared


def known_samplers() -> frozenset[str]:
    """Every sampler some registered backend takes."""
    return frozenset(name for descriptor in registered_descriptors() for name in descriptor.samplers)


def known_schedulers() -> frozenset[str]:
    """Every scheduler some registered backend takes."""
    return frozenset(name for descriptor in registered_descriptors() for name in descriptor.schedulers)


def get_backend(backend_id: str) -> ModelBackend:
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


def resolve_backend(plan: ExecutionPlan) -> ModelBackend:
    """Return the backend that must execute ``plan``."""
    return get_backend(plan.render.foundation.backend_id)


def validate_bundle(model_root: str, bundle) -> None:
    """Every required file of ``bundle`` is installed and loadable by its
    backend. A backend whose text encoder and VAE follow the service
    configuration needs only its own parts here; preflight checks the rest."""
    backend = get_backend(bundle.backend)
    descriptor = backend.descriptor
    configured = {"text_encoder", "vae"} if descriptor.local_finetune_assets == "configured" else set()
    missing = [component for component in bundle.missing(model_root) if component.role not in configured]
    if missing:
        detail = ", ".join(f"{component.role} ({component.asset})" for component in missing)
        raise FileNotFoundError(
            f"{descriptor.display_name} bundle {bundle.bundle_id!r} is incomplete: missing {detail}"
        )
    if isinstance(backend, AssetCheckingBackend):
        backend.validate_assets(model_root, bundle)


#: LoRAs a backend accepted, keyed by the files the check read: listing the
#: catalog checks every LoRA, and reading each header again costs ~4 ms.
_VALID_LORAS: LruCache[tuple, Path] = LruCache(4096)


def _file_identity(path: str | Path) -> tuple | None:
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return (str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def validate_lora(
    backend_id: str, name: str, model_root: str, *, model_path: str | Path | None = None,
) -> Path:
    """``name`` as a LoRA of ``backend_id``'s model; models whose descriptor
    does not implement ``loras`` take none. An accepted LoRA is remembered
    until its file, its collection manifest or the model file changes."""

    backend = get_backend(backend_id)
    if not backend.descriptor.implements("loras") or not isinstance(backend, LoraBackend):
        raise ValueError(f"{backend.descriptor.display_name} does not support LoRAs")
    lora = Path(resolve_model("loras", name, model_root))
    key = (
        backend_id, name, model_root,
        _file_identity(lora), _file_identity(lora.parent / LORA_COLLECTION_MANIFEST),
        None if model_path is None else _file_identity(model_path),
    )
    cached = _VALID_LORAS.get(key) if key[3] is not None else None
    if cached is not None:
        return cached
    path = backend.validate_lora(name, model_root, model_path=model_path)
    if key[3] is not None:
        _VALID_LORAS.put(key, path)
    return path


def _runtime_factory(descriptor: BackendDescriptor) -> Callable[[], ModelBackend]:
    def build() -> ModelBackend:
        module, _, name = descriptor.runtime.partition(":")
        return getattr(importlib.import_module(module), name)()

    return build


def _ensure_builtin() -> None:
    global _BUILTINS_LOADED
    with _LOCK:
        if _BUILTINS_LOADED:
            return
        for descriptor in BUILTIN_DESCRIPTORS.values():
            _FACTORIES.setdefault(descriptor.backend_id, _runtime_factory(descriptor))
        _BUILTINS_LOADED = True
