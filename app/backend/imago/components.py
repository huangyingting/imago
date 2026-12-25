"""Model components shared by every runtime that needs them.

A backend describes each model part its runtime keeps on the GPU as a
:class:`Component` (owner, role, the asset files and the options that change
the loaded weights) and asks :data:`COMPONENTS` for it with a loader. The
cache then does everything residency-related for every backend alike:

- one copy per identity, shared by all runtimes that name it;
- registration with :data:`~imago.residency.RESIDENCY`, which evicts under
  memory pressure;
- parking evicted components in pinned host memory
  (:data:`~imago.residency.HOST_TIER`) and restoring them from there before
  loading from disk;
- telling runtimes that derived caches (encoded prompts, prepared sources) are
  stale when a component leaves the GPU.

A new backend therefore only declares components and loaders.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
import weakref
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Generic, TypeVar

import torch

from . import accel
from .lru import LruCache
from .performance import PERFORMANCE
from .residency import (
    HOST_TIER, RESIDENCY, ComponentKey, HostTier, ResidencyManager, device_budget, tensor_bytes,
)
from .state import file_identity

T = TypeVar("T")
#: Pin a fresh component's host arena ahead of its first eviction when it is
#: at least this large and resident weights plus it exceed this budget share.
RESERVE_MIN_BYTES = 1024**3
RESERVE_PRESSURE_FRACTION = 0.6
R = TypeVar("R")


def _asset_stats(path: Path) -> tuple[tuple[str, int, int, int, int], ...]:
    """Identity of a file, or of every file below a directory."""
    if path.is_file():
        identity = file_identity(path)
        return (identity,) if identity is not None else ()
    if path.is_dir():
        found = []
        for root, dirs, files in os.walk(path):
            dirs.sort()
            for name in sorted(files):
                found.extend(_asset_stats(Path(root) / name))
        return tuple(found)
    return ()


@dataclass(frozen=True, eq=False)
class Component:
    """One model part on one device, identified by what is loaded and how.

    ``owner`` is the backend asking for it. ``loader`` names the code that
    loads and prepares it; backends that load the same files the same way
    give the same loader and share one copy (it defaults to the owner, so a
    backend's private loading is never shared). ``assets`` are the files it
    is loaded from; the first names it in residency and memory reservations.
    ``options`` holds everything else that changes the prepared weights:
    dtype, quantization, adapters, compilation. Two components are the same
    exactly when loader, role, device, options and every asset file (path,
    size, mtime, inode) match.
    """

    owner: str
    role: str
    assets: tuple[Path, ...]
    options: tuple[Hashable, ...] = ()
    device: str = "cuda"
    #: The weights never change once loaded (no in-place updates), so host
    #: memory keeps a copy after a restore and moving the component off the
    #: GPU again copies only buffers. Not part of the identity.
    immutable: bool = False
    loader: str = ""
    identity: tuple = field(init=False, repr=False)
    #: The residency key: the same for every backend sharing the component.
    key: ComponentKey = field(init=False, repr=False, compare=False)
    _hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        assets = tuple(Path(asset) for asset in self.assets)
        object.__setattr__(self, "assets", assets)
        identity = (
            self.loader or self.owner, self.role, str(self.device), self.options,
            tuple(str(asset) for asset in assets),
            tuple(stat for asset in assets for stat in _asset_stats(asset)),
        )
        object.__setattr__(self, "identity", identity)
        # Both are read on every model access; the identity never changes.
        object.__setattr__(self, "_hash", hash(identity))
        digest = hashlib.sha1(repr(identity).encode()).hexdigest()[:12]
        object.__setattr__(self, "key", ComponentKey(
            self.loader or self.owner, self.role, assets[0].name if assets else self.role, digest,
        ))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Component) and self.identity == other.identity

    def changed_on_disk(self) -> bool:
        """Whether an asset file was replaced, resized or touched since."""
        return self.identity[-1] != tuple(stat for asset in self.assets for stat in _asset_stats(asset))

    def __hash__(self) -> int:
        return self._hash

    @property
    def label(self) -> str:
        return self.assets[0].name if self.assets else self.role



def payload_modules(payload: Any) -> tuple[torch.nn.Module, ...]:
    """The modules a loaded payload keeps: itself, or those in a tuple."""
    if isinstance(payload, torch.nn.Module):
        return (payload,)
    if isinstance(payload, (tuple, list)):
        return tuple(item for item in payload if isinstance(item, torch.nn.Module))
    return ()


@dataclass
class _Entry:
    payload: Any
    modules: Callable[[Any], tuple[torch.nn.Module, ...]]
    measure: Callable[[Any], int] | None = None
    #: Measured size; walking every tensor costs ~1.5 ms per 1,000, so it is
    #: re-measured only after the component is used (use may load lazy parts).
    size: int | None = None


@dataclass
class _Gate:
    """Serializes the loads of one component; it lives while anyone holds it."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    holders: int = 0


class ComponentCache:
    """The process-wide set of loaded components."""

    def __init__(self, residency: ResidencyManager = RESIDENCY, host: HostTier = HOST_TIER):
        self.residency = residency
        self.host = host
        self._lock = threading.RLock()
        self._entries: dict[Component, _Entry] = {}
        self._loading: dict[Component, _Gate] = {}
        self._listeners: dict[Component, list[Callable[[], Callable[[], None] | None]]] = {}
        self._uses = 0
        self._used: dict[Component, int] = {}
        self._counters = {"resident_hits": 0, "host_restores": 0, "loads": 0, "load_seconds_total": 0.0}
        #: How each component's payload is parked and measured, kept across
        #: evictions so a prefetch restores it the same way.
        self._handling: dict[Component, tuple[Callable, Callable | None]] = {}
        #: Backends that have asked for each component.
        self._users: dict[Component, set[str]] = {}

    def get(
        self,
        component: Component,
        load: Callable[[], T],
        *,
        on_evict: Callable[[], None] | None = None,
        modules: Callable[[Any], tuple[torch.nn.Module, ...]] = payload_modules,
        measure: Callable[[Any], int] | None = None,
    ) -> T:
        """The loaded ``component``: resident, restored from host memory, or
        loaded now. ``on_evict`` runs whenever it later leaves the GPU.
        ``modules`` names what host memory can park; ``measure`` overrides the
        resident size for payloads that keep weights outside modules."""
        if on_evict is not None:
            self.listen(component, on_evict)
        with self._lock:
            self._uses += 1
            self._used[component] = self._uses
            self._handling[component] = (modules, measure)
            self._users.setdefault(component, set()).add(component.owner)
            entry = self._entries.get(component)
            if entry is not None:
                self._counters["resident_hits"] += 1
                entry.size = None
            else:
                gate = self._hold_gate(component)
        if entry is not None:
            # Residency measures entries under its own lock (``activate``),
            # so it is never entered while holding the cache lock.
            self.residency.touch(component.key)
            return entry.payload
        try:
            with gate.lock:
                return self._load(component, load, modules, measure)
        finally:
            self._release_gate(component, gate)

    def _load(
        self, component: Component, load: Callable[[], T],
        modules: Callable[[Any], tuple[torch.nn.Module, ...]], measure: Callable[[Any], int] | None,
    ) -> T:
        """Load ``component`` holding its gate, unless a load before it did."""
        with self._lock:
            entry = self._entries.get(component)
            if entry is not None:
                return entry.payload
        payload = self.host.take(component, component.device, keep_copy=component.immutable)
        if payload is None:
            if torch.device(component.device).type == "cuda":
                # Before any model's first CUDA work, whichever part loads first.
                accel.tune_backends()
            started = time.perf_counter()
            # Every model part's load is timed the same way, by owner and role.
            with PERFORMANCE.measure(
                "model_load", f"{component.owner}:{component.role}",
                model=component.assets[0].name if component.assets else None,
            ):
                payload = load()
            with self._lock:
                self._counters["loads"] += 1
                self._counters["load_seconds_total"] += time.perf_counter() - started
            self._reserve_host_memory(component, modules(payload))
        else:
            with self._lock:
                self._counters["host_restores"] += 1
        with self._lock:
            self._entries[component] = _Entry(payload, modules, measure)
        self._register(component)
        return payload

    def _hold_gate(self, component: Component) -> _Gate:
        """``component``'s load gate, held until :meth:`_release_gate`;
        call it under the cache lock."""
        gate = self._loading.setdefault(component, _Gate())
        gate.holders += 1
        return gate

    def _release_gate(self, component: Component, gate: _Gate) -> None:
        """Let go of a gate; the last holder removes it, whether its load
        succeeded, failed or found nothing to do."""
        with self._lock:
            gate.holders -= 1
            if gate.holders == 0 and self._loading.get(component) is gate:
                del self._loading[component]

    def mark(self) -> int:
        """A point to ask :meth:`used_since` about."""
        with self._lock:
            return self._uses

    def used_since(self, mark: int) -> list[Component]:
        """Components requested after ``mark``, most recent last."""
        with self._lock:
            return sorted((c for c, use in self._used.items() if use > mark), key=self._used.__getitem__)

    def prefetch(self, components: list[Component], free_bytes: int) -> list[Component]:
        """Restore parked ``components`` into ``free_bytes`` of GPU memory,
        most recently used first, without evicting anything."""
        restored = []
        for component in reversed(components):
            size = self.host.parked_size(component)
            if size is None or size > free_bytes:
                continue
            with self._lock:
                if component in self._entries:
                    continue
                gate = self._hold_gate(component)
            try:
                with gate.lock:
                    payload = self.host.take(component, component.device, keep_copy=component.immutable)
                    if payload is None:
                        continue
                    with self._lock:
                        self._entries[component] = _Entry(payload, *self._handling.get(component, (payload_modules, None)))
                    self._register(component)
            finally:
                self._release_gate(component, gate)
            free_bytes -= size
            restored.append(component)
        return restored

    def resident(self, component: Component) -> Any | None:
        """The loaded payload if ``component`` is on the GPU, without loading it."""
        with self._lock:
            entry = self._entries.get(component)
            return None if entry is None else entry.payload

    def listen(self, component: Component, callback: Callable[[], None]) -> None:
        """Call ``callback`` when ``component`` leaves the GPU. Bound methods
        are held weakly, so a listener never keeps its runtime alive."""
        reference = (
            weakref.WeakMethod(callback) if hasattr(callback, "__self__")
            else (lambda: callback)
        )
        with self._lock:
            listeners = self._listeners.setdefault(component, [])
            if not any(existing() == callback for existing in listeners):
                listeners.append(reference)

    def evict(self, component: Component) -> None:
        """Release ``component`` from the GPU, parking it in host memory when
        it fits. The residency manager calls this under memory pressure."""
        entry = self._remove(component)
        if entry is not None:
            self.host.park(component, entry.payload, entry.modules(entry.payload))

    def drop(self, owner: str | None = None, predicate: Callable[[Component], bool] | None = None) -> None:
        """Release matching components without parking them. ``owner``
        matches every component that backend has used, shared ones included."""
        with self._lock:
            victims = [
                component for component in self._entries
                if (owner is None or owner in self._users.get(component, ()))
                and (predicate is None or predicate(component))
            ]
        for component in victims:
            self._remove(component)

    def status(self) -> dict[str, Any]:
        """Loaded components and how requests for them were served."""
        with self._lock:
            loaded = list(self._entries)
            counters = dict(self._counters)
        return {
            "loaded": [
                {
                    "owner": c.loader or c.owner, "role": c.role, "asset": c.label,
                    "users": sorted(self._users.get(c, ())), "bytes": self._measure(c),
                }
                for c in loaded
            ],
            **counters,
        }

    def loaded(self, owner: str | None = None) -> list[Component]:
        with self._lock:
            return [c for c in self._entries if owner is None or owner in self._users.get(c, ())]

    def _register(self, component: Component) -> None:
        self.residency.register(
            component.key,
            lambda: self.evict(component),
            lambda: self._measure(component),
            lambda: frozenset(self._users.get(component, {component.owner})),
        )

    def _remove(self, component: Component) -> _Entry | None:
        with self._lock:
            entry = self._entries.pop(component, None)
            listeners = [ref() for ref in self._listeners.get(component, ())]
            self._listeners[component] = [
                ref for ref in self._listeners.get(component, ()) if ref() is not None
            ]
        if entry is None:
            return None
        self.residency.forget(component.key)
        for callback in listeners:
            if callback is not None:
                callback()
        return entry

    def _reserve_host_memory(self, component: Component, modules: tuple[torch.nn.Module, ...]) -> None:
        """When memory pressure is likely (resident plus this component above
        60% of the GPU budget), pin its future host arena now."""
        if torch.device(component.device).type != "cuda" or not modules:
            return
        size = sum(tensor_bytes(module, device_type="cuda") for module in modules)
        budget = self.residency.budget_bytes or device_budget(component.device)
        if size >= RESERVE_MIN_BYTES and (
            self.residency.resident_bytes() + size > RESERVE_PRESSURE_FRACTION * budget
        ):
            self.host.reserve(modules)

    def _measure(self, component: Component) -> int:
        with self._lock:
            entry = self._entries.get(component)
        if entry is None:
            return 0
        if entry.size is None:
            if entry.measure is not None:
                entry.size = entry.measure(entry.payload)
            else:
                device_type = torch.device(component.device).type
                entry.size = sum(
                    tensor_bytes(module, device_type=device_type) for module in entry.modules(entry.payload)
                ) or tensor_bytes(entry.payload, device_type=device_type)
        return entry.size


    def put(self, component: Component, payload: Any, *, modules=payload_modules) -> None:
        """Install an already loaded payload as ``component``, replacing any.
        Nothing in production installs parts this way; it is the seam tests
        use to stand in a part without loading its files."""
        self._remove(component)
        self.get(component, lambda: payload, modules=modules)


COMPONENTS = ComponentCache()


class model_part(Generic[T]):
    """A runtime's model part as an attribute named like its role: the
    decorated method loads the part, and reading the attribute returns it
    through the component cache, loading it on first use."""

    def __init__(self, load: Callable[[Any], T]) -> None:
        self.load = load
        self.__doc__ = load.__doc__

    def __set_name__(self, owner: type, name: str) -> None:
        self.role = name

    def __get__(self, runtime: ComponentRuntime | None, owner: type | None = None) -> Any:
        if runtime is None:
            return self
        return runtime.component(self.role, lambda: self.load(runtime))


class ComponentRuntime:
    """Base for runtimes whose model parts live in a :class:`ComponentCache`.

    Subclasses set ``self.components`` (role -> :class:`Component`) and load
    parts with :class:`model_part` loaders (or :meth:`component`); everything
    else is shared.
    """

    components: dict[str, Component]

    def __init__(self, cache: ComponentCache = COMPONENTS):
        self.cache = cache
        self._listening: set[str] = set()
        self._role_caches: dict[str, _DerivedCache] = {}

    def role_cache(
        self, roles: str | tuple[str, ...], name: str, *,
        max_entries: int, max_bytes: int | None = None,
    ) -> LruCache:
        """A cache of values derived from the weights of ``roles`` (encoded
        prompts, projected sources...). It empties when any of those parts
        leaves the GPU and is carried to the next runtime that shares them all
        (:meth:`inherit`)."""
        roles = (roles,) if isinstance(roles, str) else tuple(roles)
        derived = self._role_caches.get(name)
        if derived is None:
            derived = self._role_caches[name] = _DerivedCache(
                roles, LruCache(max_entries, max_bytes=max_bytes),
            )
            for role in roles:
                self.cache.listen(self.components[role], derived.clear)
        return derived.cache

    def reference_cache(self) -> LruCache:
        """Reference images encoded by the VAE, by their content key."""
        return self.role_cache("vae", "reference_latents", max_entries=8, max_bytes=512 * 1024**2)

    @staticmethod
    def remembered(cache: LruCache, key: Hashable | None, compute: Callable[[], Any]) -> Any:
        """``compute()``, remembered in ``cache`` under ``key`` when its inputs
        have one (uploaded references do; ad-hoc tensors, ``None``, do not)."""
        return compute() if key is None else cache.get_or_compute(key, compute)

    def encode_references(
        self,
        images: Sequence[torch.Tensor],
        keys: Sequence[Hashable] | None,
        encode: Callable[[torch.Tensor], Any],
        *,
        tag: Hashable = (),
    ) -> list[Any]:
        """Each image encoded by ``encode``, remembered one by one in
        :meth:`reference_cache` under ``(tag, key, image shape)``: a reference
        an earlier render encoded is not encoded again, whatever it is
        combined with. Images without content ``keys`` (generated ones) are
        encoded every time."""
        if keys is None:
            return [encode(image) for image in images]
        if len(keys) != len(images):
            raise ValueError("reference keys must match the reference images")
        cache = self.reference_cache()
        return [
            cache.get_or_compute((tag, key, tuple(image.shape)), lambda image=image: encode(image))
            for image, key in zip(images, keys)
        ]

    def prompt_cache(self, name: str = "prompts") -> LruCache:
        """Encoded prompts, by whatever key the runtime encodes them under:
        one size and memory bound for every model."""
        return self.role_cache("text_encoder", name, max_entries=16, max_bytes=256 * 1024**2)

    def inherit(self, previous: ComponentRuntime) -> None:
        """Carry ``previous``'s derived caches whose parts both runtimes share."""
        for name, derived in previous._role_caches.items():
            if all(
                role in self.components and self.components[role] == previous.components.get(role)
                for role in derived.roles
            ):
                self.role_cache(
                    derived.roles, name,
                    max_entries=derived.cache.max_entries, max_bytes=derived.cache.max_bytes,
                ).update_from(derived.cache)

    def component(
        self, role: str, load: Callable[[], T], *,
        on_evict: Callable[[], None] | None = None,
        modules: Callable[[Any], tuple[torch.nn.Module, ...]] = payload_modules,
    ) -> T:
        """The loaded ``role``; ``on_evict`` (a bound method, held weakly)
        runs whenever it later leaves the GPU."""
        if on_evict is not None and role not in self._listening:
            self.cache.listen(self.components[role], on_evict)
            self._listening.add(role)
        return self.cache.get(self.components[role], load, modules=modules)

    def loaded(self, role: str) -> Any | None:
        """The payload of ``role`` if it is on the GPU, without loading it."""
        return self.cache.resident(self.components[role])

    def install(self, role: str, payload: Any) -> None:
        """Stand ``payload`` in for ``role`` (:meth:`ComponentCache.put`: the
        test seam)."""
        self.cache.put(self.components[role], payload)

    def evict(self, role: str) -> None:
        self.cache.evict(self.components[role])

    def declare_decode_vae(self, path: Path) -> None:
        """Declare the ``decode_vae`` part, a VAE at ``path`` declared like
        ``vae``, when ``path`` is not the VAE's own file."""
        vae = self.components["vae"]
        if Path(path) != vae.assets[0]:
            self.components["decode_vae"] = replace(vae, role="decode_vae", assets=(Path(path),))

    @property
    def decode_vae_model(self) -> Any:
        """The VAE that decodes renders: the ``decode_vae`` part when the
        runtime declares one (:meth:`declare_decode_vae`), loaded by the
        runtime's ``load_vae(path)`` like ``vae``; else ``vae``."""
        if "decode_vae" not in self.components:
            return self.vae  # type: ignore[attr-defined]
        path = self.components["decode_vae"].assets[0]
        return self.component("decode_vae", lambda: self.load_vae(path))  # type: ignore[attr-defined]

    @property
    def device(self) -> Any:
        """The device of the runtime's model configuration (``models``)."""
        return self.models.device  # type: ignore[attr-defined]

    def encode_negative(self, prompt: str) -> Any:
        """A negative prompt encodes like any prompt unless a model overrides it."""
        return self.encode_prompt(prompt)  # type: ignore[attr-defined]

    def expand_theme(self, theme: str, seed: int, system_prompt: str) -> str:
        """One image prompt for ``theme`` from a vision-language text encoder
        (a ``vision_language`` model's)."""
        return self.text_encoder.generate_prompt(theme, seed, system_prompt=system_prompt)  # type: ignore[attr-defined]

    def analyze_images(self, images: list[Any], prompt: str, **options: Any) -> str:
        """Answer ``prompt`` about ``images`` with a vision-language text encoder."""
        return self.text_encoder.analyze_images(images, prompt, **options)  # type: ignore[attr-defined]

    def release(self) -> None:
        """Drop runtime-local caches; components stay shared until evicted."""
        for derived in self._role_caches.values():
            derived.clear()


class _DerivedCache:
    """A cache derived from some model parts; ``clear`` is the listener the
    component cache calls when one of them leaves the GPU."""

    def __init__(self, roles: tuple[str, ...], cache: LruCache) -> None:
        self.roles = roles
        self.cache = cache

    def clear(self) -> None:
        self.cache.clear()


class RuntimeCache(Generic[R]):
    """A backend's runtime for its current model configuration.

    Runtimes are thin (components live in the :class:`ComponentCache`), so a
    new configuration simply replaces the old runtime; the components the two
    share stay loaded. A runtime may define ``inherit(previous)`` to carry
    caches that stay valid, such as encoded prompts, across the change.
    """

    def __init__(self, factory: Callable[[Hashable], R]):
        self.factory = factory
        self._lock = threading.RLock()
        self._models: Hashable | None = None
        self._runtime: R | None = None

    def get(self, models: Hashable) -> R:
        with self._lock:
            if (
                self._runtime is None or self._models != models
                # A checkpoint replaced on disk needs a runtime of the new files.
                or any(component.changed_on_disk() for component in self._runtime.components.values())
            ):
                runtime = self.factory(models)
                if self._runtime is not None:
                    runtime.inherit(self._runtime)
                    self._runtime.release()
                self._models, self._runtime = models, runtime
            return self._runtime

    def current(self) -> R | None:
        with self._lock:
            return self._runtime

    def clear(self) -> None:
        with self._lock:
            if self._runtime is not None:
                self._runtime.release()
            self._models = self._runtime = None
