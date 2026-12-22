"""Process-wide ownership of GPU-resident model components (#139).

Every backend registers the components it keeps on the GPU with
:data:`RESIDENCY`. Components are keyed by ``(owner, role, asset,
precision)`` where ``owner`` identifies a backend or processor. Incoming work
reserves weights and activations before optional resident components can stay
warm. Under pressure, :meth:`ResidencyManager.activate` evicts in this order:

1. diffusion transformers (``dit``),
2. decoders and VAEs (``decode_vae``, ``vae``),
3. auxiliary models (anything not listed),
4. keep-warm roles (``text_encoder`` and ``assistant_vlm`` by default),
   only while resident plus incoming working sets exceed the budget.

Within one role the least recently used component goes first. Evicted
components are parked in pinned host memory (:data:`HOST_TIER`) when they fit
its budget, so bringing them back is a host-to-device copy instead of a load.
The same manager grants one exclusive lease at a time, which lets training
and evaluation borrow the whole GPU without stopping the service.
"""

from __future__ import annotations

import gc
import json
import logging
import math
import os
import threading
import time
import weakref
from collections.abc import Callable, Iterable
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from .state import atomic_write_text

#: Eviction rank by role; lower ranks are released first.
EVICTION_ORDER: tuple[str, ...] = ("dit", "decode_vae", "vae")
DEFAULT_KEEP_WARM: frozenset[str] = frozenset({"text_encoder", "assistant_vlm"})
#: Share of device memory available to resident and incoming working sets.
DEFAULT_BUDGET_FRACTION = 0.85
HIGH_VRAM_BUDGET_FRACTION = 0.90
HIGH_VRAM_THRESHOLD_BYTES = 40 * (1024 ** 3)
MAX_LEASE_SECONDS = 7 * 24 * 3600
logger = logging.getLogger(__name__)


class LeaseConflict(RuntimeError):
    """Another holder owns the exclusive GPU lease."""


class GpuDrainedError(RuntimeError):
    """GPU work was refused because an exclusive lease is active."""


class MemoryAdmissionError(RuntimeError):
    """The incoming working set cannot fit after optional caches are released."""


@dataclass(frozen=True)
class MemoryReservation:
    owner: str
    workload: str
    weights_bytes: int
    activation_bytes: int
    assets: tuple[tuple[str, str], ...] = ()
    device: str = "cuda"
    keep_foreign: bool = False
    protected_owners: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.owner or not self.workload or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in (self.weights_bytes, self.activation_bytes)
        ):
            raise ValueError("memory reservations require an owner, workload and nonnegative estimates")

    @property
    def total_bytes(self) -> int:
        return self.weights_bytes + self.activation_bytes

    def requires(self, key: ComponentKey) -> bool:
        return key.owner == self.owner and (key.role, Path(key.asset).name) in self.assets


@dataclass(frozen=True, order=True)
class ComponentKey:
    owner: str
    role: str
    asset: str
    precision: str = ""


@dataclass
class _Resident:
    key: ComponentKey
    release: Callable[[], None]
    measure: Callable[[], int]
    last_used: float


@dataclass
class ExclusiveLease:
    holder: str
    acquired_at: float
    expires_at: float
    state: str = "draining"

    def as_json(self, now: float) -> dict[str, Any]:
        return {
            "holder": self.holder,
            "state": self.state,
            "expires_in_seconds": max(0, round(self.expires_at - now)),
        }


def tensor_bytes(value: Any, *, device_type: str | None = None) -> int:
    """Bytes held by the tensors of a module or of an object's modules."""
    seen: set[int] = set()
    total = 0

    def add(tensor: torch.Tensor) -> None:
        nonlocal total
        if device_type is not None and tensor.device.type != device_type:
            return
        try:
            pointer = tensor.untyped_storage().data_ptr()
            size = tensor.untyped_storage().nbytes()
        except (RuntimeError, NotImplementedError):
            # Quantized tensor subclasses may not expose one storage.
            try:
                size = tensor.numel() * tensor.element_size()
            except (RuntimeError, NotImplementedError) as exc:
                raise RuntimeError("cannot measure resident tensor storage") from exc
            pointer = id(tensor)
        if pointer not in seen:
            seen.add(pointer)
            total += size

    def visit(obj: Any) -> None:
        if isinstance(obj, torch.Tensor):
            add(obj)
        elif isinstance(obj, torch.nn.Module):
            for tensor in obj.parameters():
                add(tensor)
            for tensor in obj.buffers():
                add(tensor)

    if isinstance(value, (torch.Tensor, torch.nn.Module)):
        visit(value)
    elif value is not None:
        for attribute in vars(value).values() if hasattr(value, "__dict__") else ():
            visit(attribute)
    return total


def _device_budget(device: str = "cuda") -> float:
    if torch.device(device).type != "cuda":
        return float("inf")
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(torch.device(device))
        fraction = (
            HIGH_VRAM_BUDGET_FRACTION
            if total >= HIGH_VRAM_THRESHOLD_BYTES
            else DEFAULT_BUDGET_FRACTION
        )
        return min(total * fraction, free + torch.cuda.memory_reserved(device))
    return float("inf")


@dataclass
class ResidencyManager:
    """Track resident components and arbitrate backend switches."""

    budget_bytes: float | None = None
    keep_warm: frozenset[str] = DEFAULT_KEEP_WARM
    clock: Callable[[], float] = time.monotonic
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _residents: dict[ComponentKey, _Resident] = field(default_factory=dict)
    _active_owner: str | None = None
    _lease: ExclusiveLease | None = None
    _lease_path: Path | None = field(default=None, repr=False)
    _lease_changed: threading.Condition = field(init=False, repr=False)
    _reservation: MemoryReservation | None = field(default=None, repr=False)
    _admission: dict[str, Any] | None = field(default=None, repr=False)
    _observed: OrderedDict[str, int] = field(default_factory=OrderedDict, repr=False)
    _optional_bytes: int = field(default=0, repr=False)
    _admission_history: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=16), repr=False)

    def __post_init__(self) -> None:
        self._lease_changed = threading.Condition(self._lock)

    # --- component registry --------------------------------------------------
    def register(
        self,
        key: ComponentKey,
        release: Callable[[], None],
        measure: Callable[[], int] = lambda: 0,
    ) -> None:
        with self._lock:
            self._residents[key] = _Resident(key, release, measure, self.clock())

    def register_object(
        self,
        key: ComponentKey,
        component: Any,
        release: Callable[[], None],
    ) -> None:
        """Register ``component`` without keeping it alive."""
        size = tensor_bytes(component)
        try:
            reference = weakref.ref(component)
        except TypeError:
            self.register(key, release, lambda: size)
            return
        self.register(
            key,
            release,
            lambda: size if reference() is not None else 0,
        )

    def touch(self, key: ComponentKey) -> None:
        with self._lock:
            resident = self._residents.get(key)
            if resident is not None:
                resident.last_used = self.clock()

    def forget(self, key: ComponentKey) -> None:
        with self._lock:
            self._residents.pop(key, None)

    def forget_owner(self, owner: str, roles: Iterable[str] | None = None) -> None:
        wanted = None if roles is None else set(roles)
        with self._lock:
            for key in [
                key for key in self._residents
                if key.owner == owner and (wanted is None or key.role in wanted)
            ]:
                del self._residents[key]

    def resident(self) -> list[dict[str, Any]]:
        with self._lock:
            residents = sorted(self._residents.values(), key=lambda r: r.key)
        return [
            {
                "owner": r.key.owner,
                "role": r.key.role,
                "asset": r.key.asset,
                "precision": r.key.precision,
                "bytes": r.measure(),
            }
            for r in residents
        ]

    def resident_bytes(self) -> int:
        with self._lock:
            residents = list(self._residents.values())
        return sum(r.measure() for r in residents)

    # --- switching -----------------------------------------------------------
    def _rank(self, role: str) -> int:
        if role in self.keep_warm:
            return len(EVICTION_ORDER) + 1
        if role in EVICTION_ORDER:
            return EVICTION_ORDER.index(role)
        return len(EVICTION_ORDER)

    def activate(
        self, owner: str, reservation: MemoryReservation | None = None,
        *, make_active: bool = True,
    ) -> list[ComponentKey]:
        """Make ``owner`` the active backend and evict what it cannot share.

        ``make_active=False`` only makes room for ``reservation`` (a finishing
        stage), leaving the active backend unchanged. Returns the evicted keys
        in release order.
        """
        with self._lock:
            if reservation is not None and reservation.owner != owner:
                raise ValueError("reservation owner does not match activation")
            others = sorted(
                (r for r in self._residents.values() if r.key.owner != owner),
                key=lambda r: (self._rank(r.key.role), r.last_used),
            )
            victims = [
                r for r in others if r.key.role not in self.keep_warm
                and not (reservation and reservation.keep_foreign)
                and not (reservation and r.key.owner in reservation.protected_owners)
            ]
            budget = (
                self.budget_bytes if self.budget_bytes is not None
                else _device_budget(reservation.device if reservation else "cuda")
            )
            sizes = {r.key: r.measure() for r in self._residents.values()}
            needed = {
                key for key in sizes
                if reservation is not None and reservation.requires(key)
            }
            protected = {
                key for key in sizes if reservation is not None
                and key.owner in reservation.protected_owners and key not in needed
            }
            protected_bytes = sum(sizes[key] for key in protected)
            estimate = (
                max(
                    reservation.total_bytes,
                    self._observed.get(reservation.workload, 0),
                    sum(sizes[key] for key in needed) + reservation.activation_bytes,
                ) if reservation is not None else 0
            )
            self._reservation = reservation
            if reservation is not None:
                if self._admission is not None:
                    self._admission_history.append(dict(self._admission))
                self._admission = {
                    "owner": owner, "workload": reservation.workload,
                    "weights_bytes": reservation.weights_bytes,
                    "activation_bytes": reservation.activation_bytes,
                    "estimated_working_set_bytes": estimate,
                    "budget_bytes": None if math.isinf(budget) else int(budget),
                    "observed_peak_bytes": 0, "outcome": "admitting",
                    "protected_resident_bytes": protected_bytes,
                }
                if estimate + protected_bytes > budget:
                    self._reject_admission(estimate + protected_bytes, budget)
            optional = sorted(
                (r for r in self._residents.values() if r.key not in (needed | protected) and r not in victims),
                key=lambda r: (self._rank(r.key.role), r.last_used),
            )
            remaining = sum(
                sizes[r.key] for r in optional
            ) + estimate + protected_bytes + self._untracked_bytes(reservation, sum(sizes.values()))
            for resident in optional:
                if remaining <= budget:
                    break
                victims.append(resident)
                remaining -= sizes[resident.key]
            if make_active:
                self._active_owner = owner
        released = self._release(victims)
        while reservation is not None:
            with self._lock:
                self._optional_bytes = sum(
                    resident.measure() for resident in self._residents.values()
                    if not reservation.requires(resident.key)
                )
                required = estimate + self._optional_bytes
                # Release callbacks may leave live session tensors outside the cache.
                required += self._untracked_bytes(reservation, self.resident_bytes())
                budget = self.budget_bytes if self.budget_bytes is not None else _device_budget(reservation.device)
                self._admission["estimated_peak_bytes"] = required
                self._admission["evicted_components"] = len(released)
                self._admission["budget_bytes"] = None if math.isinf(budget) else int(budget)
                if required <= budget:
                    self._admission["outcome"] = "admitted"
                    logger.info(
                        "GPU admission %s: estimated_peak=%d budget=%s evicted=%d",
                        reservation.workload, required, budget, len(released),
                    )
                    break
                remaining_optional = sorted(
                    (r for r in self._residents.values() if not reservation.requires(r.key)
                     and r.key.owner not in reservation.protected_owners),
                    key=lambda r: (self._rank(r.key.role), r.last_used),
                )
                if not remaining_optional:
                    self._reject_admission(required, budget)
            released.extend(self._release(remaining_optional[:1]))
        return released

    def _untracked_bytes(self, reservation: MemoryReservation | None, tracked: int) -> int:
        if (
            reservation is not None and self.budget_bytes is None
            and torch.device(reservation.device).type == "cuda" and torch.cuda.is_available()
        ):
            return max(0, torch.cuda.memory_allocated(reservation.device) - tracked)
        return 0

    def _reject_admission(self, required: int, budget: float) -> None:
        if self._admission is not None:
            self._admission["outcome"] = "rejected"
        message = (
            f"GPU memory admission rejected: estimated {required / 1024**3:.2f} GiB "
            f"exceeds available budget {budget / 1024**3:.2f} GiB; "
            "reduce the canvas, batch, reference count or processor resolution, "
            "or release other GPU workloads"
        )
        logger.warning(message)
        raise MemoryAdmissionError(message)

    def observe_peak(self, peak_bytes: int, *, out_of_memory: bool = False) -> None:
        with self._lock:
            reservation, admission = self._reservation, self._admission
            if reservation is None or admission is None:
                return
            admission["observed_peak_bytes"] = max(admission["observed_peak_bytes"], peak_bytes)
            working = max(0, peak_bytes - self._optional_bytes)
            previous = self._observed.pop(reservation.workload, 0)
            corrected = max(previous, math.ceil(working * 1.1))
            if out_of_memory:
                corrected = max(corrected, math.ceil(admission["estimated_working_set_bytes"] * 1.25))
                admission["outcome"] = "allocation-failed"
            self._observed[reservation.workload] = corrected
            while len(self._observed) > 128:
                self._observed.popitem(last=False)
            if working > admission["estimated_working_set_bytes"] or out_of_memory:
                if not out_of_memory:
                    admission["outcome"] = "underestimated"
                logger.warning(
                    "GPU reservation %s underestimated memory: estimate=%d, observed=%d, allocation_failed=%s",
                    reservation.workload, admission["estimated_working_set_bytes"],
                    working, out_of_memory,
                )

    def release_all(self) -> list[ComponentKey]:
        """Release every registered component in eviction order."""
        with self._lock:
            victims = sorted(
                self._residents.values(),
                key=lambda r: (self._rank(r.key.role), r.last_used),
            )
            self._active_owner = None
            self._reservation = None
        return self._release(victims)

    def _release(self, victims: list[_Resident]) -> list[ComponentKey]:
        released = []
        for resident in victims:
            with self._lock:
                if self._residents.get(resident.key) is not resident:
                    continue
                del self._residents[resident.key]
            resident.release()
            released.append(resident.key)
        if released:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return released

    # --- exclusive lease -----------------------------------------------------
    def configure_lease_storage(self, path: Path) -> None:
        """Restore ownership before service GPU work can start."""
        with self._lock:
            if self._lease is not None or self._residents:
                raise RuntimeError("configure lease storage before loading models or granting leases")
            self._lease_path = path
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                return
            if payload is None:
                return
            if not isinstance(payload, dict) or payload.get("schema") != 1:
                raise ValueError(f"invalid GPU lease state: {path}")
            holder, expires = payload.get("holder"), payload.get("expires_at")
            if (not isinstance(holder, str) or not holder.strip() or
                isinstance(expires, bool) or not isinstance(expires, (int, float)) or
                not math.isfinite(expires)):
                raise ValueError(f"invalid GPU lease state: {path}")
            remaining = min(MAX_LEASE_SECONDS, expires - time.time())
            if remaining > 0:
                now = self.clock()
                # This is a fresh service process: its old GPU work is gone.
                self._lease = ExclusiveLease(holder, now, now + remaining, "drained")

    def _save_lease(self, holder: str | None = None, expires_at: float = 0) -> None:
        if self._lease_path is not None:
            payload = None if holder is None else {
                "schema": 1, "holder": holder,
                "expires_at": time.time() + max(0, expires_at - self.clock()),
            }
            atomic_write_text(self._lease_path, json.dumps(payload) + "\n", mode=0o600)

    def _current_lease(self) -> ExclusiveLease | None:
        lease = self._lease
        if lease is not None and self.clock() >= lease.expires_at:
            self._save_lease()
            self._lease = None
            self._lease_changed.notify_all()
            return None
        return lease

    def lease(self) -> ExclusiveLease | None:
        with self._lock:
            return self._current_lease()

    def begin_exclusive(self, holder: str, ttl_seconds: float) -> tuple[ExclusiveLease, bool]:
        """Grant or renew the lease; return it and whether it is new."""
        if not 0 < ttl_seconds <= MAX_LEASE_SECONDS:
            raise ValueError(
                f"ttl_seconds must be between 1 and {MAX_LEASE_SECONDS}"
            )
        with self._lock:
            now = self.clock()
            lease = self._current_lease()
            if lease is not None:
                if lease.holder != holder:
                    raise LeaseConflict(
                        f"the GPU is already leased to {lease.holder!r}"
                    )
                self._save_lease(holder, now + ttl_seconds)
                lease.expires_at = now + ttl_seconds
                return lease, False
            self._save_lease(holder, now + ttl_seconds)
            self._lease = ExclusiveLease(holder, now, now + ttl_seconds)
            self._lease_changed.notify_all()
            return self._lease, True

    def mark_drained(self, holder: str) -> None:
        with self._lock:
            lease = self._current_lease()
            if lease is not None and lease.holder == holder:
                lease.state = "drained"
                self._lease_changed.notify_all()

    def end_exclusive(self, holder: str) -> bool:
        with self._lock:
            lease = self._current_lease()
            if lease is None:
                return False
            if lease.holder != holder:
                raise LeaseConflict(
                    f"the GPU is leased to {lease.holder!r}, not {holder!r}"
                )
            self._save_lease()
            self._lease = None
            self._lease_changed.notify_all()
            return True

    def wait_for_lease_change(self, timeout: float) -> None:
        with self._lock:
            self._lease_changed.wait(timeout)

    def status(self) -> dict[str, Any]:
        with self._lock:
            lease = self._current_lease()
            active = self._active_owner
            now = self.clock()
            admission = None if self._admission is None else dict(self._admission)
            history = list(self._admission_history)
        return {
            "state": "ready" if lease is None else lease.state,
            "lease": None if lease is None else lease.as_json(now),
            "active_backend": active,
            "resident": self.resident(),
            "admission": admission,
            "admission_history": history,
            "host": HOST_TIER.status(),
        }


#: Share of physical memory parked model weights may pin.
HOST_TIER_MEMORY_FRACTION = 0.35
HOST_TIER_MAX_BYTES = 96 * (1024 ** 3)
_ARENA_ALIGNMENT = 512
_ARENA_GRANULE = 64 * (1024 ** 2)


def _default_host_budget() -> int:
    try:
        physical = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError):
        return 0
    return int(min(HOST_TIER_MAX_BYTES, physical * HOST_TIER_MEMORY_FRACTION))


class _Arena:
    """A page-locked host buffer that one parked component is carved from.

    Registering an ordinary allocation pins it about five times faster than
    the CUDA host allocator (0.1 s against 0.5 s per GiB), and arenas are
    reused, so a component parked again only pays for the copy.
    """

    def __init__(self, nbytes: int):
        self.nbytes = nbytes
        self.buffer = torch.empty(nbytes, dtype=torch.uint8)
        torch.cuda.check_error(
            torch.cuda.cudart().cudaHostRegister(self.buffer.data_ptr(), nbytes, 0)
        )

    def close(self) -> None:
        """Unpin the buffer; it must not stay registered once freed, or a
        later allocation at the same address cannot be pinned."""
        buffer = self.__dict__.pop("buffer", None)
        if buffer is not None:
            torch.cuda.cudart().cudaHostUnregister(buffer.data_ptr())

    __del__ = close

    def holds(self, tensor: torch.Tensor) -> bool:
        start = self.buffer.data_ptr()
        return tensor.device.type == "cpu" and start <= tensor.data_ptr() < start + self.nbytes


@dataclass
class _Parked:
    payload: Any
    modules: tuple[torch.nn.Module, ...]
    arena: _Arena
    nbytes: int
    slots: list[tuple[torch.nn.Module, str, str]]  # (module, "_parameters" | "_buffers", name)


def _span(tensor: torch.Tensor) -> int:
    """Bytes ``tensor`` covers from its first element, aligned for the arena."""
    if tensor.numel() == 0:
        return 0
    elements = 1 + sum((size - 1) * stride for size, stride in zip(tensor.size(), tensor.stride()))
    return -(-elements * tensor.element_size() // _ARENA_ALIGNMENT) * _ARENA_ALIGNMENT


def _dense(tensor: torch.Tensor) -> bool:
    """Whether ``tensor`` covers its span exactly once (no broadcast strides)."""
    if tensor.numel() == 0:
        return True
    elements = 1 + sum((size - 1) * stride for size, stride in zip(tensor.size(), tensor.stride()))
    return elements == tensor.numel() and all(stride > 0 for stride in tensor.stride())


def _cuda_slots(modules: Iterable[torch.nn.Module]) -> list[tuple[torch.nn.Module, str, str]]:
    return [
        (module, kind, name)
        for root in modules for module in root.modules()
        for kind in ("_parameters", "_buffers")
        for name, tensor in getattr(module, kind).items()
        if tensor is not None and tensor.device.type == "cuda"
    ]


@torch.no_grad()
def _restore_slots(
    slots: list[tuple[torch.nn.Module, str, str]], device: torch.device,
    moved: dict[int, tuple[torch.Tensor, torch.Tensor]],
) -> None:
    """Return GPU tensors a module rebuilt on the CPU while parked (a module's
    own ``_apply`` may recreate derived buffers such as rotary bands)."""
    for module, kind, name in slots:
        tensor = getattr(module, kind).get(name)
        if tensor is None or tensor.device.type != "cpu":
            continue
        with torch.inference_mode(tensor.is_inference()):
            result = tensor.data.to(device)
        if kind == "_parameters":
            tensor.data = result
        else:
            module._buffers[name] = result
            moved[id(tensor)] = (tensor, result)
    torch.cuda.synchronize()


def _module_tensors(modules: Iterable[torch.nn.Module]) -> list[torch.Tensor]:
    seen: set[int] = set()
    tensors = []
    for module in modules:
        for tensor in [*module.parameters(), *module.buffers()]:
            if tensor.device.type == "cuda" and id(tensor) not in seen:
                seen.add(id(tensor))
                tensors.append(tensor)
    return tensors


class HostTier:
    """Pinned host memory for model components evicted from the GPU.

    A parked component keeps its exact prepared state (merged adapters,
    quantized and fused weights, compiled blocks), so restoring it is a
    host-to-device copy at about 50 GB/s instead of roughly 3 s to load and
    prepare a model again. Entries are keyed by the runtime's model identity
    and restored only on an exact match. Pinned bytes, parked or kept for
    reuse, stay within the budget; the least recently parked entries go first.
    """

    def __init__(self, budget_bytes: int | None = None):
        self.budget_bytes = _default_host_budget() if budget_bytes is None else budget_bytes
        self._lock = threading.RLock()
        self._entries: OrderedDict[Any, _Parked] = OrderedDict()
        self._free: list[_Arena] = []

    def park(self, identity: Any, payload: Any, modules: Iterable[torch.nn.Module]) -> bool:
        """Move ``modules`` to pinned host memory and keep ``payload`` under
        ``identity``. Returns False when the tier cannot hold them."""
        modules = tuple(modules)
        tensors = _module_tensors(modules)
        nbytes = sum(_span(tensor) for tensor in tensors)
        if (not nbytes or nbytes > self.budget_bytes or not torch.cuda.is_available()
                or not all(_dense(tensor) for tensor in tensors)):
            return False
        with self._lock:
            self._discard_entry(identity)
            try:
                arena = self._arena(nbytes)
            except RuntimeError as exc:  # the host refused to pin the memory
                logger.warning("could not park %s in host memory: %s", identity, exc)
                return False
            started = time.perf_counter()
            device = tensors[0].device
            slots = _cuda_slots(modules)
            try:
                moved = _move_modules(modules, arena)
            except Exception:
                _move_modules(modules, device, arena)
                self._free.append(arena)
                logger.exception("could not park %s in host memory", identity)
                return False
            self._entries[identity] = _Parked(_remap(payload, moved), modules, arena, nbytes, slots)
        logger.info(
            "parked %.2f GiB in host memory in %.2f s",
            nbytes / 1024**3, time.perf_counter() - started,
        )
        return True

    def take(self, identity: Any, device: str | torch.device) -> Any | None:
        """Restore the component parked under ``identity`` to ``device``."""
        with self._lock:
            entry = self._entries.pop(identity, None)
            if entry is None:
                return None
            started = time.perf_counter()
            moved = _move_modules(entry.modules, torch.device(device), entry.arena)
            _restore_slots(entry.slots, torch.device(device), moved)
            self._free.append(entry.arena)
        logger.info(
            "restored %.2f GiB from host memory in %.2f s",
            entry.nbytes / 1024**3, time.perf_counter() - started,
        )
        return _remap(entry.payload, moved)

    def clear(self) -> None:
        """Drop every parked component and unpin all host memory."""
        with self._lock:
            for identity in list(self._entries):
                self._discard_entry(identity)
            while self._free:
                self._free.pop().close()

    def _discard_entry(self, identity: Any) -> None:
        entry = self._entries.pop(identity, None)
        if entry is not None:
            self._free.append(entry.arena)

    def _arena(self, nbytes: int) -> _Arena:
        """A free arena that fits ``nbytes`` without wasting half of it, else a
        new one. Idle arenas, then the oldest entries, make room for it."""
        size = -(-nbytes // _ARENA_GRANULE) * _ARENA_GRANULE
        while True:
            fits = [
                arena for arena in self._free
                if nbytes <= arena.nbytes <= max(2 * nbytes, size)
            ]
            if fits:
                arena = min(fits, key=lambda candidate: candidate.nbytes)
                self._free.remove(arena)
                return arena
            if self.pinned_bytes() + size <= self.budget_bytes:
                return _Arena(size)
            if self._free:
                largest = max(self._free, key=lambda candidate: candidate.nbytes)
                self._free.remove(largest)
                largest.close()
            elif self._entries:
                self._discard_entry(next(iter(self._entries)))
            else:
                raise RuntimeError("host tier budget exhausted")

    def parked_bytes(self) -> int:
        with self._lock:
            return sum(entry.nbytes for entry in self._entries.values())

    def pinned_bytes(self) -> int:
        with self._lock:
            return sum(entry.arena.nbytes for entry in self._entries.values()) + sum(
                arena.nbytes for arena in self._free
            )

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "budget_bytes": self.budget_bytes,
                "parked_bytes": self.parked_bytes(),
                "pinned_bytes": self.pinned_bytes(),
                "entries": len(self._entries),
            }


@torch.no_grad()
def _move_modules(
    modules: Iterable[torch.nn.Module], target: _Arena | torch.device,
    source: _Arena | None = None,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Move parameters and buffers into ``target``: GPU tensors into an arena
    (parking), or the tensors held in the ``source`` arena to a device
    (restoring). Tensors a model keeps on the CPU on purpose stay there.

    Each tensor keeps its strides (compiled graphs check them), and a tensor
    registered in several modules (a shared adapter gate) stays one tensor.
    Returns ``id(original) -> (original, moved)`` for every moved tensor.
    """
    moved: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    offset = 0

    def move(tensor: torch.Tensor) -> torch.Tensor:
        nonlocal offset
        if id(tensor) in moved:
            return moved[id(tensor)][1]
        if isinstance(target, _Arena):
            if tensor.device.type != "cuda" or tensor.numel() == 0:
                return tensor
        elif not source.holds(tensor):
            return tensor
        # Weights loaded under inference mode must stay inference tensors, and
        # tensors written in place outside it (adapter gates) must not become one.
        with torch.inference_mode(tensor.is_inference()):
            if isinstance(target, _Arena):
                span = _span(tensor)
                result = (
                    target.buffer[offset:offset + span]
                    .view(tensor.dtype)
                    .as_strided(tensor.size(), tensor.stride())
                )
                offset += span
                result.copy_(tensor, non_blocking=True)
            else:
                result = tensor.to(target, non_blocking=True)
        moved[id(tensor)] = (tensor, result)
        return result

    for module in modules:
        module._apply(move)
    torch.cuda.synchronize()
    return moved


def _remap(value: Any, moved: dict[int, tuple[torch.Tensor, torch.Tensor]]) -> Any:
    """``value`` with tensors that moved alongside the modules replaced."""
    if isinstance(value, torch.Tensor):
        return moved[id(value)][1] if id(value) in moved else value
    if isinstance(value, dict):
        return {key: _remap(item, moved) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_remap(item, moved) for item in value)
    return value


RESIDENCY = ResidencyManager()
HOST_TIER = HostTier()
