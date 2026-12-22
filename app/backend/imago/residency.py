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
    #: Exact components the work runs on. Without them, residents are matched
    #: by owner, role and asset name, which cannot tell a checkpoint with
    #: runtime adapters or without compilation from the plain one.
    components: frozenset[ComponentKey] = frozenset()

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
        if self.components:
            return key in self.components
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
    #: Backends using the component; one shared by several lists them all.
    owners: Callable[[], frozenset[str]] | None = None

    def used_by(self) -> frozenset[str]:
        return self.owners() if self.owners is not None else frozenset({self.key.owner})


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


def device_budget(device: str = "cuda") -> float:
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
    _job_owners: frozenset[str] = field(default=frozenset(), repr=False)
    _job_current: frozenset[str] = field(default=frozenset(), repr=False)
    _job_upcoming: frozenset[str] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self._lease_changed = threading.Condition(self._lock)

    # --- component registry --------------------------------------------------
    def register(
        self,
        key: ComponentKey,
        release: Callable[[], None],
        measure: Callable[[], int] = lambda: 0,
        owners: Callable[[], frozenset[str]] | None = None,
    ) -> None:
        with self._lock:
            self._residents[key] = _Resident(key, release, measure, self.clock(), owners)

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

    # --- job needs -----------------------------------------------------------
    def plan_job(self, owners: Iterable[str]) -> None:
        """Start a job that uses ``owners``.

        Eviction prefers components that neither the rest of this job nor the
        next job needs, then ones only the next job needs. Without a known
        next job (:meth:`plan_next_job`), it is assumed to resemble this one
        (repeated and idle generation).
        """
        with self._lock:
            self._job_owners = self._job_current = frozenset(owners)

    def advance_job(self, remaining: Iterable[str]) -> None:
        """Owners the job's remaining stages still need."""
        with self._lock:
            self._job_current = frozenset(remaining)

    def plan_next_job(self, owners: Iterable[str] | None) -> None:
        """Owners the job queued after the running one uses, if known."""
        with self._lock:
            self._job_upcoming = None if owners is None else frozenset(owners)

    def next_job_owners(self) -> frozenset[str] | None:
        with self._lock:
            return self._job_upcoming

    def end_job(self) -> None:
        with self._lock:
            self._job_owners = self._job_current = frozenset()
            self._job_upcoming = None

    def _tier(self, resident: _Resident) -> int:
        """Eviction tier: lower tiers leave the GPU first."""
        owners = resident.used_by()
        if owners & self._job_current:
            return 3
        upcoming = self._job_upcoming if self._job_upcoming is not None else self._job_owners
        if owners & upcoming:
            return 2
        return 1 if resident.key.role in self.keep_warm else 0

    def _choose(self, candidates: list[_Resident], sizes: dict[ComponentKey, int], deficit: float) -> list[_Resident]:
        """Victims freeing ``deficit`` bytes at the least cost.

        Tiers are exhausted in order. Within a tier the smallest component
        that covers what is still missing goes alone; otherwise the largest
        goes and the search repeats. That moves the fewest bytes, which is
        what both host parking and reloading cost. Ties go to the least
        recently used.
        """
        chosen: list[_Resident] = []
        tiers: dict[int, list[_Resident]] = {}
        for resident in candidates:
            tiers.setdefault(self._tier(resident), []).append(resident)
        for tier in sorted(tiers):
            pool = sorted(tiers[tier], key=lambda r: r.last_used)
            while deficit > 0 and pool:
                covering = [r for r in pool if sizes[r.key] >= deficit]
                pick = (
                    min(covering, key=lambda r: sizes[r.key]) if covering
                    else max(pool, key=lambda r: sizes[r.key])
                )
                pool.remove(pick)
                chosen.append(pick)
                deficit -= sizes[pick.key]
            if deficit <= 0:
                break
        return chosen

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
                (r for r in self._residents.values() if owner not in r.used_by()),
                key=lambda r: (self._rank(r.key.role), r.last_used),
            )
            victims = [
                r for r in others if r.key.role not in self.keep_warm
                and not (reservation and reservation.keep_foreign)
                and not (reservation and r.used_by() & set(reservation.protected_owners))
            ]
            budget = (
                self.budget_bytes if self.budget_bytes is not None
                else device_budget(reservation.device if reservation else "cuda")
            )
            sizes = {r.key: r.measure() for r in self._residents.values()}
            needed = {
                key for key in sizes
                if reservation is not None and reservation.requires(key)
            }
            protected = {
                r.key for r in self._residents.values() if reservation is not None
                and r.used_by() & set(reservation.protected_owners) and r.key not in needed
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
            optional = [
                r for r in self._residents.values()
                if r.key not in (needed | protected) and r not in victims
            ]
            remaining = sum(
                sizes[r.key] for r in optional
            ) + estimate + protected_bytes + self._untracked_bytes(reservation, sum(sizes.values()))
            victims.extend(self._choose(optional, sizes, remaining - budget))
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
                budget = self.budget_bytes if self.budget_bytes is not None else device_budget(reservation.device)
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
                remaining_optional = [
                    r for r in self._residents.values() if not reservation.requires(r.key)
                    and not r.used_by() & set(reservation.protected_owners)
                ]
                if not remaining_optional:
                    self._reject_admission(required, budget)
                more = self._choose(
                    remaining_optional, {r.key: r.measure() for r in remaining_optional}, required - budget,
                )
            released.extend(self._release(more or remaining_optional[:1]))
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
#: Memory always left to everything else (job images, input caches, other
#: processes and the page cache that model reloads read from).
HOST_RESERVE_FRACTION = 0.15
HOST_RESERVE_MIN_BYTES = 16 * (1024 ** 3)
_ARENA_ALIGNMENT = 512
_ARENA_GRANULE = 64 * (1024 ** 2)


def _physical_memory() -> int:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError):
        return 0


def _default_host_budget() -> int:
    return int(min(HOST_TIER_MAX_BYTES, _physical_memory() * HOST_TIER_MEMORY_FRACTION))


def _available_memory() -> int | None:
    """``MemAvailable``: what the host can still give without swapping."""
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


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


@dataclass
class _MirrorView:
    tensor: weakref.ref
    host: torch.Tensor
    pointer: int
    version: int | None
    parameter: bool


@dataclass
class _Mirror:
    """A restored component's host copy, kept so moving it off the GPU again
    only copies what changed."""

    arena: _Arena
    nbytes: int
    views: dict[int, _MirrorView]
    immutable: bool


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
    moved: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> None:
    """Return GPU tensors a module rebuilt on the CPU while parked (a module's
    own ``_apply`` may recreate derived buffers such as rotary bands)."""
    for module, kind, name in slots:
        tensor = getattr(module, kind).get(name)
        if tensor is None or tensor.device.type != "cpu":
            continue
        source = tensor.data
        with torch.inference_mode(tensor.is_inference()):
            result = source.to(device)
        if kind == "_parameters":
            tensor.data = result
        else:
            module._buffers[name] = result
        moved[id(tensor)] = (tensor, result, source)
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

    def __init__(
        self,
        budget_bytes: int | None = None,
        *,
        available: Callable[[], int | None] = _available_memory,
        blocked: Callable[[], bool] = lambda: False,
    ):
        self.budget_bytes = _default_host_budget() if budget_bytes is None else budget_bytes
        self.available = available
        self.blocked = blocked
        self._lock = threading.RLock()
        self._entries: OrderedDict[Any, _Parked] = OrderedDict()
        self._mirrors: OrderedDict[Any, _Mirror] = OrderedDict()
        self._free: list[_Arena] = []
        self._counters = {
            "parks": 0, "parks_from_kept_copy": 0, "restores": 0,
            "parked_bytes_total": 0, "restored_bytes_total": 0,
            "park_seconds_total": 0.0, "restore_seconds_total": 0.0,
        }

    def _count(self, kind: str, nbytes: int, seconds: float) -> None:
        with self._lock:
            counters = self._counters
            if kind == "restore":
                counters["restores"] += 1
                counters["restored_bytes_total"] += nbytes
                counters["restore_seconds_total"] += seconds
            else:
                counters["parks"] += 1
                counters["parks_from_kept_copy"] += kind == "park-kept"
                counters["parked_bytes_total"] += nbytes
                counters["park_seconds_total"] += seconds

    def allowed_bytes(self) -> int:
        """Pinned bytes the host can afford now: the budget, less whatever
        would cut into the reserve left to everything else."""
        if self.blocked():
            return 0
        available = self.available()
        if available is None:
            return self.budget_bytes
        reserve = max(HOST_RESERVE_MIN_BYTES, int(_physical_memory() * HOST_RESERVE_FRACTION))
        return max(0, min(self.budget_bytes, self.pinned_bytes() + available - reserve))

    def trim(self) -> None:
        """Unpin down to :meth:`allowed_bytes`: idle arenas first, then the
        oldest parked components."""
        with self._lock:
            allowed = self.allowed_bytes()
            while self.pinned_bytes() > allowed and (self._free or self._mirrors or self._entries):
                self._give_up_one()

    def _give_up_one(self) -> None:
        """Release the cheapest pinned memory: an idle arena, then a mirror
        (its component is still on the GPU), then the oldest parked entry."""
        if self._free:
            largest = max(self._free, key=lambda arena: arena.nbytes)
            self._free.remove(largest)
            largest.close()
        elif self._mirrors:
            self._free.append(self._mirrors.popitem(last=False)[1].arena)
        else:
            self._discard_entry(next(iter(self._entries)))

    def park(self, identity: Any, payload: Any, modules: Iterable[torch.nn.Module]) -> bool:
        """Move ``modules`` to pinned host memory and keep ``payload`` under
        ``identity``. Returns False when the tier cannot hold them."""
        modules = tuple(modules)
        tensors = _module_tensors(modules)
        nbytes = sum(_span(tensor) for tensor in tensors)
        if (not nbytes or nbytes > self.budget_bytes or not torch.cuda.is_available()
                or self.blocked() or not all(_dense(tensor) for tensor in tensors)):
            return False
        with self._lock:
            self._discard_entry(identity)
            mirror = self._mirrors.pop(identity, None)
            if mirror is not None:
                started = time.perf_counter()
                try:
                    parked = self._park_mirrored(mirror, payload, modules, tensors, nbytes)
                except Exception:
                    _move_modules(modules, tensors[0].device, mirror.arena)
                    logger.exception("could not park %s onto its kept copy", identity)
                    parked = None
                if parked is not None:
                    self._entries[identity] = parked
                    seconds = time.perf_counter() - started
                    self._count("park-kept", nbytes, seconds)
                    logger.info(
                        "parked %.2f GiB in host memory from its kept copy in %.2f s",
                        nbytes / 1024**3, seconds,
                    )
                    return True
                self._free.append(mirror.arena)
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
        seconds = time.perf_counter() - started
        self._count("park", nbytes, seconds)
        logger.info("parked %.2f GiB in host memory in %.2f s", nbytes / 1024**3, seconds)
        return True

    def take(self, identity: Any, device: str | torch.device, *, keep_copy: bool = False) -> Any | None:
        """Restore the component parked under ``identity`` to ``device``.

        ``keep_copy`` (for components whose weights never change once loaded)
        keeps the host copy, so parking the component again copies only
        buffers and tensors that did change.
        """
        with self._lock:
            entry = self._entries.pop(identity, None)
            if entry is None:
                return None
            started = time.perf_counter()
            moved = _move_modules(entry.modules, torch.device(device), entry.arena)
            _restore_slots(entry.slots, torch.device(device), moved)
            if keep_copy:
                self._mirrors[identity] = _Mirror(entry.arena, entry.nbytes, _mirror_views(moved), True)
            else:
                self._free.append(entry.arena)
        seconds = time.perf_counter() - started
        self._count("restore", entry.nbytes, seconds)
        logger.info("restored %.2f GiB from host memory in %.2f s", entry.nbytes / 1024**3, seconds)
        return _remap(entry.payload, moved)

    def reserve(self, modules: Iterable[torch.nn.Module]) -> None:
        """Pin, in the background, an arena that ``modules`` will fit, so the
        first eviction of a freshly loaded component only pays for the copy."""
        if not torch.cuda.is_available() or self.blocked():
            return
        tensors = _module_tensors(modules)
        nbytes = sum(_span(tensor) for tensor in tensors)
        size = -(-nbytes // _ARENA_GRANULE) * _ARENA_GRANULE
        with self._lock:
            if not nbytes or any(nbytes <= arena.nbytes <= max(2 * nbytes, size) for arena in self._free):
                return
            if self.pinned_bytes() + size > self.allowed_bytes():
                return

        def pin() -> None:
            try:
                arena = _Arena(size)
            except RuntimeError as exc:
                logger.warning("could not reserve host memory: %s", exc)
                return
            with self._lock:
                if self.pinned_bytes() + size <= self.allowed_bytes():
                    self._free.append(arena)
                    return
            arena.close()

        threading.Thread(target=pin, name="imago-host-reserve", daemon=True).start()

    def parked_size(self, identity: Any) -> int | None:
        with self._lock:
            entry = self._entries.get(identity)
            return None if entry is None else entry.nbytes

    def clear(self) -> None:
        """Drop every parked component and unpin all host memory."""
        with self._lock:
            for identity in list(self._entries):
                self._discard_entry(identity)
            while self._mirrors:
                self._free.append(self._mirrors.popitem()[1].arena)
            while self._free:
                self._free.pop().close()

    @torch.no_grad()
    def _park_mirrored(
        self, mirror: _Mirror, payload: Any, modules: tuple[torch.nn.Module, ...],
        tensors: list[torch.Tensor], nbytes: int,
    ) -> _Parked | None:
        """Park onto the kept host copy, or None when it no longer matches."""
        if nbytes != mirror.nbytes:
            return None
        for tensor in tensors:
            view = mirror.views.get(id(tensor))
            if (
                view is None or view.tensor() is not tensor or tensor.data_ptr() != view.pointer
                or tensor.shape != view.host.shape or tensor.stride() != view.host.stride()
                or tensor.dtype != view.host.dtype
            ):
                return None
        slots = _cuda_slots(modules)
        moved: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        def move(tensor: torch.Tensor) -> torch.Tensor:
            if id(tensor) in moved:
                return moved[id(tensor)][1]
            if tensor.device.type != "cuda" or tensor.numel() == 0:
                return tensor
            view = mirror.views[id(tensor)]
            unchanged = mirror.immutable and view.parameter and (
                tensor.is_inference() or tensor._version == view.version
            )
            if not unchanged:
                with torch.inference_mode(view.host.is_inference()):
                    view.host.copy_(tensor, non_blocking=True)
            moved[id(tensor)] = (tensor, view.host, tensor)
            return view.host

        for module in modules:
            module._apply(move)
        torch.cuda.synchronize()
        return _Parked(_remap(payload, moved), modules, mirror.arena, nbytes, slots)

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
            if self.pinned_bytes() + size <= self.allowed_bytes():
                return _Arena(size)
            if not (self._free or self._mirrors or self._entries):
                raise RuntimeError("host tier budget exhausted")
            self._give_up_one()

    def parked_bytes(self) -> int:
        with self._lock:
            return sum(entry.nbytes for entry in self._entries.values())

    def pinned_bytes(self) -> int:
        with self._lock:
            return (
                sum(entry.arena.nbytes for entry in self._entries.values())
                + sum(mirror.arena.nbytes for mirror in self._mirrors.values())
                + sum(arena.nbytes for arena in self._free)
            )

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "budget_bytes": self.budget_bytes,
                "parked_bytes": self.parked_bytes(),
                "pinned_bytes": self.pinned_bytes(),
                "allowed_bytes": self.allowed_bytes(),
                "entries": len(self._entries),
                "kept_copies": len(self._mirrors),
                **self._counters,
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
    Returns ``id(original) -> (original, moved, source)`` for every moved
    tensor, ``source`` being the data it was moved from.
    """
    moved: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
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
        moved[id(tensor)] = (tensor, result, tensor.data)
        return result

    for module in modules:
        module._apply(move)
    torch.cuda.synchronize()
    return moved


def _mirror_views(moved: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> dict[int, _MirrorView]:
    """What a restore moved, keyed as the next park will see it: parameters
    keep their object (only ``.data`` changes); buffers are the new tensors."""
    views = {}
    for original, result, source in moved.values():
        parameter = isinstance(original, torch.nn.Parameter)
        tensor = original if parameter else result
        views[id(tensor)] = _MirrorView(
            weakref.ref(tensor), source, tensor.data_ptr(),
            None if tensor.is_inference() else tensor._version, parameter,
        )
    return views


def _remap(value: Any, moved: dict[int, tuple[torch.Tensor, ...]]) -> Any:
    """``value`` with tensors that moved alongside the modules replaced."""
    if isinstance(value, torch.Tensor):
        return moved[id(value)][1] if id(value) in moved else value
    if isinstance(value, dict):
        return {key: _remap(item, moved) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_remap(item, moved) for item in value)
    return value


RESIDENCY = ResidencyManager()
#: Parking pauses while training or evaluation holds the GPU exclusively.
HOST_TIER = HostTier(blocked=lambda: RESIDENCY.lease() is not None)
