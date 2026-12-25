"""A bounded least-recently-used mapping shared by every runtime cache."""

from __future__ import annotations

import dataclasses
import sys
import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterator
from typing import TYPE_CHECKING, Generic, TypeVar

if TYPE_CHECKING:
    from torch import Tensor

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")

_MISSING = object()


def tensor_version(tensor: Tensor) -> int | None:
    """``tensor``'s in-place modification counter, to tell a cached tensor
    changed under its key; ``None`` for tensors without one."""
    try:
        return tensor._version
    except RuntimeError:
        return None


def _nbytes(value: object) -> int:
    """The tensor bytes ``value`` holds, in containers and dataclasses too."""
    # A cache of non-tensor values (the gallery's) must not import torch;
    # if torch was never imported, no value can be a tensor.
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, torch.Tensor):
        return value.nbytes
    if isinstance(value, (tuple, list)):
        return sum(_nbytes(item) for item in value)
    if isinstance(value, dict):
        return sum(_nbytes(item) for item in value.values())
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return sum(_nbytes(getattr(value, field.name)) for field in dataclasses.fields(value))
    return 0


class LruCache(Generic[K, V]):
    """Keeps the ``max_entries`` most recently used values and, when
    ``max_bytes`` is set, no more tensor bytes than that; a value larger than
    the byte bound is returned but not kept. Thread-safe."""

    def __init__(
        self, max_entries: int, *, max_bytes: int | None = None,
        size_of: Callable[[V], int] = _nbytes,
    ):
        if max_entries < 1:
            raise ValueError("an LRU cache holds at least one entry")
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.size_of = size_of
        self._items: OrderedDict[K, V] = OrderedDict()
        self._sizes: dict[K, int] = {}
        self._bytes = 0
        self._lock = threading.RLock()

    def get(self, key: K, default: V | None = None) -> V | None:
        with self._lock:
            value = self._items.get(key, _MISSING)
            if value is _MISSING:
                return default
            self._items.move_to_end(key)
            return value  # type: ignore[return-value]

    def put(self, key: K, value: V) -> V:
        size = self.size_of(value) if self.max_bytes is not None else 0
        with self._lock:
            self._discard(key)
            if self.max_bytes is not None and size > self.max_bytes:
                # Kept, it would evict everything else and still not fit.
                return value
            self._items[key] = value
            self._sizes[key] = size
            self._bytes += size
            while len(self._items) > self.max_entries or (
                self.max_bytes is not None and self._bytes > self.max_bytes
            ):
                self._discard(next(iter(self._items)))
            return value

    def _discard(self, key: K) -> V | None:
        value = self._items.pop(key, None)
        self._bytes -= self._sizes.pop(key, 0)
        return value

    def get_or_compute(self, key: K, compute: Callable[[], V]) -> V:
        """The cached value, else ``compute()`` remembered under ``key``. The
        computation runs outside the lock, so slow encoders do not serialize."""
        value = self.get(key, _MISSING)  # type: ignore[arg-type]
        if value is not _MISSING:
            return value  # type: ignore[return-value]
        return self.put(key, compute())

    def pop(self, key: K, default: V | None = None) -> V | None:
        with self._lock:
            if key not in self._items:
                return default
            return self._discard(key)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._sizes.clear()
            self._bytes = 0

    def update_from(self, other: LruCache[K, V]) -> None:
        """Take ``other``'s entries, oldest first, within this cache's bounds."""
        for key, value in other.items():
            self.put(key, value)

    def items(self) -> list[tuple[K, V]]:
        """Every entry, oldest first, without marking any as used."""
        with self._lock:
            return list(self._items.items())

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._items

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def __iter__(self) -> Iterator[K]:
        with self._lock:
            return iter(list(self._items))
