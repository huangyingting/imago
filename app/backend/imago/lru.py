"""A bounded least-recently-used mapping shared by every runtime cache."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterator
from typing import Generic, TypeVar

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
    if isinstance(value, Tensor):
        return value.nbytes
    if isinstance(value, (tuple, list)):
        return sum(_nbytes(item) for item in value)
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
        self._lock = threading.RLock()

    def get(self, key: K, default: V | None = None) -> V | None:
        with self._lock:
            value = self._items.get(key, _MISSING)
            if value is _MISSING:
                return default
            self._items.move_to_end(key)
            return value  # type: ignore[return-value]

    def put(self, key: K, value: V) -> V:
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)
            if self.max_bytes is not None:
                size = sum(self.size_of(item) for item in self._items.values())
                while self._items and size > self.max_bytes:
                    _, removed = self._items.popitem(last=False)
                    size -= self.size_of(removed)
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
            return self._items.pop(key, default)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def update_from(self, other: LruCache[K, V]) -> None:
        """Take ``other``'s entries, oldest first, within this cache's bounds."""
        with other._lock:
            items = list(other._items.items())
        for key, value in items:
            self.put(key, value)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._items

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def __iter__(self) -> Iterator[K]:
        with self._lock:
            return iter(list(self._items))
