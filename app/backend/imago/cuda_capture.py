"""CUDA operations that must not overlap a CUDA graph capture on another thread.

A capture records a stream's work instead of running it. Another thread that
frees cached memory meanwhile corrupts the context (an illegal memory
access), and a device-wide synchronization fails; allocations and copies are
safe. Every such operation in the process goes through this module, so it
waits for a capture in progress and a capture waits for it.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch

_EXCLUSIVE = threading.RLock()


def empty_cache() -> None:
    """Release cached GPU memory once no graph is being captured."""
    with _EXCLUSIVE:
        torch.cuda.empty_cache()


def synchronize() -> None:
    """Wait for the device once no graph is being captured."""
    with _EXCLUSIVE:
        torch.cuda.synchronize()


@contextmanager
def capturing(graph: torch.cuda.CUDAGraph, **options: Any) -> Iterator[None]:
    """Capture ``graph`` while no other thread frees memory or synchronizes."""
    with _EXCLUSIVE, torch.cuda.graph(graph, **options):
        yield
