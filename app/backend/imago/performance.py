"""Bounded process telemetry and non-double-counted workflow timings."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from contextlib import contextmanager
from typing import Any

import torch

from .lru import LruCache


#: The stages a job's timing summary shows, with the names the Studio gives
#: them; the sampling and decode inside a stage and the CUDA and exclusive
#: counters stay out of it.
STAGE_LABELS = {
    "load_base": "Load",
    "magic_prompt": "Magic Prompt",
    "style_reference_source_encode": "Style reference",
    "edit_source_encode": "Edit sources",
    "text_encode": "Prompt",
    "base_sample": "Base",
    "visual_relay": "Visual relay",
    "structure_control": "Structure control",
    "tiled_redraw": "Refine",
    "color_match": "ColorMatch",
    "tonal_balance": "Tonal balance",
    "model_upscale": "Upscale",
    "seedvr2": "SeedVR2",
    "blend": "Blend",
    "restoration": "Restore",
    "dlss5": "DLSS 5",
    "final_cleanup": "Cleanup",
    "save": "Save",
}


class StageTimings(dict[str, float]):
    """Keep inclusive stage timings and expose exclusive parent timings."""

    def __init__(self):
        super().__init__()
        self._stack: list[str] = []
        self._children: dict[str, float] = {}
        self._cuda_children: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str):
        self._stack.append(name)
        try:
            yield
        finally:
            self._stack.pop()

    def add(self, name: str, elapsed: float, *, cuda: bool = False) -> None:
        if cuda:
            name = f"{name}_cuda"
        self[name] = self.get(name, 0.0) + elapsed
        children_by_parent = self._cuda_children if cuda else self._children
        if len(self._stack) > 1:
            parent = self._stack[-2] + ("_cuda" if cuda else "")
            children_by_parent[parent] = children_by_parent.get(parent, 0.0) + elapsed
        for parent, children in children_by_parent.items():
            self[f"{parent}_exclusive"] = max(0.0, self.get(parent, 0.0) - children)


def add_timing(timings: dict[str, float], name: str, elapsed: float, *, cuda: bool = False) -> None:
    if isinstance(timings, StageTimings):
        timings.add(name, elapsed, cuda=cuda)
    elif not cuda:
        timings[name] = timings.get(name, 0.0) + elapsed


def elapsed_total(timings: dict[str, float]) -> float:
    """Sum leaf stages and exclusive parents without counting children twice."""
    return sum(
        value for name, value in timings.items()
        if f"{name}_exclusive" not in timings
        and not name.endswith(("_cuda", "_cuda_exclusive"))
    )


class CudaSpan:
    """Synchronize the requested device at each measured boundary."""

    def __init__(self, device: torch.device):
        self.start = self.end = self.stream = None
        if device.type == "cuda" and torch.cuda.is_available():
            with torch.cuda.device(device):
                self.stream = torch.cuda.current_stream()
                self.start = torch.cuda.Event(enable_timing=True)
                self.end = torch.cuda.Event(enable_timing=True)
                self.start.record(self.stream)

    def finish(self) -> float | None:
        if self.start is None or self.end is None:
            return None
        self.end.record(self.stream)
        self.end.synchronize()
        return self.start.elapsed_time(self.end) / 1000


class PerformanceRecorder:
    """Keep bounded, process-local samples without retaining prompts or paths."""

    def __init__(self, max_samples: int = 128, max_recent: int = 32):
        self.max_samples = max_samples
        self.max_recent = max_recent
        self._lock = threading.Lock()
        # Bounded by use: the group recorded longest ago goes, never the
        # busiest one.
        self._groups: LruCache[tuple, tuple[dict[str, Any], deque[float]]] = LruCache(128)
        self._recent: deque[dict[str, Any]] = deque(maxlen=max_recent)

    def record(self, kind: str, name: str, duration: float, **fields: Any) -> None:
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("performance duration must be finite and non-negative")
        tags = {key: value for key, value in fields.items() if value is not None}
        key = (kind, name, *sorted(tags.items()))
        with self._lock:
            group = self._groups.get(key)
            if group is None:
                group = self._groups.put(key, (tags, deque(maxlen=self.max_samples)))
            group[1].append(duration)
            self._recent.append({"kind": kind, "name": name, "seconds": duration, **tags})

    @contextmanager
    def measure(self, kind: str, name: str, **fields: Any):
        started = time.perf_counter()
        outcome = "succeeded"
        try:
            yield
        except BaseException:
            outcome = "failed"
            raise
        finally:
            self.record(kind, name, time.perf_counter() - started, outcome=outcome, **fields)

    def estimate(self, model: str, width: int, height: int, batch: int = 1, *, draft: bool = False, finishing_only: bool = False) -> float | None:
        with self._lock:
            samples = {}
            for (kind, name, *_), (tags, values) in self._groups.items():
                # A failed or cancelled stage says nothing about how long a
                # finished one takes.
                if tags.get("outcome", "succeeded") != "succeeded":
                    continue
                if kind == "stage" and tags.get("clock") == "wall" and tags.get("model") == model and tags.get("width") == width and tags.get("height") == height and tags.get("batch") == batch and values:
                    ordered = sorted(values)
                    samples[name] = ordered[(len(ordered)-1)//2]
        if draft:
            samples = {name:value for name,value in samples.items() if name in {"text_encode","sampling","decode","base_sample","save"}}
        if finishing_only:
            samples = {name:value for name,value in samples.items() if name not in {"text_encode","sampling","decode","base_sample"}}
        if not finishing_only and "base_sample" not in samples and "sampling" not in samples:
            return None
        if "sampling" in samples and "decode" in samples:
            samples.pop("base_sample", None)
        return sum(samples.values()) if samples else None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            groups = []
            for (kind, name, *_), (tags, samples) in self._groups.items():
                values = sorted(samples)
                groups.append({
                    "kind": kind, "name": name, **tags, "count": len(values),
                    "p50_seconds": values[(len(values) - 1) // 2],
                    "p95_seconds": values[math.ceil(len(values) * .95) - 1],
                    "max_seconds": values[-1],
                })
            return {"groups": groups, "recent": list(self._recent)}


PERFORMANCE = PerformanceRecorder()
