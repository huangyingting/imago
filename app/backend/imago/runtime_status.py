"""The service's runtime status: what the worker is doing, the source and
idle lanes, and the events that report it."""

from __future__ import annotations

import logging
import secrets
import threading
import time
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from .workflow import OutputWriter

logger = logging.getLogger(__name__)


class RuntimeStatus:
    """Thread-safe snapshot of the source/theme worker's current activity."""

    def __init__(self, mode: str):
        self._lock = threading.Lock()
        self._instance_id = secrets.token_hex(12)
        self._started_at = time.time()
        self._mode = mode
        self._ready = False
        self._state = "starting"
        self._stage: str | None = None
        self._current: dict[str, Any] | None = None
        self._queue: dict[str, Any] | None = None
        self._idle_queue: dict[str, Any] | None = None
        self._invalid_source_files: list[dict[str, str]] = []
        self._last_error: str | None = None
        self._readiness_error: str | None = None
        self._last_outputs: list[str] = []
        self._observer: Callable[[str, dict[str, Any]], None] | None = None
        self._token = 0
        self.output_writer: OutputWriter | None = None
        self._source_paused = False
        self._cancel_job: str | None = None
        self._finalizing_job: str | None = None
        self._eta: float | None = None
        self._eta_started = 0.0

    def set_observer(
        self,
        observer: Callable[[str, dict[str, Any]], None] | None,
    ) -> None:
        """Watch runtime transitions so the API can push them to clients."""

        with self._lock:
            self._observer = observer

    def _notify(self, reason: str, extra: dict[str, Any] | None = None) -> None:
        with self._lock:
            observer = self._observer
        if observer is None:
            return
        payload = self.snapshot()
        payload["reason"] = reason
        if extra:
            payload.update(extra)
        try:
            observer(reason, payload)
        except Exception:
            logger.exception("runtime status observer failed")

    def ready(self) -> None:
        with self._lock:
            self._ready = True
            self._state = "idle"
            if self._readiness_error is not None:
                self._last_error = None
            self._readiness_error = None
        self._notify("ready")

    def readiness_failed(self, error: BaseException) -> None:
        with self._lock:
            self._ready = False
            self._state = "degraded"
            self._readiness_error = str(error)
            self._last_error = self._readiness_error
        self._notify("readiness_failed")

    def begin(self, current: dict[str, Any], stage: str = "preparing") -> None:
        with self._lock:
            self._token += 1
            self._state = "running"
            self._stage = stage
            self._eta = None
            self._cancel_job = None
            self._finalizing_job = None
            self._current = dict(current)
            self._last_error = None
        self._notify("started")

    @property
    def source_paused(self) -> bool:
        with self._lock:
            return self._source_paused

    def pause_source(self, paused: bool) -> None:
        with self._lock:
            self._source_paused = paused
        self._notify("source_paused")

    def request_cancel(self, job_id: str) -> bool:
        with self._lock:
            if (
                not self._current
                or self._current.get("job_id") != job_id
                or self._current.get("source") not in {"submitted", "idle"}
                or self._finalizing_job == job_id
            ):
                return False
            self._cancel_job = job_id
        self._notify("cancelling")
        return True

    def begin_finalizing(self, job_id: str) -> bool:
        """Atomically enter the non-cancellable saving phase if no cancel arrived."""
        with self._lock:
            if self._cancel_job == job_id:
                return False
            if self._current and self._current.get("job_id") == job_id:
                self._finalizing_job = job_id
            return True

    def cancel_requested(self, job_id: str) -> bool:
        with self._lock:
            return self._cancel_job == job_id

    def clear_cancel(self, job_id: str) -> None:
        with self._lock:
            if self._cancel_job == job_id:
                self._cancel_job = None

    def cancelled(self) -> None:
        with self._lock:
            self._cancel_job = None
            self._finalizing_job = None
            self._state = "idle"
            self._stage = None
            self._current = None
            self._eta = None
        self._notify("cancelled")

    def set_eta(self, seconds: float | None) -> None:
        with self._lock:
            self._eta = seconds
            self._eta_started = time.monotonic()

    def current_token(self) -> int:
        with self._lock:
            return self._token

    def finish_output(self, paths: list[str], token: int) -> None:
        with self._lock:
            current = token == self._token
            if current:
                self._state = "idle"
                self._stage = None
                self._current = None
            self._last_outputs = list(paths)
        self._notify("completed" if current else "outputs", {"outputs": list(paths)})

    def fail_output(self, error: BaseException, token: int) -> None:
        # The check and the state change share one critical section, so a
        # job that begins in between is never wiped.
        with self._lock:
            if token != self._token:
                return
            self._job_failed_locked(error)
        self._notify("job_failed")

    def set_prompt(self, prompt: str) -> None:
        with self._lock:
            if self._current is not None:
                self._current["prompt"] = prompt[:500]
        self._notify("prompt")

    def progress(self, stage: str) -> None:
        with self._lock:
            self._stage = stage[:500]
        self._notify("progress")

    def complete(self, paths: list[str]) -> None:
        with self._lock:
            self._cancel_job = None
            self._finalizing_job = None
            self._state = "idle"
            self._stage = None
            self._current = None
            self._last_outputs = list(paths)
        self._notify("completed", {"outputs": list(paths)})

    def fail(self, error: BaseException) -> None:
        with self._lock:
            self._ready = False
            self._state = "degraded"
            self._stage = None
            self._last_error = str(error)
        self._notify("failed")

    def job_failed(self, error: BaseException) -> None:
        with self._lock:
            self._job_failed_locked(error)
        self._notify("job_failed")

    def _job_failed_locked(self, error: BaseException) -> None:
        self._ready = True
        self._state = "idle"
        self._stage = None
        self._current = None
        self._last_error = str(error)

    def set_invalid_source_files(self, files: dict[str, str]) -> None:
        """The prompt files the source queue skips, by path, with the reason."""
        with self._lock:
            self._invalid_source_files = [
                {"path": path, "error": error} for path, error in sorted(files.items())
            ]
        self._notify("queue")

    def set_queue(self, **values: Any) -> None:
        with self._lock:
            self._queue = dict(values)
        self._notify("queue")

    def set_idle_queue(self, **values: Any) -> None:
        with self._lock:
            self._idle_queue = dict(values)
        self._notify("idle_queue")

    def decrement_pending(self) -> None:
        with self._lock:
            if self._queue is None:
                return
            pending = self._queue.get("pending")
            completed = self._queue.get("completed")
            if isinstance(pending, int) and pending > 0:
                self._queue["pending"] = pending - 1
            if isinstance(completed, int):
                self._queue["completed"] = completed + 1
        self._notify("queue")

    def stopping(self) -> None:
        with self._lock:
            self._ready = False
            self._state = "stopping"
        self._notify("stopping")

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "instance_id": self._instance_id,
                "mode": self._mode,
                "state": self._state,
                "ready": self._ready,
                "uptime_seconds": max(0, round(time.time() - self._started_at, 3)),
                "stage": self._stage,
                "source_paused": self._source_paused,
                "cancel_job_id": self._cancel_job,
                "eta_seconds": max(0, round(self._eta - (time.monotonic() - self._eta_started))) if self._state == "running" and self._eta is not None else None,
                "current": dict(self._current) if self._current is not None else None,
                "queue": dict(self._queue) if self._queue is not None else None,
                # Prompt files the source queue skips until they are fixed.
                "invalid_source_files": [dict(item) for item in self._invalid_source_files],
                "idle_queue": (
                    dict(self._idle_queue)
                    if self._idle_queue is not None
                    else None
                ),
                "last_error": self._last_error,
                "readiness_error": self._readiness_error,
                "last_outputs": list(self._last_outputs),
            }
