"""Durable FIFO queue for prompts submitted to the local service."""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .state import resolve_sqlite_state

logger = logging.getLogger(__name__)

SUBMITTED_JOB_QUEUE_DATABASE_NAME = (
    ".krea2pipe-submitted-job-queue.sqlite3"
)
_LEGACY_SUBMITTED_JOB_QUEUE_DATABASE_NAMES = ("submitted-jobs.sqlite3",)
JOB_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
MAX_PROMPT_CHARS = 32_768
MAX_ERROR_CHARS = 4_000


class InvalidJobRequest(ValueError):
    """Raised when a submitted job request is invalid."""


class JobNotFoundError(LookupError):
    """Raised when a submitted job ID does not exist."""


class SubmittedJobSchemaError(RuntimeError):
    """Raised when durable submitted-job state has an unsupported schema."""


@dataclass(frozen=True)
class SubmittedJob:
    """Immutable snapshot of one submitted prompt and its execution state."""

    job_id: str
    sequence: int
    prompt: str
    state: str
    attempts: int
    created_at: int
    started_at: int | None
    finished_at: int | None
    result_paths: tuple[str, ...]
    error: str | None

    @staticmethod
    def _timestamp(value: int | None) -> str | None:
        if value is None:
            return None
        return datetime.fromtimestamp(
            value / 1_000,
            tz=timezone.utc,
        ).isoformat()

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.job_id,
            "state": self.state,
            "request": {"prompt": self.prompt},
            "attempts": self.attempts,
            "created_at": self._timestamp(self.created_at),
            "started_at": self._timestamp(self.started_at),
            "finished_at": self._timestamp(self.finished_at),
            "result": (
                {"paths": list(self.result_paths)}
                if self.state == "succeeded"
                else None
            ),
            "error": self.error,
            "url": f"/v1/jobs/{self.job_id}",
        }


class SubmittedJobQueue:
    """Thread-safe persistent queue shared by HTTP request and worker threads."""

    _SCHEMA_VERSION = 1
    _STATES = {"queued", "running", "succeeded", "failed"}

    def __init__(self, state_dir: str | os.PathLike):
        state = Path(state_dir).expanduser()
        state.mkdir(parents=True, exist_ok=True)
        self.path = resolve_sqlite_state(
            state,
            SUBMITTED_JOB_QUEUE_DATABASE_NAME,
            _LEGACY_SUBMITTED_JOB_QUEUE_DATABASE_NAMES,
        )
        self._lock = threading.RLock()
        self._available = threading.Event()
        self._wake_callback: Callable[[], None] | None = None
        self._db = sqlite3.connect(
            self.path,
            timeout=30,
            check_same_thread=False,
        )
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.execute("PRAGMA busy_timeout=30000")
        try:
            self._initialize()
            self._sync_available_locked()
        except BaseException:
            self._db.close()
            raise

    def __enter__(self) -> SubmittedJobQueue:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._wake_callback = None
            self._db.close()

    @staticmethod
    def _now() -> int:
        return time.time_ns() // 1_000_000

    @staticmethod
    def _normalize_prompt(prompt: object) -> str:
        if not isinstance(prompt, str):
            raise InvalidJobRequest("prompt must be a string")
        normalized = prompt.strip()
        if not normalized:
            raise InvalidJobRequest("prompt must not be empty")
        try:
            normalized.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise InvalidJobRequest(
                "prompt must contain valid Unicode"
            ) from exc
        if len(normalized) > MAX_PROMPT_CHARS:
            raise InvalidJobRequest(
                f"prompt must be at most {MAX_PROMPT_CHARS} characters"
            )
        return normalized

    def _initialize(self) -> None:
        version = int(self._db.execute("PRAGMA user_version").fetchone()[0])
        tables = {
            row["name"]
            for row in self._db.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        if version == 0 and "submitted_jobs" in tables:
            raise SubmittedJobSchemaError(
                f"unversioned submitted-job schema in {self.path}"
            )
        if version not in {0, self._SCHEMA_VERSION}:
            raise SubmittedJobSchemaError(
                f"unsupported submitted-job schema {version} in {self.path}; "
                f"expected {self._SCHEMA_VERSION}"
            )
        self._db.execute("BEGIN")
        try:
            self._db.execute(
                """
                CREATE TABLE IF NOT EXISTS submitted_jobs (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL UNIQUE,
                    request_json TEXT NOT NULL,
                    state TEXT NOT NULL CHECK (
                        state IN ('queued', 'running', 'succeeded', 'failed')
                    ),
                    attempts INTEGER NOT NULL DEFAULT 0,
                    created_at INTEGER NOT NULL,
                    started_at INTEGER,
                    finished_at INTEGER,
                    result_json TEXT,
                    error TEXT
                )
                """
            )
            self._db.execute(
                """
                CREATE INDEX IF NOT EXISTS submitted_jobs_pending
                ON submitted_jobs (state, sequence)
                """
            )
            self._db.execute(f"PRAGMA user_version={self._SCHEMA_VERSION}")
            self._db.commit()
        except BaseException:
            self._db.rollback()
            raise

    def _sync_available_locked(self) -> bool:
        queued = (
            self._db.execute(
                "SELECT 1 FROM submitted_jobs WHERE state = 'queued' LIMIT 1"
            ).fetchone()
            is not None
        )
        if queued:
            self._available.set()
        else:
            self._available.clear()
        return queued

    def _notify_worker(self) -> None:
        with self._lock:
            callback = self._wake_callback
        if callback is None:
            return
        try:
            callback()
        except Exception:
            logger.exception("submitted-job worker wake callback failed")

    def set_wake_callback(
        self,
        callback: Callable[[], None] | None,
    ) -> None:
        with self._lock:
            self._wake_callback = callback
            should_wake = callback is not None and self._sync_available_locked()
        if should_wake:
            self._notify_worker()

    def wait(self, timeout: float | None = None) -> bool:
        """Wait until at least one queued job may be available."""
        return self._available.wait(timeout)

    def has_queued(self) -> bool:
        """Return whether a queued job is currently known to be available."""
        return self._available.is_set()

    def submit(self, prompt: object) -> SubmittedJob:
        normalized = self._normalize_prompt(prompt)
        request_json = json.dumps(
            {"prompt": normalized},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        job_id = uuid.uuid4().hex
        created_at = self._now()
        with self._lock, self._db:
            cursor = self._db.execute(
                """
                INSERT INTO submitted_jobs(
                    job_id, request_json, state, created_at
                ) VALUES (?, ?, 'queued', ?)
                """,
                (job_id, request_json, created_at),
            )
            sequence = int(cursor.lastrowid)
            self._available.set()
        job = SubmittedJob(
            job_id=job_id,
            sequence=sequence,
            prompt=normalized,
            state="queued",
            attempts=0,
            created_at=created_at,
            started_at=None,
            finished_at=None,
            result_paths=(),
            error=None,
        )
        self._notify_worker()
        return job

    def get(self, job_id: str) -> SubmittedJob:
        if not isinstance(job_id, str) or not JOB_ID_PATTERN.fullmatch(job_id):
            raise JobNotFoundError("submitted job not found")
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM submitted_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if row is None:
            raise JobNotFoundError("submitted job not found")
        return self._record(row)

    def claim_next(self) -> SubmittedJob | None:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                row = self._db.execute(
                    """
                    SELECT * FROM submitted_jobs
                    WHERE state = 'queued'
                    ORDER BY sequence
                    LIMIT 1
                    """
                ).fetchone()
                if row is None:
                    self._available.clear()
                    self._db.commit()
                    return None
                started_at = self._now()
                self._db.execute(
                    """
                    UPDATE submitted_jobs
                    SET state = 'running',
                        attempts = attempts + 1,
                        started_at = ?,
                        finished_at = NULL,
                        result_json = NULL,
                        error = NULL
                    WHERE sequence = ? AND state = 'queued'
                    """,
                    (started_at, row["sequence"]),
                )
                self._sync_available_locked()
                self._db.commit()
            except BaseException:
                self._db.rollback()
                raise
        return self.get(row["job_id"])

    def complete(
        self,
        job_id: str,
        result_paths: Sequence[str | os.PathLike],
    ) -> SubmittedJob:
        paths = [os.fspath(path) for path in result_paths]
        if not paths:
            raise ValueError("a successful submitted job requires an output path")
        return self._finish(
            job_id,
            state="succeeded",
            result_json=json.dumps(
                {"paths": paths},
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            error=None,
        )

    def fail(self, job_id: str, error: BaseException | str) -> SubmittedJob:
        message = str(error).strip() or type(error).__name__
        return self._finish(
            job_id,
            state="failed",
            result_json=None,
            error=message[:MAX_ERROR_CHARS],
        )

    def _finish(
        self,
        job_id: str,
        *,
        state: str,
        result_json: str | None,
        error: str | None,
    ) -> SubmittedJob:
        if state not in {"succeeded", "failed"}:
            raise ValueError(f"invalid finished state: {state}")
        with self._lock, self._db:
            cursor = self._db.execute(
                """
                UPDATE submitted_jobs
                SET state = ?,
                    finished_at = ?,
                    result_json = ?,
                    error = ?
                WHERE job_id = ? AND state = 'running'
                """,
                (state, self._now(), result_json, error, job_id),
            )
            if cursor.rowcount != 1:
                raise RuntimeError(
                    f"submitted job {job_id} is not running"
                )
        return self.get(job_id)

    def recover_running(self) -> int:
        """Requeue work interrupted before its terminal state was recorded."""
        with self._lock, self._db:
            cursor = self._db.execute(
                """
                UPDATE submitted_jobs
                SET state = 'queued',
                    started_at = NULL,
                    finished_at = NULL,
                    result_json = NULL,
                    error = NULL
                WHERE state = 'running'
                """
            )
            queued = self._sync_available_locked()
            recovered = max(cursor.rowcount, 0)
        if queued:
            self._notify_worker()
        return recovered

    def counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._db.execute(
                """
                SELECT state, COUNT(*) AS count
                FROM submitted_jobs
                GROUP BY state
                """
            ).fetchall()
        counts = {state: 0 for state in self._STATES}
        counts.update({row["state"]: int(row["count"]) for row in rows})
        return counts

    @staticmethod
    def _record(row: sqlite3.Row) -> SubmittedJob:
        request = json.loads(row["request_json"])
        result = (
            json.loads(row["result_json"])
            if row["result_json"] is not None
            else None
        )
        return SubmittedJob(
            job_id=row["job_id"],
            sequence=int(row["sequence"]),
            prompt=request["prompt"],
            state=row["state"],
            attempts=int(row["attempts"]),
            created_at=int(row["created_at"]),
            started_at=(
                int(row["started_at"])
                if row["started_at"] is not None
                else None
            ),
            finished_at=(
                int(row["finished_at"])
                if row["finished_at"] is not None
                else None
            ),
            result_paths=(
                tuple(result["paths"])
                if result is not None
                else ()
            ),
            error=row["error"],
        )
