"""Runs stored as versioned JSON records beside the submitted jobs.

Comparison runs and workflow runs share the job database so a run and its
jobs commit in one transaction; :class:`RunStore` is the table both keep.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, ClassVar

from .jobs import SUBMITTED_JOB_QUEUE_DATABASE_NAME
from .limits import ID_PATTERN

RUN_ID_PATTERN = re.compile(ID_PATTERN)


class RunStore:
    """One table of JSON runs keyed by a 32-hex-digit run ID, newest first.

    A subclass names its ``table``, the ``schema`` version its records carry,
    the ``label`` its messages use, the exceptions it raises and the most runs
    one listing returns.
    """

    table: ClassVar[str]
    schema: ClassVar[int]
    label: ClassVar[str]
    not_found: ClassVar[type[Exception]]
    invalid: ClassVar[type[Exception]]
    max_listed: ClassVar[int]
    #: How many runs the store keeps; older runs without active jobs go.
    retained: ClassVar[int]

    def __init__(
        self,
        state_dir: str | os.PathLike,
        *,
        database_path: str | os.PathLike | None = None,
    ):
        state = Path(state_dir).expanduser().resolve()
        state.mkdir(parents=True, exist_ok=True)
        self.path = (
            Path(database_path).expanduser().resolve()
            if database_path is not None
            else state / SUBMITTED_JOB_QUEUE_DATABASE_NAME
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as connection:
            connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.table} (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    run_json TEXT NOT NULL
                )
                """
            )
            self._create_tables(connection)

    def _create_tables(self, connection: sqlite3.Connection) -> None:
        """Create the subclass's own tables beside the runs."""

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        return connection

    def _decode(self, raw: str) -> dict[str, Any]:
        try:
            run = json.loads(raw)
        except (TypeError, ValueError) as exc:
            raise OSError(f"invalid {self.label} record") from exc
        if (
            not isinstance(run, dict)
            or run.get("schema") != self.schema
            or not isinstance(run.get("id"), str)
        ):
            raise OSError(f"unsupported {self.label} record schema")
        return run

    @staticmethod
    def _encode(run: dict[str, Any]) -> str:
        return json.dumps(run, allow_nan=False, ensure_ascii=False, separators=(",", ":"))

    def _check_shared_database(self, connection: sqlite3.Connection) -> None:
        """A caller's connection must be the job database, so the run and
        its jobs commit together."""
        database = connection.execute("PRAGMA database_list").fetchone()[2]
        if Path(database).resolve() != self.path:
            raise ValueError(f"a {self.label} and its submitted jobs must share a database")

    def _insert(self, run: dict[str, Any], connection: sqlite3.Connection | None) -> None:
        if (
            not isinstance(run, dict)
            or run.get("schema") != self.schema
            or not isinstance(run.get("id"), str)
            or not RUN_ID_PATTERN.fullmatch(run["id"])
            or not isinstance(run.get("created_at"), str)
        ):
            raise self.invalid(f"invalid {self.label} plan")
        sql = f"INSERT INTO {self.table}(run_id, created_at, run_json) VALUES (?, ?, ?)"
        params = (run["id"], run["created_at"], self._encode(run))
        try:
            if connection is not None:
                self._check_shared_database(connection)
                connection.execute(sql, params)
                return
            with self._lock, self._connect() as owned:
                owned.execute(sql, params)
        except sqlite3.IntegrityError as exc:
            raise self.invalid(f"{self.label} already exists") from exc

    def _read_for_update(self, connection: sqlite3.Connection, run_id: str) -> dict[str, Any]:
        """``run_id``'s run, read inside a write transaction opened on
        ``connection`` so the caller's change applies to exactly that run."""
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            f"SELECT run_json FROM {self.table} WHERE run_id = ?", (run_id,),
        ).fetchone()
        if row is None:
            raise self.not_found(f"{self.label} not found: {run_id}")
        return self._decode(row["run_json"])

    def get(self, run_id: str) -> dict[str, Any]:
        if not isinstance(run_id, str) or not RUN_ID_PATTERN.fullmatch(run_id):
            raise self.not_found(f"{self.label} not found")
        with self._lock, self._connect() as connection:
            row = connection.execute(
                f"SELECT run_json FROM {self.table} WHERE run_id = ?", (run_id,),
            ).fetchone()
        if row is None:
            raise self.not_found(f"{self.label} not found: {run_id}")
        return self._decode(row["run_json"])

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= self.max_listed:
            raise self.invalid(f"limit must be between 1 and {self.max_listed}")
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                f"SELECT run_json FROM {self.table} ORDER BY sequence DESC LIMIT ?", (limit,),
            ).fetchall()
        return [self._decode(row["run_json"]) for row in rows]

    @staticmethod
    def job_ids(run: dict[str, Any]) -> set[str]:
        """The submitted jobs ``run`` queued."""
        raise NotImplementedError

    def retention_candidates(self, active_job_ids: set[str], *, limit: int | None = None) -> list[str]:
        """The oldest runs beyond the retained count (``limit``, by default
        :attr:`retained`) whose jobs have all left the queue."""
        limit = self.retained if limit is None else limit
        if limit < 1:
            raise ValueError(f"{self.label} retention limit must be positive")
        records = self._records_newest_first()
        excess = max(0, len(records) - limit)
        candidates: list[str] = []
        for record in reversed(records):
            if len(candidates) >= excess:
                break
            run = self._decode(record)
            if not self.job_ids(run) & active_job_ids:
                candidates.append(run["id"])
        return candidates

    def _records_newest_first(self) -> list[str]:
        """Every run's undecoded record, so a caller decodes only those it reads."""
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                f"SELECT run_json FROM {self.table} ORDER BY sequence DESC",
            ).fetchall()
        return [row["run_json"] for row in rows]
