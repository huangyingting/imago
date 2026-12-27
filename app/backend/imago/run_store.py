"""Runs stored as versioned JSON records beside the submitted jobs.

Comparison runs, workflow runs and edit sessions share the job database so
a run and its jobs commit in one transaction; :class:`RunStore` is the table
each keeps, and :class:`EntryRunStore` the one whose runs list entries that
each queue a job.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from .jobs import SUBMITTED_JOB_QUEUE_DATABASE_NAME, JobNotCancellableError, JobNotFoundError, SubmittedJob
from .limits import ID_RE
from .state import open_sqlite

if TYPE_CHECKING:
    from .jobs import SubmittedJobQueue
    from .workflow_config import WorkflowConfig


class RunStore:
    """One table of JSON runs keyed by a 32-hex-digit run ID, newest first.

    A subclass names its ``table``, the ``schema`` version its records carry,
    the ``label`` its messages use, the exceptions it raises, the most runs
    one listing returns, and the jobs a run queued (:meth:`job_ids`).

    The store keeps one connection, used under its lock; a caller that
    passes its own connection (the job queue's, inside its transaction)
    writes the run in that transaction instead.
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
        self._db = open_sqlite(self.path, check_same_thread=False)
        with self._lock, self._db:
            self._db.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.table} (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    run_json TEXT NOT NULL
                )
                """
            )
            self._create_tables(self._db)

    def _create_tables(self, connection: sqlite3.Connection) -> None:
        """Create the subclass's own tables beside the runs."""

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
            or not ID_RE.fullmatch(run["id"])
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
            with self._lock, self._db:
                self._db.execute(sql, params)
        except sqlite3.IntegrityError as exc:
            raise self.invalid(f"{self.label} already exists") from exc

    def _select(self, connection: sqlite3.Connection, run_id: str) -> dict[str, Any]:
        row = connection.execute(
            f"SELECT run_json FROM {self.table} WHERE run_id = ?", (run_id,),
        ).fetchone()
        if row is None:
            raise self.not_found(f"{self.label} not found: {run_id}")
        return self._decode(row["run_json"])

    def _read_for_update(self, run_id: str) -> dict[str, Any]:
        """``run_id``'s run, read inside a write transaction opened on the
        store's connection so the caller's change applies to exactly that
        run. The caller holds the lock and the connection's transaction."""
        self._db.execute("BEGIN IMMEDIATE")
        return self._select(self._db, run_id)

    def get(self, run_id: str) -> dict[str, Any]:
        if not isinstance(run_id, str) or not ID_RE.fullmatch(run_id):
            raise self.not_found(f"{self.label} not found")
        with self._lock:
            return self._select(self._db, run_id)

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= self.max_listed:
            raise self.invalid(f"limit must be between 1 and {self.max_listed}")
        with self._lock:
            rows = self._db.execute(
                f"SELECT run_json FROM {self.table} ORDER BY sequence DESC LIMIT ?", (limit,),
            ).fetchall()
        return [self._decode(row["run_json"]) for row in rows]

    def create(self, run: dict[str, Any]) -> dict[str, Any]:
        self._insert(run, None)
        return run

    def modify(self, run_id: str, mutate: Callable[[dict[str, Any]], dict[str, Any]]) -> dict[str, Any]:
        """Apply ``mutate`` to ``run_id``'s current run and store its result,
        in one transaction, so no concurrent change is lost."""
        with self._lock, self._db:
            run = mutate(self._read_for_update(run_id))
            self._write(self._db, run)
        return run

    def submit(
        self,
        queue: SubmittedJobQueue,
        requests: Iterable[object],
        base_config: WorkflowConfig,
        *,
        run_id: str | None,
        mutate: Callable[[dict[str, Any] | None, Sequence[SubmittedJob]], dict[str, Any]],
        **submit_kwargs: Any,
    ) -> tuple[dict[str, Any], list[SubmittedJob]]:
        """Queue ``requests`` and, in the same transaction, store the run
        ``mutate`` makes of ``run_id``'s current run (None for a new run) and
        the queued jobs. The run is read inside the queue's transaction,
        which already holds the write lock, so a concurrent change to it
        (a cancellation, another retry) is never overwritten."""
        stored: dict[str, Any] | None = None

        def persist(staged: Sequence[SubmittedJob], connection: sqlite3.Connection) -> None:
            nonlocal stored
            self._check_shared_database(connection)
            current = None if run_id is None else self._select(connection, run_id)
            run = mutate(current, staged)
            if run_id is None:
                self._insert(run, connection)
            elif run.get("id") != run_id:
                raise ValueError(f"a {self.label} update must keep its ID")
            else:
                self._write(connection, run)
            stored = run

        # A run's jobs write to its feature's own directory of the workspace.
        submit_kwargs.setdefault("allow_reserved_output", True)
        jobs = queue.submit_many(requests, base_config, before_commit=persist, **submit_kwargs)
        if stored is None:
            raise RuntimeError(f"{self.label} was not persisted")
        return stored, jobs

    def _write(self, connection: sqlite3.Connection, run: dict[str, Any]) -> None:
        cursor = connection.execute(
            f"UPDATE {self.table} SET run_json = ? WHERE run_id = ?", (self._encode(run), run["id"]),
        )
        if cursor.rowcount == 0:
            raise self.not_found(f"{self.label} not found: {run['id']}")

    def delete(self, run_id: str) -> dict[str, Any]:
        """Delete one run and return its snapshot."""
        with self._lock, self._db:
            existing = self._read_for_update(run_id)
            self._delete_related(self._db, run_id)
            self._db.execute(f"DELETE FROM {self.table} WHERE run_id = ?", (run_id,))
        return existing

    def delete_idle(self, run_id: str) -> dict[str, Any] | None:
        """Delete ``run_id`` unless one of its jobs is queued or running,
        checked in the same transaction, so a job queued meanwhile keeps its
        run. Returns the deleted run's snapshot; None when the run is gone
        or still active."""
        with self._lock, self._db:
            try:
                existing = self._read_for_update(run_id)
            except self.not_found:
                return None
            job_ids = sorted(self.job_ids(existing))
            if job_ids and self._db.execute(
                f"SELECT 1 FROM submitted_jobs WHERE job_id IN ({','.join('?' * len(job_ids))})"
                " AND state IN ('queued', 'running') LIMIT 1",
                job_ids,
            ).fetchone():
                return None
            self._delete_related(self._db, run_id)
            self._db.execute(f"DELETE FROM {self.table} WHERE run_id = ?", (run_id,))
        return existing

    def _delete_related(self, connection: sqlite3.Connection, run_id: str) -> None:
        """Delete what the subclass's own tables keep for ``run_id``."""

    def job_ids(self, run: dict[str, Any]) -> set[str]:
        """The submitted jobs ``run`` queued."""
        raise NotImplementedError

    @staticmethod
    def reference_ids(run: dict[str, Any]) -> Iterable[str]:
        """The uploaded references ``run`` keeps in use."""
        return ()

    def protected_reference_ids(self) -> set[str]:
        """Every reference a stored run keeps in use, so reference pruning
        never evicts one."""
        with self._lock:
            rows = self._db.execute(f"SELECT run_json FROM {self.table}").fetchall()
        protected: set[str] = set()
        for row in rows:
            try:
                protected.update(self.reference_ids(self._decode(row["run_json"])))
            except OSError:
                continue
        return protected

    def retention_candidates(self, active_job_ids: set[str], *, limit: int | None = None) -> list[str]:
        """The oldest runs beyond the retained count (``limit``, by default
        :attr:`retained`) whose jobs have all left the queue."""
        limit = self.retained if limit is None else limit
        if limit < 1:
            raise ValueError(f"{self.label} retention limit must be positive")
        candidates: list[str] = []
        with self._lock:
            excess = self._db.execute(f"SELECT COUNT(*) FROM {self.table}").fetchone()[0] - limit
            if excess <= 0:
                return candidates
            # Oldest first, read only as far as the candidates go.
            rows = self._db.execute(f"SELECT run_json FROM {self.table} ORDER BY sequence")
            try:
                for row in rows:
                    run = self._decode(row["run_json"])
                    if not self.job_ids(run) & active_job_ids:
                        candidates.append(run["id"])
                        if len(candidates) >= excess:
                            break
            finally:
                rows.close()
        return candidates


class EntryRunStore(RunStore):
    """Runs that list entries (workflow items, edit turns), each queueing a
    ``job_id`` and the ``promote_job_ids`` of its promotions."""

    #: The run's list of entries.
    entries: ClassVar[str]
    #: The output folder whose ``<run id>`` subfolders hold the runs' images.
    output_directory: ClassVar[str]

    def job_ids(self, run: dict[str, Any]) -> set[str]:
        ids: set[str] = set()
        for entry in run.get(self.entries) or ():
            if isinstance(entry.get("job_id"), str):
                ids.add(entry["job_id"])
            ids.update(entry.get("promote_job_ids") or ())
        return ids

    def mark_cancelled(self, job_id: str, output_subdir: str) -> bool:
        """Record that the entry which queued ``job_id`` (a job writing to
        ``output_subdir``) was cancelled, so it reads as cancelled rather than
        missing once the queue forgets the job. False when no run of this
        store owns the job."""
        root, _, rest = output_subdir.partition("/")
        run_id = rest.split("/", 1)[0]
        if root != self.output_directory or not ID_RE.fullmatch(run_id):
            return False
        with self._lock, self._db:
            try:
                run = self._read_for_update(run_id)
            except self.not_found:
                return False
            marked = False
            for entry in run[self.entries]:
                if entry.get("job_id") == job_id:
                    entry["cancelled"] = True
                    marked = True
            if marked:
                self._write(self._db, run)
        return marked

    def cancel_queued(self, run_id: str, queue: SubmittedJobQueue) -> tuple[dict[str, Any], list[str]]:
        """Cancel every job of ``run_id`` that is still queued, in entry
        order, and return the run as it stands afterwards with the cancelled
        job IDs. The queue's cancellation event marks each entry cancelled
        (:meth:`mark_cancelled`)."""
        run = self.get(run_id)
        ordered = [
            job_id
            for entry in run[self.entries]
            for job_id in (entry.get("job_id"), *(entry.get("promote_job_ids") or ()))
            if isinstance(job_id, str)
        ]
        states = queue.states(ordered)
        cancelled: list[str] = []
        for job_id in ordered:
            if states.get(job_id) != "queued":
                continue
            try:
                queue.cancel(job_id)
            except (JobNotFoundError, JobNotCancellableError):
                continue
            cancelled.append(job_id)
        return (self.get(run_id) if cancelled else run), cancelled


def _outputs(paths: Iterable[str], image_lookup: Callable[[str], dict[str, Any] | None] | None) -> list[dict[str, Any]]:
    outputs = []
    for path in paths:
        record = image_lookup(path) if image_lookup is not None else None
        outputs.append({"path": path, **({"image": record} if record is not None else {})})
    return outputs


def entry_view(
    entry: dict[str, Any],
    jobs_by_id: Mapping[str, SubmittedJob],
    image_lookup: Callable[[str], dict[str, Any] | None] | None,
    *,
    draft: bool,
) -> dict[str, Any]:
    """A run entry reconciled against its live job: ``state`` (``cancelled``
    or ``missing`` once the queue forgot the job), ``error``, the job's
    ``created_at`` and ``finished_at``, its ``outputs`` with their catalog
    images, its ``promoted_jobs`` that still exist, and whether it is a
    ``draft`` (the job's own flag, else ``draft``)."""
    job_id = entry.get("job_id")
    job = jobs_by_id.get(job_id) if isinstance(job_id, str) else None
    promoted_jobs = []
    for promoted_id in entry.get("promote_job_ids") or ():
        promoted = jobs_by_id.get(promoted_id) if isinstance(promoted_id, str) else None
        if promoted is None:
            continue
        promoted_jobs.append({
            "job_id": promoted.job_id,
            "state": promoted.state,
            "error": promoted.error,
            "created_at": promoted.created_at,
            "finished_at": promoted.finished_at,
            "outputs": _outputs(promoted.result_paths, image_lookup),
        })
    if job is None:
        return {
            "state": "cancelled" if entry.get("cancelled") else "missing",
            "error": None,
            "created_at": None,
            "finished_at": None,
            "outputs": [],
            "promoted_jobs": promoted_jobs,
            "draft": draft,
        }
    return {
        "state": job.state,
        "error": job.error,
        "created_at": job.created_at,
        "finished_at": job.finished_at,
        "outputs": _outputs(job.result_paths, image_lookup),
        "promoted_jobs": promoted_jobs,
        "draft": bool(job.config_snapshot.get("draft")) if isinstance(job.config_snapshot, dict) else draft,
    }
