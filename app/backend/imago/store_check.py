"""A read-only check that this release can open a state directory's stores.

The service installer runs it from the release it stages before it stops the
running service, whose drain can take up to 45 minutes: a store this release
would reject (``AGENTS.md``: each store accepts only its current version)
then fails the install while the old release keeps serving.

Nothing here writes. JSON stores are only read. A database is read without
SQLite's usual side effects: beside the running service, whose write-ahead
log is in use, its shared-memory index is mapped read-only; with no log it
is read as an immutable file; and a log that outlived a crash without its
index is read from a private copy. No log, index, table or version is
created, and nothing is checkpointed.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .batch import SOURCE_QUEUE_DATABASE_NAME, THEME_PROGRESS_NAME, SourceQueue, ThemeProgress
from .comparison_runs import ComparisonStore
from .comparisons import COMPARISON_REVIEW_VERSION
from .db.schema import CONTROL_PLANE_DB_NAME, CONTROL_PLANE_SCHEMA_VERSION
from .edit_sessions import EditSessionStore
from .favorites import FavoriteStore
from .jobs import (
    IDLE_JOB_QUEUE_DATABASE_NAME,
    JOB_REQUEST_SCHEMA_VERSION,
    SUBMITTED_JOB_QUEUE_DATABASE_NAME,
    SubmittedJobQueue,
)
from .recipes import RECIPE_STORE_VERSION, RecipeStore
from .render_loops import IDLE_STATE_FILE, IDLE_STATE_SCHEMA_VERSION
from .state import read_json_store
from .workflow_runs import WorkflowRunStore
from .workflow_templates import TEMPLATE_STORE_VERSION, WorkflowTemplateStore

#: Each JSON store: its label, file and version field (None: unversioned).
JSON_STORES: tuple[tuple[str, str, tuple[str, int] | None], ...] = (
    ("recipe store", RecipeStore.FILENAME, ("version", RECIPE_STORE_VERSION)),
    ("workflow template store", WorkflowTemplateStore.FILENAME, ("version", TEMPLATE_STORE_VERSION)),
    ("idle generation state", IDLE_STATE_FILE, ("schema", IDLE_STATE_SCHEMA_VERSION)),
    ("theme progress", THEME_PROGRESS_NAME, ("schema_version", ThemeProgress._SCHEMA_VERSION)),
    ("favorites store", FavoriteStore.FILENAME, None),
)
#: The job databases: the submitted queue holds the comparison, workflow
#: and edit runs too.
JOB_DATABASES = (
    ("submitted job queue", SUBMITTED_JOB_QUEUE_DATABASE_NAME),
    ("idle job queue", IDLE_JOB_QUEUE_DATABASE_NAME),
)
#: Each table of JSON records a job database may hold: its label, table,
#: JSON column and the version its records carry under ``schema``.
RECORD_TABLES = (
    *(
        (store.label, store.table, "run_json", store.schema)
        for store in (ComparisonStore, WorkflowRunStore, EditSessionStore)
    ),
    ("comparison review", "comparison_reviews", "review_json", COMPARISON_REVIEW_VERSION),
)


@dataclass(frozen=True)
class StoreProblem:
    """A store this release cannot open, and why."""

    store: str
    path: Path
    detail: str

    def __str__(self) -> str:
        return f"{self.store} {self.path}: {self.detail}"


@contextmanager
def read_only_database(path: Path) -> Iterator[sqlite3.Connection]:
    """A connection that reads the database at ``path`` as it stands
    without writing to it, its log or its index, or creating either."""
    wal = Path(f"{path}-wal")
    shm = Path(f"{path}-shm")
    if wal.exists() and wal.stat().st_size and not shm.exists():
        # Recovering the log rebuilds the index, which needs a writable copy.
        with tempfile.TemporaryDirectory(prefix="imago-store-check-") as scratch:
            copy = Path(scratch) / path.name
            shutil.copyfile(path, copy)
            shutil.copyfile(wal, f"{copy}-wal")
            connection = sqlite3.connect(copy, timeout=30)
            try:
                yield connection
            finally:
                connection.close()
        return
    query = "mode=ro&readonly_shm=1" if wal.exists() and shm.exists() else "mode=ro&immutable=1"
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?{query}", uri=True, timeout=30)
    try:
        yield connection
    finally:
        connection.close()


def _tables(connection: sqlite3.Connection) -> set[str]:
    return {name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def _record_versions(
    connection: sqlite3.Connection, table: str, column: str, field: str,
) -> dict[object, int]:
    """How many of ``table``'s records carry each ``field`` value."""
    return dict(connection.execute(
        f"SELECT json_extract({column}, '$.{field}'), COUNT(*) FROM {table} GROUP BY 1"
    ).fetchall())


def _mismatched(counts: dict[object, int], expected: int, noun: str) -> list[str]:
    return [
        f"{count} {noun}{'' if count == 1 else 's'} at version {version!r}, expected {expected}"
        for version, count in sorted(counts.items(), key=lambda item: repr(item[0]))
        if version != expected
    ]


def _check_source_queue(path: Path) -> list[StoreProblem]:
    if not path.exists():
        return []
    with read_only_database(path) as connection:
        version = int(connection.execute("PRAGMA user_version").fetchone()[0])
        tables = _tables(connection)
    expected = SourceQueue._SCHEMA_VERSION
    if version == 0 and tables & SourceQueue.APPLICATION_TABLES:
        return [StoreProblem("source queue", path, f"unversioned schema, expected {expected}")]
    if version not in {0, expected}:
        return [StoreProblem("source queue", path, f"schema {version}, expected {expected}")]
    return []


def _check_job_database(label: str, path: Path) -> list[StoreProblem]:
    if not path.exists():
        return []
    details = []
    with read_only_database(path) as connection:
        version = int(connection.execute("PRAGMA user_version").fetchone()[0])
        tables = _tables(connection)
        if "submitted_jobs" in tables:
            # A queue that never held a job is re-initialized at any version.
            if (
                connection.execute("SELECT 1 FROM submitted_jobs LIMIT 1").fetchone() is not None
                and version != SubmittedJobQueue._SCHEMA_VERSION
            ):
                details.append(f"schema {version}, expected {SubmittedJobQueue._SCHEMA_VERSION}")
            details += _mismatched(
                _record_versions(connection, "submitted_jobs", "request_json", "schema_version"),
                JOB_REQUEST_SCHEMA_VERSION, "job request",
            )
        for record, table, column, expected in RECORD_TABLES:
            if table in tables:
                details += _mismatched(_record_versions(connection, table, column, "schema"), expected, record)
    return [StoreProblem(label, path, detail) for detail in details]


def _check_json_store(label: str, path: Path, version: tuple[str, int] | None) -> list[StoreProblem]:
    try:
        payload = read_json_store(path, label)
    except OSError as exc:
        return [StoreProblem(label, path, str(exc))]
    if payload is None or version is None:
        return []
    field, expected = version
    if payload.get(field) != expected:
        return [StoreProblem(label, path, f"{field} {payload.get(field)!r}, expected {expected}")]
    return []


def _check_control_plane_database(path: Path) -> list[StoreProblem]:
    if not path.exists():
        return []
    with read_only_database(path) as connection:
        tables = _tables(connection)
        if not tables:
            return []
        if "schema_meta" not in tables:
            return [
                StoreProblem(
                    "control plane database",
                    path,
                    f"missing schema_meta table, expected version {CONTROL_PLANE_SCHEMA_VERSION}",
                )
            ]
        row = connection.execute(
            "SELECT value FROM schema_meta WHERE key = 'schema_version'"
        ).fetchone()
    if row is None:
        return [
            StoreProblem(
                "control plane database",
                path,
                f"missing schema_version, expected {CONTROL_PLANE_SCHEMA_VERSION}",
            )
        ]
    try:
        version = int(row[0])
    except (TypeError, ValueError):
        return [
            StoreProblem(
                "control plane database",
                path,
                f"invalid schema_version {row[0]!r}, expected {CONTROL_PLANE_SCHEMA_VERSION}",
            )
        ]
    if version != CONTROL_PLANE_SCHEMA_VERSION:
        return [
            StoreProblem(
                "control plane database",
                path,
                f"schema {version}, expected {CONTROL_PLANE_SCHEMA_VERSION}",
            )
        ]
    return []


def check_stores(state_dir: str | os.PathLike) -> list[StoreProblem]:
    """Every store in ``state_dir`` this release cannot open; a store that
    does not exist yet is created by the service and passes."""
    state = Path(state_dir).expanduser()
    if not state.is_dir():
        return []
    problems: list[StoreProblem] = []
    databases = (
        ("control plane database", CONTROL_PLANE_DB_NAME, lambda _label, path: _check_control_plane_database(path)),
        ("source queue", SOURCE_QUEUE_DATABASE_NAME, lambda _label, path: _check_source_queue(path)),
        *((label, name, _check_job_database) for label, name in JOB_DATABASES),
    )
    for label, name, check in databases:
        try:
            problems += check(label, state / name)
        except sqlite3.Error as exc:
            problems.append(StoreProblem(label, state / name, f"unreadable: {exc}"))
    for label, name, version in JSON_STORES:
        problems += _check_json_store(label, state / name, version)
    return problems
