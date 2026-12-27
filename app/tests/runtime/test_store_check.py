"""``imago --check-stores``: a read-only check of every versioned store."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

import pytest

from imago import batch, store_check
from imago.backup import DATABASES, STATE_FILES
from imago.comparison_runs import ComparisonStore
from imago.db.engine import ControlPlaneDatabase
from imago.db.schema import CONTROL_PLANE_DB_NAME
from imago.edit_sessions import EditSessionStore
from imago.jobs import (
    IDLE_JOB_QUEUE_DATABASE_NAME,
    JOB_REQUEST_SCHEMA_VERSION,
    SUBMITTED_JOB_QUEUE_DATABASE_NAME,
    IdleJobQueue,
    SubmittedJobQueue,
    SubmittedJobSchemaError,
)
from imago.recipes import RecipeStore
from imago.workflow_runs import WorkflowRunStore

SOURCE_QUEUE = batch.SOURCE_QUEUE_DATABASE_NAME
JOBS = SUBMITTED_JOB_QUEUE_DATABASE_NAME


def _insert_job(path: Path, job_id: str, schema_version: object) -> None:
    db = sqlite3.connect(path)
    with db:
        db.execute(
            "INSERT INTO submitted_jobs(job_id, request_json, state, created_at) VALUES (?, ?, 'queued', 0)",
            (job_id, json.dumps({"schema_version": schema_version, "prompt": "a cat"})),
        )
    db.close()


def _populate(root: Path) -> Path:
    """A state directory holding every store at the version this release
    writes, made by the stores themselves where they can be made cheaply."""
    state = root / "state"
    prompts = root / "prompts"
    prompts.mkdir(parents=True)
    (prompts / "a.txt").write_text("first\nsecond\n")
    with batch.SourceQueue(prompts / "a.txt", state) as queue:
        queue.reconcile()
    ControlPlaneDatabase(state).close()
    SubmittedJobQueue(state).close()
    IdleJobQueue(state).close()
    for store_type in (ComparisonStore, WorkflowRunStore, EditSessionStore):
        store_type(state)._db.close()
    _insert_job(state / JOBS, "a" * 32, JOB_REQUEST_SCHEMA_VERSION)
    _insert_job(state / IDLE_JOB_QUEUE_DATABASE_NAME, "b" * 32, JOB_REQUEST_SCHEMA_VERSION)
    db = sqlite3.connect(state / JOBS)
    with db:
        for _label, table, column, version in store_check.RECORD_TABLES:
            key = "created_at, run_json" if column == "run_json" else "revision, updated_at, review_json"
            values = "'now', ?" if column == "run_json" else "1, 'now', ?"
            db.execute(
                f"INSERT INTO {table}(run_id, {key}) VALUES ('{'c' * 32}', {values})",
                (json.dumps({"schema": version, "id": "c" * 32}),),
            )
    db.close()
    RecipeStore(state).list()
    for label, name, version in store_check.JSON_STORES:
        if not (state / name).exists():
            payload = {version[0]: version[1]} if version else {"favorites": []}
            (state / name).write_text(json.dumps(payload))
    return state


def _fingerprint(directory: Path) -> dict[str, tuple]:
    """Every entry below ``directory`` with its type, size, times, inode and
    contents."""
    result = {}
    for path in sorted(directory.rglob("*")):
        stat = path.lstat()
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        result[str(path.relative_to(directory))] = (
            stat.st_mode, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino, digest,
        )
    return result


def test_the_check_covers_every_store_the_state_directory_keeps():
    checked = {name for _label, name, _version in store_check.JSON_STORES}
    checked |= {name for _label, name in store_check.JOB_DATABASES} | {
        SOURCE_QUEUE,
        CONTROL_PLANE_DB_NAME,
    }
    assert checked == STATE_FILES | DATABASES


def test_current_stores_pass(tmp_path):
    state = _populate(tmp_path)
    assert {path.name for path in state.iterdir()} >= STATE_FILES | DATABASES
    assert store_check.check_stores(state) == []
    assert store_check.check_stores(tmp_path / "missing") == []


_WRITER = """
import sqlite3, sys
writers = []
for path in sys.argv[2:]:
    writer = sqlite3.connect(path)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("PRAGMA wal_autocheckpoint=0")
    with writer:
        writer.execute("CREATE TABLE IF NOT EXISTS live_marker(x)")
        writer.execute("INSERT INTO live_marker VALUES (1)")
        if sys.argv[1] != "-":
            writer.execute(f"PRAGMA user_version={sys.argv[1]}")
    writers.append(writer)
print("ready", flush=True)
sys.stdin.read()
"""


@contextmanager
def _live_writers(state: Path, user_version: int | None = None):
    """Another process holding each database's write-ahead log and index
    open the way the running service does, with commits it has not
    checkpointed (SQLite shares one index mapping within a process, so the
    writer must not be this one)."""
    writer = subprocess.Popen(
        [sys.executable, "-c", _WRITER, "-" if user_version is None else str(user_version),
         *(str(state / name) for name in sorted(DATABASES))],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert writer.stdout.readline().strip() == "ready"
        yield
    finally:
        writer.stdin.close()
        writer.wait(timeout=30)


@pytest.mark.parametrize("layout", ["closed", "live", "crashed"])
def test_the_check_writes_nothing(tmp_path, layout):
    state = _populate(tmp_path)
    _insert_job(state / JOBS, "d" * 32, JOB_REQUEST_SCHEMA_VERSION - 1)
    with ExitStack() as stack:
        if layout == "live":
            stack.enter_context(_live_writers(state))
        elif layout == "crashed":
            # A log that outlived its writer, without the index.
            crashed = tmp_path / "crashed"
            crashed.mkdir()
            with _live_writers(state):
                for path in state.iterdir():
                    if path.is_file() and not path.name.endswith("-shm"):
                        shutil.copy2(path, crashed / path.name)
            state = crashed
            assert (state / f"{SOURCE_QUEUE}-wal").stat().st_size > 0
            assert not (state / f"{SOURCE_QUEUE}-shm").exists()
        if layout == "closed":
            assert not any(path.name.endswith(("-wal", "-shm")) for path in state.iterdir())
        else:
            assert (state / f"{JOBS}-wal").stat().st_size > 0
        before = _fingerprint(state)
        problems = store_check.check_stores(state)
        # The check reads the log: the job committed only to it is seen.
        assert [(problem.store, problem.detail) for problem in problems] == [
            ("submitted job queue",
             f"1 job request at version {JOB_REQUEST_SCHEMA_VERSION - 1}, expected {JOB_REQUEST_SCHEMA_VERSION}"),
        ]
        assert _fingerprint(state) == before


def test_a_version_committed_only_to_the_log_is_read_beside_a_live_writer(tmp_path):
    state = _populate(tmp_path)
    expected = batch.SourceQueue._SCHEMA_VERSION
    with _live_writers(state, user_version=expected + 1):
        problems = {(problem.store, problem.detail) for problem in store_check.check_stores(state)}
    assert ("source queue", f"schema {expected + 1}, expected {expected}") in problems


def test_each_mismatch_names_its_store_and_versions(tmp_path):
    state = _populate(tmp_path)
    db = sqlite3.connect(state / SOURCE_QUEUE)
    db.execute("PRAGMA user_version=3")
    db.close()
    db = sqlite3.connect(state / JOBS)
    with db:
        db.execute("PRAGMA user_version=1")
        db.execute("UPDATE workflow_runs SET run_json = json_set(run_json, '$.schema', 0)")
    db.close()
    recipes = json.loads((state / RecipeStore.FILENAME).read_text())
    recipes["version"] = 1
    (state / RecipeStore.FILENAME).write_text(json.dumps(recipes))
    (state / batch.THEME_PROGRESS_NAME).write_text("not json")

    problems = {(problem.store, problem.detail) for problem in store_check.check_stores(state)}
    theme = {detail for store, detail in problems if store == "theme progress"}
    assert len(theme) == 1 and next(iter(theme)).startswith("invalid theme progress")
    assert problems - {("theme progress", detail) for detail in theme} == {
        ("source queue", f"schema 3, expected {batch.SourceQueue._SCHEMA_VERSION}"),
        ("submitted job queue", f"schema 1, expected {SubmittedJobQueue._SCHEMA_VERSION}"),
        ("submitted job queue", f"1 workflow run at version 0, expected {WorkflowRunStore.schema}"),
        ("recipe store", f"version 1, expected {store_check.RECIPE_STORE_VERSION}"),
    }
    # The stores themselves reject what the check reports.
    with pytest.raises(batch.SourceQueueSchemaError):
        batch.SourceQueue(tmp_path / "prompts" / "a.txt", state)
    with pytest.raises(SubmittedJobSchemaError):
        SubmittedJobQueue(state)
    with pytest.raises(OSError, match="unsupported version"):
        RecipeStore(state).list()


def test_an_empty_job_queue_of_another_version_passes(tmp_path):
    state = tmp_path / "state"
    SubmittedJobQueue(state).close()
    db = sqlite3.connect(state / JOBS)
    db.execute("PRAGMA user_version=1")
    db.close()
    assert store_check.check_stores(state) == []
