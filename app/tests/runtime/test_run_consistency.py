"""Runs, run deletion and the job queue stay consistent under concurrent
changes and failing stores."""

from __future__ import annotations

import json
import sqlite3
import threading
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from imago import render_loops
from imago.comparisons import COMPARISON_STORE_VERSION
from imago.edit_sessions import EDIT_SESSION_STORE_VERSION
from imago.http_api import HttpApiServer
from imago.image_catalog import ImageCatalog
from imago.jobs import JOB_DISPATCH_LOCK, JobNotFoundError, SubmittedJobQueue
from imago.runtime_status import RuntimeStatus
from imago.workflow_config import WorkflowConfig
from imago.workflow_runs import (
    WORKFLOW_RUN_STORE_VERSION,
    WorkflowRunStore,
    attach_workflow_job_ids,
    retry_workflow_run_item,
)
from gallery_layout import catalog_for


def _call(base: str, path: str, method: str = "GET", payload: object | None = None) -> tuple[int, dict | None]:
    data = None if payload is None else json.dumps(payload).encode()
    headers = {} if data is None else {"Content-Type": "application/json"}
    try:
        with urlopen(Request(base + path, data=data, headers=headers, method=method), timeout=5) as response:
            body = response.read()
            return response.status, json.loads(body) if body else None
    except HTTPError as exc:
        body = exc.read()
        return exc.code, json.loads(body) if body else None


def _workflow_run(store: WorkflowRunStore, queue: SubmittedJobQueue, run_id: str, prompts: list[str]):
    items = [
        {"index": index, "prompt": prompt, "seed": 0, "request": {"prompt": prompt}, "job_history": []}
        for index, prompt in enumerate(prompts)
    ]
    plan = {"schema": WORKFLOW_RUN_STORE_VERSION, "id": run_id, "created_at": "2026-12-25T00:00:00Z", "items": items}
    return store.submit(
        queue, [item["request"] for item in items], None, run_id=None,
        mutate=lambda _run, staged: attach_workflow_job_ids(plan, [job.job_id for job in staged]),
    )


def test_a_retry_keeps_a_cancellation_recorded_after_it_read_the_run(tmp_path, monkeypatch):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        store = WorkflowRunStore(tmp_path / "state", database_path=queue.path)
        run_id = "a" * 32
        _run, jobs = _workflow_run(store, queue, run_id, ["first", "second"])
        cancelled = jobs[1].job_id
        read = store.get

        def read_then_cancel(requested: str) -> dict:
            # The retry reads the run, then another request cancels the
            # second item before the retry's job is queued.
            run = read(requested)
            queue.cancel(cancelled)
            assert store.mark_cancelled(cancelled, f"workflows/{run_id}")
            return run

        monkeypatch.setattr(store, "get", read_then_cancel)
        updated = retry_workflow_run_item(
            run_id, 0, {"seed": 7}, runs=store, submitted_jobs=queue,
            base_config=WorkflowConfig(), identity_resolver=None,
        )

    monkeypatch.undo()
    stored = store.get(run_id)
    assert stored == updated
    assert stored["items"][1]["cancelled"] is True
    assert stored["items"][0]["seed"] == 7
    assert stored["items"][0]["job_history"] == [jobs[0].job_id, stored["items"][0]["job_id"]]


def test_a_run_update_rolls_back_with_its_jobs(tmp_path):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        store = WorkflowRunStore(tmp_path / "state", database_path=queue.path)
        run_id = "b" * 32
        _workflow_run(store, queue, run_id, ["only"])

        def fail(_run, _staged):
            raise OSError("disk full")

        with pytest.raises(OSError, match="disk full"):
            store.submit(queue, [{"prompt": "more"}], None, run_id=run_id, mutate=fail)
        assert [job.prompt for job in queue.list_recent()[0]] == ["only"]
        assert len(store.get(run_id)["items"]) == 1


def test_submit_if_idle_prepares_the_job_outside_the_dispatch_lock(tmp_path, monkeypatch):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        prepare = SubmittedJobQueue._prepare_submission
        dispatch_free: list[bool] = []

        def probe(self, *args):
            free: list[bool] = []

            def try_lock() -> None:
                acquired = JOB_DISPATCH_LOCK.acquire(timeout=0)
                if acquired:
                    JOB_DISPATCH_LOCK.release()
                free.append(acquired)

            other = threading.Thread(target=try_lock)
            other.start()
            other.join()
            dispatch_free.append(free[0])
            return prepare(self, *args)

        monkeypatch.setattr(SubmittedJobQueue, "_prepare_submission", probe)
        assert queue.submit_if_idle("idle prompt") is not None
        assert dispatch_free == [True]


def test_submit_if_idle_yields_to_a_job_queued_while_it_prepared(tmp_path, monkeypatch):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        prepare = SubmittedJobQueue._prepare_submission
        submitted: list[str] = []

        def submit_meanwhile(self, request, *args):
            if not submitted:
                submitted.append(request)
                queue.submit("foreground prompt")
            return prepare(self, request, *args)

        monkeypatch.setattr(SubmittedJobQueue, "_prepare_submission", submit_meanwhile)
        assert queue.submit_if_idle("idle prompt") is None
        assert [job.prompt for job in queue.list_recent()[0]] == ["foreground prompt"]


def test_job_states_and_json_are_read_in_bulk(tmp_path):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        first, second = queue.submit_many([{"prompt": "one"}, {"prompt": "two"}])
        claimed = queue.claim_next()
        queue.complete(claimed.job_id, ["one.png"])
        missing = "f" * 32
        assert queue.states([first.job_id, second.job_id, missing, "not-an-id"]) == {
            first.job_id: "succeeded", second.job_id: "queued",
        }
        serialized = queue.get_many_json([first.job_id, missing])
        assert serialized == {first.job_id: queue.get(first.job_id).as_json()}
        assert serialized[first.job_id]["result"]["paths"] == ["one.png"]


def test_a_status_failure_after_a_job_succeeded_does_not_fail_it(tmp_path, monkeypatch):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        job = queue.submit("prompt")
        monkeypatch.setattr(
            render_loops, "render",
            lambda _cfg, _runtime=None: SimpleNamespace(paths=["out.png"], timings={}, output_future=None),
        )

        def broken(*_args):
            raise RuntimeError("status unavailable")

        monkeypatch.setattr(render_loops, "_finish_runtime", broken)
        assert render_loops._render_next_submitted(WorkflowConfig(), queue) is True
        assert queue.get(job.job_id).state == "succeeded"


def _server(tmp_path: Path, queue: SubmittedJobQueue | None, config: WorkflowConfig | None) -> HttpApiServer:
    catalog = catalog_for(
        tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state", config.job_output_dir if config is not None else None,
    )
    return HttpApiServer(
        "127.0.0.1", 0, catalog, RuntimeStatus("source"), queue, config, backfill_thumbnails=False,
    )


def test_an_endpoint_without_its_services_does_not_exist(tmp_path):
    with _server(tmp_path, None, None) as server:
        host, port = server.address
        base = f"http://{host}:{port}"
        for method, path, payload in (
            ("POST", "/v1/comparisons", {}),
            ("POST", "/v1/workflow-runs", {}),
            ("PUT", "/v1/defaults", {}),
            ("GET", "/v1/workflow-runs", None),
            ("GET", "/v1/jobs/" + "a" * 32, None),
            ("DELETE", "/v1/jobs/" + "a" * 32, None),
        ):
            code, body = _call(base, path, method, payload)
            assert (code, body["error"]["code"]) == (HTTPStatus.NOT_FOUND, "not_found"), (method, path)
        # A path another method serves still answers 405.
        code, body = _call(base, "/v1/status", "POST", {})
        assert (code, body["error"]["code"]) == (HTTPStatus.METHOD_NOT_ALLOWED, "method_not_allowed")


def _comparison(server: HttpApiServer, run_id: str, job_id: str) -> Path:
    server.comparisons.create({
        "schema": COMPARISON_STORE_VERSION, "id": run_id, "name": "Comparison",
        "created_at": "2026-12-25T00:00:00Z", "cases": [{"variants": [{"job_id": job_id}]}],
    })
    output = Path(server.job_config.job_output_dir) / "compare" / run_id
    output.mkdir(parents=True)
    (output / "variant.png").write_bytes(b"png")
    return output


def test_comparison_deletion_keeps_its_images_until_the_run_is_gone(tmp_path, monkeypatch):
    config = WorkflowConfig(job_output_dir=str(tmp_path / "media" / "workspaces" / "owner"))
    with SubmittedJobQueue(tmp_path / "state") as queue, _server(tmp_path, queue, config) as server:
        host, port = server.address
        base = f"http://{host}:{port}"

        active_id = "c" * 32
        active_output = _comparison(server, active_id, queue.submit("still queued").job_id)
        code, body = _call(base, f"/v1/comparisons/{active_id}", "DELETE")
        assert (code, body["error"]["code"]) == (HTTPStatus.CONFLICT, "comparison_active")
        assert active_output.is_dir()

        idle_id = "d" * 32
        idle_output = _comparison(server, idle_id, "e" * 32)

        def unavailable(_run_id):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(server.comparisons, "delete_idle", unavailable)
        code, body = _call(base, f"/v1/comparisons/{idle_id}", "DELETE")
        assert (code, body["error"]["code"]) == (HTTPStatus.INTERNAL_SERVER_ERROR, "comparison_store_error")
        assert idle_output.is_dir()
        assert server.comparisons.get(idle_id)["id"] == idle_id

        monkeypatch.undo()
        code, _body = _call(base, f"/v1/comparisons/{idle_id}", "DELETE")
        assert code == HTTPStatus.NO_CONTENT
        assert not idle_output.exists()
        code, body = _call(base, f"/v1/comparisons/{idle_id}", "DELETE")
        assert (code, body["error"]["code"]) == (HTTPStatus.NOT_FOUND, "comparison_not_found")


def test_deleting_an_edit_session_cancels_its_queued_turns(tmp_path):
    config = WorkflowConfig(job_output_dir=str(tmp_path / "media" / "workspaces" / "owner"))
    with SubmittedJobQueue(tmp_path / "state") as queue, _server(tmp_path, queue, config) as server:
        host, port = server.address
        session_id = "a" * 32
        turn_job = queue.submit("turn").job_id
        promotion = queue.submit("promotion").job_id
        server.edit_sessions.create({
            "schema": EDIT_SESSION_STORE_VERSION, "id": session_id, "created_at": "2026-12-25T00:00:00Z",
            "turns": [{"id": "t" * 16, "job_id": turn_job, "promote_job_ids": [promotion]}],
        })
        unrelated = queue.submit("unrelated").job_id

        code, _body = _call(f"http://{host}:{port}", f"/v1/edit-sessions/{session_id}", "DELETE")

        assert code == HTTPStatus.NO_CONTENT
        for job_id in (turn_job, promotion):
            with pytest.raises(JobNotFoundError):
                queue.get(job_id)
        assert queue.get(unrelated).state == "queued"
