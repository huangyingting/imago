from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from krea2pipe import batch, cli
from krea2pipe.jobs import (
    InvalidJobRequest,
    SUBMITTED_JOB_QUEUE_DATABASE_NAME,
    SubmittedJobQueue,
)
from krea2pipe.workflow import WorkflowConfig


def test_submitted_job_queue_claims_fifo_and_records_results(tmp_path):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        first = queue.submit(" first prompt ")
        second = queue.submit("second prompt")

        assert first.prompt == "first prompt"
        assert queue.counts() == {
            "queued": 2,
            "running": 0,
            "succeeded": 0,
            "failed": 0,
        }

        claimed_first = queue.claim_next()
        assert claimed_first is not None
        assert claimed_first.job_id == first.job_id
        assert claimed_first.state == "running"
        assert claimed_first.attempts == 1
        completed = queue.complete(first.job_id, ["output/first.png"])
        assert completed.state == "succeeded"
        assert completed.result_paths == ("output/first.png",)

        claimed_second = queue.claim_next()
        assert claimed_second is not None
        assert claimed_second.job_id == second.job_id
        failed = queue.fail(second.job_id, RuntimeError("render failed"))
        assert failed.state == "failed"
        assert failed.error == "render failed"
        assert queue.claim_next() is None


def test_submitted_job_queue_recovers_interrupted_running_job(tmp_path):
    state = tmp_path / "state"
    with SubmittedJobQueue(state) as queue:
        submitted = queue.submit("retry me")
        claimed = queue.claim_next()
        assert claimed is not None
        assert claimed.job_id == submitted.job_id

    with SubmittedJobQueue(state) as queue:
        assert queue.recover_running() == 1
        recovered = queue.get(submitted.job_id)
        assert recovered.state == "queued"
        assert recovered.started_at is None
        claimed_again = queue.claim_next()
        assert claimed_again is not None
        assert claimed_again.job_id == submitted.job_id
        assert claimed_again.attempts == 2


def test_submitted_job_queue_migrates_legacy_database_name(tmp_path):
    state = tmp_path / "state"
    with SubmittedJobQueue(state) as queue:
        submitted = queue.submit("preserve me")

    current = state / SUBMITTED_JOB_QUEUE_DATABASE_NAME
    legacy = state / "submitted-jobs.sqlite3"
    current.replace(legacy)

    with SubmittedJobQueue(state) as queue:
        assert queue.path == current
        assert queue.get(submitted.job_id).state == "queued"

    assert current.exists()
    assert not legacy.exists()


def test_submitted_job_queue_rejects_database_name_conflict(tmp_path):
    state = tmp_path / "state"
    with SubmittedJobQueue(state):
        pass

    current = state / SUBMITTED_JOB_QUEUE_DATABASE_NAME
    (state / "submitted-jobs.sqlite3").write_bytes(current.read_bytes())

    with pytest.raises(OSError, match="both current and legacy"):
        SubmittedJobQueue(state)


def test_submitted_job_queue_validates_and_serializes_concurrent_submissions(
    tmp_path,
):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        with pytest.raises(InvalidJobRequest, match="must not be empty"):
            queue.submit("   ")
        with pytest.raises(InvalidJobRequest, match="must be a string"):
            queue.submit(123)
        with pytest.raises(InvalidJobRequest, match="valid Unicode"):
            queue.submit("\ud800")

        with ThreadPoolExecutor(max_workers=8) as executor:
            records = list(
                executor.map(
                    queue.submit,
                    [f"prompt {index}" for index in range(24)],
                )
            )

        assert len({record.job_id for record in records}) == 24
        claimed = []
        while (job := queue.claim_next()) is not None:
            claimed.append(job)
            queue.complete(job.job_id, [f"{job.job_id}.png"])
        assert [job.sequence for job in claimed] == sorted(
            job.sequence for job in claimed
        )


def test_submitted_job_wakes_source_waiter(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    watcher = batch.SourceWatcher(source)

    with SubmittedJobQueue(tmp_path / "state") as queue:
        queue.set_wake_callback(watcher.wake)
        queue.submit("wake up")

        assert watcher.wait(0.5) == set()


def test_submitted_job_runs_after_current_source_before_remaining_work(
    tmp_path,
    monkeypatch,
):
    class StopFallback(Exception):
        pass

    class SourceQueue:
        def reconcile(self, _should_stop=None):
            return 0

    events = []
    submitted_during_render = False
    cfg = WorkflowConfig(state_dir=str(tmp_path / "state"))

    with SubmittedJobQueue(cfg.state_dir) as submitted:
        def render_pending(*_args, **_kwargs):
            nonlocal submitted_during_render
            if submitted_during_render:
                events.append("next source")
                raise StopFallback
            events.append("current source")
            submitted.submit("urgent prompt")
            submitted_during_render = True
            return 1

        def render(render_cfg, _runtime=None):
            events.append(render_cfg.prompt)
            return SimpleNamespace(paths=["submitted.png"])

        monkeypatch.setattr(cli, "_render_pending", render_pending)
        monkeypatch.setattr(cli, "_render", render)

        with pytest.raises(StopFallback):
            cli._run_reconciliation_fallback(
                cfg,
                SourceQueue(),
                10,
                submitted_jobs=submitted,
            )

    assert events == ["current source", "urgent prompt", "next source"]


def test_source_reconciliation_yields_to_submitted_job(
    tmp_path,
    monkeypatch,
):
    events = []
    reconciliations = 0
    cfg = WorkflowConfig(state_dir=str(tmp_path / "state"))

    with SubmittedJobQueue(cfg.state_dir) as submitted:
        class SourceQueue:
            def reconcile(self, should_stop):
                nonlocal reconciliations
                reconciliations += 1
                events.append("reconcile")
                if reconciliations == 1:
                    submitted.submit("urgent prompt")
                    assert should_stop()
                    return None
                return 0

        monkeypatch.setattr(
            cli,
            "_render",
            lambda render_cfg, _runtime=None: (
                events.append(render_cfg.prompt)
                or SimpleNamespace(paths=["submitted.png"])
            ),
        )

        cli._reconcile_source_with_priority(
            cfg,
            SourceQueue(),
            submitted,
            None,
        )

    assert events == ["reconcile", "urgent prompt", "reconcile"]


def test_submitted_job_runs_after_current_theme_before_next_theme(
    tmp_path,
    monkeypatch,
):
    cfg = WorkflowConfig(
        state_dir=str(tmp_path / "state"),
        seed=100,
    )
    events = []

    with SubmittedJobQueue(cfg.state_dir) as submitted:
        monkeypatch.setattr(
            cli,
            "expand_theme",
            lambda _cfg, _theme, seed: f"theme {seed}",
        )

        def render(render_cfg, _runtime=None):
            events.append(render_cfg.prompt)
            if render_cfg.prompt == "theme 100":
                submitted.submit("urgent prompt")
            return SimpleNamespace(paths=[f"{render_cfg.prompt}.png"])

        monkeypatch.setattr(cli, "_render", render)

        assert cli._render_theme(
            cfg,
            "portraits",
            2,
            submitted_jobs=submitted,
        ) == 2

    assert events == ["theme 100", "urgent prompt", "theme 101"]


def test_submitted_theme_job_uses_service_seeds_not_resumed_theme_seeds(
    tmp_path,
    monkeypatch,
):
    state = str(tmp_path / "state")
    initial = WorkflowConfig(state_dir=state, seed=100)
    monkeypatch.setattr(
        cli,
        "expand_theme",
        lambda _cfg, _theme, seed: f"theme {seed}",
    )
    monkeypatch.setattr(
        cli,
        "_render",
        lambda _cfg, _runtime=None: SimpleNamespace(paths=["theme.png"]),
    )
    assert cli._render_theme(initial, "portraits", 1) == 1

    observed = []
    resumed = WorkflowConfig(state_dir=state, seed=999)
    with SubmittedJobQueue(state) as submitted:
        submitted.submit("urgent prompt")
        monkeypatch.setattr(
            cli,
            "_render",
            lambda render_cfg, _runtime=None: (
                observed.append((render_cfg.prompt, render_cfg.seed))
                or SimpleNamespace(paths=["image.png"])
            ),
        )

        assert cli._render_theme(
            resumed,
            "portraits",
            2,
            submitted_jobs=submitted,
        ) == 1

    assert observed == [("urgent prompt", 999), ("theme 101", 101)]
