

def test_random_item_seeds_follow_the_base_seed():
    from imago.workflow_runs import _resolve_item_seed

    first = [_resolve_item_seed("random", 1234, index) for index in range(4)]
    assert first == [_resolve_item_seed("random", 1234, index) for index in range(4)]
    assert len(set(first)) == 4
    assert first != [_resolve_item_seed("random", 1235, index) for index in range(4)]


def test_a_cancelled_job_reads_as_cancelled_in_the_run_that_queued_it(tmp_path):
    from imago.workflow_runs import WORKFLOW_RUN_STORE_VERSION, WorkflowRunStore

    store = WorkflowRunStore(tmp_path)
    run_id, job_id = "a" * 32, "b" * 32
    store.create({
        "schema": WORKFLOW_RUN_STORE_VERSION, "id": run_id, "created_at": "2026-12-24T00:00:00Z",
        "items": [{"job_id": job_id}, {"job_id": "c" * 32}],
    })

    assert not store.mark_cancelled(job_id, f"edits/{run_id}")
    assert not store.mark_cancelled(job_id, f"workflows/{'d' * 32}")
    assert store.mark_cancelled(job_id, f"workflows/{run_id}/shot-1")
    assert [item.get("cancelled") for item in store.get(run_id)["items"]] == [True, None]
