from contextlib import nullcontext
from dataclasses import replace
from http.client import HTTPConnection
import json
import time
from types import SimpleNamespace

import pytest
import torch

from imago import batch, http_api, image_catalog, jobs, performance, render_loops, runtime_status, workflow, workflow_config
from imago.backends.krea2 import Krea2Backend
from imago.backends.krea2.pipeline import _components
from model_fixtures import krea2_models
from imago.components import ComponentCache
from imago.residency import HostTier, ResidencyManager


def test_stage_timings_keep_inclusive_and_exclusive_without_double_counting():
    timings = performance.StageTimings()
    with timings.stage("base_sample"):
        with timings.stage("sampling"):
            timings.add("sampling", 3)
            timings.add("sampling", 2, cuda=True)
        with timings.stage("decode"):
            timings.add("decode", 2)
            timings.add("decode", 1, cuda=True)
        timings.add("base_sample", 7)
        timings.add("base_sample", 4, cuda=True)
    with timings.stage("base_sample"):
        with timings.stage("sampling"):
            timings.add("sampling", 1)
        timings.add("base_sample", 2)
    timings["save"] = 2
    assert timings["base_sample"] == 9
    assert timings["base_sample_exclusive"] == 3
    assert timings["sampling"] == 4
    assert timings["decode"] == 2
    assert timings["base_sample_cuda"] == 4
    assert timings["base_sample_cuda_exclusive"] == 1
    assert performance.elapsed_total(timings) == 11


def test_cuda_span_waits_for_the_requested_device(monkeypatch):
    calls = []

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing
            calls.append("create")

        def record(self, stream):
            assert stream == "stream"
            calls.append("record")

        def synchronize(self):
            calls.append("sync")

        def elapsed_time(self, _end):
            calls.append("elapsed")
            return 1250

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda _device: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: "stream")
    monkeypatch.setattr(torch.cuda, "Event", Event)
    span = performance.CudaSpan(torch.device("cuda:1"))
    assert span.finish() == 1.25
    assert calls == ["create", "create", "record", "record", "sync", "elapsed"]
    assert performance.CudaSpan(torch.device("cpu")).finish() is None


def test_stage_failure_keeps_original_exception_and_reports_wall_time(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    timings = performance.StageTimings()
    with pytest.raises(ValueError, match="original"):
        with workflow._stage(timings, "sampling", workflow_config.WorkflowConfig(device="cpu"), 32, 32):
            raise ValueError("original")
    assert timings["sampling"] >= 0


def test_performance_recorder_bounds_history_and_reports_quantiles():
    recorder = performance.PerformanceRecorder(max_samples=3, max_recent=2)
    for value in (1, 2, 3, 4):
        recorder.record("stage", "sampling", value, model="krea")
    assert recorder.snapshot() == {
        "groups": [{"kind": "stage", "name": "sampling", "model": "krea", "count": 3,
                    "p50_seconds": 3, "p95_seconds": 4, "max_seconds": 4}],
        "recent": [{"kind": "stage", "name": "sampling", "model": "krea", "seconds": 3},
                   {"kind": "stage", "name": "sampling", "model": "krea", "seconds": 4}],
    }
    with pytest.raises(ValueError, match="failure"):
        with recorder.measure("model_load", "krea2:dit", model="krea"):
            raise ValueError("failure")
    assert recorder.snapshot()["recent"][-1]["outcome"] == "failed"
    with pytest.raises(ValueError, match="finite"):
        recorder.record("stage", "sampling", float("nan"))


def test_eta_ignores_failed_stages_and_keeps_busy_groups():
    recorder = performance.PerformanceRecorder()
    tags = {"clock": "wall", "model": "m", "width": 64, "height": 64, "batch": 1}
    recorder.record("stage", "base_sample", 10.0, **tags)
    recorder.record("stage", "base_sample", 0.1, outcome="failed", **tags)
    assert recorder.estimate("m", 64, 64) == 10.0
    # Groups are bounded by use: one recorded again survives a flood of new ones.
    for index in range(200):
        recorder.record("other", f"group-{index}", 1.0)
        recorder.record("stage", "base_sample", 10.0, **tags)
    assert recorder.estimate("m", 64, 64) == 10.0


def test_equivalent_model_paths_reuse_the_runtime():
    from imago.backends.configuration import RuntimeEnvironment, adapter_path

    lora = "krea2/image-controls/loraholic-nsfw-helper-slider__v1.0.0.safetensors"
    first = RuntimeEnvironment("/data/ComfyUI/models/../models", "cpu")
    second = RuntimeEnvironment("/data/ComfyUI/models", "cpu")
    assert adapter_path(first, lora) == adapter_path(second, lora)
    models = [
        krea2_models("/data/ComfyUI/models", loras=[(lora, .5)]),
        krea2_models("/data/ComfyUI/models", loras=[(lora, .5)]),
    ]
    assert models[0] == models[1]
    assert _components("krea2", models[0])["dit"] == _components("krea2", models[1])["dit"]


def test_krea_model_switch_records_reuse_and_lora_changes(monkeypatch):
    recorder = performance.PerformanceRecorder()
    monkeypatch.setattr(performance, "PERFORMANCE", recorder)
    backend = Krea2Backend(components=ComponentCache(ResidencyManager(), HostTier(budget_bytes=0)))
    cfg = workflow_config.WorkflowConfig(device="cpu", dtype=torch.float32, loras=[], save=False)
    first = backend.runtime(cfg)
    first.install("dit", (torch.nn.Linear(1, 1), {}))
    second = backend.runtime(replace(cfg, loras=[("style.safetensors", 0.5)]))
    assert second is not first
    assert second.loaded("dit") is None
    third = backend.runtime(replace(cfg, loras=[("style.safetensors", 0.5)], steps=12))
    assert third is second
    events = recorder.snapshot()["recent"]
    # The DiT carries the LoRAs; the encoder and VAEs are reused.
    assert events[-1]["reused"] == "text_encoder,vae"
    assert events[-1]["kind"] == "model_switch"


def test_source_queue_records_dispatch_age_for_new_rows(tmp_path, monkeypatch):
    source = tmp_path / "prompts.txt"
    source.write_text("first\n")
    recorder = performance.PerformanceRecorder()
    monkeypatch.setattr(performance, "PERFORMANCE", recorder)
    monkeypatch.setattr(render_loops, "render", lambda cfg, _runtime=None: SimpleNamespace(paths=["output.png"], timings={}, output_future=None))
    with batch.SourceQueue(source, tmp_path / "state") as queue:
        queue.reconcile()
        assert queue.next_pending().queued_at is not None
        with queue._db:
            queue._db.execute("UPDATE source_prompts SET queued_at=?", (int(time.time()) - 10,))
        assert render_loops._render_pending(workflow_config.WorkflowConfig(), queue, max_prompts=1) == 1
    event = recorder.snapshot()["recent"][-1]
    assert event["kind"] == "queue_wait" and event["name"] == "source"
    assert event["seconds"] >= 9


def test_submitted_queue_records_time_between_creation_and_claim(tmp_path, monkeypatch):
    recorder = performance.PerformanceRecorder()
    monkeypatch.setattr(performance, "PERFORMANCE", recorder)
    monkeypatch.setattr(render_loops, "render", lambda cfg, runtime: SimpleNamespace(paths=["output.png"], timings={}, output_future=None))
    with jobs.SubmittedJobQueue(tmp_path) as queue:
        monkeypatch.setattr(queue, "_now", lambda: 1000)
        queue.submit("first")
        monkeypatch.setattr(queue, "_now", lambda: 3500)
        assert render_loops._render_next_submitted(workflow_config.WorkflowConfig(), queue)
    assert recorder.snapshot()["recent"] == [{"kind": "queue_wait", "name": "submitted", "seconds": 2.5}]


def test_performance_http_endpoint_is_read_only_and_bounded(tmp_path, monkeypatch):
    recorder = performance.PerformanceRecorder()
    recorder.record("queue_wait", "submitted", 2.5)
    monkeypatch.setattr(performance, "PERFORMANCE", recorder)
    with http_api.HttpApiServer("127.0.0.1", 0, image_catalog.ImageCatalog.on_disk(tmp_path / "media", tmp_path / "state"), runtime_status.RuntimeStatus("source"), backfill_thumbnails=False) as api:
        connection = HTTPConnection(*api.address, timeout=5)
        connection.request("GET", "/v1/performance")
        response = connection.getresponse()
        assert response.status == 200
        payload = json.loads(response.read())
        assert payload["recent"] == [{"kind": "queue_wait", "name": "submitted", "seconds": 2.5}]
        connection.request("GET", "/v1/performance?unknown=1")
        assert connection.getresponse().status == 400
        connection.close()


def test_memory_endpoint_reports_residency_host_memory_and_component_traffic(tmp_path):
    with http_api.HttpApiServer("127.0.0.1", 0, image_catalog.ImageCatalog.on_disk(tmp_path / "media", tmp_path / "state"), runtime_status.RuntimeStatus("source"), backfill_thumbnails=False) as api:
        connection = HTTPConnection(*api.address, timeout=5)
        connection.request("GET", "/v1/memory")
        response = connection.getresponse()
        assert response.status == 200
        payload = json.loads(response.read())
        assert {"resident", "admission", "host"} <= payload["residency"].keys()
        assert {"loaded", "resident_hits", "host_restores", "loads"} <= payload["components"].keys()
        connection.request("GET", "/v1/memory?unknown=1")
        assert connection.getresponse().status == 400
        connection.close()


def test_a_submitted_job_tells_residency_what_the_queued_next_job_needs(tmp_path, monkeypatch):
    planned = []
    monkeypatch.setattr(render_loops.RESIDENCY, "plan_next_job", planned.append)
    monkeypatch.setattr(render_loops, "job_owners", lambda cfg: frozenset({f"owner-of:{cfg.prompt}"}))
    monkeypatch.setattr(render_loops, "render", lambda cfg, _runtime=None: SimpleNamespace(paths=["output.png"], timings={}, output_future=None))
    with jobs.SubmittedJobQueue(tmp_path) as queue:
        queue.submit("first")
        queue.submit("second")
        assert queue.peek_next().prompt == "first"
        assert render_loops._render_next_submitted(workflow_config.WorkflowConfig(), queue)
        assert render_loops._render_next_submitted(workflow_config.WorkflowConfig(), queue)
    assert planned == [frozenset({"owner-of:second"}), None]


def test_stage_timer_tags_samples_so_the_eta_skips_failed_stages(monkeypatch):
    recorder = performance.PerformanceRecorder()
    monkeypatch.setattr(performance, "PERFORMANCE", recorder)
    tags = {"model": "m", "width": 64, "height": 64, "batch": 1}
    with workflow._Timer({}, "base_sample", **tags):
        pass
    with pytest.raises(RuntimeError, match="interrupted"):
        with workflow._Timer({}, "base_sample", **tags):
            raise RuntimeError("interrupted")
    succeeded, failed = recorder.snapshot()["recent"]
    assert (succeeded["outcome"], failed["outcome"]) == ("succeeded", "failed")
    assert recorder.estimate("m", 64, 64) == succeeded["seconds"]
