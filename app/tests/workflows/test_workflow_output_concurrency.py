from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event, Lock, Thread

import torch
import pytest
from PIL import Image

from imago import batch, image_output, render_loops, runtime_status, workflow, workflow_config
from imago.storage.disk import DiskBlobStore


def _batch_dir(tmp_path, name="prompts"):
    """A batch directory in a media-dir below ``tmp_path``; its renders' keys
    are relative to ``tmp_path / "media"``."""
    return tmp_path / "media" / "workspaces" / "owner" / "batch" / name


def test_cpu_saves_serialize_without_blocking_the_next_inference(monkeypatch, tmp_path):
    encoding = Event()
    release = Event()
    second_save_waiting = Event()
    second_inference = Event()

    class ObservedLock:
        def __init__(self):
            self.lock = Lock()

        def __enter__(self):
            if encoding.is_set():
                second_save_waiting.set()
            self.lock.acquire()

        def __exit__(self, *args):
            self.lock.release()

    monkeypatch.setattr(workflow, "_OUTPUT_LOCK", ObservedLock())
    monkeypatch.setattr(workflow, "preflight", lambda cfg: None)

    def infer(cfg, progress, *, inputs):
        if cfg.prompt == "second":
            second_inference.set()
        image = torch.full((1, 2, 2, 3), float(cfg.prompt == "second"))
        result = workflow.WorkflowResult(image, cfg.prompt, 2, 2)
        return workflow._WorkflowOutput(
            result,
            cfg,
            workflow.resolve_execution_plan(cfg),
            {},
            cfg.prompt,
        )

    monkeypatch.setattr(workflow, "_run_workflow", infer)
    original_convert = image_output.tensor_to_pil

    def convert(image, index=0):
        if not encoding.is_set():
            encoding.set()
            assert release.wait(10)
        return original_convert(image, index)

    monkeypatch.setattr(image_output, "tensor_to_pil", convert)
    cfg = workflow_config.WorkflowConfig(
        prompt="first", width=8, height=8, device="cpu",
        output_dir=str(_batch_dir(tmp_path)), filename="same", subdir="", extension="png",
        save=True, save_intermediates=False,
    )
    media = tmp_path / "media"
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(workflow.run_workflow, cfg)
        try:
            assert encoding.wait(10)
            second = pool.submit(workflow.run_workflow, replace(cfg, prompt="second"))
            assert second_inference.wait(10)
            assert second_save_waiting.wait(10)
        finally:
            release.set()
        first_result, second_result = first.result(), second.result()

    assert first_result.paths != second_result.paths
    with Image.open(media / first_result.paths[0]) as image:
        assert image.getpixel((0, 0)) == (0, 0, 0)
    with Image.open(media / second_result.paths[0]) as image:
        assert image.getpixel((0, 0)) == (255, 255, 255)


def test_service_writer_overlaps_next_inference_and_bounds_pending_saves(monkeypatch, tmp_path):
    saving = Event()
    release = Event()
    inferred = Event()
    monkeypatch.setattr(workflow, "preflight", lambda cfg: None)

    def infer(cfg, progress, *, inputs):
        if cfg.prompt == "second":
            assert saving.is_set()
            inferred.set()
        image = torch.zeros(1, 2, 2, 3)
        result = workflow.WorkflowResult(image, cfg.prompt, 2, 2)
        return workflow._WorkflowOutput(result, cfg, workflow.resolve_execution_plan(cfg), {}, cfg.prompt)

    monkeypatch.setattr(workflow, "_run_workflow", infer)
    original = image_output.tensor_to_pil

    def convert(image, index=0):
        if not saving.is_set():
            saving.set()
            assert release.wait(10)
        return original(image, index)

    monkeypatch.setattr(image_output, "tensor_to_pil", convert)
    cfg = workflow_config.WorkflowConfig(prompt="first", width=8, height=8, device="cpu", output_dir=str(_batch_dir(tmp_path)), filename="same", subdir="", save=True, save_intermediates=False)
    with workflow.OutputWriter() as writer:
        first = workflow.run_workflow(cfg, output_writer=writer)
        assert saving.wait(10)
        assert not first.paths
        def unblock():
            assert inferred.wait(10)
            release.set()
        thread = Thread(target=unblock)
        thread.start()
        try:
            second = workflow.run_workflow(replace(cfg, prompt="second"), output_writer=writer)
        finally:
            release.set()
            thread.join(10)
        first.output_future.result(10)
        second.output_future.result(10)
        assert first.paths != second.paths
        assert all(key.startswith("workspaces/owner/batch/prompts/") for key in first.paths + second.paths)
        assert all((tmp_path / "media" / key).is_file() for key in first.paths + second.paths)


def test_sync_and_async_saving_preserve_fixed_seed_pixels(monkeypatch, tmp_path):
    monkeypatch.setattr(workflow, "preflight", lambda cfg: None)

    def infer(cfg, progress, *, inputs):
        image = torch.full((1, 2, 2, 3), (cfg.seed % 256) / 255)
        result = workflow.WorkflowResult(image, cfg.prompt, 2, 2, seed=cfg.seed)
        return workflow._WorkflowOutput(result, cfg, workflow.resolve_execution_plan(cfg), {}, cfg.prompt)

    monkeypatch.setattr(workflow, "_run_workflow", infer)
    cfg = workflow_config.WorkflowConfig(prompt="same", seed=73, width=8, height=8, device="cpu", output_dir=str(_batch_dir(tmp_path, "sync")), filename="same", subdir="", save=True, save_intermediates=False)
    direct = workflow.run_workflow(cfg)
    with workflow.OutputWriter() as writer:
        queued = workflow.run_workflow(replace(cfg, output_dir=str(_batch_dir(tmp_path, "async"))), output_writer=writer)
        queued.output_future.result(10)
    media = tmp_path / "media"
    with Image.open(media / direct.paths[0]) as first, Image.open(media / queued.paths[0]) as second:
        assert first.tobytes() == second.tobytes()
        assert first.getpixel((0, 0)) == (73, 73, 73)


def test_source_skips_inflight_save_and_marks_only_after_disk(monkeypatch, tmp_path):
    source = tmp_path / "prompts.txt"
    source.write_text("first\nsecond\n")
    saving = Event()
    release = Event()
    inferred = []
    monkeypatch.setattr(workflow, "preflight", lambda cfg: None)

    def infer(cfg, progress, *, inputs):
        inferred.append(cfg.prompt)
        image = torch.zeros(1, 2, 2, 3)
        result = workflow.WorkflowResult(image, cfg.prompt, 2, 2)
        return workflow._WorkflowOutput(result, cfg, workflow.resolve_execution_plan(cfg), {}, cfg.prompt)

    monkeypatch.setattr(workflow, "_run_workflow", infer)
    original = image_output.tensor_to_pil

    def convert(image, index=0):
        if not saving.is_set():
            saving.set()
            assert release.wait(10)
        return original(image, index)

    monkeypatch.setattr(image_output, "tensor_to_pil", convert)
    cfg = workflow_config.WorkflowConfig(width=8, height=8, device="cpu", output_dir=str(_batch_dir(tmp_path)), filename="image", subdir="", save=True, save_intermediates=False)
    runtime = runtime_status.RuntimeStatus("source")
    with batch.SourceQueue(source, tmp_path / "state") as queue, workflow.OutputWriter() as writer:
        runtime.output_writer = writer
        queue.reconcile()
        assert render_loops._render_pending(cfg, queue, runtime=runtime, max_prompts=1) == 1
        assert saving.wait(10)
        assert queue.counts() == (2, 0, 2)
        assert writer.pending_sources
        assert queue.next_pending(exclude=writer.pending_sources).text == "second"
        release.set()
        writer.wait()
        assert render_loops._render_pending(cfg, queue, runtime=runtime, max_prompts=1) == 1
        writer.wait()
        assert inferred == ["first", "second"]
        assert queue.counts() == (2, 2, 0)


def test_source_save_failure_remains_pending_and_stops_worker(monkeypatch, tmp_path):
    source = tmp_path / "prompts.txt"
    source.write_text("first\n")
    monkeypatch.setattr(workflow, "preflight", lambda cfg: None)
    def infer(cfg, progress, *, inputs):
        image = torch.zeros(1, 2, 2, 3)
        result = workflow.WorkflowResult(image, cfg.prompt, 2, 2)
        return workflow._WorkflowOutput(result, cfg, workflow.resolve_execution_plan(cfg), {}, cfg.prompt)
    monkeypatch.setattr(workflow, "_run_workflow", infer)
    def fail(output):
        raise OSError("disk unavailable")
    monkeypatch.setattr(workflow, "_save_workflow", fail)
    runtime = runtime_status.RuntimeStatus("source")
    stop = Event()
    cfg = workflow_config.WorkflowConfig(width=8, height=8, device="cpu", save=True)
    with batch.SourceQueue(source, tmp_path / "state") as queue, workflow.OutputWriter() as writer:
        runtime.output_writer = writer
        queue.reconcile()
        assert render_loops._render_pending(cfg, queue, runtime=runtime, max_prompts=1, stop_event=stop) == 1
        with __import__("pytest").raises(OSError, match="disk unavailable"):
            writer.wait()
        assert stop.wait(5)
        assert queue.counts() == (1, 0, 1)
        assert runtime.snapshot()["state"] == "degraded"


def test_late_output_does_not_clear_current_runtime():
    runtime = runtime_status.RuntimeStatus("source")
    events = []
    runtime.set_observer(lambda event, payload: events.append((event, payload)))
    runtime.begin({"job_id": "first"})
    first = runtime.current_token()
    runtime.begin({"job_id": "second"})
    runtime.finish_output(["first.png"], first)
    assert runtime.snapshot()["state"] == "running"
    assert runtime.snapshot()["current"] == {"job_id": "second"}
    assert runtime.snapshot()["last_outputs"] == ["first.png"]
    assert events[-1][0] == "outputs"
    runtime.finish_output(["second.png"], runtime.current_token())
    assert runtime.snapshot()["state"] == "idle"
    assert events[-1][0] == "completed"


def test_output_writer_retains_multiple_concurrent_source_reservations(tmp_path):
    source = tmp_path / "prompts.txt"
    source.write_text("first\nsecond\nthird\n")
    with batch.SourceQueue(source, tmp_path / "state") as queue, workflow.OutputWriter() as writer:
        queue.reconcile()
        first = queue.next_pending()
        assert first is not None
        writer.reserve_source(first.identifier)
        second = queue.next_pending(exclude=writer.pending_sources)
        assert second is not None and second.text == "second"
        writer.reserve_source(second.identifier)
        third = queue.next_pending(exclude=writer.pending_sources)
        assert third is not None and third.text == "third"
        writer.release_source(first.identifier)
        assert first.identifier not in writer.pending_sources
        assert second.identifier in writer.pending_sources
        writer.release_source(second.identifier)
        assert not writer.pending_sources


def test_saves_that_pick_the_same_name_never_overwrite_each_other(tmp_path, monkeypatch):
    # Every saver sees the name free, as racing savers would: only the
    # store's write-once commit keeps them apart.
    class RacingPath(type(Path())):
        def exists(self, *args, **kwargs):
            return False

        def is_symlink(self):
            return False

    target_path = DiskBlobStore._target_path
    monkeypatch.setattr(
        DiskBlobStore, "_target_path", lambda self, key: RacingPath(target_path(self, key)),
    )
    output_dir = _batch_dir(tmp_path)
    first = image_output.save_image_batch(
        torch.zeros(1, 8, 8, 3), str(output_dir), filename="same", extension="png",
    )
    second = image_output.save_image_batch(
        torch.ones(1, 8, 8, 3), str(output_dir), filename="same", extension="png",
    )
    assert first == ["workspaces/owner/batch/prompts/same.png"]
    assert second == ["workspaces/owner/batch/prompts/same_01.png"]
    with Image.open(tmp_path / "media" / first[0]) as image:
        assert image.getpixel((0, 0)) == (0, 0, 0)
    with Image.open(tmp_path / "media" / second[0]) as image:
        assert image.getpixel((0, 0)) == (255, 255, 255)
    assert sorted(path.name for path in output_dir.iterdir()) == ["same.png", "same_01.png"]


def test_a_failed_batch_save_leaves_no_partial_outputs(tmp_path, monkeypatch):
    convert = image_output.tensor_to_pil

    def fail_second(image, index=0):
        if index == 1:
            raise OSError("disk full")
        return convert(image, index)

    monkeypatch.setattr(image_output, "tensor_to_pil", fail_second)
    try:
        image_output.save_image_batch(torch.zeros(2, 8, 8, 3), str(_batch_dir(tmp_path)), filename="batch", extension="jpg")
    except OSError as exc:
        assert "disk full" in str(exc)
    else:
        raise AssertionError("the save should have failed")
    assert not [path for path in tmp_path.rglob("*") if path.is_file()]


def test_metadata_the_gallery_could_not_read_fails_before_writing(tmp_path, monkeypatch):
    from PIL import PngImagePlugin

    monkeypatch.setattr(PngImagePlugin, "MAX_TEXT_CHUNK", 64)
    manifest = {"schema": "imago.generation", "prompt": {"positive": "x" * 200}}
    try:
        image_output.save_image_batch(
            torch.zeros(1, 8, 8, 3), str(_batch_dir(tmp_path)), filename="big", extension="png",
            generation_manifest=manifest,
        )
    except ValueError as exc:
        assert "PNG text limit" in str(exc)
    else:
        raise AssertionError("the save should have failed")
    assert not [path for path in tmp_path.rglob("*") if path.is_file()]


def test_a_failed_intermediate_save_removes_every_file_the_render_wrote(monkeypatch, tmp_path):
    cfg = workflow_config.WorkflowConfig(
        prompt="p", width=8, height=8, device="cpu",
        output_dir=str(_batch_dir(tmp_path)), filename="render", subdir="", extension="png",
        save=True, save_intermediates=True,
    )
    result = workflow.WorkflowResult(torch.zeros(1, 2, 2, 3), "p", 2, 2)
    result.stages = {"base": torch.ones(1, 2, 2, 3), "refined": torch.full((1, 2, 2, 3), 0.5)}
    original = image_output.save_image_batch
    stages = []

    def save(image, *args, **kwargs):
        stages.append(kwargs["image_stage"])
        if kwargs["image_stage"] == "refined":
            raise OSError("disk full")
        return original(image, *args, **kwargs)

    monkeypatch.setattr(image_output, "save_image_batch", save)
    output = workflow._WorkflowOutput(result, cfg, workflow.resolve_execution_plan(cfg), {}, "p")
    with pytest.raises(OSError, match="disk full"):
        workflow._save_workflow(output)
    assert stages == ["final", "base", "refined"]
    assert not [path for path in tmp_path.rglob("*") if path.is_file()]
    assert result.paths == []
