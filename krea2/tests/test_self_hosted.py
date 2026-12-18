import json
import sqlite3
from dataclasses import replace
from http.client import HTTPConnection
from pathlib import Path

import pytest
import torch
from PIL import Image
from model_fixtures import write_model_root

from krea2pipe import backup, cli, http_api, jobs, workflow


def config(tmp_path):
    root = write_model_root(tmp_path / "models")
    return workflow.WorkflowConfig(model_root=root, loras=[], width=32, height=32, device="cpu", dtype=torch.float32, save=False, run_seedvr2=False, run_blend=False, output_dir=str(tmp_path / "source"), job_output_dir=str(tmp_path / "jobs"))


def test_draft_promotion_reuses_base_without_sampling(monkeypatch, tmp_path):
    cfg = config(tmp_path)
    path = tmp_path / "base.png"
    Image.new("RGB", (32, 32), (73, 73, 73)).save(path)
    monkeypatch.setattr(workflow, "preflight", lambda cfg: None)
    monkeypatch.setattr(workflow.accel, "tune_backends", lambda: None)
    monkeypatch.setattr(workflow, "_cached_pipeline", lambda *_: pytest.fail("diffusion runtime loaded"))
    seen = []
    def finish(cfg, plan, image, stages, timings, say, width, height):
        seen.append((image, stages))
        return image
    monkeypatch.setattr(workflow, "_run_nondiffusion_enhancements", finish)
    result = workflow.run_workflow(replace(cfg, prompt="same", promote_job_id="old", promote_image=str(path)))
    assert result.image[0, 0, 0, 0].item() == pytest.approx(73 / 255)
    assert seen[0][1]["base"] is seen[0][0]
    assert "load_base" in result.timings


def test_draft_jobs_are_lossless_and_promotion_preserves_seed(tmp_path):
    cfg = config(tmp_path)
    with jobs.SubmittedJobQueue(tmp_path / "state") as queue:
        draft = queue.submit({"prompt":"same", "draft":True, "params":{"seed":123}}, cfg)
        assert draft.config_snapshot["draft"] is True
        assert draft.config_snapshot["extension"] == "png"
        assert draft.config_snapshot["run_seedvr2"] is False
        path = Path(cfg.job_output_dir) / "base.png"
        path.parent.mkdir(parents=True)
        Image.new("RGB", (32,32)).save(path)
        queue.claim_next()
        queue.complete(draft.job_id, [str(path)])
        promoted = queue.submit({"prompt":"same", "promote":draft.job_id, "params":{"seed":123}}, cfg)
        assert promoted.config_snapshot["promote_job_id"] == draft.job_id
        assert promoted.config_snapshot["promote_image"] == str(path)
        assert promoted.config_snapshot["seed"] == 123
        assert promoted.config_snapshot["draft"] is False
        with pytest.raises(jobs.InvalidJobRequest, match="original seed"):
            queue.submit({"prompt":"same", "promote":draft.job_id, "params":{"seed":124}}, cfg)


def test_running_cancellation_is_stage_bound_and_source_can_pause(tmp_path):
    runtime = http_api.RuntimeStatus("source")
    runtime.begin({"source":"submitted", "job_id":"job"})
    assert runtime.request_cancel("job")
    assert runtime.cancel_requested("job")
    runtime.pause_source(True)
    assert runtime.snapshot()["source_paused"] is True
    runtime.cancelled()
    assert runtime.snapshot()["state"] == "idle"
    assert not runtime.cancel_requested("job")
    with jobs.SubmittedJobQueue(tmp_path) as queue:
        job = queue.submit("same")
        queue.claim_next()
        assert queue.request_cancel(job.job_id)
        assert queue.cancel_requested(job.job_id)
        assert queue.cancel_running(job.job_id).state == "cancelled"
        assert queue.counts()["running"] == 0
        another = queue.submit("restart")
        queue.claim_next()
        assert queue.request_cancel(another.job_id)
        assert queue.recover_running() == 0
        with pytest.raises(jobs.JobNotFoundError): queue.get(another.job_id)


def test_backup_restores_consistent_state_and_selected_images(tmp_path):
    cfg = config(tmp_path)
    state = tmp_path / "state"
    state.mkdir()
    config_path = tmp_path / "config.toml"
    config_path.write_text("test config")
    (state / "recipes.json").write_text('{"recipes":[]}')
    image = Path(cfg.output_dir) / "selected.png"
    image.parent.mkdir(parents=True)
    Image.new("RGB", (32,32)).save(image)
    image_id = http_api.ImageCatalog._image_id("selected.png")
    (state / "favorites.json").write_text(json.dumps({"favorites":[{"id":image_id,"path":"selected.png"}]}))
    with jobs.SubmittedJobQueue(state) as queue:
        job = queue.submit("queued")
        destination = tmp_path / "backup"
        manifest = backup.create_backup(config_path, state, {"source":cfg.output_dir}, destination)
        assert manifest["images"][0]["id"] == image_id
    restored = tmp_path / "restored"
    restored_state = restored / "state"
    restored_image = restored / "source"
    backup.restore_backup(destination, restored / "config.toml", restored_state, {"source":restored_image})
    assert (restored / "config.toml").read_text() == "test config"
    assert (restored_image / "selected.png").read_bytes() == image.read_bytes()
    with jobs.SubmittedJobQueue(restored_state) as queue:
        assert queue.get(job.job_id).prompt == "queued"
    config_path.unlink()
    assert cli.main(["--config", str(config_path), "--restore-backup", str(destination)]) == 0
    assert config_path.read_text() == "test config"


def test_storage_warning_thresholds(tmp_path):
    warning = backup.storage_status([tmp_path], warning_bytes=10**20, critical_bytes=0)
    assert warning[0]["level"] == "warning"
    critical = backup.storage_status([tmp_path], warning_bytes=10**20, critical_bytes=10**20)
    assert critical[0]["level"] == "critical"
