import json
import io
import os
import sqlite3
import stat
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from PIL import Image
from model_fixtures import write_model_root

from imago import backup, cli, http_api, image_catalog, job_requests, jobs, loaders, recipes, runtime_status, validation, workflow, workflow_config
from imago.identity_references import IdentityReferenceStore
from imago.storage import layout


def config(tmp_path):
    root = write_model_root(tmp_path / "models")
    return workflow_config.WorkflowConfig(model_root=root, loras=[], width=32, height=32, device="cpu", dtype=torch.float32, save=False, run_seedvr2=False, run_blend=False, output_dir=str(tmp_path / "media" / "workspaces" / "owner" / "batch" / "prompts"), job_output_dir=str(tmp_path / "media" / "workspaces" / "owner"))


def draft_base(cfg, name="base.png", color=(0, 0, 0)):
    """A draft's base image in the job output store, and its key."""
    key = f"workspaces/owner/create/2026-12/{name}"
    path = Path(cfg.job_output_dir).parent.parent / key
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color).save(path)
    return path, key


def test_draft_promotion_reuses_base_without_sampling(monkeypatch, tmp_path):
    cfg = config(tmp_path)
    _path, key = draft_base(cfg, color=(73, 73, 73))
    monkeypatch.setattr(workflow, "preflight", lambda cfg: None)
    monkeypatch.setattr(workflow.accel, "tune_backends", lambda: None)
    monkeypatch.setattr(workflow, "_cached_pipeline", lambda *_, **__: pytest.fail("diffusion runtime loaded"))
    seen = []
    def finish(cfg, plan, image, stages, timings, say, width, height):
        seen.append((image, stages))
        return image
    monkeypatch.setattr(workflow, "_run_nondiffusion_enhancements", finish)
    result = workflow.run_workflow(replace(cfg, prompt="same", promote_job_id="old", promote_image=key))
    assert result.image[0, 0, 0, 0].item() == pytest.approx(73 / 255)
    assert seen[0][1]["base"] is seen[0][0]
    assert "load_base" in result.timings


def test_draft_jobs_default_to_jpeg_and_promotion_preserves_seed(tmp_path):
    cfg = config(tmp_path)
    with jobs.SubmittedJobQueue(tmp_path / "state") as queue:
        draft = queue.submit({"prompt":"same", "draft":True, "params":{"seed":123}}, cfg)
        assert draft.config_snapshot["draft"] is True
        assert draft.config_snapshot["extension"] == "jpg"
        assert draft.config_snapshot["run_seedvr2"] is False
        explicit_png = queue.submit(
            {"prompt":"same", "draft":True, "params":{"seed":123}, "output":{"format":"png"}},
            cfg,
        )
        assert explicit_png.config_snapshot["extension"] == "png"
        _path, key = draft_base(cfg, "base.jpg")
        queue.claim_next()
        queue.complete(draft.job_id, [key])
        promoted = queue.submit({"prompt":"same", "promote":draft.job_id, "params":{"seed":123}}, cfg)
        assert promoted.config_snapshot["promote_job_id"] == draft.job_id
        assert promoted.config_snapshot["promote_image"] == key
        assert promoted.config_snapshot["seed"] == 123
        assert promoted.config_snapshot["draft"] is False
        with pytest.raises(job_requests.InvalidJobRequest, match="original seed"):
            queue.submit({"prompt":"same", "promote":draft.job_id, "params":{"seed":124}}, cfg)


def test_running_cancellation_is_stage_bound_and_source_can_pause(tmp_path):
    runtime = runtime_status.RuntimeStatus("source")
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
    media = tmp_path / "media"
    image = Path(cfg.output_dir) / "selected.png"
    image.parent.mkdir(parents=True)
    Image.new("RGB", (32,32)).save(image)
    other = Path(cfg.output_dir) / "not-selected.png"
    Image.new("RGB", (32,32), (9, 9, 9)).save(other)
    key = "workspaces/owner/batch/prompts/selected.png"
    image_id = layout.image_id("workspaces/owner/", "batch/prompts/selected.png")
    catalog = image_catalog.ImageCatalog.on_disk(media, state)
    try:
        assert catalog.favorites.add(image_id, area="workspaces/owner/")
    finally:
        catalog.close()
    with jobs.SubmittedJobQueue(state) as queue:
        job = queue.submit("queued")
        destination = tmp_path / "backup"
        manifest = backup.create_backup(config_path, state, media, destination)
        assert manifest["images"] == [{"id": image_id, "key": key}]
        assert manifest["missing_favorites"] == []
    assert not (destination / "images" / "workspaces" / "owner" / "batch" / "prompts" / "not-selected.png").exists()
    restored = tmp_path / "restored"
    restored_state = restored / "state"
    restored_media = restored / "media"
    backup.restore_backup(destination, restored / "config.toml", restored_state, restored_media)
    assert (restored / "config.toml").read_text() == "test config"
    assert (restored_media / key).read_bytes() == image.read_bytes()
    # The restored image is a favourite again.
    assert (restored_media / "workspaces" / "owner" / ".favorites" / image_id).is_file()
    with jobs.SubmittedJobQueue(restored_state) as queue:
        assert queue.get(job.job_id).prompt == "queued"
    config_path.unlink()
    assert cli.main(["--config", str(config_path), "--restore-backup", str(destination)]) == 0
    assert config_path.read_text() == "test config"


def test_backup_is_private_and_includes_managed_references(tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    config = tmp_path / "config.toml"
    config.write_text("test")
    image = io.BytesIO()
    Image.new("RGB", (8, 8)).save(image, format="PNG")
    reference = IdentityReferenceStore(state).put(image.getvalue(), "image/png")
    with sqlite3.connect(state / ".imago-submitted-job-queue.sqlite3") as db:
        db.execute("CREATE TABLE example (id INTEGER)")
    (state / ".imago-submitted-job-queue.sqlite3").chmod(0o640)
    destination = tmp_path / "backup"
    destination.mkdir(mode=0o755)
    previous = os.umask(0o022)
    try:
        manifest = backup.create_backup(config, state, tmp_path / "media", destination)
    finally:
        os.umask(previous)
    assert manifest["references"] == [reference.reference_id]
    assert stat.S_IMODE(destination.stat().st_mode) == 0o700
    assert stat.S_IMODE((destination / "state").stat().st_mode) == 0o700
    assert stat.S_IMODE((destination / "state" / "identity-references").stat().st_mode) == 0o700
    assert stat.S_IMODE((destination / "state" / ".imago-submitted-job-queue.sqlite3").stat().st_mode) == 0o600
    assert stat.S_IMODE((destination / "config.toml").stat().st_mode) == 0o600
    assert stat.S_IMODE((destination / "manifest.json").stat().st_mode) == 0o600
    assert stat.S_IMODE((destination / "state" / "identity-references" / reference.path.name).stat().st_mode) == 0o600
    restored = tmp_path / "restored-state"
    backup.restore_backup(destination, tmp_path / "restored.toml", restored, tmp_path / "media")
    assert (restored / "identity-references" / reference.path.name).read_bytes() == reference.path.read_bytes()


def test_backup_covers_workflow_templates_and_their_previews(tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    config = tmp_path / "config.toml"
    config.write_text("test")
    (state / "workflow-templates.json").write_text('{"version": 2, "templates": []}')
    preview = state / "workflow-template-previews" / "my-template" / "p-0123abcd-before.webp"
    preview.parent.mkdir(parents=True)
    preview.write_bytes(b"preview bytes")
    # No store writes labels.json; a stray one is not state.
    (state / "labels.json").write_text("{}")
    destination = tmp_path / "backup"

    manifest = backup.create_backup(config, state, tmp_path / "media", destination)

    assert "workflow-templates.json" in manifest["files"]
    assert "labels.json" not in manifest["files"]
    assert manifest["template_previews"] == ["my-template/p-0123abcd-before.webp"]
    restored = tmp_path / "restored-state"
    backup.restore_backup(destination, tmp_path / "restored.toml", restored, tmp_path / "media")
    assert (restored / "workflow-templates.json").read_text() == '{"version": 2, "templates": []}'
    restored_preview = restored / "workflow-template-previews" / "my-template" / "p-0123abcd-before.webp"
    assert restored_preview.read_bytes() == b"preview bytes"


def test_restore_preflights_all_conflicts_before_replacing_state(tmp_path):
    key = "workspaces/owner/batch/prompts/a.png"
    backup_root = tmp_path / "backup"
    (backup_root / "state").mkdir(parents=True)
    (backup_root / "images" / key).parent.mkdir(parents=True)
    (backup_root / "config.toml").write_text("backup config")
    (backup_root / "state" / "recipes.json").write_text("backup state")
    (backup_root / "images" / key).write_bytes(b"backup image")
    (backup_root / "manifest.json").write_text(json.dumps({
        "schema": 2, "files": ["recipes.json"],
        "images": [{"id": layout.image_id("workspaces/owner/", "batch/prompts/a.png"), "key": key}],
    }))
    state = tmp_path / "live-state"
    state.mkdir()
    (state / "recipes.json").write_text("live state")
    config = tmp_path / "live.toml"
    config.write_text("live config")
    media = tmp_path / "live-media"
    (media / key).parent.mkdir(parents=True)
    (media / key).write_bytes(b"live image")
    with pytest.raises(ValueError, match="different existing output"):
        backup.restore_backup(backup_root, config, state, media)
    assert (state / "recipes.json").read_text() == "live state"
    assert config.read_text() == "live config"
    assert (media / key).read_bytes() == b"live image"


def test_restore_rejects_corrupt_references_before_replacing_state(tmp_path):
    backup_root = tmp_path / "backup"
    (backup_root / "state" / "identity-references").mkdir(parents=True)
    (backup_root / "config.toml").write_text("backup config")
    (backup_root / "state" / "recipes.json").write_text("backup state")
    reference = "0" * 32
    (backup_root / "state" / "identity-references" / f"{reference}.png").write_bytes(b"invalid")
    (backup_root / "manifest.json").write_text(json.dumps({
        "schema": 2, "files": ["recipes.json"], "references": [reference],
    }))
    state = tmp_path / "live-state"
    state.mkdir()
    (state / "recipes.json").write_text("live state")
    config = tmp_path / "live.toml"
    config.write_text("live config")
    with pytest.raises(ValueError, match="reference hash"):
        backup.restore_backup(backup_root, config, state, tmp_path / "media")
    assert (state / "recipes.json").read_text() == "live state"
    assert config.read_text() == "live config"


def test_restore_rolls_back_state_and_config_if_commit_fails(tmp_path, monkeypatch):
    backup_root = tmp_path / "backup"
    (backup_root / "state").mkdir(parents=True)
    (backup_root / "config.toml").write_text("backup config")
    (backup_root / "state" / "recipes.json").write_text("backup state")
    (backup_root / "manifest.json").write_text(json.dumps({"schema": 2, "files": ["recipes.json"]}))
    state = tmp_path / "live-state"
    state.mkdir()
    (state / "recipes.json").write_text("live state")
    config = tmp_path / "live.toml"
    config.write_text("live config")
    original = backup.os.replace
    failed = False

    def replace(source, target):
        nonlocal failed
        if target == config and not failed:
            failed = True
            raise OSError("simulated replacement failure")
        return original(source, target)

    monkeypatch.setattr(backup.os, "replace", replace)
    with pytest.raises(OSError, match="simulated replacement failure"):
        backup.restore_backup(backup_root, config, state, tmp_path / "media")
    assert (state / "recipes.json").read_text() == "live state"
    assert config.read_text() == "live config"
    assert not list(state.glob("*.restore-*"))


def test_restore_rolls_back_database_sidecars_on_failure(tmp_path, monkeypatch):
    backup_root = tmp_path / "backup"
    (backup_root / "state").mkdir(parents=True)
    (backup_root / "config.toml").write_text("backup config")
    (backup_root / "state" / ".imago-submitted-job-queue.sqlite3").write_bytes(b"backup database")
    (backup_root / "manifest.json").write_text(json.dumps({"schema": 2, "files": [".imago-submitted-job-queue.sqlite3"]}))
    state = tmp_path / "live-state"
    state.mkdir()
    database = state / ".imago-submitted-job-queue.sqlite3"
    database.write_bytes(b"live database")
    wal = state / ".imago-submitted-job-queue.sqlite3-wal"
    wal.write_bytes(b"live wal")
    config = tmp_path / "live.toml"
    config.write_text("live config")
    original = backup.os.replace
    failed = False

    def replace(source, target):
        nonlocal failed
        if target == config and not failed:
            failed = True
            raise OSError("simulated replacement failure")
        return original(source, target)

    monkeypatch.setattr(backup.os, "replace", replace)
    with pytest.raises(OSError, match="simulated replacement failure"):
        backup.restore_backup(backup_root, config, state, tmp_path / "media")
    assert database.read_bytes() == b"live database"
    assert wal.read_bytes() == b"live wal"
    assert config.read_text() == "live config"


def test_storage_warning_thresholds(tmp_path):
    warning = backup.storage_status([tmp_path], warning_bytes=10**20, critical_bytes=0)
    assert warning[0]["level"] == "warning"
    critical = backup.storage_status([tmp_path], warning_bytes=10**20, critical_bytes=10**20)
    assert critical[0]["level"] == "critical"


def test_recipe_rejects_non_1x_blend_refiner(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    model = Path(cfg.model_root) / "upscale_models" / "4x-invalid.pth"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(b"model")
    monkeypatch.setattr(recipes, "upscale_model_scale", lambda *_: 4)
    store = recipes.RecipeStore(tmp_path / "recipes", initial_config=cfg)
    payload = store.get_default().as_json()
    payload.pop("id")
    payload.pop("created_at")
    payload.pop("updated_at")
    payload["name"] = "invalid refiner"
    payload["enhancement"]["seedvr2"]["enabled"] = True
    payload["enhancement"]["blend"]["enabled"] = True
    payload["enhancement"]["blend"]["refiner_model"] = "4x-invalid.pth"
    with pytest.raises(recipes.InvalidRecipeRequest, match="1x scale"):
        store.create(payload)


def test_enhancement_validation_rejects_non_1x_refiner(tmp_path, monkeypatch):
    cfg = replace(config(tmp_path), run_blend=True, blend_refiner_model_name="4x-invalid.pth")
    monkeypatch.setattr(validation, "_required_model", lambda *args: None)
    monkeypatch.setattr(loaders, "upscale_model_scale", lambda *_: 4)
    with pytest.raises(ValueError, match="1x scale"):
        validation.validate_enhancement_models(cfg)


def test_updating_default_recipe_refreshes_live_modes_and_output_format(tmp_path):
    cfg = config(tmp_path)
    internal = Path(cfg.model_root) / "loras" / "_internal" / "krea2"
    internal.mkdir(parents=True, exist_ok=True)
    for name in (
        "krea2-turbo-distill-4step__v1.1.0.safetensors",
        "krea2-turbo-sda__v1.0.0.safetensors",
    ):
        (internal / name).write_bytes(b"adapter")
    state = tmp_path / "state"
    state.mkdir()
    catalog = image_catalog.ImageCatalog.on_disk(tmp_path / "media", state)
    runtime = runtime_status.RuntimeStatus("source")
    server = http_api.HttpApiServer("127.0.0.1", 0, catalog, runtime, job_config=cfg)
    original = server.recipes.get_default().as_json()
    created = server.recipes.create({
        "name": "Fast WebP",
        "description": "",
        # The Fast workflow takes no prompt adherence.
        "params": {**original["params"], "workflow": "fast", "steps": 4, "prompt_adherence_strength": 0.0},
        "enhancement": original["enhancement"],
        "output": {"subdir": "", "format": "webp"},
    })
    server.defaults_service.select_default_recipe({"recipe_id": created.recipe_id})
    assert cfg.workflow == "fast"
    assert cfg.extension == "webp"
    server.defaults_service.update_recipe(created.recipe_id, {
        "name": "Fast WebP",
        "description": "",
        "params": {**created.settings["params"], "workflow": "explore", "steps": 8},
        "enhancement": created.settings["enhancement"],
        "output": {"subdir": "", "format": "png"},
    })
    assert cfg.workflow == "explore"
    assert cfg.extension == "png"


def test_draft_promotion_strips_default_tiled_redraw_and_uses_default_format(tmp_path):
    cfg = replace(config(tmp_path), run_tiled_redraw=True, run_color_match=True, extension="jpg")
    with jobs.SubmittedJobQueue(tmp_path / "state") as queue:
        draft = queue.submit({"prompt": "same", "draft": True, "params": {"seed": 123}}, cfg)
        _path, key = draft_base(cfg)
        queue.claim_next()
        queue.complete(draft.job_id, [key])
        promoted = queue.submit(
            {"prompt": "same", "promote": draft.job_id, "params": {"seed": 123}},
            cfg,
            default_output=("", "webp"),
        )
        assert promoted.config_snapshot["run_tiled_redraw"] is False
        assert promoted.config_snapshot["run_color_match"] is False
        assert promoted.config_snapshot["extension"] == "webp"
        with pytest.raises(job_requests.InvalidJobRequest, match="tiled redraw"):
            queue.submit(
                {
                    "prompt": "same",
                    "promote": draft.job_id,
                    "params": {"seed": 123},
                    "enhancement": {"preset": "tiled-redraw-seedvr2-blend", "revision": 2},
                },
                cfg,
            )

        # Cross-model refine (explicit independent refiner) + random redraw seed is allowed on promotion
        for rel in (
            "upscale_models/4x-UltraSharpV2_Lite.pth",
            "diffusion_models/z_image/z-image-turbo__bf16.safetensors",
            "text_encoders/qwen3-4b__bf16.safetensors",
            "text_encoders/qwen3-4b.tokenizer.json",
            "vae/flux1-ae__f32.safetensors",
        ):
            asset = Path(cfg.model_root) / rel
            asset.parent.mkdir(parents=True, exist_ok=True)
            asset.write_bytes(b"stub")
        cross_promoted = queue.submit(
            {
                "prompt": "same",
                "promote": draft.job_id,
                "params": {"seed": 123},
                "enhancement": {
                    "preset": "custom",
                    "tiled_redraw": {
                        "enabled": True,
                        "model": "z_image/z-image-turbo__bf16.safetensors",
                        "upscale_by": 1.0,
                        "steps": 9,
                        "denoise": 0.35,
                        "seed": "random",
                    },
                    "color_match": {"enabled": True},
                    "seedvr2": {"enabled": False},
                    "blend": {"enabled": False},
                },
            },
            cfg,
        )
        assert cross_promoted.config_snapshot["run_tiled_redraw"] is True
        assert cross_promoted.config_snapshot["tiled_redraw_model_name"] == "z_image/z-image-turbo__bf16.safetensors"
        assert cross_promoted.config_snapshot["run_color_match"] is True
        assert isinstance(cross_promoted.config_snapshot["tiled_redraw_seed"], int)


def test_event_hub_serializes_concurrent_publish_order():
    import threading
    from imago.events import EventHub

    hub = EventHub()
    sub = hub.subscribe()
    barrier = threading.Barrier(4)

    def worker(worker_id: int) -> None:
        barrier.wait()
        for i in range(25):
            hub.publish("job", {"worker": worker_id, "i": i})

    threads = [threading.Thread(target=worker, args=(w,)) for w in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    ids = []
    while len(ids) < 100:
        batch = sub.drain(timeout=1.0)
        assert batch
        ids.extend(ev.id for ev in batch)
    assert ids == list(range(1, 101))


def test_http_api_rejects_cross_origin_and_simple_csrf_mutations(tmp_path):
    import urllib.error
    import urllib.request

    state = tmp_path / "state"
    state.mkdir(parents=True)
    catalog = image_catalog.ImageCatalog.on_disk(tmp_path / "media", state)
    status = runtime_status.RuntimeStatus("source")
    with http_api.HttpApiServer(
        "127.0.0.1", 0, catalog, status, backfill_thumbnails=False
    ) as server:
        host, port = server.address
        base = f"http://{host}:{port}"
        for path, headers, expected in (
            ("/v1/source/pause", {"Sec-Fetch-Site": "cross-site"}, 403),
            ("/v1/source/pause", {"Origin": "https://evil.example"}, 403),
            ("/v1/source/pause", {"Origin": "null"}, 403),
            (
                "/v1/source/pause",
                {
                    "Sec-Fetch-Site": "same-site",
                    "Origin": "https://other.example.com",
                    "X-Forwarded-Host": "studio.example.com",
                },
                403,
            ),
            ("/v1/source/pause", {"Content-Type": "text/plain"}, 415),
        ):
            req = urllib.request.Request(base + path, method="POST", headers=headers, data=b"")
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(req, timeout=5)
            assert exc.value.code == expected

        # Same-origin mutations behind a local reverse proxy (e.g. Caddy rewriting Host)
        for headers in (
            {
                "Origin": "https://studio.example.com",
                "X-Forwarded-Host": "studio.example.com",
                "Content-Type": "application/json",
            },
            {
                "Origin": "https://studio.example.com",
                "Sec-Fetch-Site": "same-origin",
                "Content-Type": "application/json",
            },
        ):
            req = urllib.request.Request(
                base + "/v1/source/pause", method="POST", headers=headers, data=b""
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                assert resp.status == 200


def test_restore_backup_cli_uses_paths_from_existing_config(tmp_path):
    custom_state = tmp_path / "custom-state"
    custom_media = tmp_path / "custom-media"
    custom_state.mkdir()
    config_path = tmp_path / "imago.toml"
    config_text = f'state-dir = "{custom_state}"\nmedia-dir = "{custom_media}"\n'
    config_path.write_text(config_text, encoding="utf-8")
    (custom_state / "recipes.json").write_text('{"recipes":[]}', encoding="utf-8")
    destination = tmp_path / "backup"
    backup.create_backup(
        config_path,
        custom_state,
        custom_media,
        destination,
    )
    (custom_state / "recipes.json").write_text('{"recipes":["modified"]}', encoding="utf-8")
    assert cli.main(["--config", str(config_path), "--restore-backup", str(destination)]) == 0
    assert (custom_state / "recipes.json").read_text(encoding="utf-8") == '{"recipes":[]}'


def test_fp8_quantize_tiny_fp16_does_not_underflow_to_nan():
    import torch
    from imago.quantization.native_fp8 import _dynamic_per_row_quantize

    tiny = torch.tensor([[1e-4, -2e-4], [0.0, 0.0]], dtype=torch.float16)
    quantized, scale = _dynamic_per_row_quantize(tiny, torch.float8_e4m3fn)
    assert torch.isfinite(quantized.float()).all()
    assert torch.isfinite(scale).all()
    assert (scale > 0).all()


def test_difference_blend_returns_absolute_difference():
    import torch
    from imago.blend import image_blend

    a = torch.full((1, 2, 2, 3), 0.2)
    b = torch.full((1, 2, 2, 3), 0.7)
    out = image_blend(a, b, blend_factor=1.0, blend_mode="difference")
    assert torch.allclose(out, torch.full_like(a, 0.5), atol=1e-5)


def test_catalog_reconcile_keeps_replaced_image_in_the_index(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch" / "prompts"
    state = tmp_path / "state"
    output.mkdir(parents=True)
    state.mkdir(parents=True)
    img_path = output / "sample.png"
    Image.new("RGB", (16, 16), (10, 20, 30)).save(img_path)

    catalog = image_catalog.ImageCatalog.on_disk(tmp_path / "media", state)
    catalog.reconcile(max_age=0.0)
    first_page, _, _total = catalog.search(limit=10)
    assert len(first_page) == 1
    image_id = first_page[0].image_id

    Image.new("RGB", (32, 32), (200, 100, 50)).save(img_path)
    catalog.reconcile(max_age=0.0)
    updated = catalog.get(image_id)
    assert updated is not None
    assert updated.width == 32


def test_seedvr2_video_autoencoder_accepts_assign_flag():
    import inspect
    from imago.seedvr2.vae.attn_video_vae import VideoAutoencoderKL, VideoAutoencoderKLWrapper

    for cls in (VideoAutoencoderKL, VideoAutoencoderKLWrapper):
        params = inspect.signature(cls.load_state_dict).parameters
        assert "assign" in params


def test_a_promoted_draft_keeps_the_prompt_its_model_rendered(monkeypatch, tmp_path):
    """A draft whose model expanded the prompt (a Magic Prompt) records the
    expansion; finishing it keeps that rendered prompt, as an unpromoted
    render would, instead of the user's."""
    cfg = config(tmp_path)
    _path, key = draft_base(cfg)
    monkeypatch.setattr(workflow, "preflight", lambda cfg: None)
    monkeypatch.setattr(workflow.accel, "tune_backends", lambda: None)
    monkeypatch.setattr(
        workflow.metadata, "read_generation_manifest",
        lambda _data: {"prompt": {"positive": "same", "rendered_positive": "an expanded caption"}},
    )
    monkeypatch.setattr(workflow, "_run_nondiffusion_enhancements", lambda cfg, plan, image, *_args: image)
    recorded = {}
    original = workflow._finished_output

    def finished(*args, **kwargs):
        recorded.update(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(workflow, "_finished_output", finished)
    workflow.run_workflow(replace(cfg, prompt="same", promote_job_id="old", promote_image=key))
    assert (recorded["prompt"], recorded["rendered_prompt"]) == ("same", "an expanded caption")


def test_backup_lists_the_files_the_stores_write(tmp_path):
    from imago.workflow_templates import WorkflowTemplateStore

    templates = WorkflowTemplateStore(tmp_path)
    written = {
        recipes.RecipeStore(tmp_path).path.name,
        templates.path.name,
    }
    assert written <= backup.STATE_FILES
    assert templates.preview_root == tmp_path.resolve() / WorkflowTemplateStore.PREVIEW_DIRECTORY
