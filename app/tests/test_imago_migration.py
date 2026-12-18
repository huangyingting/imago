import importlib.util
import json
import sqlite3
import struct
import subprocess
import zlib
import piexif
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
from PIL.PngImagePlugin import PngInfo
import pytest


MODULE = Path(__file__).parents[1] / "deploy" / "migrate-imago.py"
spec = importlib.util.spec_from_file_location("migrate_imago", MODULE)
migration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(migration)


def args(tmp_path, **overrides):
    values = dict(source=tmp_path / "old", target=tmp_path / "new", training_source=tmp_path / "old-training", training_target=tmp_path / "new-training", checkout_source=tmp_path / "old-checkout", checkout_target=tmp_path / "new-checkout", queue_state_source=tmp_path / "old-queue", queue_state_target=tmp_path / "new-queue", model_root=tmp_path / "models", source_patterns=[], training_config=None, training_python=Path("/usr/bin/python3"), start_training_service=False, skip_service=True, skip_images=False, dry_run=False)
    values.update(overrides)
    return SimpleNamespace(**values)


def legacy_service(tmp_path, monkeypatch):
    unit_dir = tmp_path / "systemd"
    unit_dir.mkdir()
    unit = unit_dir / "krea2pipe.service"
    unit.write_text("legacy service")
    driver = tmp_path / "libexec" / "krea2pipe-service"
    driver.parent.mkdir()
    driver.write_text("legacy driver")
    monkeypatch.setattr(migration, "SYSTEMD_DIRECTORY", unit_dir)
    monkeypatch.setattr(migration, "LEGACY_SERVICE_DRIVER", driver)
    return unit, driver


def fake_systemctl(monkeypatch, *, active=4):
    calls = []
    def run(command, check):
        calls.append(command)
        assert command[0] == "systemctl"
        status = active if command[1] == "is-active" and command[-1] == migration.LEGACY_SERVICE else 4 if command[1] == "is-active" else 0
        return subprocess.CompletedProcess(command, status)
    monkeypatch.setattr(migration.subprocess, "run", run)
    return calls


def test_migration_moves_state_config_prompts_and_sidecars(tmp_path):
    options = args(tmp_path)
    options.source.mkdir()
    (options.source / "krea2pipe.toml").write_text(f'root = "{options.source}"\n')
    state = options.source / "state"
    state.mkdir()
    (state / ".krea2pipe-idle-generation.json").write_text(json.dumps({"schema":2,"queue_database":".krea2pipe-idle-job-queue.sqlite3"}))
    database = state / ".krea2pipe-submitted-job-queue.sqlite3"
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE example (id INTEGER)")
        db.execute("INSERT INTO example VALUES (1)")
    prompts = options.source / "prompts"
    prompts.mkdir()
    (prompts / "a.txt").write_text("# krea2-profile: fast@1\nhello\n")
    loras = options.model_root / "loras" / "styles"
    loras.mkdir(parents=True)
    (loras / ".krea2-collection.json").write_text("{}")
    migration.migrate(options)
    assert not options.source.exists()
    assert (options.target / "imago.toml").read_text() == f'root = "{options.target}"\n'
    assert (options.target / "state" / ".imago-submitted-job-queue.sqlite3").exists()
    assert json.loads((options.target / "state" / ".imago-idle-generation.json").read_text())["queue_database"] == ".imago-idle-job-queue.sqlite3"
    assert (options.target / "prompts" / "a.txt").read_text().startswith("# imago-profile")
    assert (loras / ".imago-collection.json").exists()
    migration.migrate(options)


def test_migration_retires_legacy_service_and_is_repeatable(tmp_path, monkeypatch):
    options = args(tmp_path, skip_service=False)
    options.source.mkdir()
    unit, driver = legacy_service(tmp_path, monkeypatch)
    unrelated = unit.parent / "other.service"
    unrelated.write_text("other")
    calls = fake_systemctl(monkeypatch)
    migration.migrate(options)
    assert not unit.exists() and not driver.exists()
    assert unrelated.read_text() == "other"
    assert calls == [
        ["systemctl", "disable", "--now", "krea2pipe.service"],
        ["systemctl", "is-active", "--quiet", "lora-training.service"],
        ["systemctl", "is-active", "--quiet", "krea2-queue-stop.timer"],
        ["systemctl", "daemon-reload"],
    ]
    migration.migrate(options)
    assert calls[-3:] == [
        ["systemctl", "is-active", "--quiet", "krea2pipe.service"],
        ["systemctl", "is-active", "--quiet", "lora-training.service"],
        ["systemctl", "is-active", "--quiet", "krea2-queue-stop.timer"],
    ]
    assert len(calls) == 7


def test_migration_retires_service_after_data_was_already_moved(tmp_path, monkeypatch):
    options = args(tmp_path, skip_service=False)
    options.target.mkdir()
    unit, driver = legacy_service(tmp_path, monkeypatch)
    calls = fake_systemctl(monkeypatch)
    migration.migrate(options)
    assert not unit.exists() and not driver.exists()
    assert calls == [
        ["systemctl", "disable", "--now", "krea2pipe.service"],
        ["systemctl", "is-active", "--quiet", "lora-training.service"],
        ["systemctl", "is-active", "--quiet", "krea2-queue-stop.timer"],
        ["systemctl", "daemon-reload"],
    ]


def test_migration_service_cleanup_obeys_skip_and_dry_run(tmp_path, monkeypatch, capsys):
    options = args(tmp_path)
    options.source.mkdir()
    unit, driver = legacy_service(tmp_path, monkeypatch)
    calls = fake_systemctl(monkeypatch)
    migration.migrate(options)
    assert not calls
    assert unit.exists() and driver.exists()
    options.dry_run = True
    options.skip_service = False
    migration.migrate(options)
    assert calls == [
        ["systemctl", "is-active", "--quiet", "lora-training.service"],
        ["systemctl", "is-active", "--quiet", "krea2-queue-stop.timer"],
    ]
    assert unit.exists() and driver.exists()
    assert "stop and disable krea2pipe.service" in capsys.readouterr().out


def test_migration_keeps_unit_if_data_migration_fails(tmp_path, monkeypatch):
    options = args(tmp_path, skip_service=False)
    options.source.mkdir()
    (options.source / "state").mkdir()
    unit, driver = legacy_service(tmp_path, monkeypatch)
    calls = fake_systemctl(monkeypatch)

    attempts = 0
    def fail(*_, **__):
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            raise RuntimeError("state migration failed")

    monkeypatch.setattr(migration, "migrate_source_queue", fail)
    with pytest.raises(RuntimeError, match="state migration failed"):
        migration.migrate(options)
    assert unit.exists() and driver.exists()
    assert calls == [
        ["systemctl", "disable", "--now", "krea2pipe.service"],
        ["systemctl", "is-active", "--quiet", "lora-training.service"],
        ["systemctl", "is-active", "--quiet", "krea2-queue-stop.timer"],
    ]


def test_migration_stops_active_service_without_local_unit(tmp_path, monkeypatch):
    options = args(tmp_path, skip_service=False)
    options.target.mkdir()
    unit, driver = legacy_service(tmp_path, monkeypatch)
    unit.unlink()
    calls = fake_systemctl(monkeypatch, active=0)
    migration.migrate(options)
    assert not driver.exists()
    assert calls == [
        ["systemctl", "is-active", "--quiet", "krea2pipe.service"],
        ["systemctl", "stop", "krea2pipe.service"],
        ["systemctl", "is-active", "--quiet", "lora-training.service"],
        ["systemctl", "is-active", "--quiet", "krea2-queue-stop.timer"],
        ["systemctl", "daemon-reload"],
    ]


def test_png_migration_preserves_pixel_chunks_and_updates_manifest(tmp_path):
    path = tmp_path / "image.png"
    info = PngInfo()
    info.add_itxt("krea2pipe", json.dumps({"schema":"krea2pipe.generation","software":{"krea2pipe":"0.1.0"}}), zip=True)
    Image.new("RGB", (3, 2), (7, 8, 9)).save(path, pnginfo=info)
    original = path.read_bytes()
    changed = migration.png(original)
    assert changed is not None
    def chunks(data):
        offset=8; result={}
        while offset+12 <= len(data):
            length=struct.unpack_from(">I",data,offset)[0]; kind=data[offset+4:offset+8]; result[kind]=data[offset+8:offset+8+length]; offset+=length+12
        return result
    assert chunks(original)[b"IDAT"] == chunks(changed)[b"IDAT"]
    assert b"imago\0" in chunks(changed)[b"iTXt"]
    assert b"krea2pipe\0" not in chunks(changed)[b"iTXt"]


def test_source_queue_migration_preserves_completion_and_rewrites_identity(tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    old = migration.source_identity(["/data/krea2/prompts/**/*.txt"])
    new = migration.source_identity(["/data/imago/prompts/**/*.txt"])
    database = state / ".imago-source-queue.sqlite3"
    with sqlite3.connect(database) as db:
        db.executescript("CREATE TABLE source_files(file_id INTEGER PRIMARY KEY,source_id BLOB,path TEXT); CREATE TABLE source_prompts(source_id BLOB,prompt_id BLOB); CREATE TABLE source_prompt_completions(prompt_id BLOB);")
        db.execute("INSERT INTO source_files VALUES (1,?,?)", (old,"/data/krea2/prompts/a.txt"))
        db.execute("INSERT INTO source_prompts VALUES (?,?)", (old,b"prompt"))
        db.execute("INSERT INTO source_prompt_completions VALUES (?)", (b"prompt",))
    migration.migrate_source_queue(state, Path("/data/krea2"), Path("/data/imago"), tmp_path / "missing", False)
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT source_id,path FROM source_files").fetchone() == (new,"/data/imago/prompts/a.txt")
        assert db.execute("SELECT source_id FROM source_prompts").fetchone() == (new,)
        assert db.execute("SELECT prompt_id FROM source_prompt_completions").fetchone() == (b"prompt",)


def test_source_queue_migration_handles_directory_history_and_retries_idempotently(tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    old = migration.source_identity(["/data/krea2/prompts"])
    new = migration.source_identity(["/data/imago/prompts"])
    database = state / ".imago-source-queue.sqlite3"
    with sqlite3.connect(database) as db:
        db.executescript("CREATE TABLE source_files(file_id INTEGER PRIMARY KEY,source_id BLOB,path TEXT); CREATE TABLE source_prompts(source_id BLOB,prompt_id BLOB); CREATE TABLE source_prompt_completions(prompt_id BLOB); CREATE TABLE source_prompt_retries(source_id BLOB,prompt_id BLOB,attempts INTEGER);")
        db.execute("INSERT INTO source_files VALUES (1,?,?)", (old,"/data/krea2/prompts/a.txt"))
        db.execute("INSERT INTO source_prompts VALUES (?,?)", (old,b"prompt"))
        db.execute("INSERT INTO source_prompt_retries VALUES (?,?,1)", (old,b"prompt"))
    for _ in range(2):
        migration.migrate_source_queue(state, Path("/data/krea2"), Path("/data/imago"), tmp_path / "missing", False)
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT source_id,path FROM source_files").fetchone() == (new,"/data/imago/prompts/a.txt")
        assert db.execute("SELECT source_id FROM source_prompts").fetchone() == (new,)
        assert db.execute("SELECT source_id,attempts FROM source_prompt_retries").fetchone() == (new,1)


def test_existing_config_rewrites_paths_and_preserves_boundaries(tmp_path):
    options = args(tmp_path)
    options.target.mkdir()
    config = options.target / "imago.toml"
    original = (
        f'root = "{options.source}"\n'
        f'sources = ["{options.source}/prompts/**/*.txt"]\n'
        f'training = "{options.training_source}/data"\n'
        f'checkout = "{options.checkout_source}/repo"\n'
        f'queue = "{options.queue_state_source}/state"\n'
        f'other = "{options.source}-other"\n'
        'name = "Krea2Pipe"\n'
    )
    config.write_text(original)
    options.dry_run = True
    migration.migrate(options)
    assert config.read_text() == original
    options.dry_run = False
    migration.migrate(options)
    assert config.read_text() == (
        f'root = "{options.target}"\n'
        f'sources = ["{options.target}/prompts/**/*.txt"]\n'
        f'training = "{options.training_target}/data"\n'
        f'checkout = "{options.checkout_target}/repo"\n'
        f'queue = "{options.queue_state_target}/state"\n'
        f'other = "{options.source}-other"\n'
        'name = "Imago"\n'
    )
    migration.migrate(options)


def test_job_queues_rewrite_paths_without_changing_prompts_and_are_repeatable(tmp_path, capsys):
    options = args(tmp_path)
    options.target.mkdir()
    state = options.target / "state"
    state.mkdir()
    old = str(options.source)
    new = str(options.target)
    for name in migration.JOB_DATABASES:
        with sqlite3.connect(state / name) as db:
            db.executescript("CREATE TABLE submitted_jobs(job_id TEXT PRIMARY KEY,request_json TEXT,result_json TEXT); CREATE TABLE comparison_runs(run_id TEXT PRIMARY KEY,run_json TEXT); CREATE TABLE comparison_reviews(run_id TEXT PRIMARY KEY,review_json TEXT);")
            db.execute("INSERT INTO submitted_jobs VALUES (?,?,?)", ("a", json.dumps({
                "prompt": f"{old}/media/jobs/this-is-prompt-text",
                "config": {"output_dir": f"{old}/media/jobs", "promote_image": f"{old}/media/jobs/a.jpg", "state_dir": f"{old}/state"},
            }), json.dumps({"paths": [f"{old}/media/jobs/a.jpg", "/unrelated/a.jpg"]})))
            db.execute("INSERT INTO comparison_runs VALUES (?,?)", ("b", json.dumps({"output_path": f"{old}/media/jobs/a.jpg"})))
            db.execute("INSERT INTO comparison_reviews VALUES (?,?)", ("b", json.dumps({"comment": f"{old}/media/jobs/a.jpg"})))
    options.dry_run = True
    migration.migrate(options)
    assert "job queue paths:" in capsys.readouterr().out
    with sqlite3.connect(state / migration.JOB_DATABASES[0]) as db:
        assert f"{old}/media/jobs" in db.execute("SELECT request_json FROM submitted_jobs").fetchone()[0]
    options.dry_run = False
    migration.migrate(options)
    migration.migrate(options)
    for name in migration.JOB_DATABASES:
        with sqlite3.connect(state / name) as db:
            request, result = db.execute("SELECT request_json,result_json FROM submitted_jobs").fetchone()
            assert json.loads(request) == {
                "prompt": f"{old}/media/jobs/this-is-prompt-text",
                "config": {"output_dir": f"{new}/media/jobs", "promote_image": f"{new}/media/jobs/a.jpg", "state_dir": f"{new}/state"},
            }
            assert json.loads(result)["paths"] == [f"{new}/media/jobs/a.jpg", "/unrelated/a.jpg"]
            assert json.loads(db.execute("SELECT run_json FROM comparison_runs").fetchone()[0])["output_path"] == f"{new}/media/jobs/a.jpg"
            assert json.loads(db.execute("SELECT review_json FROM comparison_reviews").fetchone()[0])["comment"] == f"{old}/media/jobs/a.jpg"


def test_source_queue_refuses_target_identity_collision_even_without_completions(tmp_path):
    options = args(tmp_path)
    options.target.mkdir()
    state = options.target / "state"
    state.mkdir()
    old = migration.source_identity([str(options.source / "prompts")])
    new = migration.source_identity([str(options.target / "prompts")])
    database = state / ".imago-source-queue.sqlite3"
    with sqlite3.connect(database) as db:
        db.executescript("CREATE TABLE source_files(file_id INTEGER PRIMARY KEY,source_id BLOB,path TEXT); CREATE TABLE source_prompts(source_id BLOB,prompt_id BLOB); CREATE TABLE source_prompt_completions(prompt_id BLOB);")
        db.execute("INSERT INTO source_files VALUES (1,?,?)", (old, str(options.source / "prompts/a.txt")))
        db.execute("INSERT INTO source_files VALUES (2,?,?)", (new, str(options.target / "prompts/a.txt")))
    for dry in (True, False):
        options.dry_run = dry
        with pytest.raises(ValueError, match="both source queue identities"):
            migration.migrate(options)
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT COUNT(*) FROM source_files").fetchone()[0] == 2


def test_historical_source_patterns_and_legacy_queue_tables(tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    patterns = ["/data/krea2/custom/*.txt", "!/data/krea2/custom/archive/**"]
    old = migration.source_identity(patterns)
    new = migration.source_identity(["/data/imago/custom/*.txt", "!/data/imago/custom/archive/**"])
    database = state / ".krea2pipe-source.sqlite3"
    with sqlite3.connect(database) as db:
        db.executescript("CREATE TABLE source_files(file_id INTEGER PRIMARY KEY,source_id BLOB,path TEXT); CREATE TABLE queue_prompts(source_id BLOB,prompt_id BLOB); CREATE TABLE completed_prompts(prompt_id BLOB);")
        db.execute("INSERT INTO source_files VALUES (1,?,?)", (old, "/data/krea2/custom/a.txt"))
        db.execute("INSERT INTO queue_prompts VALUES (?,?)", (old, b"prompt"))
        db.execute("INSERT INTO completed_prompts VALUES (?)", (b"prompt",))
    migration.migrate_source_queue(state, Path("/data/krea2"), Path("/data/imago"), tmp_path / "missing", False, patterns)
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT source_id FROM queue_prompts").fetchone() == (new,)
        assert db.execute("SELECT prompt_id FROM completed_prompts").fetchone() == (b"prompt",)


def test_preflight_rejects_training_conflicts_before_touching_services(tmp_path, monkeypatch):
    options = args(tmp_path, skip_service=False)
    options.source.mkdir()
    options.training_source.mkdir()
    options.training_target.mkdir()
    calls = fake_systemctl(monkeypatch)
    with pytest.raises(ValueError, match="both"):
        migration.migrate(options)
    assert not calls
    assert options.source.exists()


def test_preflight_rejects_invalid_job_json_before_touching_services(tmp_path, monkeypatch):
    options = args(tmp_path, skip_service=False)
    options.source.mkdir()
    state = options.source / "state"
    state.mkdir()
    with sqlite3.connect(state / ".imago-submitted-job-queue.sqlite3") as db:
        db.execute("CREATE TABLE submitted_jobs(job_id TEXT PRIMARY KEY,request_json TEXT,result_json TEXT)")
        db.execute("INSERT INTO submitted_jobs VALUES ('a','not json',NULL)")
    calls = fake_systemctl(monkeypatch)
    with pytest.raises(json.JSONDecodeError):
        migration.migrate(options)
    assert not calls
    assert options.source.exists()


def test_retires_old_training_unit_and_installs_new_unit_only_when_requested(tmp_path, monkeypatch):
    options = args(tmp_path, skip_service=False)
    options.target.mkdir()
    options.training_target.mkdir()
    config = options.training_target / "auto-queue.toml"
    config.write_text("")
    options.training_config = config
    options.start_training_service = True
    unit, driver = legacy_service(tmp_path, monkeypatch)
    training = unit.parent / migration.TRAINING_SERVICE
    training.write_text("legacy training")
    calls = fake_systemctl(monkeypatch)
    installs = []
    monkeypatch.setattr(migration, "install_training_service", lambda *args: installs.append(args))
    migration.migrate(options)
    assert not training.exists()
    assert ["systemctl", "disable", "--now", migration.TRAINING_SERVICE] in calls
    assert installs == [(config, options.training_python, True, False)]


def test_jpeg_and_webp_migration_preserves_pixels(tmp_path):
    for extension in ("jpg", "webp"):
        path = tmp_path / f"image.{extension}"
        exif = piexif.dump({"0th": {piexif.ImageIFD.ImageDescription: json.dumps({"schema":"krea2pipe.generation"}).encode()}})
        Image.new("RGB", (8, 8), (1, 2, 3)).save(path, exif=exif)
        with Image.open(path) as before:
            pixels = before.tobytes()
        assert migration.exif(path, False)
        with Image.open(path) as after:
            assert after.tobytes() == pixels
        data = piexif.load(str(path))["0th"][piexif.ImageIFD.ImageDescription]
        assert json.loads(data)["schema"] == "imago.generation"
