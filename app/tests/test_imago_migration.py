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
    values = dict(source=tmp_path / "old", target=tmp_path / "new", training_source=tmp_path / "old-training", training_target=tmp_path / "new-training", checkout_source=tmp_path / "old-checkout", checkout_target=tmp_path / "new-checkout", queue_state_source=tmp_path / "old-queue", queue_state_target=tmp_path / "new-queue", model_root=tmp_path / "models", skip_service=True, skip_images=False, dry_run=False)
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
        return subprocess.CompletedProcess(command, active if command[1] == "is-active" else 0)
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
        ["systemctl", "disable", "--now", "lora-training.service"],
        ["systemctl", "disable", "--now", "krea2-queue-stop.timer"],
        ["systemctl", "daemon-reload"],
    ]
    migration.migrate(options)
    assert calls[-1] == ["systemctl", "is-active", "--quiet", "krea2pipe.service"]
    assert len(calls) == 5


def test_migration_retires_service_after_data_was_already_moved(tmp_path, monkeypatch):
    options = args(tmp_path, skip_service=False)
    options.target.mkdir()
    unit, driver = legacy_service(tmp_path, monkeypatch)
    calls = fake_systemctl(monkeypatch)
    migration.migrate(options)
    assert not unit.exists() and not driver.exists()
    assert calls == [
        ["systemctl", "disable", "--now", "krea2pipe.service"],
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
    assert not calls
    assert unit.exists() and driver.exists()
    assert "stop and disable krea2pipe.service" in capsys.readouterr().out


def test_migration_keeps_unit_if_data_migration_fails(tmp_path, monkeypatch):
    options = args(tmp_path, skip_service=False)
    options.source.mkdir()
    (options.source / "state").mkdir()
    unit, driver = legacy_service(tmp_path, monkeypatch)
    calls = fake_systemctl(monkeypatch)

    def fail(*_):
        raise RuntimeError("state migration failed")

    monkeypatch.setattr(migration, "migrate_source_queue", fail)
    with pytest.raises(RuntimeError, match="state migration failed"):
        migration.migrate(options)
    assert unit.exists() and driver.exists()
    assert calls == [
        ["systemctl", "disable", "--now", "krea2pipe.service"],
        ["systemctl", "disable", "--now", "lora-training.service"],
        ["systemctl", "disable", "--now", "krea2-queue-stop.timer"],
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
