"""Systemd deployment assets."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest
from PIL import Image

from imago import deployment
from imago.http_api import ImageCatalog


ROOT = Path(__file__).resolve().parents[1]
INSTALLER = ROOT / "deploy" / "install-imago-service.sh"
MEDIA_MIGRATION = ROOT / "deploy" / "migrate-media.py"


def rendered_unit() -> str:
    result = subprocess.run(
        [str(INSTALLER), "--print-unit"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def test_service_installer_has_valid_bash_syntax():
    assert INSTALLER.stat().st_mode & 0o111
    subprocess.run(["bash", "-n", str(INSTALLER)], check=True)
    assert "set -Eeuo pipefail" in INSTALLER.read_text()


def test_service_installer_preserves_existing_deploy_behaviors():
    script = INSTALLER.read_text()

    assert 'APP_HOME="/data/imago"' in script
    assert 'DEPLOY_MARKER="/run/imago-deploying"' in script
    assert 'DEPLOY_MARKER_TEMP="${DEPLOY_MARKER}.new"' in script
    assert (
        'TRANSACTION_JOURNAL="${APP_HOME}/.imago-deploy-transaction"'
        in script
    )
    assert 'DEPLOY_MARKER="${APP_HOME}/' not in script
    assert 'RUNTIME_DIR="${APP_HOME}/runtime"' in script
    assert 'RELEASE_A="${RELEASES_DIR}/release-a"' in script
    assert 'RELEASE_B="${RELEASES_DIR}/release-b"' in script
    assert 'CURRENT_LINK="${RUNTIME_DIR}/current"' in script
    assert 'MODEL_ROOT="/data/ComfyUI/models"' in script
    assert 'SERVICE_USER="azureuser"' in script
    assert "dpkg-query -W -f='${Status}' python3-dev" in script
    assert "apt-get update" in script
    assert "DEBIAN_FRONTEND=noninteractive apt-get install" in script
    assert "--no-install-recommends" in script
    assert "python3-dev" in script
    assert 'UV_VERSION="${UV_VERSION:-0.12.3}"' in script
    assert 'elif [[ -x "${BIN_DIR}/uv" ]]' in script
    assert '"${sudo_home}/.local/bin/uv"' in script
    assert "https://astral.sh/uv/${UV_VERSION}/install.sh" in script
    assert "curl --proto '=https' --proto-redir '=https' --tlsv1.2 -LsSf" in script
    assert 'wget -qO "${UV_INSTALLER}"' in script
    assert 'UV_UNMANAGED_INSTALL="${BIN_DIR}"' in script
    assert "UV_NO_MODIFY_PATH=1" in script
    assert "nvidia-modprobe" in script
    assert "nvidia-smi" in script
    assert 'chown -R "${SERVICE_USER}:${SERVICE_GROUP}" "${APP_HOME}"' not in script
    assert 'rsync -a --delete --chown="${SERVICE_USER}:${SERVICE_GROUP}"' in script
    assert '"${CACHE_DIR}" \\' in script
    assert '"${SOURCE_ROOT}/THIRD_PARTY_NOTICES.md"' in script
    assert "backup_queue_state" in script
    assert "restore_queue_state" in script
    assert 'RECIPES_NAME="recipes.json"' in script
    assert 'IDLE_STATE_NAME=".imago-idle-generation.json"' in script
    assert '".imago-source-queue.sqlite3"' in script
    assert '".imago-source.sqlite3"' not in script
    assert '"PRAGMA wal_checkpoint(TRUNCATE)"' in script
    assert 'IMAGO_DEPLOY_MARKER=${DEPLOY_MARKER}' in script
    assert "publish_deploy_marker drain" in script
    assert "publish_deploy_marker starting" in script
    assert "install -d -m 2770" in script
    assert '"${UNIT_STATE_DIR}"' in script
    assert '"${UNIT_JOB_OUTPUT_DIR}"' in script
    assert '"${UNIT_IDLE_OUTPUT_DIR}"' in script
    assert '"${UNIT_PROBE_OUTPUT_DIR}"' in script
    assert '".imago-idle-job-queue.sqlite3"' in script
    assert "Idle output directory:" in script
    assert "Probe output directory:" in script
    assert "set_config_value" not in script
    assert "require_approved_runtime_path" in script
    assert "secure_shared_config" in script
    assert "os.O_NOFOLLOW" in script
    assert 'chown "${SERVICE_USER}:${SERVICE_GROUP}" "${CONFIG_PATH}"' not in script
    assert 'chmod 0660 "${CONFIG_PATH}"' not in script
    assert "--pipeline PROFILE" in script
    assert "--upgrade-profile" in script
    assert "--identity-reference FILE" in script
    assert "--enable-identity-edit" in script
    assert "--disable-identity-edit" in script
    assert 'PROFILE_COMMAND+=(--apply-profile "${PIPELINE_PROFILE}")' in script
    assert '"${STAGED_RELEASE}/.venv/bin/imago"' in script
    assert "--show-effective-config >/dev/null" in script
    assert "loopback_http_url(args.api_host, args.api_port)" in script
    assert "loopback_http_url(args.mcp_host, args.mcp_port)" in script
    assert "urllib.request.urlopen" in script
    assert "health check failed" in script
    assert "from imago.deployment import probe_mcp_endpoint" in script
    assert '"${MCP_URL}"' in script
    assert "MCP check failed" in script
    assert '"${BIN_DIR}/uv" sync' in script
    assert '--project "${STAGED_RELEASE}"' in script
    assert '--project "${APP_HOME}"' not in script
    assert '"${APP_HOME}/.venv/bin/uv" sync' not in script
    assert '"${SOURCE_ROOT}/backend/" "${STAGED_RELEASE}/backend/"' in script
    assert '"${SOURCE_ROOT}/src/" "${APP_HOME}/src/"' not in script
    assert 'SERVICE_DRIVER="/usr/local/libexec/imago-service"' in script
    assert 'install -m 0755 "${BASH_SOURCE[0]}" "${SERVICE_DRIVER}"' in script
    assert 'install -m 0644 <(render_unit) "${UNIT_PATH}"' in script
    assert 'sources = ["/data/imago/prompts/**/*.txt"]' in script
    assert "systemctl enable --now" in script


class _McpProbeResponse:
    status = 200

    def __init__(self, body: dict[str, object]) -> None:
        self._body = json.dumps(body).encode()

    def __enter__(self) -> _McpProbeResponse:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def read(self, _size: int = -1) -> bytes:
        return self._body


def test_mcp_deployment_probe_retries_until_listener_is_ready(monkeypatch):
    attempts = 0

    def open_probe(request, *, timeout):
        nonlocal attempts
        attempts += 1
        assert request.full_url == "http://127.0.0.1:8790/mcp"
        assert 0 < timeout <= 2
        payload = json.loads(request.data)
        assert payload["method"] == "initialize"
        assert (
            payload["params"]["protocolVersion"]
            == deployment.MCP_DEPLOYMENT_PROTOCOL_VERSION
        )
        if attempts == 1:
            raise urllib.error.URLError("listener is still starting")
        return _McpProbeResponse(
            {"jsonrpc": "2.0", "id": 1, "result": {"capabilities": {}}}
        )

    monkeypatch.setattr(deployment.urllib.request, "urlopen", open_probe)
    monkeypatch.setattr(deployment.time, "sleep", lambda _seconds: None)

    deployment.probe_mcp_endpoint(
        "http://127.0.0.1:8790/mcp",
        startup_timeout=1,
    )

    assert attempts == 2


def test_mcp_deployment_probe_does_not_retry_invalid_protocol_response(
    monkeypatch,
):
    attempts = 0

    def open_probe(_request, *, timeout):
        nonlocal attempts
        attempts += 1
        assert timeout > 0
        return _McpProbeResponse(
            {"jsonrpc": "2.0", "id": 1, "error": {"code": -32600}}
        )

    monkeypatch.setattr(deployment.urllib.request, "urlopen", open_probe)

    with pytest.raises(
        RuntimeError,
        match="invalid initialization response",
    ):
        deployment.probe_mcp_endpoint(
            "http://127.0.0.1:8790/mcp",
            startup_timeout=1,
        )

    assert attempts == 1


def test_upgrade_stages_before_stop_and_switches_current_atomically():
    script = INSTALLER.read_text()
    install_flow = script[script.rindex("\nchoose_inactive_release\n") :]

    stage = install_flow.index('clear_fixed_tree "${STAGED_RELEASE}"')
    preserve_assets = install_flow.index("preserve_existing_web_assets")
    sync = install_flow.index('"${BIN_DIR}/uv" sync')
    validate = install_flow.index('validate_release_config "${STAGED_RELEASE}"')
    marker = install_flow.index("publish_deploy_marker drain")
    stop = install_flow.index(
        'systemctl stop "${SERVICE_NAME}.service"',
        marker,
    )
    queue_backup = install_flow.index("backup_queue_state", stop)
    release_flush = install_flow.index('sync -f "${STAGED_RELEASE}"', queue_backup)
    snapshot_flush = install_flow.index(
        'sync -f "${DEPLOY_BACKUP}"',
        release_flush,
    )
    link = install_flow.index(
        'ln -s "${STAGED_RELEASE}" "${CURRENT_LINK_NEXT}"'
    )
    atomic_move = install_flow.index(
        'mv -Tf -- "${CURRENT_LINK_NEXT}" "${CURRENT_LINK}"'
    )
    app_home_flush = install_flow.index('sync -f "${RUNTIME_DIR}"', atomic_move)
    switched_journal = install_flow.index(
        "mark_transaction_state current-switched",
        app_home_flush,
    )
    unit_install = install_flow.index(
        'install -m 0644 <(render_unit) "${UNIT_PATH}"'
    )
    daemon_reload = install_flow.index("systemctl daemon-reload", unit_install)

    assert stage < preserve_assets < sync < validate < marker
    migrate = install_flow.index('"${SOURCE_ROOT}/deploy/migrate-media.py" apply', queue_backup)
    assert marker < stop < queue_backup < migrate < unit_install < daemon_reload
    assert daemon_reload < release_flush < snapshot_flush
    assert snapshot_flush < link < atomic_move < app_home_flush
    assert app_home_flush < switched_journal
    assert 'STAGED_RELEASE="${RELEASE_B}"' in script
    assert 'STAGED_RELEASE="${RELEASE_A}"' in script
    assert 'clear_fixed_tree "${STAGED_RELEASE}"' in script
    assert 'clear_fixed_tree "${RELEASES_DIR}"' not in script


def test_media_migration_moves_outputs_and_rewrites_durable_job_paths(tmp_path):
    home = tmp_path / "krea2"
    home.mkdir()
    for name in ("output", "job-output", "idle-output", "probe-output", "state"):
        (home / name).mkdir()
    (home / "evaluations").mkdir()
    for folder, name in (
        ("output", "source.png"),
        ("job-output", "render.png"),
        ("idle-output", "idle.png"),
    ):
        Image.new("RGB", (4, 4), "white").save(home / folder / name)
    (home / "probe-output" / "report.json").write_text("{}")
    archived_report = home / "evaluations" / "summary.json"
    original_report = json.dumps({"image": str(home / "evaluations" / "image.png")})
    archived_report.write_text(original_report)
    config = home / "imago.toml"
    config.write_text(
        'config-schema = 3\noutput-dir = "output"\n'
        'job-output-dir = "job-output"\nidle-output-dir = "idle-output"\n'
        'state-dir = "state"\n[pipeline-overrides]\nsteps = 8\n'
    )
    database = home / "state" / ".imago-submitted-job-queue.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE submitted_jobs (job_id TEXT PRIMARY KEY, request_json TEXT, result_json TEXT)"
        )
        connection.execute(
            "INSERT INTO submitted_jobs VALUES (?, ?, ?)",
            (
                "1",
                json.dumps({"config": {"output_dir": str(home / "job-output")}}),
                json.dumps({"paths": [str(home / "job-output" / "render.png")]}),
            ),
        )
        connection.execute("CREATE TABLE comparison_runs (run_id TEXT PRIMARY KEY, run_json TEXT)")
        connection.execute(
            "INSERT INTO comparison_runs VALUES (?, ?)",
            ("run", json.dumps({"path": str(home / "job-output" / "render.png")})),
        )
    journal = home / "media-migration.json"
    original_config_stat = config.stat()
    original_catalog = ImageCatalog(
        home / "output",
        home / "state",
        job_output_dir=home / "job-output",
        idle_output_dir=home / "idle-output",
    )
    before = {
        (item.origin, item.relative_path): (item.image_id, item.revision)
        for item in original_catalog.list()[0]
    }
    command = [
        sys.executable, str(MEDIA_MIGRATION), "check",
        str(config), str(home), str(tmp_path), str(journal),
    ]
    assert subprocess.check_output(command, text=True).strip() == "legacy"
    original_database = database.read_bytes()
    subprocess.run([*command[:2], "apply", *command[3:]], check=True)

    assert not (home / "output").exists()
    assert not (home / "job-output").exists()
    assert (home / "media" / "source" / "source.png").is_file()
    assert (home / "media" / "jobs" / "render.png").is_file()
    assert (home / "media" / "idle" / "idle.png").is_file()
    assert (home / "media" / "evaluations" / "report.json").read_text() == "{}"
    assert json.loads(
        (home / "media" / "evaluations" / "archive" / "summary.json").read_text()
    )["image"] == str(home / "media" / "evaluations" / "archive" / "image.png")
    assert "media-dir = " in config.read_text()
    assert (config.stat().st_uid, config.stat().st_gid, config.stat().st_mode & 0o777) == (
        original_config_stat.st_uid,
        original_config_stat.st_gid,
        original_config_stat.st_mode & 0o777,
    )
    assert "output-dir = " not in config.read_text()
    assert config.read_text().index("media-dir = ") < config.read_text().index("[pipeline-overrides]")
    with sqlite3.connect(database) as connection:
        row = connection.execute(
            "SELECT request_json, result_json FROM submitted_jobs"
        ).fetchone()
        assert json.loads(row[0])["config"]["output_dir"] == str(home / "media" / "jobs")
        assert json.loads(row[1])["paths"] == [
            str(home / "media" / "jobs" / "render.png")
        ]
        assert str(home / "media" / "jobs") in connection.execute(
            "SELECT run_json FROM comparison_runs"
        ).fetchone()[0]
    assert subprocess.check_output(command, text=True).strip() == "media"
    migrated_catalog = ImageCatalog(
        home / "media" / "source",
        home / "state",
        job_output_dir=home / "media" / "jobs",
        idle_output_dir=home / "media" / "idle",
    )
    after = {
        (item.origin, item.relative_path): (item.image_id, item.revision)
        for item in migrated_catalog.list()[0]
    }
    assert before == after
    for image_id, _revision in before.values():
        assert migrated_catalog.get(image_id).path.is_file()

    subprocess.run([*command[:2], "rollback", *command[3:]], check=True)
    database.write_bytes(original_database)
    assert (home / "job-output" / "render.png").is_file()
    assert archived_report.read_text() == original_report
    assert not (home / "media").exists()
    assert not journal.exists()


def test_media_migration_archives_existing_evaluations_after_initial_cutover(tmp_path):
    home = tmp_path / "krea2"
    home.mkdir()
    root = home / "media"
    (root / "evaluations").mkdir(parents=True)
    (root / "evaluations" / "existing.json").write_text("{}")
    (home / "evaluations").mkdir()
    old = home / "evaluations" / "summary.json"
    original = json.dumps({"path": str(old)})
    old.write_text(original)
    (home / "state").mkdir()
    config = home / "imago.toml"
    config.write_text(f'media-dir = "{root}"\nstate-dir = "state"\n')
    database = home / "state" / ".imago-submitted-job-queue.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE submitted_jobs (job_id TEXT PRIMARY KEY, request_json TEXT, result_json TEXT)"
        )
        connection.execute(
            "INSERT INTO submitted_jobs VALUES (?, ?, ?)",
            ("1", json.dumps({"path": str(old)}), None),
        )
    journal = home / "journal.json"
    command = [
        sys.executable, str(MEDIA_MIGRATION), "check",
        str(config), str(home), str(tmp_path), str(journal),
    ]
    assert subprocess.check_output(command, text=True).strip() == "archive"
    subprocess.run([*command[:2], "apply", *command[3:]], check=True)
    archived = root / "evaluations" / "archive" / "summary.json"
    assert not (home / "evaluations").exists()
    assert json.loads(archived.read_text())["path"] == str(archived)
    assert (root / "evaluations" / "existing.json").read_text() == "{}"
    assert config.read_text() == f'media-dir = "{root}"\nstate-dir = "state"\n'
    with sqlite3.connect(database) as connection:
        saved = connection.execute("SELECT request_json FROM submitted_jobs").fetchone()[0]
        assert json.loads(saved)["path"] == str(archived)
    assert subprocess.check_output(command, text=True).strip() == "media"
    subprocess.run([*command[:2], "rollback", *command[3:]], check=True)
    assert old.read_text() == original
    assert (root / "evaluations" / "existing.json").read_text() == "{}"
    assert not (root / "evaluations" / "archive").exists()


def test_media_migration_rejects_colliding_archive_destination(tmp_path):
    home = tmp_path / "krea2"
    home.mkdir()
    (home / "evaluations").mkdir()
    (home / "evaluations" / "report.json").write_text("{}")
    destination = home / "media" / "evaluations" / "archive"
    destination.mkdir(parents=True)
    (destination / "report.json").write_text("existing")
    config = home / "imago.toml"
    config.write_text('media-dir = "media"\n')
    command = [
        sys.executable, str(MEDIA_MIGRATION), "check",
        str(config), str(home), str(tmp_path), str(home / "journal.json"),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0
    assert "media destination is not empty" in result.stderr
    assert (home / "evaluations" / "report.json").read_text() == "{}"
    assert (destination / "report.json").read_text() == "existing"


def test_media_migration_archives_evaluations_with_a_new_media_config(tmp_path):
    home = tmp_path / "krea2"
    home.mkdir()
    (home / "evaluations").mkdir()
    report = home / "evaluations" / "report.md"
    report.write_text(f"Read {report}\n")
    config = home / "imago.toml"
    config.write_text('media-dir = "media"\n')
    journal = home / "journal.json"
    command = [
        sys.executable, str(MEDIA_MIGRATION), "check",
        str(config), str(home), str(tmp_path), str(journal),
    ]
    assert subprocess.check_output(command, text=True).strip() == "archive"
    subprocess.run([*command[:2], "apply", *command[3:]], check=True)
    assert (home / "media" / "evaluations" / "archive" / "report.md").read_text() == (
        f"Read {home / 'media' / 'evaluations' / 'archive' / 'report.md'}\n"
    )
    subprocess.run([*command[:2], "rollback", *command[3:]], check=True)
    assert report.read_text() == f"Read {report}\n"
    assert not (home / "media").exists()


def test_media_migration_refuses_occupied_destination_and_symlinked_source(tmp_path):
    home = tmp_path / "krea2"
    home.mkdir()
    config = home / "imago.toml"
    config.write_text('output-dir = "output"\n')
    (home / "output").symlink_to(home / "other")
    command = [
        sys.executable, str(MEDIA_MIGRATION), "check",
        str(config), str(home), str(tmp_path), str(home / "migration.json"),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0
    assert "real directory" in result.stderr
    (home / "output").unlink()
    (home / "output").mkdir()
    (home / "media").mkdir()
    (home / "media" / "existing.png").write_bytes(b"do not overwrite")
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0
    assert "must not already contain files" in result.stderr
    assert (home / "output").is_dir()


def test_marker_transitions_are_atomic_phase_pid_records_and_clear_safely(
    tmp_path,
):
    script = INSTALLER.read_text()
    install_flow = script[script.rindex("\nchoose_inactive_release\n") :]

    drain = install_flow.index("publish_deploy_marker drain")
    stop = install_flow.index(
        'systemctl stop "${SERVICE_NAME}.service"',
        drain,
    )
    starting = install_flow.index(
        "publish_deploy_marker starting",
        stop,
    )
    start = install_flow.index(
        'systemctl enable --now "${SERVICE_NAME}.service"',
        starting,
    )
    health = install_flow.index("urllib.request.urlopen", start)
    commit = install_flow.index("clear_transaction_journal", health)
    remove = install_flow.index('rm -f -- "${DEPLOY_MARKER}"', health)

    assert drain < stop < starting < start < health < commit < remove
    rollback = script[
        script.index("rollback_deployment()") : script.index("fail()")
    ]
    assert '"${BASHPID}" != "${INSTALLER_PID}"' in rollback
    assert '"${DEPLOY_BACKUP}/snapshot-ready"' in rollback
    marker_remove = rollback.index('rm -f -- "${DEPLOY_MARKER}"')
    old_service_start = rollback.index(
        'systemctl start "${SERVICE_NAME}.service"'
    )
    assert marker_remove < old_service_start

    publish = script[
        script.index("publish_deploy_marker()") :
        script.index("clear_fixed_tree()")
    ]
    write = publish.index(
        'printf \'%s %s\' "${phase}" "$$" >"${DEPLOY_MARKER_TEMP}"'
    )
    chmod = publish.index('chmod 0644 "${DEPLOY_MARKER_TEMP}"')
    replace = publish.index(
        'mv -f -- "${DEPLOY_MARKER_TEMP}" "${DEPLOY_MARKER}"'
    )
    assert write < chmod < replace
    assert '>"${DEPLOY_MARKER}"' not in publish

    marker = tmp_path / "imago-deploying"
    harness = (
        "set -Eeuo pipefail\n"
        'DEPLOY_MARKER="$1"\n'
        'DEPLOY_MARKER_TEMP="${DEPLOY_MARKER}.new"\n'
        "fail() { return 1; }\n"
        "chown() { :; }\n"
        + publish
        + r'''
publish_deploy_marker drain
cat "${DEPLOY_MARKER}"
printf '\n'
publish_deploy_marker starting
cat "${DEPLOY_MARKER}"
printf '\n'
[[ ! -e "${DEPLOY_MARKER_TEMP}" ]]
'''
    )
    records = subprocess.run(
        ["bash", "-c", harness, "marker-contract", str(marker)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()

    assert len(records) == 2
    drain_phase, drain_pid = records[0].split()
    starting_phase, starting_pid = records[1].split()
    assert drain_phase == "drain"
    assert starting_phase == "starting"
    assert drain_pid == starting_pid
    assert int(drain_pid) > 0


def test_upgrade_preserves_old_hashed_web_assets_without_replacing_new_ones(
    tmp_path,
):
    script = INSTALLER.read_text()
    preserve = script[
        script.index("preserve_existing_web_assets()") :
        script.index("configure_runtime_directories()")
    ]

    assert (
        'existing_assets="${PREVIOUS_RUNTIME}/backend/imago/web/assets"'
        in preserve
    )
    assert (
        'staged_assets="${STAGED_RELEASE}/backend/imago/web/assets"'
        in preserve
    )
    assert "rsync -a --ignore-existing \\" in preserve
    assert '"${existing_assets}/" "${staged_assets}/"' in preserve
    assert "index.html" not in preserve

    previous = tmp_path / "previous"
    staged = tmp_path / "staged"
    previous_assets = previous / "backend/imago/web/assets"
    staged_assets = staged / "backend/imago/web/assets"
    previous_assets.mkdir(parents=True)
    staged_assets.mkdir(parents=True)
    (previous_assets / "index-oldhash.js").write_text("old immutable asset")
    (previous_assets / "index-shared.js").write_text("old shared asset")
    (staged_assets / "index-shared.js").write_text("new shared asset")
    staged_index = staged / "backend/imago/web/index.html"
    staged_index.write_text("new index")

    harness = (
        "set -Eeuo pipefail\n"
        'PREVIOUS_RUNTIME="$1"\n'
        'STAGED_RELEASE="$2"\n'
        'SERVICE_USER="$(id -un)"\n'
        'SERVICE_GROUP="$(id -gn)"\n'
        + preserve
        + "\npreserve_existing_web_assets\n"
    )
    subprocess.run(
        ["bash", "-c", harness, "asset-contract", str(previous), str(staged)],
        check=True,
    )

    assert (
        staged_assets / "index-oldhash.js"
    ).read_text() == "old immutable asset"
    assert (staged_assets / "index-shared.js").read_text() == "new shared asset"
    assert staged_index.read_text() == "new index"


def test_upgrade_uses_a_root_owned_deploy_lock():
    script = INSTALLER.read_text()

    root_check = script.index(
        '[[ "${EUID}" -eq 0 ]] || fail "Run this installer as root'
    )
    lock_owner = script.index('chown root:root "${DEPLOY_LOCK}"')
    acquire = script.index("flock --nonblock 9")
    snapshot = script.rindex("\nsnapshot_existing_installation\n")
    mutable_install = script.index("apt-get update")

    assert root_check < lock_owner < acquire < snapshot < mutable_install
    assert 'DEPLOY_LOCK="/run/lock/imago-deploy.lock"' in script
    assert 'chmod 0600 "${DEPLOY_LOCK}"' in script
    assert 'exec 9<>"${DEPLOY_LOCK}"' in script


def test_transaction_journal_is_durable_and_recovers_before_replacement(
    tmp_path,
):
    script = INSTALLER.read_text()
    journal = script[
        script.index("mark_transaction_state()") :
        script.index("deployment_exit_cleanup()")
    ]
    write = journal.index(
        'printf \'%s %s\\n\' "${name}" "$$" >"${temporary}"'
    )
    sync_file = journal.index('sync -f "${temporary}"')
    publish = journal.index(
        'mv -f -- "${temporary}" "${target}"'
    )
    sync_dir = journal.index('sync -f "${parent}"', publish)
    assert write < sync_file < publish < sync_dir
    assert 'mode=0644' in journal
    assert 'target="${TRANSACTION_JOURNAL}"' in journal

    snapshot = script[
        script.index("snapshot_existing_installation()") :
        script.index("choose_inactive_release()")
    ]
    assert 'mark_transaction_state transaction-active' in snapshot
    assert 'trap \'rollback_deployment "Deployment interrupted by SIGINT."\' INT' in snapshot
    assert 'trap \'rollback_deployment "Deployment interrupted by SIGTERM."\' TERM' in snapshot
    assert 'trap \'rollback_deployment "Deployment interrupted by SIGHUP."\' HUP' in snapshot

    rollback = script[
        script.index("rollback_deployment()") : script.index("fail()")
    ]
    assert "trap '' INT TERM HUP" in rollback
    assert "clear_transaction_journal" in rollback
    assert "Rollback was incomplete; snapshot retained" in rollback
    clear = script[
        script.index("clear_transaction_journal()") :
        script.index("deployment_exit_cleanup()")
    ]
    assert clear.index("\n    sync || return 1\n") < clear.index(
        'rm -f -- "${TRANSACTION_JOURNAL}"'
    )
    assert "if ! clear_transaction_journal; then" in rollback
    assert "journal_record=" in clear
    assert '>"${TRANSACTION_JOURNAL_TEMP}"' in clear

    main_flow = script[script.index('[[ "${EUID}" -eq 0 ]]') :]
    recover = main_flow.index("recover_interrupted_deployment")
    replace_snapshot = main_flow.index("snapshot_existing_installation", recover)
    assert recover < replace_snapshot

    recover_function = script[
        script.index("recover_interrupted_deployment()") :
        script.index("choose_inactive_release()")
    ]
    backup = tmp_path / "backup"
    transaction_journal = tmp_path / "transaction"
    backup.mkdir()
    transaction_journal.write_text("transaction-active 123\n")
    (backup / "queue-ready").write_text("queue-ready 123\n")
    harness = (
        "set -Eeuo pipefail\n"
        'DEPLOY_BACKUP="$1"\n'
        'TRANSACTION_JOURNAL="$2"\n'
        "RECOVERING_INTERRUPTED=0\n"
        "SERVICE_STOPPED=0\n"
        "QUEUE_BACKUP_READY=0\n"
        + recover_function
        + r'''
rollback_deployment() {
    printf '%s %s %s\n' \
        "${RECOVERING_INTERRUPTED}" \
        "${SERVICE_STOPPED}" \
        "${QUEUE_BACKUP_READY}"
}
recover_interrupted_deployment
'''
    )
    recovered = subprocess.run(
        [
            "bash",
            "-c",
            harness,
            "recovery-contract",
            str(backup),
            str(transaction_journal),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert recovered.stdout.strip() == "1 1 1"
    assert "interrupted Imago deployment detected" in recovered.stderr


def test_rollback_restores_previous_or_legacy_layout_without_uv():
    script = INSTALLER.read_text()
    rollback = script[
        script.index("rollback_deployment()") : script.index("fail()")
    ]

    assert 'cat "${DEPLOY_BACKUP}/current-target"' in rollback
    assert 'mv -Tf -- "${CURRENT_LINK_NEXT}" "${CURRENT_LINK}"' in rollback
    assert 'rm -f -- "${CURRENT_LINK}" "${CURRENT_LINK_NEXT}"' in rollback
    assert '"${DEPLOY_BACKUP}/had-config"' in rollback
    assert '"${DEPLOY_BACKUP}/had-service-driver"' in rollback
    assert '"${DEPLOY_BACKUP}/had-service-unit"' in rollback
    assert "restore_queue_state" in rollback
    assert "uv" not in rollback

    snapshot = script[
        script.index("snapshot_existing_installation()") :
        script.index("choose_inactive_release()")
    ]
    assert "DEPLOY_ACTIVE=1" in snapshot
    assert (
        'install -d -m 0750 -o root -g "${SERVICE_GROUP}" "${DEPLOY_BACKUP}"'
        in snapshot
    )
    assert 'if [[ -f "${CONFIG_PATH}" ]]' in snapshot
    assert 'if [[ -f "${SERVICE_DRIVER}" ]]' in snapshot
    assert 'if [[ -f "${UNIT_PATH}" ]]' in snapshot


def test_queue_state_rollback_restores_recipe_store_and_database(tmp_path):
    script = INSTALLER.read_text()
    state_functions = script[
        script.index("resolve_snapshot_state_dir()") :
        script.index("snapshot_existing_installation()")
    ]
    harness = (
        'set -Eeuo pipefail\nQUEUE_BACKUP_READY=0\n'
        + state_functions
        + r'''
STATE_DIR="$1"
DEPLOY_BACKUP="$2"
QUEUE_NAMES=("queue.sqlite3")
RECIPES_NAME="recipes.json"
IDLE_STATE_NAME=".imago-idle-generation.json"
STATE_FILE_NAMES=("${RECIPES_NAME}" "${IDLE_STATE_NAME}")
SERVICE_USER="$(id -un)"
SERVICE_GROUP="$(id -gn)"
mkdir -p "${DEPLOY_BACKUP}"
touch "${DEPLOY_BACKUP}/had-config"

resolve_snapshot_state_dir() {
    printf '%s\n' "${STATE_DIR}"
}

runuser() {
    while [[ "$#" -gt 0 && "$1" != "--" ]]; do
        shift
    done
    shift
    "$@"
}

mark_transaction_state() {
    :
}

backup_queue_state
printf 'mutated queue' >"${STATE_DIR}/queue.sqlite3"
printf 'new recipes' >"${STATE_DIR}/${RECIPES_NAME}"
printf 'new idle state' >"${STATE_DIR}/${IDLE_STATE_NAME}"
restore_queue_state
'''
    )

    for had_recipe in (False, True):
        case_root = tmp_path / ("present" if had_recipe else "absent")
        state_dir = case_root / "state"
        backup_dir = case_root / "backup"
        state_dir.mkdir(parents=True)
        queue_path = state_dir / "queue.sqlite3"
        with sqlite3.connect(queue_path) as database:
            database.execute("CREATE TABLE marker (value TEXT)")
            database.execute("INSERT INTO marker VALUES ('before')")
        recipe_path = state_dir / "recipes.json"
        idle_state_path = state_dir / ".imago-idle-generation.json"
        idle_state_path.write_text("previous idle state")
        if had_recipe:
            recipe_path.write_text("previous recipes")

        subprocess.run(
            [
                "bash",
                "-c",
                harness,
                "queue-state-rollback-test",
                str(state_dir),
                str(backup_dir),
            ],
            check=True,
        )

        with sqlite3.connect(queue_path) as database:
            assert database.execute("SELECT value FROM marker").fetchone() == (
                "before",
            )
        if had_recipe:
            assert recipe_path.read_text() == "previous recipes"
        else:
            assert not recipe_path.exists()
        assert idle_state_path.read_text() == "previous idle state"


def test_generated_systemd_unit_has_one_restart_path_and_stable_defaults():
    unit = rendered_unit()

    assert unit == rendered_unit()
    assert "User=azureuser" in unit
    assert "Group=azureuser" in unit
    assert (
        "After=cloud-init.service data.mount local-fs.target "
        "nvidia-persistenced.service"
    ) in unit
    assert "Wants=data.mount nvidia-persistenced.service" in unit
    assert "ExecStartPre=+/usr/local/libexec/imago-service --service-preflight" in unit
    assert "ExecStart=/usr/local/libexec/imago-service --service-run" in unit
    assert 'ReadOnlyPaths=-"/data/ComfyUI/models"' in unit
    assert 'ReadOnlyPaths=-"/data/imago"' not in unit
    assert 'ReadWritePaths=-"/data/imago"' in unit
    assert 'ReadWritePaths=-"/data/imago/state"' in unit
    assert 'ReadWritePaths=-"/data/imago/media/jobs"' in unit
    assert (
        "Environment=IMAGO_DEPLOY_MARKER="
        "/run/imago-deploying"
    ) in unit
    assert (
        "Environment=IMAGO_DEPLOY_JOURNAL="
        "/data/imago/.imago-deploy-transaction"
    ) in unit
    assert "RuntimeDirectory=" not in unit
    assert "StartLimitIntervalSec=300" in unit
    assert "StartLimitBurst=5" in unit
    assert "Restart=on-failure" in unit
    assert "RestartSec=30" in unit
    assert "TimeoutStartSec=240" in unit
    assert "TimeoutStopSec=45min" in unit
    assert "TimeoutStopSec=30" not in unit
    assert "TimeoutStartSec=infinity" not in unit
    assert "OnFailure=" in unit
    assert "RequiresMountsFor=" not in unit
    assert "NoNewPrivileges=true" in unit


def test_rendered_unit_uses_effective_configured_sandbox_paths():
    script = INSTALLER.read_text()
    unit_functions = script[
        script.index("systemd_quote()") :
        script.index("refresh_data_mount_device()")
    ]
    harness = (
        "set -Eeuo pipefail\n"
        'APP_HOME="/data/imago"\n'
        'RUNTIME_DIR="/data/imago/runtime"\n'
        'CACHE_DIR="/data/imago/runtime/cache"\n'
        'SERVICE_USER="azureuser"\n'
        'SERVICE_GROUP="azureuser"\n'
        'SERVICE_DRIVER="/usr/local/libexec/imago-service"\n'
        'DEPLOY_MARKER="/run/imago-deploying"\n'
        'TRANSACTION_JOURNAL="/data/imago/.imago-deploy-transaction"\n'
        "RETRY_INTERVAL=30\n"
        + unit_functions
        + r'''
UNIT_MODEL_ROOT="/data/models configured"
UNIT_STATE_DIR="/data/srv/krea state"
UNIT_OUTPUT_DIR="/data/srv/krea output"
UNIT_JOB_OUTPUT_DIR="/data/srv/krea jobs"
UNIT_IDLE_OUTPUT_DIR="/data/srv/krea idle"
UNIT_PROBE_OUTPUT_DIR="/data/srv/krea probes"
UNIT_LOG_FILE="/data/log/krea custom/service.log"
render_unit
'''
    )
    unit = subprocess.run(
        ["bash", "-c", harness],
        check=True,
        capture_output=True,
        text=True,
    ).stdout

    assert 'ReadOnlyPaths=-"/data/models configured"' in unit
    assert 'ReadWritePaths=-"/data/imago"' in unit
    assert 'ReadWritePaths=-"/data/srv/krea state"' in unit
    assert 'ReadWritePaths=-"/data/srv/krea output"' in unit
    assert 'ReadWritePaths=-"/data/srv/krea jobs"' in unit
    assert 'ReadWritePaths=-"/data/srv/krea idle"' in unit
    assert 'ReadWritePaths=-"/data/srv/krea probes"' in unit
    assert 'ReadWritePaths=-"/data/log/krea custom"' in unit
    assert 'ReadWritePaths=-"/data/log/krea custom/service.log"' in unit
    assert '"\\n" in value or "\\r" in value' in script
    assert 'getattr(args, "log_file", None)' in script
    assert 'configured_path("model-root", args.model_root' in script
    assert 'configured_path("state-dir", args.state_dir)' in script
    assert 'configured_path("output-dir", args.output_dir)' in script
    assert 'configured_path("job-output-dir", args.job_output_dir)' in script
    assert 'configured_path("idle-output-dir", args.idle_output_dir)' in script


def test_installer_runtime_paths_must_be_strict_data_descendants():
    script = INSTALLER.read_text()
    validator = script[
        script.index("require_approved_runtime_path()") :
        script.index("load_effective_paths()")
    ]
    harness = (
        "set -Eeuo pipefail\n"
        'DATA_MOUNT="/data"\n'
        "fail() { printf '%s\\n' \"$*\" >&2; return 1; }\n"
        + validator
        + 'require_approved_runtime_path "state-dir" "$1"\n'
    )

    subprocess.run(
        ["bash", "-c", harness, "path-contract", "/data/imago/state"],
        check=True,
    )
    for rejected in ("/data", "/etc", "/data-other/state"):
        result = subprocess.run(
            ["bash", "-c", harness, "path-contract", rejected],
            capture_output=True,
            text=True,
        )
        assert result.returncode != 0
        assert "strict descendant" in result.stderr


def test_installer_rejects_symlinked_shared_config_before_snapshot(tmp_path):
    script = INSTALLER.read_text()
    main_flow = script[script.index("SCRIPT_DIR=") :]
    reject = main_flow.index('[[ ! -L "${CONFIG_PATH}" ]]')
    recover = main_flow.index("recover_interrupted_deployment")
    snapshot = main_flow.index("snapshot_existing_installation")

    assert reject < recover < snapshot
    secure = script[
        script.index("secure_shared_config()") :
        script.index("backup_queue_state()")
    ]
    assert "os.O_NOFOLLOW" in secure
    assert "os.fchown" in secure
    assert "os.fchmod" in secure

    target = tmp_path / "target.toml"
    target.write_text("unchanged")
    config = tmp_path / "imago.toml"
    config.symlink_to(target)
    harness = (
        "set -Eeuo pipefail\n"
        'CONFIG_PATH="$1"\n'
        'SERVICE_USER="$(id -un)"\n'
        'SERVICE_GROUP="$(id -gn)"\n'
        "fail() { printf '%s\\n' \"$*\" >&2; exit 1; }\n"
        + secure
        + "secure_shared_config\n"
    )
    result = subprocess.run(
        ["bash", "-c", harness, "config-contract", str(config)],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "must not be a symbolic link" in result.stderr
    assert target.read_text() == "unchanged"


def test_snapshot_state_dir_uses_service_home_and_app_working_directory(
    tmp_path,
):
    script = INSTALLER.read_text()
    resolver = script[
        script.index("resolve_snapshot_state_dir()") :
        script.index("backup_queue_state()")
    ]
    app_home = tmp_path / "app"
    backup = app_home / "backup"
    elsewhere = tmp_path / "elsewhere"
    backup.mkdir(parents=True)
    elsewhere.mkdir()
    (backup / "imago.toml").write_text('state-dir = "~/state"\n')
    harness = (
        "set -Eeuo pipefail\n"
        'APP_HOME="$1"\n'
        'DEPLOY_BACKUP="$2"\n'
        'DATA_MOUNT="$3"\n'
        'SERVICE_USER="$(id -un)"\n'
        + resolver
        + r'''
runuser() {
    while [[ "$#" -gt 0 && "$1" != "--" ]]; do
        shift
    done
    shift
    "$@"
}
resolve_snapshot_state_dir
'''
    )
    result = subprocess.run(
        [
            "bash",
            "-c",
            harness,
            "state-dir-contract",
            str(app_home),
            str(backup),
            str(tmp_path),
        ],
        cwd=elsewhere,
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout.strip() == str(app_home / "state")
    assert 'cd "${APP_HOME}"' in resolver
    assert 'runuser -u "${SERVICE_USER}" -- env' in resolver
    assert 'HOME="${APP_HOME}"' in resolver


def test_legacy_runtime_is_never_recursively_deleted():
    script = INSTALLER.read_text()

    assert "cleanup_legacy_runtime" not in script
    assert 'find "${APP_HOME}/src"' not in script
    assert 'find "${APP_HOME}/.venv"' not in script
    assert "legacy process may lack drain support" not in script
    assert "subsequent release-slot upgrades drain before cutover" not in script


def test_preflight_consolidates_mount_cuda_and_runtime_readiness():
    script = INSTALLER.read_text()
    preflight = script[
        script.index("service_preflight()") : script.index("service_run()")
    ]

    assert "findmnt \\" in script
    assert "--fstab \\" in script
    assert "--evaluate \\" in script
    assert "udevadm info \\" in script
    assert "udevadm trigger \\" in script
    assert "--action=change \\" in script
    assert 'timeout "${PROBE_TIMEOUT}" udevadm settle' in script
    assert 'mountpoint --quiet "${DATA_MOUNT}"' in preflight
    assert "refresh_data_mount_device" in preflight
    assert "systemctl daemon-reload" in preflight
    assert "systemctl reset-failed data.mount" in preflight
    assert "systemctl start data.mount" in preflight
    assert 'runtime_home="$(resolve_runtime_home)"' in preflight
    assert 'load_effective_paths "${runtime_home}"' in preflight
    assert '[[ -f "${CONFIG_PATH}" && -d "${UNIT_MODEL_ROOT}" ]]' in preflight
    assert 'timeout "${PROBE_TIMEOUT}" nvidia-modprobe' in preflight
    assert 'timeout "${PROBE_TIMEOUT}" nvidia-smi' in preflight
    assert 'timeout "${PROBE_TIMEOUT}" nvidia-modprobe -u' in preflight
    assert "-c 'import torch; torch.cuda.init()'" in preflight
    assert preflight.index("nvidia-smi") < preflight.index("nvidia-modprobe -u")
    assert "while true" not in preflight
    assert 'sleep "${RETRY_INTERVAL}"' not in preflight
    assert '|| fail "NVIDIA GPU initialization failed."' in preflight


def test_installer_removes_the_legacy_retry_unit():
    script = INSTALLER.read_text()

    assert 'systemctl disable --now "${SERVICE_NAME}-retry.service"' in script
    assert 'rm -f "/etc/systemd/system/${SERVICE_NAME}-retry.service"' in script


def test_installer_verifies_the_uv_bootstrap_script():
    script = INSTALLER.read_text()

    assert (
        'UV_INSTALLER_SHA256="${UV_INSTALLER_SHA256:-'
        "a7e3924ea1cd06bf1518c577d635c624ae2e2db030e0fc8ff8cf426224384e17"
        '}"'
    ) in script
    assert "sha256sum --check --status" in script
    assert script.index("sha256sum --check --status") < script.index(
        'sh "${UV_INSTALLER}"'
    )


def test_installer_resets_only_an_existing_failed_service():
    script = INSTALLER.read_text()

    failed_check = 'if systemctl is-failed --quiet "${SERVICE_NAME}.service"; then'
    reset = 'systemctl reset-failed "${SERVICE_NAME}.service"'
    assert failed_check in script
    assert reset in script
    assert script.index(failed_check) < script.index(reset)
