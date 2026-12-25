"""Systemd deployment assets."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import urllib.error
from pathlib import Path

import pytest

from imago import deployment


ROOT = Path(__file__).resolve().parents[1]
INSTALLER = ROOT / "deploy" / "install-imago-service.sh"


def rendered_unit() -> str:
    result = subprocess.run(
        [str(INSTALLER), "--print-unit"],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "IMAGO_SERVICE_USER": "admin"},
    )
    return result.stdout


def test_service_installer_has_valid_bash_syntax():
    assert INSTALLER.stat().st_mode & 0o111
    subprocess.run(["bash", "-n", str(INSTALLER)], check=True)
    assert "set -Eeuo pipefail" in INSTALLER.read_text()


def test_service_driver_exposes_the_source_drain_check_to_any_caller():
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"IMAGO_SERVICE_USER", "SUDO_USER"}
    }
    result = subprocess.run(
        [str(INSTALLER), "--check-source-drained", "extra"],
        capture_output=True, text=True, env=env,
    )
    assert result.returncode != 0
    assert "--check-source-drained does not accept arguments" in result.stderr
    assert 'service_run --check-source-drained' in INSTALLER.read_text()


def test_service_user_comes_from_the_environment_or_sudo():
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"IMAGO_SERVICE_USER", "SUDO_USER"}
    }
    missing = subprocess.run(
        [str(INSTALLER), "--print-unit"], capture_output=True, text=True, env=env
    )
    assert missing.returncode != 0
    assert "IMAGO_SERVICE_USER" in missing.stderr
    via_sudo = subprocess.run(
        [str(INSTALLER), "--print-unit"],
        check=True,
        capture_output=True,
        text=True,
        env={**env, "SUDO_USER": "operator"},
    ).stdout
    assert "User=operator" in via_sudo
    explicit = subprocess.run(
        [str(INSTALLER), "--print-unit"],
        check=True,
        capture_output=True,
        text=True,
        env={**env, "SUDO_USER": "operator", "IMAGO_SERVICE_USER": "renderer"},
    ).stdout
    assert "User=renderer" in explicit


def test_service_installer_preserves_existing_deploy_behaviors():
    script = INSTALLER.read_text()

    assert 'APP_HOME="/data/imago"' in script
    assert 'DEPLOY_MARKER="/run/imago-deploying"' in script
    assert 'DEPLOY_MARKER_TEMP="${DEPLOY_MARKER}.new"' in script
    assert 'DEPLOY_STATE_DIR="/var/lib/imago-deploy"' in script
    assert (
        'TRANSACTION_JOURNAL="${DEPLOY_STATE_DIR}/transaction"'
        in script
    )
    assert 'DEPLOY_MARKER="${APP_HOME}/' not in script
    assert 'RUNTIME_DIR="${APP_HOME}/runtime"' in script
    assert 'RELEASE_A="${RELEASES_DIR}/release-a"' in script
    assert 'RELEASE_B="${RELEASES_DIR}/release-b"' in script
    assert 'CURRENT_LINK="${RUNTIME_DIR}/current"' in script
    assert 'MODEL_ROOT="/data/ComfyUI/models"' in script
    assert 'SERVICE_USER="${IMAGO_SERVICE_USER:-}"' in script
    assert 'SERVICE_USER="${SUDO_USER}"' in script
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
    assert "require_approved_runtime_path" in script
    assert "secure_shared_config" in script
    assert "os.O_NOFOLLOW" in script
    assert 'chown "${SERVICE_USER}:${SERVICE_GROUP}" "${CONFIG_PATH}"' not in script
    assert 'chmod 0660 "${CONFIG_PATH}"' not in script
    assert "--pipeline PROFILE" in script
    assert "--upgrade-profile" not in script
    # A reference mode is ordinary configuration, not an installer option.
    assert "identity" not in script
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
    assert marker < stop < queue_backup < unit_install < daemon_reload
    assert daemon_reload < release_flush < snapshot_flush
    assert snapshot_flush < link < atomic_move < app_home_flush
    assert app_home_flush < switched_journal
    assert 'STAGED_RELEASE="${RELEASE_B}"' in script
    assert 'STAGED_RELEASE="${RELEASE_A}"' in script
    assert 'clear_fixed_tree "${STAGED_RELEASE}"' in script
    assert 'clear_fixed_tree "${RELEASES_DIR}"' not in script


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

    recovery = script[
        script.index("recover_interrupted_deployment()") :
        script.index("choose_inactive_release()")
    ]
    # Recovery owns the journal before the rollback restarts the service, so
    # the service does not see the interrupted installer's dead PID.
    assert recovery.index("mark_transaction_state transaction-active") < recovery.index(
        'rollback_deployment "Interrupted deployment detected."'
    )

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
mark_transaction_state() {
    printf 'journal owned: %s\n' "$1" >&2
}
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
    assert "journal owned: transaction-active" in recovered.stderr


def test_rollback_restores_the_previous_release_without_uv():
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
        'install -d -m 0700 -o root -g root "${DEPLOY_BACKUP}"'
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

require_approved_runtime_path() {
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
    assert "User=admin" in unit
    assert "Group=admin" in unit
    assert "Environment=IMAGO_SERVICE_USER=admin" in unit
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
        "/var/lib/imago-deploy/transaction"
    ) in unit
    assert "Environment=PYTORCH_ALLOC_CONF=expandable_segments:True" in unit
    assert "Environment=TORCHINDUCTOR_FX_GRAPH_CACHE=1" in unit
    assert "Environment=CUDA_CACHE_MAXSIZE=2147483648" in unit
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
        'SERVICE_USER="admin"\n'
        'SERVICE_GROUP="admin"\n'
        'SERVICE_DRIVER="/usr/local/libexec/imago-service"\n'
        'DEPLOY_MARKER="/run/imago-deploying"\n'
        'TRANSACTION_JOURNAL="/var/lib/imago-deploy/transaction"\n'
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


def test_runtime_home_requires_an_installed_release(tmp_path):
    script = INSTALLER.read_text()
    resolver = script[
        script.index("resolve_runtime_home()") :
        script.index("require_approved_runtime_path()")
    ]
    harness = (
        "set -Eeuo pipefail\n"
        "fail() { printf '%s\\n' \"$*\" >&2; exit 1; }\n"
        'CURRENT_LINK="$1"\n'
        + resolver
        + "resolve_runtime_home\n"
    )
    link = tmp_path / "current"

    missing = subprocess.run(
        ["bash", "-c", harness, "resolver", str(link)],
        capture_output=True,
        text=True,
    )
    assert missing.returncode == 1
    assert "not a symbolic link to an installed release" in missing.stderr

    release = tmp_path / "release-a"
    release.mkdir()
    link.symlink_to(release)
    installed = subprocess.run(
        ["bash", "-c", harness, "resolver", str(link)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert installed.stdout.strip() == str(release.resolve())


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


def test_sync_gpu_cache_arch_clears_compiled_caches_only_on_arch_change(tmp_path):
    script = INSTALLER.read_text()
    sync_fn = script[
        script.index("sync_gpu_cache_arch()") :
        script.index("log_gpu_acceleration_profile()")
    ]
    cache_dir = tmp_path / "cache"
    inductor_dir = tmp_path / "inductor"
    for sub in (cache_dir / "triton", cache_dir / "nv", inductor_dir):
        sub.mkdir(parents=True)
        (sub / "artifact.bin").write_text("cached")

    harness = (
        "set -Eeuo pipefail\n"
        'CACHE_DIR="$1"\n'
        'INDUCTOR_CACHE_DIR="$2"\n'
        'MOCK_ARCH="$3"\n'
        "PROBE_TIMEOUT=5\n"
        'SERVICE_USER="$(id -un)"\n'
        'SERVICE_GROUP="$(id -gn)"\n'
        "service_log() { printf '%s\\n' \"$*\"; }\n"
        "timeout() { shift; \"$@\"; }\n"
        "nvidia-smi() { printf '%s\\n' \"${MOCK_ARCH}\"; }\n"
        "runuser() { while [[ \"$#\" -gt 0 && \"$1\" != \"--\" ]]; do shift; done; shift; \"$@\"; }\n"
        + sync_fn
        + "\nsync_gpu_cache_arch\n"
    )

    # First run records 9.0 without deleting existing caches
    subprocess.run(
        ["bash", "-c", harness, "arch-test", str(cache_dir), str(inductor_dir), "9.0"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert (cache_dir / "gpu-arch").read_text().strip() == "9.0"
    assert (inductor_dir / "artifact.bin").exists()
    assert (cache_dir / "triton" / "artifact.bin").exists()
    assert (cache_dir / "nv" / "artifact.bin").exists()

    # Same arch (9.0) preserves warm caches
    subprocess.run(
        ["bash", "-c", harness, "arch-test", str(cache_dir), str(inductor_dir), "9.0"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert (inductor_dir / "artifact.bin").exists()

    # Changed arch (9.0 -> 8.0) wipes stale compiled caches and updates marker
    res = subprocess.run(
        ["bash", "-c", harness, "arch-test", str(cache_dir), str(inductor_dir), "8.0"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "9.0 -> 8.0" in res.stdout
    assert (cache_dir / "gpu-arch").read_text().strip() == "8.0"
    assert not (inductor_dir / "artifact.bin").exists()
    assert not (cache_dir / "triton" / "artifact.bin").exists()
    assert not (cache_dir / "nv" / "artifact.bin").exists()

