"""Systemd deployment assets."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest

from imago import deployment


ROOT = Path(__file__).resolve().parents[2]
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
    assert '["tool"]["uv"]["required-version"]' in script
    assert 'uv_is_required_version runuser -u "${SERVICE_USER}" -- "${BIN_DIR}/uv"' in script
    assert ".local/bin/uv" not in script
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
    assert "from imago.backup import DATABASES, STATE_FILES" in script
    assert ".sqlite3" not in script
    assert '"PRAGMA wal_checkpoint(TRUNCATE)"' in script
    assert 'IMAGO_DEPLOY_MARKER=${DEPLOY_MARKER}' in script
    assert "publish_deploy_marker drain" in script
    assert "publish_deploy_marker starting" in script
    assert "install -d -m 2770" in script
    assert '"${UNIT_STATE_DIR}"' in script
    assert '"${UNIT_MEDIA_DIR}"' in script
    for stale in ("output-dir", "OUTPUT_DIR"):
        assert stale not in script
    assert "Media directory:" in script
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
    assert 'render_unit >"${UNIT_PATH_TEMP}"' in script
    assert "<(render_unit)" not in script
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
    source_copy = install_flow.index(
        '"${SOURCE_ROOT}/backend/" "${STAGED_RELEASE}/backend/"'
    )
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
    unit_install = install_flow.index(
        'mv -f -- "${UNIT_PATH_TEMP}" "${UNIT_PATH}"'
    )
    daemon_reload = install_flow.index("systemctl daemon-reload", unit_install)

    assert stage < source_copy < sync < validate < marker
    store_check = install_flow.index('check_release_stores "${STAGED_RELEASE}"')
    assert validate < store_check < marker
    assert marker < stop < queue_backup < unit_install < daemon_reload
    assert daemon_reload < release_flush < snapshot_flush
    assert snapshot_flush < link < atomic_move < app_home_flush
    assert 'STAGED_RELEASE="${RELEASE_B}"' in script
    assert 'STAGED_RELEASE="${RELEASE_A}"' in script
    assert 'clear_fixed_tree "${STAGED_RELEASE}"' in script
    assert 'clear_fixed_tree "${RELEASES_DIR}"' not in script


def test_the_staged_release_checks_the_stores_as_the_service_account():
    script = INSTALLER.read_text()
    check = script[
        script.index("check_release_stores() {") :
        script.index("require_model_root_access() {")
    ]
    assert 'runuser -u "${SERVICE_USER}"' in check
    assert '"${runtime_home}/.venv/bin/imago"' in check
    assert '--config "${CONFIG_PATH}"' in check
    assert "--check-stores" in check
    assert "fail " in check


def _rollback_stop(tmp_path: Path, states: list[str]) -> list[str]:
    """The systemctl calls stop_service_for_rollback makes while the service
    reports ``states`` one poll at a time (the last one from then on)."""
    script = INSTALLER.read_text()
    function = script[
        script.index("stop_service_for_rollback() {") :
        script.index("rollback_deployment() {")
    ]
    calls = tmp_path / "calls"
    state_file = tmp_path / "states"
    tmp_path.mkdir(parents=True)
    state_file.write_text("\n".join(states) + "\n")
    harness = (
        "set -Eeuo pipefail\n"
        'SERVICE_NAME="imago"\nROLLBACK_STOP_TIMEOUT=3\n'
        + function
        + r'''
sleep() { :; }
systemctl() {
    printf '%s\n' "$*" >>"${CALLS}"
    if [[ "$1" == "show" ]]; then
        local state
        state="$(head -n 1 "${STATES}")"
        if [[ "$(wc -l <"${STATES}")" -gt 1 ]]; then
            sed -i 1d "${STATES}"
        fi
        printf '%s\n' "${state}"
    fi
}
stop_service_for_rollback
'''
    )
    subprocess.run(
        ["bash", "-c", harness],
        check=True,
        env={**os.environ, "CALLS": str(calls), "STATES": str(state_file)},
    )
    return calls.read_text().splitlines()


def test_rollback_stop_does_not_wait_out_the_drain(tmp_path):
    stopped = _rollback_stop(tmp_path / "drained", ["active", "deactivating", "inactive"])
    assert stopped[0] == "stop --no-block imago.service"
    assert not any(call.startswith("kill") for call in stopped)
    assert stopped[-1] == "stop imago.service"

    killed = _rollback_stop(tmp_path / "draining", ["deactivating"])
    assert killed[0] == "stop --no-block imago.service"
    assert killed.count("show --property=ActiveState --value imago.service") == 4
    assert killed[-2:] == ["kill --signal=SIGKILL imago.service", "stop imago.service"]

    script = INSTALLER.read_text()
    rollback = script[script.index("rollback_deployment() {") : script.index("fail() {")]
    assert "stop_service_for_rollback || rollback_failed=1" in rollback
    assert 'systemctl stop "${SERVICE_NAME}.service"' not in rollback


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


def test_release_holds_exactly_the_source_studio_build():
    """Earlier releases' hashed web assets are not carried forward."""
    script = INSTALLER.read_text()
    install_flow = script[script.rindex("\nchoose_inactive_release\n") :]

    clear = install_flow.index('clear_fixed_tree "${STAGED_RELEASE}"')
    copy = install_flow.index(
        'rsync -a --delete --chown="${SERVICE_USER}:${SERVICE_GROUP}" \\\n'
        '    "${SOURCE_ROOT}/backend/" "${STAGED_RELEASE}/backend/"'
    )
    sync = install_flow.index('"${BIN_DIR}/uv" sync')
    assert clear < copy < sync
    assert "web/assets" not in script
    assert "--ignore-existing" not in script
    assert "PREVIOUS_RUNTIME" not in script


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
        script.index("publish_transaction_journal()") :
        script.index("clear_transaction_journal()")
    ]
    write = journal.index('transaction_record >"${TRANSACTION_JOURNAL_TEMP}"')
    sync_file = journal.index('sync -f "${TRANSACTION_JOURNAL_TEMP}"')
    publish = journal.index(
        'mv -f -- "${TRANSACTION_JOURNAL_TEMP}" "${TRANSACTION_JOURNAL}"'
    )
    sync_dir = journal.index('sync -f "${DEPLOY_STATE_DIR}"', publish)
    assert write < sync_file < publish < sync_dir
    assert "chmod 0644" in journal
    # Only the journal records transaction progress; no other state file is
    # written or read.
    assert "mark_transaction_state" not in script
    for stale in ("service-stopped", "current-switched", "queue-ready"):
        assert stale not in script

    snapshot = script[
        script.index("snapshot_existing_installation()") :
        script.index("choose_inactive_release()")
    ]
    assert "publish_transaction_journal" in snapshot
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
    assert recovery.index("publish_transaction_journal") < recovery.index(
        'rollback_deployment "Interrupted deployment detected."'
    )

    main_flow = script[script.index('[[ "${EUID}" -eq 0 ]]') :]
    recover = main_flow.index("recover_interrupted_deployment")
    replace_snapshot = main_flow.index("snapshot_existing_installation", recover)
    assert recover < replace_snapshot

    transaction_journal = tmp_path / "transaction"
    transaction_journal.write_text("transaction-active 123 boot 456\n")
    harness = (
        "set -Eeuo pipefail\n"
        'TRANSACTION_JOURNAL="$1"\n'
        "RECOVERING_INTERRUPTED=0\n"
        "SERVICE_STOPPED=0\n"
        + recovery
        + r'''
publish_transaction_journal() {
    printf 'journal owned\n' >&2
}
rollback_deployment() {
    printf '%s %s\n' "${RECOVERING_INTERRUPTED}" "${SERVICE_STOPPED}"
}
recover_interrupted_deployment
'''
    )
    recovered = subprocess.run(
        ["bash", "-c", harness, "recovery-contract", str(transaction_journal)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert recovered.stdout.strip() == "1 1"
    assert "interrupted Imago deployment detected" in recovered.stderr
    assert "journal owned" in recovered.stderr


def test_journal_names_the_installer_by_boot_and_start_time(tmp_path):
    """A recycled PID after a reboot does not keep a transaction live."""
    script = INSTALLER.read_text()
    publish = script[
        script.index("transaction_record()") :
        script.index("clear_transaction_journal()")
    ]
    journal = tmp_path / "transaction"
    harness = (
        "set -Eeuo pipefail\n"
        'TRANSACTION_JOURNAL="$1"\n'
        'TRANSACTION_JOURNAL_TEMP="$1.new"\n'
        'DEPLOY_STATE_DIR="$2"\n'
        + publish
        + '''
publish_transaction_journal
[[ ! -e "${TRANSACTION_JOURNAL_TEMP}" ]]
# The installer is still running while the service checks the journal.
"$3" -c 'import sys
from pathlib import Path
from imago import deployment
print(deployment.deployment_transaction_abandoned(Path(sys.argv[1])))' "$1"
'''
    )
    result = subprocess.run(
        [
            "bash", "-c", harness, "journal-contract",
            str(journal), str(tmp_path), sys.executable,
        ],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "backend")},
    )
    assert result.stdout.strip() == "False"
    kind, _pid, boot_id, _start_time = journal.read_text().split()
    assert kind == "transaction-active"
    assert boot_id == deployment.BOOT_ID_PATH.read_text().strip()
    # Once the installer has exited, the same record is abandoned.
    assert deployment.deployment_transaction_abandoned(journal)

    # A live process with the recorded PID is not the installer when it
    # started at another time or the host has rebooted since.
    own = deployment._process_start_time(os.getpid())
    current_boot = deployment.BOOT_ID_PATH.read_text().strip()
    for record, abandoned in (
        (f"transaction-active {os.getpid()} {current_boot} {own}", False),
        (f"transaction-active {os.getpid()} {current_boot} {int(own) + 1}", True),
        (f"transaction-active {os.getpid()} other-boot {own}", True),
        (f"transaction-active {os.getpid()}", True),
    ):
        journal.write_text(record + "\n")
        assert deployment.deployment_transaction_abandoned(journal) is abandoned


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


def test_queue_state_rollback_restores_every_listed_store(tmp_path):
    script = INSTALLER.read_text()
    state_functions = script[
        script.index("backup_queue_state()") :
        script.index("snapshot_existing_installation()")
    ]
    harness = (
        "set -Eeuo pipefail\n"
        + state_functions
        + r'''
UNIT_STATE_DIR="$1"
DEPLOY_BACKUP="$2"
SERVICE_USER="$(id -un)"
SERVICE_GROUP="$(id -gn)"
mkdir -p "${DEPLOY_BACKUP}"
touch "${DEPLOY_BACKUP}/had-config"

fail() { printf '%s\n' "$*" >&2; exit 1; }

snapshot_state_entries() {
    printf '%s\n' \
        "database queue.sqlite3" \
        "file recipes.json" \
        "file workflow-templates.json" \
        "file .imago-idle-generation.json"
}

runuser() {
    while [[ "$#" -gt 0 && "$1" != "--" ]]; do
        shift
    done
    shift
    "$@"
}

require_approved_runtime_path() {
    :
}

backup_queue_state
printf 'mutated queue' >"${UNIT_STATE_DIR}/queue.sqlite3"
printf 'stale' >"${UNIT_STATE_DIR}/queue.sqlite3-wal"
printf 'new recipes' >"${UNIT_STATE_DIR}/recipes.json"
printf 'new templates' >"${UNIT_STATE_DIR}/workflow-templates.json"
printf 'new idle state' >"${UNIT_STATE_DIR}/.imago-idle-generation.json"
printf 'unlisted' >"${UNIT_STATE_DIR}/unlisted.json"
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
        (state_dir / "workflow-templates.json").write_text("previous templates")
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
        assert not (state_dir / "queue.sqlite3-wal").exists()
        if had_recipe:
            assert recipe_path.read_text() == "previous recipes"
        else:
            assert not recipe_path.exists()
        assert (state_dir / "workflow-templates.json").read_text() == "previous templates"
        assert idle_state_path.read_text() == "previous idle state"
        assert (state_dir / "unlisted.json").read_text() == "unlisted"
        assert not list(state_dir.glob(".*.rollback.*"))


def test_rollback_snapshot_reads_the_state_list_from_backup():
    """The installer snapshots exactly the stores imago.backup names."""
    from imago import backup, batch, favorites, jobs, recipes, render_loops, workflow_templates
    from imago.db.engine import CONTROL_PLANE_DB_NAME

    script = INSTALLER.read_text()
    entries = script[
        script.index("snapshot_state_entries()") :
        script.index("backup_queue_state()")
    ]
    assert 'service_python 0 "${STAGED_RELEASE}"' in entries
    assert "from imago.backup import DATABASES, STATE_FILES" in entries

    assert backup.DATABASES == {
        batch.SOURCE_QUEUE_DATABASE_NAME,
        jobs.SUBMITTED_JOB_QUEUE_DATABASE_NAME,
        jobs.IDLE_JOB_QUEUE_DATABASE_NAME,
        CONTROL_PLANE_DB_NAME,
    }
    state = Path("/nonexistent-state")
    assert backup.STATE_FILES == {
        recipes.RecipeStore(state).path.name,
        favorites.FavoriteStore(state).path.name,
        workflow_templates.WorkflowTemplateStore(state).path.name,
        render_loops.IDLE_STATE_FILE,
        batch.THEME_PROGRESS_NAME,
    }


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
    assert 'ReadWritePaths=-"/data/imago/media"' in unit
    assert unit.count("ReadWritePaths=") == 4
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
    assert "Environment=TORCHINDUCTOR_CACHE_DIR=/var/cache/imago/inductor" in unit
    assert "Environment=HOME=/data/imago/runtime" in unit
    assert "RuntimeDirectory=" not in unit
    assert "StartLimitIntervalSec=300" in unit
    assert "StartLimitBurst=5" in unit
    assert "Restart=on-failure" in unit
    assert "RestartSec=30" in unit
    assert "TimeoutStartSec=240" in unit
    assert "TimeoutStopSec=45min" in unit
    assert "TimeoutStopSec=30" not in unit
    assert "TimeoutStartSec=infinity" not in unit
    assert "OnFailure=" not in unit
    # A failed stop does not mark the compile cache for deletion.
    assert "ExecStopPost=" not in unit
    assert "inductor-cache-dirty" not in INSTALLER.read_text()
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
        'SERVICE_ENV=("PYTHONUNBUFFERED=1" "IMAGO_SERVICE_USER=admin")\n'
        + unit_functions
        + r'''
UNIT_MODEL_ROOT="/data/models configured"
UNIT_STATE_DIR="/data/srv/krea state"
UNIT_MEDIA_DIR="/data/srv/krea media"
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
    assert 'ReadWritePaths=-"/data/srv/krea media"' in unit
    assert "Environment=PYTHONUNBUFFERED=1\nEnvironment=IMAGO_SERVICE_USER=admin\n" in unit
    assert 'ReadWritePaths=-"/data/log/krea custom"' in unit
    assert 'ReadWritePaths=-"/data/log/krea custom/service.log"' in unit
    assert '"\\n" in value or "\\r" in value' in script
    assert 'getattr(args, "log_file", None)' in script
    assert 'configured_path("model-root", args.model_root' in script
    assert 'configured_path("state-dir", args.state_dir)' in script
    assert 'configured_path("media-dir", args.media_dir)' in script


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
    # The preflight runs inside imago's start job and never reloads systemd.
    assert "daemon-reload" not in preflight
    assert "systemctl reset-failed data.mount" in preflight
    assert "systemctl start data.mount" in preflight
    assert 'runtime_home="$(resolve_runtime_home)"' in preflight
    assert 'timeout "${PROBE_TIMEOUT}" nvidia-modprobe' in preflight
    assert 'timeout "${PROBE_TIMEOUT}" nvidia-smi' in preflight
    assert 'timeout "${PROBE_TIMEOUT}" nvidia-modprobe -u' in preflight
    assert preflight.index("nvidia-smi") < preflight.index("nvidia-modprobe -u")
    # One Python start resolves paths, initialises CUDA and reports the
    # acceleration profile, after the devices exist.
    cuda = preflight.index('load_effective_paths "${runtime_home}" cuda')
    assert preflight.index("nvidia-modprobe -u") < preflight.index("sync_gpu_cache_arch") < cuda
    assert cuda < preflight.index("require_model_root_access")
    assert preflight.count(".venv/bin/python") == 0
    assert "imago.accel" not in preflight
    assert "torch.cuda.init()" in script
    assert "format_gpu_acceleration_summary" in script
    # Only a GPU architecture change clears the compile cache.
    assert "find" not in preflight
    assert "while true" not in preflight
    assert 'sleep "${RETRY_INTERVAL}"' not in preflight
    assert '|| fail "NVIDIA GPU initialization failed."' in preflight


def test_installer_verifies_the_uv_bootstrap_script():
    script = INSTALLER.read_text()

    assert (
        'UV_INSTALLER_SHA256="'
        "a7e3924ea1cd06bf1518c577d635c624ae2e2db030e0fc8ff8cf426224384e17"
        '"'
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
        script.index("secure_shared_config()")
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



def _settings_harness(script: str) -> str:
    functions = script[
        script.index("service_python()") : script.index("validate_release_config()")
    ]
    return (
        "set -Eeuo pipefail\n"
        'APP_HOME="$1"\n'
        'CONFIG_PATH="$2"\n'
        "PROBE_TIMEOUT=30\n"
        'SERVICE_USER="$(id -un)"\n'
        'SERVICE_ENV=("PYTHONPATH=$3")\n'
        "fail() { printf '%s\\n' \"$*\" >&2; exit 1; }\n"
        "require_approved_runtime_path() { :; }\n"
        "timeout() { shift; \"$@\"; }\n"
        "runuser() { while [[ \"$#\" -gt 0 && \"$1\" != \"--\" ]]; do shift; done; shift; \"$@\"; }\n"
        + functions
        + r'''
load_effective_paths "$4"
printf '%s\n' "${UNIT_MODEL_ROOT}" "${UNIT_STATE_DIR}" "${UNIT_MEDIA_DIR}" \
    "${UNIT_LOG_FILE}" "${HEALTH_URL}" "${MCP_URL}"
'''
    )


def test_effective_settings_come_from_one_python_start(tmp_path):
    """The installer and preflight read paths and probe URLs together."""
    app_home = tmp_path / "app"
    runtime = tmp_path / "release"
    (runtime / ".venv" / "bin").mkdir(parents=True)
    app_home.mkdir()
    python = runtime / ".venv" / "bin" / "python"
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    imago = runtime / ".venv" / "bin" / "imago"
    imago.write_text("#!/bin/sh\nexit 1\n")
    imago.chmod(0o755)
    config = app_home / "imago.toml"
    config.write_text(
        (ROOT / "imago.toml").read_text()
        + '\nlog-file = "logs/imago.log"\n'
    )

    result = subprocess.run(
        [
            "bash", "-c", _settings_harness(INSTALLER.read_text()), "settings",
            str(app_home), str(config), str(ROOT / "backend"), str(runtime),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout.splitlines() == [
        "/data/ComfyUI/models",
        str(app_home / "state"),
        str(app_home / "media"),
        str(app_home / "logs" / "imago.log"),
        "http://127.0.0.1:8787/health",
        "http://127.0.0.1:8790/mcp",
    ]


def test_uv_pin_lives_in_pyproject_and_is_enforced_on_every_install(tmp_path):
    import tomllib

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert pyproject["tool"]["uv"]["required-version"] == "==0.12.3"
    script = INSTALLER.read_text()
    assert "0.12.3" not in script
    assert "UV_VERSION:-" not in script

    checker = script[
        script.index("uv_is_required_version() {") :
        script.index("# Every install enforces the pin")
    ]
    for reported, accepted in (
        ("uv 0.12.3", True),
        ("uv 0.12.3 (x86_64-unknown-linux-gnu)", True),
        ("uv 0.12.30", False),
        ("uv 0.11.0 (abc 2026-01-01)", False),
    ):
        fake = tmp_path / "uv"
        fake.write_text(f"#!/bin/sh\nprintf '%s\\n' '{reported}'\n")
        fake.chmod(0o755)
        result = subprocess.run(
            [
                "bash", "-c",
                'UV_VERSION="0.12.3"\n' + checker + 'uv_is_required_version "$1"\n',
                "uv-contract", str(fake),
            ],
        )
        assert (result.returncode == 0) is accepted, reported


@pytest.mark.parametrize("phase", ["drain", "starting"])
def test_a_live_phased_deployment_marker_is_an_active_deployment(tmp_path, phase):
    marker = tmp_path / "deploying"
    marker.write_text(f"{phase} {os.getpid()}")

    assert deployment.deployment_active(marker)


@pytest.mark.parametrize("phase", ["drain", "starting"])
def test_a_dead_phased_deployment_marker_is_ignored(tmp_path, phase):
    marker = tmp_path / "deploying"
    marker.write_text(f"{phase} 999999999")

    assert not deployment.deployment_active(marker)


def test_an_out_of_range_deployment_pid_fails_closed(tmp_path):
    marker = tmp_path / "deploying"
    marker.write_text(f"starting {2**63}")

    assert deployment.deployment_active(marker)


@pytest.mark.parametrize(
    "contents",
    ["", "drain", "starting", "unknown 123", "drain nope", "-1"],
)
def test_a_malformed_deployment_marker_fails_closed(tmp_path, contents):
    marker = tmp_path / "deploying"
    marker.write_text(contents)

    assert deployment.deployment_active(marker)


def test_any_uncommitted_deployment_transaction_is_an_active_deployment(tmp_path):
    marker, journal = tmp_path / "deploying", tmp_path / "transaction"
    assert not deployment.deployment_active(None)
    assert not deployment.deployment_active(marker, journal)
    journal.write_text(f"transaction-active {os.getpid()}")

    assert deployment.deployment_active(None, journal)
    assert deployment.deployment_active(marker, journal)


def test_the_gallery_and_the_api_share_one_deployment_check():
    from imago.api import runtime as api_runtime
    from imago.api.routes import images

    assert api_runtime.deployment_active is deployment.deployment_active
    assert images.deployment_active is deployment.deployment_active
