"""Systemd deployment assets."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INSTALLER = ROOT / "deploy" / "install-krea2pipe-service.sh"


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


def test_service_installer_provisions_requested_paths():
    script = INSTALLER.read_text()

    assert 'APP_HOME="/data/krea2"' in script
    assert 'MODEL_ROOT="/data/ComfyUI/models"' in script
    assert 'SERVICE_USER="azureuser"' in script
    assert "dpkg-query -W -f='${Status}' python3-dev" in script
    assert "apt-get update" in script
    assert "DEBIAN_FRONTEND=noninteractive apt-get install" in script
    assert "--no-install-recommends" in script
    assert "python3-dev" in script
    assert script.index("python3-dev") < script.rindex('"${APP_HOME}/bin/uv" sync')
    assert 'UV_VERSION="${UV_VERSION:-0.12.3}"' in script
    assert 'elif [[ -x "${APP_HOME}/bin/uv" ]]' in script
    assert '"${sudo_home}/.local/bin/uv"' in script
    assert "https://astral.sh/uv/${UV_VERSION}/install.sh" in script
    assert "curl --proto '=https' --proto-redir '=https' --tlsv1.2 -LsSf" in script
    assert 'wget -qO "${UV_INSTALLER}"' in script
    assert 'UV_UNMANAGED_INSTALL="${APP_HOME}/bin"' in script
    assert "UV_NO_MODIFY_PATH=1" in script
    assert "nvidia-modprobe" in script
    assert "nvidia-smi" in script
    assert 'chown -R "${SERVICE_USER}:${SERVICE_GROUP}" "${APP_HOME}"' not in script
    assert 'rsync -a --delete --chown="${SERVICE_USER}:${SERVICE_GROUP}"' in script
    assert '"${APP_HOME}/.cache" \\' in script
    assert '"${SOURCE_ROOT}/THIRD_PARTY_NOTICES.md"' in script
    assert '"${DEPLOY_BACKUP}/THIRD_PARTY_NOTICES.md"' in script
    assert "backup_queue_state" in script
    assert "restore_queue_state" in script
    assert 'RECIPES_NAME="recipes.json"' in script
    assert '".krea2pipe-source-queue.sqlite3" ".krea2pipe-source.sqlite3"' in script
    assert '"PRAGMA wal_checkpoint(TRUNCATE)"' in script
    assert 'KREA2PIPE_DEPLOY_MARKER=${DEPLOY_MARKER}' in script
    assert 'printf \'%s\\n\' "$$" >"${DEPLOY_MARKER}"' in script
    deploy_stop = script.index(
        'if systemctl is-active --quiet "${SERVICE_NAME}.service"; then',
        script.index("ROLLBACK_READY=1"),
    )
    backup_call = script.rindex("    backup_queue_state")
    source_install = script.index(
        'install -m 0644 -o "${SERVICE_USER}"',
        deploy_stop,
    )
    assert deploy_stop < backup_call < source_install
    backup_state = script[
        script.index("backup_queue_state()") : script.index(
            "restore_queue_state()"
        )
    ]
    restore_state = script[
        script.index("restore_queue_state()") : script.index(
            "rollback_deployment()"
        )
    ]
    assert '"${state_dir}/${RECIPES_NAME}"' in backup_state
    assert '"${temporary_dir}/${RECIPES_NAME}"' in backup_state
    assert 'rm -f "${state_dir}/${recipes}"' in restore_state
    recipe_restore = (
        'mv -f \\\n'
        '            "${recipe_temporary}" \\\n'
        '            "${state_dir}/${recipes}"'
    )
    assert recipe_restore in restore_state
    assert restore_state.index(
        'rm -f "${state_dir}/${recipes}"'
    ) < restore_state.index(recipe_restore)
    assert "install -d -m 2770" in script
    assert '"${APP_HOME}/state"' in script
    assert '"${APP_HOME}/job-output"' in script
    assert '"${APP_HOME}/probe-output"' in script
    assert "Probe output directory:" in script
    assert "set_config_value" not in script
    assert "--pipeline PROFILE" in script
    assert "--upgrade-profile" in script
    assert "--identity-reference FILE" in script
    assert "--enable-identity-edit" in script
    assert "--disable-identity-edit" in script
    assert 'PROFILE_COMMAND+=(--apply-profile "${PIPELINE_PROFILE}")' in script
    assert '"${APP_HOME}/.venv/bin/krea2pipe" \\' in script
    assert "--show-effective-config >/dev/null" in script
    assert 'print(f"http://{args.api_host}:{args.api_port}/health")' in script
    assert "urllib.request.urlopen" in script
    assert "health check failed" in script
    assert script.index('"${APP_HOME}/bin/uv" sync') < script.index(
        'PROFILE_COMMAND=('
    )
    assert '"${APP_HOME}/bin/uv" sync' in script
    assert 'SERVICE_DRIVER="/usr/local/libexec/krea2pipe-service"' in script
    assert 'install -m 0755 "${BASH_SOURCE[0]}" "${SERVICE_DRIVER}"' in script
    assert 'install -m 0644 <(render_unit) "${UNIT_PATH}"' in script
    assert 'sources = ["/data/krea2/prompts/**/*.txt"]' in script
    assert "systemctl enable --now" in script


def test_queue_state_rollback_restores_recipe_store_and_database(tmp_path):
    script = INSTALLER.read_text()
    state_functions = script[: script.index("rollback_deployment()")]
    harness = state_functions + r'''
STATE_DIR="$1"
DEPLOY_BACKUP="$2"
APP_HOME="$3"
QUEUE_NAMES=("queue.sqlite3")
RECIPES_NAME="recipes.json"
SERVICE_USER="$(id -un)"
SERVICE_GROUP="$(id -gn)"

resolve_state_dir() {
    printf '%s\n' "${STATE_DIR}"
}

runuser() {
    while [[ "$#" -gt 0 && "$1" != "--" ]]; do
        shift
    done
    shift
    "$@"
}

backup_queue_state
printf 'mutated queue' >"${STATE_DIR}/queue.sqlite3"
printf 'new recipes' >"${STATE_DIR}/${RECIPES_NAME}"
restore_queue_state
'''

    for had_recipe in (False, True):
        case_root = tmp_path / ("present" if had_recipe else "absent")
        state_dir = case_root / "state"
        backup_dir = case_root / "backup"
        app_home = case_root / "app"
        state_dir.mkdir(parents=True)
        backup_dir.mkdir()
        python_path = app_home / ".venv" / "bin" / "python"
        python_path.parent.mkdir(parents=True)
        python_path.symlink_to(sys.executable)
        queue_path = state_dir / "queue.sqlite3"
        with sqlite3.connect(queue_path) as database:
            database.execute("CREATE TABLE marker (value TEXT)")
            database.execute("INSERT INTO marker VALUES ('before')")
        recipe_path = state_dir / "recipes.json"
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
                str(app_home),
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


def test_generated_systemd_unit_has_one_restart_path():
    unit = rendered_unit()

    assert "User=azureuser" in unit
    assert "Group=azureuser" in unit
    assert (
        "After=cloud-init.service data.mount local-fs.target "
        "nvidia-persistenced.service"
    ) in unit
    assert "Wants=data.mount nvidia-persistenced.service" in unit
    assert "ExecStartPre=+/usr/local/libexec/krea2pipe-service --service-preflight" in unit
    assert "ExecStart=/usr/local/libexec/krea2pipe-service --service-run" in unit
    assert "ReadOnlyPaths=-/data/ComfyUI/models" in unit
    assert "ReadWritePaths=-/data/krea2" in unit
    assert (
        "Environment=KREA2PIPE_DEPLOY_MARKER="
        "/data/krea2/.krea2pipe-deploying"
    ) in unit
    assert "StartLimitIntervalSec=300" in unit
    assert "StartLimitBurst=5" in unit
    assert "Restart=on-failure" in unit
    assert "RestartSec=30" in unit
    assert "TimeoutStartSec=240" in unit
    assert "TimeoutStartSec=infinity" not in unit
    assert "OnFailure=" in unit
    assert "RequiresMountsFor=" not in unit
    assert "NoNewPrivileges=true" in unit


def test_preflight_consolidates_mount_and_cuda_readiness():
    script = INSTALLER.read_text()
    preflight = script[script.index("service_preflight()") : script.index("service_run()")]

    assert "findmnt \\" in script
    assert "--fstab \\" in script
    assert "--evaluate \\" in script
    assert 'udevadm info \\' in script
    assert 'udevadm trigger \\' in script
    assert "--action=change \\" in script
    assert 'timeout "${PROBE_TIMEOUT}" udevadm settle' in script
    assert 'mountpoint --quiet "${DATA_MOUNT}"' in preflight
    assert "refresh_data_mount_device" in preflight
    assert "systemctl daemon-reload" in preflight
    assert "systemctl reset-failed data.mount" in preflight
    assert "systemctl start data.mount" in preflight
    mount_recovery_steps = (
        "refresh_data_mount_device",
        "systemctl daemon-reload",
        "systemctl reset-failed data.mount",
        "systemctl start data.mount",
    )
    assert list(map(preflight.index, mount_recovery_steps)) == sorted(
        map(preflight.index, mount_recovery_steps)
    )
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

    assert (
        'systemctl disable --now "${SERVICE_NAME}-retry.service"'
        in script
    )
    assert 'rm -f "/etc/systemd/system/${SERVICE_NAME}-retry.service"' in script


def test_installer_verifies_the_uv_bootstrap_script():
    script = INSTALLER.read_text()

    assert 'UV_INSTALLER_SHA256="${UV_INSTALLER_SHA256:-' in script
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
