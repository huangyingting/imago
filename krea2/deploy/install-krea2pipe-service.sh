#!/usr/bin/env bash
# This file is executed directly on Linux; .gitattributes enforces LF endings.
set -Eeuo pipefail

APP_HOME="/data/krea2"
MODEL_ROOT="/data/ComfyUI/models"
DATA_MOUNT="/data"
SERVICE_NAME="krea2pipe"
SERVICE_USER="azureuser"
SERVICE_GROUP="${SERVICE_USER}"
UNIT_PATH="/etc/systemd/system/${SERVICE_NAME}.service"
SERVICE_DRIVER="/usr/local/libexec/krea2pipe-service"
DEPLOY_MARKER="${APP_HOME}/.krea2pipe-deploying"
SUBMITTED_QUEUE_NAME=".krea2pipe-submitted-job-queue.sqlite3"
LEGACY_SUBMITTED_QUEUE_NAME="submitted-jobs.sqlite3"
RETRY_INTERVAL=30
PROBE_TIMEOUT=30
START_SERVICE=1
PIPELINE_PROFILE=""
IDENTITY_REFERENCE=""
IDENTITY_MODE=""
UPGRADE_PROFILE=0
DEPLOY_BACKUP=""
ROLLBACK_READY=0
SERVICE_WAS_ACTIVE=0
UV_VERSION="${UV_VERSION:-0.12.3}"

usage() {
    cat <<'EOF'
Usage: sudo deploy/install-krea2pipe-service.sh [OPTIONS]

Installs krea2pipe under /data/krea2 for the azureuser user and installs the
krea2pipe systemd service. Existing runtime configuration and generated output
are preserved. If uv is unavailable, the official Astral standalone installer
installs it under /data/krea2/bin without modifying shell profiles.

Options:
  --pipeline PROFILE        Apply the latest packaged profile revision.
  --upgrade-profile         Upgrade the configured profile to its latest revision.
  --identity-reference FILE Enable Identity Edit with this reference.
  --enable-identity-edit    Enable Identity Edit using the configured reference.
  --disable-identity-edit   Disable Identity Edit but retain its reference path.
  --no-start                Install and validate without starting the service.
  -h, --help                Show this help.

If no profile or Identity Edit option is supplied, the existing pipeline
configuration is preserved. Operational settings such as sources, state,
output, API, and logging remain independent of profile updates.

Environment:
  UV_BIN      Use a specific existing uv executable.
  UV_VERSION  Bootstrap this uv version when installation is needed (default: 0.12.3).
EOF
}

fail() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

service_log() {
    printf 'krea2pipe preflight: %s\n' "$*" >&2
}

refresh_data_mount_device() {
    local device
    local device_path

    device="$(findmnt \
        --fstab \
        --evaluate \
        --target "${DATA_MOUNT}" \
        --raw \
        --noheadings \
        --output SOURCE 2>/dev/null)" || return 0
    [[ -b "${device}" ]] || return 0

    device_path="$(udevadm info \
        --query=path \
        --name="${device}" 2>/dev/null)" || return 0
    if ! udevadm trigger \
        --action=change \
        "/sys${device_path}" \
        || ! timeout "${PROBE_TIMEOUT}" udevadm settle; then
        service_log "failed to refresh udev metadata for ${device}"
    fi
}

service_preflight() {
    [[ "${EUID}" -eq 0 ]] || fail "Service preflight must run as root."

    while true; do
        if ! mountpoint --quiet "${DATA_MOUNT}"; then
            service_log "${DATA_MOUNT} is not mounted; retrying data.mount"
            refresh_data_mount_device
            systemctl daemon-reload
            systemctl reset-failed data.mount
            if timeout "${PROBE_TIMEOUT}" systemctl start data.mount; then
                continue
            fi
        elif [[ ! -x "${APP_HOME}/.venv/bin/python" \
            || ! -x "${APP_HOME}/.venv/bin/krea2pipe" \
            || ! -f "${APP_HOME}/krea2pipe.toml" \
            || ! -d "${MODEL_ROOT}" ]]; then
            service_log "application, configuration, or models are unavailable"
        elif ! timeout "${PROBE_TIMEOUT}" nvidia-modprobe >/dev/null 2>&1; then
            service_log "NVIDIA kernel devices are unavailable"
        elif ! timeout "${PROBE_TIMEOUT}" nvidia-smi \
            --query-gpu=name --format=csv,noheader >/dev/null 2>&1; then
            service_log "NVIDIA GPU initialization failed"
        elif ! timeout "${PROBE_TIMEOUT}" nvidia-modprobe -u >/dev/null 2>&1; then
            service_log "NVIDIA UVM initialization failed"
        elif ! timeout "${PROBE_TIMEOUT}" runuser -u "${SERVICE_USER}" -- env \
            HOME="${APP_HOME}" \
            "${APP_HOME}/.venv/bin/python" \
            -c 'import torch; torch.cuda.init()' >/dev/null 2>&1; then
            service_log "PyTorch CUDA initialization failed"
        else
            if [[ -e /var/cache/krea2pipe/.inductor-cache-dirty ]]; then
                if [[ -d /var/cache/krea2pipe/inductor ]]; then
                    find /var/cache/krea2pipe/inductor -mindepth 1 -delete
                fi
                rm -f /var/cache/krea2pipe/.inductor-cache-dirty
            fi
            service_log "data mount and CUDA are ready"
            return
        fi

        sleep "${RETRY_INTERVAL}"
    done
}

service_run() {
    cd "${APP_HOME}"
    exec "${APP_HOME}/.venv/bin/krea2pipe" \
        --config "${APP_HOME}/krea2pipe.toml"
}

cleanup_deploy_backup() {
    if [[ -n "${DEPLOY_BACKUP}" && -d "${DEPLOY_BACKUP}" ]]; then
        find "${DEPLOY_BACKUP}" -mindepth 1 -delete
        rmdir "${DEPLOY_BACKUP}"
    fi
}

resolve_state_dir() {
    runuser -u "${SERVICE_USER}" -- env \
        HOME="${APP_HOME}" \
        "${APP_HOME}/.venv/bin/python" \
        -c 'import sys
import tomllib
from pathlib import Path

with open(sys.argv[1], "rb") as handle:
    configured = tomllib.load(handle).get("state-dir", "state")
if not isinstance(configured, str) or not configured:
    raise SystemExit("state-dir must be a non-empty string")
path = Path(configured).expanduser()
if not path.is_absolute():
    path = Path(sys.argv[2]) / path
print(path.resolve())' \
        "${CONFIG_PATH}" \
        "${APP_HOME}"
}

backup_submitted_job_queue() {
    local backup_dir="${DEPLOY_BACKUP}/submitted-job-state"
    local temporary_dir="${backup_dir}.tmp"
    local database
    local name
    local state_dir

    state_dir="$(resolve_state_dir)"
    install -d "${temporary_dir}"
    printf '%s\n' "${state_dir}" >"${temporary_dir}/state-dir"
    for name in "${SUBMITTED_QUEUE_NAME}" "${LEGACY_SUBMITTED_QUEUE_NAME}"; do
        database="${state_dir}/${name}"
        [[ -f "${database}" ]] || continue
        runuser -u "${SERVICE_USER}" -- env \
            HOME="${APP_HOME}" \
            "${APP_HOME}/.venv/bin/python" \
            -c 'import sqlite3
import sys

database = sqlite3.connect(sys.argv[1], timeout=30)
try:
    busy, _log_frames, _checkpointed = database.execute(
        "PRAGMA wal_checkpoint(TRUNCATE)"
    ).fetchone()
    if busy:
        raise SystemExit(f"submitted-job queue is busy: {sys.argv[1]}")
finally:
    database.close()' \
            "${database}"
        cp -a "${database}" "${temporary_dir}/${name}"
    done
    mv "${temporary_dir}" "${backup_dir}"
}

restore_submitted_job_queue() {
    local backup_dir="${DEPLOY_BACKUP}/submitted-job-state"
    local database
    local name
    local state_dir
    local temporary

    [[ -f "${backup_dir}/state-dir" ]] || return 0
    state_dir="$(cat "${backup_dir}/state-dir")"
    if [[ ! -d "${state_dir}" ]]; then
        install -d -m 2770 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
            "${state_dir}" || return 1
    fi
    for name in "${SUBMITTED_QUEUE_NAME}" "${LEGACY_SUBMITTED_QUEUE_NAME}"; do
        [[ -f "${backup_dir}/${name}" ]] || continue
        temporary="${state_dir}/.${name}.rollback.$$"
        cp -a "${backup_dir}/${name}" "${temporary}" || return 1
    done
    for name in "${SUBMITTED_QUEUE_NAME}" "${LEGACY_SUBMITTED_QUEUE_NAME}"; do
        database="${state_dir}/${name}"
        rm -f "${database}" "${database}-wal" "${database}-shm" || return 1
        if [[ -f "${backup_dir}/${name}" ]]; then
            temporary="${state_dir}/.${name}.rollback.$$"
            mv -f "${temporary}" "${database}" || return 1
        fi
    done
}

rollback_deployment() {
    local reason="$1"

    trap - ERR
    set +e
    if [[ "${ROLLBACK_READY}" -eq 1 ]]; then
        systemctl stop "${SERVICE_NAME}.service"
        rsync -a --delete "${DEPLOY_BACKUP}/src/" "${APP_HOME}/src/"
        cp -a \
            "${DEPLOY_BACKUP}/README.md" \
            "${DEPLOY_BACKUP}/pyproject.toml" \
            "${DEPLOY_BACKUP}/uv.lock" \
            "${APP_HOME}/"
        if [[ -f "${DEPLOY_BACKUP}/THIRD_PARTY_NOTICES.md" ]]; then
            cp -a \
                "${DEPLOY_BACKUP}/THIRD_PARTY_NOTICES.md" \
                "${APP_HOME}/THIRD_PARTY_NOTICES.md"
        else
            rm -f "${APP_HOME}/THIRD_PARTY_NOTICES.md"
        fi
        cp -a "${DEPLOY_BACKUP}/krea2pipe.toml" "${CONFIG_PATH}"
        if [[ -f "${DEPLOY_BACKUP}/service-driver" ]]; then
            cp -a "${DEPLOY_BACKUP}/service-driver" "${SERVICE_DRIVER}"
        fi
        if [[ -f "${DEPLOY_BACKUP}/service-unit" ]]; then
            cp -a "${DEPLOY_BACKUP}/service-unit" "${UNIT_PATH}"
        fi
        if ! restore_submitted_job_queue; then
            rm -f "${DEPLOY_MARKER}"
            cleanup_deploy_backup
            printf 'Error: %s Queue rollback failed; service remains stopped.\n' \
                "${reason}" >&2
            exit 1
        fi
        rm -f "${DEPLOY_MARKER}"
        runuser -u "${SERVICE_USER}" -- env \
            HOME="${APP_HOME}" \
            UV_CACHE_DIR="${APP_HOME}/.cache/uv" \
            "${APP_HOME}/bin/uv" sync \
                --project "${APP_HOME}" \
                --frozen \
                --no-dev
        systemctl daemon-reload
        if [[ "${SERVICE_WAS_ACTIVE}" -eq 1 ]]; then
            systemctl enable --now "${SERVICE_NAME}.service"
        fi
    fi
    cleanup_deploy_backup
    if [[ "${ROLLBACK_READY}" -eq 1 ]]; then
        printf 'Error: %s Previous deployment restored.\n' "${reason}" >&2
    else
        printf 'Error: %s\n' "${reason}" >&2
    fi
    exit 1
}

render_unit() {
    cat <<EOF
[Unit]
Description=Krea2 renderer and local image API
After=cloud-init.service data.mount local-fs.target nvidia-persistenced.service
Wants=data.mount nvidia-persistenced.service
StartLimitIntervalSec=300
StartLimitBurst=5
OnFailure=

[Service]
Type=simple
User=${SERVICE_USER}
Group=${SERVICE_GROUP}
Environment=HOME=${APP_HOME}
Environment=PYTHONUNBUFFERED=1
Environment=TORCHINDUCTOR_CACHE_DIR=/var/cache/krea2pipe/inductor
Environment=KREA2PIPE_DEPLOY_MARKER=${DEPLOY_MARKER}
CacheDirectory=krea2pipe
ExecStartPre=+${SERVICE_DRIVER} --service-preflight
ExecStart=${SERVICE_DRIVER} --service-run
ExecStopPost=/bin/sh -c 'if [ "\$SERVICE_RESULT" != "success" ]; then touch /var/cache/krea2pipe/.inductor-cache-dirty; fi'
Restart=on-failure
RestartSec=${RETRY_INTERVAL}
TimeoutStartSec=infinity
KillSignal=SIGINT
TimeoutStopSec=30
SuccessExitStatus=130 SIGINT
UMask=0027
NoNewPrivileges=true
PrivateTmp=true
ProtectHome=true
ProtectSystem=strict
ReadOnlyPaths=-${MODEL_ROOT}
ReadWritePaths=-${APP_HOME}

[Install]
WantedBy=multi-user.target
EOF
}

case "${1:-}" in
    --service-preflight)
        [[ "$#" -eq 1 ]] || fail "--service-preflight does not accept arguments."
        service_preflight
        exit
        ;;
    --service-run)
        [[ "$#" -eq 1 ]] || fail "--service-run does not accept arguments."
        service_run
        exit
        ;;
    --print-unit)
        [[ "$#" -eq 1 ]] || fail "--print-unit does not accept arguments."
        render_unit
        exit
        ;;
esac

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

while [[ "$#" -gt 0 ]]; do
    case "$1" in
        --no-start)
            START_SERVICE=0
            shift
            ;;
        --pipeline)
            [[ "$#" -ge 2 ]] || fail "--pipeline requires a profile name."
            PIPELINE_PROFILE="$2"
            shift 2
            ;;
        --upgrade-profile)
            UPGRADE_PROFILE=1
            shift
            ;;
        --identity-reference)
            [[ "$#" -ge 2 ]] || fail "--identity-reference requires a file."
            IDENTITY_REFERENCE="$2"
            shift 2
            ;;
        --enable-identity-edit)
            [[ -z "${IDENTITY_MODE}" ]] || fail \
                "Choose only one Identity Edit enable/disable option."
            IDENTITY_MODE="enable"
            shift
            ;;
        --disable-identity-edit)
            [[ -z "${IDENTITY_MODE}" ]] || fail \
                "Choose only one Identity Edit enable/disable option."
            IDENTITY_MODE="disable"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            usage >&2
            fail "Unknown argument: $1"
            ;;
    esac
done

[[ -z "${PIPELINE_PROFILE}" || "${UPGRADE_PROFILE}" -eq 0 ]] || fail \
    "--pipeline and --upgrade-profile cannot be combined."
[[ -z "${IDENTITY_REFERENCE}" || "${IDENTITY_MODE}" != "disable" ]] || fail \
    "--identity-reference and --disable-identity-edit cannot be combined."

[[ "${EUID}" -eq 0 ]] || fail "Run this installer as root, for example with sudo."

for command in chmod cp find findmnt getent install mktemp mountpoint \
    nvidia-modprobe nvidia-smi rsync runuser sh systemctl timeout udevadm \
    usermod; do
    command -v "${command}" >/dev/null || fail "Required command not found: ${command}"
done

if ! command -v dpkg-query >/dev/null \
    || [[ "$(dpkg-query -W -f='${Status}' python3-dev 2>/dev/null || true)" \
        != "install ok installed" ]]; then
    command -v apt-get >/dev/null || fail \
        "python3-dev is required, but apt-get is unavailable."
    apt-get update
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        python3-dev
fi

UV_SOURCE=""
if [[ -n "${UV_BIN:-}" ]]; then
    [[ -x "${UV_BIN}" ]] || fail "UV_BIN is not executable: ${UV_BIN}"
    UV_SOURCE="${UV_BIN}"
elif [[ -x "${APP_HOME}/bin/uv" ]]; then
    UV_SOURCE="${APP_HOME}/bin/uv"
elif command -v uv >/dev/null; then
    UV_SOURCE="$(command -v uv)"
elif [[ -n "${SUDO_USER:-}" ]]; then
    sudo_home="$(getent passwd "${SUDO_USER}" | cut -d: -f6)"
    if [[ -x "${sudo_home}/.local/bin/uv" ]]; then
        UV_SOURCE="${sudo_home}/.local/bin/uv"
    fi
fi
[[ -d "${MODEL_ROOT}" ]] || fail "Model root does not exist: ${MODEL_ROOT}"
[[ -f "${SOURCE_ROOT}/pyproject.toml" ]] || fail "Run this script from the krea2pipe source tree."
[[ -f "${SOURCE_ROOT}/uv.lock" ]] || fail "Missing locked dependencies: ${SOURCE_ROOT}/uv.lock"

getent passwd "${SERVICE_USER}" >/dev/null || fail \
    "Required service user does not exist: ${SERVICE_USER}"
SERVICE_GROUP="$(id -gn "${SERVICE_USER}")"

for group in video render; do
    if getent group "${group}" >/dev/null; then
        usermod --append --groups "${group}" "${SERVICE_USER}"
    fi
done
runuser -u "${SERVICE_USER}" -- test -x "${MODEL_ROOT}" || fail \
    "${SERVICE_USER} cannot access model root ${MODEL_ROOT}."

install -d -m 0750 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
    "${APP_HOME}" \
    "${APP_HOME}/bin" \
    "${APP_HOME}/.cache/uv"
install -d -m 2750 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
    "${APP_HOME}/state"
install -d -m 2770 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
    "${APP_HOME}/prompts"
install -d -m 2750 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
    "${APP_HOME}/output" \
    "${APP_HOME}/job-output"

if [[ -n "${UV_SOURCE}" ]]; then
    if [[ "${UV_SOURCE}" != "${APP_HOME}/bin/uv" ]]; then
        install -m 0755 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
            "${UV_SOURCE}" "${APP_HOME}/bin/uv"
    fi
else
    [[ "${UV_VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || fail \
        "UV_VERSION must be a stable semantic version such as 0.12.3"
    UV_INSTALLER="$(mktemp)"
    cleanup_uv_installer() {
        rm -f -- "${UV_INSTALLER}"
    }
    trap cleanup_uv_installer EXIT
    UV_INSTALLER_URL="https://astral.sh/uv/${UV_VERSION}/install.sh"
    if command -v curl >/dev/null; then
        curl --proto '=https' --proto-redir '=https' --tlsv1.2 -LsSf \
            "${UV_INSTALLER_URL}" -o "${UV_INSTALLER}"
    elif command -v wget >/dev/null; then
        wget -qO "${UV_INSTALLER}" "${UV_INSTALLER_URL}"
    else
        fail "uv is unavailable and bootstrapping requires curl or wget."
    fi
    chmod 0644 "${UV_INSTALLER}"
    runuser -u "${SERVICE_USER}" -- env \
        HOME="${APP_HOME}" \
        UV_UNMANAGED_INSTALL="${APP_HOME}/bin" \
        UV_NO_MODIFY_PATH=1 \
        sh "${UV_INSTALLER}"
    [[ -x "${APP_HOME}/bin/uv" ]] || fail \
        "Astral's uv installer did not create ${APP_HOME}/bin/uv"
    cleanup_uv_installer
    trap - EXIT
fi
trap 'rm -f "${DEPLOY_MARKER}"' EXIT
runuser -u "${SERVICE_USER}" -- "${APP_HOME}/bin/uv" --version

CONFIG_PATH="${APP_HOME}/krea2pipe.toml"
if [[ -d "${APP_HOME}/src" \
    && -f "${APP_HOME}/README.md" \
    && -f "${APP_HOME}/pyproject.toml" \
    && -f "${APP_HOME}/uv.lock" \
    && -f "${CONFIG_PATH}" ]]; then
    if systemctl is-active --quiet "${SERVICE_NAME}.service"; then
        SERVICE_WAS_ACTIVE=1
    fi
    DEPLOY_BACKUP="$(mktemp -d "/var/tmp/krea2pipe-deploy.XXXXXX")"
    install -d "${DEPLOY_BACKUP}/src"
    rsync -a "${APP_HOME}/src/" "${DEPLOY_BACKUP}/src/"
    cp -a \
        "${APP_HOME}/README.md" \
        "${APP_HOME}/pyproject.toml" \
        "${APP_HOME}/uv.lock" \
        "${CONFIG_PATH}" \
        "${DEPLOY_BACKUP}/"
    if [[ -f "${APP_HOME}/THIRD_PARTY_NOTICES.md" ]]; then
        cp -a \
            "${APP_HOME}/THIRD_PARTY_NOTICES.md" \
            "${DEPLOY_BACKUP}/THIRD_PARTY_NOTICES.md"
    fi
    if [[ -f "${SERVICE_DRIVER}" ]]; then
        cp -a "${SERVICE_DRIVER}" "${DEPLOY_BACKUP}/service-driver"
    fi
    if [[ -f "${UNIT_PATH}" ]]; then
        cp -a "${UNIT_PATH}" "${DEPLOY_BACKUP}/service-unit"
    fi
    ROLLBACK_READY=1
    trap 'rollback_deployment "Deployment command failed."' ERR
fi

if systemctl is-active --quiet "${SERVICE_NAME}.service"; then
    systemctl stop "${SERVICE_NAME}.service"
fi
if systemctl is-active --quiet "${SERVICE_NAME}-retry.service"; then
    systemctl stop "${SERVICE_NAME}-retry.service"
fi
if [[ "${ROLLBACK_READY}" -eq 1 ]]; then
    backup_submitted_job_queue
fi

install -m 0644 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
    "${SOURCE_ROOT}/README.md" \
    "${SOURCE_ROOT}/THIRD_PARTY_NOTICES.md" \
    "${SOURCE_ROOT}/pyproject.toml" \
    "${SOURCE_ROOT}/uv.lock" \
    "${APP_HOME}/"
install -d -m 0750 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" "${APP_HOME}/src"
rsync -a --delete "${SOURCE_ROOT}/src/" "${APP_HOME}/src/"
chown -R "${SERVICE_USER}:${SERVICE_GROUP}" "${APP_HOME}"

if [[ ! -e "${CONFIG_PATH}" ]]; then
    install -m 0640 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
        "${SOURCE_ROOT}/krea2pipe.toml" "${CONFIG_PATH}"
    printf '\nsources = ["/data/krea2/prompts/**/*.txt"]\n' >>"${CONFIG_PATH}"
fi

chown "${SERVICE_USER}:${SERVICE_GROUP}" "${CONFIG_PATH}"
chmod 0660 "${CONFIG_PATH}"

runuser -u "${SERVICE_USER}" -- env \
    HOME="${APP_HOME}" \
    UV_CACHE_DIR="${APP_HOME}/.cache/uv" \
    "${APP_HOME}/bin/uv" sync \
        --project "${APP_HOME}" \
        --frozen \
        --no-dev

runuser -u "${SERVICE_USER}" -- env \
    HOME="${APP_HOME}" \
    "${APP_HOME}/.venv/bin/python" \
    -c 'import os
import re
import sys
import tomllib
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text()
config = tomllib.loads(text)
changed = False
if config.get("config-schema") == 2:
    pattern = r"(?m)^(\s*config-schema\s*=\s*)2(\s*(?:#.*)?)$"
    upgraded, count = re.subn(pattern, r"\g<1>3\g<2>", text, count=1)
    if count != 1:
        raise SystemExit(f"cannot upgrade config-schema header in {path}")
    text = upgraded
    changed = True
    print(f"Upgraded {path} to config schema 3.")
if "job-output-dir" not in config:
    output_pattern = r"(?m)^(\s*output-dir\s*=\s*[^\n]+)$"
    migrated, count = re.subn(
        output_pattern,
        r"\1\njob-output-dir = \"job-output\"",
        text,
        count=1,
    )
    if count != 1:
        table = re.search(r"(?m)^\s*\[", text)
        position = table.start() if table else len(text)
        separator = "" if position == 0 or text[:position].endswith("\n") else "\n"
        migrated = (
            text[:position]
            + separator
            + "job-output-dir = \"job-output\"\n"
            + text[position:]
        )
    text = migrated
    changed = True
    print(f"Added job-output-dir to {path}.")
tomllib.loads(text)
if changed:
    temporary = path.with_name(f".{path.name}.config-migration")
    temporary.write_text(text)
    os.chmod(temporary, 0o660)
    os.replace(temporary, path)
' \
    "${CONFIG_PATH}"

PROFILE_COMMAND=(
    "${APP_HOME}/.venv/bin/krea2pipe"
    --config "${CONFIG_PATH}"
)
if [[ -n "${PIPELINE_PROFILE}" ]]; then
    PROFILE_COMMAND+=(--apply-profile "${PIPELINE_PROFILE}")
elif [[ "${UPGRADE_PROFILE}" -eq 1 ]]; then
    PROFILE_COMMAND+=(--upgrade-profile)
fi
if [[ -n "${IDENTITY_REFERENCE}" ]]; then
    PROFILE_COMMAND+=(--identity-reference "${IDENTITY_REFERENCE}")
elif [[ "${IDENTITY_MODE}" == "enable" ]]; then
    PROFILE_COMMAND+=(--enable-identity-edit)
elif [[ "${IDENTITY_MODE}" == "disable" ]]; then
    PROFILE_COMMAND+=(--disable-identity-edit)
fi
if [[ "${#PROFILE_COMMAND[@]}" -gt 3 ]]; then
    runuser -u "${SERVICE_USER}" -- env \
        HOME="${APP_HOME}" \
        "${PROFILE_COMMAND[@]}"
fi
runuser -u "${SERVICE_USER}" -- env \
    HOME="${APP_HOME}" \
    "${APP_HOME}/.venv/bin/krea2pipe" \
        --config "${CONFIG_PATH}" \
        --show-effective-config >/dev/null

install -d -m 0755 /usr/local/libexec
install -m 0755 "${BASH_SOURCE[0]}" "${SERVICE_DRIVER}"
install -m 0644 <(render_unit) "${UNIT_PATH}"
systemctl daemon-reload
if systemctl is-failed --quiet "${SERVICE_NAME}.service"; then
    systemctl reset-failed "${SERVICE_NAME}.service"
fi

if [[ "${START_SERVICE}" -eq 1 ]]; then
    printf '%s\n' "$$" >"${DEPLOY_MARKER}"
    chmod 0644 "${DEPLOY_MARKER}"
    systemctl enable --now "${SERVICE_NAME}.service"
    if ! systemctl is-active --quiet "${SERVICE_NAME}.service"; then
        systemctl --no-pager --full status "${SERVICE_NAME}.service" || true
        rollback_deployment "${SERVICE_NAME}.service did not become active."
    fi
    HEALTH_URL="$(runuser -u "${SERVICE_USER}" -- env \
        HOME="${APP_HOME}" \
        "${APP_HOME}/.venv/bin/python" \
        -c 'import sys
from krea2pipe.cli import parse_args
args = parse_args(["--config", sys.argv[1]])
print(f"http://{args.api_host}:{args.api_port}/health")' \
        "${CONFIG_PATH}")"
    if ! timeout 60 runuser -u "${SERVICE_USER}" -- env \
        HOME="${APP_HOME}" \
        "${APP_HOME}/.venv/bin/python" \
        -c 'import sys
import time
import urllib.error
import urllib.request

deadline = time.monotonic() + 55
while True:
    try:
        with urllib.request.urlopen(sys.argv[1], timeout=2) as response:
            if response.status == 200:
                break
    except (OSError, urllib.error.URLError):
        pass
    if time.monotonic() >= deadline:
        raise SystemExit(1)
    time.sleep(1)' \
        "${HEALTH_URL}"; then
        systemctl --no-pager --full status "${SERVICE_NAME}.service" || true
        rollback_deployment "${SERVICE_NAME}.service health check failed."
    fi
    rm -f "${DEPLOY_MARKER}"
    systemctl --no-pager --full status "${SERVICE_NAME}.service"
else
    printf 'Installed %s without starting it.\n' "${SERVICE_NAME}.service"
    printf 'Start it with: systemctl enable --now %s.service\n' "${SERVICE_NAME}"
fi

trap - ERR
cleanup_deploy_backup
printf 'Configuration: %s\n' "${CONFIG_PATH}"
printf 'State directory: %s\n' "${APP_HOME}/state"
printf 'Prompt directory: %s\n' "${APP_HOME}/prompts"
printf 'Output directory: %s\n' "${APP_HOME}/output"
printf 'Job output directory: %s\n' "${APP_HOME}/job-output"
