#!/usr/bin/env bash
# This file is executed directly on Linux; .gitattributes enforces LF endings.
set -Eeuo pipefail

APP_HOME="/data/imago"
RUNTIME_DIR="${APP_HOME}/runtime"
RELEASES_DIR="${RUNTIME_DIR}/releases"
RELEASE_A="${RELEASES_DIR}/release-a"
RELEASE_B="${RELEASES_DIR}/release-b"
CURRENT_LINK="${RUNTIME_DIR}/current"
BIN_DIR="${RUNTIME_DIR}/bin"
CACHE_DIR="${RUNTIME_DIR}/cache"
CONFIG_PATH="${APP_HOME}/imago.toml"
MODEL_ROOT="/data/ComfyUI/models"
DATA_MOUNT="/data"
SERVICE_NAME="imago"
SERVICE_USER="azureuser"
SERVICE_GROUP="${SERVICE_USER}"
UNIT_PATH="/etc/systemd/system/${SERVICE_NAME}.service"
SERVICE_DRIVER="/usr/local/libexec/imago-service"
DEPLOY_LOCK="/run/lock/imago-deploy.lock"
DEPLOY_MARKER="/run/imago-deploying"
DEPLOY_MARKER_TEMP="${DEPLOY_MARKER}.new"
DEPLOY_STATE_DIR="/var/lib/imago-deploy"
DEPLOY_BACKUP="${DEPLOY_STATE_DIR}/rollback"
TRANSACTION_JOURNAL="${DEPLOY_STATE_DIR}/transaction"
TRANSACTION_JOURNAL_TEMP="${TRANSACTION_JOURNAL}.new"
CURRENT_LINK_NEXT="${RUNTIME_DIR}/.current.next"
SUBMITTED_QUEUE_NAME=".imago-submitted-job-queue.sqlite3"
IDLE_QUEUE_NAME=".imago-idle-job-queue.sqlite3"
RECIPES_NAME="recipes.json"
IDLE_STATE_NAME=".imago-idle-generation.json"
QUEUE_NAMES=(
    "${SUBMITTED_QUEUE_NAME}" "${IDLE_QUEUE_NAME}"
    ".imago-source-queue.sqlite3"
)
STATE_FILE_NAMES=("${RECIPES_NAME}" "${IDLE_STATE_NAME}")
RETRY_INTERVAL=30
PROBE_TIMEOUT=30
START_SERVICE=1
PIPELINE_PROFILE=""
IDENTITY_REFERENCE=""
IDENTITY_MODE=""
UPGRADE_PROFILE=0
ROLLBACK_RUNNING=0
DEPLOY_ACTIVE=0
QUEUE_BACKUP_READY=0
SERVICE_STOPPED=0
CURRENT_SWITCHED=0
RECOVERING_INTERRUPTED=0
STAGED_RELEASE=""
PREVIOUS_RUNTIME=""
UV_INSTALLER=""
INSTALLER_PID="${BASHPID}"
UV_VERSION="${UV_VERSION:-0.12.3}"
UV_INSTALLER_SHA256="${UV_INSTALLER_SHA256:-a7e3924ea1cd06bf1518c577d635c624ae2e2db030e0fc8ff8cf426224384e17}"

UNIT_MODEL_ROOT="${MODEL_ROOT}"
UNIT_STATE_DIR="${APP_HOME}/state"
UNIT_OUTPUT_DIR="${APP_HOME}/media/source"
UNIT_JOB_OUTPUT_DIR="${APP_HOME}/media/jobs"
UNIT_IDLE_OUTPUT_DIR="${APP_HOME}/media/idle"
UNIT_PROBE_OUTPUT_DIR="${APP_HOME}/media/evaluations"
UNIT_LOG_FILE=""

usage() {
    cat <<'EOF'
Usage: sudo deploy/install-imago-service.sh [OPTIONS]

Installs imago in an inactive release slot under /data/imago/runtime/releases and
atomically switches /data/imago/runtime/current. Runtime configuration, generated
output, caches, and uv remain outside releases. If uv is unavailable, the
official Astral standalone installer installs it under /data/imago/bin without
modifying shell profiles.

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
  UV_INSTALLER_SHA256
              Expected SHA-256 for the versioned uv installer.
EOF
}

rollback_deployment() {
    local reason="$1"
    local rollback_failed=0

    if [[ "${BASHPID}" != "${INSTALLER_PID}" ]]; then
        trap - ERR INT TERM HUP
        return 1
    fi
    trap - ERR
    trap '' INT TERM HUP
    set +e
    ROLLBACK_RUNNING=1
    DEPLOY_ACTIVE=0
    if [[ ! -d "${DEPLOY_BACKUP}" \
        || ! -f "${DEPLOY_BACKUP}/snapshot-ready" ]]; then
        printf 'Error: %s No rollback snapshot is available; refusing destructive recovery.\n' \
            "${reason}" >&2
        exit 1
    fi

    if [[ "${SERVICE_STOPPED}" -eq 1 || "${CURRENT_SWITCHED}" -eq 1 ]]; then
        systemctl stop "${SERVICE_NAME}.service" || rollback_failed=1
    fi

    if [[ -f "${DEPLOY_BACKUP}/had-current-link" ]]; then
        rm -f -- "${CURRENT_LINK_NEXT}" || rollback_failed=1
        if ! ln -s \
            "$(cat "${DEPLOY_BACKUP}/current-target")" \
            "${CURRENT_LINK_NEXT}" \
            || ! mv -Tf -- "${CURRENT_LINK_NEXT}" "${CURRENT_LINK}"; then
            rollback_failed=1
        fi
    else
        rm -f -- "${CURRENT_LINK}" "${CURRENT_LINK_NEXT}" \
            || rollback_failed=1
    fi

    if [[ -f "${DEPLOY_BACKUP}/had-config" ]]; then
        if [[ -L "${CONFIG_PATH}" ]]; then
            rm -f -- "${CONFIG_PATH}" || rollback_failed=1
        fi
        install -m 0640 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
            "${DEPLOY_BACKUP}/imago.toml" "${CONFIG_PATH}" \
            || rollback_failed=1
    else
        rm -f -- "${CONFIG_PATH}" || rollback_failed=1
    fi
    if [[ -f "${DEPLOY_BACKUP}/had-service-driver" ]]; then
        cp -a "${DEPLOY_BACKUP}/service-driver" "${SERVICE_DRIVER}" \
            || rollback_failed=1
    else
        rm -f -- "${SERVICE_DRIVER}" || rollback_failed=1
    fi
    if [[ -f "${DEPLOY_BACKUP}/had-service-unit" ]]; then
        cp -a "${DEPLOY_BACKUP}/service-unit" "${UNIT_PATH}" \
            || rollback_failed=1
    else
        rm -f -- "${UNIT_PATH}" || rollback_failed=1
    fi
    if [[ -f "${DEPLOY_BACKUP}/had-retry-unit" ]]; then
        cp -a \
            "${DEPLOY_BACKUP}/retry-unit" \
            "/etc/systemd/system/${SERVICE_NAME}-retry.service" \
            || rollback_failed=1
    else
        rm -f -- "/etc/systemd/system/${SERVICE_NAME}-retry.service" \
            || rollback_failed=1
    fi

    if [[ "${QUEUE_BACKUP_READY}" -eq 1 \
        || -f "${DEPLOY_BACKUP}/queue-ready" ]] \
        && ! restore_queue_state; then
        rm -f -- "${DEPLOY_MARKER}" "${DEPLOY_MARKER_TEMP}"
        printf 'Error: %s Queue rollback failed; service remains stopped.\n' \
            "${reason}" >&2
        exit 1
    fi

    rm -f -- "${DEPLOY_MARKER}" "${DEPLOY_MARKER_TEMP}" \
        || rollback_failed=1
    systemctl daemon-reload || rollback_failed=1
    if [[ -f "${DEPLOY_BACKUP}/service-was-enabled" ]]; then
        systemctl enable "${SERVICE_NAME}.service" || rollback_failed=1
    else
        systemctl disable "${SERVICE_NAME}.service" >/dev/null 2>&1 || true
    fi
    if [[ -f "${DEPLOY_BACKUP}/service-was-active" ]]; then
        systemctl start "${SERVICE_NAME}.service" || rollback_failed=1
    fi
    if [[ -f "${DEPLOY_BACKUP}/retry-was-enabled" ]]; then
        systemctl enable "${SERVICE_NAME}-retry.service" || rollback_failed=1
    fi
    if [[ -f "${DEPLOY_BACKUP}/retry-was-active" ]]; then
        systemctl start "${SERVICE_NAME}-retry.service" || rollback_failed=1
    fi

    if [[ "${rollback_failed}" -ne 0 ]]; then
        printf 'Error: %s Rollback was incomplete; snapshot retained at %s.\n' \
            "${reason}" "${DEPLOY_BACKUP}" >&2
        exit 1
    fi

    if ! clear_transaction_journal; then
        printf 'Error: %s Could not durably clear the transaction journal; snapshot retained at %s.\n' \
            "${reason}" "${DEPLOY_BACKUP}" >&2
        exit 1
    fi
    cleanup_deploy_backup
    if [[ "${RECOVERING_INTERRUPTED}" -eq 1 ]]; then
        printf 'Error: Interrupted deployment recovered. Re-run the installer.\n' >&2
    else
        printf 'Error: %s Previous deployment restored without modifying its environment.\n' \
            "${reason}" >&2
    fi
    exit 1
}

fail() {
    if [[ "${DEPLOY_ACTIVE}" -eq 1 && "${ROLLBACK_RUNNING}" -eq 0 ]]; then
        rollback_deployment "$*"
    fi
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

service_log() {
    printf 'imago preflight: %s\n' "$*" >&2
}

cleanup_deploy_backup() {
    if [[ -d "${DEPLOY_BACKUP}" ]]; then
        find "${DEPLOY_BACKUP}" -mindepth 1 -delete
        rmdir "${DEPLOY_BACKUP}"
    fi
}

mark_transaction_state() {
    local name="$1"
    local mode=0600
    local parent="${DEPLOY_BACKUP}"
    local target="${DEPLOY_BACKUP}/${name}"
    local temporary="${DEPLOY_BACKUP}/.${name}.new"

    case "${name}" in
        transaction-active|queue-ready|service-stopped|current-switched)
            ;;
        *)
            fail "Invalid deployment transaction state: ${name}"
            ;;
    esac
    if [[ "${name}" == "transaction-active" ]]; then
        mode=0644
        parent="${DEPLOY_STATE_DIR}"
        target="${TRANSACTION_JOURNAL}"
        temporary="${TRANSACTION_JOURNAL_TEMP}"
    fi
    rm -f -- "${temporary}"
    printf '%s %s\n' "${name}" "$$" >"${temporary}"
    chmod "${mode}" "${temporary}"
    sync -f "${temporary}"
    mv -f -- "${temporary}" "${target}"
    sync -f "${parent}"
}

clear_transaction_journal() {
    local journal_record

    journal_record="$(cat "${TRANSACTION_JOURNAL}")" || return 1
    # The journal is the recovery authority. Flush every filesystem touched by
    # the transaction before making its removal durable.
    sync || return 1
    rm -f -- "${TRANSACTION_JOURNAL}" "${TRANSACTION_JOURNAL_TEMP}" \
        || return 1
    if sync -f "${DEPLOY_STATE_DIR}"; then
        return 0
    fi

    # A failed directory flush leaves journal removal uncertain. Republish the
    # recovery authority and retain the snapshot instead of claiming commit.
    printf '%s\n' "${journal_record}" >"${TRANSACTION_JOURNAL_TEMP}" \
        || return 1
    chmod 0644 "${TRANSACTION_JOURNAL_TEMP}" || return 1
    sync -f "${TRANSACTION_JOURNAL_TEMP}" || return 1
    mv -f -- "${TRANSACTION_JOURNAL_TEMP}" "${TRANSACTION_JOURNAL}" \
        || return 1
    sync -f "${DEPLOY_STATE_DIR}" || return 1
    return 1
}

deployment_exit_cleanup() {
    rm -f -- "${CURRENT_LINK_NEXT}"
    if [[ -n "${UV_INSTALLER}" ]]; then
        rm -f -- "${UV_INSTALLER}"
    fi
    rm -f -- "${TRANSACTION_JOURNAL_TEMP}"
    rm -f -- "${DEPLOY_MARKER}" "${DEPLOY_MARKER_TEMP}"
}

publish_deploy_marker() {
    local phase="$1"

    case "${phase}" in
        drain|starting)
            ;;
        *)
            fail "Invalid deployment marker phase: ${phase}"
            ;;
    esac
    rm -f -- "${DEPLOY_MARKER_TEMP}"
    printf '%s %s' "${phase}" "$$" >"${DEPLOY_MARKER_TEMP}"
    chown root:root "${DEPLOY_MARKER_TEMP}"
    chmod 0644 "${DEPLOY_MARKER_TEMP}"
    mv -f -- "${DEPLOY_MARKER_TEMP}" "${DEPLOY_MARKER}"
}

clear_fixed_tree() {
    local path="$1"

    case "${path}" in
        "${RELEASE_A}"|"${RELEASE_B}"|"${DEPLOY_BACKUP}")
            ;;
        *)
            fail "Refusing to clear unexpected deployment path: ${path}"
            ;;
    esac
    if [[ -d "${path}" && ! -L "${path}" ]]; then
        find "${path}" -mindepth 1 -delete
        rmdir "${path}"
    elif [[ -e "${path}" || -L "${path}" ]]; then
        rm -f -- "${path}"
    fi
}

resolve_runtime_home() {
    local resolved

    if [[ -e "${CURRENT_LINK}" || -L "${CURRENT_LINK}" ]]; then
        [[ -L "${CURRENT_LINK}" ]] || fail \
            "${CURRENT_LINK} exists but is not a symbolic link."
        resolved="$(readlink -f -- "${CURRENT_LINK}")" || fail \
            "Could not resolve ${CURRENT_LINK}."
        [[ -d "${resolved}" ]] || fail \
            "Current release is unavailable: ${resolved}"
        printf '%s\n' "${resolved}"
    else
        printf '%s\n' "${APP_HOME}"
    fi
}

require_approved_runtime_path() {
    local name="$1"
    local path="$2"

    case "${path}" in
        "${DATA_MOUNT}/"*)
            ;;
        *)
            fail \
                "${name} must be a strict descendant of approved root ${DATA_MOUNT}: ${path}"
            ;;
    esac
}

load_effective_paths() {
    local runtime_home="$1"
    local -a paths=()

    [[ -x "${runtime_home}/.venv/bin/python" ]] || fail \
        "Runtime Python is unavailable: ${runtime_home}/.venv/bin/python"
    [[ -x "${runtime_home}/.venv/bin/imago" ]] || fail \
        "Runtime executable is unavailable: ${runtime_home}/.venv/bin/imago"
    [[ -f "${CONFIG_PATH}" ]] || fail \
        "Configuration is unavailable: ${CONFIG_PATH}"

    mapfile -t paths < <(
        cd "${APP_HOME}"
        runuser -u "${SERVICE_USER}" -- env \
            HOME="${APP_HOME}" \
            "${runtime_home}/.venv/bin/python" \
            -c 'import sys
from pathlib import Path
from imago.cli import parse_args

app_home = Path(sys.argv[2])
args = parse_args(["--config", sys.argv[1]])

def configured_path(name, value, *, absolute_required=False):
    if not isinstance(value, str) or not value:
        raise SystemExit(f"{name} must be a non-empty path")
    if "\n" in value or "\r" in value:
        raise SystemExit(f"{name} contains an unsafe newline")
    path = Path(value).expanduser()
    if absolute_required and not path.is_absolute():
        raise SystemExit(f"{name} must be absolute")
    if not path.is_absolute():
        path = app_home / path
    path = path.resolve()
    if name != "model-root" and path == Path("/"):
        raise SystemExit(f"{name} must not be the filesystem root")
    return str(path)

model_root = configured_path("model-root", args.model_root, absolute_required=True)
state_dir = configured_path("state-dir", args.state_dir)
output_dir = configured_path("output-dir", args.output_dir)
job_output_dir = configured_path("job-output-dir", args.job_output_dir)
idle_output_dir = configured_path("idle-output-dir", args.idle_output_dir)
probe_output_dir = configured_path(
    "probe-output-dir", args.probe_output_dir,
)
log_file = getattr(args, "log_file", None)
if log_file is None:
    log_file = "-"
else:
    log_file = configured_path("log-file", log_file)

for value in (
    model_root,
    state_dir,
    output_dir,
    job_output_dir,
    idle_output_dir,
    probe_output_dir,
    log_file,
):
    print(value)' \
            "${CONFIG_PATH}" \
            "${APP_HOME}"
    )
    [[ "${#paths[@]}" -eq 7 ]] || fail \
        "Could not read effective runtime paths from ${CONFIG_PATH}."

    UNIT_MODEL_ROOT="${paths[0]}"
    UNIT_STATE_DIR="${paths[1]}"
    UNIT_OUTPUT_DIR="${paths[2]}"
    UNIT_JOB_OUTPUT_DIR="${paths[3]}"
    UNIT_IDLE_OUTPUT_DIR="${paths[4]}"
    UNIT_PROBE_OUTPUT_DIR="${paths[5]}"
    if [[ "${paths[6]}" == "-" ]]; then
        UNIT_LOG_FILE=""
    else
        UNIT_LOG_FILE="${paths[6]}"
    fi
    require_approved_runtime_path "model-root" "${UNIT_MODEL_ROOT}"
    require_approved_runtime_path "state-dir" "${UNIT_STATE_DIR}"
    require_approved_runtime_path "output-dir" "${UNIT_OUTPUT_DIR}"
    require_approved_runtime_path "job-output-dir" "${UNIT_JOB_OUTPUT_DIR}"
    require_approved_runtime_path "idle-output-dir" "${UNIT_IDLE_OUTPUT_DIR}"
    require_approved_runtime_path "probe-output-dir" "${UNIT_PROBE_OUTPUT_DIR}"
    if [[ -n "${UNIT_LOG_FILE}" ]]; then
        require_approved_runtime_path \
            "log-file parent" "$(dirname -- "${UNIT_LOG_FILE}")"
    fi
}

validate_release_config() {
    local runtime_home="$1"

    (
        cd "${APP_HOME}"
        runuser -u "${SERVICE_USER}" -- env \
            HOME="${APP_HOME}" \
            "${runtime_home}/.venv/bin/imago" \
            --config "${CONFIG_PATH}" \
            --show-effective-config >/dev/null
    )
    load_effective_paths "${runtime_home}"
}

systemd_quote() {
    local value="$1"

    value="${value//\\/\\\\}"
    value="${value//\"/\\\"}"
    printf '"%s"' "${value}"
}

render_unit() {
    local log_parent=""
    local path

    if [[ -n "${UNIT_LOG_FILE}" ]]; then
        log_parent="$(dirname -- "${UNIT_LOG_FILE}")"
    fi

    cat <<EOF
[Unit]
Description=Imago renderer and local image API
After=cloud-init.service data.mount local-fs.target nvidia-persistenced.service
Wants=data.mount nvidia-persistenced.service
StartLimitIntervalSec=300
StartLimitBurst=5
OnFailure=

[Service]
Type=simple
User=${SERVICE_USER}
Group=${SERVICE_GROUP}
Environment=HOME=${RUNTIME_DIR}
Environment=XDG_CACHE_HOME=${CACHE_DIR}
Environment=TRITON_CACHE_DIR=${CACHE_DIR}/triton
Environment=CUDA_CACHE_PATH=${CACHE_DIR}/nv
Environment=CUDA_CACHE_MAXSIZE=2147483648
Environment=PYTHONUNBUFFERED=1
Environment=PYTORCH_ALLOC_CONF=expandable_segments:True
Environment=TORCHINDUCTOR_CACHE_DIR=/var/cache/imago/inductor
Environment=TORCHINDUCTOR_FX_GRAPH_CACHE=1
Environment=IMAGO_DEPLOY_MARKER=${DEPLOY_MARKER}
Environment=IMAGO_DEPLOY_JOURNAL=${TRANSACTION_JOURNAL}
CacheDirectory=imago
ExecStartPre=+${SERVICE_DRIVER} --service-preflight
ExecStart=${SERVICE_DRIVER} --service-run
ExecStopPost=/bin/sh -c 'if [ "\$SERVICE_RESULT" != "success" ]; then touch /var/cache/imago/.inductor-cache-dirty; fi'
Restart=on-failure
RestartSec=${RETRY_INTERVAL}
TimeoutStartSec=240
KillSignal=SIGINT
TimeoutStopSec=45min
SuccessExitStatus=130 SIGINT
UMask=0027
NoNewPrivileges=true
PrivateTmp=true
ProtectHome=true
ProtectSystem=strict
ReadOnlyPaths=-$(systemd_quote "${UNIT_MODEL_ROOT}")
ReadWritePaths=-$(systemd_quote "${APP_HOME}")
EOF
    for path in \
        "${UNIT_STATE_DIR}" \
        "${UNIT_OUTPUT_DIR}" \
        "${UNIT_JOB_OUTPUT_DIR}" \
        "${UNIT_IDLE_OUTPUT_DIR}" \
        "${UNIT_PROBE_OUTPUT_DIR}" \
        "${APP_HOME}/prompts"; do
        printf 'ReadWritePaths=-%s\n' "$(systemd_quote "${path}")"
    done
    if [[ -n "${log_parent}" ]]; then
        printf 'ReadWritePaths=-%s\n' "$(systemd_quote "${log_parent}")"
        printf 'ReadWritePaths=-%s\n' "$(systemd_quote "${UNIT_LOG_FILE}")"
    fi
    cat <<'EOF'

[Install]
WantedBy=multi-user.target
EOF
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
    local runtime_home

    [[ "${EUID}" -eq 0 ]] || fail "Service preflight must run as root."

    if ! mountpoint --quiet "${DATA_MOUNT}"; then
        service_log "${DATA_MOUNT} is not mounted; starting data.mount"
        refresh_data_mount_device
        systemctl daemon-reload
        systemctl reset-failed data.mount
        timeout "${PROBE_TIMEOUT}" systemctl start data.mount \
            || fail "Could not start data.mount."
        mountpoint --quiet "${DATA_MOUNT}" \
            || fail "${DATA_MOUNT} is still not mounted."
    fi

    runtime_home="$(resolve_runtime_home)"
    [[ -x "${runtime_home}/.venv/bin/python" \
        && -x "${runtime_home}/.venv/bin/imago" ]] \
        || fail "Runtime executable is unavailable in ${runtime_home}."
    load_effective_paths "${runtime_home}"
    [[ -f "${CONFIG_PATH}" && -d "${UNIT_MODEL_ROOT}" ]] \
        || fail "Configuration or configured model root is unavailable."
    runuser -u "${SERVICE_USER}" -- test -x "${UNIT_MODEL_ROOT}" || fail \
        "${SERVICE_USER} cannot access model root ${UNIT_MODEL_ROOT}."

    timeout "${PROBE_TIMEOUT}" nvidia-modprobe >/dev/null 2>&1 \
        || fail "NVIDIA kernel devices are unavailable."
    timeout "${PROBE_TIMEOUT}" nvidia-smi \
        --query-gpu=name --format=csv,noheader >/dev/null 2>&1 \
        || fail "NVIDIA GPU initialization failed."
    timeout "${PROBE_TIMEOUT}" nvidia-modprobe -u >/dev/null 2>&1 \
        || fail "NVIDIA UVM initialization failed."
    timeout "${PROBE_TIMEOUT}" runuser -u "${SERVICE_USER}" -- env \
        HOME="${RUNTIME_DIR}" \
        XDG_CACHE_HOME="${CACHE_DIR}" \
        TRITON_CACHE_DIR="${CACHE_DIR}/triton" \
        CUDA_CACHE_PATH="${CACHE_DIR}/nv" \
        "${runtime_home}/.venv/bin/python" \
        -c 'import torch; torch.cuda.init()' >/dev/null 2>&1 \
        || fail "PyTorch CUDA initialization failed."
    sync_gpu_cache_arch
    if [[ -e /var/cache/imago/.inductor-cache-dirty ]]; then
        if [[ -d /var/cache/imago/inductor ]]; then
            find /var/cache/imago/inductor -mindepth 1 -delete
        fi
        rm -f /var/cache/imago/.inductor-cache-dirty
    fi
    log_gpu_acceleration_profile "${runtime_home}"
    service_log "data mount, runtime, configured model root, and CUDA are ready"
}

service_run() {
    local runtime_home

    runtime_home="$(resolve_runtime_home)"
    [[ -x "${runtime_home}/.venv/bin/imago" ]] || fail \
        "Runtime executable is unavailable in ${runtime_home}."
    cd "${APP_HOME}"
    exec "${runtime_home}/.venv/bin/imago" \
        --config "${CONFIG_PATH}"
}

sync_gpu_cache_arch() {
    local detected_arch
    local marker="${CACHE_DIR}/gpu-arch"
    local previous_arch=""
    local cache_path

    detected_arch="$(
        timeout "${PROBE_TIMEOUT}" nvidia-smi \
            --query-gpu=compute_cap \
            --format=csv,noheader 2>/dev/null \
            | tr -d ' \r' \
            | paste -sd, -
    )" || return 0
    [[ -n "${detected_arch}" ]] || return 0

    if [[ -f "${marker}" ]]; then
        previous_arch="$(tr -d ' \r\n' <"${marker}" 2>/dev/null || true)"
    fi
    if [[ -n "${previous_arch}" && "${previous_arch}" != "${detected_arch}" ]]; then
        service_log "GPU compute capability changed (${previous_arch} -> ${detected_arch}); clearing compiled caches"
        for cache_path in \
            "${INDUCTOR_CACHE_DIR:-/var/cache/imago/inductor}" \
            "${CACHE_DIR}/triton" \
            "${CACHE_DIR}/nv"; do
            if [[ -d "${cache_path}" ]]; then
                find "${cache_path}" -mindepth 1 -delete
            fi
        done
    fi
    install -d -m 0750 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" "${CACHE_DIR}"
    runuser -u "${SERVICE_USER}" -- sh -c \
        'printf "%s\n" "$1" >"$2.tmp" && mv -f -- "$2.tmp" "$2"' \
        _ "${detected_arch}" "${marker}" || true
}

log_gpu_acceleration_profile() {
    local runtime_home="$1"
    local summary=""

    summary="$(
        timeout "${PROBE_TIMEOUT}" runuser -u "${SERVICE_USER}" -- env \
            HOME="${RUNTIME_DIR}" \
            XDG_CACHE_HOME="${CACHE_DIR}" \
            TRITON_CACHE_DIR="${CACHE_DIR}/triton" \
            CUDA_CACHE_PATH="${CACHE_DIR}/nv" \
            CUDA_CACHE_MAXSIZE=2147483648 \
            PYTORCH_ALLOC_CONF=expandable_segments:True \
            TORCHINDUCTOR_FX_GRAPH_CACHE=1 \
            "${runtime_home}/.venv/bin/python" \
            -m imago.accel 2>/dev/null
    )" || return 0
    if [[ -n "${summary}" ]]; then
        service_log "GPU optimization profile: ${summary}"
    fi
}

resolve_snapshot_state_dir() {
    (
        cd "${APP_HOME}"
        runuser -u "${SERVICE_USER}" -- env \
            HOME="${APP_HOME}" \
            python3 -c 'import sys
import tomllib
from pathlib import Path

configured = tomllib.load(sys.stdin.buffer).get("state-dir", "state")
if not isinstance(configured, str) or not configured:
    raise SystemExit("state-dir must be a non-empty string")
if "\n" in configured or "\r" in configured:
    raise SystemExit("state-dir contains an unsafe newline")
path = Path(configured).expanduser()
if not path.is_absolute():
    path = Path(sys.argv[1]) / path
path = path.resolve()
approved_root = Path(sys.argv[2]).resolve()
if path == approved_root or not path.is_relative_to(approved_root):
    raise SystemExit(
        f"state-dir must be a strict descendant of {approved_root}"
    )
print(path)' \
                "${APP_HOME}" \
                "${DATA_MOUNT}" \
                <"${DEPLOY_BACKUP}/imago.toml"
    )
}

secure_shared_config() {
    [[ ! -L "${CONFIG_PATH}" ]] || fail \
        "Configuration must not be a symbolic link: ${CONFIG_PATH}"
    [[ -f "${CONFIG_PATH}" ]] || fail \
        "Configuration must be a regular file: ${CONFIG_PATH}"
    if ! python3 -c 'import grp
import os
import pwd
import stat
import sys

path, user, group = sys.argv[1:]
fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
try:
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        raise SystemExit(f"configuration must be a regular file: {path}")
    os.fchown(fd, pwd.getpwnam(user).pw_uid, grp.getgrnam(group).gr_gid)
    os.fchmod(fd, 0o660)
finally:
    os.close(fd)' \
        "${CONFIG_PATH}" "${SERVICE_USER}" "${SERVICE_GROUP}"; then
        fail "Could not safely set configuration ownership: ${CONFIG_PATH}"
    fi
}

backup_queue_state() {
    local backup_dir="${DEPLOY_BACKUP}/queue-state"
    local pending_dir="${DEPLOY_BACKUP}/queue-state.pending"
    local database
    local name
    local state_dir

    [[ -f "${DEPLOY_BACKUP}/had-config" ]] || return 0
    state_dir="$(resolve_snapshot_state_dir)"
    [[ -d "${state_dir}" ]] || return 0
    if [[ -d "${pending_dir}" ]]; then
        find "${pending_dir}" -mindepth 1 -delete
        rmdir "${pending_dir}"
    elif [[ -e "${pending_dir}" || -L "${pending_dir}" ]]; then
        rm -f -- "${pending_dir}"
    fi
    install -d "${pending_dir}"
    printf '%s\n' "${state_dir}" >"${pending_dir}/state-dir"
    for name in "${QUEUE_NAMES[@]}"; do
        database="${state_dir}/${name}"
        [[ -f "${database}" ]] || continue
        runuser -u "${SERVICE_USER}" -- python3 \
            -c 'import sqlite3
import sys

database = sqlite3.connect(sys.argv[1], timeout=30)
try:
    busy, _log_frames, _checkpointed = database.execute(
        "PRAGMA wal_checkpoint(TRUNCATE)"
    ).fetchone()
    if busy:
        raise SystemExit(f"queue is busy: {sys.argv[1]}")
finally:
    database.close()' \
            "${database}"
        cp -a "${database}" "${pending_dir}/${name}"
    done
    for name in "${STATE_FILE_NAMES[@]}"; do
        [[ -f "${state_dir}/${name}" ]] || continue
        cp -a "${state_dir}/${name}" "${pending_dir}/${name}"
    done
    mv "${pending_dir}" "${backup_dir}"
    sync -f "${backup_dir}"
    QUEUE_BACKUP_READY=1
    mark_transaction_state queue-ready
}

restore_queue_state() {
    local backup_dir="${DEPLOY_BACKUP}/queue-state"
    local database
    local name
    local state_dir
    local temporary

    [[ -f "${backup_dir}/state-dir" ]] || return 0
    state_dir="$(cat "${backup_dir}/state-dir")"
    require_approved_runtime_path "rollback state-dir" "${state_dir}" || return 1
    if [[ ! -d "${state_dir}" ]]; then
        install -d -m 2770 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
            "${state_dir}" || return 1
    fi
    for name in "${QUEUE_NAMES[@]}"; do
        [[ -f "${backup_dir}/${name}" ]] || continue
        temporary="${state_dir}/.${name}.rollback.$$"
        cp -a "${backup_dir}/${name}" "${temporary}" || return 1
    done
    for name in "${STATE_FILE_NAMES[@]}"; do
        [[ -f "${backup_dir}/${name}" ]] || continue
        temporary="${state_dir}/.${name}.rollback.$$"
        cp -a "${backup_dir}/${name}" "${temporary}" || return 1
    done
    for name in "${QUEUE_NAMES[@]}"; do
        database="${state_dir}/${name}"
        rm -f "${database}" "${database}-wal" "${database}-shm" || return 1
        if [[ -f "${backup_dir}/${name}" ]]; then
            temporary="${state_dir}/.${name}.rollback.$$"
            mv -f "${temporary}" "${database}" || return 1
        fi
    done
    for name in "${STATE_FILE_NAMES[@]}"; do
        rm -f "${state_dir}/${name}" || return 1
        if [[ -f "${backup_dir}/${name}" ]]; then
            temporary="${state_dir}/.${name}.rollback.$$"
            mv -f "${temporary}" "${state_dir}/${name}" || return 1
        fi
    done
}

snapshot_existing_installation() {
    clear_fixed_tree "${DEPLOY_BACKUP}"
    install -d -m 0700 -o root -g root "${DEPLOY_BACKUP}"

    if [[ -L "${CURRENT_LINK}" ]]; then
        : >"${DEPLOY_BACKUP}/had-current-link"
        readlink -- "${CURRENT_LINK}" >"${DEPLOY_BACKUP}/current-target"
    fi
    if [[ -f "${CONFIG_PATH}" ]]; then
        : >"${DEPLOY_BACKUP}/had-config"
        cp -a "${CONFIG_PATH}" "${DEPLOY_BACKUP}/imago.toml"
    fi
    if [[ -f "${SERVICE_DRIVER}" ]]; then
        : >"${DEPLOY_BACKUP}/had-service-driver"
        cp -a "${SERVICE_DRIVER}" "${DEPLOY_BACKUP}/service-driver"
    fi
    if [[ -f "${UNIT_PATH}" ]]; then
        : >"${DEPLOY_BACKUP}/had-service-unit"
        cp -a "${UNIT_PATH}" "${DEPLOY_BACKUP}/service-unit"
    fi
    if [[ -f "/etc/systemd/system/${SERVICE_NAME}-retry.service" ]]; then
        : >"${DEPLOY_BACKUP}/had-retry-unit"
        cp -a \
            "/etc/systemd/system/${SERVICE_NAME}-retry.service" \
            "${DEPLOY_BACKUP}/retry-unit"
    fi
    if systemctl is-active --quiet "${SERVICE_NAME}.service"; then
        : >"${DEPLOY_BACKUP}/service-was-active"
    fi
    if systemctl is-enabled --quiet "${SERVICE_NAME}.service"; then
        : >"${DEPLOY_BACKUP}/service-was-enabled"
    fi
    if systemctl is-active --quiet "${SERVICE_NAME}-retry.service"; then
        : >"${DEPLOY_BACKUP}/retry-was-active"
    fi
    if systemctl is-enabled --quiet "${SERVICE_NAME}-retry.service"; then
        : >"${DEPLOY_BACKUP}/retry-was-enabled"
    fi

    : >"${DEPLOY_BACKUP}/snapshot-ready"
    sync -f "${DEPLOY_BACKUP}"
    DEPLOY_ACTIVE=1
    trap 'rollback_deployment "Deployment command failed."' ERR
    trap 'rollback_deployment "Deployment interrupted by SIGINT."' INT
    trap 'rollback_deployment "Deployment interrupted by SIGTERM."' TERM
    trap 'rollback_deployment "Deployment interrupted by SIGHUP."' HUP
    mark_transaction_state transaction-active
}

recover_interrupted_deployment() {
    [[ -f "${TRANSACTION_JOURNAL}" ]] || return 0

    printf 'Warning: interrupted Imago deployment detected; restoring its snapshot.\n' \
        >&2
    RECOVERING_INTERRUPTED=1
    SERVICE_STOPPED=1
    if [[ -f "${DEPLOY_BACKUP}/queue-ready" ]]; then
        QUEUE_BACKUP_READY=1
    fi
    # The journal names the interrupted installer, which is gone (for example
    # after a reboot). Take it over before restarting the restored service:
    # a service that sees a dead owner treats the transaction as abandoned
    # and exits, which left the rollback incomplete.
    mark_transaction_state transaction-active
    rollback_deployment "Interrupted deployment detected."
}

choose_inactive_release() {
    local active=""

    if [[ -e "${CURRENT_LINK}" || -L "${CURRENT_LINK}" ]]; then
        [[ -L "${CURRENT_LINK}" ]] || fail \
            "${CURRENT_LINK} exists but is not a symbolic link."
        active="$(readlink -f -- "${CURRENT_LINK}")" || fail \
            "Could not resolve ${CURRENT_LINK}."
        case "${active}" in
            "${RELEASE_A}")
                STAGED_RELEASE="${RELEASE_B}"
                ;;
            "${RELEASE_B}")
                STAGED_RELEASE="${RELEASE_A}"
                ;;
            *)
                fail "${CURRENT_LINK} must point to release-a or release-b, not ${active}."
                ;;
        esac
    else
        STAGED_RELEASE="${RELEASE_A}"
    fi
}

preserve_existing_web_assets() {
    local existing_assets="${PREVIOUS_RUNTIME}/backend/imago/web/assets"
    local staged_assets="${STAGED_RELEASE}/backend/imago/web/assets"

    [[ -d "${existing_assets}" ]] || return 0
    install -d -m 0750 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
        "${staged_assets}"
    rsync -a --ignore-existing \
        --chown="${SERVICE_USER}:${SERVICE_GROUP}" \
        "${existing_assets}/" "${staged_assets}/"
}

configure_runtime_directories() {
    local log_parent=""

    install -d -m 2750 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
        "$(dirname -- "${UNIT_OUTPUT_DIR}")" \
        "${UNIT_STATE_DIR}" \
        "${UNIT_OUTPUT_DIR}" \
        "${UNIT_JOB_OUTPUT_DIR}" \
        "${UNIT_IDLE_OUTPUT_DIR}" \
        "${UNIT_PROBE_OUTPUT_DIR}"
    if [[ -n "${UNIT_LOG_FILE}" ]]; then
        log_parent="$(dirname -- "${UNIT_LOG_FILE}")"
        install -d -m 2750 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
            "${log_parent}"
    fi
    runuser -u "${SERVICE_USER}" -- test -x "${UNIT_MODEL_ROOT}" || fail \
        "${SERVICE_USER} cannot access model root ${UNIT_MODEL_ROOT}."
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

for command in chmod chown cp dirname find findmnt flock getent install ln mountpoint \
    mv nvidia-modprobe nvidia-smi python3 readlink rsync runuser sh systemctl \
    sync timeout touch udevadm usermod; do
    command -v "${command}" >/dev/null || fail "Required command not found: ${command}"
done

install -d -m 0755 -o root -g root "$(dirname -- "${DEPLOY_LOCK}")"
[[ ! -L "${DEPLOY_LOCK}" ]] || fail \
    "Deployment lock must not be a symbolic link: ${DEPLOY_LOCK}"
touch "${DEPLOY_LOCK}"
[[ -f "${DEPLOY_LOCK}" ]] || fail \
    "Deployment lock is not a regular file: ${DEPLOY_LOCK}"
chown root:root "${DEPLOY_LOCK}"
chmod 0600 "${DEPLOY_LOCK}"
exec 9<>"${DEPLOY_LOCK}"
flock --nonblock 9 || fail "Another Imago deployment is already in progress."

trap deployment_exit_cleanup EXIT

if [[ -e "${CURRENT_LINK}" && ! -L "${CURRENT_LINK}" ]]; then
    fail "${CURRENT_LINK} exists but is not a symbolic link."
fi
if [[ -L "${CURRENT_LINK}" ]]; then
    current_target="$(readlink -f -- "${CURRENT_LINK}")" || fail \
        "Could not resolve ${CURRENT_LINK}."
    case "${current_target}" in
        "${RELEASE_A}"|"${RELEASE_B}")
            ;;
        *)
            fail "${CURRENT_LINK} must point to release-a or release-b."
            ;;
    esac
fi

getent passwd "${SERVICE_USER}" >/dev/null || fail \
    "Required service user does not exist: ${SERVICE_USER}"
SERVICE_GROUP="$(id -gn "${SERVICE_USER}")"

if [[ ! -e "${DEPLOY_STATE_DIR}" ]]; then
    install -d -m 0750 -o root -g "${SERVICE_GROUP}" "${DEPLOY_STATE_DIR}"
elif [[ ! -d "${DEPLOY_STATE_DIR}" || -L "${DEPLOY_STATE_DIR}" ]]; then
    fail "${DEPLOY_STATE_DIR} must be a real directory."
else
    chown root:"${SERVICE_GROUP}" "${DEPLOY_STATE_DIR}"
    chmod 0750 "${DEPLOY_STATE_DIR}"
fi
if [[ ! -e "${APP_HOME}" ]]; then
    install -d -m 0750 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" "${APP_HOME}"
elif [[ ! -d "${APP_HOME}" || -L "${APP_HOME}" ]]; then
    fail "${APP_HOME} must be a real directory."
fi
[[ ! -L "${CONFIG_PATH}" ]] || fail \
    "Configuration must not be a symbolic link: ${CONFIG_PATH}"
if [[ -e "${CONFIG_PATH}" && ! -f "${CONFIG_PATH}" ]]; then
    fail "Configuration must be a regular file: ${CONFIG_PATH}"
fi
recover_interrupted_deployment
snapshot_existing_installation

if ! command -v dpkg-query >/dev/null \
    || [[ "$(dpkg-query -W -f='${Status}' python3-dev 2>/dev/null || true)" \
        != "install ok installed" ]]; then
    command -v apt-get >/dev/null || fail \
        "python3-dev is required, but apt-get is unavailable."
    apt-get update
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        python3-dev
fi

[[ -f "${SOURCE_ROOT}/pyproject.toml" ]] || fail \
    "Run this script from the imago source tree."
[[ -f "${SOURCE_ROOT}/uv.lock" ]] || fail \
    "Missing locked dependencies: ${SOURCE_ROOT}/uv.lock"
[[ -f "${SOURCE_ROOT}/THIRD_PARTY_NOTICES.md" ]] || fail \
    "Missing third-party notices: ${SOURCE_ROOT}/THIRD_PARTY_NOTICES.md"

for group in video render; do
    if getent group "${group}" >/dev/null; then
        usermod --append --groups "${group}" "${SERVICE_USER}"
    fi
done

install -d -m 0750 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
    "${RUNTIME_DIR}" \
    "${BIN_DIR}" \
    "${CACHE_DIR}" \
    "${CACHE_DIR}/uv" \
    "${CACHE_DIR}/nv" \
    "${CACHE_DIR}/triton" \
    "${RUNTIME_DIR}/logs" \
    "${RELEASES_DIR}"
install -d -m 2770 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
    "${APP_HOME}/prompts"

UV_SOURCE=""
if [[ -n "${UV_BIN:-}" ]]; then
    [[ -x "${UV_BIN}" ]] || fail "UV_BIN is not executable: ${UV_BIN}"
    UV_SOURCE="${UV_BIN}"
elif [[ -x "${BIN_DIR}/uv" ]]; then
    UV_SOURCE="${BIN_DIR}/uv"
elif command -v uv >/dev/null; then
    UV_SOURCE="$(command -v uv)"
elif [[ -n "${SUDO_USER:-}" ]]; then
    sudo_home="$(getent passwd "${SUDO_USER}" | cut -d: -f6)"
    if [[ -x "${sudo_home}/.local/bin/uv" ]]; then
        UV_SOURCE="${sudo_home}/.local/bin/uv"
    fi
fi

if [[ -n "${UV_SOURCE}" ]]; then
    if [[ "${UV_SOURCE}" != "${BIN_DIR}/uv" ]]; then
        install -m 0755 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
            "${UV_SOURCE}" "${BIN_DIR}/uv"
    fi
else
    [[ "${UV_VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || fail \
        "UV_VERSION must be a stable semantic version such as 0.12.3"
    UV_INSTALLER="${DEPLOY_STATE_DIR}/.uv-installer-${UV_VERSION}.sh"
    rm -f -- "${UV_INSTALLER}"
    UV_INSTALLER_URL="https://astral.sh/uv/${UV_VERSION}/install.sh"
    if command -v curl >/dev/null; then
        curl --proto '=https' --proto-redir '=https' --tlsv1.2 -LsSf \
            "${UV_INSTALLER_URL}" -o "${UV_INSTALLER}"
    elif command -v wget >/dev/null; then
        wget -qO "${UV_INSTALLER}" "${UV_INSTALLER_URL}"
    else
        fail "uv is unavailable and bootstrapping requires curl or wget."
    fi
    printf '%s  %s\n' "${UV_INSTALLER_SHA256}" "${UV_INSTALLER}" \
        | sha256sum --check --status \
        || fail "uv installer checksum verification failed."
    chmod 0644 "${UV_INSTALLER}"
    runuser -u "${SERVICE_USER}" -- env \
        HOME="${RUNTIME_DIR}" \
        UV_UNMANAGED_INSTALL="${BIN_DIR}" \
        UV_NO_MODIFY_PATH=1 \
        sh "${UV_INSTALLER}"
    [[ -x "${BIN_DIR}/uv" ]] || fail \
        "Astral's uv installer did not create ${BIN_DIR}/uv"
    rm -f -- "${UV_INSTALLER}"
    UV_INSTALLER=""
fi
runuser -u "${SERVICE_USER}" -- "${BIN_DIR}/uv" --version

PREVIOUS_RUNTIME="$(resolve_runtime_home)"
choose_inactive_release
clear_fixed_tree "${STAGED_RELEASE}"
install -d -m 0750 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
    "${STAGED_RELEASE}" \
    "${STAGED_RELEASE}/backend"
install -m 0644 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
    "${SOURCE_ROOT}/README.md" \
    "${SOURCE_ROOT}/THIRD_PARTY_NOTICES.md" \
    "${SOURCE_ROOT}/pyproject.toml" \
    "${SOURCE_ROOT}/uv.lock" \
    "${STAGED_RELEASE}/"
rsync -a --delete --chown="${SERVICE_USER}:${SERVICE_GROUP}" \
    "${SOURCE_ROOT}/backend/" "${STAGED_RELEASE}/backend/"
preserve_existing_web_assets

runuser -u "${SERVICE_USER}" -- env \
    HOME="${RUNTIME_DIR}" \
    UV_CACHE_DIR="${CACHE_DIR}/uv" \
    "${BIN_DIR}/uv" sync \
        --project "${STAGED_RELEASE}" \
        --frozen \
        --no-dev

if [[ ! -e "${CONFIG_PATH}" ]]; then
    install -m 0640 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
        "${SOURCE_ROOT}/imago.toml" "${CONFIG_PATH}"
    printf '\nsources = ["/data/imago/prompts/**/*.txt"]\n' >>"${CONFIG_PATH}"
fi
secure_shared_config
validate_release_config "${STAGED_RELEASE}"

publish_deploy_marker drain

PROFILE_COMMAND=(
    "${STAGED_RELEASE}/.venv/bin/imago"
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

if systemctl is-active --quiet "${SERVICE_NAME}.service"; then
    systemctl stop "${SERVICE_NAME}.service"
    SERVICE_STOPPED=1
fi
mark_transaction_state service-stopped

backup_queue_state
if [[ "${#PROFILE_COMMAND[@]}" -gt 3 ]]; then
    (
        cd "${APP_HOME}"
        runuser -u "${SERVICE_USER}" -- env \
            HOME="${APP_HOME}" \
            "${PROFILE_COMMAND[@]}"
    )
fi
validate_release_config "${STAGED_RELEASE}"
[[ -d "${UNIT_MODEL_ROOT}" ]] || fail \
    "Configured model root does not exist: ${UNIT_MODEL_ROOT}"
configure_runtime_directories

install -d -m 0755 /usr/local/libexec
install -m 0755 "${BASH_SOURCE[0]}" "${SERVICE_DRIVER}"
install -m 0644 <(render_unit) "${UNIT_PATH}"
systemctl daemon-reload
systemctl disable --now "${SERVICE_NAME}-retry.service" >/dev/null 2>&1 || true
rm -f "/etc/systemd/system/${SERVICE_NAME}-retry.service"

sync -f "${STAGED_RELEASE}"
sync -f "${DEPLOY_BACKUP}"
rm -f -- "${CURRENT_LINK_NEXT}"
ln -s "${STAGED_RELEASE}" "${CURRENT_LINK_NEXT}"
mv -Tf -- "${CURRENT_LINK_NEXT}" "${CURRENT_LINK}"
sync -f "${RUNTIME_DIR}"
CURRENT_SWITCHED=1
mark_transaction_state current-switched

if systemctl is-failed --quiet "${SERVICE_NAME}.service"; then
    systemctl reset-failed "${SERVICE_NAME}.service"
fi

if [[ "${START_SERVICE}" -eq 1 ]]; then
    publish_deploy_marker starting
    systemctl enable --now "${SERVICE_NAME}.service"
    if ! systemctl is-active --quiet "${SERVICE_NAME}.service"; then
        systemctl --no-pager --full status "${SERVICE_NAME}.service" || true
        rollback_deployment "${SERVICE_NAME}.service did not become active."
    fi
    mapfile -t SERVICE_URLS < <(
        cd "${APP_HOME}"
        runuser -u "${SERVICE_USER}" -- env \
            HOME="${APP_HOME}" \
            "${STAGED_RELEASE}/.venv/bin/python" \
            -c 'import sys
from imago.cli import parse_args
from imago.mcp_server import loopback_http_url
args = parse_args(["--config", sys.argv[1]])
print(f"{loopback_http_url(args.api_host, args.api_port)}/health")
print(
    f"{loopback_http_url(args.mcp_host, args.mcp_port)}/mcp"
    if args.service_mode and args.mcp_enabled
    else ""
)' \
            "${CONFIG_PATH}"
    )
    [[ "${#SERVICE_URLS[@]}" -eq 2 ]] || \
        rollback_deployment "Could not derive service health-check URLs."
    HEALTH_URL="${SERVICE_URLS[0]}"
    MCP_URL="${SERVICE_URLS[1]}"
    if ! timeout 60 runuser -u "${SERVICE_USER}" -- env \
        HOME="${APP_HOME}" \
        "${STAGED_RELEASE}/.venv/bin/python" \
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
    if [[ -n "${MCP_URL}" ]] && ! timeout 20 runuser -u "${SERVICE_USER}" -- env \
        HOME="${APP_HOME}" \
        "${STAGED_RELEASE}/.venv/bin/python" \
        -c 'import sys
from imago.deployment import probe_mcp_endpoint
probe_mcp_endpoint(sys.argv[1])' \
        "${MCP_URL}"; then
        systemctl --no-pager --full status "${SERVICE_NAME}.service" || true
        rollback_deployment "${SERVICE_NAME}.service MCP check failed."
    fi
    systemctl --no-pager --full status "${SERVICE_NAME}.service"
else
    printf 'Installed %s without starting it.\n' "${SERVICE_NAME}.service"
    printf 'Start it with: systemctl enable --now %s.service\n' "${SERVICE_NAME}"
fi

if ! clear_transaction_journal; then
    rollback_deployment "Could not durably commit the deployment."
fi
trap - ERR INT TERM HUP
DEPLOY_ACTIVE=0
cleanup_deploy_backup
rm -f -- "${DEPLOY_MARKER}" "${DEPLOY_MARKER_TEMP}"
printf 'Active release: %s\n' "${STAGED_RELEASE}"
printf 'Configuration: %s\n' "${CONFIG_PATH}"
printf 'State directory: %s\n' "${UNIT_STATE_DIR}"
printf 'Prompt directory: %s\n' "${APP_HOME}/prompts"
printf 'Output directory: %s\n' "${UNIT_OUTPUT_DIR}"
printf 'Job output directory: %s\n' "${UNIT_JOB_OUTPUT_DIR}"
printf 'Idle output directory: %s\n' "${UNIT_IDLE_OUTPUT_DIR}"
printf 'Probe output directory: %s\n' "${UNIT_PROBE_OUTPUT_DIR}"
if gpu_summary="$(
    timeout "${PROBE_TIMEOUT}" runuser -u "${SERVICE_USER}" -- env \
        HOME="${RUNTIME_DIR}" \
        XDG_CACHE_HOME="${CACHE_DIR}" \
        TRITON_CACHE_DIR="${CACHE_DIR}/triton" \
        CUDA_CACHE_PATH="${CACHE_DIR}/nv" \
        CUDA_CACHE_MAXSIZE=2147483648 \
        PYTORCH_ALLOC_CONF=expandable_segments:True \
        TORCHINDUCTOR_FX_GRAPH_CACHE=1 \
        "${STAGED_RELEASE}/.venv/bin/python" \
        -m imago.accel 2>/dev/null
)" && [[ -n "${gpu_summary}" ]]; then
    printf 'GPU acceleration: %s\n' "${gpu_summary}"
fi
