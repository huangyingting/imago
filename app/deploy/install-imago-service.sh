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
# Inductor's compile cache. Only a GPU architecture change clears it: a cold
# cache recompiles every model and can change rendered pixels.
INDUCTOR_CACHE_DIR="/var/cache/imago/inductor"
SERVICE_NAME="imago"
# The service account: IMAGO_SERVICE_USER, else the account that invoked sudo.
# The rendered unit exports it so the installed service driver sees it too.
SERVICE_USER="${IMAGO_SERVICE_USER:-}"
if [[ -z "${SERVICE_USER}" && "${SUDO_USER:-root}" != "root" ]]; then
    SERVICE_USER="${SUDO_USER}"
fi
SERVICE_GROUP="${SERVICE_USER}"
UNIT_PATH="/etc/systemd/system/${SERVICE_NAME}.service"
UNIT_PATH_TEMP="${UNIT_PATH}.new"
SERVICE_DRIVER="/usr/local/libexec/imago-service"
DEPLOY_LOCK="/run/lock/imago-deploy.lock"
DEPLOY_MARKER="/run/imago-deploying"
DEPLOY_MARKER_TEMP="${DEPLOY_MARKER}.new"
DEPLOY_STATE_DIR="/var/lib/imago-deploy"
DEPLOY_BACKUP="${DEPLOY_STATE_DIR}/rollback"
TRANSACTION_JOURNAL="${DEPLOY_STATE_DIR}/transaction"
TRANSACTION_JOURNAL_TEMP="${TRANSACTION_JOURNAL}.new"
CURRENT_LINK_NEXT="${RUNTIME_DIR}/.current.next"
RETRY_INTERVAL=30
PROBE_TIMEOUT=30
# Seconds a rollback lets the service drain before killing it: the rollback
# is already failing, so it does not wait out the unit's 45-minute drain.
ROLLBACK_STOP_TIMEOUT=30
START_SERVICE=1
PIPELINE_PROFILE=""
ROLLBACK_RUNNING=0
DEPLOY_ACTIVE=0
SERVICE_STOPPED=0
CURRENT_SWITCHED=0
RECOVERING_INTERRUPTED=0
STAGED_RELEASE=""
UV_INSTALLER=""
INSTALLER_PID="${BASHPID}"
# The uv version is app/pyproject.toml's required-version; this checksum is
# the reviewed Astral installer script for that version.
UV_VERSION=""
UV_INSTALLER_SHA256="a7e3924ea1cd06bf1518c577d635c624ae2e2db030e0fc8ff8cf426224384e17"

# The environment of the service and of every Python probe the installer and
# preflight run as the service account; the unit renders it as Environment=.
SERVICE_ENV=(
    "XDG_CACHE_HOME=${CACHE_DIR}"
    "TRITON_CACHE_DIR=${CACHE_DIR}/triton"
    "CUDA_CACHE_PATH=${CACHE_DIR}/nv"
    "CUDA_CACHE_MAXSIZE=2147483648"
    "PYTHONUNBUFFERED=1"
    "PYTORCH_ALLOC_CONF=expandable_segments:True"
    "TORCHINDUCTOR_CACHE_DIR=${INDUCTOR_CACHE_DIR}"
    "TORCHINDUCTOR_FX_GRAPH_CACHE=1"
    "IMAGO_DEPLOY_MARKER=${DEPLOY_MARKER}"
    "IMAGO_DEPLOY_JOURNAL=${TRANSACTION_JOURNAL}"
    "IMAGO_SERVICE_USER=${SERVICE_USER}"
)

# Effective runtime settings, read from the configuration by
# load_effective_paths. The defaults only serve --print-unit.
UNIT_MODEL_ROOT="${MODEL_ROOT}"
UNIT_STATE_DIR="${APP_HOME}/state"
UNIT_MEDIA_DIR="${APP_HOME}/media"
UNIT_LOG_FILE=""
HEALTH_URL=""
MCP_URL=""
GPU_SUMMARY=""

usage() {
    cat <<'EOF'
Usage: sudo deploy/install-imago-service.sh [OPTIONS]

Installs imago in an inactive release slot under /data/imago/runtime/releases and
atomically switches /data/imago/runtime/current. Runtime configuration, generated
output, caches, and uv remain outside releases. Unless uv at the version that
app/pyproject.toml requires is available, the official Astral standalone
installer installs it under /data/imago/runtime/bin without modifying shell
profiles.

Options:
  --pipeline PROFILE        Apply the latest packaged profile revision.
  --no-start                Install and validate without starting the service.
  -h, --help                Show this help.

If no profile option is supplied, the existing pipeline
configuration is preserved. Operational settings such as sources, state,
output, API, and logging remain independent of profile updates.

Environment:
  IMAGO_SERVICE_USER
              Account that runs the service (default: the user that invoked sudo).
  UV_BIN      Use a specific existing uv executable of the required version.
EOF
}

# Stops the service within ROLLBACK_STOP_TIMEOUT seconds: the stop job's
# SIGINT starts the drain, and whatever still runs at the deadline is killed,
# which ends the stop job. Nothing the drain would finish survives a
# rollback, which restores the queue state of its snapshot.
stop_service_for_rollback() {
    local waited=0

    systemctl stop --no-block "${SERVICE_NAME}.service" || return 1
    while [[ "$(systemctl show --property=ActiveState --value "${SERVICE_NAME}.service")" \
        =~ ^(active|activating|deactivating|reloading)$ ]]; do
        if [[ "${waited}" -ge "${ROLLBACK_STOP_TIMEOUT}" ]]; then
            systemctl kill --signal=SIGKILL "${SERVICE_NAME}.service" || return 1
            break
        fi
        sleep 1
        waited=$((waited + 1))
    done
    systemctl stop "${SERVICE_NAME}.service"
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
        stop_service_for_rollback || rollback_failed=1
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
        install -m 0660 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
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

    if ! restore_queue_state; then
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

# The journal outlives a reboot, so it names this installer by PID, boot ID
# and process start time (field 22 of /proc/PID/stat): a recycled PID after a
# reboot does not make an interrupted transaction look live to the service.
transaction_record() {
    local boot_id
    local stat
    local -a fields=()

    boot_id="$(</proc/sys/kernel/random/boot_id)"
    stat="$(</proc/$$/stat)"
    # The command name may contain spaces; fields resume after its ")".
    read -r -a fields <<<"${stat##*\)}"
    [[ -n "${boot_id}" && "${#fields[@]}" -gt 19 ]] || return 1
    printf 'transaction-active %s %s %s\n' "$$" "${boot_id}" "${fields[19]}"
}

publish_transaction_journal() {
    rm -f -- "${TRANSACTION_JOURNAL_TEMP}"
    transaction_record >"${TRANSACTION_JOURNAL_TEMP}"
    chmod 0644 "${TRANSACTION_JOURNAL_TEMP}"
    sync -f "${TRANSACTION_JOURNAL_TEMP}"
    mv -f -- "${TRANSACTION_JOURNAL_TEMP}" "${TRANSACTION_JOURNAL}"
    sync -f "${DEPLOY_STATE_DIR}"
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
    rm -f -- "${TRANSACTION_JOURNAL_TEMP}" "${UNIT_PATH_TEMP}"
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

    [[ -L "${CURRENT_LINK}" ]] || fail \
        "${CURRENT_LINK} is not a symbolic link to an installed release."
    resolved="$(readlink -f -- "${CURRENT_LINK}")" || fail \
        "Could not resolve ${CURRENT_LINK}."
    [[ -d "${resolved}" ]] || fail \
        "Current release is unavailable: ${resolved}"
    printf '%s\n' "${resolved}"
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

# Runs a release's Python as the service account with the service
# environment, from APP_HOME with HOME=APP_HOME so relative and "~"
# configuration paths resolve as the installer has always resolved them.
# SECONDS of 0 disables the time limit.
service_python() {
    local seconds="$1"
    local runtime_home="$2"
    shift 2

    (
        cd "${APP_HOME}"
        timeout "${seconds}" runuser -u "${SERVICE_USER}" -- env \
            "${SERVICE_ENV[@]}" \
            HOME="${APP_HOME}" \
            "${runtime_home}/.venv/bin/python" "$@"
    )
}

# Reads the effective runtime settings of CONFIG_PATH as RUNTIME_HOME's
# release resolves them, one Python start for installer and preflight alike.
# MODE "cuda" also initialises CUDA (exit status 3 when that fails) and adds
# the GPU acceleration summary.
read_deploy_settings() {
    local runtime_home="$1"
    local mode="$2"
    local seconds=0

    if [[ "${mode}" == "cuda" ]]; then
        seconds="$((PROBE_TIMEOUT * 2))"
    fi
    service_python "${seconds}" "${runtime_home}" -c 'import sys
from pathlib import Path
from imago.cli_options import parse_args
from imago.mcp_server import loopback_http_url

config, app_home, mode = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
args = parse_args(["--config", config])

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

log_file = getattr(args, "log_file", None)
settings = [
    configured_path("model-root", args.model_root, absolute_required=True),
    configured_path("state-dir", args.state_dir),
    configured_path("media-dir", args.media_dir),
    "-" if log_file is None else configured_path("log-file", log_file),
    f"{loopback_http_url(args.api_host, args.api_port)}/health",
    f"{loopback_http_url(args.mcp_host, args.mcp_port)}/mcp"
    if args.service_mode and args.mcp_enabled
    else "-",
]
print("\n".join(settings), flush=True)
if mode == "cuda":
    import torch

    try:
        torch.cuda.init()
    except Exception as exc:
        print(f"PyTorch CUDA initialization failed: {exc}", file=sys.stderr)
        raise SystemExit(3)
    try:
        from imago.accel import (
            detect_gpu_acceleration_profile,
            format_gpu_acceleration_summary,
        )

        print(format_gpu_acceleration_summary(detect_gpu_acceleration_profile()))
    except Exception:
        print("-")' \
        "${CONFIG_PATH}" \
        "${APP_HOME}" \
        "${mode}"
}

load_effective_paths() {
    local runtime_home="$1"
    local mode="${2:-settings}"
    local expected=6
    local output=""
    local status=0
    local -a settings=()

    [[ -x "${runtime_home}/.venv/bin/python" ]] || fail \
        "Runtime Python is unavailable: ${runtime_home}/.venv/bin/python"
    [[ -x "${runtime_home}/.venv/bin/imago" ]] || fail \
        "Runtime executable is unavailable: ${runtime_home}/.venv/bin/imago"
    [[ -f "${CONFIG_PATH}" ]] || fail \
        "Configuration is unavailable: ${CONFIG_PATH}"

    output="$(read_deploy_settings "${runtime_home}" "${mode}")" || status=$?
    if [[ "${status}" -eq 3 ]]; then
        fail "PyTorch CUDA initialization failed."
    fi
    [[ "${status}" -eq 0 ]] || fail \
        "Could not read effective runtime settings from ${CONFIG_PATH}."
    if [[ "${mode}" == "cuda" ]]; then
        expected=7
    fi
    mapfile -t settings <<<"${output}"
    [[ "${#settings[@]}" -eq "${expected}" ]] || fail \
        "Could not read effective runtime settings from ${CONFIG_PATH}."

    UNIT_MODEL_ROOT="${settings[0]}"
    UNIT_STATE_DIR="${settings[1]}"
    UNIT_MEDIA_DIR="${settings[2]}"
    UNIT_LOG_FILE="${settings[3]#-}"
    HEALTH_URL="${settings[4]}"
    MCP_URL="${settings[5]#-}"
    GPU_SUMMARY="${settings[6]:-}"
    GPU_SUMMARY="${GPU_SUMMARY#-}"
    require_approved_runtime_path "model-root" "${UNIT_MODEL_ROOT}"
    require_approved_runtime_path "state-dir" "${UNIT_STATE_DIR}"
    require_approved_runtime_path "media-dir" "${UNIT_MEDIA_DIR}"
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

# Fails unless RUNTIME_HOME's release can open every store in the configured
# state directory. The check only reads, so it runs beside the service before
# the drain, which can take up to 45 minutes, rather than at the new start.
check_release_stores() {
    local runtime_home="$1"

    if ! (
        cd "${APP_HOME}"
        runuser -u "${SERVICE_USER}" -- env \
            HOME="${APP_HOME}" \
            "${runtime_home}/.venv/bin/imago" \
            --config "${CONFIG_PATH}" \
            --check-stores
    ); then
        fail "The staged release cannot open the stores in ${UNIT_STATE_DIR}; reset the job queues for the new stored format, then re-run the installer."
    fi
}

require_model_root_access() {
    [[ -d "${UNIT_MODEL_ROOT}" ]] || fail \
        "Configured model root does not exist: ${UNIT_MODEL_ROOT}"
    runuser -u "${SERVICE_USER}" -- test -x "${UNIT_MODEL_ROOT}" || fail \
        "${SERVICE_USER} cannot access model root ${UNIT_MODEL_ROOT}."
}

systemd_quote() {
    local value="$1"

    value="${value//\\/\\\\}"
    value="${value//\"/\\\"}"
    printf '"%s"' "${value}"
}

render_unit() {
    local entry
    local path

    cat <<EOF
[Unit]
Description=Imago renderer and local image API
After=cloud-init.service data.mount local-fs.target nvidia-persistenced.service
Wants=data.mount nvidia-persistenced.service
StartLimitIntervalSec=300
StartLimitBurst=5

[Service]
Type=simple
User=${SERVICE_USER}
Group=${SERVICE_GROUP}
Environment=HOME=${RUNTIME_DIR}
EOF
    for entry in "${SERVICE_ENV[@]}"; do
        printf 'Environment=%s\n' "${entry}"
    done
    cat <<EOF
CacheDirectory=imago
ExecStartPre=+${SERVICE_DRIVER} --service-preflight
ExecStart=${SERVICE_DRIVER} --service-run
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
        "${UNIT_MEDIA_DIR}"; do
        printf 'ReadWritePaths=-%s\n' "$(systemd_quote "${path}")"
    done
    if [[ -n "${UNIT_LOG_FILE}" ]]; then
        printf 'ReadWritePaths=-%s\n' \
            "$(systemd_quote "$(dirname -- "${UNIT_LOG_FILE}")")"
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

    # The preflight runs inside imago's own start job, so it repairs the mount
    # without reloading systemd: udev metadata, then one more data.mount start.
    if ! mountpoint --quiet "${DATA_MOUNT}"; then
        service_log "${DATA_MOUNT} is not mounted; starting data.mount"
        refresh_data_mount_device
        systemctl reset-failed data.mount
        timeout "${PROBE_TIMEOUT}" systemctl start data.mount \
            || fail "Could not start data.mount."
        mountpoint --quiet "${DATA_MOUNT}" \
            || fail "${DATA_MOUNT} is still not mounted."
    fi

    runtime_home="$(resolve_runtime_home)"
    timeout "${PROBE_TIMEOUT}" nvidia-modprobe >/dev/null 2>&1 \
        || fail "NVIDIA kernel devices are unavailable."
    timeout "${PROBE_TIMEOUT}" nvidia-smi \
        --query-gpu=name --format=csv,noheader >/dev/null 2>&1 \
        || fail "NVIDIA GPU initialization failed."
    timeout "${PROBE_TIMEOUT}" nvidia-modprobe -u >/dev/null 2>&1 \
        || fail "NVIDIA UVM initialization failed."
    sync_gpu_cache_arch
    # One Python start resolves the configured paths, initialises CUDA
    # through the installed PyTorch, and reports the acceleration profile.
    load_effective_paths "${runtime_home}" cuda
    require_model_root_access
    if [[ -n "${GPU_SUMMARY}" ]]; then
        service_log "GPU optimization profile: ${GPU_SUMMARY}"
    fi
    service_log "data mount, runtime, configured model root, and CUDA are ready"
}

service_run() {
    local runtime_home

    runtime_home="$(resolve_runtime_home)"
    [[ -x "${runtime_home}/.venv/bin/imago" ]] || fail \
        "Runtime executable is unavailable in ${runtime_home}."
    cd "${APP_HOME}"
    exec "${runtime_home}/.venv/bin/imago" \
        --config "${CONFIG_PATH}" "$@"
}

# Compiled kernels are specific to the GPU architecture, so a change of
# architecture is the one event that clears the compile caches.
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
            "${INDUCTOR_CACHE_DIR}" \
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

# Lists the state-directory stores the rollback snapshot covers, one
# "database NAME" or "file NAME" per line. imago.backup owns the list, read
# through the staged release.
snapshot_state_entries() {
    service_python 0 "${STAGED_RELEASE}" -c 'from imago.backup import DATABASES, STATE_FILES

for name in sorted(DATABASES):
    print("database", name)
for name in sorted(STATE_FILES):
    print("file", name)'
}

backup_queue_state() {
    local backup_dir="${DEPLOY_BACKUP}/queue-state"
    local pending_dir="${DEPLOY_BACKUP}/queue-state.pending"
    local kind
    local name
    local state_dir="${UNIT_STATE_DIR}"

    [[ -f "${DEPLOY_BACKUP}/had-config" ]] || return 0
    [[ -d "${state_dir}" ]] || return 0
    if [[ -d "${pending_dir}" ]]; then
        find "${pending_dir}" -mindepth 1 -delete
        rmdir "${pending_dir}"
    elif [[ -e "${pending_dir}" || -L "${pending_dir}" ]]; then
        rm -f -- "${pending_dir}"
    fi
    install -d "${pending_dir}" "${pending_dir}/files"
    printf '%s\n' "${state_dir}" >"${pending_dir}/state-dir"
    snapshot_state_entries >"${pending_dir}/entries"
    while read -r kind name; do
        [[ "${name}" =~ ^\.?[A-Za-z0-9][A-Za-z0-9._-]*$ ]] \
            || fail "Invalid state file name: ${name}"
        [[ -f "${state_dir}/${name}" ]] || continue
        case "${kind}" in
            database)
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
                    "${state_dir}/${name}"
                ;;
            file)
                ;;
            *)
                fail "Invalid state entry kind: ${kind}"
                ;;
        esac
        cp -a "${state_dir}/${name}" "${pending_dir}/files/${name}"
    done <"${pending_dir}/entries"
    mv "${pending_dir}" "${backup_dir}"
    sync -f "${backup_dir}"
}

restore_queue_state() {
    local backup_dir="${DEPLOY_BACKUP}/queue-state"
    local kind
    local name
    local state_dir
    local target

    [[ -d "${backup_dir}" ]] || return 0
    [[ -f "${backup_dir}/state-dir" && -f "${backup_dir}/entries" ]] \
        || return 1
    state_dir="$(cat "${backup_dir}/state-dir")"
    require_approved_runtime_path "rollback state-dir" "${state_dir}" || return 1
    if [[ ! -d "${state_dir}" ]]; then
        install -d -m 2750 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
            "${state_dir}" || return 1
    fi
    # Stage every snapshot copy beside its store first, then replace the
    # stores; a store the snapshot lacks did not exist and is removed.
    while read -r kind name; do
        [[ -f "${backup_dir}/files/${name}" ]] || continue
        cp -a "${backup_dir}/files/${name}" \
            "${state_dir}/.${name}.rollback.$$" || return 1
    done <"${backup_dir}/entries"
    while read -r kind name; do
        target="${state_dir}/${name}"
        if [[ "${kind}" == "database" ]]; then
            rm -f "${target}-wal" "${target}-shm" || return 1
        fi
        rm -f "${target}" || return 1
        if [[ -f "${backup_dir}/files/${name}" ]]; then
            mv -f "${state_dir}/.${name}.rollback.$$" "${target}" || return 1
        fi
    done <"${backup_dir}/entries"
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
    if systemctl is-active --quiet "${SERVICE_NAME}.service"; then
        : >"${DEPLOY_BACKUP}/service-was-active"
    fi
    if systemctl is-enabled --quiet "${SERVICE_NAME}.service"; then
        : >"${DEPLOY_BACKUP}/service-was-enabled"
    fi

    : >"${DEPLOY_BACKUP}/snapshot-ready"
    sync -f "${DEPLOY_BACKUP}"
    DEPLOY_ACTIVE=1
    trap 'rollback_deployment "Deployment command failed."' ERR
    trap 'rollback_deployment "Deployment interrupted by SIGINT."' INT
    trap 'rollback_deployment "Deployment interrupted by SIGTERM."' TERM
    trap 'rollback_deployment "Deployment interrupted by SIGHUP."' HUP
    publish_transaction_journal
}

recover_interrupted_deployment() {
    [[ -f "${TRANSACTION_JOURNAL}" ]] || return 0

    printf 'Warning: interrupted Imago deployment detected; restoring its snapshot.\n' \
        >&2
    RECOVERING_INTERRUPTED=1
    SERVICE_STOPPED=1
    # The journal names the interrupted installer, which is gone (for example
    # after a reboot). Take it over before restarting the restored service:
    # a service that sees a dead owner treats the transaction as abandoned
    # and exits, which left the rollback incomplete.
    publish_transaction_journal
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

configure_runtime_directories() {
    install -d -m 2750 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
        "${UNIT_STATE_DIR}" \
        "${UNIT_MEDIA_DIR}" \
        "${UNIT_MEDIA_DIR}/system"
    # The node's prompt files: the group may drop files in.
    install -d -m 2770 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
        "${UNIT_MEDIA_DIR}/system/prompts"
    if [[ -n "${UNIT_LOG_FILE}" ]]; then
        install -d -m 2750 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
            "$(dirname -- "${UNIT_LOG_FILE}")"
    fi
    require_model_root_access
}

require_service_user() {
    [[ -n "${SERVICE_USER}" ]] || fail \
        "Set IMAGO_SERVICE_USER or run the installer with sudo from the service account."
}

case "${1:-}" in
    --service-preflight)
        [[ "$#" -eq 1 ]] || fail "--service-preflight does not accept arguments."
        require_service_user
        service_preflight
        exit
        ;;
    --service-run)
        [[ "$#" -eq 1 ]] || fail "--service-run does not accept arguments."
        require_service_user
        service_run
        exit
        ;;
    --check-source-drained)
        # The queue-stop probe's one supported check; it runs as the caller.
        [[ "$#" -eq 1 ]] || fail "--check-source-drained does not accept arguments."
        service_run --check-source-drained
        exit
        ;;
    --print-unit)
        [[ "$#" -eq 1 ]] || fail "--print-unit does not accept arguments."
        require_service_user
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

require_service_user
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
UV_VERSION="$(python3 -c 'import sys
import tomllib

with open(sys.argv[1], "rb") as pyproject:
    required = tomllib.load(pyproject)["tool"]["uv"]["required-version"]
if not required.startswith("=="):
    raise SystemExit(f"required-version must pin one uv version: {required}")
print(required[2:])' "${SOURCE_ROOT}/pyproject.toml")" || fail \
    "Could not read the required uv version from ${SOURCE_ROOT}/pyproject.toml."
[[ "${UV_VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || fail \
    "The required uv version must be a stable semantic version: ${UV_VERSION}"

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

# Runs "COMMAND... --version" and succeeds only for the required uv version.
uv_is_required_version() {
    local reported

    reported="$("$@" --version 2>/dev/null)" || return 1
    [[ "${reported}" == "uv ${UV_VERSION}" \
        || "${reported}" == "uv ${UV_VERSION} "* ]]
}

# Every install enforces the pin: an existing uv of another version is
# replaced by a verified bootstrap of the required one.
UV_SOURCE=""
if [[ -n "${UV_BIN:-}" ]]; then
    [[ -x "${UV_BIN}" ]] || fail "UV_BIN is not executable: ${UV_BIN}"
    uv_is_required_version "${UV_BIN}" || fail \
        "UV_BIN is not uv ${UV_VERSION}: ${UV_BIN}"
    UV_SOURCE="${UV_BIN}"
elif uv_is_required_version runuser -u "${SERVICE_USER}" -- "${BIN_DIR}/uv"; then
    UV_SOURCE="${BIN_DIR}/uv"
elif command -v uv >/dev/null && uv_is_required_version "$(command -v uv)"; then
    UV_SOURCE="$(command -v uv)"
fi

if [[ -n "${UV_SOURCE}" ]]; then
    if [[ "${UV_SOURCE}" != "${BIN_DIR}/uv" ]]; then
        install -m 0755 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
            "${UV_SOURCE}" "${BIN_DIR}/uv"
    fi
else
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
    uv_is_required_version runuser -u "${SERVICE_USER}" -- "${BIN_DIR}/uv" \
        || fail "Astral's uv installer did not create uv ${UV_VERSION} in ${BIN_DIR}"
    rm -f -- "${UV_INSTALLER}"
    UV_INSTALLER=""
fi
runuser -u "${SERVICE_USER}" -- "${BIN_DIR}/uv" --version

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
# The staged slot was cleared, so the release holds exactly this source
# tree's backend, including only its own built Studio under imago/web.
rsync -a --delete --chown="${SERVICE_USER}:${SERVICE_GROUP}" \
    "${SOURCE_ROOT}/backend/" "${STAGED_RELEASE}/backend/"

runuser -u "${SERVICE_USER}" -- env \
    HOME="${RUNTIME_DIR}" \
    UV_CACHE_DIR="${CACHE_DIR}/uv" \
    "${BIN_DIR}/uv" sync \
        --project "${STAGED_RELEASE}" \
        --frozen \
        --no-dev

if [[ ! -e "${CONFIG_PATH}" ]]; then
    install -m 0660 -o "${SERVICE_USER}" -g "${SERVICE_GROUP}" \
        "${SOURCE_ROOT}/imago.toml" "${CONFIG_PATH}"
    printf '\nsources = ["%s/media/system/prompts/**/*.txt"]\n' "${APP_HOME}" >>"${CONFIG_PATH}"
fi
secure_shared_config
validate_release_config "${STAGED_RELEASE}"
check_release_stores "${STAGED_RELEASE}"

publish_deploy_marker drain

PROFILE_COMMAND=(
    "${STAGED_RELEASE}/.venv/bin/imago"
    --config "${CONFIG_PATH}"
)
if [[ -n "${PIPELINE_PROFILE}" ]]; then
    PROFILE_COMMAND+=(--apply-profile "${PIPELINE_PROFILE}")
fi

if systemctl is-active --quiet "${SERVICE_NAME}.service"; then
    systemctl stop "${SERVICE_NAME}.service"
    SERVICE_STOPPED=1
fi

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
configure_runtime_directories

install -d -m 0755 /usr/local/libexec
install -m 0755 "${BASH_SOURCE[0]}" "${SERVICE_DRIVER}"
# Rendered to a file first, so a rendering failure stops the deployment.
rm -f -- "${UNIT_PATH_TEMP}"
render_unit >"${UNIT_PATH_TEMP}"
chmod 0644 "${UNIT_PATH_TEMP}"
mv -f -- "${UNIT_PATH_TEMP}" "${UNIT_PATH}"
systemctl daemon-reload

sync -f "${STAGED_RELEASE}"
sync -f "${DEPLOY_BACKUP}"
rm -f -- "${CURRENT_LINK_NEXT}"
ln -s "${STAGED_RELEASE}" "${CURRENT_LINK_NEXT}"
mv -Tf -- "${CURRENT_LINK_NEXT}" "${CURRENT_LINK}"
sync -f "${RUNTIME_DIR}"
CURRENT_SWITCHED=1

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
    if ! service_python 60 "${STAGED_RELEASE}" -c 'import sys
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
    if [[ -n "${MCP_URL}" ]] && ! service_python 20 "${STAGED_RELEASE}" -c 'import sys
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
printf 'Prompt directory: %s\n' "${UNIT_MEDIA_DIR}/system/prompts"
printf 'Media directory: %s\n' "${UNIT_MEDIA_DIR}"
if gpu_summary="$(
    service_python "${PROBE_TIMEOUT}" "${STAGED_RELEASE}" -m imago.accel 2>/dev/null
)" && [[ -n "${gpu_summary}" ]]; then
    printf 'GPU acceleration: %s\n' "${gpu_summary}"
fi
