#!/usr/bin/env python3
"""Monitor Azure VMs and the configured systemd service on each VM.

For each VM, a poll cycle starts stopped VMs only when pending work exists.
On a running VM, it checks the service with Azure RunCommand. A terminally
failed service receives one incident-level reset and non-blocking restart. A
second terminal failure or recovery timeout creates a durable lockout before
the VM is deallocated, preventing job-gated auto-start until an operator reset.
An active but idle service can instead permanently disable and deallocate its
VM according to the configured work check.

The monitor also distinguishes its own VM stops from unexpected shutdowns. It
can run continuously under a process supervisor or execute one cycle from an
Azure Functions timer trigger.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import logging
import logging.handlers
import os
import re
import signal
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict
from urllib.parse import urlparse

import yaml

from azure_client import (
    StartResult,
    TenantCredentialCache,
    VmController,
    build_credential,
)
from command_store import CommandStore, CommandStoreError, FileCommandStore, utc_now
from control_store import ControlStoreError
from guest_actions import (
    BUILTIN_GUEST_ACTIONS,
    command_service_name,
    commands_enabled,
    resolve_guest_action,
)
from hooks import has_pending_job, is_imago_working
from service_config import (
    azure_vm_resource_id,
    canonical_service_name,
    configured_services,
    monitored_services,
    vm_state_key,
)
from state_store import (
    StateStore,
    StateStoreError,
    cleared_all_recovery_state,
    cleared_recovery_state,
    cleared_start_retry_state,
)

log = logging.getLogger("imagomonitor")

_SHOULD_STOP = False
_SYSTEMD_UNIT_RE = re.compile(r"^[A-Za-z0-9_.@:-]+$")
_RESTART_ACCEPTED_MARKER = "IMAGO_MONITOR_RESTART_ACCEPTED"
_UNKNOWN_SERVICE_STATE = "unknown"
_CONTROL_MODES = frozenset({"managed", "observe", "suspended"})
_GUEST_ACTION_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,99}$")
_SERVICE_RECOVERY_DEFAULT = {
    "restart_attempts": 0,
    "cloud_recovery_issued": False,
    "recovery_started_at": None,
    "recovery_lockout": False,
    "recovery_lockout_reason": None,
}
_COMMAND_DISPATCH_GRACE_SECONDS = 120


class ConfigError(ValueError):
    """Raised when monitor configuration is missing or unsafe."""


def _handle_signal(signum, _frame):
    global _SHOULD_STOP
    log.info("Received signal %s, shutting down after current cycle", signum)
    _SHOULD_STOP = True


def setup_logging(log_file: str, level: str) -> None:
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s [%(name)s] %(message)s"
    )
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.addHandler(stream_handler)
    logging.getLogger("azure").setLevel(logging.WARNING)

    try:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)) or ".", exist_ok=True)
        handler = logging.handlers.RotatingFileHandler(
            log_file, maxBytes=10 * 1024 * 1024, backupCount=5
        )
    except OSError as exc:
        log.warning("Cannot open log file %s; using console only: %s", log_file, exc)
        return
    handler.setFormatter(formatter)
    root.addHandler(handler)


def _required_string(cfg: Dict[str, Any], key: str, context: str) -> str:
    value = cfg.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{context}.{key} must be a non-empty string")
    return value


def _positive_int(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{context} must be a positive integer")
    if value <= 0:
        raise ConfigError(f"{context} must be a positive integer")
    return value


def _validate_hook(
    hook: Any,
    context: str,
    allowed_types: set[str],
    default_type: str,
) -> None:
    if hook is None:
        return
    if not isinstance(hook, dict):
        raise ConfigError(f"{context} must be a mapping")

    hook_type = hook.get("type", default_type)
    if not isinstance(hook_type, str) or hook_type not in allowed_types:
        raise ConfigError(
            f"{context}.type must be one of {', '.join(sorted(allowed_types))}"
        )
    allowed_fields = {
        "always": {"type"},
        "systemd_only": {"type"},
        "file": {"type", "file"},
        "http": {"type", "http"},
        "command": {"type", "command"},
        "log_activity": {"type", "log_activity"},
    }[hook_type]
    unknown_fields = set(hook) - allowed_fields
    if unknown_fields:
        raise ConfigError(
            f"{context} contains unknown fields: "
            + ", ".join(sorted(unknown_fields))
        )

    if hook_type == "file":
        _required_string(hook, "file", context)
    elif hook_type == "http":
        url = _required_string(hook, "http", context)
        parsed_url = urlparse(url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ConfigError(f"{context}.http must be a valid HTTP(S) URL")
    elif hook_type == "command":
        _required_string(hook, "command", context)
    elif hook_type == "log_activity":
        log_activity = hook.get("log_activity")
        if not isinstance(log_activity, dict):
            raise ConfigError(f"{context}.log_activity must be a mapping")
        unknown_fields = set(log_activity) - {"path", "max_idle_seconds"}
        if unknown_fields:
            raise ConfigError(
                f"{context}.log_activity contains unknown fields: "
                + ", ".join(sorted(unknown_fields))
            )
        _required_string(log_activity, "path", f"{context}.log_activity")
        _positive_int(
            log_activity.get("max_idle_seconds", 900),
            f"{context}.log_activity.max_idle_seconds",
        )


def validate_config(config: Any) -> Dict[str, Any]:
    if not isinstance(config, dict):
        raise ConfigError("Configuration root must be a mapping")

    global_cfg = config.get("global", {})
    if not isinstance(global_cfg, dict):
        raise ConfigError("global must be a mapping")
    _positive_int(
        global_cfg.get("poll_interval_seconds", 60),
        "global.poll_interval_seconds",
    )
    start_retry_interval = _positive_int(
        global_cfg.get("start_retry_interval_seconds", 900),
        "global.start_retry_interval_seconds",
    )
    start_retry_max_interval = _positive_int(
        global_cfg.get("start_retry_max_interval_seconds", 1800),
        "global.start_retry_max_interval_seconds",
    )
    if start_retry_max_interval < start_retry_interval:
        raise ConfigError(
            "global.start_retry_max_interval_seconds must be greater than or "
            "equal to global.start_retry_interval_seconds"
        )
    _positive_int(
        global_cfg.get("recovery_timeout_seconds", 900),
        "global.recovery_timeout_seconds",
    )
    if "max_restart_attempts" in global_cfg:
        _positive_int(
            global_cfg["max_restart_attempts"],
            "global.max_restart_attempts",
        )
        log.warning(
            "global.max_restart_attempts is deprecated and ignored; "
            "the cloud monitor now grants exactly one recovery per incident"
        )
    _positive_int(
        global_cfg.get("max_concurrent_vms", 4),
        "global.max_concurrent_vms",
    )
    for key, default in (
        ("state_file", "/var/lib/imago-monitor/state.json"),
        ("log_file", "/var/log/imago-monitor/monitor.log"),
        ("command_store_dir", "/var/lib/imago-monitor/commands"),
    ):
        value = global_cfg.get(key, default)
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"global.{key} must be a non-empty string")
    if "control_file" in global_cfg:
        value = global_cfg["control_file"]
        if not isinstance(value, str) or not value.strip():
            raise ConfigError("global.control_file must be a non-empty string")
    if "notifications" in global_cfg:
        value = global_cfg["notifications"]
        if not isinstance(value, dict):
            raise ConfigError("global.notifications must be a mapping")
        if set(value) - {"email_endpoint", "sender", "recipients", "marker_dir", "credential"}:
            raise ConfigError("global.notifications contains unknown fields")
        for key in ("email_endpoint", "sender"):
            if not isinstance(value.get(key), str) or not value[key].strip():
                raise ConfigError(f"global.notifications.{key} must be a non-empty string")
        recipients = value.get("recipients")
        if not isinstance(recipients, list) or not recipients or any(
            not isinstance(item, str) or not item.strip() for item in recipients
        ):
            raise ConfigError("global.notifications.recipients must be a non-empty list of strings")
        for key in ("marker_dir", "credential"):
            if key in value and (not isinstance(value[key], str) or not value[key].strip()):
                raise ConfigError(f"global.notifications.{key} must be a non-empty string")
    log_level = global_cfg.get("log_level", "INFO")
    if not isinstance(log_level, str) or log_level.upper() not in {
        "CRITICAL",
        "ERROR",
        "WARNING",
        "INFO",
        "DEBUG",
    }:
        raise ConfigError(
            "global.log_level must be CRITICAL, ERROR, WARNING, INFO, or DEBUG"
        )
    service_name = global_cfg.get("service_name", "imago")
    if not isinstance(service_name, str) or not _SYSTEMD_UNIT_RE.fullmatch(service_name):
        raise ConfigError("global.service_name contains invalid systemd unit characters")

    _positive_int(
        global_cfg.get("command_ttl_seconds", 3600),
        "global.command_ttl_seconds",
    )
    _positive_int(
        global_cfg.get("command_retention_seconds", 604800),
        "global.command_retention_seconds",
    )
    guest_actions = config.get("guest_actions", {})
    if not isinstance(guest_actions, dict):
        raise ConfigError("guest_actions must be a mapping")
    for action_name, action_cfg in guest_actions.items():
        context = f"guest_actions.{action_name}"
        if not isinstance(action_name, str) or not _GUEST_ACTION_RE.fullmatch(
            action_name
        ):
            raise ConfigError(
                "Guest action names must contain lowercase letters, numbers, "
                "and hyphens"
            )
        if action_name in BUILTIN_GUEST_ACTIONS:
            raise ConfigError(
                f"{context} cannot override a built-in guest action"
            )
        if not isinstance(action_cfg, dict):
            raise ConfigError(f"{context} must be a mapping")
        unknown_fields = set(action_cfg) - {"script", "timeout_seconds"}
        if unknown_fields:
            raise ConfigError(
                f"{context} contains unknown fields: "
                + ", ".join(sorted(unknown_fields))
            )
        script = action_cfg.get("script")
        if (
            not isinstance(script, list)
            or not script
            or any(not isinstance(line, str) or not line.strip() for line in script)
        ):
            raise ConfigError(f"{context}.script must be a non-empty list of strings")
        if len(script) > 100 or sum(len(line) for line in script) > 16384:
            raise ConfigError(f"{context}.script is too large")
        timeout = _positive_int(
            action_cfg.get("timeout_seconds", 60),
            f"{context}.timeout_seconds",
        )
        if timeout > 600:
            raise ConfigError(f"{context}.timeout_seconds must not exceed 600")

    credentials = config.get("credentials")
    if not isinstance(credentials, dict) or not credentials:
        raise ConfigError("credentials must be a non-empty mapping")
    notifications = global_cfg.get("notifications", {})
    if notifications.get("credential") and notifications["credential"] not in credentials:
        raise ConfigError("global.notifications.credential references unknown credential")

    required_by_auth_type = {
        "client_secret": ("tenant_id", "client_id", "client_secret"),
        "certificate": ("tenant_id", "client_id", "certificate_path"),
        "device_code": ("tenant_id",),
        "azure_cli": (),
        "managed_identity": (),
    }
    for name, credential_cfg in credentials.items():
        context = f"credentials.{name}"
        if not isinstance(name, str) or not name.strip():
            raise ConfigError("Credential names must be non-empty strings")
        if not isinstance(credential_cfg, dict):
            raise ConfigError(f"{context} must be a mapping")
        auth_type = credential_cfg.get(
            "auth_type",
            "client_secret" if "client_secret" in credential_cfg else "device_code",
        )
        if (
            not isinstance(auth_type, str)
            or auth_type not in required_by_auth_type
        ):
            raise ConfigError(
                f"{context}.auth_type must be one of "
                f"{', '.join(sorted(required_by_auth_type))}"
            )
        for key in required_by_auth_type[auth_type]:
            _required_string(credential_cfg, key, context)
        if auth_type == "azure_cli" and credential_cfg.get("tenant_id") is not None:
            _required_string(credential_cfg, "tenant_id", context)
        if (
            auth_type == "device_code"
            and credential_cfg.get("client_id") is not None
        ):
            _required_string(credential_cfg, "client_id", context)
        if (
            auth_type == "certificate"
            and credential_cfg.get("certificate_password") is not None
        ):
            _required_string(credential_cfg, "certificate_password", context)
        if (
            auth_type == "managed_identity"
            and credential_cfg.get("client_id") is not None
        ):
            _required_string(credential_cfg, "client_id", context)

    vms = config.get("vms")
    if not isinstance(vms, list) or not vms:
        raise ConfigError("vms must be a non-empty list")

    vm_names = set()
    vm_targets: Dict[str, str] = {}
    for index, vm_cfg in enumerate(vms):
        context = f"vms[{index}]"
        if not isinstance(vm_cfg, dict):
            raise ConfigError(f"{context} must be a mapping")
        name = _required_string(vm_cfg, "name", context)
        normalized_name = name.casefold()
        if normalized_name in vm_names:
            raise ConfigError(f"Duplicate VM name {name!r}")
        vm_names.add(normalized_name)
        credential_name = _required_string(vm_cfg, "credential", context)
        if credential_name not in credentials:
            raise ConfigError(
                f"{context}.credential references unknown credential "
                f"{credential_name!r}"
            )
        for key in ("subscription_id", "resource_group", "vm_name"):
            _required_string(vm_cfg, key, context)
        target = azure_vm_resource_id(vm_cfg)
        if target in vm_targets:
            raise ConfigError(
                f"{context} targets the same Azure VM as "
                f"{vm_targets[target]!r}"
            )
        vm_targets[target] = name

        observe_only = vm_cfg.get("observe_only", False)
        if not isinstance(observe_only, bool):
            raise ConfigError(f"{context}.observe_only must be true or false")

        monitor_service = vm_cfg.get("monitor_service", True)
        if not isinstance(monitor_service, bool):
            raise ConfigError(f"{context}.monitor_service must be true or false")

        services = vm_cfg.get("services")
        if services is not None:
            if "service_name" in vm_cfg or "work_check" in vm_cfg:
                raise ConfigError(
                    f"{context}.services cannot be combined with service_name "
                    "or VM-level work_check"
                )
            if not isinstance(services, list) or not services:
                raise ConfigError(f"{context}.services must be a non-empty list")
            service_names = set()
            for service_index, service_cfg in enumerate(services):
                service_context = f"{context}.services[{service_index}]"
                if not isinstance(service_cfg, dict):
                    raise ConfigError(f"{service_context} must be a mapping")
                unknown_fields = set(service_cfg) - {"name", "work_check"}
                if unknown_fields:
                    raise ConfigError(
                        f"{service_context} contains unknown fields: "
                        + ", ".join(sorted(unknown_fields))
                    )
                service_name_entry = _required_string(
                    service_cfg, "name", service_context
                )
                if not _SYSTEMD_UNIT_RE.fullmatch(service_name_entry):
                    raise ConfigError(f"{service_context}.name is invalid")
                if service_name_entry in service_names:
                    raise ConfigError(
                        f"{context}.services contains duplicate service "
                        f"{service_name_entry!r}"
                    )
                service_names.add(service_name_entry)
                _validate_hook(
                    service_cfg.get("work_check"),
                    f"{service_context}.work_check",
                    {"command", "log_activity", "systemd_only"},
                    "systemd_only",
                )

        allowed_actions = vm_cfg.get("allowed_guest_actions", [])
        if (
            not isinstance(allowed_actions, list)
            or any(not isinstance(action, str) for action in allowed_actions)
        ):
            raise ConfigError(
                f"{context}.allowed_guest_actions must be a list of action names"
            )
        if len(allowed_actions) != len(set(allowed_actions)):
            raise ConfigError(
                f"{context}.allowed_guest_actions must not contain duplicates"
            )
        unknown_actions = set(allowed_actions) - (
            set(guest_actions) | BUILTIN_GUEST_ACTIONS
        )
        if unknown_actions:
            raise ConfigError(
                f"{context}.allowed_guest_actions references unknown actions: "
                + ", ".join(sorted(unknown_actions))
            )

        recovery_reset_token = vm_cfg.get("recovery_reset_token")
        if recovery_reset_token is not None and (
            not isinstance(recovery_reset_token, str)
            or not recovery_reset_token.strip()
        ):
            raise ConfigError(
                f"{context}.recovery_reset_token must be a non-empty string"
            )

        if services is None:
            vm_service_name = vm_cfg.get("service_name", service_name)
            if (
                not isinstance(vm_service_name, str)
                or not _SYSTEMD_UNIT_RE.fullmatch(vm_service_name)
            ):
                raise ConfigError(f"{context}.service_name is invalid")

        _validate_hook(
            vm_cfg.get("job_check"),
            f"{context}.job_check",
            {"always", "file", "http"},
            "always",
        )
        if services is None:
            _validate_hook(
                vm_cfg.get("work_check"),
                f"{context}.work_check",
                {"command", "log_activity", "systemd_only"},
                "systemd_only",
            )

    return config


def load_config(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            config = yaml.safe_load(fh)
    except OSError as exc:
        raise ConfigError(f"Cannot read configuration {path!r}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in configuration {path!r}: {exc}") from exc
    return validate_config(config)


def check_service_state(vm_ctrl: VmController, service_name: str) -> str:
    """Returns systemd sub-state: 'active', 'failed', 'inactive', 'unknown'."""
    ok, output = vm_ctrl.run_command(
        [f"systemctl is-active {service_name} || true"]
    )
    if not ok:
        return "unknown"
    known_states = {
        "active",
        "activating",
        "deactivating",
        "failed",
        "inactive",
        "maintenance",
        "reloading",
    }
    for line in (output or "").splitlines():
        state = line.strip()
        if state in known_states:
            return state
    return "unknown"


def restart_service(vm_ctrl: VmController, service_name: str) -> bool:
    ok, output = vm_ctrl.run_command(
        [
            f"systemctl reset-failed {service_name} && "
            f"systemctl --no-block restart {service_name} && "
            f"echo {_RESTART_ACCEPTED_MARKER}"
        ]
    )
    log.debug("restart output: %s", output)
    return ok and _RESTART_ACCEPTED_MARKER in {
        line.strip() for line in (output or "").splitlines()
    }


def _start_retry_delay_seconds(
    vm_state: Dict[str, Any], global_cfg: Dict[str, Any]
) -> int:
    initial_interval = int(
        global_cfg.get("start_retry_interval_seconds", 900)
    )
    max_interval = int(
        global_cfg.get("start_retry_max_interval_seconds", 1800)
    )
    attempts = max(1, int(vm_state.get("start_retry_attempts", 1)))
    multiplier = 1 << min(attempts - 1, 30)
    return min(max_interval, initial_interval * multiplier)


def _start_retry_due(
    vm_state: Dict[str, Any], global_cfg: Dict[str, Any], now: float
) -> bool:
    last_attempt = vm_state.get("start_retry_last_attempt_at")
    if not isinstance(last_attempt, (int, float)):
        return True
    retry_interval = _start_retry_delay_seconds(vm_state, global_cfg)
    # Avoid missing the intended boundary by sub-second poll drift.
    return max(0.0, now - float(last_attempt)) + 1 >= retry_interval


def _attempt_vm_start(
    name: str,
    vm_ctrl: VmController,
    state: StateStore,
    vm_state: Dict[str, Any],
    now: float,
) -> None:
    """Persist a start intent, then retain it only for retryable outcomes."""
    attempts = int(vm_state.get("start_retry_attempts", 0)) + 1
    intent = {
        "start_retry_pending": True,
        "start_retry_attempts": attempts,
        "start_retry_last_attempt_at": now,
        "start_retry_error_code": None,
        "start_retry_error_message": None,
    }
    # Starting a VM is idempotent. Persisting intent before the external call
    # lets a later invocation safely recover from a process exit or timeout.
    state.update_vm_state(name, **intent)
    vm_state.update(intent)

    outcome = vm_ctrl.start()
    if outcome:
        updates = {
            **cleared_start_retry_state(),
            "last_power_state": "PowerState/running",
            "stopped_by_monitor": False,
            "restart_attempts": 0,
        }
        state.update_vm_state(name, **updates)
        vm_state.update(updates)
        return

    retryable = isinstance(outcome, StartResult) and outcome.retryable
    error_code = outcome.error_code if isinstance(outcome, StartResult) else None
    error_message = outcome.error_message if isinstance(outcome, StartResult) else ""
    failure_updates = {
        "start_retry_pending": retryable,
        "start_retry_error_code": error_code,
        "start_retry_error_message": error_message[:2000] or None,
    }
    state.update_vm_state(name, **failure_updates)
    vm_state.update(failure_updates)
    if retryable:
        log.warning(
            "[%s] VM start attempt %d failed with retryable error %s; "
            "a later poll will retry even if Azure reports unknown power state",
            name,
            attempts,
            error_code,
        )
    else:
        log.error(
            "[%s] VM start failed with a non-retryable or unclassified error; "
            "unknown power state will remain fail-closed",
            name,
        )


def _retry_pending_vm_start(
    name: str,
    vm_cfg: Dict[str, Any],
    global_cfg: Dict[str, Any],
    vm_ctrl: VmController,
    state: StateStore,
    vm_state: Dict[str, Any],
    now: float,
) -> bool:
    """Handle a durable start intent when Azure power state is indeterminate."""
    if not vm_state.get("start_retry_pending"):
        return False
    if vm_state.get("recovery_lockout") or vm_state.get("permanently_disabled"):
        log.warning(
            "[%s] Clearing stale VM start retry because containment blocks auto-start",
            name,
        )
        updates = cleared_start_retry_state()
        state.update_vm_state(name, **updates)
        vm_state.update(updates)
        return True
    if not _start_retry_due(vm_state, global_cfg, now):
        log.info("[%s] VM start retry is pending but not due yet", name)
        return True
    if not _has_pending_job_while_stopped(
        vm_ctrl,
        vm_cfg.get("job_check"),
    ):
        log.info("[%s] Pending work cleared; cancelling VM start retry", name)
        updates = cleared_start_retry_state()
        state.update_vm_state(name, **updates)
        vm_state.update(updates)
        return True

    log.warning(
        "[%s] Retrying previously confirmed retryable VM start failure "
        "(attempt=%d, code=%s)",
        name,
        int(vm_state.get("start_retry_attempts", 0)) + 1,
        vm_state.get("start_retry_error_code"),
    )
    _attempt_vm_start(name, vm_ctrl, state, vm_state, now)
    return True


def _synchronize_recovery_state(
    name: str,
    vm_cfg: Dict[str, Any],
    vm_state: Dict[str, Any],
    state: StateStore,
    now: float,
    services: list[Dict[str, Any]],
) -> Dict[str, Any]:
    """Apply an operator reset token or migrate a legacy restart counter."""
    updates: Dict[str, Any] = {}
    reset_token = vm_cfg.get("recovery_reset_token")
    if reset_token is not None:
        token_hash = hashlib.sha256(reset_token.encode("utf-8")).hexdigest()
        if token_hash != vm_state.get("recovery_reset_token_hash"):
            updates.update(cleared_recovery_state())
            if vm_cfg.get("services") is not None:
                updates["service_states"] = {}
            updates["recovery_reset_token_hash"] = token_hash
            log.warning(
                "[%s] Applied changed recovery_reset_token; service recovery "
                "incident and lockout cleared",
                name,
            )

    legacy_attempts = vm_state.get("restart_attempts", 0)
    configured_names = [service["name"] for service in services]
    if (
        not updates
        and vm_cfg.get("services") is not None
        and not vm_state.get("service_states")
        and (
            legacy_attempts
            or vm_state.get("cloud_recovery_issued")
            or vm_state.get("recovery_started_at") is not None
            or vm_state.get("recovery_lockout")
        )
    ):
        legacy_service = vm_state.get("recovery_service_name")
        if legacy_service in configured_names:
            updates.update(
                restart_attempts=0,
                cloud_recovery_issued=False,
                recovery_started_at=None,
                recovery_service_name=None,
                service_states={
                    legacy_service: {
                        **_SERVICE_RECOVERY_DEFAULT,
                        "cloud_recovery_issued": bool(
                            vm_state.get("cloud_recovery_issued")
                            or legacy_attempts
                        ),
                        "recovery_started_at": vm_state.get(
                            "recovery_started_at"
                        )
                        or (now if legacy_attempts else None),
                        "recovery_lockout": bool(
                            vm_state.get("recovery_lockout")
                        ),
                        "recovery_lockout_reason": vm_state.get(
                            "recovery_lockout_reason"
                        ),
                    }
                },
            )
            log.warning(
                "[%s] Migrated legacy service recovery state to %s",
                name,
                legacy_service,
            )
        else:
            updates.update(
                restart_attempts=0,
                cloud_recovery_issued=False,
                recovery_started_at=None,
                recovery_service_name=None,
                recovery_lockout=True,
                recovery_lockout_reason=(
                    "Legacy recovery incident cannot be assigned safely after "
                    "multi-service configuration change"
                ),
                service_states={},
            )
            log.error(
                "[%s] Legacy recovery incident has no matching service identity; "
                "VM is locked out until operator reset",
                name,
            )
    elif (
        not updates
        and vm_cfg.get("services") is None
        and vm_state.get("service_states")
    ):
        legacy_service = configured_names[0]
        service_states = vm_state["service_states"]
        matching = service_states.get(legacy_service)
        other_active = any(
            service_name != legacy_service
            and (
                service_state.get("cloud_recovery_issued")
                or service_state.get("recovery_started_at") is not None
                or service_state.get("recovery_lockout")
            )
            for service_name, service_state in service_states.items()
        )
        aggregate_mismatch = bool(vm_state.get("recovery_lockout")) and not (
            isinstance(matching, dict) and matching.get("recovery_lockout")
        )
        if (
            isinstance(matching, dict)
            and not other_active
            and not aggregate_mismatch
        ):
            updates.update(
                **{
                    key: matching.get(key, default)
                    for key, default in _SERVICE_RECOVERY_DEFAULT.items()
                },
                recovery_service_name=legacy_service,
                service_states={},
            )
            log.warning(
                "[%s] Migrated recovery state for %s to legacy configuration",
                name,
                legacy_service,
            )
        else:
            updates.update(
                **cleared_recovery_state(),
                recovery_lockout=True,
                recovery_lockout_reason=(
                    "Per-service recovery incidents cannot be assigned safely "
                    "after legacy service configuration change"
                ),
                service_states={},
            )
            log.error(
                "[%s] Per-service recovery state is ambiguous after legacy "
                "configuration change; VM is locked out until operator reset",
                name,
            )
    elif not updates and legacy_attempts and not vm_state.get("recovery_lockout"):
        updates.update(
            restart_attempts=0,
            cloud_recovery_issued=True,
            recovery_started_at=now,
        )
        log.warning(
            "[%s] Migrated legacy restart_attempts=%s to an in-progress "
            "one-recovery incident",
            name,
            legacy_attempts,
        )

    if updates:
        state.update_vm_state(name, **updates)
        vm_state.update(updates)
    return vm_state


def _discard_disabled_service_recoveries(
    name: str,
    state: StateStore,
    vm_state: Dict[str, Any],
    overrides: Dict[str, bool],
) -> Dict[str, Any]:
    """Clear incidents belonging to explicitly unmonitored services only."""
    disabled = {service for service, enabled in overrides.items() if not enabled}
    if not disabled:
        return vm_state
    updates: Dict[str, Any] = {}
    service_states = vm_state.get("service_states", {})
    removed = {
        service: incident
        for service, incident in service_states.items()
        if service.removesuffix(".service") in disabled
    }
    remaining = {
        service: incident
        for service, incident in service_states.items()
        if service not in removed
    }
    if removed:
        updates["service_states"] = remaining
        removed_reasons = {
            incident.get("recovery_lockout_reason")
            for incident in removed.values()
            if incident.get("recovery_lockout")
        }
        if (
            vm_state.get("recovery_lockout_reason") in removed_reasons
            and not any(
                incident.get("recovery_lockout") for incident in remaining.values()
            )
        ):
            updates.update(recovery_lockout=False, recovery_lockout_reason=None)
    legacy_service = vm_state.get("recovery_service_name")
    if (
        isinstance(legacy_service, str)
        and legacy_service.removesuffix(".service") in disabled
    ):
        updates.update(cleared_recovery_state())
        remaining_lockouts = [
            incident
            for incident in remaining.values()
            if incident.get("recovery_lockout")
        ]
        if remaining_lockouts:
            updates.update(
                recovery_lockout=True,
                recovery_lockout_reason=remaining_lockouts[0].get("recovery_lockout_reason"),
            )
    if any(
        vm_state.get("disabled_reason")
        in {
            f"{service} active but not performing work",
            f"{service}.service active but not performing work",
        }
        for service in disabled
    ):
        updates.update(permanently_disabled=False, disabled_reason=None)
    if updates:
        state.update_vm_state(name, **updates)
        vm_state.update(updates)
    return vm_state


def _service_recovery_state(
    vm_state: Dict[str, Any],
    service_name: str,
    multi_service: bool,
) -> Dict[str, Any]:
    if not multi_service:
        return {
            key: vm_state.get(key, default)
            for key, default in _SERVICE_RECOVERY_DEFAULT.items()
        }
    service_states = vm_state.get("service_states", {})
    if not isinstance(service_states, dict):
        raise StateStoreError("VM service_states must be a mapping")
    stored = service_states.get(service_name, {})
    if not isinstance(stored, dict):
        raise StateStoreError(
            f"Service state for {service_name!r} must be a mapping"
        )
    return {
        key: stored.get(key, default)
        for key, default in _SERVICE_RECOVERY_DEFAULT.items()
    }


def _update_service_recovery_state(
    state: StateStore,
    vm_name: str,
    vm_state: Dict[str, Any],
    service_name: str,
    multi_service: bool,
    **updates: Any,
) -> None:
    if not multi_service:
        if updates.get("cloud_recovery_issued"):
            updates["recovery_service_name"] = service_name
        state.update_vm_state(vm_name, **updates)
        vm_state.update(updates)
        return
    service_states = dict(vm_state.get("service_states", {}))
    service_state = {
        **_SERVICE_RECOVERY_DEFAULT,
        **service_states.get(service_name, {}),
        **updates,
    }
    service_states[service_name] = service_state
    state.update_vm_state(vm_name, service_states=service_states)
    vm_state["service_states"] = service_states


def _reserve_service_recovery(
    state: StateStore,
    vm_name: str,
    vm_state: Dict[str, Any],
    service_name: str,
    multi_service: bool,
    now: float,
) -> bool:
    """Atomically consume one service recovery grant."""

    def reserve(current: Dict[str, Any]) -> bool:
        recovery = _service_recovery_state(
            current, service_name, multi_service
        )
        if current.get("recovery_lockout") or recovery.get(
            "recovery_lockout"
        ) or recovery.get("cloud_recovery_issued"):
            return False
        if multi_service:
            service_states = dict(current.get("service_states", {}))
            service_states[service_name] = {
                **_SERVICE_RECOVERY_DEFAULT,
                **service_states.get(service_name, {}),
                "restart_attempts": 0,
                "cloud_recovery_issued": True,
                "recovery_started_at": now,
            }
            current["service_states"] = service_states
        else:
            current.update(
                restart_attempts=0,
                cloud_recovery_issued=True,
                recovery_started_at=now,
                recovery_service_name=service_name,
            )
        return True

    if not state.mutate_vm_state(vm_name, reserve):
        return False
    vm_state.clear()
    vm_state.update(state.get_vm_state(vm_name))
    return True


def _deallocate_locked_vm(
    name: str,
    vm_ctrl: VmController,
    state: StateStore,
) -> None:
    """Retry deallocation while preserving the already-durable lockout."""
    if vm_ctrl.stop(deallocate=True):
        state.update_vm_state(
            name,
            **cleared_start_retry_state(),
            stopped_by_monitor=True,
            last_power_state="PowerState/deallocated",
        )
    else:
        log.critical(
            "[%s] Recovery lockout is durable, but VM deallocation failed; "
            "it will be retried next poll",
            name,
        )


def _has_pending_job_while_stopped(
    vm_ctrl: VmController,
    job_check: Dict[str, Any] | None,
) -> bool:
    if (job_check or {}).get("type", "always") == "command":
        log.error(
            "job_check type=command cannot run while the VM is stopped; "
            "leaving the VM stopped"
        )
        return False
    return has_pending_job(vm_ctrl, job_check)


def _lock_recovery_and_deallocate(
    name: str,
    reason: str,
    vm_ctrl: VmController,
    state: StateStore,
) -> None:
    """Persist lockout before taking the destructive VM power action."""
    state.update_vm_state(
        name,
        recovery_lockout=True,
        recovery_lockout_reason=reason,
    )
    log.error("[%s] Recovery locked out: %s", name, reason)
    _deallocate_locked_vm(name, vm_ctrl, state)


def _normalized_control(
    name: str,
    control: Dict[str, Any] | None,
) -> Dict[str, Any]:
    """Normalize already-validated durable control and fail closed if invalid."""
    if control is None:
        return {
            "mode": "managed",
            "desired_power": None,
            "generation": 0,
        }
    if not isinstance(control, dict):
        raise StateStoreError(f"VM {name!r} has invalid durable control")
    mode = control.get("mode")
    desired_power = control.get("desired_power")
    generation = control.get("generation")
    if mode not in _CONTROL_MODES:
        raise StateStoreError(
            f"VM {name!r} has invalid durable control mode {mode!r}"
        )
    if desired_power not in {None, "deallocated"}:
        raise StateStoreError(
            f"VM {name!r} has invalid desired power {desired_power!r}"
        )
    if desired_power is not None and mode != "suspended":
        raise StateStoreError(
            f"VM {name!r} has desired power outside suspended mode"
        )
    if (
        isinstance(generation, bool)
        or not isinstance(generation, int)
        or generation < 0
    ):
        raise StateStoreError(
            f"VM {name!r} has invalid control generation {generation!r}"
        )
    return {
        **control,
        "mode": mode,
        "desired_power": desired_power,
        "generation": generation,
    }


def _control_applied_updates(
    control: Dict[str, Any],
    now: float,
) -> Dict[str, Any]:
    return {
        "control_generation_applied": control["generation"],
        "control_mode_applied": control["mode"],
        "control_applied_at": now,
    }


def _lock_service_recovery_and_deallocate(
    vm_name: str,
    service_name: str,
    reason: str,
    vm_ctrl: VmController,
    state: StateStore,
    vm_state: Dict[str, Any],
    multi_service: bool,
) -> None:
    if multi_service:
        service_states = dict(vm_state.get("service_states", {}))
        service_states[service_name] = {
            **_SERVICE_RECOVERY_DEFAULT,
            **service_states.get(service_name, {}),
            "recovery_lockout": True,
            "recovery_lockout_reason": reason,
        }
        state.update_vm_state(
            vm_name,
            service_states=service_states,
            recovery_lockout=True,
            recovery_lockout_reason=reason,
        )
        vm_state["service_states"] = service_states
        vm_state["recovery_lockout"] = True
        vm_state["recovery_lockout_reason"] = reason
        log.error("[%s] Recovery locked out: %s", vm_name, reason)
        _deallocate_locked_vm(vm_name, vm_ctrl, state)
        return
    _update_service_recovery_state(
        state,
        vm_name,
        vm_state,
        service_name,
        multi_service,
        recovery_lockout=True,
        recovery_lockout_reason=reason,
    )
    _lock_recovery_and_deallocate(vm_name, reason, vm_ctrl, state)


def _process_monitored_service(
    vm_name: str,
    service_cfg: Dict[str, Any],
    vm_ctrl: VmController,
    state: StateStore,
    vm_state: Dict[str, Any],
    *,
    multi_service: bool,
    observe_only: bool,
    control_mode: str,
    recovery_timeout: int,
    now: float,
) -> bool:
    """Process one service; return true when no more VM actions are safe this cycle."""
    service_name = service_cfg["name"]
    recovery = _service_recovery_state(
        vm_state, service_name, multi_service
    )
    if recovery["recovery_lockout"]:
        reason = recovery.get("recovery_lockout_reason") or (
            f"{service_name} has a durable recovery lockout"
        )
        if observe_only:
            log.warning(
                "[%s] %s is recovery-locked, but observation-only mode "
                "suppresses deallocation",
                vm_name,
                service_name,
            )
            return False
        _lock_recovery_and_deallocate(vm_name, reason, vm_ctrl, state)
        return True

    service_state = check_service_state(vm_ctrl, service_name)
    log.info("[%s] %s systemd state=%s", vm_name, service_name, service_state)

    if service_state in {"failed", "inactive"}:
        state_label = "failed" if service_state == "failed" else "inactive"
        if observe_only:
            log.warning(
                "[%s] %s is %s, but observation-only mode suppresses "
                "service restart and VM power actions",
                vm_name,
                service_name,
                state_label,
            )
            return False
        if recovery["cloud_recovery_issued"]:
            _lock_service_recovery_and_deallocate(
                vm_name,
                service_name,
                f"{service_name} returned to {state_label} after its one cloud recovery",
                vm_ctrl,
                state,
                vm_state,
                multi_service,
            )
            return True

        log.warning(
            "[%s] %s is in %s state; immediately clearing systemd's "
            "failure limiter and queuing its one cloud recovery",
            vm_name,
            service_name,
            state_label,
        )
        if not _reserve_service_recovery(
            state,
            vm_name,
            vm_state,
            service_name,
            multi_service,
            now,
        ):
            log.warning(
                "[%s] Recovery for %s was reserved concurrently; "
                "not issuing a duplicate restart",
                vm_name,
                service_name,
            )
            return True
        if not restart_service(vm_ctrl, service_name):
            log.error(
                "[%s] Could not confirm restart for %s; the durable one-recovery "
                "grant remains consumed to prevent a duplicate command",
                vm_name,
                service_name,
            )
            return True
        log.info(
            "[%s] Cloud recovery accepted for %s; state will be verified later",
            vm_name,
            service_name,
        )
        return True

    if service_state == "active":
        if (
            recovery["cloud_recovery_issued"]
            or recovery.get("recovery_started_at") is not None
            or recovery.get("restart_attempts", 0)
        ):
            if control_mode == "observe":
                log.info(
                    "[%s] %s is active in operator observe mode; "
                    "recovery incident is preserved",
                    vm_name,
                    service_name,
                )
            else:
                _update_service_recovery_state(
                    state,
                    vm_name,
                    vm_state,
                    service_name,
                    multi_service,
                    **cleared_recovery_state(),
                )
                log.info(
                    "[%s] %s recovered; cloud incident cleared",
                    vm_name,
                    service_name,
                )

        working = is_imago_working(
            vm_ctrl,
            service_cfg.get("work_check"),
            service_name,
            service_state,
        )
        if working is None:
            log.warning(
                "[%s] Could not determine whether %s is doing work; "
                "leaving VM unchanged",
                vm_name,
                service_name,
            )
        elif not working:
            if observe_only:
                log.warning(
                    "[%s] %s is active but not doing real work; "
                    "observation-only mode suppresses VM power actions",
                    vm_name,
                    service_name,
                )
            else:
                log.error(
                    "[%s] %s is active but not doing real work; stopping VM and "
                    "permanently disabling auto-start",
                    vm_name,
                    service_name,
                )
                disabled_reason = (
                    f"{service_name} active but not performing work"
                )
                state.update_vm_state(
                    vm_name,
                    **cleared_start_retry_state(),
                    permanently_disabled=True,
                    disabled_reason=disabled_reason,
                )
                vm_state.update(
                    {
                        **cleared_start_retry_state(),
                        "permanently_disabled": True,
                        "disabled_reason": disabled_reason,
                    }
                )
                if vm_ctrl.stop(deallocate=True):
                    state.update_vm_state(
                        vm_name,
                        stopped_by_monitor=True,
                        last_power_state="PowerState/deallocated",
                    )
                return True
        else:
            log.info("[%s] %s is healthy and working", vm_name, service_name)
        return False

    if service_state == _UNKNOWN_SERVICE_STATE:
        log.warning(
            "[%s] %s state is unknown; preserving recovery state and taking "
            "no destructive action",
            vm_name,
            service_name,
        )
        return False

    if recovery["cloud_recovery_issued"]:
        started_at = recovery.get("recovery_started_at")
        if not isinstance(started_at, (int, float)):
            _update_service_recovery_state(
                state,
                vm_name,
                vm_state,
                service_name,
                multi_service,
                recovery_started_at=now,
            )
            log.warning(
                "[%s] %s recovery start time was missing; timeout starts now",
                vm_name,
                service_name,
            )
            return False
        elapsed = max(0.0, now - float(started_at))
        if elapsed >= recovery_timeout:
            if observe_only:
                log.warning(
                    "[%s] %s recovery exceeded %d seconds in state %s, but "
                    "observation-only mode suppresses lockout and deallocation",
                    vm_name,
                    service_name,
                    recovery_timeout,
                    service_state,
                )
            else:
                _lock_service_recovery_and_deallocate(
                    vm_name,
                    service_name,
                    f"{service_name} remained {service_state} for "
                    f"{int(elapsed)} seconds after cloud recovery",
                    vm_ctrl,
                    state,
                    vm_state,
                    multi_service,
                )
                return True
            return False
        log.info(
            "[%s] %s recovery pending in state %s for %d/%d seconds",
            vm_name,
            service_name,
            service_state,
            int(elapsed),
            recovery_timeout,
        )
        return False

    log.info(
        "[%s] %s in state %s; no action this cycle",
        vm_name,
        service_name,
        service_state,
    )
    return False


def process_vm(
    vm_cfg: Dict[str, Any],
    global_cfg: Dict[str, Any],
    cred_cache: TenantCredentialCache,
    credentials_cfg: Dict[str, Any],
    state: StateStore,
    control: Dict[str, Any] | None = None,
) -> None:
    name = vm_cfg["name"]
    vm_state = state.bind_vm_key(name, vm_state_key(vm_cfg))
    control = _normalized_control(name, control)
    control_mode = control["mode"]
    control_generation = control["generation"]
    now = time.time()

    if control_mode == "suspended":
        if vm_state.get("start_retry_pending"):
            updates = cleared_start_retry_state()
            state.update_vm_state(name, **updates)
            vm_state.update(updates)

        already_applied = (
            vm_state.get("control_generation_applied") == control_generation
            and vm_state.get("control_mode_applied") == "suspended"
        )
        if already_applied:
            log.info(
                "[%s] Monitoring is suspended by operator control generation %d",
                name,
                control_generation,
            )
            return

        if control.get("desired_power") is None:
            updates = _control_applied_updates(control, now)
            state.update_vm_state(name, **updates)
            log.warning(
                "[%s] Monitoring suspended without a VM power action "
                "(reason=%s)",
                name,
                control.get("reason"),
            )
            return

        cred_name = vm_cfg["credential"]
        cred_cfg = credentials_cfg.get(cred_name)
        if cred_cfg is None:
            log.error(
                "VM %s references unknown credential %r; suspension remains pending",
                name,
                cred_name,
            )
            return
        client = cred_cache.compute_client(
            cred_name,
            cred_cfg,
            vm_cfg["subscription_id"],
        )
        vm_ctrl = VmController(client, vm_cfg["resource_group"], vm_cfg["vm_name"])
        power_state = vm_ctrl.get_power_state()
        if power_state is None:
            log.warning(
                "[%s] Cannot confirm power state for suspended deallocation; "
                "will retry",
                name,
            )
            return
        if power_state.is_transitioning:
            log.info(
                "[%s] Suspended deallocation waits for transition %s",
                name,
                power_state.code,
            )
            return

        applied_updates = _control_applied_updates(control, now)
        if power_state.code == "PowerState/deallocated":
            state.update_vm_state(
                name,
                **applied_updates,
                last_power_state=power_state.code,
            )
            log.warning(
                "[%s] Monitoring suspended; VM is already deallocated "
                "(reason=%s)",
                name,
                control.get("reason"),
            )
            return
        if not (
            power_state.is_running or power_state.code == "PowerState/stopped"
        ):
            log.warning(
                "[%s] Suspended deallocation cannot act on power state %s; "
                "will retry",
                name,
                power_state.code,
            )
            return

        log.warning(
            "[%s] Persisted suspension requests VM deallocation (reason=%s)",
            name,
            control.get("reason"),
        )
        if vm_ctrl.stop(deallocate=True):
            state.update_vm_state(
                name,
                **applied_updates,
                stopped_by_monitor=True,
                last_power_state="PowerState/deallocated",
            )
        else:
            log.error(
                "[%s] Suspended VM deallocation failed; it will be retried",
                name,
            )
        return

    if (
        vm_state.get("control_generation_applied") != control_generation
        or vm_state.get("control_mode_applied") != control_mode
    ):
        updates = _control_applied_updates(control, now)
        if control_mode == "observe" and vm_state.get("start_retry_pending"):
            updates.update(cleared_start_retry_state())
        state.update_vm_state(name, **updates)
        vm_state.update(updates)

    cred_name = vm_cfg["credential"]
    cred_cfg = credentials_cfg.get(cred_name)
    if cred_cfg is None:
        log.error("VM %s references unknown credential %r; skipping", name, cred_name)
        return

    client = cred_cache.compute_client(cred_name, cred_cfg, vm_cfg["subscription_id"])
    vm_ctrl = VmController(client, vm_cfg["resource_group"], vm_cfg["vm_name"])

    overrides = control.get("service_overrides", {})
    services = monitored_services(
        vm_cfg, global_cfg, overrides, control.get("service_set_managed", False)
    )
    multi_service = vm_cfg.get("services") is not None or len(services) > 1
    recovery_timeout = int(global_cfg.get("recovery_timeout_seconds", 900))
    observe_only = vm_cfg.get("observe_only", False) or control_mode == "observe"
    monitor_service = bool(services)
    if control_mode == "managed":
        recovery_overrides = dict(overrides)
        if control.get("service_set_managed", False):
            known_services = [
                service["name"] for service in configured_services(vm_cfg, global_cfg)
            ]
            known_services.extend(vm_state.get("service_states", {}))
            if vm_state.get("recovery_service_name"):
                known_services.append(vm_state["recovery_service_name"])
            reason = vm_state.get("disabled_reason") or ""
            suffix = " active but not performing work"
            if reason.endswith(suffix):
                known_services.append(reason[:-len(suffix)])
            for service in known_services:
                recovery_overrides.setdefault(canonical_service_name(service), False)
        vm_state = _discard_disabled_service_recoveries(
            name, state, vm_state, recovery_overrides
        )
        if monitor_service:
            recovery_cfg = (
                {**vm_cfg, "services": services}
                if multi_service and vm_cfg.get("services") is None
                else vm_cfg
            )
            vm_state = _synchronize_recovery_state(
                name, recovery_cfg, vm_state, state, now, services
            )
    if control_mode == "managed" and not monitor_service and not overrides and (
        vm_state["recovery_lockout"]
        or vm_state["permanently_disabled"]
        or vm_state["cloud_recovery_issued"]
        or vm_state["recovery_started_at"] is not None
        or vm_state.get("service_states")
    ):
        updates = {
            **cleared_all_recovery_state(),
            "permanently_disabled": False,
            "disabled_reason": None,
        }
        state.update_vm_state(name, **updates)
        vm_state.update(updates)

    power_state = vm_ctrl.get_power_state()
    if power_state is None:
        if control_mode == "observe":
            log.warning(
                "[%s] Could not determine power state in operator observe mode; "
                "skipping",
                name,
            )
            return
        if _retry_pending_vm_start(
            name, vm_cfg, global_cfg, vm_ctrl, state, vm_state, now
        ):
            return
        state.update_vm_state(name, last_power_state="PowerState/unknown")
        log.warning(
            "[%s] Could not determine power state without a durable start "
            "intent; leaving VM unchanged",
            name,
        )
        return

    log.info("[%s] power_state=%s", name, power_state.code)

    if power_state.is_transitioning:
        log.info("[%s] VM is transitioning (%s); skipping this cycle", name, power_state.code)
        return

    if power_state.is_stopped_or_deallocated:
        if control_mode == "observe":
            log.info(
                "[%s] VM is stopped in operator observe mode; auto-start is suppressed",
                name,
            )
            state.update_vm_state(
                name,
                **cleared_start_retry_state(),
                last_power_state=power_state.code,
            )
            return

        if vm_state["recovery_lockout"]:
            log.error(
                "[%s] VM stopped with recovery lockout (reason=%s); "
                "auto-start is blocked until an operator reset",
                name,
                vm_state.get("recovery_lockout_reason"),
            )
            state.update_vm_state(
                name,
                **cleared_start_retry_state(),
                last_power_state=power_state.code,
            )
            return

        if vm_state["permanently_disabled"]:
            log.info(
                "[%s] VM stopped and permanently disabled (reason=%s); leaving stopped",
                name,
                vm_state.get("disabled_reason"),
            )
            state.update_vm_state(
                name,
                **cleared_start_retry_state(),
                last_power_state=power_state.code,
            )
            return

        was_stopped_by_monitor = vm_state.get("stopped_by_monitor", False)
        was_already_stopped = vm_state.get("last_power_state") in {
            "PowerState/stopped",
            "PowerState/deallocated",
        }
        if not was_stopped_by_monitor and not was_already_stopped:
            log.warning("[%s] Unexpected shutdown detected", name)

        if _has_pending_job_while_stopped(
            vm_ctrl,
            vm_cfg.get("job_check"),
        ):
            if vm_state.get("start_retry_pending") and not _start_retry_due(
                vm_state, global_cfg, now
            ):
                log.info("[%s] VM start retry is pending but not due yet", name)
                state.update_vm_state(name, last_power_state=power_state.code)
                return
            log.info("[%s] Pending work detected; starting VM", name)
            _attempt_vm_start(name, vm_ctrl, state, vm_state, now)
        else:
            log.info("[%s] No pending work; leaving VM stopped", name)
            state.update_vm_state(
                name,
                **cleared_start_retry_state(),
                last_power_state=power_state.code,
            )
        return

    if not power_state.is_running:
        if control_mode == "observe":
            log.info(
                "[%s] VM is %s in operator observe mode; power actions are suppressed",
                name,
                power_state.code,
            )
            return
        if _retry_pending_vm_start(
            name, vm_cfg, global_cfg, vm_ctrl, state, vm_state, now
        ):
            return
        log.warning(
            "[%s] Unsupported power state %s; skipping this cycle",
            name,
            power_state.code,
        )
        return

    # VM is running.
    running_updates = {
        "last_power_state": power_state.code,
        "stopped_by_monitor": False,
    }
    if vm_state.get("start_retry_pending"):
        running_updates.update(cleared_start_retry_state())
    state.update_vm_state(name, **running_updates)
    vm_state.update(running_updates)

    if not monitor_service:
        log.info("[%s] VM is running; service monitoring is disabled", name)
        return

    if vm_state["permanently_disabled"]:
        if observe_only:
            log.warning(
                "[%s] VM is permanently disabled, but observation-only mode "
                "suppresses deallocation",
                name,
            )
        elif vm_ctrl.stop(deallocate=True):
            state.update_vm_state(
                name,
                **cleared_start_retry_state(),
                stopped_by_monitor=True,
                last_power_state="PowerState/deallocated",
            )
        else:
            log.critical(
                "[%s] Permanent disable is durable, but VM deallocation failed; "
                "it will be retried next poll",
                name,
            )
        return

    if vm_state["recovery_lockout"]:
        if observe_only:
            log.warning(
                "[%s] VM is recovery-locked, but observation-only mode "
                "suppresses deallocation",
                name,
            )
        else:
            _deallocate_locked_vm(name, vm_ctrl, state)
        return

    for service_cfg in services:
        if _process_monitored_service(
            name,
            service_cfg,
            vm_ctrl,
            state,
            vm_state,
            multi_service=multi_service,
            observe_only=observe_only,
            control_mode=control_mode,
            recovery_timeout=recovery_timeout,
            now=now,
        ):
            return


def _command_expired(command: Dict[str, Any], now: datetime) -> bool:
    expires_at = datetime.fromisoformat(
        command["expires_at"].replace("Z", "+00:00")
    )
    return expires_at <= now


def _command_dispatch_stale(
    command: Dict[str, Any],
    config: Dict[str, Any],
    now: datetime,
) -> bool:
    dispatched_at = datetime.fromisoformat(
        command["dispatched_at"].replace("Z", "+00:00")
    )
    vm_cfg = next(
        (
            vm
            for vm in config.get("vms", [])
            if azure_vm_resource_id(vm) == command.get("vm_resource_id")
        ),
        None,
    )
    try:
        action_cfg = (
            resolve_guest_action(
                command["action"],
                vm_cfg,
                config,
                command.get("service_name"),
            )
            if vm_cfg is not None
            else None
        )
    except ValueError:
        action_cfg = None
    timeout_seconds = int(action_cfg.get("timeout_seconds", 60)) if action_cfg else 600
    stale_after = dispatched_at + timedelta(
        seconds=timeout_seconds + _COMMAND_DISPATCH_GRACE_SECONDS
    )
    return stale_after <= now


def process_guest_command(
    vm_cfg: Dict[str, Any],
    config: Dict[str, Any],
    cred_cache: TenantCredentialCache,
    command_store: CommandStore,
    command: Dict[str, Any],
    control: Dict[str, Any] | None = None,
) -> None:
    """Execute one durable configured guest action instead of monitoring this VM."""
    name = vm_cfg["name"]
    command_id = command["id"]
    now = datetime.now(timezone.utc)
    now_text = now.isoformat().replace("+00:00", "Z")
    if _command_expired(command, now):
        command_store.complete(
            command_id,
            status="expired",
            completed_at=now_text,
            error="Command expired before dispatch",
        )
        log.warning("[%s] Guest command %s expired before dispatch", name, command_id)
        return

    control = _normalized_control(name, control)
    if control["mode"] == "observe":
        command_store.mark_dispatching(command_id, now_text)
        command_store.complete(
            command_id,
            status="failed",
            completed_at=utc_now(),
            error="Guest commands are not allowed in operator observe mode",
        )
        log.warning(
            "[%s] Guest command %s rejected because operator observe mode is active",
            name,
            command_id,
        )
        return
    if (
        control["mode"] == "suspended"
        and control.get("desired_power") == "deallocated"
    ):
        command_store.mark_dispatching(command_id, now_text)
        command_store.complete(
            command_id,
            status="failed",
            completed_at=utc_now(),
            error="A suspended control requests VM deallocation",
        )
        log.warning(
            "[%s] Guest command %s rejected because deallocation is requested",
            name,
            command_id,
        )
        return

    action_name = command["action"]
    allowed_actions = set(vm_cfg.get("allowed_guest_actions", []))
    try:
        selected_service = command_service_name(
            action_name,
            command.get("service_name"),
            vm_cfg,
            config,
        )
        action_cfg = resolve_guest_action(
            action_name,
            vm_cfg,
            config,
            selected_service,
        )
    except ValueError as exc:
        action_cfg = None
        target_error = str(exc)
    else:
        target_error = None
    if action_name not in allowed_actions or action_cfg is None:
        command_store.mark_dispatching(command_id, now_text)
        command_store.complete(
            command_id,
            status="failed",
            completed_at=utc_now(),
            error=target_error
            or f"Action {action_name!r} is not allowed for VM {name!r}",
        )
        log.error(
            "[%s] Guest command %s references disallowed action %s",
            name,
            command_id,
            action_name,
        )
        return

    credentials_cfg = config.get("credentials", {})
    cred_name = vm_cfg["credential"]
    cred_cfg = credentials_cfg.get(cred_name)
    if cred_cfg is None:
        raise CommandStoreError(
            f"VM {name!r} references unknown credential {cred_name!r}"
        )
    client = cred_cache.compute_client(
        cred_name, cred_cfg, vm_cfg["subscription_id"]
    )
    vm_ctrl = VmController(client, vm_cfg["resource_group"], vm_cfg["vm_name"])
    power_state = vm_ctrl.get_power_state()
    if power_state is None or power_state.is_transitioning:
        log.info(
            "[%s] Guest command %s remains pending while power state is %s",
            name,
            command_id,
            power_state.code if power_state else "unknown",
        )
        return

    dispatch_now = datetime.now(timezone.utc)
    dispatch_at = dispatch_now.isoformat().replace("+00:00", "Z")
    if _command_expired(command, dispatch_now):
        command_store.complete(
            command_id,
            status="expired",
            completed_at=dispatch_at,
            error="Command expired before dispatch",
        )
        log.warning("[%s] Guest command %s expired before dispatch", name, command_id)
        return

    command_store.mark_dispatching(command_id, dispatch_at)
    if not power_state.is_running:
        command_store.complete(
            command_id,
            status="failed",
            completed_at=utc_now(),
            error=f"VM is not running ({power_state.code})",
        )
        log.warning(
            "[%s] Guest command %s failed because VM is %s",
            name,
            command_id,
            power_state.code,
        )
        return

    log.warning(
        "[%s] Dispatching guest action %s (command=%s, requested_by=%s, reason=%s)",
        name,
        action_name,
        command_id,
        command["requested_by"],
        command["reason"],
    )
    result = vm_ctrl.run_guest_command(
        action_cfg["script"],
        timeout_seconds=int(action_cfg.get("timeout_seconds", 60)),
    )
    if not result.confirmed:
        command_store.complete(
            command_id,
            status="indeterminate",
            completed_at=utc_now(),
            stdout=result.stdout,
            stderr=result.stderr,
            stdout_truncated=result.stdout_truncated,
            stderr_truncated=result.stderr_truncated,
            error=result.error or "Guest command outcome could not be confirmed",
        )
        log.error(
            "[%s] Guest command %s has an indeterminate outcome: %s",
            name,
            command_id,
            result.error,
        )
        return

    status = "succeeded" if result.exit_code == 0 else "failed"
    command_store.complete(
        command_id,
        status=status,
        completed_at=utc_now(),
        exit_code=result.exit_code,
        stdout=result.stdout,
        stderr=result.stderr,
        stdout_truncated=result.stdout_truncated,
        stderr_truncated=result.stderr_truncated,
        error=None if status == "succeeded" else "Guest command returned non-zero",
    )
    log.warning(
        "[%s] Guest command %s %s with exit code %s",
        name,
        command_id,
        status,
        result.exit_code,
    )


def run_once(
    config: Dict[str, Any],
    cred_cache: TenantCredentialCache,
    state: StateStore,
    controls: Dict[str, Dict[str, Any]] | None = None,
    command_store: CommandStore | None = None,
) -> None:
    global_cfg = config.get("global", {})
    credentials_cfg = config.get("credentials", {})
    vms = config.get("vms", [])
    controls = controls or {}
    pending_commands: Dict[str, Dict[str, Any]] = {}
    busy_command_vms: set[str] = set()
    if command_store is not None:
        command_now = datetime.now(timezone.utc)
        retention_cutoff = command_now - timedelta(
            seconds=int(global_cfg.get("command_retention_seconds", 604800))
        )
        command_store.prune(
            retention_cutoff.isoformat().replace("+00:00", "Z")
        )
        commands = command_store.list(
            statuses={"pending", "dispatching"},
            limit=None,
        )
        commands.sort(key=lambda item: (item["requested_at"], item["id"]))
        configured_targets = {
            azure_vm_resource_id(vm): vm
            for vm in vms
        }
        configured_names = {vm["name"] for vm in vms}
        for command in commands:
            target = configured_targets.get(command.get("vm_resource_id"))
            if target is None:
                if (
                    command["status"] == "dispatching"
                    and command.get("schema_version") == 1
                ):
                    if _command_dispatch_stale(
                        command,
                        config,
                        command_now,
                    ):
                        command_store.complete(
                            command["id"],
                            status="indeterminate",
                            completed_at=utc_now(),
                            stdout=command.get("stdout", ""),
                            stderr=command.get("stderr", ""),
                            error=(
                                "Legacy command dispatch exceeded its "
                                "conservative timeout; the guest outcome "
                                "is unknown"
                            ),
                        )
                    busy_command_vms.update(configured_names)
                    log.warning(
                        "Legacy guest command %s has no durable Azure VM "
                        "identity; suppressing VM automation until its "
                        "dispatch window closes",
                        command["id"],
                    )
                    continue
                if command["status"] == "pending":
                    command_store.mark_dispatching(
                        command["id"],
                        utc_now(),
                    )
                    terminal_status = "failed"
                else:
                    terminal_status = "indeterminate"
                command_store.complete(
                    command["id"],
                    status=terminal_status,
                    completed_at=utc_now(),
                    error=(
                        "Command target identity is missing or no longer "
                        "matches a configured Azure VM; resubmit the command"
                    ),
                )
                log.error(
                    "[%s] Guest command %s rejected because its Azure VM "
                    "identity cannot be matched",
                    command["vm_name"],
                    command["id"],
                )
                continue
            target_name = target["name"]
            if command["status"] == "dispatching":
                if _command_dispatch_stale(command, config, command_now):
                    command_store.complete(
                        command["id"],
                        status="indeterminate",
                        completed_at=utc_now(),
                        stdout=command.get("stdout", ""),
                        stderr=command.get("stderr", ""),
                        error=(
                            "The dispatch exceeded its configured timeout and "
                            "grace period; the guest outcome is unknown"
                        ),
                    )
                    busy_command_vms.add(target_name)
                    log.warning(
                        "[%s] Guest command %s exceeded its dispatch "
                        "window; skipping VM processing for this cycle",
                        target_name,
                        command["id"],
                    )
                else:
                    busy_command_vms.add(target_name)
                    log.info(
                        "[%s] Guest command %s is still within its dispatch "
                        "window; skipping overlapping VM processing",
                        target_name,
                        command["id"],
                    )
        for command in commands:
            target = configured_targets.get(command.get("vm_resource_id"))
            if target is None:
                continue
            target_name = target["name"]
            if (
                command["status"] == "pending"
                and target_name not in busy_command_vms
                and target_name not in pending_commands
            ):
                pending_commands[target_name] = command
    max_workers = min(int(global_cfg.get("max_concurrent_vms", 4)), len(vms))

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            (
                vm_cfg,
                executor.submit(
                    process_guest_command
                    if vm_cfg["name"] in pending_commands
                    else process_vm,
                    *(
                        (
                            vm_cfg,
                            config,
                            cred_cache,
                            command_store,
                            pending_commands[vm_cfg["name"]],
                            controls.get(vm_cfg["name"]),
                        )
                        if vm_cfg["name"] in pending_commands
                        else (
                            vm_cfg,
                            global_cfg,
                            cred_cache,
                            credentials_cfg,
                            state,
                            controls.get(vm_cfg["name"]),
                        )
                    ),
                ),
            )
            for vm_cfg in vms
            if vm_cfg["name"] not in busy_command_vms
        ]
        for vm_cfg, future in futures:
            try:
                future.result()
            except StateStoreError:
                raise
            except Exception:  # noqa: BLE001 - keep the cycle alive across VM failures
                log.exception(
                    "Unhandled error while processing VM %s", vm_cfg.get("name")
                )


def authenticate_device_code_credential(
    config: Dict[str, Any],
    credential_name: str,
) -> None:
    """Authenticate one configured device-code identity without VM actions."""
    credentials = config.get("credentials", {})
    credential_config = credentials.get(credential_name)
    if credential_config is None:
        raise ConfigError(f"Unknown credential {credential_name!r}")
    if credential_config.get("auth_type") != "device_code":
        raise ConfigError(
            f"Credential {credential_name!r} does not use device_code authentication"
        )

    print(f"Authenticating {credential_name}...", flush=True)
    credential = build_credential(credential_name, credential_config)
    try:
        credential.authenticate(
            scopes=("https://management.azure.com/.default",)
        )
    finally:
        close = getattr(credential, "close", None)
        if close is not None:
            close()
    print(f"Authenticated {credential_name}.", flush=True)


def load_local_controls(config: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Load one consistent control snapshot for the local action owner."""
    path = config.get("global", {}).get("control_file")
    if path is None:
        return {}
    from file_control_store import FileControlStore
    from management import controls_for_config

    return controls_for_config(FileControlStore(path), config)


def main() -> int:
    parser = argparse.ArgumentParser(description="imago multi-tenant Azure VM monitor")
    parser.add_argument(
        "--config", default=os.environ.get("IMAGO_MONITOR_CONFIG", "config.yaml")
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--once", action="store_true", help="Run a single poll cycle and exit"
    )
    mode.add_argument(
        "--authenticate",
        metavar="CREDENTIAL",
        help=(
            "Authenticate one configured device-code credential and exit "
            "without reading state or processing VMs"
        ),
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    global_cfg = config.get("global", {})
    setup_logging(
        global_cfg.get("log_file", "/var/log/imago-monitor/monitor.log"),
        global_cfg.get("log_level", "INFO"),
    )

    log.info("imago-monitor starting, config=%s", args.config)

    if args.authenticate:
        try:
            authenticate_device_code_credential(config, args.authenticate)
        except ConfigError as exc:
            print(f"Configuration error: {exc}", file=sys.stderr)
            return 2
        return 0

    try:
        state = StateStore(
            global_cfg.get("state_file", "/var/lib/imago-monitor/state.json")
        )
    except StateStoreError as exc:
        log.critical("%s", exc)
        return 2
    cred_cache = TenantCredentialCache()
    command_store = None
    if commands_enabled(config):
        command_store = FileCommandStore(
            global_cfg.get(
                "command_store_dir",
                "/var/lib/imago-monitor/commands",
            )
        )

    notifier = None
    if global_cfg.get("notifications"):
        from management import NotificationError
        try:
            from notifications import build_local_notifier
            notifier = build_local_notifier(config)
        except (NotificationError, ModuleNotFoundError):
            log.exception("Containment email notification configuration failed")

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    poll_interval = int(global_cfg.get("poll_interval_seconds", 60))

    if args.once:
        try:
            run_once(
                config, cred_cache, state, load_local_controls(config),
                command_store=command_store,
            )
            if notifier is not None:
                try:
                    notifier.reconcile(config, state)
                except NotificationError:
                    log.exception("Containment email notification reconciliation failed")
        except (StateStoreError, ControlStoreError) as exc:
            log.critical("%s", exc)
            return 2
        return 0

    while not _SHOULD_STOP:
        cycle_start = time.monotonic()
        try:
            run_once(
                config, cred_cache, state, load_local_controls(config),
                command_store=command_store,
            )
            if notifier is not None:
                try:
                    notifier.reconcile(config, state)
                except NotificationError:
                    log.exception("Containment email notification reconciliation failed")
        except (StateStoreError, ControlStoreError) as exc:
            log.critical("%s; stopping monitor to avoid unsafe actions", exc)
            return 2
        elapsed = time.monotonic() - cycle_start
        sleep_for = max(0.0, poll_interval - elapsed)
        for _ in range(int(sleep_for)):
            if _SHOULD_STOP:
                break
            time.sleep(1)

    log.info("imago-monitor stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
