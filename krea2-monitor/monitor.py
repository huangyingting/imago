#!/usr/bin/env python3
"""krea2-monitor: watches Azure VMs (across tenants/subscriptions) and the
`krea2` systemd service running on each of them.

Behavior implemented per VM, each poll cycle:

  1. VM stopped/deallocated:
       - If permanently_disabled -> leave it alone.
       - Else if job_check says "has pending work" -> start the VM.
       - Else -> leave stopped (no work to do).

  2. VM running:
       a. Query `systemctl is-active krea2` via Azure RunCommand.
       b. If krea2 is "failed":
            - restart it, increment restart_attempts.
            - if restart_attempts reaches max_restart_attempts -> stop the
              VM (deallocate) and reset the counter; VM stays eligible for
              future auto-start (not permanently disabled) since this is a
              transient-fault path, not a "no more work" path.
          If krea2 becomes active again -> reset restart_attempts.
       c. If krea2 is active, run the work_check hook to see if it's
          *really* doing work. If not -> stop the VM and permanently
          disable it (never auto-started again) per requirements.

  3. Unexpected shutdown detection: if the VM is found stopped and the
     monitor did NOT stop it itself on the previous cycle, that's treated
     as an unexpected shutdown; the normal start logic in step 1 handles
     restarting it (subject to job_check / permanently_disabled).

Run as a long-lived process (see systemd/krea2-monitor.service) or under
any process supervisor.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import logging
import logging.handlers
import os
import re
import signal
import sys
import time
from typing import Any, Dict
from urllib.parse import urlparse

import yaml

from azure_client import TenantCredentialCache, VmController
from hooks import has_pending_job, is_krea2_working
from state_store import StateStore, StateStoreError

log = logging.getLogger("krea2monitor")

_SHOULD_STOP = False
_SYSTEMD_UNIT_RE = re.compile(r"^[A-Za-z0-9_.@:-]+$")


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
    if isinstance(value, bool):
        raise ConfigError(f"{context} must be a positive integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{context} must be a positive integer") from exc
    if parsed <= 0:
        raise ConfigError(f"{context} must be a positive integer")
    return parsed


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
    if hook_type not in allowed_types:
        raise ConfigError(
            f"{context}.type must be one of {', '.join(sorted(allowed_types))}"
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
    _positive_int(
        global_cfg.get("max_restart_attempts", 5),
        "global.max_restart_attempts",
    )
    _positive_int(
        global_cfg.get("max_concurrent_vms", 4),
        "global.max_concurrent_vms",
    )
    for key, default in (
        ("state_file", "/var/lib/krea2-monitor/state.json"),
        ("log_file", "/var/log/krea2-monitor/monitor.log"),
    ):
        value = global_cfg.get(key, default)
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"global.{key} must be a non-empty string")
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
    service_name = global_cfg.get("service_name", "krea2")
    if not isinstance(service_name, str) or not _SYSTEMD_UNIT_RE.fullmatch(service_name):
        raise ConfigError("global.service_name contains invalid systemd unit characters")

    credentials = config.get("credentials")
    if not isinstance(credentials, dict) or not credentials:
        raise ConfigError("credentials must be a non-empty mapping")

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
        if auth_type not in required_by_auth_type:
            raise ConfigError(
                f"{context}.auth_type must be one of "
                f"{', '.join(sorted(required_by_auth_type))}"
            )
        for key in required_by_auth_type[auth_type]:
            _required_string(credential_cfg, key, context)
        if auth_type == "azure_cli" and credential_cfg.get("tenant_id") is not None:
            _required_string(credential_cfg, "tenant_id", context)
        if (
            auth_type == "managed_identity"
            and credential_cfg.get("client_id") is not None
        ):
            _required_string(credential_cfg, "client_id", context)

    vms = config.get("vms")
    if not isinstance(vms, list) or not vms:
        raise ConfigError("vms must be a non-empty list")

    vm_names = set()
    for index, vm_cfg in enumerate(vms):
        context = f"vms[{index}]"
        if not isinstance(vm_cfg, dict):
            raise ConfigError(f"{context} must be a mapping")
        name = _required_string(vm_cfg, "name", context)
        if name in vm_names:
            raise ConfigError(f"Duplicate VM name {name!r}")
        vm_names.add(name)
        credential_name = _required_string(vm_cfg, "credential", context)
        if credential_name not in credentials:
            raise ConfigError(
                f"{context}.credential references unknown credential "
                f"{credential_name!r}"
            )
        for key in ("subscription_id", "resource_group", "vm_name"):
            _required_string(vm_cfg, key, context)

        observe_only = vm_cfg.get("observe_only", False)
        if not isinstance(observe_only, bool):
            raise ConfigError(f"{context}.observe_only must be true or false")

        vm_service_name = vm_cfg.get("service_name", service_name)
        if (
            not isinstance(vm_service_name, str)
            or not _SYSTEMD_UNIT_RE.fullmatch(vm_service_name)
        ):
            raise ConfigError(f"{context}.service_name is invalid")

        _validate_hook(
            vm_cfg.get("job_check"),
            f"{context}.job_check",
            {"always", "command", "file", "http"},
            "always",
        )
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
        [f"systemctl restart {service_name}"]
    )
    log.debug("restart output: %s", output)
    return ok


def process_vm(
    vm_cfg: Dict[str, Any],
    global_cfg: Dict[str, Any],
    cred_cache: TenantCredentialCache,
    credentials_cfg: Dict[str, Any],
    state: StateStore,
) -> None:
    name = vm_cfg["name"]
    cred_name = vm_cfg["credential"]
    cred_cfg = credentials_cfg.get(cred_name)
    if cred_cfg is None:
        log.error("VM %s references unknown credential %r; skipping", name, cred_name)
        return

    client = cred_cache.compute_client(cred_name, cred_cfg, vm_cfg["subscription_id"])
    vm_ctrl = VmController(client, vm_cfg["resource_group"], vm_cfg["vm_name"])

    vm_state = state.get_vm_state(name)
    service_name = vm_cfg.get("service_name", global_cfg.get("service_name", "krea2"))
    max_attempts = int(global_cfg.get("max_restart_attempts", 5))
    observe_only = vm_cfg.get("observe_only", False)

    power_state = vm_ctrl.get_power_state()
    if power_state is None:
        log.warning("[%s] Could not determine power state this cycle; skipping", name)
        return

    log.info("[%s] power_state=%s", name, power_state.code)

    if power_state.is_transitioning:
        log.info("[%s] VM is transitioning (%s); skipping this cycle", name, power_state.code)
        return

    if power_state.is_stopped_or_deallocated:
        if observe_only:
            log.info(
                "[%s] Observation-only mode; leaving stopped VM unchanged",
                name,
            )
            state.update_vm_state(name, last_power_state=power_state.code)
            return

        if vm_state["permanently_disabled"]:
            log.info(
                "[%s] VM stopped and permanently disabled (reason=%s); leaving stopped",
                name,
                vm_state.get("disabled_reason"),
            )
            state.update_vm_state(name, last_power_state=power_state.code)
            return

        was_stopped_by_monitor = vm_state.get("stopped_by_monitor", False)
        if not was_stopped_by_monitor:
            log.warning("[%s] Unexpected shutdown detected", name)

        if has_pending_job(vm_ctrl, vm_cfg.get("job_check")):
            log.info("[%s] Pending work detected; starting VM", name)
            if vm_ctrl.start():
                state.update_vm_state(
                    name,
                    last_power_state="PowerState/running",
                    stopped_by_monitor=False,
                    restart_attempts=0,
                )
        else:
            log.info("[%s] No pending work; leaving VM stopped", name)
            state.update_vm_state(name, last_power_state=power_state.code)
        return

    if not power_state.is_running:
        log.warning(
            "[%s] Unsupported power state %s; skipping this cycle",
            name,
            power_state.code,
        )
        return

    # VM is running.
    state.update_vm_state(name, last_power_state=power_state.code, stopped_by_monitor=False)

    service_state = check_service_state(vm_ctrl, service_name)
    log.info("[%s] %s systemd state=%s", name, service_name, service_state)

    if service_state == "failed":
        if observe_only:
            log.warning(
                "[%s] %s is failed, but observation-only mode suppresses "
                "service restart and VM power actions",
                name,
                service_name,
            )
            return

        attempts = vm_state["restart_attempts"] + 1
        log.warning(
            "[%s] %s is in failed state; restart attempt %d/%d",
            name,
            service_name,
            attempts,
            max_attempts,
        )
        if not restart_service(vm_ctrl, service_name):
            log.error(
                "[%s] Could not issue restart for %s; retry counter unchanged",
                name,
                service_name,
            )
            return
        time.sleep(5)  # brief grace period before re-checking
        new_state = check_service_state(vm_ctrl, service_name)

        if new_state == "active":
            log.info("[%s] %s recovered after restart", name, service_name)
            state.update_vm_state(name, restart_attempts=0)
        elif new_state == "unknown":
            log.warning(
                "[%s] Could not verify %s after restart; retry counter unchanged",
                name,
                service_name,
            )
        else:
            state.update_vm_state(name, restart_attempts=attempts)
            if attempts >= max_attempts:
                log.error(
                    "[%s] %s still failing after %d attempts; stopping VM",
                    name,
                    service_name,
                    attempts,
                )
                if vm_ctrl.stop(deallocate=True):
                    state.update_vm_state(
                        name,
                        restart_attempts=0,
                        stopped_by_monitor=True,
                        last_power_state="PowerState/deallocated",
                    )
        return

    if service_state == "active":
        # Reset any prior restart counter now that the service is healthy.
        if vm_state["restart_attempts"] != 0:
            state.update_vm_state(name, restart_attempts=0)

        working = is_krea2_working(
            vm_ctrl, vm_cfg.get("work_check"), service_name, service_state
        )
        if working is None:
            log.warning(
                "[%s] Could not determine whether %s is doing work; "
                "leaving VM unchanged",
                name,
                service_name,
            )
        elif not working:
            if observe_only:
                log.warning(
                    "[%s] %s is active but not doing real work; "
                    "observation-only mode suppresses VM power actions",
                    name,
                    service_name,
                )
            else:
                log.error(
                    "[%s] %s is active but not doing real work; stopping VM and "
                    "permanently disabling auto-start",
                    name,
                    service_name,
                )
                if vm_ctrl.stop(deallocate=True):
                    state.update_vm_state(
                        name,
                        permanently_disabled=True,
                        disabled_reason="krea2 active but not performing work",
                        stopped_by_monitor=True,
                        last_power_state="PowerState/deallocated",
                    )
        else:
            log.info("[%s] %s is healthy and working", name, service_name)
        return

    log.info("[%s] %s in state %s; no action this cycle", name, service_name, service_state)


def run_once(config: Dict[str, Any], cred_cache: TenantCredentialCache, state: StateStore) -> None:
    global_cfg = config.get("global", {})
    credentials_cfg = config.get("credentials", {})
    vms = config.get("vms", [])
    max_workers = min(int(global_cfg.get("max_concurrent_vms", 4)), len(vms))

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            (
                vm_cfg,
                executor.submit(
                    process_vm,
                    vm_cfg,
                    global_cfg,
                    cred_cache,
                    credentials_cfg,
                    state,
                ),
            )
            for vm_cfg in vms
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


def main() -> int:
    parser = argparse.ArgumentParser(description="krea2 multi-tenant Azure VM monitor")
    parser.add_argument(
        "--config", default=os.environ.get("KREA2_MONITOR_CONFIG", "config.yaml")
    )
    parser.add_argument(
        "--once", action="store_true", help="Run a single poll cycle and exit"
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    global_cfg = config.get("global", {})
    setup_logging(
        global_cfg.get("log_file", "/var/log/krea2-monitor/monitor.log"),
        global_cfg.get("log_level", "INFO"),
    )

    log.info("krea2-monitor starting, config=%s", args.config)

    try:
        state = StateStore(
            global_cfg.get("state_file", "/var/lib/krea2-monitor/state.json")
        )
    except StateStoreError as exc:
        log.critical("%s", exc)
        return 2
    cred_cache = TenantCredentialCache()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    poll_interval = int(global_cfg.get("poll_interval_seconds", 60))

    if args.once:
        try:
            run_once(config, cred_cache, state)
        except StateStoreError as exc:
            log.critical("%s", exc)
            return 2
        return 0

    while not _SHOULD_STOP:
        cycle_start = time.monotonic()
        try:
            run_once(config, cred_cache, state)
        except StateStoreError as exc:
            log.critical("%s; stopping monitor to avoid unsafe actions", exc)
            return 2
        elapsed = time.monotonic() - cycle_start
        sleep_for = max(0.0, poll_interval - elapsed)
        for _ in range(int(sleep_for)):
            if _SHOULD_STOP:
                break
            time.sleep(1)

    log.info("krea2-monitor stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
