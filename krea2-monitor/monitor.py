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
import logging
import logging.handlers
import os
import signal
import sys
import time
from typing import Any, Dict

import yaml

from azure_client import TenantCredentialCache, VmController
from hooks import has_pending_job, is_krea2_working
from state_store import StateStore

log = logging.getLogger("krea2monitor")

_SHOULD_STOP = False


def _handle_signal(signum, _frame):
    global _SHOULD_STOP
    log.info("Received signal %s, shutting down after current cycle", signum)
    _SHOULD_STOP = True


def setup_logging(log_file: str, level: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(log_file)) or ".", exist_ok=True)
    handler = logging.handlers.RotatingFileHandler(
        log_file, maxBytes=10 * 1024 * 1024, backupCount=5
    )
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s [%(name)s] %(message)s"
    )
    handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.addHandler(handler)
    root.addHandler(stream_handler)


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def check_service_state(vm_ctrl: VmController, service_name: str) -> str:
    """Returns systemd sub-state: 'active', 'failed', 'inactive', 'unknown'."""
    ok, output = vm_ctrl.run_command(
        [f"systemctl is-active {service_name} || true"]
    )
    if not ok:
        return "unknown"
    state = (output or "").strip().splitlines()[-1].strip() if output else "unknown"
    return state or "unknown"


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

    power_state = vm_ctrl.get_power_state()
    if power_state is None:
        log.warning("[%s] Could not determine power state this cycle; skipping", name)
        return

    log.info("[%s] power_state=%s", name, power_state.code)

    if power_state.is_transitioning:
        log.info("[%s] VM is transitioning (%s); skipping this cycle", name, power_state.code)
        return

    if power_state.is_stopped_or_deallocated:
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

    # VM is running.
    state.update_vm_state(name, last_power_state=power_state.code, stopped_by_monitor=False)

    service_state = check_service_state(vm_ctrl, service_name)
    log.info("[%s] %s systemd state=%s", name, service_name, service_state)

    if service_state == "failed":
        attempts = vm_state["restart_attempts"] + 1
        log.warning(
            "[%s] %s is in failed state; restart attempt %d/%d",
            name,
            service_name,
            attempts,
            max_attempts,
        )
        restart_service(vm_ctrl, service_name)
        time.sleep(5)  # brief grace period before re-checking
        new_state = check_service_state(vm_ctrl, service_name)

        if new_state == "active":
            log.info("[%s] %s recovered after restart", name, service_name)
            state.update_vm_state(name, restart_attempts=0)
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
        if not working:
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
    for vm_cfg in config.get("vms", []):
        try:
            process_vm(vm_cfg, global_cfg, cred_cache, credentials_cfg, state)
        except Exception:  # noqa: BLE001 - keep the loop alive across VM failures
            log.exception("Unhandled error while processing VM %s", vm_cfg.get("name"))


def main() -> int:
    parser = argparse.ArgumentParser(description="krea2 multi-tenant Azure VM monitor")
    parser.add_argument(
        "--config", default=os.environ.get("KREA2_MONITOR_CONFIG", "config.yaml")
    )
    parser.add_argument(
        "--once", action="store_true", help="Run a single poll cycle and exit"
    )
    args = parser.parse_args()

    config = load_config(args.config)
    global_cfg = config.get("global", {})
    setup_logging(
        global_cfg.get("log_file", "/var/log/krea2-monitor/monitor.log"),
        global_cfg.get("log_level", "INFO"),
    )

    log.info("krea2-monitor starting, config=%s", args.config)

    state = StateStore(global_cfg.get("state_file", "/var/lib/krea2-monitor/state.json"))
    cred_cache = TenantCredentialCache()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    poll_interval = int(global_cfg.get("poll_interval_seconds", 60))

    if args.once:
        run_once(config, cred_cache, state)
        return 0

    while not _SHOULD_STOP:
        cycle_start = time.monotonic()
        run_once(config, cred_cache, state)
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
