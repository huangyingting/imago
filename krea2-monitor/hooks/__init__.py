"""Pluggable business-logic hooks.

These two decision points are intentionally NOT hard-coded, because they
depend on how krea2 and its job queue actually work in your environment:

  1. job_check   -> "does this VM still have pending work?" Only VMs that
                     answer yes here are ever auto-started from a
                     stopped/deallocated state.
  2. work_check  -> "is krea2 actually making progress right now, or just
                     sitting in an 'active (running)' systemd state without
                     doing anything useful?" If this says NO, the VM is
                     stopped and permanently disabled (never auto-started
                     again) per the requirement "if krea2 is not really
                     doing the work ... shutdown the vm and never start it
                     anymore".

Each hook type is executed *on the VM* via Azure RunCommand unless noted
otherwise (http/file checks run from the monitor host itself).
"""
from __future__ import annotations

import logging
import os
import shlex
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

from azure_client import VmController

log = logging.getLogger("krea2monitor.hooks")


def has_pending_job(vm_ctrl: VmController, cfg: Dict[str, Any]) -> bool:
    """Return True if the VM should be allowed to start (has work to do)."""
    check_type = (cfg or {}).get("type", "always")

    if check_type == "always":
        return True

    if check_type == "file":
        path = cfg.get("file")
        if not path:
            log.error("job_check type=file but no 'file' configured; assuming no job")
            return False
        # Checked on the monitor host (shared/mounted path), not on the VM.
        return os.path.exists(path)

    if check_type == "http":
        url = cfg.get("http")
        if not url:
            log.error("job_check type=http but no 'http' configured; assuming no job")
            return False
        try:
            with urllib.request.urlopen(url, timeout=10) as resp:
                return 200 <= resp.status < 300
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            log.error("job_check http request failed (%s); assuming no job", exc)
            return False

    if check_type == "command":
        command = cfg.get("command")
        if not command:
            log.error("job_check type=command but no 'command' configured; assuming no job")
            return False
        ok, output = vm_ctrl.run_command([command])
        log.debug("job_check command output: %s", output)
        return ok

    log.error("Unknown job_check type %r; assuming no job", check_type)
    return False


def is_krea2_working(
    vm_ctrl: VmController,
    cfg: Dict[str, Any],
    service_name: str,
    systemd_state: str,
) -> Optional[bool]:
    """Return True if krea2 is genuinely doing work (not just 'active').

    `systemd_state` is the already-fetched `systemctl is-active` result so
    we don't need a second round trip for the trivial case.
    """
    check_type = (cfg or {}).get("type", "systemd_only")

    if check_type == "systemd_only":
        # Weakest signal: only confirms the process/unit is active, not that
        # it is doing useful work. Customize with 'command' or
        # 'log_activity' for a real health check.
        return systemd_state == "active"

    if check_type == "command":
        command = cfg.get("command")
        if not command:
            log.error("work_check type=command but no 'command' configured")
            return None
        result = vm_ctrl.run_guest_command([command])
        log.debug(
            "work_check command stdout=%s stderr=%s",
            result.stdout,
            result.stderr,
        )
        if not result.confirmed:
            return None
        return result.exit_code == 0

    if check_type == "log_activity":
        la = cfg.get("log_activity", {})
        path = la.get("path")
        max_idle = int(la.get("max_idle_seconds", 900))
        if not path:
            log.error("work_check type=log_activity but no 'log_activity.path' configured")
            return None
        # Ask the VM for the log file's mtime relative to now.
        quoted_path = shlex.quote(path)
        script = [
            f"if [ -f {quoted_path} ]; then "
            f"echo $(( $(date +%s) - $(stat -c %Y {quoted_path}) )); "
            f"else echo NA; fi"
        ]
        ok, output = vm_ctrl.run_command(script)
        value = ""
        for line in (output or "").splitlines():
            candidate = line.strip()
            if candidate == "NA" or candidate.lstrip("-").isdigit():
                value = candidate
                break
        if not ok or value in ("", "NA"):
            log.warning("Could not determine log activity for %s (output=%r)", path, output)
            return None
        try:
            idle_seconds = int(value)
        except ValueError:
            log.warning("Unexpected log_activity output %r", value)
            return None
        return idle_seconds <= max_idle

    log.error("Unknown work_check type %r", check_type)
    return None
