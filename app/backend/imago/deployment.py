"""Shared deployment-state handling for the service and worker loops."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Literal


DEPLOYMENT_MARKER_ENV = "IMAGO_DEPLOY_MARKER"
DEPLOYMENT_JOURNAL_ENV = "IMAGO_DEPLOY_JOURNAL"
MCP_DEPLOYMENT_PROTOCOL_VERSION = "2025-11-25"
DeploymentPhase = Literal["drain", "starting", "malformed"]


def _pid_state(raw_pid: str) -> Literal["live", "dead", "malformed"]:
    try:
        pid = int(raw_pid)
    except ValueError:
        return "malformed"
    if pid <= 0:
        return "malformed"
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return "dead"
    except PermissionError:
        pass
    except (OSError, OverflowError):
        return "malformed"
    return "live"


def deployment_marker_phase(marker: Path | None) -> DeploymentPhase | None:
    """Return the phase of a live deployment marker."""
    if marker is None:
        return None
    try:
        raw_marker = marker.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError):
        return "malformed"

    parts = raw_marker.split()
    if len(parts) != 2 or parts[0] not in {"drain", "starting"}:
        return "malformed"
    phase: DeploymentPhase = parts[0]
    raw_pid = parts[1]

    state = _pid_state(raw_pid)
    if state == "dead":
        return None
    if state == "malformed":
        return "malformed"
    return phase


def deployment_transaction_active(journal: Path | None) -> bool:
    """Return whether a durable deployment transaction still needs resolution."""
    if journal is None:
        return False
    try:
        os.stat(journal)
    except FileNotFoundError:
        return False
    except OSError:
        # A journal that cannot be inspected may still be a live transaction.
        return True
    return True


def deployment_transaction_abandoned(journal: Path | None) -> bool:
    """Return whether a deployment journal no longer has a live installer."""
    if journal is None:
        return False
    try:
        parts = journal.read_text(encoding="ascii").split()
    except FileNotFoundError:
        return False
    except (OSError, UnicodeError):
        return True
    if len(parts) != 4 or parts[0] != "transaction-active":
        return True
    _, raw_pid, boot_id, start_time = parts
    if _pid_state(raw_pid) != "live":
        return True
    # The journal survives reboots, so a live PID alone may belong to an
    # unrelated process: the installer must also be from this boot and have
    # the recorded start time.
    try:
        current_boot = BOOT_ID_PATH.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return True
    return boot_id != current_boot or _process_start_time(int(raw_pid)) != start_time


BOOT_ID_PATH = Path("/proc/sys/kernel/random/boot_id")


def deployment_active(marker: Path | None, journal: Path | None = None) -> bool:
    """Whether a deployment is under way: a live marker, a malformed one, or a
    transaction journal that still needs resolution."""
    return deployment_marker_phase(marker) is not None or deployment_transaction_active(journal)


def _process_start_time(pid: int) -> str | None:
    """Field 22 of ``/proc/<pid>/stat``: the start time in clock ticks."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
    except (OSError, UnicodeError):
        return None
    # The command name (field 2) may contain spaces; fields resume after its ")".
    fields = stat[stat.rfind(")") + 1 :].split()
    return fields[19] if len(fields) > 19 else None


def probe_mcp_endpoint(
    url: str,
    *,
    startup_timeout: float = 15.0,
    request_timeout: float = 2.0,
    retry_interval: float = 0.25,
) -> None:
    """Verify MCP initialization, allowing its listener time to start."""
    if startup_timeout <= 0:
        raise ValueError("startup_timeout must be positive")
    if request_timeout <= 0:
        raise ValueError("request_timeout must be positive")
    if retry_interval <= 0:
        raise ValueError("retry_interval must be positive")

    body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_DEPLOYMENT_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {
                    "name": "imago-deployment-probe",
                    "version": "1",
                },
            },
        }
    ).encode()
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    deadline = time.monotonic() + startup_timeout
    last_error: BaseException | None = None

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("MCP endpoint did not become ready") from last_error
        try:
            with urllib.request.urlopen(
                request,
                timeout=min(request_timeout, remaining),
            ) as response:
                status = response.status
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code not in {404, 408, 425, 429, 500, 502, 503, 504}:
                raise RuntimeError(
                    f"MCP endpoint rejected initialization with HTTP {exc.code}"
                ) from exc
            last_error = exc
        except (OSError, urllib.error.URLError) as exc:
            last_error = exc
        else:
            if status != 200:
                raise RuntimeError(
                    f"MCP endpoint returned unexpected HTTP status {status}"
                )
            if (
                not isinstance(result, dict)
                or result.get("id") != 1
                or not isinstance(result.get("result"), dict)
            ):
                raise RuntimeError(
                    "MCP endpoint returned an invalid initialization response"
                )
            return

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("MCP endpoint did not become ready") from last_error
        time.sleep(min(retry_interval, remaining))
