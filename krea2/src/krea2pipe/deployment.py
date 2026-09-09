"""Shared deployment-state handling for the service and worker loops."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal


DEPLOYMENT_MARKER_ENV = "KREA2PIPE_DEPLOY_MARKER"
DEPLOYMENT_JOURNAL_ENV = "KREA2PIPE_DEPLOY_JOURNAL"
DeploymentPhase = Literal["drain", "starting", "legacy", "malformed"]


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
    if len(parts) == 1:
        phase: DeploymentPhase = "legacy"
        raw_pid = parts[0]
    elif len(parts) == 2 and parts[0] in {"drain", "starting"}:
        phase = parts[0]
        raw_pid = parts[1]
    else:
        return "malformed"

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
        journal.read_bytes()
    except FileNotFoundError:
        return False
    except OSError:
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
    if len(parts) != 2 or parts[0] != "transaction-active":
        return True
    return _pid_state(parts[1]) != "live"
