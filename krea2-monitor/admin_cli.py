#!/usr/bin/env python3
"""Small operator CLI to inspect / clear krea2-monitor state.

Useful for the "permanently disabled" VMs: once you've confirmed the
underlying issue is fixed, use this to re-enable auto-start.
"""
from __future__ import annotations

import argparse
import json
import os

from state_store import StateStore


def main() -> int:
    parser = argparse.ArgumentParser(description="krea2-monitor state admin CLI")
    parser.add_argument(
        "--state-file",
        default=os.environ.get("KREA2_MONITOR_STATE_FILE", "/var/lib/krea2-monitor/state.json"),
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="Show current state for all known VMs")

    p_enable = sub.add_parser("enable", help="Clear permanently_disabled for a VM")
    p_enable.add_argument("vm_name")

    p_reset = sub.add_parser("reset-attempts", help="Reset restart_attempts counter for a VM")
    p_reset.add_argument("vm_name")

    args = parser.parse_args()
    store = StateStore(args.state_file)

    if args.cmd == "list":
        print(json.dumps(store.all(), indent=2, sort_keys=True))
        return 0

    if args.cmd == "enable":
        store.update_vm_state(
            args.vm_name,
            permanently_disabled=False,
            disabled_reason=None,
            restart_attempts=0,
        )
        print(f"Re-enabled auto-start for {args.vm_name}")
        return 0

    if args.cmd == "reset-attempts":
        store.update_vm_state(args.vm_name, restart_attempts=0)
        print(f"Reset restart attempt counter for {args.vm_name}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
