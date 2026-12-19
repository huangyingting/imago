#!/usr/bin/env python3
"""Small operator CLI to inspect / clear imago-monitor state.

Useful for the "permanently disabled" VMs: once you've confirmed the
underlying issue is fixed, use this to re-enable auto-start.
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import uuid

from command_store import CommandStoreError, FileCommandStore
from management import ManagementError, ManagementService
from monitor import ConfigError, load_config
from service_config import vm_state_key
from state_store import StateStore, StateStoreError


def main() -> int:
    parser = argparse.ArgumentParser(description="imago-monitor state admin CLI")
    parser.add_argument(
        "--state-file",
        default=os.environ.get("IMAGO_MONITOR_STATE_FILE", "/var/lib/imago-monitor/state.json"),
    )
    parser.add_argument(
        "--config",
        default=os.environ.get("IMAGO_MONITOR_CONFIG", "/etc/imago-monitor/config.yaml"),
    )
    parser.add_argument(
        "--command-dir",
        default=os.environ.get("IMAGO_MONITOR_COMMAND_DIR"),
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="Show current state for all known VMs")

    p_enable = sub.add_parser("enable", help="Clear permanently_disabled for a VM")
    p_enable.add_argument("vm_name")

    p_unlock = sub.add_parser(
        "unlock-recovery",
        help="Clear a service-recovery incident and allow auto-start",
    )
    p_unlock.add_argument("vm_name")

    p_reset = sub.add_parser(
        "reset-attempts",
        help="Deprecated alias for unlock-recovery",
    )
    p_reset.add_argument("vm_name")

    p_command = sub.add_parser("command", help="Manage one-shot guest commands")
    command_sub = p_command.add_subparsers(dest="command_cmd", required=True)

    p_submit = command_sub.add_parser("submit", help="Queue a configured guest action")
    p_submit.add_argument("vm_name")
    p_submit.add_argument("action")
    p_submit.add_argument("--service")
    p_submit.add_argument("--reason", required=True)
    p_submit.add_argument(
        "--idempotency-key",
        help="Reuse the same key when retrying an uncertain submission",
    )

    p_status = command_sub.add_parser("status", help="Show one guest command")
    p_status.add_argument("command_id")

    p_list = command_sub.add_parser("list", help="List recent guest commands")
    p_list.add_argument("--vm")
    p_list.add_argument("--limit", type=int, default=100)

    p_cancel = command_sub.add_parser(
        "cancel", help="Cancel a guest command that is still pending"
    )
    p_cancel.add_argument("command_id")

    args = parser.parse_args()

    if args.cmd == "command":
        try:
            config = load_config(args.config)
            command_store = FileCommandStore(
                args.command_dir
                or config.get("global", {}).get(
                    "command_store_dir",
                    "/var/lib/imago-monitor/commands",
                )
            )
            management = ManagementService(config, None, None, command_store, owner="local",
                                           takes_effect="no later than the next local poll")
            if args.command_cmd == "status":
                print(
                    json.dumps(
                        management.command(args.command_id, "GET")["command"],
                        indent=2,
                        sort_keys=True,
                    )
                )
                return 0
            if args.command_cmd == "list":
                print(
                    json.dumps(
                        management.list_commands(args.vm, args.limit)["commands"],
                        indent=2,
                        sort_keys=True,
                    )
                )
                return 0
            if args.command_cmd == "cancel":
                record = management.command(args.command_id, "DELETE")["command"]
                print(json.dumps(record, indent=2, sort_keys=True))
                return 0

            record = management.submit_command(
                args.vm_name,
                {"action": args.action, "service": args.service, "reason": args.reason},
                args.idempotency_key or str(uuid.uuid4()), getpass.getuser(),
            )["command"]
            print(json.dumps(record, indent=2, sort_keys=True))
            return 0
        except (CommandStoreError, ConfigError, ManagementError, ValueError) as exc:
            print(f"Command error: {exc}")
            return 2

    try:
        config = load_config(args.config)
        store = StateStore(args.state_file)
        for vm_cfg in config["vms"]:
            store.bind_vm_key(vm_cfg["name"], vm_state_key(vm_cfg))
    except (ConfigError, StateStoreError, OSError, ValueError) as exc:
        print(f"State error: {exc}")
        return 2

    if args.cmd == "list":
        print(json.dumps(store.all(), indent=2, sort_keys=True))
        return 0

    vm_cfg = next(
        (vm for vm in config["vms"] if vm["name"] == args.vm_name),
        None,
    )
    if vm_cfg is None:
        print(f"State error: Unknown VM {args.vm_name!r}")
        return 2

    if args.cmd == "enable":
        ManagementService(config, None, store, owner="local", takes_effect="next poll").reset(args.vm_name, "enable")
        print(f"Re-enabled auto-start and cleared recovery lockout for {args.vm_name}")
        return 0

    if args.cmd in {"unlock-recovery", "reset-attempts"}:
        ManagementService(config, None, store, owner="local", takes_effect="next poll").reset(args.vm_name, "unlock-recovery")
        if args.cmd == "reset-attempts":
            print("Warning: reset-attempts is deprecated; use unlock-recovery")
        print(f"Cleared service recovery lockout for {args.vm_name}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
