#!/usr/bin/env python3
"""Manage local and Function-owned VMs through the unified Unix socket."""

from __future__ import annotations

import argparse
import http.client
import json
import socket
import sys
import urllib.parse
import uuid


class UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str):
        super().__init__("localhost", timeout=40)
        self.path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", default="/run/unified-monitor-gateway/control.sock")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    for name in ("enable-service", "disable-service"):
        command = commands.add_parser(name)
        command.add_argument("vm")
        command.add_argument("service")
    replace = commands.add_parser("set-services")
    replace.add_argument("vm")
    replace.add_argument("services", nargs="*")
    for name in ("unlock-recovery", "enable-vm"):
        command = commands.add_parser(name)
        command.add_argument("vm")
    control = commands.add_parser("control")
    control.add_argument("vm")
    control.add_argument("mode", choices=("managed", "observe", "suspended"))
    control.add_argument("--reason")
    control.add_argument("--deallocate", action="store_true")
    control.add_argument("--expected-generation", type=int)
    command = commands.add_parser("command")
    guest = command.add_subparsers(dest="guest_command", required=True)
    submit = guest.add_parser("submit")
    submit.add_argument("vm")
    submit.add_argument("action")
    submit.add_argument("--service")
    submit.add_argument("--reason", required=True)
    submit.add_argument("--idempotency-key")
    status = guest.add_parser("status")
    status.add_argument("command_id")
    status.add_argument("--owner", choices=("local", "function"))
    listing = guest.add_parser("list")
    listing.add_argument("--vm")
    listing.add_argument("--limit", type=int, default=100)
    cancel = guest.add_parser("cancel")
    cancel.add_argument("command_id")
    cancel.add_argument("--owner", choices=("local", "function"))
    notify = commands.add_parser("test-notification")
    notify.add_argument("--owner", choices=("local", "function"), default="function")
    args = parser.parse_args()
    headers = {"Content-Type": "application/json"}
    if args.command == "list":
        method, path, body = "GET", "/v1/vms", None
    elif args.command in ("enable-service", "disable-service"):
        method = "PUT" if args.command == "enable-service" else "DELETE"
        path = (
            "/v1/vms/"
            + urllib.parse.quote(args.vm, safe="")
            + "/services/"
            + urllib.parse.quote(args.service, safe="")
        )
        body = None
    elif args.command == "set-services":
        method = "PUT"
        path = "/v1/vms/" + urllib.parse.quote(args.vm, safe="") + "/services"
        body = json.dumps({"services": args.services})
    elif args.command in ("unlock-recovery", "enable-vm"):
        method = "POST"
        operation = "enable" if args.command == "enable-vm" else "unlock-recovery"
        path = "/v1/vms/" + urllib.parse.quote(args.vm, safe="") + "/" + operation
        body = None
    elif args.command == "control":
        method = "PUT"
        path = "/v1/vms/" + urllib.parse.quote(args.vm, safe="") + "/control"
        body = json.dumps(
            {
                "mode": args.mode,
                "reason": args.reason,
                "desired_power": "deallocated" if args.deallocate else None,
            }
        )
        if args.expected_generation is not None:
            body = json.dumps({**json.loads(body), "expected_generation": args.expected_generation})
    elif args.command == "command":
        if args.guest_command == "submit":
            method = "POST"
            path = "/v1/vms/" + urllib.parse.quote(args.vm, safe="") + "/commands"
            body = json.dumps({"action": args.action, "service": args.service, "reason": args.reason})
            headers["Idempotency-Key"] = args.idempotency_key or str(uuid.uuid4())
        elif args.guest_command == "list":
            method = "GET"
            params = {"limit": args.limit}
            if args.vm:
                params["vm"] = args.vm
            path = "/v1/commands?" + urllib.parse.urlencode(params)
            body = None
        else:
            method = "GET" if args.guest_command == "status" else "DELETE"
            path = "/v1/commands/" + urllib.parse.quote(args.command_id, safe="")
            if args.owner:
                path += "?" + urllib.parse.urlencode({"owner": args.owner})
            body = None
    else:
        method, path, body = "POST", "/v1/notifications/test?" + urllib.parse.urlencode({"owner": args.owner}), None
    try:
        conn = UnixConnection(args.socket)
        conn.request(
            method, path, body=body, headers=headers
        )
        response = conn.getresponse()
        data = json.loads(response.read())
        print(json.dumps(data, indent=2, ensure_ascii=False))
        conn.close()
        return 0 if 200 <= response.status < 300 else 1
    except (OSError, ValueError, http.client.HTTPException) as exc:
        print(f"Unified monitor unavailable: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
