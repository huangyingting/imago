#!/usr/bin/env python3
"""Manage local and Function-owned VMs through the unified Unix socket."""

from __future__ import annotations

import argparse
import http.client
import json
import socket
import sys
import urllib.parse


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
    args = parser.parse_args()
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
    else:
        method = "PUT"
        path = "/v1/vms/" + urllib.parse.quote(args.vm, safe="") + "/control"
        body = json.dumps(
            {
                "mode": args.mode,
                "reason": args.reason,
                "desired_power": "deallocated" if args.deallocate else None,
            }
        )
    try:
        conn = UnixConnection(args.socket)
        conn.request(
            method, path, body=body, headers={"Content-Type": "application/json"}
        )
        response = conn.getresponse()
        data = json.loads(response.read())
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return 0 if 200 <= response.status < 300 else 1
    except (OSError, ValueError, http.client.HTTPException) as exc:
        print(f"Unified monitor unavailable: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
