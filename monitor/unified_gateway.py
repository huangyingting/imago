"""Local-only gateway for one management interface across monitor owners."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import socket
import socketserver
import stat
import struct
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

from control_store import ControlStoreError, ControlValidationError
from file_control_store import FileControlStore
from monitor import ConfigError, load_config
from service_config import (
    canonical_service_name,
    configured_services,
    monitored_services,
    vm_state_key,
)
from state_store import StateStore, StateStoreError, cleared_all_recovery_state

_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,62}$")


class GatewayError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class UnifiedMonitor:
    """Route each VM to exactly one existing action owner; never run VM actions."""

    def __init__(
        self,
        config_path: str,
        function_url: str,
        key_file: str,
        coordination_lock: str,
        queue_state: str,
    ):
        self.config_path = config_path
        self.function_url = function_url.rstrip("/")
        if not self.function_url.startswith("https://"):
            raise ValueError("Function URL must use HTTPS")
        self.key_file = Path(key_file)
        self.coordination_lock = Path(coordination_lock)
        self.queue_state = Path(queue_state)

    def _remote(
        self, method: str, path: str, body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        try:
            key = self.key_file.read_text(encoding="utf-8").strip()
            if not key:
                raise ValueError("Function key is empty")
            data = None if body is None else json.dumps(body).encode()
            req = urllib.request.Request(
                self.function_url + path,
                method=method,
                data=data,
                headers={"x-functions-key": key, "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=30) as response:
                result = json.load(response)
            if not isinstance(result, dict):
                raise ValueError("Function response is not an object")
            return result
        except urllib.error.HTTPError as exc:
            raise GatewayError(
                exc.code, f"Function request failed (HTTP {exc.code})"
            ) from exc
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise GatewayError(
                503, f"Function request unavailable: {type(exc).__name__}"
            ) from exc

    def _snapshot(
        self,
    ) -> tuple[dict[str, Any], FileControlStore, list[dict[str, Any]]]:
        try:
            config = load_config(self.config_path)
            global_cfg = config.get("global", {})
            control_path = global_cfg.get("control_file")
            if not control_path:
                raise GatewayError(503, "Local monitor control_file is not configured")
            controls = FileControlStore(control_path)
            snapshot = controls.all()
            state = StateStore(
                global_cfg.get("state_file", "/var/lib/imago-monitor/state.json")
            )
            local = []
            for vm in config["vms"]:
                key = vm_state_key(vm)
                control = snapshot.get(key, {"mode": "managed", "generation": 0})
                services = monitored_services(
                    vm,
                    global_cfg,
                    control.get("service_overrides"),
                    control.get("service_set_managed", False),
                )
                local.append(
                    {
                        "name": vm["name"],
                        "subscription_id": vm["subscription_id"],
                        "resource_group": vm["resource_group"],
                        "vm_name": vm["vm_name"],
                        "monitor_service": bool(services),
                        "services": [service["name"] for service in services],
                        "control": control,
                        "state": state.get_vm_state(key),
                        "owner": "local",
                    }
                )
            remote = self._remote("GET", "/v1/vms").get("vms")
            if not isinstance(remote, list) or not all(
                isinstance(v, dict) for v in remote
            ):
                raise GatewayError(503, "Function inventory is invalid")
            combined = local + [{**vm, "owner": "function"} for vm in remote]
            for vm in combined:
                if (
                    not isinstance(vm.get("name"), str)
                    or not _NAME.fullmatch(vm["name"])
                    or not all(
                        isinstance(vm.get(k), str) and vm[k]
                        for k in ("subscription_id", "resource_group", "vm_name")
                    )
                ):
                    raise GatewayError(503, "Monitor inventory contains an invalid VM")
            return config, controls, combined
        except GatewayError:
            raise
        except (
            ConfigError,
            ControlStoreError,
            StateStoreError,
            KeyError,
            OSError,
        ) as exc:
            raise GatewayError(503, f"Local monitor unavailable: {exc}") from exc

    @staticmethod
    def _identity(vm: dict[str, Any]) -> tuple[str, str, str]:
        return tuple(
            vm[k].casefold() for k in ("subscription_id", "resource_group", "vm_name")
        )

    @classmethod
    def _conflicts(cls, vms: list[dict[str, Any]]) -> set[str]:
        names: dict[str, int] = {}
        ids: dict[tuple[str, str, str], int] = {}
        for vm in vms:
            name = vm["name"].casefold()
            identity = cls._identity(vm)
            names[name] = names.get(name, 0) + 1
            ids[identity] = ids.get(identity, 0) + 1
        return {
            v["name"].casefold()
            for v in vms
            if names[v["name"].casefold()] > 1 or ids[cls._identity(v)] > 1
        }

    def list_vms(self) -> dict[str, Any]:
        _, _, vms = self._snapshot()
        conflicts = self._conflicts(vms)
        return {
            "vms": [
                {**vm, "ownership_conflict": vm["name"].casefold() in conflicts}
                for vm in vms
            ]
        }

    def change(
        self,
        name: str,
        operation: str,
        method: str,
        service: str | None = None,
        body: dict[str, Any] | None = None,
        actor: str = "local-gateway",
    ) -> dict[str, Any]:
        if not _NAME.fullmatch(name):
            raise GatewayError(400, "Invalid VM name")
        try:
            fd = os.open(self.coordination_lock, os.O_RDWR | os.O_NOFOLLOW)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                queue_state = json.loads(self.queue_state.read_text(encoding="utf-8"))
                if (
                    not isinstance(queue_state, dict)
                    or queue_state.get("version") != 1
                    or not all(
                        isinstance(queue_state.get(k), dict)
                        for k in ("records", "observations")
                    )
                ):
                    raise GatewayError(503, "Queue shutdown state is invalid")
                if any(
                    name.upper() in queue_state[k] for k in ("records", "observations")
                ):
                    raise GatewayError(409, "VM has a pending queue shutdown decision")
                return self._change_locked(
                    name, operation, method, service, body, actor
                )
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
        except GatewayError:
            raise
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise GatewayError(
                503, f"Queue coordination unavailable: {type(exc).__name__}"
            ) from exc

    def _change_locked(
        self,
        name: str,
        operation: str,
        method: str,
        service: str | None,
        body: dict[str, Any] | None,
        actor: str,
    ) -> dict[str, Any]:
        try:
            if service is not None:
                service = canonical_service_name(service)
        except ValueError as exc:
            raise GatewayError(400, str(exc)) from exc
        config, controls, vms = self._snapshot()
        matches = [vm for vm in vms if vm["name"].casefold() == name.casefold()]
        if not matches:
            raise GatewayError(404, "Unknown VM")
        if len(matches) != 1 or name.casefold() in self._conflicts(vms):
            raise GatewayError(409, "VM has conflicting monitor ownership")
        selected = matches[0]
        encoded_name = urllib.parse.quote(selected["name"], safe="")
        if operation == "service":
            if method not in ("PUT", "DELETE") or service is None or body:
                raise GatewayError(400, "Service PUT or DELETE requires no body")
            if selected["owner"] == "function":
                return self._remote(
                    method,
                    f"/v1/vms/{encoded_name}/services/{urllib.parse.quote(service, safe='')}",
                )
            vm = next(v for v in config["vms"] if v["name"] == selected["name"])
            # Include baseline services even when the VM is currently power-only.
            known = {
                canonical_service_name(s["name"])
                for s in configured_services(vm, config.get("global", {}))
            }
            known.update(selected["control"].get("service_overrides", {}))
            if method == "DELETE" and service not in known:
                raise GatewayError(404, "Unknown service")
            try:
                control = controls.set_service_monitoring(
                    vm_state_key(vm),
                    service_name=service,
                    enabled=method == "PUT",
                    requested_at=datetime.now(timezone.utc)
                    .isoformat()
                    .replace("+00:00", "Z"),
                    requested_by=actor,
                )
            except ControlValidationError as exc:
                raise GatewayError(400, str(exc)) from exc
            except ControlStoreError as exc:
                raise GatewayError(503, str(exc)) from exc
            return {
                "name": selected["name"],
                "owner": "local",
                "service": service,
                "enabled": method == "PUT",
                "control": control,
                "takes_effect": "no later than the next local poll",
            }
        if operation == "services" and method == "PUT":
            if not isinstance(body, dict) or set(body) != {"services"}:
                raise GatewayError(400, "Body must contain only services")
            if selected["owner"] == "function":
                return self._remote(method, f"/v1/vms/{encoded_name}/services", body)
            vm = next(v for v in config["vms"] if v["name"] == selected["name"])
            baseline = [
                item["name"]
                for item in configured_services(vm, config.get("global", {}))
            ]
            try:
                control = controls.set_monitored_services(
                    vm_state_key(vm),
                    configured_services=baseline,
                    services=body["services"],
                    requested_at=datetime.now(timezone.utc)
                    .isoformat()
                    .replace("+00:00", "Z"),
                    requested_by=actor,
                )
            except ControlValidationError as exc:
                raise GatewayError(400, str(exc)) from exc
            except ControlStoreError as exc:
                raise GatewayError(503, str(exc)) from exc
            effective = monitored_services(
                vm,
                config.get("global", {}),
                control["service_overrides"],
                control["service_set_managed"],
            )
            return {
                "name": selected["name"],
                "owner": "local",
                "services": [item["name"] for item in effective],
                "control": control,
                "takes_effect": "no later than the next local poll",
            }
        if operation == "control" and method == "PUT":
            if (
                not isinstance(body, dict)
                or set(body) - {"mode", "desired_power", "reason"}
                or "mode" not in body
            ):
                raise GatewayError(400, "Invalid control body")
            if selected["owner"] == "function":
                return self._remote(method, f"/v1/vms/{encoded_name}/control", body)
            vm = next(v for v in config["vms"] if v["name"] == selected["name"])
            try:
                control = controls.set_vm_control(
                    vm_state_key(vm),
                    mode=body["mode"],
                    desired_power=body.get("desired_power"),
                    reason=body.get("reason"),
                    requested_at=datetime.now(timezone.utc)
                    .isoformat()
                    .replace("+00:00", "Z"),
                    requested_by=actor,
                )
            except ControlValidationError as exc:
                raise GatewayError(400, str(exc)) from exc
            except ControlStoreError as exc:
                raise GatewayError(503, str(exc)) from exc
            return {
                "name": selected["name"],
                "owner": "local",
                "control": control,
                "takes_effect": "no later than the next local poll",
            }
        if operation in ("unlock-recovery", "enable") and method == "POST" and not body:
            if selected["owner"] == "function":
                return self._remote(method, f"/v1/vms/{encoded_name}/{operation}")
            vm = next(v for v in config["vms"] if v["name"] == selected["name"])
            updates = cleared_all_recovery_state()
            if operation == "enable":
                updates.update(permanently_disabled=False, disabled_reason=None)
            try:
                state = StateStore(
                    config.get("global", {}).get(
                        "state_file", "/var/lib/imago-monitor/state.json"
                    )
                )
                state.update_vm_state(vm_state_key(vm), **updates)
            except StateStoreError as exc:
                raise GatewayError(503, str(exc)) from exc
            return {
                "name": selected["name"],
                "owner": "local",
                "state": state.get_vm_state(vm_state_key(vm)),
            }
        raise GatewayError(404, "Unknown route")


class Handler(BaseHTTPRequestHandler):
    server: "UnixServer"

    def log_message(self, _format: str, *args: Any) -> None:
        return

    def _reply(self, status: int, data: dict[str, Any]) -> None:
        payload = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _handle(self) -> None:
        try:
            path = urllib.parse.urlsplit(self.path).path
            if path == "/v1/vms" and self.command == "GET":
                self._reply(200, self.server.monitor.list_vms())
                return
            parts = path.split("/")
            if len(parts) < 5 or parts[1:3] != ["v1", "vms"]:
                raise GatewayError(404, "Unknown route")
            name = urllib.parse.unquote(parts[3])
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > 8192:
                raise GatewayError(400, "Invalid request size")
            raw = self.rfile.read(length) if length else b""
            body = json.loads(raw) if raw else None
            _, uid, _ = struct.unpack(
                "3i",
                self.connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12),
            )
            actor = f"uid:{uid}"
            if len(parts) == 6 and parts[4] == "services":
                data = self.server.monitor.change(
                    name,
                    "service",
                    self.command,
                    urllib.parse.unquote(parts[5]),
                    body,
                    actor,
                )
            elif len(parts) == 5 and parts[4] in ("control", "services"):
                data = self.server.monitor.change(
                    name, parts[4], self.command, body=body, actor=actor
                )
            elif len(parts) == 5 and parts[4] in ("unlock-recovery", "enable"):
                data = self.server.monitor.change(
                    name, parts[4], self.command, body=body, actor=actor
                )
            else:
                raise GatewayError(404, "Unknown route")
            self._reply(200, data)
        except GatewayError as exc:
            self._reply(exc.status, {"error": str(exc)})
        except (ValueError, json.JSONDecodeError):
            self._reply(400, {"error": "Invalid request"})

    do_GET = do_PUT = do_DELETE = do_POST = _handle


class UnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, address: str, monitor: UnifiedMonitor):
        self.monitor = monitor
        super().__init__(address, Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--function-url", required=True)
    parser.add_argument("--function-key-file", required=True)
    parser.add_argument("--coordination-lock", required=True)
    parser.add_argument("--queue-state", required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    path = Path(args.socket)
    if path.exists() or path.is_symlink():
        if not stat.S_ISSOCK(path.lstat().st_mode):
            raise RuntimeError("Refusing to replace non-socket path")
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.connect(str(path))
        except ConnectionRefusedError:
            path.unlink()
        else:
            raise RuntimeError("Gateway socket is already active")
        finally:
            probe.close()
    monitor = UnifiedMonitor(
        args.config,
        args.function_url,
        args.function_key_file,
        args.coordination_lock,
        args.queue_state,
    )
    with UnixServer(str(path), monitor) as server:
        os.chmod(path, 0o660)
        try:
            server.serve_forever()
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
