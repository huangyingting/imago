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
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

from command_store import CommandNotFoundError, CommandStoreError, FileCommandStore
from control_store import ControlStoreError
from file_control_store import FileControlStore
from management import ManagementError, ManagementService, NotificationError, error_result
from management_auth import LocalPermissions, authorize
from monitor import ConfigError, load_config
from state_store import StateStore, StateStoreError

_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,62}$")
DEFAULT_FUNCTION_URL = "https://<function-app>.azurewebsites.net/api"


class GatewayError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class UnifiedMonitor:
    """Route each VM to exactly one existing action owner; never run VM actions."""

    def __init__(self, config_path: str, function_url: str, key_file: str,
                 coordination_lock: str, queue_state: str, permissions_file: str | None = None,
                 function_scope: str | None = None):
        self.config_path = config_path
        self.function_url = function_url.rstrip("/")
        if not self.function_url.startswith("https://"):
            raise ValueError("Function URL must use HTTPS")
        self.key_file = Path(key_file)
        self.coordination_lock = Path(coordination_lock)
        self.queue_state = Path(queue_state)
        self.permissions = LocalPermissions(permissions_file)
        self.function_scope = function_scope
        self._function_credential = None

    def _remote(self, method: str, path: str, body: dict[str, Any] | None = None,
                headers: dict[str, str] | None = None) -> dict[str, Any]:
        try:
            auth = {}
            if self.function_scope:
                if self._function_credential is None:
                    from azure.identity import DefaultAzureCredential
                    self._function_credential = DefaultAzureCredential()
                auth["Authorization"] = "Bearer " + self._function_credential.get_token(self.function_scope).token
            else:
                key = self.key_file.read_text(encoding="utf-8").strip()
                if not key:
                    raise ValueError("Function key is empty")
                auth["x-functions-key"] = key
            data = None if body is None else json.dumps(body).encode()
            req = urllib.request.Request(
                self.function_url + path, method=method, data=data,
                headers={**auth, "Content-Type": "application/json", **(headers or {})},
            )
            with urllib.request.urlopen(req, timeout=30) as response:
                result = json.load(response)
            if not isinstance(result, dict):
                raise ValueError("Function response is not an object")
            return result
        except urllib.error.HTTPError as exc:
            try:
                payload = json.load(exc)
            except (ValueError, OSError):
                payload = {}
            message = payload.get("error") if isinstance(payload, dict) else None
            raise GatewayError(exc.code, message if isinstance(message, str) else
                               f"Function request failed (HTTP {exc.code})") from exc
        except (OSError, ValueError) as exc:
            reason = getattr(exc, "reason", None)
            detail = f": {reason}" if isinstance(reason, (str, OSError)) else ""
            raise GatewayError(503, f"Function request unavailable: {type(exc).__name__}{detail}") from exc
        except Exception as exc:
            from azure.core.exceptions import AzureError
            if not isinstance(exc, AzureError):
                raise
            raise GatewayError(503, f"Function authentication unavailable: {type(exc).__name__}") from exc

    def _config(self) -> dict[str, Any]:
        try:
            return load_config(self.config_path)
        except (ConfigError, OSError) as exc:
            raise GatewayError(503, f"Local monitor unavailable: {exc}") from exc

    def _service(self, config: dict[str, Any]) -> ManagementService:
        global_cfg = config.get("global", {})
        control = global_cfg.get("control_file")
        if not control:
            raise GatewayError(503, "Local monitor control_file is not configured")
        def notifier() -> Any:
            if not global_cfg.get("notifications"):
                return None
            try:
                from notifications import build_local_notifier
            except ModuleNotFoundError as exc:
                raise ManagementError(503, "Azure email notification dependency is unavailable") from exc
            return build_local_notifier(config)
        return ManagementService(
            config, lambda: FileControlStore(control),
            lambda: StateStore(global_cfg.get("state_file", "/var/lib/imago-monitor/state.json")),
            lambda: FileCommandStore(global_cfg.get("command_store_dir", "/var/lib/imago-monitor/commands")),
            notifier, owner="local", takes_effect="no later than the next local poll",
        )

    def _local(self, operation: str, *args: Any) -> Any:
        service = self._service(self._config())
        try:
            return getattr(service, operation)(*args)
        except (ManagementError, ControlStoreError, StateStoreError, CommandNotFoundError) as exc:
            status, payload = error_result(exc)
            raise GatewayError(status, payload["error"]) from exc

    def _snapshot(self) -> tuple[dict[str, Any], Any, list[dict[str, Any]]]:
        config = self._config()
        service = self._service(config)
        try:
            local = service.list_vms()["vms"]
        except (ControlStoreError, StateStoreError) as exc:
            raise GatewayError(503, f"Local monitor unavailable: {exc}") from exc
        remote = self._remote("GET", "/v1/vms").get("vms")
        if not isinstance(remote, list) or not all(isinstance(vm, dict) for vm in remote):
            raise GatewayError(503, "Function inventory is invalid")
        combined = [{**vm, "owner": "local"} for vm in local] + [
            {**vm, "owner": "function"} for vm in remote
        ]
        for vm in combined:
            if (not isinstance(vm.get("name"), str) or not _NAME.fullmatch(vm["name"])
                    or not all(isinstance(vm.get(k), str) and vm[k] for k in
                               ("subscription_id", "resource_group", "vm_name"))):
                raise GatewayError(503, "Monitor inventory contains an invalid VM")
        return config, service.controls, combined

    @staticmethod
    def _identity(vm: dict[str, Any]) -> tuple[str, str, str]:
        return tuple(vm[k].casefold() for k in ("subscription_id", "resource_group", "vm_name"))

    @classmethod
    def _conflicts(cls, vms: list[dict[str, Any]]) -> set[str]:
        names: dict[str, int] = {}
        ids: dict[tuple[str, str, str], int] = {}
        for vm in vms:
            name = vm["name"].casefold()
            identity = cls._identity(vm)
            names[name] = names.get(name, 0) + 1
            ids[identity] = ids.get(identity, 0) + 1
        return {v["name"].casefold() for v in vms if names[v["name"].casefold()] > 1
                or ids[cls._identity(v)] > 1}

    def list_vms(self) -> dict[str, Any]:
        _, _, vms = self._snapshot()
        conflicts = self._conflicts(vms)
        return {"vms": [{**vm, "ownership_conflict": vm["name"].casefold() in conflicts}
                        for vm in vms]}

    def _with_lock(self, action: Any, name: str | None = None) -> Any:
        try:
            fd = os.open(self.coordination_lock, os.O_RDWR | os.O_NOFOLLOW)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                state = json.loads(self.queue_state.read_text(encoding="utf-8"))
                if (not isinstance(state, dict) or state.get("version") != 1 or
                        not all(isinstance(state.get(k), dict) for k in ("records", "observations"))):
                    raise GatewayError(503, "Queue shutdown state is invalid")
                if name and any(
                    next((key for key in state[k] if key.casefold() == name.casefold()), None) is not None
                    and (k == "observations" or next(
                        (value for key, value in state[k].items() if key.casefold() == name.casefold()), {}
                    ).get("phase") != "retired")
                    for k in ("records", "observations")
                ):
                    raise GatewayError(409, "VM has a pending queue shutdown decision")
                return action()
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
        except GatewayError:
            raise
        except (OSError, ValueError) as exc:
            raise GatewayError(503, f"Queue coordination unavailable: {type(exc).__name__}") from exc

    def _selected(self, name: str) -> dict[str, Any]:
        if not _NAME.fullmatch(name):
            raise GatewayError(400, "Invalid VM name")
        _, _, vms = self._snapshot()
        matches = [vm for vm in vms if vm["name"].casefold() == name.casefold()]
        if not matches:
            raise GatewayError(404, "Unknown VM")
        if len(matches) != 1 or name.casefold() in self._conflicts(vms):
            raise GatewayError(409, "VM has conflicting monitor ownership")
        return matches[0]

    def _remote_call(self, method: str, path: str, body: Any = None,
                     headers: dict[str, str] | None = None) -> Any:
        if headers:
            return self._remote(method, path, body, headers=headers)
        return self._remote(method, path, body) if body is not None else self._remote(method, path)

    def change(self, name: str, operation: str, method: str, service: str | None = None,
               body: dict[str, Any] | None = None, actor: str = "local-gateway",
               headers: dict[str, str] | None = None) -> dict[str, Any]:
        if operation not in ("service", "services", "control", "unlock-recovery", "enable", "commands"):
            raise GatewayError(404, "Unknown route")
        if operation == "commands" and method != "POST":
            raise GatewayError(404, "Unknown route")
        if operation == "service" and (method not in ("PUT", "DELETE") or service is None or body):
            raise GatewayError(400, "Service PUT or DELETE requires no body")
        if operation in ("unlock-recovery", "enable") and (method != "POST" or body):
            raise GatewayError(404, "Unknown route")
        override = operation == "control" and method == "PUT" and isinstance(body, dict) and body.get("mode") == "managed"
        return self._with_lock(lambda: self._change_locked(name, operation, method, service, body, actor, headers),
                               None if override else name)

    def _change_locked(self, name: str, operation: str, method: str, service: str | None,
                       body: Any, actor: str, headers: dict[str, str] | None) -> dict[str, Any]:
        selected = self._selected(name)
        encoded = urllib.parse.quote(selected["name"], safe="")
        path = f"/v1/vms/{encoded}/"
        if operation == "service":
            from service_config import canonical_service_name
            try:
                service = canonical_service_name(service)
            except ValueError as exc:
                raise GatewayError(400, str(exc)) from exc
            path += "services/" + urllib.parse.quote(service, safe="")
        else:
            path += operation
        if selected["owner"] == "function":
            return {**self._remote_call(method, path, body, headers), "owner": "function"}
        try:
            management = self._service(self._config())
            if operation == "service":
                result = management.service(selected["name"], service, method, actor)
            elif operation == "services":
                result = management.replace_services(selected["name"], body, actor)
            elif operation == "control":
                result = management.set_control(selected["name"], body, actor)
            elif operation == "commands":
                key = (headers or {}).get("Idempotency-Key") or (headers or {}).get("idempotency-key")
                result = management.submit_command(selected["name"], body, key, actor)
            else:
                result = management.reset(selected["name"], operation)
            return {**result, "owner": "local"}
        except (ManagementError, ControlStoreError, StateStoreError, CommandStoreError) as exc:
            status, payload = error_result(exc)
            raise GatewayError(status, payload["error"]) from exc

    def list_commands(self, vm: str | None = None, limit: int = 100) -> dict[str, Any]:
        if vm:
            selected = self._selected(vm)
            if selected["owner"] == "function":
                response = self._remote("GET", "/v1/commands?" + urllib.parse.urlencode({"vm": selected["name"], "limit": limit}))
                return {"commands": [{**item, "owner": "function"} for item in response["commands"]]}
        else:
            selected = None
        local = self._service(self._config()).list_commands(vm, limit)["commands"]
        if selected is not None:
            return {"commands": [{**item, "owner": "local"} for item in local]}
        remote = self._remote("GET", "/v1/commands?" + urllib.parse.urlencode({"limit": limit})).get("commands")
        if not isinstance(remote, list):
            raise GatewayError(503, "Function command inventory is invalid")
        return {"commands": [{**item, "owner": "local"} for item in local] +
                [{**item, "owner": "function"} for item in remote]}

    def command(self, command_id: str, method: str, owner: str | None = None) -> dict[str, Any]:
        if owner not in (None, "local", "function"):
            raise GatewayError(400, "Invalid command owner")
        if owner == "function":
            return {**self._remote(method, "/v1/commands/" + urllib.parse.quote(command_id, safe="")), "owner": "function"}
        service = self._service(self._config())
        try:
            local = service.command(command_id, "GET")
        except CommandNotFoundError:
            local = None
        except CommandStoreError as exc:
            status, payload = error_result(exc)
            raise GatewayError(status, payload["error"]) from exc
        if owner == "local":
            if local is None:
                raise GatewayError(404, "Unknown command")
            return {**service.command(command_id, method), "owner": "local"}
        try:
            remote = self._remote("GET", "/v1/commands/" + urllib.parse.quote(command_id, safe=""))
        except GatewayError as exc:
            if exc.status != 404:
                raise
            remote = None
        if local is not None and remote is not None:
            raise GatewayError(409, "Command ID exists under multiple owners")
        if local is not None:
            return {**service.command(command_id, method), "owner": "local"}
        if remote is not None:
            result = remote if method == "GET" else self._remote(method, "/v1/commands/" + urllib.parse.quote(command_id, safe=""))
            return {**result, "owner": "function"}
        raise GatewayError(404, "Unknown command")

    def notification(self, owner: str | None = None) -> dict[str, Any]:
        if owner == "local":
            try:
                return self._service(self._config()).test_notification()
            except (ManagementError, NotificationError) as exc:
                status, payload = error_result(exc)
                raise GatewayError(status, payload["error"]) from exc
        if owner not in (None, "function"):
            raise GatewayError(400, "Invalid notification owner")
        return self._remote("POST", "/v1/notifications/test")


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
            url = urllib.parse.urlsplit(self.path)
            path = url.path
            query = urllib.parse.parse_qs(url.query)
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > 8192:
                raise GatewayError(400, "Invalid request size")
            raw = self.rfile.read(length) if length else b""
            try:
                body = json.loads(raw) if raw else None
            except ValueError as exc:
                raise GatewayError(400, "Invalid request") from exc
            _, uid, gid = struct.unpack("3i", self.connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
            actor = f"uid:{uid}"
            parts = path.split("/")
            if path == "/v1/vms":
                operation = "list-vms"
            elif path == "/v1/commands":
                operation = "commands"
            elif len(parts) == 4 and parts[1:3] == ["v1", "commands"]:
                operation = "command"
            elif path == "/v1/notifications/test":
                operation = "notification"
            elif len(parts) >= 5 and parts[1:3] == ["v1", "vms"]:
                operation = {"control": "vm-control", "services": "vm-services",
                             "unlock-recovery": "vm-reset", "enable": "vm-enable",
                             "commands": "vm-commands"}.get(parts[4], "")
                if len(parts) == 6 and parts[4] == "services":
                    operation = "vm-service"
            else:
                operation = ""
            if not operation:
                raise GatewayError(404, "Unknown route")
            action = body.get("action") if operation == "vm-commands" and isinstance(body, dict) else None
            try:
                authorize(self.server.monitor.permissions.roles(uid, gid), operation, self.command, action)
            except ManagementError as exc:
                raise GatewayError(exc.status, str(exc)) from exc
            if path == "/v1/vms" and self.command == "GET":
                data = self.server.monitor.list_vms()
            elif path == "/v1/commands" and self.command == "GET":
                try:
                    limit = int(query.get("limit", ["100"])[0])
                except ValueError as exc:
                    raise GatewayError(400, "limit must be an integer") from exc
                data = self.server.monitor.list_commands(query.get("vm", [None])[0], limit)
            elif len(parts) == 4 and parts[1:3] == ["v1", "commands"] and self.command in ("GET", "DELETE"):
                data = self.server.monitor.command(urllib.parse.unquote(parts[3]), self.command, query.get("owner", [None])[0])
            elif path == "/v1/notifications/test" and self.command == "POST":
                data = self.server.monitor.notification(query.get("owner", [None])[0])
            elif len(parts) >= 5 and parts[1:3] == ["v1", "vms"]:
                name = urllib.parse.unquote(parts[3])
                if len(parts) == 6 and parts[4] == "services":
                    data = self.server.monitor.change(name, "service", self.command,
                                                      urllib.parse.unquote(parts[5]), body, actor)
                elif len(parts) == 5 and parts[4] in ("control", "services", "unlock-recovery", "enable", "commands"):
                    data = self.server.monitor.change(name, parts[4], self.command, body=body, actor=actor,
                                                      headers={k: self.headers[k] for k in ("Idempotency-Key",) if k in self.headers})
                else:
                    raise GatewayError(404, "Unknown route")
            else:
                raise GatewayError(404, "Unknown route")
            self._reply(202 if path.endswith("/commands") and self.command == "POST" else 200, data)
        except GatewayError as exc:
            self._reply(exc.status, {"error": str(exc)})
        except (ValueError, OSError) as exc:
            self._reply(400, {"error": "Invalid request" if isinstance(exc, ValueError) else str(exc)})

    do_GET = do_PUT = do_DELETE = do_POST = _handle


class UnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, address: str, monitor: UnifiedMonitor):
        self.monitor = monitor
        super().__init__(address, Handler)


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "function-key-file", "coordination-lock", "queue-state", "socket"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--function-url", default=DEFAULT_FUNCTION_URL)
    parser.add_argument("--permissions-file", default=os.environ.get("IMAGO_GATEWAY_PERMISSIONS_FILE"))
    parser.add_argument("--function-entra-scope", default=os.environ.get("IMAGO_GATEWAY_FUNCTION_ENTRA_SCOPE"))
    return parser


def main() -> None:
    args = argument_parser().parse_args()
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
    monitor = UnifiedMonitor(args.config, args.function_url, args.function_key_file,
                             args.coordination_lock, args.queue_state, args.permissions_file,
                             args.function_entra_scope)
    with UnixServer(str(path), monitor) as server:
        os.chmod(path, 0o660)
        try:
            server.serve_forever()
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
