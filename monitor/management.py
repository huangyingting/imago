"""Shared management policy for the Function and local gateway."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from types import FunctionType
from typing import Any

from command_store import (
    CommandNotFoundError, CommandStoreConflictError, CommandStoreError,
    CommandValidationError, utc_now,
)
from control_store import (
    ControlStoreConflictError, ControlStoreError, ControlValidationError,
)
from guest_actions import command_service_name
from monitor import ConfigError
from service_config import (
    azure_vm_resource_id, canonical_service_name, configured_services,
    monitored_services, vm_state_key,
)
from state_store import StateStoreError, cleared_all_recovery_state

log = logging.getLogger("imagomonitor.management")


class ManagementError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class NotificationError(RuntimeError):
    """Raised when containment notifications cannot be reconciled."""


def public_vm_state(state: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "cloud_recovery_issued", "recovery_started_at", "recovery_lockout",
        "recovery_lockout_reason", "recovery_service_name", "permanently_disabled",
        "disabled_reason", "last_power_state", "stopped_by_monitor",
        "start_retry_pending", "start_retry_attempts", "start_retry_last_attempt_at",
        "start_retry_error_code", "control_generation_applied", "control_mode_applied",
        "control_applied_at", "service_states",
    )
    return {field: state.get(field) for field in fields}


def configured_vm(config: dict[str, Any], name: str) -> dict[str, Any]:
    for vm in config["vms"]:
        if vm["name"].casefold() == name.casefold():
            return vm
    raise ManagementError(404, f"Unknown VM {name!r}")


def controls_for_config(store: Any, config: dict[str, Any]) -> dict[str, Any]:
    controls = {}
    for vm in config["vms"]:
        key = vm_state_key(vm)
        store.bind_vm_key(vm["name"], key)
        controls[vm["name"]] = store.get_vm_control(key)
    return controls


def _timestamp() -> str:
    return utc_now()


def _headers(store: Any) -> dict[str, str] | None:
    etag = getattr(store, "etag", None)
    return {"ETag": etag} if isinstance(etag, str) and etag else None


def error_result(exc: Exception) -> tuple[int, dict[str, str]]:
    if isinstance(exc, ManagementError):
        return exc.status, {"error": str(exc)}
    if isinstance(exc, ConfigError):
        log.error("Management API configuration error: %s", exc)
        return 503, {"error": str(exc)}
    if isinstance(exc, NotificationError):
        log.warning("Management notification failed: %s", exc)
        return 503, {"error": str(exc)}
    if isinstance(exc, (CommandNotFoundError,)):
        return 404, {"error": str(exc)}
    if isinstance(exc, (CommandValidationError, ControlValidationError)):
        return 400, {"error": str(exc)}
    if isinstance(exc, (CommandStoreConflictError, ControlStoreConflictError)):
        return 409, {"error": str(exc)}
    if isinstance(exc, (CommandStoreError, ControlStoreError, StateStoreError)):
        status = 409 if isinstance(exc, StateStoreError) and "concurrently" in str(exc).lower() else 503
        log.warning("Management store operation failed: %s", exc)
        return status, {"error": str(exc)}
    raise exc


class ManagementService:
    def __init__(self, config: dict[str, Any], controls: Any, state: Any,
                 commands: Any = None, notifier: Any = None, *, owner: str,
                 takes_effect: str):
        self.config = config
        self._controls = controls
        self._state_store = state
        self._commands = commands
        self._notifier = notifier
        self.owner = owner
        self.takes_effect = takes_effect

    def _backend(self, name: str) -> Any:
        value = getattr(self, name)
        if isinstance(value, FunctionType):
            value = value()
            setattr(self, name, value)
        return value

    @property
    def controls(self) -> Any:
        return self._backend("_controls")

    @property
    def state(self) -> Any:
        return self._backend("_state_store")

    @property
    def commands(self) -> Any:
        return self._backend("_commands")

    @property
    def notifier(self) -> Any:
        return self._backend("_notifier")

    def _vm(self, name: str) -> tuple[dict[str, Any], str]:
        vm = configured_vm(self.config, name)
        return vm, vm_state_key(vm)

    def _control(self, vm: dict[str, Any], key: str) -> dict[str, Any]:
        self.controls.bind_vm_key(vm["name"], key)
        return self.controls.get_vm_control(key)

    def _state(self, vm: dict[str, Any], key: str) -> dict[str, Any]:
        self.state.bind_vm_key(vm["name"], key)
        return self.state.get_vm_state(key)

    def list_vms(self) -> dict[str, Any]:
        result = []
        for vm in self.config["vms"]:
            key = vm_state_key(vm)
            control = self._control(vm, key)
            services = monitored_services(
                vm, self.config.get("global", {}), control.get("service_overrides"),
                control.get("service_set_managed", False),
            )
            result.append({
                "name": vm["name"], "subscription_id": vm["subscription_id"],
                "resource_group": vm["resource_group"], "vm_name": vm["vm_name"],
                "monitor_service": bool(services),
                "services": [service["name"] for service in services],
                "configured_services": [service["name"] for service in
                                        configured_services(vm, self.config.get("global", {}))],
                "config_observe_only": vm.get("observe_only", False),
                "control": control, "state": public_vm_state(self._state(vm, key)),
            })
        return {"vms": result}

    def set_control(self, name: str, body: Any, actor: str) -> dict[str, Any]:
        vm, key = self._vm(name)
        if not isinstance(body, dict):
            raise ManagementError(400, "Request body must be a JSON object")
        unknown = set(body) - {"mode", "desired_power", "reason", "expected_generation"}
        if unknown:
            raise ManagementError(400, "Unknown control fields: " + ", ".join(sorted(unknown)))
        if "mode" not in body:
            raise ManagementError(400, "mode is required")
        if "expected_generation" in body and (
            isinstance(body["expected_generation"], bool) or
            not isinstance(body["expected_generation"], int) or body["expected_generation"] < 0
        ):
            raise ManagementError(400, "expected_generation must be a non-negative integer")
        self._control(vm, key)
        record = self.controls.set_vm_control(
            key, mode=body["mode"], desired_power=body.get("desired_power"),
            reason=body.get("reason"), requested_at=_timestamp(), requested_by=actor,
            **({"expected_generation": body["expected_generation"]} if "expected_generation" in body else {}),
        )
        return {"name": vm["name"], "control": record, "takes_effect": self.takes_effect}

    def replace_services(self, name: str, body: Any, actor: str) -> dict[str, Any]:
        vm, key = self._vm(name)
        if not isinstance(body, dict) or set(body) != {"services"}:
            raise ManagementError(400, "Body must contain only services")
        self._control(vm, key)
        baseline = [s["name"] for s in configured_services(vm, self.config.get("global", {}))]
        record = self.controls.set_monitored_services(
            key, configured_services=baseline, services=body["services"],
            requested_at=_timestamp(), requested_by=actor,
        )
        effective = monitored_services(
            vm, self.config.get("global", {}), record.get("service_overrides"),
            record.get("service_set_managed", False),
        )
        return {"name": vm["name"], "services": [s["name"] for s in effective],
                "control": record, "takes_effect": self.takes_effect}

    def service(self, name: str, service: str, method: str, actor: str) -> dict[str, Any]:
        vm, key = self._vm(name)
        if method not in ("PUT", "DELETE"):
            raise ManagementError(404, "Unknown route")
        try:
            service = canonical_service_name(service)
        except ValueError as exc:
            raise ManagementError(400, str(exc)) from exc
        current = self._control(vm, key)
        known = {canonical_service_name(s["name"]) for s in
                 configured_services(vm, self.config.get("global", {}))}
        known.update(current.get("service_overrides", {}))
        enabled = method == "PUT"
        if not enabled and service not in known:
            raise ManagementError(404, f"Unknown service {service!r}")
        record = self.controls.set_service_monitoring(
            key, service_name=service, enabled=enabled,
            requested_at=_timestamp(), requested_by=actor,
        )
        return {"name": vm["name"], "service": service, "enabled": enabled,
                "control": record, "takes_effect": self.takes_effect}

    def reset(self, name: str, operation: str) -> dict[str, Any]:
        vm, key = self._vm(name)
        if operation not in ("unlock-recovery", "enable"):
            raise ManagementError(404, "Unknown route")
        self._state(vm, key)
        updates = cleared_all_recovery_state()
        if operation == "enable":
            updates.update(permanently_disabled=False, disabled_reason=None)
        self.state.update_vm_state(vm["name"], **updates)
        return {"name": vm["name"], "state": public_vm_state(self.state.get_vm_state(key))}

    def submit_command(self, name: str, body: Any, idempotency_key: str | None,
                       actor: str) -> dict[str, Any]:
        vm, _ = self._vm(name)
        if not isinstance(body, dict):
            raise ManagementError(400, "Request body must be a JSON object")
        unknown = set(body) - {"action", "reason", "service"}
        if unknown:
            raise ManagementError(400, "Unknown command fields: " + ", ".join(sorted(unknown)))
        if not idempotency_key:
            raise ManagementError(400, "Idempotency-Key header is required")
        action = body.get("action")
        if not isinstance(action, str) or action not in vm.get("allowed_guest_actions", []):
            raise ManagementError(400, f"Action {action!r} is not allowed for VM {vm['name']!r}")
        try:
            service = command_service_name(action, body.get("service"), vm, self.config)
        except ValueError as exc:
            raise ManagementError(400, str(exc)) from exc
        requested = datetime.now(timezone.utc)
        expires = requested + timedelta(seconds=int(self.config.get("global", {}).get("command_ttl_seconds", 3600)))
        record = self.commands.submit(
            vm["name"], action, vm_resource_id=azure_vm_resource_id(vm),
            service_name=service, reason=body.get("reason"),
            requested_at=requested.isoformat().replace("+00:00", "Z"), requested_by=actor,
            expires_at=expires.isoformat().replace("+00:00", "Z"), idempotency_key=idempotency_key,
        )
        return {"command": record, "takes_effect": self.takes_effect}

    def list_commands(self, vm_name: str | None, limit: Any) -> dict[str, Any]:
        if vm_name:
            vm_name = configured_vm(self.config, vm_name)["name"]
        if isinstance(limit, str):
            try:
                limit = int(limit)
            except ValueError as exc:
                raise ManagementError(400, "limit must be an integer") from exc
        return {"commands": self.commands.list(vm_name=vm_name, limit=limit)}

    def command(self, command_id: str, method: str) -> dict[str, Any]:
        if method == "DELETE":
            record = self.commands.cancel(command_id, utc_now())
        elif method == "GET":
            record = self.commands.get(command_id)
        else:
            raise ManagementError(404, "Unknown route")
        return {"command": record}

    def test_notification(self) -> dict[str, Any]:
        if self.notifier is None:
            raise ManagementError(503, "Email notifications are not configured")
        result = self.notifier.send_test()
        return {"status": result.get("status"), "operation_id": result.get("id")}

    def headers(self) -> dict[str, str] | None:
        return _headers(self._controls) if not callable(self._controls) else None
