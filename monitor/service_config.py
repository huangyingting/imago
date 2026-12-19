"""Normalize legacy and multi-service monitor configuration."""
from __future__ import annotations

import re
from typing import Any, Dict


_SERVICE_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.@:-]{0,127}$")


def canonical_service_name(name: str) -> str:
    """Normalize a systemd service unit without accepting command options."""
    if not isinstance(name, str) or not _SERVICE_NAME.fullmatch(name):
        raise ValueError("Invalid systemd service name")
    normalized = name.removesuffix(".service")
    if not normalized:
        raise ValueError("Invalid systemd service name")
    return normalized


def azure_vm_resource_id(vm_cfg: Dict[str, Any]) -> str:
    """Return a stable, case-normalized Azure resource ID for a VM."""
    subscription_id = vm_cfg["subscription_id"].strip().casefold()
    resource_group = vm_cfg["resource_group"].strip().casefold()
    vm_name = vm_cfg["vm_name"].strip().casefold()
    return (
        f"/subscriptions/{subscription_id}"
        f"/resourceGroups/{resource_group}"
        f"/providers/Microsoft.Compute/virtualMachines/{vm_name}"
    )


def vm_state_key(vm_cfg: Dict[str, Any]) -> str:
    return f"azure:{azure_vm_resource_id(vm_cfg)}"


def configured_services(
    vm_cfg: Dict[str, Any],
    global_cfg: Dict[str, Any],
) -> list[Dict[str, Any]]:
    configured = vm_cfg.get("services")
    if configured is not None:
        return configured
    return [
        {
            "name": vm_cfg.get(
                "service_name",
                global_cfg.get("service_name", "imago"),
            ),
            "work_check": vm_cfg.get("work_check", {"type": "systemd_only"}),
        }
    ]


def configured_service_names(
    vm_cfg: Dict[str, Any],
    global_cfg: Dict[str, Any],
) -> list[str]:
    return [
        service["name"]
        for service in configured_services(vm_cfg, global_cfg)
    ]


def monitored_services(
    vm_cfg: Dict[str, Any],
    global_cfg: Dict[str, Any],
    overrides: Dict[str, bool] | None = None,
    service_set_managed: bool = False,
) -> list[Dict[str, Any]]:
    """Apply durable service overrides to the deployment's service list."""
    overrides = overrides or {}
    default_enabled = not service_set_managed and vm_cfg.get("monitor_service", True)
    services = [
        service for service in configured_services(vm_cfg, global_cfg)
        if overrides.get(canonical_service_name(service["name"]), default_enabled)
    ]
    known = {canonical_service_name(service["name"]) for service in services}
    for name, enabled in overrides.items():
        if enabled and name not in known:
            services.append({"name": name, "work_check": {"type": "systemd_only"}})
    return services
