"""Normalize legacy and multi-service monitor configuration."""
from __future__ import annotations

from typing import Any, Dict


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
