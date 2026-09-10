"""Normalize legacy and multi-service monitor configuration."""
from __future__ import annotations

from typing import Any, Dict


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
                global_cfg.get("service_name", "krea2"),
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
