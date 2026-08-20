"""Built-in and configured guest actions for monitored Linux VMs."""
from __future__ import annotations

import shlex
from typing import Any, Dict


BUILTIN_GUEST_ACTIONS = frozenset(
    {
        "service-status",
        "service-restart",
        "system-summary",
        "gpu-summary",
        "process-summary",
    }
)
SERVICE_GUEST_ACTIONS = frozenset({"service-status", "service-restart"})


def commands_enabled(config: Dict[str, Any]) -> bool:
    return any(vm.get("allowed_guest_actions") for vm in config.get("vms", []))


def configured_service_names(
    vm_cfg: Dict[str, Any],
    global_cfg: Dict[str, Any],
) -> list[str]:
    services = vm_cfg.get("services")
    if services is not None:
        return [service["name"] for service in services]
    return [
        vm_cfg.get("service_name", global_cfg.get("service_name", "krea2"))
    ]


def command_service_name(
    action_name: str,
    requested_service: str | None,
    vm_cfg: Dict[str, Any],
    config: Dict[str, Any],
) -> str | None:
    service_names = configured_service_names(vm_cfg, config.get("global", {}))
    if action_name not in SERVICE_GUEST_ACTIONS:
        if requested_service is not None:
            raise ValueError(
                f"Action {action_name!r} does not accept a service target"
            )
        return None
    if requested_service is None:
        if len(service_names) == 1:
            return service_names[0]
        raise ValueError(
            f"Action {action_name!r} requires service for multi-service VM "
            f"{vm_cfg['name']!r}"
        )
    if requested_service not in service_names:
        raise ValueError(
            f"Service {requested_service!r} is not monitored on VM "
            f"{vm_cfg['name']!r}"
        )
    return requested_service


def resolve_guest_action(
    action_name: str,
    vm_cfg: Dict[str, Any],
    config: Dict[str, Any],
    service_name: str | None = None,
) -> Dict[str, Any] | None:
    """Return trusted script lines and timeout for a built-in or custom action."""
    global_cfg = config.get("global", {})
    selected_service = command_service_name(
        action_name,
        service_name,
        vm_cfg,
        config,
    )
    quoted_service = shlex.quote(selected_service) if selected_service else None
    builtins = {
        "service-status": {
            "timeout_seconds": 60,
            "script": [
                f"systemctl show {quoted_service} --no-pager "
                "--property=Id,Description,LoadState,ActiveState,SubState,"
                "UnitFileState,MainPID,ExecMainCode,ExecMainStatus,NRestarts,"
                "Result,ActiveEnterTimestamp",
            ],
        },
        "service-restart": {
            "timeout_seconds": 120,
            "script": [
                f"systemctl reset-failed {quoted_service} && "
                f"systemctl restart {quoted_service}",
            ],
        },
        "system-summary": {
            "timeout_seconds": 60,
            "script": [
                "printf '%s\\n' '--- uptime ---'",
                "uptime",
                "printf '%s\\n' '--- memory ---'",
                "free -h",
                "printf '%s\\n' '--- filesystems ---'",
                "df -h -x tmpfs -x devtmpfs",
            ],
        },
        "gpu-summary": {
            "timeout_seconds": 60,
            "script": [
                "if command -v nvidia-smi >/dev/null 2>&1; then "
                "nvidia-smi; else echo 'nvidia-smi is not installed'; fi",
            ],
        },
        "process-summary": {
            "timeout_seconds": 60,
            "script": [
                "ps -eo pid,ppid,user,%cpu,%mem,etime,stat,comm "
                "--sort=-%cpu | head -n 50",
            ],
        },
    }
    if action_name in builtins:
        return builtins[action_name]
    return config.get("guest_actions", {}).get(action_name)
