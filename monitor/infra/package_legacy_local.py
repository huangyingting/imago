#!/usr/bin/env python3
"""Prepare the unified local worker without changing legacy credentials or watcher policy."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "admin_cli.py",
    "azure_client.py",
    "command_store.py",
    "control_store.py",
    "durability.py",
    "file_control_store.py",
    "guest_actions.py",
    "management.py",
    "management_auth.py",
    "monitor.py",
    "monitorctl.py",
    "notifications.py",
    "service_config.py",
    "state_store.py",
    "unified_gateway.py",
)


def adapted_watcher(source: str) -> str:
    source = source.replace("https://krea2-monitor.azurewebsites.net/api/v1/vms",
                            "https://<function-app>.azurewebsites.net/api/v1/vms")
    marker = '        if "krea2pipe" in (vm.get("services") or []):'
    adapted_marker = '        if vm.get("monitor_service", True) and "krea2pipe" in (vm.get("services") or []):'
    automatic_marker = '        if automatic or vm.get("monitor_service", True) and "krea2pipe" in (vm.get("services") or []):'
    if source.count(marker) != 1 and source.count(adapted_marker) != 1 and source.count(automatic_marker) != 1:
        raise ValueError("Legacy Function inventory filter has changed")
    if source.count(marker) == 1:
        source = source.replace(marker, adapted_marker, 1)
    start = source.index("def local_inventory(")
    end = source.index("\ndef vm_block(", start)
    replacement = """def local_inventory(path: Path = CONFIG) -> dict[str, dict[str, Any]]:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from file_control_store import FileControlStore
    from service_config import canonical_service_name, monitored_services, vm_state_key

    with path.open(encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict) or not isinstance(config.get("vms"), list):
        raise TypeError("invalid local monitor configuration")
    global_cfg = config.get("global", {})
    control_file = global_cfg.get("control_file")
    controls = FileControlStore(control_file) if control_file else None
    inventory = {}
    seen = set()
    for vm in config["vms"]:
        name = validate_name(vm.get("name"))
        if name in seen:
            raise ValueError(f"duplicate local VM {name}")
        seen.add(name)
        if controls is not None:
            controls.bind_vm_key(name, vm_state_key(vm))
            control = controls.get_vm_control(vm_state_key(vm))
        else:
            control = {}
        if control.get("mode", "managed") != "managed" and not (
            control.get("mode") == "suspended" and control.get("reason") == REASON
            and control.get("desired_power") == "deallocated"
        ):
            continue
        services = monitored_services(vm, global_cfg, control.get("service_overrides"), control.get("service_set_managed", False))
        names = [canonical_service_name(service["name"]) for service in services]
        if "krea2pipe" in names:
            inventory[name] = {**vm, "control": control} if controls is not None else vm
    return inventory

"""
    source = source[:start] + replacement + source[end:]
    current = (ROOT / "queue_stop" / "watch.py").read_text(encoding="utf-8")
    if "def function_inventory(key: str)" in source:
        marker = "def function_inventory("
        old_start = source.index(marker)
        old_end = source.index("\ndef ", old_start + len(marker))
        new_start = current.index(marker)
        new_end = current.index("\ndef ", new_start + len(marker))
        function = current[new_start:new_end].replace('"imago"', '"krea2pipe"')
        source = source[:old_start] + function + source[old_end:]
    for name in ("function_request", "process_local", "process_function", "_shutdown_decision", "cycle", "main"):
        old_marker = f"def {name}("
        if old_marker not in source:
            continue
        old_start = source.index(old_marker)
        old_end = source.find("\ndef ", old_start + len(old_marker))
        if old_end == -1:
            old_end = len(source)
        new_start = current.index(old_marker)
        new_end = current.find("\ndef ", new_start + len(old_marker))
        if new_end == -1:
            new_end = len(current)
        source = source[:old_start] + current[new_start:new_end] + source[old_end:]
    if "def _shutdown_decision(" not in source and "def process_local(" in source:
        marker = "def _shutdown_decision("
        start = current.index(marker)
        end = current.index("\ndef cycle(", start)
        source = source.replace("def cycle(", current[start:end] + "def cycle(", 1)
    if "FUNCTION_AUTH_SCOPE" not in source and "def function_request(" in source:
        source = source.replace("def function_request(", 'FUNCTION_AUTH_SCOPE = os.environ.get("IMAGO_QUEUE_STOP_ENTRA_SCOPE")\n\n\ndef function_request(', 1)
    return source


def package(destination: Path, legacy_watcher: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise ValueError("Package destination must be empty")
    for name in FILES:
        shutil.copy2(ROOT / name, destination / name)
    (destination / "hooks").mkdir()
    shutil.copy2(ROOT / "hooks" / "__init__.py", destination / "hooks" / "__init__.py")
    (destination / "queue_stop").mkdir()
    (destination / "queue_stop" / "watch.py").write_text(
        adapted_watcher(legacy_watcher.read_text(encoding="utf-8")), encoding="utf-8"
    )
    # Keep the existing service user's token cache and default state locations.
    azure = destination / "azure_client.py"
    text = azure.read_text(encoding="utf-8")
    for old, new in (
        ("imago-monitor-{cred_name}", "krea2-monitor-{cred_name}"),
        ('".imago-monitor"', '".krea2-monitor"'),
    ):
        if old not in text:
            raise ValueError("Device credential cache layout changed")
        text = text.replace(old, new)
    azure.write_text(text, encoding="utf-8")
    for name in ("monitor.py", "admin_cli.py", "unified_gateway.py", "notifications.py"):
        path = destination / name
        text = path.read_text(encoding="utf-8")
        text = text.replace("/var/lib/imago-monitor/", "/var/lib/krea2-monitor/")
        text = text.replace("/var/log/imago-monitor/", "/var/log/krea2-monitor/")
        text = text.replace("/etc/imago-monitor/", "/etc/krea2-monitor/")
        text = text.replace("IMAGO_MONITOR_", "KREA2_MONITOR_")
        path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--legacy-watcher", type=Path, required=True)
    args = parser.parse_args()
    package(args.destination, args.legacy_watcher)


if __name__ == "__main__":
    main()
