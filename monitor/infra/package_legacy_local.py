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
    "monitor.py",
    "monitorctl.py",
    "service_config.py",
    "state_store.py",
    "unified_gateway.py",
)


def adapted_watcher(source: str) -> str:
    marker = '        if "krea2pipe" in (vm.get("services") or []):'
    if source.count(marker) != 1:
        raise ValueError("Legacy Function inventory filter has changed")
    source = source.replace(
        marker,
        '        if vm.get("monitor_service", True) and "krea2pipe" in (vm.get("services") or []):',
        1,
    )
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
    controls = FileControlStore(control_file).all() if control_file else {}
    inventory = {}
    seen = set()
    for vm in config["vms"]:
        name = validate_name(vm.get("name"))
        if name in seen:
            raise ValueError(f"duplicate local VM {name}")
        seen.add(name)
        control = controls.get(vm_state_key(vm), {}) if control_file else {}
        if control.get("mode", "managed") != "managed":
            continue
        services = monitored_services(vm, global_cfg, control.get("service_overrides"), control.get("service_set_managed", False))
        names = [canonical_service_name(service["name"]) for service in services]
        if "krea2pipe" in names:
            inventory[name] = vm
    return inventory

"""
    return source[:start] + replacement + source[end:]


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
    for name in ("monitor.py", "admin_cli.py", "unified_gateway.py"):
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
