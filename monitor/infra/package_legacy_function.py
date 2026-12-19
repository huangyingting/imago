#!/usr/bin/env python3
"""Build the current monitor for the existing KREA2-named Function settings."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "azure_client.py",
    "blob_command_store.py",
    "blob_state_store.py",
    "command_store.py",
    "control_store.py",
    "durability.py",
    "file_control_store.py",
    "function_app.py",
    "guest_actions.py",
    "host.json",
    "management.py",
    "management_auth.py",
    "monitor.py",
    "notifications.py",
    "requirements.txt",
    "service_config.py",
    "state_store.py",
)


def package(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise ValueError("Package destination must be empty")
    for name in FILES:
        shutil.copy2(ROOT / name, destination / name)
    (destination / "hooks").mkdir()
    shutil.copy2(ROOT / "hooks" / "__init__.py", destination / "hooks" / "__init__.py")
    # The live, separately owned Function retains its deployed KREA2 app-setting
    # names. Only the package entry point is adapted; state and control blobs
    # remain the same and the live VM inventory is never replaced.
    entry = destination / "function_app.py"
    text = entry.read_text(encoding="utf-8")
    if (
        "IMAGO_MONITOR_CONFIG_JSON" not in text
        or "%IMAGO_MONITOR_SCHEDULE%" not in text
    ):
        raise ValueError("Function entry point no longer has the expected settings")
    entry.write_text(text.replace("IMAGO_", "KREA2_"), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    package(parser.parse_args().destination)


if __name__ == "__main__":
    main()
