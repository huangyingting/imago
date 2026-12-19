#!/usr/bin/env python3
"""Validate only non-secret properties of the current krea2 Function settings."""

from __future__ import annotations

import hashlib
import json
import os
import sys


def main() -> None:
    settings = {entry["name"]: entry.get("value") for entry in json.load(sys.stdin)}
    for key in (
        "KREA2_MONITOR_CONFIG_JSON",
        "KREA2_MONITOR_SCHEDULE",
        "KREA2_STATE_ACCOUNT_URL",
    ):
        if not settings.get(key):
            raise SystemExit(f"Required existing Function setting is missing: {key}")
    config = json.loads(settings["KREA2_MONITOR_CONFIG_JSON"])
    targets = [vm for vm in config.get("vms", []) if vm.get("name") == "VM08"]
    if len(targets) != 1:
        raise SystemExit("Existing Function inventory must contain exactly one VM08")
    vm = targets[0]
    if (
        vm.get("subscription_id") != "***REMOVED-SUBSCRIPTION***"
        or vm.get("resource_group") != "VM08"
        or vm.get("vm_name") != "VM08"
    ):
        raise SystemExit("VM08 does not match the expected Azure VM")
    services = [item.get("name") for item in vm.get("services", [])] or [
        vm.get("service_name", config.get("global", {}).get("service_name"))
    ]
    if "krea2pipe" not in services:
        raise SystemExit("VM08 no longer has the expected krea2pipe baseline")
    preserved = {
        key: value for key, value in settings.items() if key.startswith("KREA2_")
    }
    digest = hashlib.sha256(json.dumps(preserved, sort_keys=True).encode()).hexdigest()
    expected = os.environ.get("EXPECTED_KREA2_SETTINGS_SHA256")
    if expected and digest != expected:
        raise SystemExit("Existing KREA2 Function settings changed during deployment")
    if os.environ.get("GITHUB_OUTPUT") and not expected:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            print(f"settings_sha256={digest}", file=output)
    print("Existing Function and VM08 inventory validated; app settings retained")


if __name__ == "__main__":
    main()
