#!/usr/bin/env python3
"""Validate Function configuration and build a Bicep parameters file."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from monitor import validate_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--environment-name", required=True)
    parser.add_argument("--location", required=True)
    parser.add_argument("--schedule", default="0 */5 * * * *")
    parser.add_argument("--virtual-network-name")
    args = parser.parse_args()

    if not re.fullmatch(
        r"[a-z0-9](?:[a-z0-9-]{0,18}[a-z0-9])",
        args.environment_name,
    ):
        raise ValueError(
            "environment-name must contain 2-20 lowercase letters, numbers, "
            "or hyphens and cannot start or end with a hyphen"
        )

    if args.virtual_network_name and not re.fullmatch(
        r"[A-Za-z0-9](?:[A-Za-z0-9_.-]{0,62}[A-Za-z0-9_])?",
        args.virtual_network_name,
    ):
        raise ValueError(
            "virtual-network-name must contain 1-64 letters, numbers, "
            "periods, underscores, or hyphens"
        )

    with open(args.config, "r", encoding="utf-8") as config_file:
        config = validate_config(json.load(config_file))

    for name, credential in config["credentials"].items():
        if credential.get("auth_type") != "managed_identity":
            raise ValueError(
                f"Function credential {name!r} must use auth_type=managed_identity"
            )
        if credential.get("client_id"):
            raise ValueError(
                f"Function credential {name!r} must use the deployed "
                "system-assigned identity and omit client_id"
            )

    monitored_scopes = sorted(
        {
            (vm["subscription_id"], vm["resource_group"])
            for vm in config["vms"]
        }
    )
    parameters = {
        "$schema": (
            "https://schema.management.azure.com/schemas/"
            "2019-04-01/deploymentParameters.json#"
        ),
        "contentVersion": "1.0.0.0",
        "parameters": {
            "environmentName": {"value": args.environment_name},
            "location": {"value": args.location},
            "monitorConfig": {"value": config},
            "monitorSchedule": {"value": args.schedule},
            "monitoredVmScopes": {
                "value": [
                    {
                        "subscriptionId": subscription_id,
                        "resourceGroup": resource_group,
                    }
                    for subscription_id, resource_group in monitored_scopes
                ]
            },
        },
    }
    if args.virtual_network_name:
        parameters["parameters"]["virtualNetworkName"] = {
            "value": args.virtual_network_name
        }

    with open(args.output, "w", encoding="utf-8") as output_file:
        json.dump(parameters, output_file, indent=2)
        output_file.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
