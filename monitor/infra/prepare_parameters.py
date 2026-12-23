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
    parser.add_argument("--function-app-name", required=True)
    parser.add_argument("--location", required=True)
    parser.add_argument("--schedule", default="0 */10 * * * *")
    parser.add_argument(
        "--notification-recipients",
        required=True,
        help="Comma-separated email recipients for new containment incidents.",
    )
    parser.add_argument("--management-require-entra", action="store_true")
    parser.add_argument("--management-client-id", default="")
    args = parser.parse_args()

    recipients = [item.strip() for item in args.notification_recipients.split(",")]
    if not recipients or not all(
        re.fullmatch(r"[^@\s,]+@[^@\s,]+\.[^@\s,]+", item) for item in recipients
    ):
        raise ValueError(
            "notification-recipients must be a comma-separated list of email addresses"
        )

    if not re.fullmatch(
        r"[a-z0-9](?:[a-z0-9-]{0,18}[a-z0-9])",
        args.environment_name,
    ):
        raise ValueError(
            "environment-name must contain 2-20 lowercase letters, numbers, "
            "or hyphens and cannot start or end with a hyphen"
        )

    if not re.fullmatch(
        r"[a-z0-9](?:[a-z0-9-]{0,58}[a-z0-9])",
        args.function_app_name,
    ):
        raise ValueError(
            "function-app-name must contain 2-60 lowercase letters, numbers, "
            "or hyphens and cannot start or end with a hyphen"
        )
    if args.management_require_entra and not re.fullmatch(
        r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}", args.management_client_id
    ):
        raise ValueError("management-client-id must be a UUID when Entra is required")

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
            "functionAppName": {"value": args.function_app_name},
            "location": {"value": args.location},
            "monitorConfig": {"value": config},
            "monitorSchedule": {"value": args.schedule},
            "notificationRecipients": {"value": ",".join(recipients)},
            "managementRequireEntra": {"value": args.management_require_entra},
            "managementClientId": {"value": args.management_client_id},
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
    with open(args.output, "w", encoding="utf-8") as output_file:
        json.dump(parameters, output_file, indent=2)
        output_file.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
