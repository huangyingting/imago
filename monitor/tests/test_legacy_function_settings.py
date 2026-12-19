from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1] / "infra/verify_legacy_function_settings.py"
)


def settings():
    return [
        {
            "name": "KREA2_MONITOR_CONFIG_JSON",
            "value": json.dumps(
                {
                    "global": {"service_name": "krea2pipe"},
                    "vms": [
                        {
                            "name": "AIJE",
                            "subscription_id": "611f3010-1b15-4826-b93d-8de76fcd6484",
                            "resource_group": "AIJE",
                            "vm_name": "AIJE",
                            "services": [{"name": "krea2pipe"}],
                        }
                    ],
                }
            ),
        },
        {"name": "KREA2_MONITOR_SCHEDULE", "value": "0 */10 * * * *"},
        {"name": "KREA2_STATE_ACCOUNT_URL", "value": "https://storage.example"},
        {"name": "SECRET", "value": "do-not-print-this"},
    ]


class LegacyFunctionSettingsTests(unittest.TestCase):
    def test_validates_and_detects_setting_change_without_printing_values(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "output"
            env = dict(os.environ, GITHUB_OUTPUT=str(output))
            first = subprocess.run(
                [sys.executable, str(SCRIPT)],
                input=json.dumps(settings()),
                text=True,
                capture_output=True,
                env=env,
                check=True,
            )
            self.assertNotIn("do-not-print-this", first.stdout + first.stderr)
            digest = output.read_text().strip().split("=", 1)[1]
            changed = settings()
            changed[1]["value"] = "0 */5 * * * *"
            env["EXPECTED_KREA2_SETTINGS_SHA256"] = digest
            second = subprocess.run(
                [sys.executable, str(SCRIPT)],
                input=json.dumps(changed),
                text=True,
                capture_output=True,
                env=env,
            )
            self.assertNotEqual(second.returncode, 0)
            self.assertNotIn("do-not-print-this", second.stdout + second.stderr)

    def test_wrong_vm_identity_is_rejected(self):
        values = settings()
        config = json.loads(values[0]["value"])
        config["vms"][0]["vm_name"] = "OTHER"
        values[0]["value"] = json.dumps(config)
        result = subprocess.run(
            [sys.executable, str(SCRIPT)],
            input=json.dumps(values),
            text=True,
            capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("does not match", result.stderr)


if __name__ == "__main__":
    unittest.main()
