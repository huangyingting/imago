from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_management_api import valid_config


class LegacyFunctionPackageTests(unittest.TestCase):
    def test_package_uses_existing_settings_and_registers_service_route(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            package = Path(temp) / "package"
            subprocess.run(
                [
                    sys.executable,
                    str(root / "infra/package_legacy_function.py"),
                    str(package),
                ],
                check=True,
            )
            env = dict(os.environ)
            env.pop("IMAGO_MONITOR_CONFIG_JSON", None)
            env.pop("IMAGO_STATE_ACCOUNT_URL", None)
            env["KREA2_MONITOR_CONFIG_JSON"] = json.dumps(valid_config())
            env["KREA2_STATE_ACCOUNT_URL"] = "https://storage.example"
            script = """import function_app
assert function_app.load_function_config()['vms'][0]['name'] == 'vm-one'
assert function_app._blob_storage_settings()[0] == 'https://storage.example'
routes = [b.get_dict_repr().get('route') for f in function_app.app.get_functions() for b in f.get_bindings()]
assert 'v1/vms/{name}/services/{service}' in routes
assert 'v1/vms/{name}/services' in routes
"""
            subprocess.run(
                [sys.executable, "-c", script], cwd=package, env=env, check=True
            )
            text = (package / "function_app.py").read_text()
            self.assertIn("%KREA2_MONITOR_SCHEDULE%", text)
            self.assertNotIn("IMAGO_MONITOR_CONFIG_JSON", text)

    def test_package_refuses_nonempty_destination(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            Path(temp, "existing").touch()
            result = subprocess.run(
                [sys.executable, str(root / "infra/package_legacy_function.py"), temp],
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
