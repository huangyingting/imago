from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WATCHER = """from __future__ import annotations
import sys
from pathlib import Path
import yaml
CONFIG = Path('/unused')
def validate_name(name): return name

def function_inventory(data):
    inventory = {}
    for vm in data:
        name = vm['name']
        if "krea2pipe" in (vm.get("services") or []):
            inventory[name] = vm
    return inventory

def local_inventory(path: Path = CONFIG) -> dict:
    raise RuntimeError('old implementation')

def vm_block(text, name):
    return 'original sentinel'
"""


class LegacyLocalPackageTests(unittest.TestCase):
    def test_package_preserves_identity_cache_and_adapts_only_watcher_inventory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            watcher = root / "old.py"
            watcher.write_text(WATCHER)
            target = root / "package"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "infra/package_legacy_local.py"),
                    str(target),
                    "--legacy-watcher",
                    str(watcher),
                ],
                check=True,
            )
            azure = (target / "azure_client.py").read_text()
            self.assertIn("krea2-monitor-{cred_name}", azure)
            self.assertIn('".krea2-monitor"', azure)
            watch_text = (target / "queue_stop/watch.py").read_text()
            self.assertIn("return 'original sentinel'", watch_text)
            self.assertIn('vm.get("monitor_service", True)', watch_text)
            controls = root / "control.json"
            controls.write_text(json.dumps({"schema_version": 1, "vms": {}}))
            config = root / "config.yaml"
            config.write_text(
                "global:\n  service_name: krea2pipe\n  control_file: "
                + str(controls)
                + "\nvms:\n  - name: VM08\n    subscription_id: sub\n    resource_group: rg\n    vm_name: vm\n"
            )
            spec = importlib.util.spec_from_file_location(
                "legacy_watch_test", target / "queue_stop/watch.py"
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.assertIn("VM08", module.local_inventory(config))
            key = "azure:/subscriptions/sub/resourceGroups/rg/providers/Microsoft.Compute/virtualMachines/vm"
            controls.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "vms": {
                            key: {
                                "mode": "managed",
                                "desired_power": None,
                                "reason": None,
                                "generation": 1,
                                "requested_at": "2026-12-18T00:00:00Z",
                                "requested_by": "test",
                                "service_overrides": {"krea2pipe": False},
                            }
                        },
                    }
                )
            )
            self.assertNotIn("VM08", module.local_inventory(config))
            self.assertEqual(module.vm_block("", ""), "original sentinel")

    def test_unknown_legacy_watcher_is_not_rewritten(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            watcher = root / "old.py"
            watcher.write_text("unexpected")
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "infra/package_legacy_local.py"),
                    str(root / "out"),
                    "--legacy-watcher",
                    str(watcher),
                ],
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)

    def test_packaged_watcher_switches_the_legacy_function_url(self):
        from infra.package_legacy_local import adapted_watcher

        source = WATCHER.replace("CONFIG = Path('/unused')",
                                 "CONFIG = Path('/unused')\nFUNCTION_URL = 'https://krea2-monitor.azurewebsites.net/api/v1/vms'")
        updated = adapted_watcher(source)
        self.assertIn("https://<function-app>.azurewebsites.net/api/v1/vms", updated)
        self.assertNotIn("https://krea2-monitor.azurewebsites.net/api/v1/vms", updated)
        multiline = source.replace('if "krea2pipe" in (vm.get("services") or []):',
                                   'if automatic or vm.get("monitor_service", True) and "krea2pipe" in (\n            vm.get("services") or []\n        ):')
        self.assertIn("https://<function-app>.azurewebsites.net/api/v1/vms", adapted_watcher(multiline))


if __name__ == "__main__":
    unittest.main()
