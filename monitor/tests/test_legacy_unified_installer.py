from __future__ import annotations

import importlib.util
import socket
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "infra/install_legacy_unified.py"
spec = importlib.util.spec_from_file_location("install_legacy_unified_test", SCRIPT)
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


class LegacyUnifiedInstallerTests(unittest.TestCase):
    def test_gateway_socket_readiness(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "gateway.sock"
            with self.assertRaises(TimeoutError):
                installer.wait_for_socket(path, timeout=0)
            with socket.socket(socket.AF_UNIX) as server:
                server.bind(str(path))
                installer.wait_for_socket(path, timeout=1)

    def test_candidate_config_changes_only_control_path(self):
        original = "global:\n  state_file: /state\nvms:\n  - name: A\n"
        updated = installer.candidate_config(original, "/private/control.json")
        self.assertIn("  control_file: /private/control.json\n", updated)
        self.assertIn("  - name: A\n", updated)
        with self.assertRaisesRegex(ValueError, "already configured"):
            installer.candidate_config(updated, "/other")

    def test_upgrade_requires_the_existing_control_path_without_rewriting(self):
        original = "global:\n  state_file: /state\n  control_file: /private/control.json\nvms: []\n"
        self.assertEqual(installer.upgrade_config(original, "/private/control.json"), original)
        with self.assertRaisesRegex(ValueError, "does not match"):
            installer.upgrade_config(original, "/other")

    def test_atomic_install_preserves_existing_permissions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            target = root / "target"
            source.write_text("replacement")
            target.write_text("original")
            target.chmod(0o640)
            before = target.stat()
            installer.atomic_install(source, target, before)
            self.assertEqual(target.read_text(), "replacement")
            self.assertEqual(target.stat().st_mode & 0o777, 0o640)
            self.assertEqual(target.stat().st_uid, before.st_uid)
            self.assertEqual(target.stat().st_gid, before.st_gid)


if __name__ == "__main__":
    unittest.main()
