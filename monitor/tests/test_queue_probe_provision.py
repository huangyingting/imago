from __future__ import annotations

import base64
import contextlib
import importlib.util
import io
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "queue_probe_provision", ROOT / "queue_stop/provision_guest.py"
)
provision = importlib.util.module_from_spec(spec)
spec.loader.exec_module(provision)


def public_key(byte: int = 1) -> str:
    raw = (
        struct.pack(">I", 11)
        + b"ssh-ed25519"
        + struct.pack(">I", 32)
        + bytes([byte]) * 32
    )
    return "ssh-ed25519 " + base64.b64encode(raw).decode() + " test"


class QueueProbeProvisionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.home = self.root / "home"
        self.home.mkdir()
        self.ssh = self.home / ".ssh"
        self.ssh.mkdir(mode=0o700)
        self.proof = self.root / "proof"
        self.hostkey = self.root / "host.pub"
        self.hostkey.write_text(public_key(2))
        self.account = SimpleNamespace(
            pw_dir=str(self.home), pw_uid=os.getuid(), pw_gid=os.getgid()
        )
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(provision, "PROOF", self.proof))
        self.stack.enter_context(patch.object(provision, "HOST_KEY", self.hostkey))
        self.stack.enter_context(
            patch.object(provision, "BACKUPS", self.root / "backups")
        )
        self.getpwnam = self.stack.enter_context(
            patch.object(provision.pwd, "getpwnam", return_value=self.account)
        )
        self.stack.enter_context(
            patch.object(provision.socket, "gethostname", return_value="VM1")
        )

    def install(self, key=None):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            provision.install(
                key or public_key(),
                b'print("read-only")\n',
                "VM1",
                "admin",
                trusted_uid=os.getuid(),
            )
        self.getpwnam.assert_called_with("admin")
        return out.getvalue()

    def test_installs_restricted_key_idempotently_without_changing_other_keys(self):
        auth = self.ssh / "authorized_keys"
        auth.write_text("existing key\n")
        auth.chmod(0o600)
        result = self.install()
        first = auth.read_text()
        self.install()
        self.assertEqual(auth.read_text(), first)
        self.assertTrue(first.startswith("existing key\n"))
        self.assertIn('restrict,command="/usr/bin/python3 ', first)
        self.assertIn("imago-queue-stop-v1", first)
        self.assertEqual(self.proof.read_bytes(), b'print("read-only")\n')
        self.assertEqual(self.proof.stat().st_mode & 0o777, 0o755)
        backups = list((self.root / "backups").glob("authorized-keys-*"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_text(), "existing key\n")
        payload = json.loads(result.split("IMAGO_QUEUE_PROBE_READY ", 1)[1])
        self.assertEqual(payload["hostname"], "VM1")

    def test_reinstall_replaces_an_earlier_proof_revision(self):
        self.install()
        auth = self.ssh / "authorized_keys"
        before = auth.read_bytes()
        with contextlib.redirect_stdout(io.StringIO()):
            provision.install(
                public_key(), b'print("revised")\n', "VM1", "admin",
                trusted_uid=os.getuid(),
            )
        self.assertEqual(self.proof.read_bytes(), b'print("revised")\n')
        self.assertEqual(self.proof.stat().st_mode & 0o777, 0o755)
        self.assertEqual(auth.read_bytes(), before)

    def test_failed_reinstall_restores_the_previous_proof(self):
        self.install()
        with (
            patch.object(
                provision.socket, "gethostname",
                side_effect=["VM1", RuntimeError("late failure")],
            ),
            self.assertRaisesRegex(RuntimeError, "late failure"),
        ):
            provision.install(
                public_key(), b'print("revised")\n', "VM1", "admin",
                trusted_uid=os.getuid(),
            )
        self.assertEqual(self.proof.read_bytes(), b'print("read-only")\n')

    def test_conflicting_managed_key_is_not_replaced(self):
        self.install()
        auth = self.ssh / "authorized_keys"
        before = auth.read_bytes()
        with self.assertRaisesRegex(RuntimeError, "different queue-stop key"):
            self.install(public_key(3))
        self.assertEqual(auth.read_bytes(), before)

    def test_symlinked_authorized_keys_is_not_followed(self):
        outside = self.root / "outside"
        outside.write_text("untouched")
        (self.ssh / "authorized_keys").symlink_to(outside)
        with self.assertRaisesRegex(RuntimeError, "symlinked authorized_keys"):
            self.install()
        self.assertEqual(outside.read_text(), "untouched")
        self.assertFalse(self.proof.exists())

    def test_invalid_key_and_hostname_are_rejected(self):
        with self.assertRaises(ValueError):
            provision.validate_key("ssh-ed25519 invalid")
        with self.assertRaisesRegex(RuntimeError, "hostname"):
            provision.install(
                public_key(), b"proof", "OTHER", "admin", trusted_uid=os.getuid()
            )
        with self.assertRaisesRegex(ValueError, "account"):
            provision.install(
                public_key(), b"proof", "VM1", "bad;user", trusted_uid=os.getuid()
            )
        self.assertFalse(self.proof.exists())


if __name__ == "__main__":
    unittest.main()


class QueueProbeBuilderTests(unittest.TestCase):
    def test_build_rejects_untrusted_names_and_key_options(self):
        builder_path = ROOT / "infra/build_queue_probe_install.py"
        spec = importlib.util.spec_from_file_location(
            "queue_probe_builder_test", builder_path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        script = module.build(public_key(), "VM-A", "admin")
        self.assertIn("IMAGO_QUEUE_EXPECTED_HOST=VM-A", script)
        self.assertIn("IMAGO_QUEUE_SSH_USER=admin", script)
        self.assertNotIn("private-key", script)
        with self.assertRaises(ValueError):
            module.build(public_key(), "VM-A;reboot", "admin")
        with self.assertRaises(ValueError):
            module.build(public_key(), "VM-A", "admin;reboot")
        with self.assertRaises(ValueError):
            module.build('command="bad" ' + public_key(), "VM-A", "admin")

    def test_azure_result_requires_explicit_success_and_matching_host(self):
        path = ROOT / "infra/read_queue_probe_result.py"
        spec = importlib.util.spec_from_file_location("queue_probe_result_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        key = " ".join(public_key(2).split()[:2])
        data = {
            "value": [
                {
                    "message": "Enable succeeded:\n[stdout]\nIMAGO_QUEUE_PROBE_READY "
                    + json.dumps({"hostname": "VM-A", "host_key": key})
                    + "\n[stderr]\n"
                }
            ]
        }
        self.assertEqual(module.parse(data, "VM-A")["host_key"], key)
        with self.assertRaisesRegex(ValueError, "hostname"):
            module.parse(data, "VM-B")
        with self.assertRaisesRegex(ValueError, "confirm"):
            module.parse({"value": []}, "VM-A")
