"""Install a single forced-command, read-only queue proof SSH key."""

from __future__ import annotations

import base64
import fcntl
import json
import os
import pwd
import re
import socket
import stat
import struct
import tempfile
from pathlib import Path

MARKER = "imago-queue-stop-v1"
PROOF = Path("/usr/local/libexec/imago-queue-stop-proof-v1")
HOST_KEY = Path("/etc/ssh/ssh_host_ed25519_key.pub")
BACKUPS = Path("/var/backups/imago-queue-stop")


def validate_key(value: str) -> str:
    parts = value.strip().split()
    if len(parts) not in (2, 3) or parts[0] != "ssh-ed25519":
        raise ValueError("Expected one Ed25519 public key")
    if not re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", parts[1]):
        raise ValueError("Invalid public key encoding")
    raw = base64.b64decode(parts[1], validate=True)
    if (
        len(raw) != 51
        or struct.unpack(">I", raw[:4])[0] != 11
        or raw[4:15] != b"ssh-ed25519"
        or struct.unpack(">I", raw[15:19])[0] != 32
    ):
        raise ValueError("Invalid Ed25519 public key payload")
    return "ssh-ed25519 " + parts[1]


def write_proof(proof: bytes) -> None:
    """Atomically install the root-owned proof program, replacing any
    earlier revision."""
    fd, temporary = tempfile.mkstemp(prefix=".imago-queue-proof-", dir=PROOF.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            os.fchmod(f.fileno(), 0o755)
            f.write(proof)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, PROOF)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def install(
    key: str,
    proof: bytes,
    expected_host: str,
    user: str,
    *,
    trusted_uid: int = 0,
) -> None:
    if os.geteuid() != trusted_uid:
        raise RuntimeError("Installer must run as root")
    if socket.gethostname().casefold() != expected_host.casefold():
        raise RuntimeError("Guest hostname does not match the target")
    key = validate_key(key)
    if not proof or len(proof) > 20000:
        raise ValueError("Invalid proof program")
    host_key = validate_key(HOST_KEY.read_text(encoding="ascii"))
    if not re.fullmatch(r"[a-z_][a-z0-9_-]{0,31}", user):
        raise ValueError("Invalid SSH account name")
    account = pwd.getpwnam(user)
    directory = Path(account.pw_dir) / ".ssh"
    if directory.is_symlink():
        raise RuntimeError("Refusing symlinked SSH directory")
    if not directory.exists():
        directory.mkdir(mode=0o700)
        os.chown(directory, account.pw_uid, account.pw_gid)
    st = directory.stat()
    if st.st_uid != account.pw_uid or stat.S_IMODE(st.st_mode) & 0o022:
        raise RuntimeError("SSH directory has unexpected owner or permissions")
    parent = PROOF.parent.stat()
    if parent.st_uid != trusted_uid or stat.S_IMODE(parent.st_mode) & 0o022:
        raise RuntimeError("Proof directory is not protected")
    auth = directory / "authorized_keys"
    lock = os.open(
        directory / ".imago-queue-stop.lock",
        os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
        0o600,
    )
    created_proof = False
    previous_proof: bytes | None = None
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if auth.is_symlink():
            raise RuntimeError("Refusing symlinked authorized_keys")
        original = auth.read_bytes() if auth.exists() else b""
        original_stat = auth.stat() if auth.exists() else None
        if original_stat and (
            original_stat.st_uid != account.pw_uid
            or stat.S_IMODE(original_stat.st_mode) & 0o022
        ):
            raise RuntimeError("authorized_keys has unexpected owner or permissions")
        line = (
            'restrict,command="/usr/bin/python3 '
            + str(PROOF)
            + '" '
            + key
            + " "
            + MARKER
        ).encode()
        existing = [
            row
            for row in original.splitlines()
            if row.rstrip().endswith(MARKER.encode())
        ]
        if existing and existing != [line]:
            raise RuntimeError("A different queue-stop key is already installed")
        if PROOF.is_symlink():
            raise RuntimeError("Refusing symlinked proof program")
        if PROOF.exists():
            mode = PROOF.stat()
            if mode.st_uid != trusted_uid or stat.S_IMODE(mode.st_mode) & 0o022:
                raise RuntimeError("Existing proof program is not protected")
            current = PROOF.read_bytes()
            if current != proof:
                write_proof(proof)
                previous_proof = current
        else:
            write_proof(proof)
            created_proof = True
        if not existing:
            if BACKUPS.is_symlink():
                raise RuntimeError("Refusing symlinked backup directory")
            BACKUPS.mkdir(mode=0o700, parents=True, exist_ok=True)
            backup_stat = BACKUPS.stat()
            if (
                backup_stat.st_uid != trusted_uid
                or stat.S_IMODE(backup_stat.st_mode) & 0o077
            ):
                raise RuntimeError("Backup directory is not protected")
            backup_fd, _ = tempfile.mkstemp(prefix="authorized-keys-", dir=BACKUPS)
            with os.fdopen(backup_fd, "wb") as backup:
                os.fchmod(backup.fileno(), 0o600)
                backup.write(original)
                backup.flush()
                os.fsync(backup.fileno())
            updated = (
                original
                + (b"\n" if original and not original.endswith(b"\n") else b"")
                + line
                + b"\n"
            )
            fd, temporary = tempfile.mkstemp(prefix=".authorized-queue-", dir=directory)
            try:
                with os.fdopen(fd, "wb") as f:
                    os.fchmod(
                        f.fileno(),
                        stat.S_IMODE(original_stat.st_mode) if original_stat else 0o600,
                    )
                    os.fchown(
                        f.fileno(),
                        account.pw_uid,
                        original_stat.st_gid if original_stat else account.pw_gid,
                    )
                    f.write(updated)
                    f.flush()
                    os.fsync(f.fileno())
                current = auth.read_bytes() if auth.exists() else b""
                if current != original:
                    raise RuntimeError("authorized_keys changed concurrently")
                os.replace(temporary, auth)
                parentfd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(parentfd)
                finally:
                    os.close(parentfd)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        print(
            "IMAGO_QUEUE_PROBE_READY "
            + json.dumps({"hostname": socket.gethostname(), "host_key": host_key})
        )
    except BaseException:
        if created_proof:
            PROOF.unlink(missing_ok=True)
        elif previous_proof is not None:
            write_proof(previous_proof)
        raise
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        os.close(lock)


if __name__ == "__main__":
    install(
        base64.b64decode(os.environ["IMAGO_QUEUE_PUBLIC_KEY"]).decode("ascii"),
        base64.b64decode(os.environ["IMAGO_QUEUE_PROOF"]),
        os.environ["IMAGO_QUEUE_EXPECTED_HOST"],
        os.environ["IMAGO_QUEUE_SSH_USER"],
    )
