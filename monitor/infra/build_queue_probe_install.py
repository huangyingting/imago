#!/usr/bin/env python3
"""Create a fixed guest installer for one VM and one public SSH key."""

from __future__ import annotations

import argparse
import base64
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "queue_stop"))
from provision_guest import validate_key
from watch import REMOTE_PROBE


def build(public_key: str, name: str, user: str) -> str:
    if not re.fullmatch(r"[A-Z][A-Z0-9-]{0,62}", name):
        raise ValueError("Invalid expected VM name")
    if not re.fullmatch(r"[a-z_][a-z0-9_-]{0,31}", user):
        raise ValueError("Invalid SSH account name")
    key = validate_key(public_key)
    proof = (REMOTE_PROBE + "\n").encode("utf-8")
    installer = (ROOT / "queue_stop/provision_guest.py").read_text(encoding="utf-8")
    return (
        "#!/bin/sh\nset -eu\n"
        "export IMAGO_QUEUE_PUBLIC_KEY="
        + base64.b64encode(key.encode()).decode()
        + "\n"
        "export IMAGO_QUEUE_PROOF=" + base64.b64encode(proof).decode() + "\n"
        "export IMAGO_QUEUE_EXPECTED_HOST=" + name + "\n"
        "export IMAGO_QUEUE_SSH_USER=" + user + "\n"
        "/usr/bin/python3 - <<'IMAGO_QUEUE_INSTALLER'\n"
        + installer
        + "\nIMAGO_QUEUE_INSTALLER\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-key", required=True)
    parser.add_argument("--vm", required=True)
    parser.add_argument(
        "--user", required=True, help="guest account that receives the probe key"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        build(args.public_key, args.vm, args.user), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
