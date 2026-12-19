#!/usr/bin/env python3
"""Validate Azure RunCommand output and emit only a public SSH host key."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def parse(data: dict, expected: str) -> dict:
    messages = [
        x.get("message", "") for x in data.get("value", []) if isinstance(x, dict)
    ]
    marker = "IMAGO_QUEUE_PROBE_READY "
    found = [
        line.split(marker, 1)[1]
        for message in messages
        for line in message.splitlines()
        if marker in line
    ]
    if len(found) != 1:
        raise ValueError("Guest installer did not confirm success")
    result = json.loads(found[0])
    if result.get("hostname", "").casefold() != expected.casefold():
        raise ValueError("Guest hostname does not match the requested VM")
    key = result.get("host_key", "")
    if not re.fullmatch(r"ssh-ed25519 [A-Za-z0-9+/]+={0,2}", key):
        raise ValueError("Guest host key is invalid")
    return {"vm": expected, "host_key": key}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vm", required=True)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    print(
        "IMAGO_QUEUE_HOST_KEY "
        + json.dumps(parse(json.loads(args.input.read_text()), args.vm))
    )


if __name__ == "__main__":
    main()
