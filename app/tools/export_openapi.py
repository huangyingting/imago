"""Export the packaged OpenAPI 3.1.0 schema from the live ASGI route table.

Run after changing API routes or Pydantic schemas:

    cd app && .venv/bin/python tools/export_openapi.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
OPENAPI_PATH = APP / "backend" / "imago" / "openapi.json"


def render_openapi() -> str:
    sys.path.insert(0, str(APP / "backend"))
    from imago.api.app import ALL_ROUTES
    from imago.api.schemas import build_openapi_document

    doc = build_openapi_document(ALL_ROUTES)
    return json.dumps(doc, indent=2, ensure_ascii=False, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that backend/imago/openapi.json matches the live routes.",
    )
    args = parser.parse_args(argv)
    rendered = render_openapi()
    if args.check:
        if not OPENAPI_PATH.is_file() or OPENAPI_PATH.read_text(encoding="utf-8") != rendered:
            sys.stderr.write(
                f"{OPENAPI_PATH} is out of date. Run: cd app && .venv/bin/python tools/export_openapi.py\n"
            )
            return 1
        return 0
    OPENAPI_PATH.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
