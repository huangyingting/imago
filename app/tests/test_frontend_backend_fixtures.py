"""Frontend tests consume the per-model presets the server publishes."""

from __future__ import annotations

import importlib.util
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "export_backend_fixtures.py"


def test_frontend_backend_fixture_matches_server_presets():
    spec = importlib.util.spec_from_file_location("export_backend_fixtures", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.FIXTURE.read_text(encoding="utf-8") == module.render(), (
        "frontend/tests/fixtures/model-backends.json is stale; run "
        "`.venv/bin/python tools/export_backend_fixtures.py` from app/"
    )
