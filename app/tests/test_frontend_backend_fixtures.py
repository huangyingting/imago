"""Frontend tests consume the per-model presets, request bounds and default
recipe the server publishes."""

from __future__ import annotations

import importlib.util
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "export_backend_fixtures.py"


def _tool():
    spec = importlib.util.spec_from_file_location("export_backend_fixtures", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_frontend_backend_fixture_matches_server_presets():
    module = _tool()
    assert module.FIXTURE.read_text(encoding="utf-8") == module.render(), (
        "frontend/tests/fixtures/model-backends.json is stale; run "
        "`.venv/bin/python tools/export_backend_fixtures.py` from app/"
    )


def test_frontend_limits_fixture_matches_server_bounds():
    module = _tool()
    assert module.LIMITS_FIXTURE.read_text(encoding="utf-8") == module.render_limits(), (
        "frontend/tests/fixtures/composer-limits.json is stale; run "
        "`.venv/bin/python tools/export_backend_fixtures.py` from app/"
    )


def test_frontend_defaults_fixture_matches_server_defaults():
    module = _tool()
    assert module.DEFAULTS_FIXTURE.read_text(encoding="utf-8") == module.render_defaults(), (
        "frontend/tests/fixtures/generation-defaults.json is stale; run "
        "`.venv/bin/python tools/export_backend_fixtures.py` from app/"
    )


def test_frontend_options_fixture_matches_server_options():
    module = _tool()
    assert module.OPTIONS_FIXTURE.read_text(encoding="utf-8") == module.render_options(), (
        "frontend/tests/fixtures/composer-options.json is stale; run "
        "`.venv/bin/python tools/export_backend_fixtures.py` from app/"
    )


def test_frontend_workflow_catalog_fixture_matches_server_catalog():
    module = _tool()
    assert module.WORKFLOW_CATALOG_FIXTURE.read_text(encoding="utf-8") == module.render_workflow_catalog(), (
        "frontend/tests/fixtures/workflow-catalog.json is stale; run "
        "`.venv/bin/python tools/export_backend_fixtures.py` from app/"
    )
