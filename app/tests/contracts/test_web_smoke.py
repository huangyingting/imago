"""Load the built Studio bundle in a real headless browser.

Unit tests exercise the frontend source and ``curl`` fetches identity-encoded
assets, so neither notices a bundle that breaks only in browsers (e.g. a gzip
sidecar holding unresolved Vite markers blanked the UI fleet-wide). Skipped
when no headless Chromium is installed; set ``IMAGO_CHROMIUM`` to override.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

from imago.http_api import HttpApiServer
from imago.image_catalog import ImageCatalog
from imago.runtime_status import RuntimeStatus
from imago.jobs import SubmittedJobQueue
from imago.workflow_config import WorkflowConfig
from gallery_layout import catalog_for


def _chromium() -> str | None:
    configured = os.environ.get("IMAGO_CHROMIUM")
    if configured:
        return configured if Path(configured).is_file() else None
    cache = Path.home() / ".cache" / "ms-playwright"
    candidates = sorted(
        cache.glob("chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell"),
        reverse=True,
    )
    return str(candidates[0]) if candidates else None


CHROMIUM = _chromium()


@pytest.mark.skipif(CHROMIUM is None, reason="headless Chromium is not installed")
def test_built_studio_renders_without_script_errors(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    config = WorkflowConfig(
        output_dir=str(tmp_path / "media" / "workspaces" / "owner" / "batch"),
        job_output_dir=str(tmp_path / "media" / "workspaces" / "owner" / "create"),
    )
    with (
        SubmittedJobQueue(tmp_path / "state") as jobs,
        HttpApiServer("127.0.0.1", 0, catalog, runtime, jobs, config) as server,
    ):
        host, port = server.address
        result = subprocess.run(
            [
                CHROMIUM, "--no-sandbox", "--disable-gpu", "--headless",
                "--enable-logging=stderr", "--v=0", "--timeout=8000",
                f"--user-data-dir={tmp_path / 'profile'}",
                "--dump-dom", f"http://{host}:{port}/",
            ],
            capture_output=True, text=True, timeout=90, check=False,
        )
    script_errors = [
        line for line in result.stderr.splitlines()
        if "CONSOLE" in line and re.search(r"Uncaught|ReferenceError|SyntaxError|TypeError", line)
    ]
    assert not script_errors, "\n".join(script_errors)
    # The browser requests gzip, so this also exercises the sidecar assets.
    assert 'class="app-shell app-shell--' in result.stdout, result.stdout[:2000]
