"""Integrity checks over the built Studio bundle that ships in the backend."""

from __future__ import annotations

import gzip
import re
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "backend" / "imago" / "web"
ASSETS = WEB / "assets"


def test_gzip_sidecars_match_their_originals():
    # Browsers that accept gzip receive the sidecar; a stale or pre-finalized
    # sidecar (e.g. with unreplaced Vite preload markers) blanks the UI while
    # identity-encoded requests still look healthy.
    sidecars = sorted(ASSETS.glob("*.gz"))
    assert sidecars
    for sidecar in sidecars:
        original = sidecar.with_suffix("")
        assert original.is_file(), f"{sidecar.name} has no original"
        assert gzip.decompress(sidecar.read_bytes()) == original.read_bytes(), sidecar.name


def test_shipped_javascript_has_no_unresolved_build_markers():
    for path in ASSETS.glob("*.js"):
        assert "__VITE_PRELOAD__" not in path.read_text(encoding="utf-8"), path.name


def test_index_references_existing_assets():
    index = (WEB / "index.html").read_text(encoding="utf-8")
    referenced = re.findall(r'(?:src|href)="/(assets/[^"]+)"', index)
    assert referenced
    for relative in referenced:
        assert (WEB / relative).is_file(), relative
