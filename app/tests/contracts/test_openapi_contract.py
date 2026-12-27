"""Verify the OpenAPI 3.1 contract matches the live ASGI routes and endpoint."""

from __future__ import annotations

import json
from http import HTTPStatus
from pathlib import Path
from urllib.request import Request, urlopen

from imago.api.app import ALL_ROUTES
from imago.api.schemas import build_openapi_document
from imago.http_api import HttpApiServer
from imago.image_catalog import ImageCatalog
from imago.runtime_status import RuntimeStatus
from gallery_layout import catalog_for

OPENAPI_PATH = Path(__file__).resolve().parents[2] / "backend" / "imago" / "openapi.json"


def test_all_routes_have_unique_openapi_operations():
    seen: set[tuple[str, str]] = set()
    for route in ALL_ROUTES:
        key = (route.method, route.openapi_path)
        assert key not in seen, f"duplicate route operation: {key}"
        seen.add(key)


def test_packaged_openapi_schema_matches_live_routes():
    assert OPENAPI_PATH.is_file(), "run tools/export_openapi.py to generate openapi.json"
    expected = build_openapi_document(ALL_ROUTES)
    packaged = json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))
    assert packaged == expected
    assert packaged["openapi"] == "3.1.0"
    for route in ALL_ROUTES:
        path_item = packaged["paths"].get(route.openapi_path)
        assert path_item is not None, f"missing path in openapi.json: {route.openapi_path}"
        assert route.method.lower() in path_item


def test_http_api_serves_live_openapi_with_etag_revalidation(tmp_path):
    runtime = RuntimeStatus("source")
    runtime.ready()
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")

    with HttpApiServer("127.0.0.1", 0, catalog, runtime) as server:
        host, port = server.address
        url = f"http://{host}:{port}/openapi.json"
        with urlopen(url, timeout=5) as resp:
            assert resp.status == HTTPStatus.OK
            etag = resp.headers["ETag"]
            assert etag
            payload = json.loads(resp.read())

        assert payload == build_openapi_document(ALL_ROUTES)

        req = Request(url, headers={"If-None-Match": etag})
        try:
            urlopen(req, timeout=5)
            raise AssertionError("expected 304 Not Modified")
        except Exception as exc:
            assert getattr(exc, "code", None) == HTTPStatus.NOT_MODIFIED
