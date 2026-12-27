"""Local monitoring and generated-image management API."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
import json
import zipfile
import os
import re
import socket
import sqlite3
import threading
from http.client import HTTPConnection, IncompleteRead, RemoteDisconnected
from http import HTTPStatus
from pathlib import Path
from urllib.parse import urlencode
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
import torch
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from safetensors.torch import save_file
from model_fixtures import write_krea2_checkpoint, write_krea2_lora, write_model_root

from imago import image_output
from imago.limits import (
    DEFAULT_REFERENCE_RESOLUTION,
    MAX_MODEL_ID_LENGTH,
    MAX_PROMPT_LENGTH,
    MAX_MULTILINE_PROMPT_BYTES,
    MAX_SAMPLING_STEPS,
    MAX_SEED,
    MAX_SEED_32,
    NEGATIVE_GUIDANCE_CFG,
)
from imago import limits as limits_module

from imago.backends.krea2_contract import bundled_asset
from imago.api.routes import images as http_images
from imago import composer_options, depth_estimation, http_api, image_catalog, job_requests, metadata
from imago.cli_options import build_config_parser
from imago.comparisons import COMPARISON_STORE_VERSION
from imago.comparison_runs import MAX_COMPARISON_RUNS
from imago.config import config_options, render_config_template
from imago.http_api import HttpApiServer, MAX_COMPARISON_REVIEW_REQUEST_BYTES, MAX_JOB_REQUEST_BYTES, UI_ROOT
from imago.image_catalog import ImageCatalog, ImageNotFoundError, InvalidImageRequest
from imago.runtime_status import RuntimeStatus
from imago.image_description import (
    ImageDescription,
    InvalidImageDescription,
)
from imago.identity_references import IdentityReferenceStore
from imago.jobs import SubmittedJobQueue
from imago.job_requests import JobEnhancement
from imago.recipes import RECIPE_STORE_VERSION, RecipeStore
from imago.workflow_config import WorkflowConfig
from imago.storage import layout
from gallery_layout import catalog_for, key_of, thumbnail_file


@pytest.fixture(autouse=True)
def _fresh_model_signatures(monkeypatch):
    """Tests change model files and read them back at once; the service
    may answer from a signature up to two seconds old."""
    monkeypatch.setattr(composer_options, "_SIGNATURE_TTL_SECONDS", 0.0)


def _original_recipe(store):
    return next(recipe for recipe in store.list() if recipe.recipe_id == store.original_recipe_id)


def _image(
    path: Path,
    size: tuple[int, int] = (1600, 800),
    *,
    manifest: bool = True,
    manifest_data: dict | None = None,
) -> dict | None:
    path.parent.mkdir(parents=True, exist_ok=True)
    info = PngInfo()
    generation_data = None
    if manifest:
        generation_data = manifest_data or {
            "schema": metadata.SCHEMA,
            "schema_version": metadata.SCHEMA_VERSION,
            "prompt": {"positive": "test prompt", "negative": ""},
            "image": {"width": size[0], "height": size[1]},
        }
        info.add_itxt(
            metadata.PNG_KEY,
            metadata.encode_manifest(generation_data),
            zip=True,
        )
    Image.new("RGB", size, "navy").save(path, pnginfo=info)
    return generation_data


def _request(
    base: str,
    path: str,
    *,
    method: str = "GET",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, str, bytes]:
    request = Request(
        base + path,
        data=data,
        headers=headers or {},
        method=method,
    )
    try:
        response = urlopen(request, timeout=5)
    except HTTPError as exc:
        return exc.code, exc.headers.get_content_type(), exc.read()
    with response:
        return (
            response.status,
            response.headers.get_content_type(),
            response.read(),
        )


@pytest.mark.parametrize(
    ("authority", "host", "port", "expected"),
    [
        ("127.0.0.1:8787", "127.0.0.1", 8787, True),
        ("[::1]:8787", "::1", 8787, True),
        ("[0:0:0:0:0:0:0:1]:8787", "::1", 8787, True),
        ("localhost:8787", "127.0.0.1", 8787, False),
        ("attacker.example:8787", "127.0.0.1", 8787, False),
        ("127.0.0.1:8788", "127.0.0.1", 8787, False),
        ("127.0.0.1", "127.0.0.1", 8787, False),
        (" 127.0.0.1:8787", "127.0.0.1", 8787, False),
        ("127.0.0.1:8787/path", "127.0.0.1", 8787, False),
    ],
)
def test_request_authority_must_match_bound_loopback(
    authority,
    host,
    port,
    expected,
):
    assert (
        http_api._matches_server_authority(authority, host, port)
        is expected
    )


def test_http_api_rejects_missing_foreign_and_duplicate_host_headers(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")

    with HttpApiServer("127.0.0.1", 0, catalog, runtime) as server:
        host, port = server.address
        accepted = f"{host}:{port}"
        cases = (
            # RFC 9112 framing violations rejected by the HTTP/1.1 parser (h11)
            ((), {HTTPStatus.BAD_REQUEST, HTTPStatus.MISDIRECTED_REQUEST}),
            ((accepted, accepted), {HTTPStatus.BAD_REQUEST, HTTPStatus.MISDIRECTED_REQUEST}),
            # Foreign authorities rejected by the ASGI Host guard (DNS rebinding)
            ((f"attacker.example:{port}",), {HTTPStatus.MISDIRECTED_REQUEST}),
            (("localhost:" + str(port),), {HTTPStatus.MISDIRECTED_REQUEST}),
        )
        for authorities, expected_statuses in cases:
            connection = HTTPConnection(host, port, timeout=5)
            connection.putrequest("GET", "/v1/images", skip_host=True)
            for authority in authorities:
                connection.putheader("Host", authority)
            connection.endheaders()
            response = connection.getresponse()
            assert response.status in expected_statuses
            response.read()
            connection.close()

        assert _request(
            f"http://{accepted}",
            "/v1/images",
        )[0] == HTTPStatus.OK


def test_image_catalog_lists_only_safe_supported_images(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    state = tmp_path / "state"
    first = output / "nested" / "first.png"
    second = output / "second.jpg"
    _image(first)
    Image.new("RGB", (640, 480), "red").save(second)
    _image(output / ".temporary.png")
    (output / "notes.txt").write_text("not an image")
    outside = tmp_path / "outside.png"
    _image(outside)
    (output / "escape.png").symlink_to(outside)

    catalog = catalog_for(output, state)
    records, cursor, _total = catalog.search()

    assert cursor is None
    assert {record.relative_path for record in records} == {
        "nested/first.png",
        "second.jpg",
    }
    assert all(len(record.image_id) == 32 for record in records)
    first_record = next(
        record for record in records if record.relative_path == "nested/first.png"
    )
    assert (first_record.width, first_record.height) == (1600, 800)
    payload = first_record.as_json()
    assert payload["urls"]["thumbnail"].endswith("/thumbnail")
    assert payload["urls"]["image"].endswith(
        f"?rev={first_record.revision}"
    )
    assert payload["revision"] == first_record.revision
    assert re.fullmatch(
        r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{9}\+00:00",
        payload["modified_at"],
    )
    assert payload["origin"] == "batch"


def test_image_catalog_separates_origins_and_areas(tmp_path):
    workspace = tmp_path / "media" / "workspaces" / "owner"
    idle_output = tmp_path / "media" / "system" / "idle"
    _image(workspace / "batch" / "same.png")
    _image(workspace / "create" / "same.png")
    _image(idle_output / "same.png")
    _image(workspace / "create" / "client-a" / "job.png")
    _image(workspace / "edits" / "session" / "edit.png")
    comparison = (
        workspace
        / "compare"
        / ("a" * 32)
        / "case"
        / "comparison.webp"
    )
    _image(comparison)
    # Directories that are not an origin, and other workspaces, are not shown.
    _image(workspace / "inputs" / "upload.png")
    _image(workspace / "unknown" / "stray.png")
    _image(tmp_path / "media" / "workspaces" / "other" / "create" / "theirs.png")

    catalog = catalog_for(workspace / "batch", tmp_path / "state")
    records, cursor, _total = catalog.search()

    assert cursor is None
    assert {(item.origin, item.relative_path) for item in records} == {
        ("batch", "same.png"),
        ("create", "same.png"),
        ("idle", "same.png"),
        ("create", "client-a/job.png"),
        ("edit", "session/edit.png"),
    }
    same = [item for item in records if item.relative_path == "same.png"]
    assert len({item.image_id for item in same}) == 3
    assert (
        catalog.resolve_key(key_of(catalog, workspace / "create" / "same.png")).origin
        == "create"
    )
    idle = catalog.resolve_key(key_of(catalog, idle_output / "same.png"))
    assert (idle.origin, idle.area) == ("idle", layout.SYSTEM_AREA)
    assert {
        item.relative_path
        for item in catalog.search(origin="idle")[0]
    } == {"same.png"}
    assert catalog.search(query="batch", origin="idle")[2] == 0
    resolved_comparison = catalog.resolve_key(key_of(catalog, comparison))
    assert resolved_comparison.origin == "compare"
    assert resolved_comparison.relative_path == f"{'a' * 32}/case/comparison.webp"
    assert catalog.get(resolved_comparison.image_id) == resolved_comparison
    assert resolved_comparison not in catalog.search(limit=200)[0]
    assert resolved_comparison not in catalog.search(query="comparison")[0]


def test_image_catalog_resolves_a_new_job_result_key(tmp_path):
    workspace = tmp_path / "media" / "workspaces" / "owner"
    catalog = catalog_for(workspace / "batch", tmp_path / "state")
    assert catalog.search()[0] == []
    result = workspace / "create" / "client-a" / "result.png"
    _image(result)

    record = catalog.resolve_key(key_of(catalog, result))

    assert record.origin == "create"
    assert record.relative_path == "client-a/result.png"
    assert record.key == "workspaces/owner/create/client-a/result.png"
    with pytest.raises(InvalidImageRequest, match="non-empty store key"):
        catalog.resolve_key("")
    with pytest.raises(ImageNotFoundError, match="not found"):
        catalog.resolve_key("workspaces/owner/inputs/result.png")
    with pytest.raises(ImageNotFoundError):
        catalog.resolve_key("workspaces/owner/create/client-a/missing.png")


def test_image_catalog_rejects_overlapping_areas(tmp_path):
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    with pytest.raises(ValueError, match="overlap"):
        ImageCatalog(
            catalog.blob_store,
            state_dir=tmp_path / "state",
            areas=("workspaces/", layout.workspace_area("owner")),
        )


def test_image_catalog_paginates_with_stable_opaque_cursors(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    for index in range(3):
        path = output / f"{index}.png"
        _image(path, (32, 32))
        path.touch()

    catalog = catalog_for(output, tmp_path / "state")
    first, cursor, _total = catalog.search(limit=2)
    second, final_cursor, _total = catalog.search(limit=2, cursor=cursor)

    assert len(first) == 2
    assert cursor == first[-1].image_id
    assert len(second) == 1
    assert final_cursor is None
    assert not ({item.image_id for item in first} & {item.image_id for item in second})
    try:
        catalog.search(cursor="not-an-id")
    except InvalidImageRequest as exc:
        assert "cursor is invalid" in str(exc)
    else:
        raise AssertionError("invalid cursor was accepted")


def test_image_catalog_searches_unloaded_metadata_and_filters_origin(tmp_path):
    workspace = tmp_path / "media" / "workspaces" / "owner"
    source_output = workspace / "batch"
    job_output = workspace / "create"

    def manifest(prompt: str, model: str) -> dict:
        return {
            "schema": metadata.SCHEMA,
            "schema_version": metadata.SCHEMA_VERSION,
            "prompt": {"positive": prompt, "negative": "watermark"},
            "models": {"diffusion": model},
            "image": {"width": 1024, "height": 1024},
        }

    amber = source_output / "collections" / "amber-city.png"
    _image(
        amber,
        manifest_data=manifest(
            "Amber city at a quiet dawn",
            "dream-v2.safetensors",
        ),
    )
    _image(
        source_output / "filename-special.png",
        manifest=False,
    )
    _image(
        job_output / "clients" / "portrait.png",
        manifest_data=manifest(
            "Amber editorial portrait",
            "portrait-v4.safetensors",
        ),
    )
    catalog = catalog_for(
        source_output,
        tmp_path / "state",
        job_output,
    )

    prompt_results, cursor, total = catalog.search(query="quiet dawn")
    assert cursor is None
    assert total == 1
    assert [record.relative_path for record in prompt_results] == [
        "collections/amber-city.png"
    ]

    model_results, _cursor, total = catalog.search(query="DREAM-V2")
    assert total == 1
    assert [record.key for record in model_results] == [key_of(catalog, amber)]

    path_results, _cursor, total = catalog.search(
        query="filename special",
        origin="batch",
    )
    assert total == 1
    assert [record.relative_path for record in path_results] == [
        "filename-special.png"
    ]

    first, cursor, total = catalog.search(query="amber", limit=1)
    second, final_cursor, second_total = catalog.search(
        query="amber",
        limit=1,
        cursor=cursor,
    )
    assert len(first) == len(second) == 1
    assert cursor == first[0].image_id
    assert final_cursor is None
    assert total == second_total == 2
    assert {first[0].origin, second[0].origin} == {"batch", "create"}


def test_image_search_cache_tracks_replaced_revisions(tmp_path, monkeypatch):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    path = output / "generated.png"

    def write(prompt: str) -> None:
        _image(
            path,
            manifest_data={
                "schema": metadata.SCHEMA,
                "schema_version": metadata.SCHEMA_VERSION,
                "prompt": {"positive": prompt, "negative": ""},
                "image": {"width": 1600, "height": 800},
            },
        )

    write("old lighthouse")
    catalog = catalog_for(output, tmp_path / "state")
    reads: list[tuple[int, int]] = []
    original_read = metadata.manifest_from_image

    def track_read(image):
        reads.append(image.size)
        return original_read(image)

    monkeypatch.setattr(
        "imago.image_catalog.manifest_from_image",
        track_read,
    )
    assert catalog.search(query="old lighthouse")[2] == 1
    assert catalog.search(query="missing observatory")[2] == 0
    assert reads == [(1600, 800)]

    write("new observatory")
    catalog.reconcile()

    assert catalog.search(query="old lighthouse")[2] == 0
    assert catalog.search(query="new observatory")[2] == 1
    assert reads == [(1600, 800), (1600, 800)]


def test_image_catalog_rejects_invalid_search_filters(tmp_path):
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")

    with pytest.raises(InvalidImageRequest, match="at most 256"):
        catalog.search(query="x" * 257)
    with pytest.raises(InvalidImageRequest, match="origin must be one of: batch, create, edit, idle"):
        catalog.search(origin="external")
    # Comparison results have their own page, not a gallery filter.
    with pytest.raises(InvalidImageRequest, match="origin must be one of"):
        catalog.search(origin="compare")


def test_image_catalog_builds_bounded_cached_thumbnails(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    _image(output / "wide.png", (2400, 1200))
    catalog = catalog_for(output, tmp_path / "state")
    record = catalog.search()[0][0]

    thumbnail = thumbnail_file(catalog, record.image_id, 512)
    repeated = thumbnail_file(catalog, record.image_id, 512)

    assert repeated == thumbnail
    with Image.open(thumbnail) as image:
        assert image.format == "WEBP"
        assert image.size == (512, 256)
    try:
        thumbnail_file(catalog, record.image_id, 1025)
    except InvalidImageRequest as exc:
        assert "between 1 and 1024" in str(exc)
    else:
        raise AssertionError("oversized thumbnail was accepted")

    _image(output / "wide.png", (1200, 1200))
    catalog.reconcile()
    replacement = thumbnail_file(catalog, record.image_id, 512)
    assert replacement != thumbnail
    assert catalog.wait_for_thumbnail_warm()
    # The previous revision's tiles go at the next prune.
    assert catalog.prune_thumbnails() >= 1
    assert not thumbnail.exists() and replacement.exists()
    current = catalog.get(record.image_id).revision
    assert {
        layout.parse_thumbnail_key(info.key)[1]
        for info in catalog.blob_store.list(layout.thumbnail_prefix(record.area))
    } == {current}
    with Image.open(replacement) as image:
        assert image.size == (512, 512)


def test_thumbnail_pruning_survives_restart_and_preserves_current_tiles(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    state = tmp_path / "state"
    removed = output / "removed.png"
    current = output / "current.png"
    _image(removed)
    _image(current)
    catalog = catalog_for(output, state)
    items = {record.name: record for record in catalog.search()[0]}
    orphan = thumbnail_file(catalog, items["removed.png"].image_id, 256)
    active = thumbnail_file(catalog, items["current.png"].image_id, 256)
    assert catalog.wait_for_thumbnail_warm()
    removed.unlink()
    catalog.close()
    current_id = items["current.png"].image_id
    unrelated = active.parent / "keep.webp"
    unrelated.write_bytes(b"unrelated")
    unsupported = active.parent / f"{current_id}-{items['current.png'].revision}-9999.webp"
    unsupported.write_bytes(b"not a supported size")
    old = active.parent / f"{current_id}-{'0' * 24}-256.webp"
    old.write_bytes(b"obsolete revision")

    restarted = catalog_for(output, state)
    # The tiles warmed before the restart are still in the store.
    assert restarted.warm_missing_thumbnails() == 0
    # Both warmed sides of the removed image, the unsupported side and the
    # obsolete revision.
    assert restarted.prune_thumbnails() == 4
    assert not orphan.exists() and not old.exists() and not unsupported.exists()
    assert active.exists() and unrelated.exists()
    assert restarted.prune_thumbnails() == 0
    restarted.close()


def test_thumbnail_pruning_skips_inflight_and_incomplete_scans(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    state = tmp_path / "state"
    _image(output / "current.png")
    catalog = catalog_for(output, state)
    catalog.search()
    orphan_key = layout.thumbnail_key(layout.workspace_area("owner"), "a" * 32, "b" * 24, 256)
    catalog.blob_store.put(orphan_key, b"tile", "image/webp")
    orphan = catalog.blob_store.root / orphan_key
    gate = catalog._acquire_thumbnail_gate(orphan_key, 0)
    assert catalog.prune_thumbnails() == 0
    assert orphan.exists()
    catalog._release_thumbnail_gate(orphan_key)
    assert not gate.locked()
    catalog._scan_complete = False
    assert catalog.prune_thumbnails() == 0
    assert orphan.exists()
    catalog._scan_complete = True
    assert catalog.prune_thumbnails() == 1
    assert not orphan.exists()
    catalog.close()


def test_image_revision_changes_after_same_timestamp_inode_replacement(
    tmp_path,
):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    path = output / "generated.png"
    _image(path, (400, 400))
    catalog = catalog_for(output, tmp_path / "state")
    original = catalog.search()[0][0]
    replacement = output / ".replacement.png"
    replacement.write_bytes(path.read_bytes())
    os.utime(
        replacement,
        ns=(path.stat().st_atime_ns, original.mtime_ns),
    )
    os.replace(replacement, path)

    catalog.reconcile()
    current = catalog.get(original.image_id)

    assert current.size == original.size
    assert current.mtime_ns == original.mtime_ns
    assert current.etag != original.etag
    assert current.revision != original.revision


def test_thumbnail_cache_is_never_cataloged_inside_output(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    _image(output / "generated.png", (1000, 500))
    catalog = catalog_for(output, output)
    record = catalog.search()[0][0]

    thumbnail_file(catalog, record.image_id, 128)
    records, _cursor, _total = catalog.search()

    assert [item.relative_path for item in records] == ["generated.png"]


def test_image_catalog_extracts_generation_data_and_deletes_image(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    expected = _image(output / "generated.png")
    catalog = catalog_for(output, tmp_path / "state")
    record = catalog.search()[0][0]
    thumbnail = thumbnail_file(catalog, record.image_id, 128)

    assert catalog.generation_data(record.image_id) == expected
    catalog.delete(record.image_id)

    # Deleting moves the image into its area's trash; its thumbnails stay
    # so a restore brings it back as it was.
    assert not (output / "generated.png").exists()
    assert thumbnail.exists()
    [entry] = catalog.trash.entries()
    assert (entry.image_id, entry.origin, entry.relative_path) == (record.image_id, "batch", "generated.png")
    assert (catalog.blob_store.root / entry.key).is_file()
    try:
        catalog.get(record.image_id)
    except ImageNotFoundError:
        pass
    else:
        raise AssertionError("deleted image remained in the catalog")


def test_http_api_resolves_a_job_result_key_to_an_image(tmp_path):
    workspace = tmp_path / "media" / "workspaces" / "owner"
    result = workspace / "create" / "client-a" / "result.png"
    _image(result)
    runtime = RuntimeStatus("source")
    catalog = catalog_for(workspace / "batch", tmp_path / "state")

    with HttpApiServer("127.0.0.1", 0, catalog, runtime) as server:
        host, port = server.address
        base = f"http://{host}:{port}"
        query = urlencode({"path": key_of(catalog, result)})
        code, content_type, body = _request(
            base,
            f"/v1/images/resolve?{query}",
        )
        missing_code, _missing_type, missing_body = _request(
            base,
            "/v1/images/resolve?"
            + urlencode({"path": "workspaces/owner/create/missing.png"}),
        )

    assert (code, content_type) == (HTTPStatus.OK, "application/json")
    image = json.loads(body)["image"]
    assert image["origin"] == "create"
    assert image["path"] == "client-a/result.png"
    assert missing_code == HTTPStatus.NOT_FOUND
    assert json.loads(missing_body)["error"]["code"] == "image_not_found"


def test_http_api_cleans_up_when_its_server_thread_cannot_start(
    tmp_path,
    monkeypatch,
):
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    runtime = RuntimeStatus("source")
    reserved = socket.socket()
    reserved.bind(("127.0.0.1", 0))
    port = reserved.getsockname()[1]
    reserved.close()
    server = HttpApiServer(
        "127.0.0.1",
        port,
        catalog,
        runtime,
        backfill_thumbnails=False,
    )

    def fail_start(_thread):
        raise RuntimeError("thread creation failed")

    monkeypatch.setattr(threading.Thread, "start", fail_start)
    with pytest.raises(RuntimeError, match="thread creation failed"):
        server.__enter__()

    assert runtime._observer is None
    assert server.events.publish("status") is None
    assert server._server is None
    assert server._thread is None
    rebound = socket.socket()
    try:
        rebound.bind(("127.0.0.1", port))
    finally:
        rebound.close()
        catalog.close()


def test_http_api_rejects_a_truncated_put_body(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    config = WorkflowConfig(
        output_dir=str(tmp_path / "media" / "workspaces" / "owner" / "batch" / "prompts"),
        job_output_dir=str(tmp_path / "media" / "workspaces" / "owner"),
    )
    body = json.dumps({"recipe_id": "default"}).encode()

    with HttpApiServer(
        "127.0.0.1",
        0,
        catalog,
        runtime,
        job_config=config,
    ) as server:
        host, port = server.address
        connection = HTTPConnection(host, port, timeout=2)
        connection.putrequest("PUT", "/v1/defaults")
        connection.putheader("Content-Type", "application/json")
        connection.putheader("Content-Length", str(len(body) + 5))
        connection.endheaders()
        connection.send(body)
        connection.sock.shutdown(socket.SHUT_WR)
        try:
            response = connection.getresponse()
            payload = json.loads(response.read())
            assert response.status == HTTPStatus.BAD_REQUEST
            assert payload["error"]["code"] == "invalid_request"
        except (RemoteDisconnected, ConnectionResetError):
            # h11 drops the socket immediately when EOF precedes Content-Length.
            pass
        finally:
            connection.close()

        # Server remains healthy and serves subsequent requests normally.
        code, _content_type, _body = _request(f"http://{host}:{port}", "/v1/status")
        assert code == HTTPStatus.OK


@pytest.mark.parametrize(
    "conditioning",
    [
        {"references": {"mode": "identity", "images": {"subject": ["0" * 32]}}},
        {"references": {"mode": "structure", "images": {"structure": ["0" * 32]}}},
        {"references": {"mode": "style", "images": {"style": ["0" * 32]}}},
    ],
)
def test_http_api_guards_managed_reference_submission_through_queue_commit(
    tmp_path,
    monkeypatch,
    conditioning,
):
    runtime = RuntimeStatus("source")
    state = tmp_path / "state"
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", state)
    config = WorkflowConfig(
        output_dir=str(tmp_path / "media" / "workspaces" / "owner" / "batch" / "prompts"),
        job_output_dir=str(tmp_path / "media" / "workspaces" / "owner"),
    )

    with SubmittedJobQueue(state) as jobs:
        references = IdentityReferenceStore(
            state,
            jobs.active_reference_ids,
        )
        guarded = False

        class Guard:
            def __enter__(self):
                nonlocal guarded
                guarded = True

            def __exit__(self, *_exc):
                nonlocal guarded
                guarded = False

        class AcceptedJob:
            @staticmethod
            def as_json():
                return {"id": "accepted"}

        def submit(*_args, **_kwargs):
            assert guarded
            return AcceptedJob()

        monkeypatch.setattr(references, "submission_guard", Guard)
        monkeypatch.setattr(jobs, "submit", submit)
        with HttpApiServer(
            "127.0.0.1",
            0,
            catalog,
            runtime,
            jobs,
            config,
            identity_references=references,
        ) as server:
            host, port = server.address
            code, _content_type, response = _request(
                f"http://{host}:{port}",
                "/v1/jobs",
                method="POST",
                data=json.dumps(
                    {
                        "prompt": "portrait",
                        **conditioning,
                    }
                ).encode(),
                headers={"Content-Type": "application/json"},
            )

    assert code == HTTPStatus.ACCEPTED
    assert json.loads(response)["job"]["id"] == "accepted"
    assert guarded is False






def test_cached_image_get_avoids_a_full_catalog_rescan(tmp_path, monkeypatch):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    _image(output / "generated.png")
    catalog = catalog_for(output, tmp_path / "state")
    record = catalog.search()[0][0]
    monkeypatch.setattr(
        catalog,
        "reconcile",
        lambda: (_ for _ in ()).throw(AssertionError("unexpected full scan")),
    )

    assert catalog.get(record.image_id) == record


def test_thumbnail_encoding_runs_outside_the_catalog_lock(tmp_path):
    """Concurrent thumbnails must not serialise behind the catalog lock."""
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    for index in range(4):
        _image(output / f"image-{index}.png", (900, 900))
    catalog = catalog_for(output, tmp_path / "state")
    catalog.warm_thumbnails = lambda *_args, **_kwargs: None
    records = catalog.search()[0]
    barrier = threading.Barrier(len(records), timeout=10)
    original = catalog._encode_thumbnail

    def encode(source, max_side):
        # Every worker has to be inside the encoder at once, which is only
        # possible while no shared lock is held.
        barrier.wait()
        return original(source, max_side)

    catalog._encode_thumbnail = encode
    with ThreadPoolExecutor(len(records)) as pool:
        paths = list(
            pool.map(
                lambda item: thumbnail_file(catalog, item.image_id, 128),
                records,
            )
        )

    assert len({path.name for path in paths}) == len(records)
    assert all(path.is_file() for path in paths)
    assert catalog._thumbnail_gates == {}


def test_repeated_thumbnail_requests_encode_once(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    _image(output / "shared.png", (800, 800))
    catalog = catalog_for(output, tmp_path / "state")
    catalog.warm_thumbnails = lambda *_args, **_kwargs: None
    record = catalog.search()[0][0]
    calls: list[int] = []
    original = catalog._encode_thumbnail

    def encode(source, max_side):
        calls.append(max_side)
        return original(source, max_side)

    catalog._encode_thumbnail = encode
    with ThreadPoolExecutor(6) as pool:
        paths = list(
            pool.map(lambda _index: thumbnail_file(catalog, record.image_id, 256), range(6))
        )

    assert len(set(paths)) == 1
    assert calls == [256]
    assert catalog._thumbnail_gates == {}


def test_small_thumbnail_downscales_a_cached_larger_tile(tmp_path):
    """Decoding the original dominates the cost, so reuse a bigger tile."""
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    _image(output / "big.png", (2000, 2000))
    catalog = catalog_for(output, tmp_path / "state")
    catalog.warm_thumbnails = lambda *_args, **_kwargs: None
    record = catalog.search()[0][0]
    thumbnail_file(catalog, record.image_id, 512)
    sources: list[bytes] = []
    original = catalog._encode_thumbnail

    def encode(source, max_side):
        sources.append(source)
        return original(source, max_side)

    catalog._encode_thumbnail = encode
    small = thumbnail_file(catalog, record.image_id, 256)

    assert sources == [(catalog.blob_store.root / catalog.thumbnail_key(record, 512)).read_bytes()]
    with Image.open(small) as opened:
        assert max(opened.size) == 256


def test_thumbnail_falls_back_to_the_original_without_a_larger_tile(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    _image(output / "only.png", (2000, 2000))
    catalog = catalog_for(output, tmp_path / "state")
    catalog.warm_thumbnails = lambda *_args, **_kwargs: None
    record = catalog.search()[0][0]
    # A cached tile smaller than the request must never be upscaled.
    thumbnail_file(catalog, record.image_id, 128)
    sources: list[bytes] = []
    original = catalog._encode_thumbnail

    def encode(source, max_side):
        sources.append(source)
        return original(source, max_side)

    catalog._encode_thumbnail = encode
    thumbnail_file(catalog, record.image_id, 512)

    assert sources == [catalog.read_image_bytes(record)]


def test_publishing_an_output_warms_its_gallery_tiles(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    _image(output / "seed.png", (400, 400))
    catalog = catalog_for(output, tmp_path / "state")
    catalog.search()
    published = output / "fresh.png"
    _image(published, (1200, 1200))

    assert catalog.register_outputs([key_of(catalog, published)]) is True
    catalog.wait_for_thumbnail_warm(timeout=30)

    record = catalog.get(layout.image_id("workspaces/owner/", "batch/fresh.png"))
    for side in image_catalog.WARM_THUMBNAIL_SIDES:
        assert catalog.blob_store.head(catalog.thumbnail_key(record, side)) is not None
    catalog.close()


def test_comparison_outputs_are_not_preheated_as_gallery_tiles(
    tmp_path,
    monkeypatch,
):
    workspace = tmp_path / "media" / "workspaces" / "owner"
    ordinary = workspace / "create" / "ordinary.png"
    comparison = (
        workspace
        / "compare"
        / ("a" * 32)
        / "case"
        / "comparison.webp"
    )
    _image(ordinary, (1200, 1200))
    _image(comparison, (1200, 1200))
    catalog = catalog_for(workspace / "batch", tmp_path / "state")
    queued: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        catalog,
        "warm_thumbnails",
        lambda image_ids, **_kwargs: queued.append(tuple(image_ids)),
    )

    assert catalog.warm_missing_thumbnails() == 1
    ordinary_record = catalog.resolve_key(key_of(catalog, ordinary))
    comparison_record = catalog.resolve_key(key_of(catalog, comparison))
    assert queued[-1] == (ordinary_record.image_id,)
    assert not any(comparison_record.image_id in batch for batch in queued)

    published = (
        workspace
        / "compare"
        / ("b" * 32)
        / "case"
        / "published.webp"
    )
    _image(published, (1200, 1200))
    queued.clear()
    assert catalog.register_outputs([key_of(catalog, published)]) is True
    assert queued == []
    assert catalog.get(comparison_record.image_id) == comparison_record
    catalog.close()


def test_thumbnail_warm_survives_an_image_removed_before_it_runs(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    _image(output / "seed.png", (400, 400))
    catalog = catalog_for(output, tmp_path / "state")
    catalog.search()

    catalog.warm_thumbnails(["0" * 32])
    catalog.wait_for_thumbnail_warm(timeout=30)

    assert catalog._warming == set()
    catalog.close()


def test_backfill_warms_tiles_for_images_already_in_the_catalog(tmp_path):
    """Warming on publish only covers new images; existing ones need this."""
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    for index in range(3):
        _image(output / f"old-{index}.png", (1200, 1200))
    catalog = catalog_for(output, tmp_path / "state")

    assert catalog.warm_missing_thumbnails() == 3
    catalog.wait_for_thumbnail_warm(timeout=60)

    for record in catalog.search()[0]:
        for side in image_catalog.WARM_THUMBNAIL_SIDES:
            assert catalog.blob_store.head(catalog.thumbnail_key(record, side)) is not None
    # A second pass has nothing left to do.
    assert catalog.warm_missing_thumbnails() == 0
    catalog.close()


def test_closing_the_catalog_drops_queued_warm_work(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    _image(output / "seed.png", (400, 400))
    catalog = catalog_for(output, tmp_path / "state")
    catalog._warm_queue.append("deadbeef")
    catalog._warming.add("deadbeef")

    catalog.close()

    assert not catalog._warm_queue
    assert "deadbeef" not in catalog._warming


def test_listen_backlog_is_raised_above_the_socketserver_default(tmp_path):
    """A gallery opens more connections at once than the default queue of 5."""
    assert http_api.LISTEN_BACKLOG >= 128
    sock = http_api._bind_loopback_socket("127.0.0.1", 0)
    try:
        assert sock.getsockname()[1] > 0
    finally:
        sock.close()


def test_listing_reuses_a_recent_scan_until_invalidated(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    _image(output / "first.png", (400, 400))
    catalog = catalog_for(output, tmp_path / "state")

    assert len(catalog.search()[0]) == 1

    _image(output / "second.png", (400, 400))
    # The debounce window is still open, so the walk is skipped.
    assert len(catalog.search()[0]) == 1

    catalog.invalidate()
    assert len(catalog.search()[0]) == 2


def test_registered_outputs_appear_without_a_new_listing(
    tmp_path,
    monkeypatch,
):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    _image(output / "first.png", (400, 400))
    catalog = catalog_for(output, tmp_path / "state")
    assert len(catalog.search()[0]) == 1
    second = output / "second.png"
    _image(second, (400, 400))
    monkeypatch.setattr(
        catalog.blob_store,
        "list",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("unexpected full listing")
        ),
    )

    # The last listing is still recent, so only registration can show it.
    assert catalog.register_outputs([key_of(catalog, second)]) is True
    records, _cursor, _total = catalog.search()
    assert {record.relative_path for record in records} == {
        "first.png",
        "second.png",
    }


def test_completed_status_registers_outputs_before_publishing(tmp_path, monkeypatch):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    _image(output / "first.png", (400, 400))
    catalog = catalog_for(output, tmp_path / "state")
    assert len(catalog.search()[0]) == 1
    second = output / "second.png"
    _image(second, (400, 400))
    runtime = RuntimeStatus("source")

    with HttpApiServer("127.0.0.1", 0, catalog, runtime, backfill_thumbnails=False):
        runtime.complete([key_of(catalog, second)])

    monkeypatch.setattr(
        catalog.blob_store,
        "list",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("unexpected full listing")
        ),
    )
    records, _cursor, _total = catalog.search()

    assert {record.relative_path for record in records} == {
        "first.png",
        "second.png",
    }


def test_http_api_searches_images_across_unloaded_pages(tmp_path):
    source_output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    job_output = tmp_path / "media" / "workspaces" / "owner" / "create"
    manifest = {
        "schema": metadata.SCHEMA,
        "schema_version": metadata.SCHEMA_VERSION,
        "prompt": {
            "positive": "A silver observatory beneath the aurora",
            "negative": "",
        },
        "models": {"diffusion": "night-v3.safetensors"},
        "image": {"width": 1024, "height": 1024},
    }
    _image(source_output / "unrelated.png")
    _image(job_output / "client" / "result.png", manifest_data=manifest)
    runtime = RuntimeStatus("source")
    runtime.ready()
    catalog = catalog_for(source_output, tmp_path / "state")

    with HttpApiServer("127.0.0.1", 0, catalog, runtime) as server:
        host, port = server.address
        base = f"http://{host}:{port}"
        query = urlencode(
            {
                "limit": 1,
                "q": "SILVER aurora",
                "origin": "create",
            }
        )
        code, content_type, body = _request(base, f"/v1/images?{query}")
        invalid_code, _content_type, invalid_body = _request(
            base,
            "/v1/images?origin=external",
        )

    payload = json.loads(body)
    assert (code, content_type) == (HTTPStatus.OK, "application/json")
    assert payload["total"] == 1
    assert payload["next_cursor"] is None
    assert payload["images"][0]["path"] == "client/result.png"
    assert payload["images"][0]["origin"] == "create"
    assert invalid_code == HTTPStatus.BAD_REQUEST
    assert json.loads(invalid_body)["error"]["code"] == "invalid_request"


def test_readiness_failure_is_exposed_until_prerequisites_recover(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    with HttpApiServer("127.0.0.1", 0, catalog, runtime, backfill_thumbnails=False) as server:
        host, port = server.address
        base = f"http://{host}:{port}"
        runtime.readiness_failed(FileNotFoundError("missing model"))
        code, _, body = _request(base, "/health")
        assert code == HTTPStatus.SERVICE_UNAVAILABLE
        assert json.loads(body) == {
            "status": "degraded", "ready": False, "readiness_error": "missing model",
        }
        _, _, body = _request(base, "/v1/status")
        assert json.loads(body)["readiness_error"] == "missing model"
        runtime.ready()
        code, _, body = _request(base, "/health")
        assert code == HTTPStatus.OK
        assert json.loads(body) == {"status": "ok", "ready": True}
        _, _, body = _request(base, "/v1/status")
        assert json.loads(body)["readiness_error"] is None
        assert json.loads(body)["last_error"] is None


def test_http_api_exposes_status_images_metadata_and_deletion(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    expected = _image(output / "generated.png", (1600, 800))
    runtime = RuntimeStatus("source")
    catalog = catalog_for(output, tmp_path / "state")

    with HttpApiServer("127.0.0.1", 0, catalog, runtime) as server:
        host, port = server.address
        base = f"http://{host}:{port}"

        code, _content_type, body = _request(base, "/health")
        assert code == HTTPStatus.SERVICE_UNAVAILABLE
        assert json.loads(body)["ready"] is False

        runtime.ready()
        runtime.set_queue(total=4, completed=3, pending=1)
        runtime.set_idle_queue(
            queued=1,
            running=0,
            succeeded=12,
            failed=1,
        )
        code, content_type, body = _request(base, "/health")
        assert (code, content_type) == (HTTPStatus.OK, "application/json")
        assert json.loads(body) == {"status": "ok", "ready": True}

        code, _content_type, body = _request(base, "/v1/status")
        status = json.loads(body)
        assert status["mode"] == "source"
        assert status["queue"]["pending"] == 1
        assert status["idle_queue"] == {
            "queued": 1,
            "running": 0,
            "succeeded": 12,
            "failed": 1,
        }

        runtime.begin(
            {"source": "file", "file": "/data/prompts/a.txt", "line": 4},
            stage="sampling",
        )
        code, _content_type, body = _request(base, "/v1/status")
        status = json.loads(body)
        assert status["state"] == "running"
        assert status["stage"] == "sampling"
        assert status["current"]["line"] == 4
        runtime.fail(RuntimeError("worker failed"))
        code, _content_type, body = _request(base, "/health")
        assert code == HTTPStatus.SERVICE_UNAVAILABLE
        assert json.loads(body) == {"status": "degraded", "ready": False}
        runtime.ready()

        code, _content_type, body = _request(base, "/v1/images?limit=1")
        listing = json.loads(body)
        image = listing["images"][0]
        image_id = image["id"]
        assert image["path"] == "generated.png"
        assert image["revision"] in image["urls"]["image"]

        code, content_type, body = _request(base, f"/v1/images/{image_id}")
        assert (code, content_type) == (HTTPStatus.OK, "image/png")
        assert body.startswith(b"\x89PNG")

        code, content_type, body = _request(
            base,
            f"/v1/images/{image_id}/thumbnail?max_side=256",
        )
        assert (code, content_type) == (HTTPStatus.OK, "image/webp")
        thumbnail = tmp_path / "thumbnail.webp"
        thumbnail.write_bytes(body)
        with Image.open(thumbnail) as opened:
            assert opened.size == (256, 128)

        code, _content_type, body = _request(
            base,
            f"/v1/images/{image_id}/generation-data",
        )
        assert code == HTTPStatus.OK
        assert json.loads(body) == expected

        with server.events.subscribe() as changes:
            code, _content_type, body = _request(
                base,
                f"/v1/images/{image_id}",
                method="DELETE",
            )
            event = changes.drain(1)[0]
        assert (code, body) == (HTTPStatus.NO_CONTENT, b"")
        assert event.type == "images"
        assert event.data == {
            "outputs": [],
            "count": 0,
            "deleted": [image_id],
        }
        assert not (output / "generated.png").exists()

        code, _content_type, body = _request(base, f"/v1/images/{image_id}")
        assert code == HTTPStatus.NOT_FOUND
        assert json.loads(body)["error"]["code"] == "image_not_found"


def test_http_api_reuses_one_connection_and_revalidates_thumbnails(tmp_path):
    """A gallery pulls dozens of tiles, so keep-alive and 304s both matter."""
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    _image(output / "generated.png", (1200, 600))
    runtime = RuntimeStatus("source")
    runtime.ready()
    catalog = catalog_for(output, tmp_path / "state")

    with HttpApiServer("127.0.0.1", 0, catalog, runtime) as server:
        host, port = server.address
        connection = HTTPConnection(host, port, timeout=5)

        connection.request("GET", "/v1/images")
        listing = connection.getresponse()
        assert listing.status == HTTPStatus.OK
        listing_body = json.loads(listing.read())
        image_id = listing_body["images"][0]["id"]
        assert listing.version == 11
        assert not listing.will_close

        path = f"/v1/images/{image_id}/thumbnail?max_side=256"
        path += f"&rev={listing_body['images'][0]['revision']}"
        connection.request("GET", path)
        first = connection.getresponse()
        body = first.read()
        etag = first.getheader("ETag")
        assert first.status == HTTPStatus.OK
        assert body[:4] == b"RIFF"
        assert etag
        assert "immutable" in first.getheader("Cache-Control")

        # The same connection is still usable, and the tile is revalidated
        # without sending the bytes again.
        connection.request("GET", path, headers={"If-None-Match": etag})
        cached = connection.getresponse()
        assert cached.status == HTTPStatus.NOT_MODIFIED
        assert cached.read() == b""
        assert cached.getheader("ETag") == etag

        connection.request("GET", f"/v1/images/{image_id}")
        original = connection.getresponse()
        original.read()
        assert original.status == HTTPStatus.OK
        original_etag = original.getheader("ETag")
        assert original_etag and original_etag != etag

        connection.request(
            "GET",
            f"/v1/images/{image_id}",
            headers={"If-None-Match": original_etag},
        )
        revalidated = connection.getresponse()
        assert revalidated.status == HTTPStatus.NOT_MODIFIED
        assert revalidated.read() == b""

        connection.close()


def test_http_api_disables_nagle_for_reused_connections(
    tmp_path,
    monkeypatch,
):
    observed: list[tuple[int | None, int]] = []
    original = socket.socket.setsockopt

    def track_option(connection, level, option, value):
        if level == socket.IPPROTO_TCP and option == socket.TCP_NODELAY:
            try:
                local_port = connection.getsockname()[1]
            except OSError:
                local_port = None
            observed.append((local_port, value))
        return original(connection, level, option, value)

    monkeypatch.setattr(socket.socket, "setsockopt", track_option)
    runtime = RuntimeStatus("source")
    runtime.ready()
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")

    with HttpApiServer("127.0.0.1", 0, catalog, runtime) as server:
        host, port = server.address
        code, _content_type, _body = _request(
            f"http://{host}:{port}",
            "/health",
        )

    assert code == HTTPStatus.OK
    assert (port, 1) in observed


def test_http_api_rejects_stale_versioned_image_urls(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    path = output / "generated.png"
    _image(path, (640, 320))
    runtime = RuntimeStatus("source")
    runtime.ready()
    catalog = catalog_for(output, tmp_path / "state")

    with HttpApiServer("127.0.0.1", 0, catalog, runtime) as server:
        host, port = server.address
        base = f"http://{host}:{port}"
        image = json.loads(_request(base, "/v1/images")[2])["images"][0]
        old_original = image["urls"]["image"]
        old_thumbnail = (
            f"{image['urls']['thumbnail']}?max_side=256"
            f"&rev={image['revision']}"
        )

        replacement = output / ".replacement.png"
        replacement.write_bytes(path.read_bytes())
        os.utime(
            replacement,
            ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns),
        )
        os.replace(replacement, path)
        catalog.reconcile()
        current = json.loads(_request(base, "/v1/images")[2])["images"][0]

        old_original_code = _request(base, old_original)[0]
        old_thumbnail_code = _request(base, old_thumbnail)[0]
        current_code = _request(base, current["urls"]["image"])[0]

    assert current["revision"] != image["revision"]
    assert old_original_code == HTTPStatus.NOT_FOUND
    assert old_thumbnail_code == HTTPStatus.NOT_FOUND
    assert current_code == HTTPStatus.OK


def test_reading_an_image_removed_by_hand_drops_it_from_the_gallery(tmp_path):
    """docs/architecture/storage.md: until the next event or listing, a read
    of a file deleted by hand returns 404 image_not_found and drops the entry."""
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    path = output / "gone.png"
    _image(path, (64, 64))
    runtime = RuntimeStatus("source")
    catalog = catalog_for(output, tmp_path / "state")
    record = catalog.search()[0][0]
    assert catalog.wait_for_thumbnail_warm()
    path.unlink()

    with HttpApiServer("127.0.0.1", 0, catalog, runtime, backfill_thumbnails=False) as server:
        host, port = server.address
        code, _content_type, body = _request(f"http://{host}:{port}", f"/v1/images/{record.image_id}")
        # The last listing is still recent, so only the failed read can drop it.
        total = catalog.search()[2]

    assert code == HTTPStatus.NOT_FOUND
    assert json.loads(body)["error"]["code"] == "image_not_found"
    assert total == 0


def test_http_api_closes_the_connection_after_a_rejected_body(tmp_path):
    """An unread request body would otherwise be parsed as the next request."""
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    runtime = RuntimeStatus("source")
    runtime.ready()
    catalog = catalog_for(output, tmp_path / "state")
    jobs = SubmittedJobQueue(tmp_path / "state" / "jobs.sqlite3")

    with HttpApiServer(
        "127.0.0.1",
        0,
        catalog,
        runtime,
        submitted_jobs=jobs,
        job_config=WorkflowConfig(),
    ) as server:
        host, port = server.address
        connection = HTTPConnection(host, port, timeout=5)
        connection.request(
            "POST",
            "/v1/jobs",
            body=b"{\"prompt\": \"hi\"}",
            headers={"Content-Type": "text/plain"},
        )
        rejected = connection.getresponse()
        rejected.read()

        assert rejected.status == HTTPStatus.UNSUPPORTED_MEDIA_TYPE
        assert rejected.will_close
        connection.close()

    jobs.close()


def test_http_api_serves_bundled_ui_with_restricted_assets(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    assert (UI_ROOT / "index.html").is_file()

    with HttpApiServer("127.0.0.1", 0, catalog, runtime) as server:
        host, port = server.address
        base = f"http://{host}:{port}"
        with urlopen(f"{base}/", timeout=5) as response:
            html = response.read().decode()
            assert response.status == HTTPStatus.OK
            assert response.headers.get_content_type() == "text/html"
            assert response.headers["Cache-Control"] == "no-cache"
            assert response.headers["X-Frame-Options"] == "DENY"
            assert "default-src 'self'" in response.headers[
                "Content-Security-Policy"
            ]
        assert "Imago Studio" in html
        assets = re.findall(r'(?:href|src)="(/assets/[^"]+)"', html)
        assert assets
        for asset in assets:
            with urlopen(f"{base}{asset}", timeout=5) as response:
                assert response.status == HTTPStatus.OK
                assert response.headers["Cache-Control"] == (
                    "public, max-age=31536000, immutable"
                )
                content = response.read()
                assert content
                if asset.endswith(".css"):
                    assert b"data:font" not in content

        code, _content_type, body = _request(base, "/assets/missing.js")
        assert code == HTTPStatus.NOT_FOUND
        assert json.loads(body)["error"]["code"] == "not_found"

        fonts = sorted((UI_ROOT / "assets").glob("*.woff2"))
        assert fonts, "the UI bundle must vendor its webfonts"
        for font in fonts:
            with urlopen(f"{base}/assets/{font.name}", timeout=5) as response:
                assert response.status == HTTPStatus.OK
                assert response.headers.get_content_type() == "font/woff2"
                assert response.headers["Cache-Control"] == (
                    "public, max-age=31536000, immutable"
                )
                assert response.read()


def test_http_api_ignores_client_disconnect_while_streaming(
    tmp_path,
    monkeypatch,
    caplog,
):
    from imago.api import runtime as api_runtime

    runtime = RuntimeStatus("source")
    runtime.ready()
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    original_run_sync = api_runtime.anyio.to_thread.run_sync
    failed_once = False

    async def disconnect_stream_once(func, *args, **kwargs):
        nonlocal failed_once
        if not failed_once and getattr(func, "__name__", "") == "read":
            failed_once = True
            raise BrokenPipeError
        return await original_run_sync(func, *args, **kwargs)

    monkeypatch.setattr(api_runtime, "INLINE_FILE_MAX_BYTES", 0)
    monkeypatch.setattr(api_runtime.anyio.to_thread, "run_sync", disconnect_stream_once)
    caplog.set_level("DEBUG", logger="imago.http_api")
    with HttpApiServer("127.0.0.1", 0, catalog, runtime) as server:
        host, port = server.address
        connection = HTTPConnection(host, port, timeout=5)
        connection.request("GET", "/")
        response = connection.getresponse()
        assert response.status == HTTPStatus.OK
        with pytest.raises(IncompleteRead):
            response.read()
        connection.close()

        code, _content_type, _body = _request(
            f"http://{host}:{port}",
            "/health",
        )
        assert code == HTTPStatus.OK

    assert "HTTP client disconnected while streaming" in caplog.text
    assert "image API request failed" not in caplog.text


def test_http_api_ignores_client_disconnect_on_json_routes(
    tmp_path,
    monkeypatch,
    caplog,
    capsys,
):
    runtime = RuntimeStatus("source")
    runtime.ready()
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    original_snapshot = runtime.snapshot
    entered = threading.Event()
    release = threading.Event()
    disconnected: list[str] = []

    def slow_snapshot_once():
        if not disconnected:
            disconnected.append("/v1/status")
            entered.set()
            release.wait(timeout=5)
        return original_snapshot()

    monkeypatch.setattr(runtime, "snapshot", slow_snapshot_once)
    caplog.set_level("DEBUG", logger="imago.http_api")
    with HttpApiServer("127.0.0.1", 0, catalog, runtime) as server:
        host, port = server.address
        connection = HTTPConnection(host, port, timeout=5)
        connection.request("GET", "/v1/status")
        assert entered.wait(timeout=5)
        # Drop the client socket while the server is still computing the JSON reply.
        connection.close()
        release.set()

        code, _content_type, _body = _request(
            f"http://{host}:{port}",
            "/health",
        )
        assert code == HTTPStatus.OK

    assert disconnected == ["/v1/status"]
    assert "image API request failed" not in caplog.text
    assert "Exception occurred during processing" not in capsys.readouterr().err


def test_http_api_distinguishes_missing_and_invalid_generation_data(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    _image(output / "plain.png", manifest=False)
    invalid = output / "invalid.png"
    info = PngInfo()
    info.add_text(metadata.PNG_KEY, "{}")
    Image.new("RGB", (32, 32)).save(invalid, pnginfo=info)
    runtime = RuntimeStatus("source")
    catalog = catalog_for(output, tmp_path / "state")

    with HttpApiServer("127.0.0.1", 0, catalog, runtime) as server:
        runtime.ready()
        host, port = server.address
        base = f"http://{host}:{port}"
        listing = json.loads(_request(base, "/v1/images")[2])
        image_ids = {item["path"]: item["id"] for item in listing["images"]}

        code, _content_type, body = _request(
            base,
            f"/v1/images/{image_ids['plain.png']}/generation-data",
        )
        assert code == HTTPStatus.NOT_FOUND
        assert json.loads(body)["error"]["code"] == "generation_data_not_found"

        code, _content_type, body = _request(
            base,
            f"/v1/images/{image_ids['invalid.png']}/generation-data",
        )
        assert code == HTTPStatus.UNPROCESSABLE_ENTITY
        assert json.loads(body)["error"]["code"] == "invalid_generation_data"

        code, _content_type, body = _request(base, "/health?verbose=true")
        assert code == HTTPStatus.BAD_REQUEST
        assert json.loads(body)["error"]["code"] == "invalid_request"


def test_composer_refiner_models_only_include_1x_models(monkeypatch):
    monkeypatch.setattr(composer_options, "upscale_model_scale", lambda name, root: 1 if name == "custom.pth" else 4)
    assert composer_options._refiner_models(
        ["4x-known.pth", "001_model_x4.pth", "custom.pth"],
        "/models",
    ) == ["custom.pth"]


def test_composer_blend_presets_filter_to_installed_models():
    presets = composer_options._blend_presets(
        [
            "4x-UltraSharpV2_Lite.pth",
            "4xFaceUpDAT.pth",
            "1x-SuperScale_RPLKSR_S.safetensors",
            "custom-upscaler.pth",
        ],
        ["1x-SuperScale_RPLKSR_S.safetensors"],
    )
    assert [p["id"] for p in presets] == [
        "fast-natural-skin",
        "fast-natural-skin-refined",
        "portrait-filmic",
        "portrait-filmic-refined",
        "custom-upscaler.pth",
    ]
    assert presets[1]["refiner_model"] == "1x-SuperScale_RPLKSR_S.safetensors"
    assert presets[3]["refiner_model"] == "1x-SuperScale_RPLKSR_S.safetensors"
    without_refiner = composer_options._blend_presets(
        ["4x-UltraSharpV2_Lite.pth", "4xFaceUpDAT.pth"],
        [],
    )
    assert [p["id"] for p in without_refiner] == [
        "fast-natural-skin",
        "portrait-filmic",
    ]


def test_http_api_capabilities_and_preview_do_not_enqueue(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    config = WorkflowConfig(output_dir=str(tmp_path / "media" / "workspaces" / "owner" / "batch" / "prompts"), job_output_dir=str(tmp_path / "media" / "workspaces" / "owner"),
                            loras=[], run_seedvr2=False, run_blend=False)
    with SubmittedJobQueue(tmp_path / "state") as jobs, HttpApiServer("127.0.0.1", 0, catalog, runtime, jobs, config) as server:
        base = f"http://{server.address[0]}:{server.address[1]}"
        code, _, body = _request(base, "/v1/capabilities")
        assert code == HTTPStatus.OK
        capabilities = json.loads(body)
        assert "seedvr2" in capabilities["stages"]
        assert capabilities["stages"]["blend"]["inputs"][1]["name"] == "seedvr2"
        code, _, body = _request(base, "/v1/models")
        assert code == HTTPStatus.OK
        assert json.loads(body)["root"] == config.model_root
        assert json.loads(body)["models"]
        code, _, body = _request(base, "/v1/generation/validate", method="POST",
                                  data=json.dumps({"prompt": "preview"}).encode(), headers={"Content-Type": "application/json"})
        assert code == HTTPStatus.OK
        assert json.loads(body)["plan"]["finish_graph"]["nodes"] == []
        assert jobs.counts()["queued"] == 0
        code, _, body = _request(base, "/v1/program/preview", method="POST", data=b"{}", headers={"Content-Type": "application/json"})
        assert code == HTTPStatus.OK
        assert json.loads(body)["plan"]["program_graph"]["nodes"]
        assert jobs.counts()["queued"] == 0
        code, _, _ = _request(base, "/v1/generation/validate", method="POST",
                              data=json.dumps({"prompt": ""}).encode(), headers={"Content-Type": "application/json"})
        assert code == HTTPStatus.BAD_REQUEST


def test_http_api_submits_and_reports_jobs(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    workspace = tmp_path / "media" / "workspaces" / "owner"
    config = WorkflowConfig(
        output_dir=str(workspace / "batch" / "prompts"),
        job_output_dir=str(workspace),
        seed=100,
        width=1024,
        height=1024,
    )
    with (
        SubmittedJobQueue(tmp_path / "state") as jobs,
        HttpApiServer(
            "127.0.0.1",
            0,
            catalog,
            runtime,
            jobs,
            config,
        ) as server,
    ):
        host, port = server.address
        base = f"http://{host}:{port}"
        code, content_type, body = _request(
            base,
            "/v1/jobs",
            method="POST",
            data=json.dumps(
                {
                    "prompt": "portrait prompt",
                    "params": {
                        "seed": 123,
                        "width": 1536,
                        "height": 1024,
                        "steps": 12,
                        "negative_prompt": "blurry",
                    },
                    "output": {"subdir": "client-a"},
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )

        assert (code, content_type) == (
            HTTPStatus.ACCEPTED,
            "application/json",
        )
        submitted = json.loads(body)["job"]
        assert submitted["program"]["fingerprint"]
        code, _, body = _request(base, f"/v1/jobs/{submitted['id']}/program")
        assert code == HTTPStatus.OK
        assert json.loads(body)["program"]["program_graph"]["nodes"]
        assert submitted["state"] == "queued"
        assert submitted["request"]["prompt"] == "portrait prompt"
        assert submitted["request"]["params"]["seed"] == 123
        assert submitted["request"]["output"]["subdir"] == "create/client-a"
        assert submitted["effective"]["params"]["width"] == 1536

        code, _content_type, body = _request(
            base,
            "/v1/jobs?limit=1",
        )
        listing = json.loads(body)
        assert code == HTTPStatus.OK
        assert [job["id"] for job in listing["jobs"]] == [submitted["id"]]
        assert listing["counts"] == {
            "queued": 1,
            "running": 0,
            "succeeded": 0,
            "failed": 0,
        }
        assert listing["next_cursor"] is None

        claimed = jobs.claim_next()
        assert claimed is not None
        assert claimed.job_id == submitted["id"]
        render_cfg = claimed.render_config(config)
        # A client's subdir is a folder of the workspace's create/ directory.
        assert render_cfg.output_dir == str(workspace)
        assert render_cfg.subdir == "create/client-a"
        code, _content_type, body = _request(
            base,
            submitted["url"],
        )
        assert code == HTTPStatus.OK
        assert json.loads(body)["job"]["state"] == "running"

        jobs.complete(claimed.job_id, ["workspaces/owner/create/client-a/portrait.png"])
        code, _content_type, body = _request(
            base,
            submitted["url"],
        )
        completed = json.loads(body)["job"]
        assert code == HTTPStatus.OK
        assert completed["state"] == "succeeded"
        assert completed["result"]["paths"] == [
            "workspaces/owner/create/client-a/portrait.png"
        ]

        code, _content_type, body = _request(
            base,
            "/v1/jobs/00000000000000000000000000000000",
        )
        assert code == HTTPStatus.NOT_FOUND
        assert json.loads(body)["error"]["code"] == "job_not_found"


def test_http_api_creates_persists_and_resolves_comparison_runs(tmp_path):
    runtime = RuntimeStatus("source")
    state = tmp_path / "state"
    job_output = tmp_path / "media" / "workspaces" / "owner"
    output = job_output / "batch" / "prompts"
    model_root = tmp_path / "models"
    models = model_root / "diffusion_models" / "krea2"
    models.mkdir(parents=True)
    for name in ("base.safetensors", "target.safetensors"):
        write_krea2_checkpoint(models / name)
    catalog = catalog_for(output, state)
    config = WorkflowConfig(
        output_dir=str(output),
        job_output_dir=str(job_output),
        model_root=str(model_root),
        dit_model_name="krea2/base.safetensors",
        seed=100,
        width=1024,
        height=1024,
    )
    with (
        SubmittedJobQueue(state) as jobs,
        HttpApiServer(
            "127.0.0.1",
            0,
            catalog,
            runtime,
            jobs,
            config,
            backfill_thumbnails=False,
        ) as server,
    ):
        host, port = server.address
        base = f"http://{host}:{port}"
        request = {
            "kind": "suite",
            "configurations": [
                {"model": config.dit_model_name},
                {"model": "krea2/target.safetensors"},
            ],
            "template_id": "template.visual-content@1",
            "protocol": "quick",
            "sampling_profile": "robustness",
            "strict_attribution": True,
        }
        code, content_type, body = _request(
            base,
            "/v1/comparisons/preview",
            method="POST",
            data=json.dumps(request).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert (code, content_type) == (
            HTTPStatus.OK,
            "application/json",
        )
        preview = json.loads(body)["preview"]
        assert preview["kind"] == "suite"
        assert preview["profile"]["id"] == request["template_id"]
        assert preview["template_id"] == request["template_id"]
        assert preview["protocol"] == "quick"
        assert preview["strict_attribution"] is True
        assert preview["difference"]["count"] == 1
        assert preview["render_count"] == 8
        assert preview["coverage"]["pair_count"] > 0

        code, content_type, body = _request(
            base,
            "/v1/comparisons",
            method="POST",
            data=json.dumps(
                {
                    **request,
                    "preview_fingerprint": preview["fingerprint"],
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )

        assert (code, content_type) == (
            HTTPStatus.ACCEPTED,
            "application/json",
        )
        run = json.loads(body)["run"]
        assert run["fingerprint"] == preview["fingerprint"]
        assert run["strict_attribution"] is True
        assert run["progress"] == {
            "state": "queued",
            "completed": 0,
            "total": 8,
            "succeeded": 0,
            "failed": 0,
        }
        assert len(run["cases"]) == 4
        first_case = run["cases"][0]
        assert [variant["state"] for variant in first_case["variants"]] == [
            "queued",
            "queued",
        ]
        assert {
            variant["job"]["effective"]["params"]["seed"]
            for variant in first_case["variants"]
        } == {first_case["seed"]}
        assert {
            variant["job"]["effective"]["params"]["sampler"]
            for variant in first_case["variants"]
        } == {first_case["sampler"]}
        assert all(
            variant["job"]["effective"]["output"]["format"] == "webp"
            for case in run["cases"]
            for variant in case["variants"]
        )
        code, _content_type, body = _request(
            base,
            f"/v1/comparisons/{run['id']}",
            method="PUT",
            data=json.dumps({"name": "Reference comparison"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.OK
        assert json.loads(body)["run"]["name"] == "Reference comparison"
        code, _content_type, body = _request(
            base,
            f"/v1/comparisons/{run['id']}",
            method="DELETE",
        )
        assert code == HTTPStatus.CONFLICT
        assert json.loads(body)["error"]["code"] == "comparison_active"

        first_variant = first_case["variants"][0]
        submitted = jobs.get(first_variant["job_id"])
        result = (
            job_output
            / submitted.output_subdir
            / "comparison-result.webp"
        )
        result.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (1024, 1024), "navy").save(
            result,
            format="WEBP",
        )
        claimed = jobs.claim_next()
        assert claimed is not None
        assert claimed.job_id == submitted.job_id
        jobs.complete(submitted.job_id, [key_of(catalog, result)])

        code, _content_type, body = _request(
            base,
            f"/v1/comparisons/{run['id']}",
        )
        assert code == HTTPStatus.OK
        detail = json.loads(body)["run"]
        completed = detail["cases"][0]["variants"][0]
        assert completed["state"] == "succeeded"
        assert completed["image"]["format"] == "webp"
        assert completed["image"]["path"].endswith(
            "comparison-result.webp"
        )
        code, _content_type, body = _request(
            base,
            "/v1/images?limit=100",
        )
        assert code == HTTPStatus.OK
        gallery = json.loads(body)
        assert gallery["images"] == []
        assert gallery["total"] == 0

        code, content_type, image_body = _request(
            base,
            completed["image"]["urls"]["image"],
        )
        assert (code, content_type) == (HTTPStatus.OK, "image/webp")
        assert image_body
        code, content_type, thumbnail_body = _request(
            base,
            completed["image"]["urls"]["thumbnail"],
        )
        assert (code, content_type) == (HTTPStatus.OK, "image/webp")
        assert thumbnail_body

        code, _content_type, body = _request(
            base,
            "/v1/comparisons",
        )
        listing = json.loads(body)
        assert code == HTTPStatus.OK
        assert "options" not in listing
        opt_code, _opt_ct, opt_body = _request(
            base,
            "/v1/comparisons/options",
        )
        assert opt_code == HTTPStatus.OK
        comp_options = json.loads(opt_body)["options"]
        assert comp_options["models"] == [
            "krea2/base.safetensors",
            "krea2/target.safetensors",
        ]
        assert {
            template["id"]
            for template in comp_options["templates"]
        } >= {
            "template.visual-content@1",
            "template.people-consistency@1",
            "template.human-expressions@1",
            "template.adult-intimate-expressions@1",
            "template.adult-capability@1",
            "template.chinese-woman-poses@1",
        }
        assert comp_options["limits"]["max_renders"] == 64
        assert listing["runs"][0]["id"] == run["id"]
        assert listing["runs"][0]["strict_attribution"] is True
        assert listing["runs"][0]["progress"]["succeeded"] == 1
        empty_summary = listing["runs"][0]["review_summary"]
        assert empty_summary["revision"] == 0
        assert empty_summary["completed_cases"] == 0
        assert empty_summary["remaining_cases"] == 4
        assert empty_summary["decision_counts"] == {
            "a": 0,
            "b": 0,
            "same": 0,
        }
        assert empty_summary["defect_count"] == 0
        assert empty_summary["hard_failure_count"] == 0

        code, _content_type, body = _request(
            base,
            f"/v1/comparisons/{run['id']}/review",
            method="PUT",
            data=json.dumps(
                {
                    "expected_revision": 0,
                    "cases": {
                        first_case["id"]: {
                            "decision": "a",
                            "preferred_variant_id": "configuration-b",
                        }
                    },
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.BAD_REQUEST
        assert json.loads(body)["error"]["code"] == (
            "invalid_comparison_review"
        )
        assert "preferred_variant_id must be null" in json.loads(body)[
            "error"
        ]["message"]

        review_request = {
            "expected_revision": 0,
            "blind": True,
            "cases": {
                first_case["id"]: {
                    "decision": "a",
                    "defects": {"configuration-a": ["anatomy"]},
                    "notes": "Check the first result.",
                }
            },
            "overall": "hold",
            "notes": "Collect another seed.",
        }
        code, _content_type, body = _request(
            base,
            f"/v1/comparisons/{run['id']}/review",
            method="PUT",
            data=json.dumps(review_request).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.OK
        review = json.loads(body)["review"]
        review_summary = json.loads(body)["review_summary"]
        assert review["revision"] == 1
        assert review["overall"] == "hold"
        assert review_summary["completed_cases"] == 1
        assert review_summary["remaining_cases"] == 3
        assert review_summary["decision_counts"]["a"] == 1
        assert review_summary["defect_counts"] == {"anatomy": 1}
        assert review_summary["hard_failure_count"] == 1
        assert review_summary["overall"] == "hold"

        code, _content_type, body = _request(
            base,
            f"/v1/comparisons/{run['id']}",
        )
        assert code == HTTPStatus.OK
        detail = json.loads(body)["run"]
        assert detail["review"] == review
        assert detail["review_summary"] == review_summary

        code, content_type, body = _request(
            base,
            f"/v1/comparisons/{run['id']}/export?format=json",
        )
        assert (code, content_type) == (HTTPStatus.OK, "application/json")
        exported = json.loads(body)
        assert exported["review"]["revision"] == 1
        assert exported["review_summary"] == review_summary
        assert exported["run"]["id"] == run["id"]
        with urlopen(
            base + f"/v1/comparisons/{run['id']}/export?format=json",
            timeout=5,
        ) as response:
            assert response.headers["Content-Disposition"] == (
                f'attachment; filename="comparison-{run["id"]}.json"'
            )

        code, content_type, body = _request(
            base,
            f"/v1/comparisons/{run['id']}/export?format=markdown",
        )
        assert (code, content_type) == (HTTPStatus.OK, "text/markdown")
        assert b"## Review summary" in body
        assert b"Completed cases: 1/4" in body
        assert b"Hard failures: 1 across 1 case" in body
        assert b"## Stored review" in body
        assert b"Collect another seed." in body

        code, _content_type, body = _request(
            base,
            f"/v1/comparisons/{run['id']}/review",
            method="PUT",
            data=json.dumps(review_request).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.CONFLICT
        assert json.loads(body)["error"]["code"] == (
            "comparison_review_conflict"
        )

        result.unlink()
        # A file removed by hand leaves the index at the next listing.
        catalog.reconcile()
        code, _content_type, body = _request(
            base,
            f"/v1/comparisons/{run['id']}",
        )
        missing = json.loads(body)["run"]
        assert code == HTTPStatus.OK
        assert missing["cases"][0]["variants"][0]["state"] == "missing"
        assert missing["progress"]["failed"] == 1
        assert len(jobs.cancel_queued_jobs()) == 7
        run_directory = job_output / "compare" / run["id"]
        # Another of the run's outputs is still in the store.
        Image.new("RGB", (64, 64), "navy").save(result.parent / "other.webp", format="WEBP")
        other_record = catalog.resolve_key(key_of(catalog, result.parent / "other.webp"))
        assert run_directory.is_dir()
        code, _content_type, body = _request(
            base,
            f"/v1/comparisons/{run['id']}",
            method="DELETE",
        )
        assert code == HTTPStatus.NO_CONTENT
        assert body == b""
        assert not run_directory.exists()
        assert list(catalog.blob_store.list(f"workspaces/owner/compare/{run['id']}/")) == []
        with pytest.raises(ImageNotFoundError):
            catalog.get(other_record.image_id)
        code, _content_type, body = _request(
            base,
            f"/v1/comparisons/{run['id']}",
        )
        assert code == HTTPStatus.NOT_FOUND
        code, _content_type, body = _request(base, "/v1/comparisons")
        assert code == HTTPStatus.OK
        assert json.loads(body)["runs"] == []

        large_request = {
            "kind": "suite",
            "configurations": [
                {"model": config.dit_model_name},
                {"model": "krea2/target.safetensors"},
            ],
            "template_id": "template.chinese-woman-poses@1",
            "protocol": "deep",
            "include_sensitive": True,
        }
        code, _content_type, body = _request(
            base,
            "/v1/comparisons/preview",
            method="POST",
            data=json.dumps(large_request).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.OK
        large_preview = json.loads(body)["preview"]
        assert len(large_preview["cases"]) == 32
        code, _content_type, body = _request(
            base,
            "/v1/comparisons",
            method="POST",
            data=json.dumps(
                {
                    **large_request,
                    "preview_fingerprint": large_preview["fingerprint"],
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.ACCEPTED
        large_run = json.loads(body)["run"]
        large_review = {
            "expected_revision": 0,
            "cases": {
                case["id"]: {
                    "decision": "same",
                    "notes": "𠮷" * 2_000,
                }
                for case in large_run["cases"]
            },
            "notes": "𠮷" * 4_000,
        }
        large_review_body = json.dumps(
            large_review,
            ensure_ascii=False,
        ).encode()
        assert len(large_review_body) > MAX_JOB_REQUEST_BYTES
        assert len(large_review_body) <= MAX_COMPARISON_REVIEW_REQUEST_BYTES
        code, _content_type, body = _request(
            base,
            f"/v1/comparisons/{large_run['id']}/review",
            method="PUT",
            data=large_review_body,
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.OK
        assert json.loads(body)["review_summary"]["completed_cases"] == 32
        assert len(jobs.cancel_queued_jobs()) == 64
        code, _content_type, body = _request(
            base,
            f"/v1/comparisons/{large_run['id']}",
            method="DELETE",
        )
        assert code == HTTPStatus.NO_CONTENT
        assert body == b""

    with sqlite3.connect(jobs.path) as connection:
        persisted = connection.execute(
            "SELECT run_json FROM comparison_runs WHERE run_id = ?",
            (run["id"],),
        ).fetchone()
    assert persisted is None


def test_http_api_retention_removes_terminal_comparison_outputs(tmp_path):
    runtime = RuntimeStatus("source")
    state = tmp_path / "state"
    job_output = tmp_path / "media" / "workspaces" / "owner"
    output = job_output / "batch" / "prompts"
    catalog = catalog_for(output, state)
    config = WorkflowConfig(
        output_dir=str(output),
        job_output_dir=str(job_output),
        model_root=str(tmp_path / "models"),
    )

    with SubmittedJobQueue(state) as jobs:
        server = HttpApiServer(
            "127.0.0.1",
            0,
            catalog,
            runtime,
            jobs,
            config,
        )
        for index in range(MAX_COMPARISON_RUNS + 1):
            server.comparisons.create(
                {
                    "schema": COMPARISON_STORE_VERSION,
                    "id": f"{index:032x}",
                    "name": f"Comparison {index}",
                    "created_at": f"2026-01-01T00:00:{index:03d}Z",
                    "cases": [],
                }
            )
        oldest_directory = job_output / "compare" / f"{0:032x}"
        oldest_directory.mkdir(parents=True)
        (oldest_directory / "result.webp").write_bytes(b"result")

        with server:
            with sqlite3.connect(jobs.path) as connection:
                retained = connection.execute(
                    "SELECT COUNT(*) FROM comparison_runs"
                ).fetchone()[0]
            assert retained == MAX_COMPARISON_RUNS
            assert all(
                item["id"] != f"{0:032x}"
                for item in server.comparisons.list_recent(limit=100)
            )
            assert not oldest_directory.exists()


def test_http_api_retention_rechecks_active_candidate_before_deletion(
    tmp_path,
    monkeypatch,
):
    runtime = RuntimeStatus("source")
    state = tmp_path / "state"
    job_output = tmp_path / "media" / "workspaces" / "owner"
    output = job_output / "batch" / "prompts"
    catalog = catalog_for(output, state)
    config = WorkflowConfig(
        output_dir=str(output),
        job_output_dir=str(job_output),
        model_root=str(tmp_path / "models"),
    )
    run_id = "0123456789abcdef0123456789abcdef"

    with (
        SubmittedJobQueue(state) as jobs,
        HttpApiServer(
            "127.0.0.1",
            0,
            catalog,
            runtime,
            jobs,
            config,
        ) as server,
    ):
        job = jobs.submit_many(
            [
                {
                    "prompt": "active comparison",
                    "output": {
                        "subdir": f"compare/{run_id}/case/result",
                    },
                }
            ],
            config,
            allow_reserved_output=True,
        )[0]
        server.comparisons.create(
            {
                "schema": COMPARISON_STORE_VERSION,
                "id": run_id,
                "name": "Active comparison",
                "created_at": "2026-01-01T00:00:00Z",
                "cases": [
                    {"variants": [{"job_id": job.job_id}]}
                ],
            }
        )
        run_directory = job_output / "compare" / run_id
        run_directory.mkdir(parents=True)
        (run_directory / "partial.webp").write_bytes(b"partial")
        monkeypatch.setattr(
            server.comparisons,
            "retention_candidates",
            lambda _active: [run_id],
        )

        server.run_service.prune_comparison_runs()

        assert server.comparisons.get(run_id)["id"] == run_id
        assert run_directory.is_dir()


def test_http_api_prepares_and_queues_identity_references(tmp_path):
    runtime = RuntimeStatus("source")
    state = tmp_path / "state"
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", state)
    model_root = tmp_path / "models"
    config = WorkflowConfig(
        output_dir=str(tmp_path / "media" / "workspaces" / "owner" / "batch" / "prompts"),
        job_output_dir=str(tmp_path / "media" / "workspaces" / "owner"),
        model_root=str(model_root),
        width=1_408,
        height=1_408,
    )
    identity_lora = model_root / "loras" / bundled_asset("identity")
    identity_lora.parent.mkdir(parents=True)
    identity_lora.touch()
    text_encoder = (
        model_root / "text_encoders" / config.text_encoder_model_name
    )
    text_encoder.parent.mkdir(parents=True)
    save_file(
        {"model.visual.layer.weight": torch.zeros(1, dtype=torch.bfloat16)},
        text_encoder,
    )
    upload = BytesIO()
    Image.new("RGBA", (3_000, 1_500), (20, 40, 60, 128)).save(
        upload,
        format="PNG",
    )

    with (
        SubmittedJobQueue(state) as jobs,
        HttpApiServer(
            "127.0.0.1",
            0,
            catalog,
            runtime,
            jobs,
            config,
        ) as server,
    ):
        host, port = server.address
        base = f"http://{host}:{port}"
        code, content_type, body = _request(
            base,
            "/v1/identity-references",
            method="POST",
            data=upload.getvalue(),
            headers={"Content-Type": "image/png"},
        )
        assert (code, content_type) == (
            HTTPStatus.CREATED,
            "application/json",
        )
        reference = json.loads(body)["reference"]
        assert reference["source_width"] == 3_000
        assert reference["source_height"] == 1_500
        assert reference["width"] == 2_048
        assert reference["height"] == 1_024
        assert reference["resized"] is True

        code, content_type, body = _request(
            base,
            "/v1/identity-references",
        )
        assert (code, content_type) == (HTTPStatus.OK, "application/json")
        assert json.loads(body)["references"] == [
            {
                "id": reference["id"],
                "width": 2_048,
                "height": 1_024,
                "source_width": 2_048,
                "source_height": 1_024,
                "resized": False,
                "url": reference["url"],
                "thumbnail_url": reference["thumbnail_url"],
            }
        ]

        code, content_type, body = _request(
            base,
            reference["thumbnail_url"],
        )
        assert (code, content_type) == (HTTPStatus.OK, "image/webp")
        with Image.open(BytesIO(body)) as thumbnail:
            assert thumbnail.format == "WEBP"
            assert max(thumbnail.size) == 128

        code, content_type, body = _request(base, reference["url"])
        assert (code, content_type) == (HTTPStatus.OK, "image/png")
        with Image.open(BytesIO(body)) as prepared:
            assert prepared.mode == "RGB"
            assert prepared.size == (2_048, 1_024)

        code, _content_type, body = _request(
            base,
            "/v1/jobs",
            method="POST",
            data=json.dumps(
                {
                    "prompt": "put this person in a quiet bookshop",
                    "references": {"mode": "identity", "images": {"subject": [reference["id"]]}},
                    "params": {"width": 1_408, "height": 1_408},
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.ACCEPTED
        job = json.loads(body)["job"]
        assert job["request"]["references"] == {
            "mode": "identity", "images": {"subject": [reference["id"]]},
        }
        assert job["effective"]["params"]["sampler"] == "euler"
        assert job["effective"]["params"]["scheduler"] == "simple"
        # The mode's identity adapter is planned, not one of the user's LoRAs.
        assert job["effective"]["params"]["loras"] == []

        render = jobs.get(job["id"]).render_config(config)
        assert Path(render.reference_paths("subject")[0]).is_file()
        assert render.run_tiled_redraw is False


def test_http_api_uploads_and_queues_depth_structure_control(tmp_path):
    runtime = RuntimeStatus("source")
    state = tmp_path / "state"
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", state)
    model_root = tmp_path / "models"
    config = WorkflowConfig(
        output_dir=str(tmp_path / "media" / "workspaces" / "owner" / "batch" / "prompts"),
        job_output_dir=str(tmp_path / "media" / "workspaces" / "owner"),
        model_root=str(model_root),
        width=1_024,
        height=1_024,
    )
    dit = model_root / "diffusion_models" / config.dit_model_name
    dit.parent.mkdir(parents=True)
    write_krea2_checkpoint(dit)
    control_model = (
        model_root / "controlnet" / bundled_asset("depth_control")
    )
    control_model.parent.mkdir(parents=True)
    control_model.touch()
    depth_model = (
        model_root
        / "depth_anything"
        / bundled_asset("depth_estimator")
    )
    depth_model.mkdir(parents=True)
    for name in depth_estimation.DEPTH_MODEL_FILES:
        (depth_model / name).touch()
    text_encoder = (
        model_root / "text_encoders" / config.text_encoder_model_name
    )
    text_encoder.parent.mkdir(parents=True)
    save_file(
        {"model.visual.layer.weight": torch.zeros(1, dtype=torch.bfloat16)},
        text_encoder,
    )
    upload = BytesIO()
    Image.new("RGB", (1_200, 800), "teal").save(upload, format="PNG")

    with (
        SubmittedJobQueue(state) as jobs,
        HttpApiServer(
            "127.0.0.1",
            0,
            catalog,
            runtime,
            jobs,
            config,
        ) as server,
    ):
        host, port = server.address
        base = f"http://{host}:{port}"
        defaults = json.loads(_request(base, "/v1/defaults")[2])
        # The MCP server sizes its generations for the default model.
        from imago.mcp_server import ImagoApiClient
        default_ref = defaults["options"]["model_backends"][defaults["params"]["model"]]
        default_backend = defaults["options"]["backend_families"][default_ref["backend_id"]]
        assert ImagoApiClient(base).canvas_multiple() == default_backend["resolution"]["multiple"]
        capability = defaults["options"]["structure_control"]
        assert capability["available"] is True
        assert capability["compatible_models"] == [
            config.dit_model_name
        ]
        assert capability["default_mode"] == "fast"
        assert [
            (mode["id"], mode["available"], mode["compatible_models"])
            for mode in capability["modes"]
        ] == [
            ("fast", True, [config.dit_model_name]),
            ("fidelity", False, []),
        ]
        assert "types" not in capability and "default_type" not in capability
        assert [
            (
                mode["id"],
                mode["available"],
                mode.get("compatible_models"),
            )
            for mode in defaults["options"]["visual_relay_modes"]
        ] == [
            ("off", True, None),
            ("fast", True, [config.dit_model_name]),
            ("fidelity", False, []),
        ]

        identity_adapter = model_root / "loras" / bundled_asset("identity")
        identity_adapter.parent.mkdir(parents=True)
        identity_adapter.touch()
        refreshed = json.loads(_request(base, "/v1/defaults")[2])
        assert refreshed["options"]["structure_control"]["modes"][1] == {
            "id": "fidelity",
            "label": "High fidelity",
            "description": (
                "Also use Identity guidance and a clean source latent "
                "to retain the subject more closely."
            ),
            "available": True,
            "compatible_models": [config.dit_model_name],
        }
        assert refreshed["options"]["visual_relay_modes"][2][
            "compatible_models"
        ] == [config.dit_model_name]

        code, _content_type, body = _request(
            base,
            "/v1/identity-references",
            method="POST",
            data=upload.getvalue(),
            headers={"Content-Type": "image/png"},
        )
        assert code == HTTPStatus.CREATED
        reference = json.loads(body)["reference"]

        code, _content_type, body = _request(
            base,
            "/v1/jobs",
            method="POST",
            data=json.dumps(
                {
                    "prompt": "turn this composition into a paper diorama",
                    "references": {
                        "mode": "structure",
                        "images": {"structure": [reference["id"]]},
                        "variant": "fidelity",
                        "strength": 0.9,
                    },
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.ACCEPTED
        job = json.loads(body)["job"]
        assert job["request"]["references"] == {
            "mode": "structure",
            "images": {"structure": [reference["id"]]},
            "variant": "fidelity",
            "strength": 0.9,
        }
        render = jobs.get(job["id"]).render_config(config)
        assert Path(render.reference_paths("structure")[0]).is_file()
        assert render.reference_variant == "fidelity"
        assert render.reference_strength == 0.9

        code, _content_type, body = _request(
            base,
            "/v1/jobs",
            method="POST",
            data=json.dumps(
                {
                    "prompt": "missing input",
                    "references": {"mode": "structure", "images": {"structure": ["f" * 32]}},
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.BAD_REQUEST
        assert json.loads(body)["error"]["code"] == "invalid_job"


def test_http_api_uploads_and_queues_ordered_style_references(
    tmp_path,
    monkeypatch,
):
    runtime = RuntimeStatus("source")
    state = tmp_path / "state"
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", state)
    config = WorkflowConfig(
        output_dir=str(tmp_path / "media" / "workspaces" / "owner" / "batch" / "prompts"),
        job_output_dir=str(tmp_path / "media" / "workspaces" / "owner"),
    )
    monkeypatch.setattr(
        job_requests,
        "validate_reference_models",
        lambda *_args: None,
    )

    with (
        SubmittedJobQueue(state) as jobs,
        HttpApiServer(
            "127.0.0.1",
            0,
            catalog,
            runtime,
            submitted_jobs=jobs,
            job_config=config,
            identity_references=IdentityReferenceStore(
                state,
                jobs.active_reference_ids,
            ),
        ) as server,
    ):
        host, port = server.address
        base = f"http://{host}:{port}"
        reference_ids = []
        for color in ("navy", "gold"):
            upload = BytesIO()
            Image.new("RGB", (800, 600), color).save(upload, format="PNG")
            code, _content_type, body = _request(
                base,
                "/v1/identity-references",
                method="POST",
                data=upload.getvalue(),
                headers={"Content-Type": "image/png"},
            )
            assert code == HTTPStatus.CREATED
            reference_ids.append(
                json.loads(body)["reference"]["id"]
            )

        code, _content_type, body = _request(
            base,
            "/v1/jobs",
            method="POST",
            data=json.dumps(
                {
                    "prompt": "A pavilion in this visual language",
                    "references": {"mode": "style", "images": {"style": reference_ids}},
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.ACCEPTED
        submitted = json.loads(body)["job"]
        assert submitted["request"]["references"] == {
            "mode": "style", "images": {"style": reference_ids},
        }
        assert jobs.active_reference_ids() == set(reference_ids)

        render = jobs.get(submitted["id"]).render_config(config)
        assert render.references == tuple(
            ("style", str(Path(state) / "identity-references" / f"{reference_id}.png"), reference_id)
            for reference_id in reference_ids
        )

        claimed = jobs.claim_next()
        assert claimed is not None
        jobs.complete(claimed.job_id, ["workspaces/owner/create/style-reference.png"])
        assert jobs.active_reference_ids() == set()


def test_http_api_publishes_the_generation_defaults(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    workspace = tmp_path / "media" / "workspaces" / "owner"
    config = WorkflowConfig(
        output_dir=str(workspace / "batch" / "prompts"),
        job_output_dir=str(workspace),
        seed=100,
        width=1024,
        height=1024,
        steps=9,
        loras=[("portrait-style.safetensors", 0.5)],
    )
    with (
        SubmittedJobQueue(tmp_path / "state") as jobs,
        HttpApiServer(
            "127.0.0.1", 0, catalog, runtime, jobs, config
        ) as server,
    ):
        host, port = server.address
        base = f"http://{host}:{port}"

        code, content_type, body = _request(base, "/v1/defaults")

        assert code == HTTPStatus.OK
        assert content_type == "application/json"
        payload = json.loads(body)
        assert payload["default_recipe_id"] == "default"
        assert payload["original_recipe_id"] == "default"
        assert payload["prompt"] == ""
        assert payload["params"]["width"] == 1024
        assert payload["params"]["height"] == 1024
        assert payload["params"]["steps"] == 9
        assert payload["params"]["seed"] == 100
        assert payload["params"]["sampler"] == "er_sde"
        assert payload["params"]["visual_relay_mode"] == "off"
        assert (
            payload["params"]["visual_relay_source_prefix"]
            == config.visual_relay_source_prefix
        )
        assert (
            payload["params"]["visual_relay_target_prefix"]
            == config.visual_relay_target_prefix
        )
        assert payload["params"]["loras"] == [
            {
                "name": "portrait-style.safetensors",
                "strength": 0.5,
                "triggers": [],
            }
        ]
        assert payload["output"] == {
            "subdir": "",
            "format": "jpg",
            # The workspace area jobs write below, as a store key prefix.
            "root": "workspaces/owner/",
        }
        # Every backend toggle at its configured value.
        from imago.backends.base import BACKEND_TOGGLES
        assert payload["toggles"] == {
            toggle: getattr(config, toggle) for toggle in BACKEND_TOGGLES
        }
        # The published defaults must match what an inheriting job renders.
        code, _content_type, submitted = _request(
            base,
            "/v1/jobs",
            method="POST",
            data=json.dumps({"prompt": "a quiet street"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.ACCEPTED
        effective = json.loads(submitted)["job"]["effective"]["params"]
        assert effective == payload["params"]

        code, _content_type, body = _request(base, "/v1/defaults?verbose=1")
        assert code == HTTPStatus.BAD_REQUEST
        assert json.loads(body)["error"]["code"] == "invalid_request"


def test_defaults_discovery_does_not_block_submissions(tmp_path, monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    calls = []

    def options(_cfg):
        calls.append(1)
        entered.set()
        assert release.wait(5)
        return {"cached": True}

    monkeypatch.setattr(composer_options, "build_composer_options", options)
    config = WorkflowConfig(
        output_dir=str(tmp_path / "media" / "workspaces" / "owner" / "batch" / "prompts"), job_output_dir=str(tmp_path / "media" / "workspaces" / "owner"),
        model_root=str(tmp_path / "models"), loras=[],
    )
    with SubmittedJobQueue(tmp_path / "state") as jobs, HttpApiServer(
        "127.0.0.1", 0, catalog_for(config.output_dir, tmp_path / "state"),
        RuntimeStatus("source"), jobs, config, backfill_thumbnails=False,
    ) as server:
        host, port = server.address
        base = f"http://{host}:{port}"
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(_request, base, "/v1/defaults")
            try:
                assert entered.wait(5)
                code, _, body = _request(base, "/v1/jobs", method="POST",
                    data=json.dumps({"prompt": "urgent"}).encode(),
                    headers={"Content-Type": "application/json"})
                assert code == HTTPStatus.ACCEPTED
                assert json.loads(body)["job"]["request"]["prompt"] == "urgent"
            finally:
                release.set()
            assert pending.result(5)[0] == HTTPStatus.OK
        assert _request(base, "/v1/defaults")[0] == HTTPStatus.OK
        assert len(calls) == 1


def test_composer_cache_invalidates_for_model_sidecars(tmp_path, monkeypatch):
    root = tmp_path / "models"
    collection = root / "loras" / "characters"
    collection.mkdir(parents=True)
    manifest = collection / ".imago-collection.json"
    manifest.write_text("{}")
    calls = []
    monkeypatch.setattr(composer_options, "build_composer_options", lambda _cfg: {"call": len(calls)})
    original = composer_options.build_composer_options

    def options(cfg):
        calls.append(1)
        return original(cfg)

    monkeypatch.setattr(composer_options, "build_composer_options", options)
    config = WorkflowConfig(model_root=str(root), loras=[])
    api = HttpApiServer("127.0.0.1", 0, catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state"),
                        RuntimeStatus("source"), job_config=config, backfill_thumbnails=False)
    assert api.defaults_service.composer_options(config) == {"call": 1}
    assert api.defaults_service.composer_options(config) == {"call": 1}
    manifest.write_text('{"changed": true}')
    assert api.defaults_service.composer_options(config) == {"call": 2}


def _recipe_payload(name: str = "Portrait") -> dict:
    return {
        "name": name,
        "description": "Soft editorial portrait settings",
        "params": {
            "seed": "random",
            "width": 1376,
            "height": 2048,
            "steps": 10,
            "model": "krea2/krea2-moody-mix__v7.0-bf16.safetensors",
            "negative_prompt": "",
            "negative_guidance_strength": 0,
            "negative_guidance_steps": 5,
            "cfg": 1,
            "sampler": "euler",
            "scheduler": "simple",
            "loras": [
                {
                    "name": "grain.safetensors",
                    "strength": 0.4,
                    "triggers": [],
                },
                {
                    "name": "detail.safetensors",
                    "strength": -0.25,
                    "triggers": [],
                },
            ],
        },
        "enhancement": JobEnhancement.from_config(WorkflowConfig()).as_json(),
        "output": {"subdir": "portraits", "format": "webp"},
    }


def test_http_api_crud_for_generation_recipes(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    store = RecipeStore(tmp_path / "state")
    config = WorkflowConfig(
        output_dir=str(tmp_path / "media" / "workspaces" / "owner" / "batch" / "prompts"),
        job_output_dir=str(tmp_path / "media" / "workspaces" / "owner"),
    )
    with HttpApiServer(
        "127.0.0.1",
        0,
        catalog,
        runtime,
        job_config=config,
        recipes=store,
    ) as server:
        host, port = server.address
        base = f"http://{host}:{port}"
        payload = _recipe_payload()
        code, _content_type, body = _request(
            base,
            "/v1/recipes",
            method="POST",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.CREATED
        created = json.loads(body)["recipe"]
        assert created["name"] == "Portrait"
        assert "prompt" not in created
        assert created["params"]["seed"] == "random"
        assert created["params"]["loras"] == _recipe_payload()["params"]["loras"]
        recipe_id = created["id"]

        code, _content_type, body = _request(base, "/v1/recipes")
        assert code == HTTPStatus.OK
        listed = json.loads(body)
        assert listed["default_recipe_id"] == "default"
        assert listed["original_recipe_id"] == "default"
        assert listed["recipes"][1] == created
        assert listed["recipes"][0]["id"] == "default"

        code, _content_type, body = _request(
            base,
            "/v1/recipes/default",
            method="PUT",
            data=json.dumps(_recipe_payload("Renamed Original")).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.CONFLICT
        assert json.loads(body)["error"] == {
            "code": "protected_recipe",
            "message": "the Original recipe cannot be updated",
        }
        code, _content_type, body = _request(
            base,
            "/v1/recipes/default",
            method="DELETE",
        )
        assert code == HTTPStatus.CONFLICT
        assert json.loads(body)["error"] == {
            "code": "protected_recipe",
            "message": "the Original recipe cannot be deleted",
        }

        updated_payload = _recipe_payload("Portrait · Warm")
        updated_payload["params"]["steps"] = 11
        code, _content_type, body = _request(
            base,
            f"/v1/recipes/{recipe_id}",
            method="PUT",
            data=json.dumps(updated_payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.OK
        updated = json.loads(body)["recipe"]
        assert updated["id"] == recipe_id
        assert updated["created_at"] == created["created_at"]
        assert updated["name"] == "Portrait · Warm"
        assert "prompt" not in updated
        assert updated["params"]["steps"] == 11
        assert updated["params"]["loras"] == updated_payload["params"]["loras"]

        fast_payload = _recipe_payload("Portrait · Fast")
        fast_payload["params"].update({
            "workflow": "fast",
            "steps": 4,
            "cfg": 1,
            "sampler": "euler",
            "scheduler": "simple",
        })
        code, _content_type, body = _request(
            base,
            f"/v1/recipes/{recipe_id}",
            method="PUT",
            data=json.dumps(fast_payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.OK
        updated = json.loads(body)["recipe"]
        assert updated["params"]["workflow"] == "fast"
        assert updated["params"]["steps"] == 4

        code, _content_type, _body = _request(
            base,
            f"/v1/recipes/{recipe_id}",
            method="DELETE",
        )
        assert code == HTTPStatus.NO_CONTENT
        remaining = json.loads(_request(base, "/v1/recipes")[2])
        assert remaining["total"] == 1
        assert [item["id"] for item in remaining["recipes"]] == ["default"]

    assert store.path.is_file()
    persisted = json.loads(store.path.read_text())
    assert persisted["version"] == RECIPE_STORE_VERSION
    assert all("prompt" not in recipe for recipe in persisted["recipes"])


def test_recipe_resolution_does_not_inherit_the_previous_recipe(tmp_path):
    config = WorkflowConfig(
        visual_relay_mode="off",
        visual_relay_source_prefix="baseline source",
        visual_relay_target_prefix="baseline target",
    )
    store = RecipeStore(tmp_path / "state", initial_config=config)
    store.initialize(config)
    first_payload = _recipe_payload("First")
    first_payload["params"]["seed"] = 1
    first_payload["params"]["visual_relay_source_prefix"] = "first source"
    second_payload = _recipe_payload("Second")
    second_payload["params"]["seed"] = 2
    first = store.create(first_payload)
    second = store.create(second_payload)

    first_config = store._resolve_recipe(first, config)
    second_after_first = store._resolve_recipe(second, first_config)
    second_direct = store._resolve_recipe(second, config)

    assert second_after_first.visual_relay_mode == "off"
    assert second_after_first.visual_relay_source_prefix == "baseline source"
    assert second_after_first.visual_relay_target_prefix == "baseline target"
    assert second_after_first == second_direct


def test_http_api_rejects_incomplete_and_duplicate_recipes(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    config = WorkflowConfig(
        output_dir=str(tmp_path / "media" / "workspaces" / "owner" / "batch" / "prompts"),
        job_output_dir=str(tmp_path / "media" / "workspaces" / "owner"),
    )
    with HttpApiServer(
        "127.0.0.1", 0, catalog, runtime, job_config=config
    ) as server:
        host, port = server.address
        base = f"http://{host}:{port}"
        payload = _recipe_payload()
        assert _request(
            base,
            "/v1/recipes",
            method="POST",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )[0] == HTTPStatus.CREATED
        code, _content_type, body = _request(
            base,
            "/v1/recipes",
            method="POST",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.BAD_REQUEST
        assert json.loads(body)["error"]["code"] == "invalid_recipe"

        incomplete = _recipe_payload("Incomplete")
        incomplete["params"].pop("scheduler")
        code, _content_type, body = _request(
            base,
            "/v1/recipes",
            method="POST",
            data=json.dumps(incomplete).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.BAD_REQUEST
        assert "missing scheduler" in json.loads(body)["error"]["message"]

        incomplete = _recipe_payload("Missing enhancement")
        incomplete.pop("enhancement")
        code, _content_type, body = _request(
            base,
            "/v1/recipes",
            method="POST",
            data=json.dumps(incomplete).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.BAD_REQUEST
        assert "enhancement is required" in json.loads(body)["error"]["message"]

        invalid = _recipe_payload("Invalid")
        invalid["id"] = "client-owned"
        code, _content_type, body = _request(
            base,
            "/v1/recipes",
            method="POST",
            data=json.dumps(invalid).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.BAD_REQUEST
        assert "server-managed" in json.loads(body)["error"]["message"]

        # The composer's per-model step range guides the Studio's slider; a
        # recipe, like a job, takes any step count sampling accepts.
        invalid = _recipe_payload("Too many steps")
        invalid["params"]["steps"] = 101
        code, _content_type, body = _request(
            base,
            "/v1/recipes",
            method="POST",
            data=json.dumps(invalid).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.BAD_REQUEST
        assert "steps must be between 1 and 100" in json.loads(body)["error"]["message"]

        invalid = _recipe_payload("Wrong Fast steps")
        invalid["params"].update({
            "workflow": "fast",
            "steps": 6,
        })
        code, _content_type, body = _request(
            base,
            "/v1/recipes",
            method="POST",
            data=json.dumps(invalid).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.BAD_REQUEST
        assert (
            json.loads(body)["error"]["message"]
            == "params.steps must be 4 for the fast workflow"
        )

        invalid = _recipe_payload("Unknown sampler")
        invalid["params"]["sampler"] = "not-a-sampler"
        code, _content_type, body = _request(
            base,
            "/v1/recipes",
            method="POST",
            data=json.dumps(invalid).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.BAD_REQUEST
        assert "sampler must be one of" in json.loads(body)["error"]["message"]

        invalid = _recipe_payload("Duplicate triggers")
        invalid["params"]["loras"][0]["triggers"] = ["grain", " grain "]
        code, _content_type, body = _request(
            base,
            "/v1/recipes",
            method="POST",
            data=json.dumps(invalid).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.BAD_REQUEST
        assert "duplicate trigger" in json.loads(body)["error"]["message"]

        invalid = _recipe_payload("Prompt is not recipe data")
        invalid["prompt"] = "a current composition"
        code, _content_type, body = _request(
            base,
            "/v1/recipes",
            method="POST",
            data=json.dumps(invalid).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.BAD_REQUEST
        assert json.loads(body)["error"]["message"] == (
            "unknown recipe field: prompt"
        )


def test_recipe_store_fails_closed_on_corrupt_state(tmp_path):
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    path = state_dir / "recipes.json"
    original = "{not valid JSON"
    path.write_text(original)
    store = RecipeStore(state_dir)

    with pytest.raises(OSError, match="invalid recipe store"):
        store.create(_recipe_payload())

    assert path.read_text() == original


def test_recipe_store_bootstraps_one_stable_original(tmp_path):
    config = WorkflowConfig(
        default_recipe_id="studio-default",
        prompt="  saved opening prompt  ",
        seed=42,
        width=1024,
        height=1536,
        steps=20,
        loras=[("portrait.safetensors", 0.6)],
    )
    store = RecipeStore(
        tmp_path / "state",
        default_recipe_id=config.default_recipe_id,
        initial_config=config,
    )

    assert store.initialize(config) is True
    default = store.get_default()
    assert default.recipe_id == "studio-default"
    assert default.name == "Original"
    assert default.description == ""
    assert "prompt" not in default.as_json()
    assert default.settings["params"]["seed"] == 42
    assert default.settings["params"]["width"] == 1024
    assert default.settings["params"]["steps"] == 20
    assert default.settings["params"]["loras"] == [
        {
            "name": "portrait.safetensors",
            "strength": 0.6,
            "triggers": [],
        }
    ]

    reopened = RecipeStore(
        tmp_path / "state",
        default_recipe_id="studio-default",
        initial_config=replace(config, seed=999, steps=12),
    )
    assert reopened.initialize(replace(config, seed=999)) is False
    assert reopened.get_default() == default
    resolved = reopened.resolve_default(replace(config, seed=999, steps=12))
    assert resolved.prompt == config.prompt
    assert resolved.seed == 42
    assert resolved.steps == config.steps


def test_recipe_store_rejects_missing_configured_original(tmp_path):
    state = tmp_path / "state"
    first = RecipeStore(state)
    first.get_default()

    with pytest.raises(
        OSError,
        match="configured original recipe 'other' does not match 'default'",
    ):
        RecipeStore(
            state,
            default_recipe_id="other",
        ).get_default()


def test_recipe_store_reopens_owned_trigger_buckets(tmp_path):
    payload = _recipe_payload()
    payload["params"]["loras"][0].update(
        {
            "triggers": [],
            "trigger_disabled": True,
        }
    )
    state = tmp_path / "state"

    created = RecipeStore(state).create(payload)
    reopened = RecipeStore(state).list()

    assert reopened[1] == created
    assert reopened[1].as_json()["params"]["loras"][0] == {
        "name": payload["params"]["loras"][0]["name"],
        "strength": payload["params"]["loras"][0]["strength"],
        "triggers": [],
        "trigger_disabled": True,
    }


def test_recipe_store_requires_version_and_stable_metadata(
    tmp_path,
):
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    path = state_dir / "recipes.json"
    payload = _recipe_payload()
    path.write_text(
        json.dumps(
            {
                "version": RECIPE_STORE_VERSION,
                "original_recipe_id": "default",
                "default_recipe_id": "default",
                "recipes": [payload],
            }
        ),
    )

    with pytest.raises(OSError, match="stored recipe is missing"):
        RecipeStore(state_dir).list()

    path.write_text(json.dumps({"version": RECIPE_STORE_VERSION - 1, "recipes": []}))
    with pytest.raises(OSError, match="unsupported version"):
        RecipeStore(state_dir).list()


@pytest.mark.parametrize(
    "subdir",
    ["x" * 1025, "bad\0path", r"bad\path"],
)
def test_recipe_store_rejects_invalid_output_subdir(
    tmp_path,
    subdir,
):
    payload = _recipe_payload()
    payload["output"]["subdir"] = subdir

    with pytest.raises(ValueError, match="output.subdir"):
        RecipeStore(tmp_path / "state").create(payload)


def test_recipe_store_rejects_invalid_output_format(tmp_path):
    payload = _recipe_payload()
    payload["output"]["format"] = "gif"

    with pytest.raises(ValueError, match="output.format"):
        RecipeStore(tmp_path / "state").create(payload)


def test_recipe_store_keeps_memory_when_write_fails(
    tmp_path,
    monkeypatch,
):
    store = RecipeStore(tmp_path / "state")
    original = store.create(_recipe_payload())

    def fail_write(_recipes):
        raise OSError("disk full")

    monkeypatch.setattr(store, "_write_locked", fail_write)
    with pytest.raises(OSError, match="disk full"):
        store.create(_recipe_payload("Second"))

    assert store.list()[1:] == [original]


def test_http_api_persists_default_selection_without_mutating_original(
    tmp_path,
):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    config_file = tmp_path / "imago.toml"
    parser = build_config_parser()
    config_file.write_text(render_config_template(parser))
    config = WorkflowConfig(
        model_root=write_model_root(
            tmp_path / "models", ["grain.safetensors", "detail.safetensors"],
        ),
        output_dir=str(tmp_path / "media" / "workspaces" / "owner" / "batch" / "prompts"),
        job_output_dir=str(tmp_path / "media" / "workspaces" / "owner"),
        prompt="Independent service prompt",
        steps=8,
        width=2048,
        height=2048,
    )
    with (
        SubmittedJobQueue(tmp_path / "state") as jobs,
        HttpApiServer(
            "127.0.0.1",
            0,
            catalog,
            runtime,
            jobs,
            config,
            config_path=config_file,
            config_valid=config_options(parser),
        ) as server,
    ):
        host, port = server.address
        base = f"http://{host}:{port}"
        bootstrapped_config = config_file.read_bytes()
        original = _original_recipe(server.recipes)
        assert config._generation_recipe_revision == (
            f"{original.recipe_id}\0{original.updated_at}"
        )
        payload = _recipe_payload()
        payload["params"]["final_cleanup"] = True
        payload["enhancement"] = {"preset": "base-only", "revision": 1}
        payload["params"]["final_cleanup_strength"] = 0.55
        payload["params"]["tonal_balance"] = True
        code, _content_type, body = _request(
            base,
            "/v1/recipes",
            method="POST",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.CREATED
        selected = json.loads(body)["recipe"]
        code, _content_type, body = _request(
            base,
            "/v1/defaults",
            method="PUT",
            data=json.dumps({"recipe_id": selected["id"]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.OK
        response = json.loads(body)
        assert response["params"]["width"] == 1376
        assert response["params"]["height"] == 2048
        assert response["params"]["steps"] == 10
        assert response["params"]["final_cleanup"] is True
        assert response["params"]["final_cleanup_strength"] == 0.55
        assert response["params"]["tonal_balance"] is True
        assert response["params"]["loras"] == payload["params"]["loras"]
        assert response["params"]["seed"] == "random"
        assert response["default_recipe_id"] == selected["id"]
        assert response["original_recipe_id"] == "default"
        assert response["prompt"] == "Independent service prompt"
        assert response["output"]["format"] == "webp"
        assert "backup" not in response
        assert _original_recipe(server.recipes) == original
        assert config._generation_recipe_revision == (
            f"{selected['id']}\0{selected['updated_at']}"
        )
        assert config.run_tonal_balance is True
        assert config.run_final_cleanup is True
        assert config.final_cleanup_strength == 0.55
        code, _content_type, body = _request(
            base,
            f"/v1/recipes/{selected['id']}",
            method="DELETE",
        )
        assert code == HTTPStatus.CONFLICT
        assert json.loads(body)["error"]["message"] == (
            "the default recipe must be changed before it can be deleted"
        )

        defaults = json.loads(_request(base, "/v1/defaults")[2])
        assert defaults["params"] == response["params"]
        code, _content_type, body = _request(
            base,
            "/v1/jobs",
            method="POST",
            data=json.dumps({"prompt": "inherit the new defaults"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.ACCEPTED
        submitted_job = json.loads(body)["job"]
        effective = submitted_job["effective"]["params"]
        assert effective["steps"] == 10
        assert effective["width"] == 1376
        assert effective["final_cleanup"] is True
        assert effective["final_cleanup_strength"] == 0.55
        assert effective["tonal_balance"] is True
        assert effective["loras"] == payload["params"]["loras"]
        # The recipe's subdir is a folder of the workspace's create/ directory.
        assert submitted_job["request"]["output"] == {
            "subdir": "create/portraits",
            "format": "webp",
        }

        replacement = _recipe_payload()
        replacement["params"]["steps"] = 11
        replacement["enhancement"] = {"preset": "base-only", "revision": 1}
        replacement["output"] = {"subdir": "new-default", "format": "png"}
        assert _request(
            base,
            f"/v1/recipes/{selected['id']}",
            method="PUT",
            data=json.dumps(replacement).encode(),
            headers={"Content-Type": "application/json"},
        )[0] == HTTPStatus.OK
        updated_defaults = json.loads(_request(base, "/v1/defaults")[2])
        assert updated_defaults["prompt"] == "Independent service prompt"
        assert updated_defaults["params"]["steps"] == 11
        frozen = jobs.get(submitted_job["id"]).render_config(config)
        assert frozen.steps == 10
        assert frozen.subdir == "create/portraits"
        assert frozen.extension == "webp"
        assert _original_recipe(server.recipes) == original

    assert config_file.read_bytes() == bootstrapped_config
    reopened = RecipeStore(tmp_path / "state")
    default = reopened.get_default()
    assert default.recipe_id == selected["id"]
    assert default.name == "Portrait"
    assert "prompt" not in default.as_json()
    assert default.settings["params"]["width"] == 1376
    assert default.settings["params"]["steps"] == 11
    assert default.settings["params"]["seed"] == "random"
    assert default.settings["output"] == {
        "subdir": "new-default",
        "format": "png",
    }
    assert _original_recipe(reopened) == original
    restarted_config = WorkflowConfig(
        output_dir=str(tmp_path / "restarted" / "workspaces" / "owner" / "batch" / "prompts"),
        job_output_dir=str(tmp_path / "restarted" / "workspaces" / "owner"),
        prompt="Restarted independent prompt",
        steps=6,
        width=512,
        height=512,
    )
    with HttpApiServer(
        "127.0.0.1",
        0,
        catalog_for(restarted_config.output_dir, tmp_path / "restarted-catalog"),
        RuntimeStatus("source"),
        job_config=restarted_config,
        recipes=reopened,
    ) as restarted:
        host, port = restarted.address
        restored_defaults = json.loads(
            _request(f"http://{host}:{port}", "/v1/defaults")[2]
        )
    assert restored_defaults["prompt"] == "Restarted independent prompt"
    assert restored_defaults["default_recipe_id"] == selected["id"]
    assert restored_defaults["original_recipe_id"] == "default"
    assert restored_defaults["params"]["steps"] == 11
    assert restarted_config.steps == 11
    assert restarted_config.width == 1376


def test_http_api_selects_defaults_without_a_writable_config(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    config = WorkflowConfig(
        model_root=write_model_root(
            tmp_path / "models", ["grain.safetensors", "detail.safetensors"],
        ),
        output_dir=str(tmp_path / "media" / "workspaces" / "owner" / "batch" / "prompts"),
        job_output_dir=str(tmp_path / "media" / "workspaces" / "owner"),
        prompt="Independent service prompt",
    )
    payload = _recipe_payload()
    payload["enhancement"] = {"preset": "base-only", "revision": 1}

    with HttpApiServer(
        "127.0.0.1",
        0,
        catalog,
        runtime,
        job_config=config,
    ) as server:
        host, port = server.address
        base = f"http://{host}:{port}"
        code, _content_type, body = _request(
            base,
            "/v1/recipes",
            method="POST",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.CREATED
        recipe_id = json.loads(body)["recipe"]["id"]
        code, _content_type, body = _request(
            base,
            "/v1/defaults",
            method="PUT",
            data=json.dumps({"recipe_id": recipe_id}).encode(),
            headers={"Content-Type": "application/json"},
        )

    assert code == HTTPStatus.OK
    response = json.loads(body)
    assert response["prompt"] == "Independent service prompt"
    assert response["default_recipe_id"] == recipe_id
    assert response["original_recipe_id"] == "default"


def test_http_api_rejects_incomplete_recipe_without_persisting(
    tmp_path,
):
    state = tmp_path / "state"
    config = WorkflowConfig(
        output_dir=str(tmp_path / "media" / "workspaces" / "owner" / "batch" / "prompts"),
        job_output_dir=str(tmp_path / "media" / "workspaces" / "owner"),
    )
    payload = _recipe_payload()
    payload["output"] = {"subdir": "incomplete"}

    with HttpApiServer(
        "127.0.0.1",
        0,
        catalog_for(config.output_dir, state),
        RuntimeStatus("source"),
        job_config=config,
    ) as server:
        store_path = state / "recipes.json"
        original = store_path.read_bytes()
        host, port = server.address
        base = f"http://{host}:{port}"
        code, _content_type, body = _request(
            base,
            "/v1/recipes",
            method="POST",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )

    assert code == HTTPStatus.BAD_REQUEST
    assert "output.format is required" in json.loads(body)["error"]["message"]
    assert store_path.read_bytes() == original
    reopened = RecipeStore(state)
    reopened.get_default()
    assert reopened.default_recipe_id == "default"


def test_http_api_defaults_describe_what_the_deployment_offers(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    model_root = tmp_path / "models"
    (model_root / "diffusion_models" / "krea2").mkdir(parents=True)
    (model_root / "loras").mkdir(parents=True)
    for name in ("beta.safetensors", "alpha.safetensors", "notes.txt"):
        write_krea2_checkpoint(model_root / "diffusion_models" / "krea2" / name)
    (model_root / "vae").mkdir()
    for name in ("qwen.safetensors", "wan2.1-vae__f16.pth", "notes.txt"):
        (model_root / "vae" / name).write_bytes(b"")
    (model_root / "upscale_models").mkdir()
    for name in (
        "001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth",
        "4xNomosWebPhoto_RealPLKSR.pth",
        "custom-upscaler.pth",
    ):
        (model_root / "upscale_models" / name).write_bytes(b"")
    for name in ("grain.safetensors", "put_loras_here"):
        (model_root / "loras" / name).write_bytes(b"")
    girlslike = model_root / "loras" / "krea2" / "characters"
    girlslike.mkdir(parents=True)
    write_krea2_lora(girlslike / "girlslike-character__v1.0.0.safetensors")
    (girlslike / ".imago-collection.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "id": "girlslike",
                "label": "Characters",
                "category": "Characters",
                "kind": "character",
                "selection": "single",
                "description": "Named character adapters.",
                "items": [
                    {
                        "id": "character",
                        "label": "Character",
                        "path": "girlslike-character__v1.0.0.safetensors",
                        "version": "1.0.0",
                        "description": "Named character adapter.",
                        "default_strength": 1,
                        "min_strength": 0,
                        "max_strength": 1.5,
                        "step": 0.05,
                        "compatibility": {"base_models": ["krea2"]},
                    }
                ],
            }
        )
    )
    hidden = model_root / "loras" / "vendor"
    hidden.mkdir()
    (hidden / "vendor-hidden__v1.0.0.safetensors").write_bytes(b"")
    config = WorkflowConfig(
        output_dir=str(tmp_path / "media" / "workspaces" / "owner" / "batch" / "prompts"),
        job_output_dir=str(tmp_path / "media" / "workspaces" / "owner"),
        model_root=str(model_root),
    )
    identity_lora = model_root / "loras" / bundled_asset("identity")
    identity_lora.parent.mkdir(parents=True)
    identity_lora.write_bytes(b"")
    text_encoder = (
        model_root / "text_encoders" / config.text_encoder_model_name
    )
    text_encoder.parent.mkdir(parents=True)
    save_file(
        {
            "model.language_model.embed_tokens.weight": torch.zeros(
                1,
                dtype=torch.bfloat16,
            ),
        },
        text_encoder,
    )
    save_file(
        {"model.visual.layer.weight": torch.zeros(1, dtype=torch.bfloat16)},
        text_encoder,
    )

    with (
        SubmittedJobQueue(tmp_path / "state") as jobs,
        HttpApiServer(
            "127.0.0.1", 0, catalog, runtime, jobs, config
        ) as server,
    ):
        host, port = server.address
        base = f"http://{host}:{port}"
        code, _content_type, body = _request(base, "/v1/defaults")
        loras_code, _loras_ct, loras_body = _request(base, "/v1/loras")

    assert code == HTTPStatus.OK
    assert loras_code == HTTPStatus.OK
    options = json.loads(body)["options"]
    loras_payload = json.loads(loras_body)
    # Only real weight files are offered, in a stable order.
    assert options["models"] == ["krea2/alpha.safetensors", "krea2/beta.safetensors"]
    assert options["decode_vaes"] == [
        "qwen.safetensors",
        "wan2.1-vae__f16.pth",
    ]
    defaults = json.loads(body)
    assert defaults["params"]["decode_vae"] == (
        "qwen-image-16ch__bf16.safetensors"
    )
    assert "lora_collections" not in options
    assert loras_payload["lora_collections"] == [
        {
            "schema": 1,
            "id": "girlslike",
            "family": "krea2",
            "label": "Characters",
            "category": "Characters",
            "kind": "character",
            "selection": "single",
            "description": "Named character adapters.",
            "items": [
                {
                    "id": "character",
                    "label": "Character",
                    "path": (
                        "krea2/characters/girlslike-character__v1.0.0.safetensors"
                    ),
                    "version": "1.0.0",
                    "description": "Named character adapter.",
                    "default_strength": 1.0,
                    "min_strength": 0.0,
                    "max_strength": 1.5,
                    "recommended_min_strength": 0.0,
                    "recommended_max_strength": 1.5,
                    "step": 0.05,
                    "default_visible": True,
                    "sensitive": False,
                    "compatibility": {"base_models": ["krea2"]},
                    "trigger_policy": "optional",
                    "families": ["krea2"],
                }
            ],
        }
    ]
    assert bundled_asset("identity") not in {
        item["path"]
        for collection in loras_payload["lora_collections"]
        for item in collection["items"]
    }
    assert options["style_reference"] == {
        "available": False,
        "min_images": 1,
        "max_images": 2,
        "max_upload_bytes": 20 * 1024 * 1024,
    }
    assert options["structure_control"]["available"] is False
    assert options["structure_control"]["compatible_models"] == []
    assert [
        (mode["id"], mode["available"], mode["compatible_models"])
        for mode in options["structure_control"]["modes"]
    ] == [
        ("fast", False, []),
        ("fidelity", False, []),
    ]
    from imago import dlss5, image_description, prompt_styles, validation, visual_relay
    limits = options["limits"]
    assert limits == composer_options.composer_limits()
    assert {key: value for key, value in limits.items() if key.startswith("max_")} == {
        "max_prompt_length": MAX_PROMPT_LENGTH,
        "max_prompt_prefix_length": prompt_styles.MAX_PROMPT_PREFIX_LENGTH,
        "max_steps": MAX_SAMPLING_STEPS,
        "max_loras": limits_module.MAX_LORAS,
        "max_lora_strength": limits_module.MAX_LORA_STRENGTH,
        "max_visual_relay_prefix_length": visual_relay.MAX_PREFIX_LENGTH,
        "max_output_subdir_length": job_requests.MAX_JOB_SUBDIR_CHARS,
        "max_seed": str(MAX_SEED),
        "max_multiline_prompt_bytes": MAX_MULTILINE_PROMPT_BYTES,
        "max_model_id_length": MAX_MODEL_ID_LENGTH,
        "max_model_id_parts": limits_module.MAX_MODEL_ID_PARTS,
        "max_lora_id_parts": limits_module.MAX_LORA_ID_PARTS,
        "max_decode_vae_id_parts": limits_module.MAX_DECODE_VAE_ID_PARTS,
        "max_image_upload_bytes": image_description.MAX_UPLOAD_BYTES,
        "max_thumbnail_side": limits_module.MAX_THUMBNAIL_SIDE,
        "max_batch_jobs": limits_module.MAX_BATCH_JOBS,
    }
    # Uploaded images are the types the reference and description stores take.
    assert limits["image_upload_types"] == list(image_description.SUPPORTED_CONTENT_TYPES)
    # Choices are the ones validation accepts.
    from imago import restoration, tiled_redraw
    assert limits["output_formats"] == list(image_output.OUTPUT_FORMATS)
    assert limits["restoration_modes"] == list(restoration.MODES)
    assert limits["enhancement"]["tiled_redraw"]["traversals"] == list(tiled_redraw.TRAVERSALS)
    assert limits["enhancement"]["dlss5"]["positions"] == list(dlss5.POSITIONS)
    # Every published choice and stage carries the name the Studio shows.
    assert set(limits["restoration_mode_labels"]) == set(restoration.MODES)
    assert set(limits["enhancement"]["dlss5"]["position_labels"]) == set(dlss5.POSITIONS)
    from imago.backends.base import REFINE_CAPABILITIES
    from imago.planning import SHARED_FINISH_CAPABILITIES
    finishing = {capability.removeprefix("finish.") for capability in SHARED_FINISH_CAPABILITIES}
    refining = {contract.capability_id.removeprefix("finish.") for contract in REFINE_CAPABILITIES}
    assert set(limits["finish_stages"]) == finishing | refining
    assert {"text_encode", "base_sample", "save"} <= set(limits["timing_stages"])
    assert not {"sampling", "decode"} & set(limits["timing_stages"])
    from imago.resolution import SEEDVR2_MULTIPLE
    assert limits["enhancement"]["seedvr2"]["output_multiple"] == SEEDVR2_MULTIPLE
    # Stage bounds are the ones validation enforces.
    low, high = validation.MODEL_UPSCALE_RESOLUTION_RANGE
    assert limits["enhancement"]["model_upscale"]["resolution"] == {"min": low, "max": high}
    assert limits["alpha_output_format"] == image_output.ALPHA_OUTPUT_FORMAT
    assert limits["negative_guidance_cfg"] == NEGATIVE_GUIDANCE_CFG
    assert limits["reference_resolution"] == {
        "default": DEFAULT_REFERENCE_RESOLUTION,
        "choices": [DEFAULT_REFERENCE_RESOLUTION, 2048],
        "min": 0,
        "max": validation.MAX_REFERENCE_RESOLUTION,
        "multiple": validation.REFERENCE_RESOLUTION_MULTIPLE,
    }
    assert limits["enhancement"]["dlss5"]["seed"] == {"min": 0, "max": MAX_SEED_32}
    assert limits["min_dlss5_input_side"] == dlss5.MIN_INPUT_SIDE
    # "Restore recommended" applies the preset the pipeline defaults use.
    from imago.defaults import DLSS5_BRIGHT_NATURAL, PIPELINE_DEFAULTS
    assert options["enhancement"]["dlss5_bright_natural"] == {
        name: PIPELINE_DEFAULTS[f"dlss5_{name}"] for name in DLSS5_BRIGHT_NATURAL
    }
    relay_modes = options["visual_relay_modes"]
    assert [mode["id"] for mode in relay_modes] == [
        "off",
        "fast",
        "fidelity",
    ]
    assert relay_modes[0]["available"] is True
    assert relay_modes[1]["available"] is False
    assert relay_modes[1]["compatible_models"] == []
    assert relay_modes[2]["available"] is False
    assert relay_modes[2]["compatible_models"] == []
    relay_presets = options["visual_relay_presets"]
    assert [preset["id"] for preset in relay_presets["source"]] == [
        "editorial-caricature",
        "graphic-novel",
        "animation-keyframe",
    ]
    assert [preset["id"] for preset in relay_presets["target"]] == [
        "cinematic-photo",
        "cinematic-3d",
        "editorial-illustration",
    ]
    assert all(
        preset["prefix"]
        for presets in relay_presets.values()
        for preset in presets
    )
    enhancement = options["enhancement"]
    assert enhancement["upscale_models"] == [
        "001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth",
        "4xNomosWebPhoto_RealPLKSR.pth",
        "custom-upscaler.pth",
    ]
    assert enhancement["upscale_model_options"] == [
        {
            "id": "001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth",
            "label": "SwinIR classical x4 · Fidelity",
            "description": (
                "Highest-fidelity reconstruction for faces, text, diagrams, "
                "and source-preserving work."
            ),
        },
        {
            "id": "4xNomosWebPhoto_RealPLKSR.pth",
            "label": "NomosWebPhoto · Fast photo",
            "description": (
                "Fast photographic enhancement with stronger texture changes."
            ),
        },
        {
            "id": "custom-upscaler.pth",
            "label": "custom-upscaler.pth",
            "description": "",
        },
    ]
    assert [preset["id"] for preset in enhancement["presets"]] == [
        "model-upscale",
        "base-only",
        "seedvr2",
        "seedvr2-blend",
        "tiled-redraw",
        "tiled-redraw-seedvr2-blend",
    ]
    tiled = enhancement["presets"][-2]
    assert tiled["revision"] == 2
    assert tiled["settings"]["tiled_redraw"]["enabled"] is True
    assert tiled["settings"]["color_match"]["enabled"] is True
    assert tiled["settings"]["seedvr2"]["enabled"] is False
    assert tiled["settings"]["blend"]["enabled"] is False
    tiled_sizes = {preset["ratio"]: preset for preset in tiled["sizes"]}
    assert (tiled_sizes["1:1"]["width"], tiled_sizes["1:1"]["height"]) == (
        1_248,
        1_248,
    )
    assert (tiled_sizes["9:16"]["width"], tiled_sizes["9:16"]["height"]) == (
        928,
        1_664,
    )
    maximum = enhancement["presets"][-1]["settings"]
    assert maximum["tiled_redraw"]["enabled"] is True
    assert maximum["tiled_redraw"]["upscale_by"] == 2
    assert maximum["color_match"]["enabled"] is True
    assert maximum["seedvr2"]["enabled"] is True
    assert maximum["blend"]["enabled"] is True
    assert maximum["blend"]["factor"] == 0.4
    assert maximum["blend"]["refiner_model"] is None
    sizes = {preset["ratio"]: preset for preset in options["sizes"]}
    assert {"1:1", "2:3", "3:2", "16:9", "9:16", "3:5", "5:3"} <= set(sizes)
    for preset in options["sizes"]:
        assert max(preset["width"], preset["height"]) == 2_048, preset


@pytest.mark.parametrize("strength", [-10, -0.65, 0.65, 10])
def test_http_api_accepts_a_lora_stack_on_a_job(tmp_path, strength):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    config = WorkflowConfig(
        model_root=write_model_root(tmp_path / "models", ["grain.safetensors"]),
        output_dir=str(tmp_path / "media" / "workspaces" / "owner" / "batch" / "prompts"),
        job_output_dir=str(tmp_path / "media" / "workspaces" / "owner"),
    )

    with (
        SubmittedJobQueue(tmp_path / "state") as jobs,
        HttpApiServer(
            "127.0.0.1", 0, catalog, runtime, jobs, config
        ) as server,
    ):
        host, port = server.address
        base = f"http://{host}:{port}"
        code, _content_type, body = _request(
            base,
            "/v1/jobs",
            method="POST",
            data=json.dumps(
                {
                    "prompt": "a quiet street",
                    "params": {
                        "loras": [
                            {
                                "name": "grain.safetensors",
                                "strength": strength,
                                "triggers": [],
                            }
                        ]
                    },
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )

        assert code == HTTPStatus.ACCEPTED
        job = json.loads(body)["job"]
        assert job["request"]["params"]["loras"] == [
            {
                "name": "grain.safetensors",
                "strength": strength,
                "triggers": [],
            }
        ]
        assert job["effective"]["params"]["loras"] == [
            {
                "name": "grain.safetensors",
                "strength": strength,
                "triggers": [],
            }
        ]

        code, _content_type, body = _request(
            base,
            "/v1/jobs",
            method="POST",
            data=json.dumps(
                {
                    "prompt": "a quiet street",
                    "params": {
                        "loras": [
                            {
                                "name": "../escape",
                                "strength": 1,
                                "triggers": [],
                            }
                        ]
                    },
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )

    assert code == HTTPStatus.BAD_REQUEST
    assert json.loads(body)["error"]["code"] == "invalid_job"


def test_http_api_hides_defaults_without_a_job_config(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")

    with HttpApiServer("127.0.0.1", 0, catalog, runtime) as server:
        host, port = server.address
        code, _content_type, body = _request(
            f"http://{host}:{port}", "/v1/defaults"
        )

    assert code == HTTPStatus.NOT_FOUND
    assert json.loads(body)["error"]["code"] == "not_found"


def test_http_api_validates_job_list_query(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    with (
        SubmittedJobQueue(tmp_path / "state") as jobs,
        HttpApiServer(
            "127.0.0.1",
            0,
            catalog,
            runtime,
            jobs,
            WorkflowConfig(),
        ) as server,
    ):
        host, port = server.address
        base = f"http://{host}:{port}"
        for query in (
            "?limit=0",
            "?limit=invalid",
            "?cursor=invalid",
            "?unknown=true",
        ):
            code, _content_type, body = _request(
                base,
                f"/v1/jobs{query}",
            )
            assert code == HTTPStatus.BAD_REQUEST
            assert json.loads(body)["error"]["code"] == "invalid_request"


def test_http_api_logs_successful_ui_polling_at_debug(tmp_path, caplog):
    runtime = RuntimeStatus("source")
    runtime.ready()
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    caplog.set_level("DEBUG", logger="imago.http_api")
    with (
        SubmittedJobQueue(tmp_path / "state") as jobs,
        HttpApiServer(
            "127.0.0.1",
            0,
            catalog,
            runtime,
            jobs,
            WorkflowConfig(),
        ) as server,
    ):
        host, port = server.address
        base = f"http://{host}:{port}"
        assert _request(base, "/v1/status")[0] == HTTPStatus.OK
        assert _request(base, "/v1/jobs")[0] == HTTPStatus.OK
        assert _request(base, "/v1/images")[0] == HTTPStatus.OK

    requests = {
        record.message.split('"')[1]: record.levelname
        for record in caplog.records
        if record.message.startswith("HTTP ") and '"' in record.message
    }
    assert requests["GET /v1/status HTTP/1.1"] == "DEBUG"
    assert requests["GET /v1/jobs HTTP/1.1"] == "DEBUG"
    assert requests["GET /v1/images HTTP/1.1"] == "INFO"


def test_http_api_pauses_job_submissions_during_deployment(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    marker = tmp_path / "deploying"
    marker.write_text(str(os.getpid()))
    with (
        SubmittedJobQueue(tmp_path / "state") as jobs,
        HttpApiServer(
            "127.0.0.1",
            0,
            catalog,
            runtime,
            jobs,
            WorkflowConfig(),
            marker,
        ) as server,
    ):
        host, port = server.address
        code, _content_type, body = _request(
            f"http://{host}:{port}",
            "/v1/jobs",
            method="POST",
            data=b'{"prompt":"wait"}',
            headers={"Content-Type": "application/json"},
        )
        queued = jobs.counts()["queued"]

    assert code == HTTPStatus.SERVICE_UNAVAILABLE
    assert json.loads(body)["error"]["code"] == "deployment_in_progress"
    assert queued == 0


def test_http_api_ignores_stale_deployment_marker(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    marker = tmp_path / "deploying"
    marker.write_text("drain 999999999")
    with (
        SubmittedJobQueue(tmp_path / "state") as jobs,
        HttpApiServer(
            "127.0.0.1",
            0,
            catalog,
            runtime,
            jobs,
            WorkflowConfig(),
            marker,
        ) as server,
    ):
        host, port = server.address
        code, _content_type, _body = _request(
            f"http://{host}:{port}",
            "/v1/jobs",
            method="POST",
            data=b'{"prompt":"accepted"}',
            headers={"Content-Type": "application/json"},
        )

        assert code == HTTPStatus.ACCEPTED
        assert jobs.counts()["queued"] == 1


@pytest.mark.parametrize(
    ("method", "path", "data"),
    [
        ("POST", "/v1/recipes", b"{}"),
        ("PUT", "/v1/defaults", b"{}"),
        ("DELETE", "/v1/jobs", None),
    ],
)
def test_http_api_blocks_all_mutations_during_deployment(
    tmp_path,
    method,
    path,
    data,
):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    marker = tmp_path / "deploying"
    marker.write_text(f"starting {os.getpid()}")
    with (
        SubmittedJobQueue(tmp_path / "state") as jobs,
        HttpApiServer(
            "127.0.0.1",
            0,
            catalog,
            runtime,
            jobs,
            WorkflowConfig(),
            marker,
        ) as server,
    ):
        host, port = server.address
        code, _content_type, body = _request(
            f"http://{host}:{port}",
            path,
            method=method,
            data=data,
            headers=(
                {"Content-Type": "application/json"}
                if data is not None
                else None
            ),
        )

    assert code == HTTPStatus.SERVICE_UNAVAILABLE
    assert json.loads(body)["error"]["code"] == "deployment_in_progress"


def test_http_api_validates_job_submissions_and_accepts_concurrency(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    with (
        SubmittedJobQueue(tmp_path / "state") as jobs,
        HttpApiServer(
            "127.0.0.1",
            0,
            catalog,
            runtime,
            jobs,
        ) as server,
    ):
        host, port = server.address
        base = f"http://{host}:{port}"
        headers = {"Content-Type": "application/json"}
        invalid_cases = [
            (b"{", "invalid_json"),
            (b"[" * 10_000 + b"]" * 10_000, "invalid_json"),
            (
                b'{"prompt":' + b"9" * 5_000 + b"}",
                "invalid_json",
            ),
            (b"[]", "invalid_job"),
            (b'"prompt"', "invalid_job"),
            (b"{}", "invalid_job"),
            (b'{"prompt":"ok","seed":1}', "invalid_job"),
            (
                b'{"prompt":"ok","params":{"width":1024}}',
                "invalid_job",
            ),
            (
                b'{"prompt":"ok","output":{"subdir":"../escape"}}',
                "invalid_job",
            ),
            (b'{"prompt":"\\ud800"}', "invalid_job"),
        ]
        for data, error_code in invalid_cases:
            code, _content_type, body = _request(
                base,
                "/v1/jobs",
                method="POST",
                data=data,
                headers=headers,
            )
            assert code == HTTPStatus.BAD_REQUEST
            assert json.loads(body)["error"]["code"] == error_code

        code, _content_type, body = _request(
            base,
            "/v1/jobs",
            method="POST",
            data=b'{"prompt":"ok"}',
            headers={"Content-Type": "text/plain"},
        )
        assert code == HTTPStatus.UNSUPPORTED_MEDIA_TYPE
        assert json.loads(body)["error"]["code"] == "unsupported_media_type"

        code, _content_type, body = _request(
            base,
            "/v1/jobs",
            method="POST",
            data=b"x" * (MAX_JOB_REQUEST_BYTES + 1),
            headers=headers,
        )
        assert code == HTTPStatus.REQUEST_ENTITY_TOO_LARGE
        assert json.loads(body)["error"]["code"] == "request_too_large"

        def submit(index: int) -> tuple[int, str]:
            code, _content_type, body = _request(
                base,
                "/v1/jobs",
                method="POST",
                data=json.dumps({"prompt": f"prompt {index}"}).encode(),
                headers=headers,
            )
            return code, json.loads(body)["job"]["id"]

        with ThreadPoolExecutor(max_workers=8) as executor:
            submitted = list(executor.map(submit, range(20)))
        assert {code for code, _job_id in submitted} == {
            HTTPStatus.ACCEPTED
        }
        assert len({job_id for _code, job_id in submitted}) == 20
        assert jobs.counts()["queued"] == 20


def test_http_api_describes_raw_image_uploads(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    received = []

    def describe(data: bytes, content_type: str) -> ImageDescription:
        received.append((data, content_type))
        return ImageDescription(
            description="A quiet blue room in soft morning light.",
            width=32,
            height=24,
            model="qwen3-vl-4b__bf16.safetensors",
        )

    image = BytesIO()
    Image.new("RGB", (32, 24), "navy").save(image, format="PNG")
    data = image.getvalue()
    with HttpApiServer(
        "127.0.0.1",
        0,
        catalog,
        runtime,
        image_describer=describe,
    ) as server:
        host, port = server.address
        code, content_type, body = _request(
            f"http://{host}:{port}",
            "/v1/images/describe",
            method="POST",
            data=data,
            headers={"Content-Type": "image/png"},
        )

    assert code == HTTPStatus.OK
    assert content_type == "application/json"
    assert received == [(data, "image/png")]
    assert json.loads(body) == {
        "description": "A quiet blue room in soft morning light.",
        "image": {"width": 32, "height": 24},
        "model": "qwen3-vl-4b__bf16.safetensors",
    }


def test_http_api_validates_image_description_requests(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    calls = 0

    def reject(_data: bytes, _content_type: str) -> ImageDescription:
        nonlocal calls
        calls += 1
        raise InvalidImageDescription("image is corrupt")

    with HttpApiServer(
        "127.0.0.1",
        0,
        catalog,
        runtime,
        image_describer=reject,
    ) as server:
        host, port = server.address
        base = f"http://{host}:{port}"
        code, _content_type, body = _request(
            base,
            "/v1/images/describe",
            method="POST",
            data=b"plain text",
            headers={"Content-Type": "text/plain"},
        )
        assert code == HTTPStatus.UNSUPPORTED_MEDIA_TYPE
        assert json.loads(body)["error"]["code"] == "unsupported_media_type"

        code, _content_type, body = _request(
            base,
            "/v1/images/describe?detail=true",
            method="POST",
            data=b"image",
            headers={"Content-Type": "image/png"},
        )
        assert code == HTTPStatus.BAD_REQUEST
        assert json.loads(body)["error"]["code"] == "invalid_request"

        code, _content_type, body = _request(
            base,
            "/v1/images/describe",
            method="POST",
            data=b"invalid",
            headers={"Content-Type": "image/png"},
        )
        assert code == HTTPStatus.BAD_REQUEST
        assert json.loads(body)["error"] == {
            "code": "invalid_image",
            "message": "image is corrupt",
        }

    assert calls == 1


def test_http_api_allows_only_one_image_description_at_a_time(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    entered = threading.Event()
    release = threading.Event()

    def describe(_data: bytes, _content_type: str) -> ImageDescription:
        entered.set()
        assert release.wait(5)
        return ImageDescription("A prompt.", 1, 1, "qwen")

    with HttpApiServer(
        "127.0.0.1",
        0,
        catalog,
        runtime,
        image_describer=describe,
    ) as server:
        host, port = server.address
        base = f"http://{host}:{port}"

        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(
                _request,
                base,
                "/v1/images/describe",
                method="POST",
                data=b"first",
                headers={"Content-Type": "image/png"},
            )
            assert entered.wait(5)
            code, _content_type, body = _request(
                base,
                "/v1/images/describe",
                method="POST",
                data=b"second",
                headers={"Content-Type": "image/png"},
            )
            release.set()
            first_result = first.result()

    assert code == HTTPStatus.CONFLICT
    assert json.loads(body)["error"]["code"] == "description_busy"
    assert first_result[0] == HTTPStatus.OK


def test_http_api_rejects_mutation_and_non_loopback_binding(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    with HttpApiServer("127.0.0.1", 0, catalog, runtime) as server:
        host, port = server.address
        code, _content_type, body = _request(
            f"http://{host}:{port}",
            "/v1/jobs",
            method="POST",
        )
        # Without a job queue no method serves /v1/jobs: it does not exist.
        assert code == HTTPStatus.NOT_FOUND
        assert json.loads(body)["error"]["code"] == "not_found"

    try:
        with HttpApiServer("0.0.0.0", 0, catalog, runtime):
            pass
    except ValueError as exc:
        assert "loopback" in str(exc)
    else:
        raise AssertionError("non-loopback API binding was accepted")


def test_http_api_cancels_a_queued_job(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    with (
        SubmittedJobQueue(tmp_path / "state") as jobs,
        HttpApiServer(
            "127.0.0.1",
            0,
            catalog,
            runtime,
            jobs,
            WorkflowConfig(),
        ) as server,
    ):
        host, port = server.address
        base = f"http://{host}:{port}"
        running = jobs.submit("a running prompt")
        queued = jobs.submit("a queued prompt")
        jobs.claim_next()

        code, _content_type, body = _request(
            base,
            f"/v1/jobs/{queued.job_id}",
            method="DELETE",
        )
        assert code == HTTPStatus.NO_CONTENT
        assert body == b""

        code, _content_type, body = _request(
            base,
            f"/v1/jobs/{queued.job_id}",
            method="DELETE",
        )
        assert code == HTTPStatus.NOT_FOUND
        assert json.loads(body)["error"]["code"] == "job_not_found"

        code, _content_type, body = _request(
            base,
            f"/v1/jobs/{running.job_id}",
            method="DELETE",
        )
        assert code == HTTPStatus.CONFLICT
        assert json.loads(body)["error"]["code"] == "job_not_cancellable"

        code, _content_type, body = _request(
            base,
            f"/v1/jobs/{running.job_id}?force=true",
            method="DELETE",
        )
        assert code == HTTPStatus.BAD_REQUEST
        assert json.loads(body)["error"]["code"] == "invalid_request"

        assert jobs.counts()["queued"] == 0
        assert jobs.counts()["running"] == 1


def test_http_api_clears_the_queued_backlog(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    with (
        SubmittedJobQueue(tmp_path / "state") as jobs,
        HttpApiServer(
            "127.0.0.1",
            0,
            catalog,
            runtime,
            jobs,
            WorkflowConfig(),
        ) as server,
    ):
        host, port = server.address
        base = f"http://{host}:{port}"
        jobs.submit("running prompt")
        jobs.claim_next()
        run_id = "0123456789abcdef0123456789abcdef"
        jobs.submit_many(
            [
                {
                    "prompt": "waiting one",
                    "output": {
                        "subdir": f"compare/{run_id}/case/result",
                    },
                },
                "waiting two",
            ],
            WorkflowConfig(),
            allow_reserved_output=True,
        )

        for query in ("", "?state=failed", "?unknown=true"):
            code, _content_type, body = _request(
                base,
                f"/v1/jobs{query}",
                method="DELETE",
            )
            assert code == HTTPStatus.BAD_REQUEST
            assert json.loads(body)["error"]["code"] == "invalid_request"

        with server.events.subscribe() as changes:
            code, _content_type, body = _request(
                base,
                "/v1/jobs?state=queued",
                method="DELETE",
            )
            event = changes.drain(1)[0]
        assert code == HTTPStatus.OK
        payload = json.loads(body)
        assert payload["cleared"] == 2
        assert payload["counts"] == {
            "queued": 0,
            "running": 1,
            "succeeded": 0,
            "failed": 0,
        }
        assert event.type == "jobs"
        assert event.data["event"] == "cleared"
        assert event.data["comparison_ids"] == [run_id]

        code, _content_type, body = _request(
            base,
            "/v1/jobs?state=queued",
            method="DELETE",
        )
        assert json.loads(body)["cleared"] == 0


def test_http_api_deletes_a_selection_in_one_request(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    for name in ("a.png", "b.png", "c.png"):
        _image(output / name)
    runtime = RuntimeStatus("source")
    catalog = catalog_for(output, tmp_path / "state")
    with HttpApiServer(
        "127.0.0.1",
        0,
        catalog,
        runtime,
    ) as server:
        host, port = server.address
        base = f"http://{host}:{port}"
        records, _cursor, _total = catalog.search()
        ids = [record.image_id for record in records]
        assert len(ids) == 3

        code, _content_type, body = _request(
            base,
            "/v1/images/delete",
            method="POST",
            data=json.dumps({"ids": ids[:2] + ["0" * 32]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.OK
        payload = json.loads(body)
        assert sorted(payload["deleted"]) == sorted(ids[:2])
        assert payload["missing"] == ["0" * 32]
        assert payload["failed"] == []

        remaining, _cursor, _total = catalog.search()
        assert [record.image_id for record in remaining] == ids[2:]

        for invalid in ({}, {"ids": []}, {"ids": ["nope"]}, {"other": 1}):
            code, _content_type, body = _request(
                base,
                "/v1/images/delete",
                method="POST",
                data=json.dumps(invalid).encode(),
                headers={"Content-Type": "application/json"},
            )
            assert code == HTTPStatus.BAD_REQUEST
            assert json.loads(body)["error"]["code"] == "invalid_request"


def test_http_api_archives_a_selection_as_a_zip(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    _image(output / "nested" / "a.png")
    _image(output / "b.png")
    runtime = RuntimeStatus("source")
    catalog = catalog_for(output, tmp_path / "state")
    with HttpApiServer(
        "127.0.0.1",
        0,
        catalog,
        runtime,
    ) as server:
        host, port = server.address
        base = f"http://{host}:{port}"
        records, _cursor, _total = catalog.search()
        ids = [record.image_id for record in records]

        request = Request(
            base + "/v1/images/archive",
            data=json.dumps({"ids": ids}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=10) as response:
            assert response.status == HTTPStatus.OK
            assert response.headers.get_content_type() == "application/zip"
            assert "imago-images-2.zip" in response.headers["Content-Disposition"]
            archive = response.read()

        with zipfile.ZipFile(BytesIO(archive)) as bundle:
            assert sorted(bundle.namelist()) == [
                "batch/b.png",
                "batch/nested/a.png",
            ]
            assert bundle.read("batch/b.png")[:8] == b"\x89PNG\r\n\x1a\n"

        code, _content_type, body = _request(
            base,
            "/v1/images/archive",
            method="POST",
            data=json.dumps({"ids": ["0" * 32]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.NOT_FOUND
        assert json.loads(body)["error"]["code"] == "image_not_found"


def test_http_api_refuses_an_archive_over_the_size_ceiling(tmp_path, monkeypatch):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    _image(output / "a.png")
    runtime = RuntimeStatus("source")
    catalog = catalog_for(output, tmp_path / "state")
    monkeypatch.setattr(image_catalog, "MAX_ARCHIVE_BYTES", 1)
    with HttpApiServer(
        "127.0.0.1",
        0,
        catalog,
        runtime,
    ) as server:
        host, port = server.address
        base = f"http://{host}:{port}"
        records, _cursor, _total = catalog.search()
        code, _content_type, body = _request(
            base,
            "/v1/images/archive",
            method="POST",
            data=json.dumps(
                {"ids": [record.image_id for record in records]}
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.REQUEST_ENTITY_TOO_LARGE
        assert json.loads(body)["error"]["code"] == "archive_too_large"


def test_http_api_marks_filters_and_prunes_favorites(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    for name in ("a.png", "b.png", "c.png"):
        _image(output / name)
    runtime = RuntimeStatus("source")
    catalog = catalog_for(output, tmp_path / "state")
    with HttpApiServer(
        "127.0.0.1",
        0,
        catalog,
        runtime,
    ) as server:
        host, port = server.address
        base = f"http://{host}:{port}"
        records, _cursor, _total = catalog.search()
        ids = [record.image_id for record in records]

        code, _content_type, body = _request(base, "/v1/images")
        assert code == HTTPStatus.OK
        listing = json.loads(body)
        assert listing["favorites"] == 0
        assert listing["max_bulk_ids"] == http_images.MAX_BULK_IMAGE_IDS
        assert all(image["favorite"] is False for image in listing["images"])

        code, _content_type, body = _request(
            base,
            f"/v1/images/{ids[0]}/favorite",
            method="PUT",
        )
        assert code == HTTPStatus.OK
        marked = json.loads(body)
        assert marked["image"]["favorite"] is True
        assert marked["favorites"] == 1

        # Marking twice is idempotent rather than an error.
        code, _content_type, body = _request(
            base,
            f"/v1/images/{ids[0]}/favorite",
            method="PUT",
        )
        assert json.loads(body)["favorites"] == 1

        code, _content_type, body = _request(base, "/v1/images?favorite=true")
        filtered = json.loads(body)
        assert [image["id"] for image in filtered["images"]] == [ids[0]]
        assert filtered["total"] == 1

        code, _content_type, body = _request(base, "/v1/images?favorite=maybe")
        assert code == HTTPStatus.BAD_REQUEST
        assert json.loads(body)["error"]["code"] == "invalid_request"

        code, _content_type, _body = _request(
            base,
            f"/v1/images/{'0' * 32}/favorite",
            method="PUT",
        )
        assert code == HTTPStatus.NOT_FOUND

        # Deleting a favourited image must not leave a dangling mark behind.
        code, _content_type, body = _request(
            base,
            "/v1/images/delete",
            method="POST",
            data=json.dumps({"ids": [ids[0]]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert code == HTTPStatus.OK
        code, _content_type, body = _request(base, "/v1/images")
        assert json.loads(body)["favorites"] == 0

        code, _content_type, body = _request(
            base,
            f"/v1/images/{ids[1]}/favorite",
            method="PUT",
        )
        assert json.loads(body)["favorites"] == 1
        code, _content_type, body = _request(
            base,
            f"/v1/images/{ids[1]}/favorite",
            method="DELETE",
        )
        assert code == HTTPStatus.OK
        assert json.loads(body)["image"]["favorite"] is False
        assert json.loads(body)["favorites"] == 0


def test_favorite_store_survives_a_restart(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    _image(output / "one.png", (64, 64))
    catalog = catalog_for(output, tmp_path / "state")
    record = catalog.search()[0][0]
    store = catalog.favorites
    assert store.add(record.image_id, record.relative_path) is True
    assert store.add(record.image_id, record.relative_path) is False
    assert store.count() == 1
    # A favourite is a zero-byte marker beside the images it marks.
    marker = catalog.blob_store.root / layout.favorite_key(record.area, record.image_id)
    assert marker.is_file() and marker.stat().st_size == 0
    catalog.close()

    restarted = catalog_for(output, tmp_path / "state")
    restarted.reconcile()
    reopened = restarted.favorites
    assert reopened.ids() == frozenset({record.image_id})
    assert reopened.as_json()["favorites"][0]["path"] == "one.png"
    assert reopened.remove(record.image_id) is True
    assert reopened.remove(record.image_id) is False
    assert not marker.exists()


def test_favorite_store_retries_after_a_transient_read_error(
    tmp_path,
    monkeypatch,
):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    stored = catalog_for(output, tmp_path / "state").favorites
    assert stored.add("a" * 32, "one.png") is True
    catalog = catalog_for(output, tmp_path / "state")
    reopened = catalog.favorites
    list_blobs = catalog.blob_store.list

    def fail(prefix=""):
        raise OSError("temporary storage failure")

    monkeypatch.setattr(catalog.blob_store, "list", fail)
    assert reopened.contains("a" * 32) is False
    monkeypatch.setattr(catalog.blob_store, "list", list_blobs)

    assert reopened.contains("a" * 32)


def test_runtime_status_begin_finalizing_is_atomic_with_request_cancel():
    runtime = RuntimeStatus("source")
    runtime.begin({"source": "submitted", "job_id": "job-1", "prompt": "hi"})
    # Once finalizing begins, late cancel requests must be rejected
    assert runtime.begin_finalizing("job-1") is True
    assert runtime.request_cancel("job-1") is False

    # Conversely, if cancel was already requested, begin_finalizing must return False
    runtime.begin({"source": "submitted", "job_id": "job-2", "prompt": "hi"})
    assert runtime.request_cancel("job-2") is True
    assert runtime.begin_finalizing("job-2") is False


def test_recipe_normalization_persists_empty_prompt_prefix_over_inherited_custom():
    from imago.recipes import normalize_settings

    inherited = WorkflowConfig(prompt_style="custom", prompt_prefix="Old custom prefix.")
    raw = _recipe_payload()
    settings = {k: raw[k] for k in ("params", "enhancement", "output")}
    settings["params"] = {**settings["params"], "prompt_style": "custom", "prompt_prefix": ""}
    normalized, parsed, _ = normalize_settings(settings, inherited)
    assert normalized["params"]["prompt_prefix"] == ""
    assert parsed.prompt_prefix == ""
    assert parsed.apply_recipe(inherited, "test prompt").prompt_prefix == ""

    settings_omitted = {k: raw[k] for k in ("params", "enhancement", "output")}
    omitted_params = {**settings_omitted["params"], "prompt_style": "custom"}
    omitted_params.pop("prompt_prefix", None)
    settings_omitted["params"] = omitted_params
    normalized2, parsed2, _ = normalize_settings(settings_omitted, inherited)
    assert normalized2["params"]["prompt_prefix"] == ""
    assert parsed2.apply_recipe(inherited, "test prompt").prompt_prefix == ""



def test_http_api_compresses_and_revalidates_configuration_json(tmp_path):
    import gzip

    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    config = WorkflowConfig(
        output_dir=str(tmp_path / "media" / "workspaces" / "owner" / "batch" / "prompts"),
        job_output_dir=str(tmp_path / "media" / "workspaces" / "owner"),
    )
    with (
        SubmittedJobQueue(tmp_path / "state") as jobs,
        HttpApiServer("127.0.0.1", 0, catalog, runtime, jobs, config) as server,
    ):
        host, port = server.address

        def get(headers: dict[str, str]):
            connection = HTTPConnection(host, port, timeout=5)
            connection.request("GET", "/v1/defaults", headers=headers)
            response = connection.getresponse()
            body = response.read()
            connection.close()
            return response, body

        plain, plain_body = get({})
        assert plain.status == HTTPStatus.OK
        assert plain.getheader("Content-Encoding") is None
        assert plain.getheader("Vary") == "Accept-Encoding"
        assert plain.getheader("Cache-Control") == "private, no-cache"
        expected = json.loads(plain_body)

        zipped, zipped_body = get({"Accept-Encoding": "gzip, deflate, br"})
        assert zipped.status == HTTPStatus.OK
        assert zipped.getheader("Content-Encoding") == "gzip"
        assert json.loads(gzip.decompress(zipped_body)) == expected
        assert zipped.getheader("ETag") != plain.getheader("ETag")

        refused, _ = get({"Accept-Encoding": "gzip;q=0"})
        assert refused.getheader("Content-Encoding") is None

        unchanged, unchanged_body = get({
            "Accept-Encoding": "gzip",
            "If-None-Match": zipped.getheader("ETag"),
        })
        assert unchanged.status == HTTPStatus.NOT_MODIFIED
        assert unchanged_body == b""


def test_http_api_answers_404_for_unknown_paths_and_405_for_another_methods_path(tmp_path):
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    with HttpApiServer("127.0.0.1", 0, catalog, RuntimeStatus("source")) as server:
        host, port = server.address
        base = f"http://{host}:{port}"
        json_headers = {"Content-Type": "application/json"}
        unknown = _request(base, "/v1/no-such-endpoint", method="POST", data=b"{}", headers=json_headers)
        unknown_put = _request(base, "/v1/no-such-endpoint", method="PUT", data=b"{}", headers=json_headers)
        get_only = _request(base, "/v1/status", method="POST", data=b"{}", headers=json_headers)
    assert unknown[0] == unknown_put[0] == HTTPStatus.NOT_FOUND
    assert get_only[0] == HTTPStatus.METHOD_NOT_ALLOWED


def test_an_image_pillow_refuses_is_skipped_without_breaking_the_gallery(tmp_path, monkeypatch, caplog):
    """A decompression bomb or a PNG whose text chunk inflates past Pillow's
    limit is left out of the gallery; every other image keeps working."""
    from PIL import PngImagePlugin

    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    good = _image(output / "good.png", (32, 32))
    _image(output / "bomb.png", (64, 64))
    huge_text = output / "huge-text.png"
    info = PngInfo()
    info.add_itxt("comment", "x" * 4096, zip=True)
    Image.new("RGB", (8, 8)).save(huge_text, pnginfo=info)
    # 64 x 64 is more than twice this many pixels: Pillow raises
    # DecompressionBombError, which is not an OSError.
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1024)
    monkeypatch.setattr(PngImagePlugin, "MAX_TEXT_CHUNK", 1024)
    catalog = catalog_for(output, tmp_path / "state")

    with caplog.at_level("WARNING", logger="imago.image_catalog"):
        records, _cursor, total = catalog.search()
        catalog.invalidate()
        catalog.search()
    assert [record.relative_path for record in records] == ["good.png"]
    assert total == 1
    skipped = [message for message in caplog.messages if "skips unreadable image" in message]
    # Each refused file is logged once, not on every walk.
    assert len(skipped) == 2
    assert catalog.generation_data(records[0].image_id)["prompt"] == good["prompt"]
    assert thumbnail_file(catalog, records[0].image_id, 256).is_file()
    catalog.warm_missing_thumbnails()
    assert catalog.wait_for_thumbnail_warm()


def test_thumbnails_snap_to_the_fixed_sides_and_keep_transparency(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    output.mkdir(parents=True)
    Image.new("LA", (600, 300), (0, 0)).save(output / "transparent.png")
    catalog = catalog_for(output, tmp_path / "state")
    record = catalog.search()[0][0]

    tile = thumbnail_file(catalog, record.image_id, 100)
    assert tile.name.endswith("-256.webp")
    assert thumbnail_file(catalog, record.image_id, 300).name.endswith("-512.webp")
    with Image.open(tile) as opened:
        assert opened.mode == "RGBA"
        assert opened.getpixel((0, 0))[3] == 0


def test_search_indexes_every_model_the_manifest_names(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    _image(output / "image.png", (32, 32), manifest_data={
        "schema": metadata.SCHEMA,
        "schema_version": metadata.SCHEMA_VERSION,
        "prompt": {"positive": "plain"},
        "models": {"diffusion": "base.safetensors", "backend_specific_adapter": "unusual-adapter.safetensors"},
    })
    catalog = catalog_for(output, tmp_path / "state")
    assert catalog.search(query="unusual-adapter")[2] == 1


def test_favourite_count_ignores_images_removed_outside_the_api(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    _image(output / "kept.png", (32, 32))
    _image(output / "removed.png", (32, 32))
    catalog = catalog_for(output, tmp_path / "state")
    ids = frozenset(record.image_id for record in catalog.search()[0])
    (output / "removed.png").unlink()
    catalog.invalidate()
    catalog.search()
    assert catalog.count_visible(ids) == 1


def test_publishing_inserts_into_the_cached_order(tmp_path):
    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    for name in ("a.png", "b.png", "c.png"):
        _image(output / name, (16, 16))
    catalog = catalog_for(output, tmp_path / "state")
    catalog.search()
    newest = output / "newest.png"
    _image(newest, (16, 16))
    os.utime(newest, ns=(2**62, 2**62))
    assert catalog.register_outputs([key_of(catalog, newest)])
    ordered, _cursor, total = catalog.search()
    assert total == 4 and ordered[0].relative_path == "newest.png"
    assert catalog.search(limit=1)[0][0].relative_path == "newest.png"


def test_http_api_split_catalog_endpoints_and_etag_revalidation(tmp_path):
    """Split endpoints (/v1/loras, /v1/comparisons/options) and deduplicated
    /v1/workflow-templates publish ETag headers and answer 304 on revalidation."""
    model_root = tmp_path / "models"
    write_model_root(model_root)
    config = WorkflowConfig(model_root=str(model_root), loras=[])
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    runtime = RuntimeStatus("service")
    with (
        SubmittedJobQueue(tmp_path / "state") as jobs,
        HttpApiServer("127.0.0.1", 0, catalog, runtime, jobs, config) as server,
    ):
        host, port = server.address
        connection = HTTPConnection(host, port, timeout=10)
        try:
            # /v1/defaults normalizes model_backends via backend_families and omits lora_collections.
            connection.request("GET", "/v1/defaults")
            res = connection.getresponse()
            defaults = json.loads(res.read())
            assert res.status == HTTPStatus.OK
            opts = defaults["options"]
            assert "lora_collections" not in opts
            assert opts["backend_families"]
            for model_id, ref in opts["model_backends"].items():
                assert set(ref) <= {"backend_id", "model_label", "model_badge"}
                assert ref["backend_id"] in opts["backend_families"]

            # Split & deduplicated endpoints support ETag / 304 Not Modified.
            for path in ("/v1/loras", "/v1/comparisons/options", "/v1/workflow-templates"):
                connection.request("GET", path)
                first = connection.getresponse()
                payload = json.loads(first.read())
                etag = first.getheader("ETag")
                assert first.status == HTTPStatus.OK, path
                assert etag, f"{path} missing ETag"
                assert first.getheader("Cache-Control") == "private, no-cache"

                connection.request("GET", path, headers={"If-None-Match": etag})
                second = connection.getresponse()
                assert second.status == HTTPStatus.NOT_MODIFIED, path
                assert second.read() == b""

                if path == "/v1/loras":
                    assert isinstance(payload["lora_collections"], list)
                elif path == "/v1/comparisons/options":
                    assert "models" in payload["options"]
                    assert "templates" in payload["options"]
                elif path == "/v1/workflow-templates":
                    assert "templates" in payload
                    assert "categories" in payload
                    assert "model_backends" not in payload
                    assert "sizes" not in payload
                    assert "enhancement_presets" not in payload
        finally:
            connection.close()


def test_http_api_jobs_batch_repeat_items_and_validation(tmp_path):
    model_root = tmp_path / "models"
    write_model_root(model_root)
    config = WorkflowConfig(model_root=str(model_root), loras=[])
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    runtime = RuntimeStatus("service")
    json_headers = {"Content-Type": "application/json"}
    with (
        SubmittedJobQueue(tmp_path / "state") as jobs,
        HttpApiServer("127.0.0.1", 0, catalog, runtime, jobs, config) as server,
    ):
        host, port = server.address
        base = f"http://{host}:{port}"

        # 1. {job, repeat} submits N copies atomically and randomizes seed when repeat > 1.
        code, _ct, body = _request(
            base,
            "/v1/jobs/batch",
            method="POST",
            data=json.dumps({
                "job": {"prompt": "misty cedar forest", "params": {"seed": 42}},
                "repeat": 3,
            }).encode("utf-8"),
            headers=json_headers,
        )
        assert code == HTTPStatus.ACCEPTED
        res = json.loads(body)
        assert len(res["jobs"]) == 3
        assert res["errors"] == []
        assert all(job["state"] == "queued" for job in res["jobs"])
        seeds = {job["request"]["params"]["seed"] for job in res["jobs"]}
        assert 42 not in seeds
        assert len(seeds) >= 2

        # 2. {items} supports partial success, reporting failed indices alongside queued jobs.
        code, _ct, body = _request(
            base,
            "/v1/jobs/batch",
            method="POST",
            data=json.dumps({
                "items": [
                    {"prompt": "first valid prompt"},
                    {"prompt": "   "},
                    {"prompt": "third valid prompt"},
                ],
            }).encode("utf-8"),
            headers=json_headers,
        )
        assert code == HTTPStatus.ACCEPTED
        partial = json.loads(body)
        assert len(partial["jobs"]) == 2
        assert [j["request"]["prompt"] for j in partial["jobs"]] == [
            "first valid prompt",
            "third valid prompt",
        ]
        assert len(partial["errors"]) == 1
        assert partial["errors"][0]["index"] == 1
        assert partial["errors"][0]["code"] == "invalid_job"

        # 3. {items} where every item fails returns 400 with per-item errors.
        code, _ct, body = _request(
            base,
            "/v1/jobs/batch",
            method="POST",
            data=json.dumps({"items": [{"prompt": ""}, {"prompt": "   "}]}).encode("utf-8"),
            headers=json_headers,
        )
        assert code == HTTPStatus.BAD_REQUEST
        all_bad = json.loads(body)
        assert all_bad["jobs"] == []
        assert [err["index"] for err in all_bad["errors"]] == [0, 1]

        # 4. Rejects out-of-bounds repeat and ambiguous {job, items} shapes.
        for bad_payload in (
            {"job": {"prompt": "ok"}, "repeat": 0},
            {"job": {"prompt": "ok"}, "repeat": limits_module.MAX_BATCH_JOBS + 1},
            {"job": {"prompt": "ok"}, "items": [{"prompt": "ok"}]},
            {},
        ):
            code, _ct, _body = _request(
                base,
                "/v1/jobs/batch",
                method="POST",
                data=json.dumps(bad_payload).encode("utf-8"),
                headers=json_headers,
            )
            assert code == HTTPStatus.BAD_REQUEST


def test_http_api_defaults_cache_invalidates_on_recipe_mutation_and_revalidates(tmp_path):
    """Pre-encoded JSON cache hits on repeat requests and invalidates on recipe mutations."""
    import gzip

    model_root = tmp_path / "models"
    write_model_root(model_root)
    config = WorkflowConfig(model_root=str(model_root), loras=[])
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    runtime = RuntimeStatus("service")
    runtime.ready()
    json_headers = {"Content-Type": "application/json"}

    with (
        SubmittedJobQueue(tmp_path / "state") as jobs,
        HttpApiServer("127.0.0.1", 0, catalog, runtime, jobs, config) as server,
    ):
        host, port = server.address
        base = f"http://{host}:{port}"
        conn = HTTPConnection(host, port, timeout=10)
        try:
            # Cold & warm /v1/defaults with gzip + 304 + HEAD parity.
            conn.request("GET", "/v1/defaults", headers={"Accept-Encoding": "gzip"})
            first = conn.getresponse()
            raw_gz = first.read()
            assert first.status == HTTPStatus.OK
            assert first.getheader("Content-Encoding") == "gzip"
            etag_gz = first.getheader("ETag")
            assert etag_gz and etag_gz.endswith('-gzip"')
            defaults_v1 = json.loads(gzip.decompress(raw_gz))

            # Repeat gzip request hits cache and returns identical bytes + ETag.
            conn.request("GET", "/v1/defaults", headers={"Accept-Encoding": "gzip"})
            second = conn.getresponse()
            assert second.status == HTTPStatus.OK
            assert second.getheader("ETag") == etag_gz
            assert second.read() == raw_gz

            # Conditional GET returns 304 with empty body.
            conn.request(
                "GET",
                "/v1/defaults",
                headers={"Accept-Encoding": "gzip", "If-None-Match": etag_gz},
            )
            revalidated = conn.getresponse()
            assert revalidated.status == HTTPStatus.NOT_MODIFIED
            assert revalidated.read() == b""

            # HEAD returns empty body with matching Content-Length.
            conn.request("HEAD", "/v1/defaults", headers={"Accept-Encoding": "gzip"})
            head = conn.getresponse()
            assert head.status == HTTPStatus.OK
            assert head.getheader("Content-Length") == str(len(raw_gz))
            assert head.read() == b""

            # Create a second recipe with a distinct steps count and select it as default.
            new_recipe = _recipe_payload("Fast Test Recipe")
            new_recipe["params"]["loras"] = []
            new_recipe["params"]["steps"] = 6
            new_recipe["enhancement"] = {"preset": "base-only", "revision": 1}
            code, _ct, created_body = _request(
                base,
                "/v1/recipes",
                method="POST",
                data=json.dumps(new_recipe).encode("utf-8"),
                headers=json_headers,
            )
            assert code == HTTPStatus.CREATED, created_body
            recipe_id = json.loads(created_body)["recipe"]["id"]

            code, _ct, select_body = _request(
                base,
                "/v1/defaults",
                method="PUT",
                data=json.dumps({"recipe_id": recipe_id}).encode("utf-8"),
                headers=json_headers,
            )
            assert code == HTTPStatus.OK, select_body

            # Cached /v1/defaults must immediately reflect the newly selected recipe.
            conn.request("GET", "/v1/defaults", headers={"Accept-Encoding": "gzip"})
            after_select = conn.getresponse()
            after_gz = after_select.read()
            assert after_select.status == HTTPStatus.OK
            etag_v2 = after_select.getheader("ETag")
            assert etag_v2 != etag_gz
            defaults_v2 = json.loads(gzip.decompress(after_gz))
            assert defaults_v2["default_recipe_id"] == recipe_id
            assert defaults_v2["params"]["steps"] == 6

            # Updating the active default recipe must also invalidate /v1/defaults.
            updated_recipe = {
                **new_recipe,
                "params": {**new_recipe["params"], "steps": 7},
            }
            code, _ct, _body = _request(
                base,
                f"/v1/recipes/{recipe_id}",
                method="PUT",
                data=json.dumps(updated_recipe).encode("utf-8"),
                headers=json_headers,
            )
            assert code == HTTPStatus.OK

            conn.request("GET", "/v1/defaults", headers={"Accept-Encoding": "identity"})
            after_update = conn.getresponse()
            defaults_v3 = json.loads(after_update.read())
            assert after_update.status == HTTPStatus.OK
            assert defaults_v3["params"]["steps"] == 7

            # Pre-encoded /openapi.json serves gzip + 304 cleanly.
            conn.request("GET", "/openapi.json", headers={"Accept-Encoding": "gzip"})
            spec_res = conn.getresponse()
            spec_gz = spec_res.read()
            assert spec_res.status == HTTPStatus.OK
            assert spec_res.getheader("Content-Encoding") == "gzip"
            spec_etag = spec_res.getheader("ETag")
            assert json.loads(gzip.decompress(spec_gz))["openapi"] == "3.1.0"

            conn.request(
                "GET",
                "/openapi.json",
                headers={"Accept-Encoding": "gzip", "If-None-Match": spec_etag},
            )
            spec_304 = conn.getresponse()
            assert spec_304.status == HTTPStatus.NOT_MODIFIED
            assert spec_304.read() == b""
        finally:
            conn.close()


def test_http_api_ui_static_cache_tracks_sidecars_and_rejects_symlink_swap(
    tmp_path, monkeypatch
):
    """Static asset cache immediately reflects content/sidecar edits and symlink swaps."""
    import gzip
    from imago import http_api as http_api_module

    ui_root = tmp_path / "ui"
    assets = ui_root / "assets"
    assets.mkdir(parents=True)
    index = ui_root / "index.html"
    index.write_text("<html>v1</html>", encoding="utf-8")
    asset = assets / "app.js"
    asset.write_text("console.log('v1');", encoding="utf-8")
    outside = tmp_path / "secret.js"
    outside.write_text("secret", encoding="utf-8")

    monkeypatch.setattr(http_api_module, "UI_ROOT", ui_root)
    runtime = RuntimeStatus("source")
    catalog = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")

    with HttpApiServer("127.0.0.1", 0, catalog, runtime) as server:
        host, port = server.address
        conn = HTTPConnection(host, port, timeout=5)
        try:
            conn.request("GET", "/", headers={"Accept-Encoding": "gzip"})
            r1 = conn.getresponse()
            assert r1.status == HTTPStatus.OK
            assert r1.read() == b"<html>v1</html>"
            assert r1.getheader("Content-Encoding") is None

            # Add a fresh .gz sidecar after index.html is cached -> must be served immediately.
            gz_bytes = gzip.compress(b"<html>v1</html>")
            gz_sidecar = ui_root / "index.html.gz"
            gz_sidecar.write_bytes(gz_bytes)
            st = index.stat()
            os.utime(gz_sidecar, ns=(st.st_atime_ns + 1_000, st.st_mtime_ns + 1_000))

            conn.request("GET", "/", headers={"Accept-Encoding": "gzip"})
            r2 = conn.getresponse()
            assert r2.status == HTTPStatus.OK
            assert r2.getheader("Content-Encoding") == "gzip"
            assert r2.read() == gz_bytes

            # Cache /assets/app.js, then swap it with a symlink -> must immediately reject (404).
            conn.request("GET", "/assets/app.js")
            r3 = conn.getresponse()
            assert r3.status == HTTPStatus.OK
            assert r3.read() == b"console.log('v1');"

            asset.unlink()
            asset.symlink_to(outside)
            conn.request("GET", "/assets/app.js")
            r4 = conn.getresponse()
            assert r4.status == HTTPStatus.NOT_FOUND
            r4.read()
        finally:
            conn.close()


def test_http_api_file_response_inline_and_streaming_parity_and_orjson_fallback(
    tmp_path, monkeypatch
):
    """Inline small-file responses and streamed large-file responses match exactly."""
    from imago.api import runtime as api_runtime

    # Verify orjson fallback handles integers beyond 64-bit cleanly.
    encoded = api_runtime._encode_json({"huge": 1 << 80, "label": "中文"})
    assert json.loads(encoded) == {"huge": 1 << 80, "label": "中文"}

    output = tmp_path / "media" / "workspaces" / "owner" / "batch"
    img_path = output / "sample.png"
    _image(img_path, size=(512, 512))
    catalog = catalog_for(output, tmp_path / "state")
    record = catalog.search(limit=1)[0][0]
    runtime = RuntimeStatus("source")

    with HttpApiServer("127.0.0.1", 0, catalog, runtime) as server:
        host, port = server.address
        conn = HTTPConnection(host, port, timeout=5)
        try:
            # Inline path (file size <= INLINE_FILE_MAX_BYTES).
            conn.request("GET", f"/v1/images/{record.image_id}")
            inline_res = conn.getresponse()
            inline_body = inline_res.read()
            inline_etag = inline_res.getheader("ETag")
            inline_len = inline_res.getheader("Content-Length")
            assert inline_res.status == HTTPStatus.OK
            assert inline_body == img_path.read_bytes()

            # Streaming path (force INLINE_FILE_MAX_BYTES = 0).
            monkeypatch.setattr(api_runtime, "INLINE_FILE_MAX_BYTES", 0)
            conn.request("GET", f"/v1/images/{record.image_id}")
            stream_res = conn.getresponse()
            stream_body = stream_res.read()
            assert stream_res.status == HTTPStatus.OK
            assert stream_body == inline_body
            assert stream_res.getheader("ETag") == inline_etag
            assert stream_res.getheader("Content-Length") == inline_len

            # Conditional GET & HEAD work identically.
            conn.request(
                "GET",
                f"/v1/images/{record.image_id}",
                headers={"If-None-Match": inline_etag},
            )
            r304 = conn.getresponse()
            assert r304.status == HTTPStatus.NOT_MODIFIED
            assert r304.read() == b""
        finally:
            conn.close()


