"""Local monitoring and generated-image management API."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import socket
import threading
from http.client import HTTPConnection, IncompleteRead
from http import HTTPStatus
from pathlib import Path
from urllib.parse import urlencode
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from krea2pipe import metadata
from krea2pipe.http_api import (
    HttpApiServer,
    ImageCatalog,
    ImageNotFoundError,
    InvalidImageRequest,
    MAX_JOB_REQUEST_BYTES,
    RuntimeStatus,
    UI_ROOT,
)
from krea2pipe.jobs import SubmittedJobQueue
from krea2pipe.labels import LabelStore, THUMBNAIL_DIRECTORY
from krea2pipe.workflow import WorkflowConfig


def _image(
    path: Path,
    size: tuple[int, int] = (1600, 800),
    *,
    manifest: bool = True,
) -> dict | None:
    path.parent.mkdir(parents=True, exist_ok=True)
    info = PngInfo()
    generation_data = None
    if manifest:
        generation_data = {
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


def test_image_catalog_lists_only_safe_supported_images(tmp_path):
    output = tmp_path / "output"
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

    catalog = ImageCatalog(output, state)
    records, cursor = catalog.list()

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
    assert payload["origin"] == "source"


def test_image_catalog_separates_source_and_job_output_roots(tmp_path):
    source_output = tmp_path / "source-output"
    job_output = tmp_path / "job-output"
    _image(source_output / "same.png")
    _image(job_output / "same.png")
    _image(job_output / "client-a" / "job.png")

    catalog = ImageCatalog(
        source_output,
        tmp_path / "state",
        job_output,
    )
    records, cursor = catalog.list()

    assert cursor is None
    assert {(item.origin, item.relative_path) for item in records} == {
        ("source", "same.png"),
        ("job", "same.png"),
        ("job", "client-a/job.png"),
    }
    same = [item for item in records if item.relative_path == "same.png"]
    assert len({item.image_id for item in same}) == 2
    assert (
        catalog.resolve_output_path(str(job_output / "same.png")).origin
        == "job"
    )


def test_image_catalog_resolves_a_new_job_result_path(tmp_path):
    source_output = tmp_path / "source-output"
    job_output = tmp_path / "job-output"
    catalog = ImageCatalog(
        source_output,
        tmp_path / "state",
        job_output,
    )
    assert catalog.list()[0] == []
    result = job_output / "client-a" / "result.png"
    _image(result)

    record = catalog.resolve_output_path(str(result))

    assert record.origin == "job"
    assert record.relative_path == "client-a/result.png"
    with pytest.raises(InvalidImageRequest, match="absolute"):
        catalog.resolve_output_path("client-a/result.png")
    with pytest.raises(ImageNotFoundError, match="not found"):
        catalog.resolve_output_path(str(tmp_path / "outside.png"))


@pytest.mark.parametrize(
    ("source", "jobs"),
    [
        ("output", "output"),
        ("output", "output/jobs"),
        ("output/source", "output"),
    ],
)
def test_image_catalog_rejects_overlapping_roots(tmp_path, source, jobs):
    with pytest.raises(ValueError, match="separate, non-overlapping"):
        ImageCatalog(
            tmp_path / source,
            tmp_path / "state",
            tmp_path / jobs,
        )


def test_image_catalog_paginates_with_stable_opaque_cursors(tmp_path):
    output = tmp_path / "output"
    for index in range(3):
        path = output / f"{index}.png"
        _image(path, (32, 32))
        path.touch()

    catalog = ImageCatalog(output, tmp_path / "state")
    first, cursor = catalog.list(limit=2)
    second, final_cursor = catalog.list(limit=2, cursor=cursor)

    assert len(first) == 2
    assert cursor == first[-1].image_id
    assert len(second) == 1
    assert final_cursor is None
    assert not ({item.image_id for item in first} & {item.image_id for item in second})
    try:
        catalog.list(cursor="not-an-id")
    except InvalidImageRequest as exc:
        assert "cursor is invalid" in str(exc)
    else:
        raise AssertionError("invalid cursor was accepted")


def test_image_catalog_builds_bounded_cached_thumbnails(tmp_path):
    output = tmp_path / "output"
    _image(output / "wide.png", (2400, 1200))
    catalog = ImageCatalog(output, tmp_path / "state")
    record = catalog.list()[0][0]

    thumbnail = catalog.thumbnail(record.image_id, 512)
    repeated = catalog.thumbnail(record.image_id, 512)

    assert repeated == thumbnail
    with Image.open(thumbnail) as image:
        assert image.format == "WEBP"
        assert image.size == (512, 256)
    try:
        catalog.thumbnail(record.image_id, 1025)
    except InvalidImageRequest as exc:
        assert "between 1 and 1024" in str(exc)
    else:
        raise AssertionError("oversized thumbnail was accepted")

    _image(output / "wide.png", (1200, 1200))
    catalog.reconcile()
    replacement = catalog.thumbnail(record.image_id, 512)
    assert replacement != thumbnail
    assert not thumbnail.exists()
    with Image.open(replacement) as image:
        assert image.size == (512, 512)


def test_image_revision_changes_after_same_timestamp_inode_replacement(
    tmp_path,
):
    output = tmp_path / "output"
    path = output / "generated.png"
    _image(path, (400, 400))
    catalog = ImageCatalog(output, tmp_path / "state")
    original = catalog.list()[0][0]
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
    assert current.inode != original.inode
    assert current.revision != original.revision


def test_thumbnail_cache_is_never_cataloged_inside_output(tmp_path):
    output = tmp_path / "output"
    _image(output / "generated.png", (1000, 500))
    catalog = ImageCatalog(output, output)
    record = catalog.list()[0][0]

    catalog.thumbnail(record.image_id, 128)
    records, _cursor = catalog.list()

    assert [item.relative_path for item in records] == ["generated.png"]


def test_image_catalog_extracts_generation_data_and_deletes_image(tmp_path):
    output = tmp_path / "output"
    expected = _image(output / "generated.png")
    catalog = ImageCatalog(output, tmp_path / "state")
    record = catalog.list()[0][0]
    thumbnail = catalog.thumbnail(record.image_id, 128)

    assert catalog.generation_data(record.image_id) == expected
    catalog.delete(record.image_id)

    assert not record.path.exists()
    assert not thumbnail.exists()
    try:
        catalog.get(record.image_id)
    except ImageNotFoundError:
        pass
    else:
        raise AssertionError("deleted image remained in the catalog")


def test_http_api_resolves_a_job_result_path_to_an_image(tmp_path):
    source_output = tmp_path / "source-output"
    job_output = tmp_path / "job-output"
    result = job_output / "client-a" / "result.png"
    _image(result)
    runtime = RuntimeStatus("source")
    catalog = ImageCatalog(
        source_output,
        tmp_path / "state",
        job_output,
    )

    with HttpApiServer("127.0.0.1", 0, catalog, runtime) as server:
        host, port = server.address
        base = f"http://{host}:{port}"
        query = urlencode({"path": str(result)})
        code, content_type, body = _request(
            base,
            f"/v1/images/resolve?{query}",
        )
        missing_code, _missing_type, missing_body = _request(
            base,
            "/v1/images/resolve?"
            + urlencode({"path": str(tmp_path / "missing.png")}),
        )

    assert (code, content_type) == (HTTPStatus.OK, "application/json")
    image = json.loads(body)["image"]
    assert image["origin"] == "job"
    assert image["path"] == "client-a/result.png"
    assert missing_code == HTTPStatus.NOT_FOUND
    assert json.loads(missing_body)["error"]["code"] == "image_not_found"


def test_label_save_captures_the_cached_1024px_training_image(
    tmp_path,
    monkeypatch,
):
    output = tmp_path / "output"
    state = tmp_path / "state"
    _image(output / "VM01" / "sample.png", (1600, 800))
    runtime = RuntimeStatus("source")
    catalog = ImageCatalog(output, state)
    record = catalog.list()[0][0]
    cached = catalog.thumbnail(record.image_id, 1024)
    labels = LabelStore(state)

    def unexpected_encode(*_args, **_kwargs):
        raise AssertionError("the existing 1024px thumbnail must be reused")

    monkeypatch.setattr(catalog, "_encode_thumbnail", unexpected_encode)
    with HttpApiServer(
        "127.0.0.1",
        0,
        catalog,
        runtime,
        labels=labels,
    ) as server:
        host, port = server.address
        code, content_type, body = _request(
            f"http://{host}:{port}",
            "/v1/labels",
            method="POST",
            data=json.dumps(
                {
                    "labels": [
                        {
                            "path": "VM01/sample.png",
                            "verdict": "defect",
                        }
                    ]
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )

    assert code == HTTPStatus.OK
    assert content_type == "application/json"
    assert json.loads(body)["captured"] == 1
    label = labels.get("VM01/sample.png")
    assert label is not None
    assert label.thumbnail == (
        f"{THUMBNAIL_DIRECTORY}/VM01/sample.png.webp"
    )
    captured = state / label.thumbnail
    assert captured.read_bytes() == cached.read_bytes()
    with Image.open(captured) as image:
        assert image.format == "WEBP"
        assert image.size == (1024, 512)


def test_label_save_rejects_a_missing_image_without_writing_a_label(tmp_path):
    output = tmp_path / "output"
    state = tmp_path / "state"
    runtime = RuntimeStatus("source")
    catalog = ImageCatalog(output, state)
    labels = LabelStore(state)

    with HttpApiServer(
        "127.0.0.1",
        0,
        catalog,
        runtime,
        labels=labels,
    ) as server:
        host, port = server.address
        code, _content_type, body = _request(
            f"http://{host}:{port}",
            "/v1/labels",
            method="POST",
            data=json.dumps(
                {
                    "labels": [
                        {
                            "path": "VM01/missing.png",
                            "verdict": "clean",
                        }
                    ]
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )

    assert code == HTTPStatus.BAD_REQUEST
    assert json.loads(body)["error"]["code"] == "invalid_request"
    assert labels.summary()["total"] == 0
    assert not (state / THUMBNAIL_DIRECTORY).exists()


def test_cached_image_get_avoids_a_full_catalog_rescan(tmp_path, monkeypatch):
    output = tmp_path / "output"
    _image(output / "generated.png")
    catalog = ImageCatalog(output, tmp_path / "state")
    record = catalog.list()[0][0]
    monkeypatch.setattr(
        catalog,
        "reconcile",
        lambda: (_ for _ in ()).throw(AssertionError("unexpected full scan")),
    )

    assert catalog.get(record.image_id) == record


def test_thumbnail_encoding_runs_outside_the_catalog_lock(tmp_path):
    """Concurrent thumbnails must not serialise behind the catalog lock."""
    output = tmp_path / "output"
    for index in range(4):
        _image(output / f"image-{index}.png", (900, 900))
    catalog = ImageCatalog(output, tmp_path / "state")
    records = catalog.list()[0]
    barrier = threading.Barrier(len(records), timeout=10)
    original = catalog._encode_thumbnail

    def encode(source, target, max_side):
        # Every worker has to be inside the encoder at once, which is only
        # possible while no shared lock is held.
        barrier.wait()
        original(source, target, max_side)

    catalog._encode_thumbnail = encode
    with ThreadPoolExecutor(len(records)) as pool:
        paths = list(
            pool.map(
                lambda item: catalog.thumbnail(item.image_id, 128),
                records,
            )
        )

    assert len({path.name for path in paths}) == len(records)
    assert all(path.is_file() for path in paths)
    assert catalog._thumbnail_gates == {}


def test_repeated_thumbnail_requests_encode_once(tmp_path):
    output = tmp_path / "output"
    _image(output / "shared.png", (800, 800))
    catalog = ImageCatalog(output, tmp_path / "state")
    record = catalog.list()[0][0]
    calls: list[int] = []
    original = catalog._encode_thumbnail

    def encode(source, target, max_side):
        calls.append(max_side)
        original(source, target, max_side)

    catalog._encode_thumbnail = encode
    with ThreadPoolExecutor(6) as pool:
        paths = list(
            pool.map(lambda _index: catalog.thumbnail(record.image_id, 256), range(6))
        )

    assert len(set(paths)) == 1
    assert calls == [256]
    assert catalog._thumbnail_gates == {}


def test_listing_reuses_a_recent_scan_until_invalidated(tmp_path):
    output = tmp_path / "output"
    _image(output / "first.png", (400, 400))
    catalog = ImageCatalog(output, tmp_path / "state")

    assert len(catalog.list()[0]) == 1

    _image(output / "second.png", (400, 400))
    # The debounce window is still open, so the walk is skipped.
    assert len(catalog.list()[0]) == 1

    catalog.invalidate()
    assert len(catalog.list()[0]) == 2


def test_completed_outputs_skip_the_immediate_full_catalog_walk(
    tmp_path,
    monkeypatch,
):
    output = tmp_path / "output"
    _image(output / "first.png", (400, 400))
    catalog = ImageCatalog(output, tmp_path / "state")
    assert len(catalog.list()[0]) == 1
    # Make the last full walk old enough that only direct registration can
    # keep the event-driven first-page request on the fast path.
    catalog._reconciled_at = 1.0
    second = output / "second.png"
    _image(second, (400, 400))

    assert catalog.register_output_paths([str(second)]) is True
    monkeypatch.setattr(
        catalog,
        "_record",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("unexpected full catalog walk")
        ),
    )

    records, _cursor = catalog.list()
    assert {record.relative_path for record in records} == {
        "first.png",
        "second.png",
    }

    catalog._direct_update_at = 1.0
    with pytest.raises(AssertionError, match="unexpected full catalog walk"):
        catalog.list()


def test_completed_status_registers_outputs_before_publishing(tmp_path, monkeypatch):
    output = tmp_path / "output"
    _image(output / "first.png", (400, 400))
    catalog = ImageCatalog(output, tmp_path / "state")
    assert len(catalog.list()[0]) == 1
    catalog._reconciled_at = 1.0
    second = output / "second.png"
    _image(second, (400, 400))
    runtime = RuntimeStatus("source")

    with HttpApiServer("127.0.0.1", 0, catalog, runtime):
        runtime.complete([str(second)])

    monkeypatch.setattr(
        catalog,
        "_record",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("unexpected full catalog walk")
        ),
    )
    records, _cursor = catalog.list()

    assert {record.relative_path for record in records} == {
        "first.png",
        "second.png",
    }


def test_http_api_exposes_status_images_metadata_and_deletion(tmp_path):
    output = tmp_path / "output"
    expected = _image(output / "generated.png", (1600, 800))
    runtime = RuntimeStatus("source")
    catalog = ImageCatalog(output, tmp_path / "state")

    with HttpApiServer("127.0.0.1", 0, catalog, runtime) as server:
        host, port = server.address
        base = f"http://{host}:{port}"

        code, _content_type, body = _request(base, "/health")
        assert code == HTTPStatus.SERVICE_UNAVAILABLE
        assert json.loads(body)["ready"] is False

        runtime.ready()
        runtime.set_queue(total=4, completed=3, pending=1)
        code, content_type, body = _request(base, "/health")
        assert (code, content_type) == (HTTPStatus.OK, "application/json")
        assert json.loads(body) == {"status": "ok", "ready": True}

        code, _content_type, body = _request(base, "/v1/status")
        status = json.loads(body)
        assert status["mode"] == "source"
        assert status["queue"]["pending"] == 1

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
    output = tmp_path / "output"
    _image(output / "generated.png", (1200, 600))
    runtime = RuntimeStatus("source")
    runtime.ready()
    catalog = ImageCatalog(output, tmp_path / "state")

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
    catalog = ImageCatalog(tmp_path / "output", tmp_path / "state")

    with HttpApiServer("127.0.0.1", 0, catalog, runtime) as server:
        host, port = server.address
        code, _content_type, _body = _request(
            f"http://{host}:{port}",
            "/health",
        )

    assert code == HTTPStatus.OK
    assert (port, 1) in observed


def test_http_api_rejects_stale_versioned_image_urls(tmp_path):
    output = tmp_path / "output"
    path = output / "generated.png"
    _image(path, (640, 320))
    runtime = RuntimeStatus("source")
    runtime.ready()
    catalog = ImageCatalog(output, tmp_path / "state")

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


def test_http_api_closes_the_connection_after_a_rejected_body(tmp_path):
    """An unread request body would otherwise be parsed as the next request."""
    output = tmp_path / "output"
    runtime = RuntimeStatus("source")
    runtime.ready()
    catalog = ImageCatalog(output, tmp_path / "state")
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
    catalog = ImageCatalog(tmp_path / "output", tmp_path / "state")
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
        assert "Krea2 Studio" in html
        assets = re.findall(r'(?:href|src)="(/assets/[^"]+)"', html)
        assert assets
        for asset in assets:
            with urlopen(f"{base}{asset}", timeout=5) as response:
                assert response.status == HTTPStatus.OK
                assert response.headers["Cache-Control"] == (
                    "public, max-age=31536000, immutable"
                )
                assert response.read()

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
    runtime = RuntimeStatus("source")
    runtime.ready()
    catalog = ImageCatalog(tmp_path / "output", tmp_path / "state")

    def disconnect(*_args, **_kwargs):
        raise BrokenPipeError

    monkeypatch.setattr(
        "krea2pipe.http_api.shutil.copyfileobj",
        disconnect,
    )
    caplog.set_level("DEBUG", logger="krea2pipe.http_api")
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


def test_http_api_distinguishes_missing_and_invalid_generation_data(tmp_path):
    output = tmp_path / "output"
    _image(output / "plain.png", manifest=False)
    invalid = output / "invalid.png"
    info = PngInfo()
    info.add_text(metadata.PNG_KEY, "{}")
    Image.new("RGB", (32, 32)).save(invalid, pnginfo=info)
    runtime = RuntimeStatus("source")
    catalog = ImageCatalog(output, tmp_path / "state")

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


def test_http_api_submits_and_reports_jobs(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = ImageCatalog(tmp_path / "output", tmp_path / "state")
    config = WorkflowConfig(
        output_dir=str(tmp_path / "output"),
        job_output_dir=str(tmp_path / "job-output"),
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
        assert submitted["state"] == "queued"
        assert submitted["request"]["prompt"] == "portrait prompt"
        assert submitted["request"]["params"]["seed"] == 123
        assert submitted["request"]["output"]["subdir"] == "client-a"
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
        assert render_cfg.output_dir == str(tmp_path / "job-output")
        assert render_cfg.subdir == "client-a"
        code, _content_type, body = _request(
            base,
            submitted["url"],
        )
        assert code == HTTPStatus.OK
        assert json.loads(body)["job"]["state"] == "running"

        jobs.complete(claimed.job_id, ["/data/output/portrait.png"])
        code, _content_type, body = _request(
            base,
            submitted["url"],
        )
        completed = json.loads(body)["job"]
        assert code == HTTPStatus.OK
        assert completed["state"] == "succeeded"
        assert completed["result"]["paths"] == [
            "/data/output/portrait.png"
        ]

        code, _content_type, body = _request(
            base,
            "/v1/jobs/00000000000000000000000000000000",
        )
        assert code == HTTPStatus.NOT_FOUND
        assert json.loads(body)["error"]["code"] == "job_not_found"


def test_http_api_publishes_the_generation_defaults(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = ImageCatalog(tmp_path / "output", tmp_path / "state")
    config = WorkflowConfig(
        output_dir=str(tmp_path / "output"),
        job_output_dir=str(tmp_path / "job-output"),
        seed=100,
        width=1024,
        height=1024,
        steps=9,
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
        assert payload["params"]["width"] == 1024
        assert payload["params"]["height"] == 1024
        assert payload["params"]["steps"] == 9
        assert payload["params"]["seed"] == 100
        assert payload["output"] == {"subdir": ""}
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


def test_http_api_hides_defaults_without_a_job_config(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = ImageCatalog(tmp_path / "output", tmp_path / "state")

    with HttpApiServer("127.0.0.1", 0, catalog, runtime) as server:
        host, port = server.address
        code, _content_type, body = _request(
            f"http://{host}:{port}", "/v1/defaults"
        )

    assert code == HTTPStatus.NOT_FOUND
    assert json.loads(body)["error"]["code"] == "not_found"


def test_http_api_validates_job_list_query(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = ImageCatalog(tmp_path / "output", tmp_path / "state")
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
    catalog = ImageCatalog(tmp_path / "output", tmp_path / "state")
    caplog.set_level("DEBUG", logger="krea2pipe.http_api")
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
    catalog = ImageCatalog(tmp_path / "output", tmp_path / "state")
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
    assert json.loads(body)["error"]["code"] == "service_unavailable"
    assert queued == 0


def test_http_api_ignores_stale_deployment_marker(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = ImageCatalog(tmp_path / "output", tmp_path / "state")
    marker = tmp_path / "deploying"
    marker.write_text("999999999")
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


def test_http_api_validates_job_submissions_and_accepts_concurrency(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = ImageCatalog(tmp_path / "output", tmp_path / "state")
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


def test_http_api_rejects_mutation_and_non_loopback_binding(tmp_path):
    runtime = RuntimeStatus("source")
    catalog = ImageCatalog(tmp_path / "output", tmp_path / "state")
    with HttpApiServer("127.0.0.1", 0, catalog, runtime) as server:
        host, port = server.address
        code, _content_type, body = _request(
            f"http://{host}:{port}",
            "/v1/jobs",
            method="POST",
        )
        assert code == HTTPStatus.METHOD_NOT_ALLOWED
        assert json.loads(body)["error"]["code"] == "method_not_allowed"

    try:
        with HttpApiServer("0.0.0.0", 0, catalog, runtime):
            pass
    except ValueError as exc:
        assert "loopback" in str(exc)
    else:
        raise AssertionError("non-loopback API binding was accepted")
