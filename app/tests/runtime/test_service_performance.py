"""CPU regression coverage for catalog, cache, and scheduler scaling."""

from concurrent.futures import ThreadPoolExecutor
import gzip
from http.client import HTTPConnection
import json
import sqlite3
import threading

import piexif
from PIL import Image
from PIL.PngImagePlugin import PngInfo
import pytest

from imago import http_api, image_catalog, metadata
from imago.http_api import HttpApiServer
from imago.runtime_status import RuntimeStatus
from imago.jobs import SubmittedJobQueue
from imago.storage import layout
from gallery_layout import catalog_for, key_of, batch_root, thumbnail_file


def image(path, prompt="amber forest"):
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": metadata.SCHEMA,
        "schema_version": metadata.SCHEMA_VERSION,
        "prompt": {"positive": prompt, "negative": ""},
    }
    info = PngInfo()
    info.add_itxt(metadata.PNG_KEY, json.dumps(manifest), zip=True)
    Image.new("RGB", (32, 24), "navy").save(path, pnginfo=info)
    return manifest


def catalog(tmp_path, monkeypatch):
    result = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    monkeypatch.setattr(result, "warm_thumbnails", lambda *_args, **_kwargs: None)
    return result


def test_gallery_index_prunes_deleted_and_replaced_records(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    path = batch_root(cat) / "first.png"
    image(path, "old")
    record = cat.search()[0][0]
    replacement = path.with_name("replacement.png")
    image(replacement, "new observatory")
    replacement.replace(path)
    cat.register_outputs([key_of(cat, path)])
    cold = catalog(tmp_path, monkeypatch)
    assert cold.search(query="old")[2] == 0
    assert cold.search(query="observatory")[2] == 1
    cold.delete(record.image_id)
    assert not catalog(tmp_path, monkeypatch).search(query="observatory")[0]


def paused_scan(cat, monkeypatch, name, started, release):
    """Hold the listing thread right after it inspects ``name``."""
    original = cat._inspect
    inspected = []

    def paused(key, info):
        result = original(key, info)
        if threading.current_thread().name.startswith("scan") and key.endswith(f"/{name}"):
            inspected.append(result)
            started.set()
            assert release.wait(5)
        return result

    monkeypatch.setattr(cat, "_inspect", paused)
    return inspected


def test_scan_does_not_block_hot_reads_and_merges_api_writes(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    old = batch_root(cat) / "old.png"
    image(old)
    record = cat.search()[0][0]
    image(batch_root(cat) / "slow.png")
    scanned = threading.Event()
    release = threading.Event()
    paused_scan(cat, monkeypatch, "slow.png", scanned, release)
    with ThreadPoolExecutor(2, thread_name_prefix="scan") as scans, ThreadPoolExecutor(1) as pool:
        scan = scans.submit(cat.reconcile)
        try:
            assert scanned.wait(5)
            assert pool.submit(cat.get, record.image_id).result(2) == record
            fresh = batch_root(cat) / "fresh.png"
            image(fresh, "new observatory")
            assert cat.register_outputs([key_of(cat, fresh)])
            cat.delete(record.image_id)
        finally:
            release.set()
        scan.result(5)
    assert sorted(r.relative_path for r in cat.search()[0]) == ["fresh.png", "slow.png"]
    assert cat.search(query="observatory")[2] == 1
    with pytest.raises(image_catalog.ImageNotFoundError):
        cat.get(record.image_id)
    assert [entry.image_id for entry in cat.trash.entries()] == [record.image_id]


def test_scan_does_not_resurrect_registered_then_deleted_new_record(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    cat.reconcile()
    path = batch_root(cat) / "new.png"
    image(path)
    scanned = threading.Event()
    release = threading.Event()
    paused_scan(cat, monkeypatch, "new.png", scanned, release)
    with ThreadPoolExecutor(1, thread_name_prefix="scan") as pool:
        scan = pool.submit(cat.reconcile)
        try:
            assert scanned.wait(5)
            cat.register_outputs([key_of(cat, path)])
            cat.delete(layout.image_id(cat.areas[0], "batch/new.png"))
        finally:
            release.set()
        scan.result(5)
    assert cat.search()[0] == []
    assert cat._records == {}


def test_invalidation_during_scan_is_not_lost(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    image(batch_root(cat) / "first.png")
    cat.reconcile()
    original = cat.blob_store.list

    def invalidated(prefix=""):
        yield from original(prefix)
        if prefix in cat.areas:
            cat.invalidate()

    monkeypatch.setattr(cat.blob_store, "list", invalidated)
    cat.reconcile()
    assert cat._reconciled_at == 0


def test_scan_preserves_registered_replacement_and_its_metadata(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    cat.reconcile()
    path = batch_root(cat) / "image.png"
    image(path, "old lighthouse")
    started = threading.Event()
    release = threading.Event()
    inspected = paused_scan(cat, monkeypatch, "image.png", started, release)
    with ThreadPoolExecutor(1, thread_name_prefix="scan") as pool:
        scan = pool.submit(cat.reconcile)
        try:
            assert started.wait(5)
            replacement = path.with_name("replacement.png")
            image(replacement, "new observatory")
            replacement.replace(path)
            cat.register_outputs([key_of(cat, path)])
        finally:
            release.set()
        scan.result(5)
    stale = inspected[0].record
    current = cat.get(stale.image_id)
    assert current.revision != stale.revision
    assert cat.generation_data(current.image_id)["prompt"]["positive"] == "new observatory"
    assert cat.search(query="observatory")[2] == 1
    assert cat.search(query="lighthouse")[2] == 0


def test_unchanged_listing_reuses_records_documents_and_sorted_snapshot(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    image(batch_root(cat) / "a.png")
    image(batch_root(cat) / "b.png")
    cat.reconcile()
    ordered = [r.image_id for r in cat.search()[0]]
    snapshot = cat._gallery_snapshot()

    def unexpected(*_args, **_kwargs):
        raise AssertionError("unchanged images must not be reopened")

    monkeypatch.setattr(cat.blob_store, "open", unexpected)
    monkeypatch.setattr(image_catalog.Image, "open", unexpected)
    cat.reconcile()
    assert cat._gallery_snapshot() is snapshot
    assert [r.image_id for r in cat.search()[0]] == ordered
    assert cat.search(query="amber forest")[2] == 2


def test_unfiltered_cursor_uses_cached_position(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    for index in range(5):
        image(batch_root(cat) / f"{index}.png")
    cat.reconcile()
    ordered = cat.search()[0]

    def unexpected(*_args, **_kwargs):
        raise AssertionError("cursor lookup must not list BlobStore")

    monkeypatch.setattr(cat.blob_store, "list", unexpected)
    page, _cursor, _total = cat.search(limit=1, cursor=ordered[2].image_id)
    assert page == [ordered[3]]


def test_bulk_stale_ids_do_not_relist_and_delete_never_lists_thumbnails(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    for name in ("a.png", "b.png", "keep.png"):
        image(batch_root(cat) / name)
    cat.reconcile()
    by_name = {r.relative_path: r for r in cat.search(limit=200)[0]}
    tiles = {thumbnail_file(cat, record.image_id, 512) for record in by_name.values()}
    listings = []
    original = cat.blob_store.list

    def counted_list(prefix=""):
        listings.append(prefix)
        return original(prefix)

    monkeypatch.setattr(cat.blob_store, "list", counted_list)
    stale = [f"{index:032x}" for index in range(5)]
    deleted, missing, failed = cat.delete_many([
        by_name["a.png"].image_id, *stale, by_name["b.png"].image_id,
    ])
    assert len(deleted) == 2 and missing == stale and failed == []
    # The fresh index answers the stale IDs, and thumbnail keys are exact, so
    # a bulk delete lists nothing; the trash keeps the tiles for a restore.
    assert listings == []
    assert all(tile.is_file() for tile in tiles)


def test_thumbnail_budget_prioritizes_visible_waiters():
    budget = image_catalog._ThumbnailBudget(workers=1)
    order = []

    def enter(priority):
        with budget.acquire(priority):
            order.append(priority)

    with ThreadPoolExecutor(2) as pool:
        with budget.acquire(0):
            background = pool.submit(enter, 2)
            visible = pool.submit(enter, 0)
            with budget._condition:
                assert budget._condition.wait_for(
                    lambda: sum(budget._waiting) == 2, timeout=2,
                ) or sum(budget._waiting) == 2
        background.result(5)
        visible.result(5)
    assert order == [0, 2]


def test_visible_request_promotes_deduplicated_background_work():
    budget = image_catalog._ThumbnailBudget(workers=1)
    order = []

    def enter(key, priority):
        with budget.acquire(priority, key):
            order.append(key)

    with ThreadPoolExecutor(2) as pool:
        with budget.acquire(0):
            budget.promote("visible-tile", 2)
            background = pool.submit(enter, "visible-tile", 2)
            published = pool.submit(enter, "published-tile", 1)
            with budget._condition:
                assert budget._condition.wait_for(
                    lambda: sum(budget._waiting) == 2, timeout=2,
                )
            budget.promote("visible-tile", 0)
        background.result(5)
        published.result(5)
    assert order == ["visible-tile", "published-tile"]


def test_thumbnail_encoding_has_shared_concurrency_bound(tmp_path, monkeypatch):
    cat = catalog_for(tmp_path / "media" / "workspaces" / "owner" / "batch", tmp_path / "state")
    for index in range(12):
        image(batch_root(cat) / f"{index}.png")
    records = cat.search()[0]
    lock = threading.Lock()
    saturated = threading.Event()
    release = threading.Event()
    active = 0
    peak = 0

    def encode(_data, _side):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(active, peak)
            if active == image_catalog.THUMBNAIL_ENCODE_WORKERS:
                saturated.set()
        try:
            assert release.wait(5)
            return b"tile"
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(cat, "_encode_thumbnail", encode)
    with ThreadPoolExecutor(12) as pool:
        futures = [pool.submit(cat.thumbnail_blob, r.image_id, 128) for r in records]
        try:
            assert saturated.wait(5)
        finally:
            release.set()
        assert all(cat.blob_store.head(f.result(5)[0]) is not None for f in futures)
    assert cat.wait_for_thumbnail_warm(10)
    assert peak == image_catalog.THUMBNAIL_ENCODE_WORKERS
    assert not cat._thumbnail_gates
    assert not cat._thumbnail_budget._priorities
    cat.close()


def test_thumbnail_replacement_during_encode_never_keeps_stale_tile(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    path = batch_root(cat) / "image.png"
    image(path)
    record = cat.search()[0][0]
    original = cat._encode_thumbnail

    def replaced(data, side):
        encoded = original(data, side)
        image(path, "replacement")
        cat.register_outputs([key_of(cat, path)])
        return encoded

    monkeypatch.setattr(cat, "_encode_thumbnail", replaced)
    key, _record, side = cat.thumbnail_blob(record.image_id, 128, expected_revision=record.revision)
    # A tile is keyed by the revision it was rendered from, so the replacement
    # never serves it and the next prune removes it.
    assert key == cat.thumbnail_key(record, side)
    monkeypatch.setattr(cat, "_encode_thumbnail", original)
    current = cat.get(record.image_id)
    assert current.revision != record.revision
    assert cat.thumbnail_blob(record.image_id, 128)[0] == cat.thumbnail_key(current, side) != key
    assert cat.prune_thumbnails() == 1
    assert cat.blob_store.head(key) is None
    assert not cat._thumbnail_gates


def test_new_outputs_jump_ahead_of_thumbnail_backfill(tmp_path, monkeypatch):
    monkeypatch.setattr(image_catalog, "THUMBNAIL_WARM_WORKERS", 1)
    cat = catalog(tmp_path, monkeypatch)
    for index in range(4):
        image(batch_root(cat) / f"old-{index}.png")
    cat.reconcile()
    monkeypatch.delattr(cat, "warm_thumbnails")
    started = threading.Event()
    release = threading.Event()
    order = []
    original = cat.thumbnail_blob

    def thumbnail(image_id, side, **kwargs):
        if side == max(image_catalog.WARM_THUMBNAIL_SIDES):
            order.append(image_id)
            if len(order) == 1:
                started.set()
                assert release.wait(5)
        return original(image_id, side, **kwargs)

    monkeypatch.setattr(cat, "thumbnail_blob", thumbnail)
    try:
        assert cat.warm_missing_thumbnails() == 4
        assert started.wait(5)
        fresh = batch_root(cat) / "fresh.png"
        image(fresh)
        cat.register_outputs([key_of(cat, fresh)])
    finally:
        release.set()
    assert cat.wait_for_thumbnail_warm(10)
    assert order[1] == layout.image_id("workspaces/owner/", "batch/fresh.png")
    assert len(order) == 5
    cat.close()


def test_generation_metadata_cache_is_bounded_and_returns_copies(tmp_path, monkeypatch):
    monkeypatch.setattr(image_catalog, "MAX_CACHED_MANIFESTS", 2)
    cat = catalog(tmp_path, monkeypatch)
    for index in range(4):
        image(batch_root(cat) / f"{index}.png")
    cat.reconcile()
    assert len(cat._manifest_cache) == 2
    assert cat.search(query="amber forest")[2] == 4
    record = cat.search()[0][0]
    first = cat.generation_data(record.image_id)
    first["prompt"]["positive"] = "mutated by caller"
    assert cat.generation_data(record.image_id)["prompt"]["positive"] == "amber forest"
    assert len(cat._manifest_cache) == 2


def test_metadata_changed_during_uncached_read_is_not_cached_under_old_revision(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    path = batch_root(cat) / "image.png"
    image(path, "old")
    record = cat.search()[0][0]
    cat._manifest_cache.clear()
    # Replaced before the index has listed the store again.
    image(path, "new")
    with pytest.raises(image_catalog.ImageNotFoundError):
        cat.generation_data(record.image_id, expected_revision=record.revision)
    cat.reconcile()
    updated = cat.get(record.image_id)
    assert updated.revision != record.revision
    assert cat.generation_data(updated.image_id)["prompt"]["positive"] == "new"


@pytest.mark.parametrize("extension", ["jpg", "webp"])
def test_metadata_uses_embedded_exif_bytes_without_reopening(tmp_path, monkeypatch, extension):
    manifest = {
        "schema": metadata.SCHEMA, "schema_version": metadata.SCHEMA_VERSION,
        "prompt": {"positive": "forêt 雨"},
    }
    path = tmp_path / f"image.{extension}"
    exif = piexif.dump({
        "0th": {piexif.ImageIFD.ImageDescription: json.dumps(manifest).encode()},
    })
    Image.new("RGB", (16, 16)).save(path, exif=exif)
    original = piexif.load
    inputs = []

    def load(value):
        inputs.append(value)
        return original(value)

    monkeypatch.setattr(piexif, "load", load)
    assert metadata.read_generation_manifest(path) == manifest
    assert len(inputs) == 1 and isinstance(inputs[0], bytes)


def test_truncated_exif_does_not_remove_a_decodable_image_from_catalog(
    tmp_path, monkeypatch, caplog,
):
    cat = catalog(tmp_path, monkeypatch)
    path = batch_root(cat) / "truncated.jpg"
    path.parent.mkdir(parents=True)
    Image.new("RGB", (16, 16), "navy").save(path, exif=b"Exif\0\0II*\0")
    with Image.open(path) as opened:
        opened.load()
        assert opened.size == (16, 16)
    with pytest.raises(ValueError, match="invalid imago EXIF metadata"):
        metadata.read_generation_manifest(path)

    records, _cursor, _total = cat.search()
    assert [record.relative_path for record in records] == ["truncated.jpg"]
    assert cat.search(query="truncated")[2] == 1
    with pytest.raises(
        image_catalog.InvalidGenerationDataError, match="invalid imago EXIF metadata",
    ):
        cat.generation_data(records[0].image_id)
    assert "could not index image metadata" in caplog.text
    assert key_of(cat, path) in caplog.text


def test_generation_data_etag_revalidates_and_changes_with_revision(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    path = batch_root(cat) / "image.png"
    image(path)
    record = cat.search()[0][0]
    with HttpApiServer(
        "127.0.0.1", 0, cat, RuntimeStatus("source"), backfill_thumbnails=False,
    ) as server:
        connection = HTTPConnection(*server.address, timeout=5)
        route = f"/v1/images/{record.image_id}/generation-data"
        connection.request("GET", route)
        response = connection.getresponse()
        assert response.status == 200
        etag = response.getheader("ETag")
        assert response.getheader("Cache-Control") == "private, no-cache"
        response.read()
        connection.request("GET", route, headers={"If-None-Match": etag})
        response = connection.getresponse()
        assert response.status == 304 and response.read() == b""
        image(path, "new observatory")
        cat.reconcile()
        connection.request("GET", route, headers={"If-None-Match": etag})
        response = connection.getresponse()
        assert response.status == 200
        assert response.getheader("ETag") != etag
        assert json.loads(response.read())["prompt"]["positive"] == "new observatory"
        connection.close()


def test_static_sidecars_negotiate_quality_and_representation_etags(tmp_path, monkeypatch):
    web = tmp_path / "web"
    assets = web / "assets"
    assets.mkdir(parents=True)
    raw = b"console.log('asset');" * 20
    (assets / "index-test.js").write_bytes(raw)
    gz = gzip.compress(raw)
    (assets / "index-test.js.gz").write_bytes(gz)
    br = b"opaque build-time brotli representation"
    (assets / "index-test.js.br").write_bytes(br)
    monkeypatch.setattr(http_api, "UI_ROOT", web)
    cat = catalog(tmp_path, monkeypatch)
    with HttpApiServer(
        "127.0.0.1", 0, cat, RuntimeStatus("source"), backfill_thumbnails=False,
    ) as server:
        connection = HTTPConnection(*server.address, timeout=5)

        def request(encoding, etag=None):
            headers = {"Accept-Encoding": encoding}
            if etag:
                headers["If-None-Match"] = etag
            connection.request("GET", "/assets/index-test.js", headers=headers)
            response = connection.getresponse()
            body = response.read()
            return response, body

        response, body = request("identity")
        assert body == raw
        identity_etag = response.getheader("ETag")
        response, body = request("gzip;q=1, br;q=0.2")
        gzip_etag = response.getheader("ETag")
        assert response.getheader("Content-Encoding") == "gzip"
        assert response.getheader("Content-Type").startswith("text/javascript")
        assert int(response.getheader("Content-Length")) == len(gz)
        assert response.getheader("Vary") == "Accept-Encoding"
        assert "immutable" in response.getheader("Cache-Control")
        assert gzip.decompress(body) == raw and gzip_etag != identity_etag
        response, body = request("gzip", gzip_etag)
        assert response.status == 304 and not body
        assert response.getheader("Vary") == "Accept-Encoding"
        response, body = request("gzip", identity_etag)
        assert response.status == 200 and body == gz
        response, body = request("br;q=1, gzip;q=0.2")
        assert response.getheader("Content-Encoding") == "br" and body == br
        response, body = request("gzip;q=0, br;q=0")
        assert body == raw and response.getheader("Content-Encoding") is None
        response, _body = request("*;q=0, identity;q=0")
        assert response.status == 406
        connection.close()


def test_job_count_cache_tracks_commits_and_external_changes(tmp_path):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        assert queue.counts()["queued"] == 0
        statements = []
        queue._db.set_trace_callback(statements.append)
        first = queue.submit("one")
        queue.submit("two")
        assert queue.counts()["queued"] == 2
        queue.claim_next()
        queue.complete(first.job_id, ["result.png"])
        queue.cancel_queued_jobs()
        assert queue.counts() == {
            "queued": 0, "running": 0, "succeeded": 1, "failed": 0,
        }
        assert not any("GROUP BY" in statement for statement in statements)
        with sqlite3.connect(queue.path) as other:
            other.execute("UPDATE submitted_jobs SET state = 'failed'")
        assert queue.counts()["failed"] == 1
        assert any("GROUP BY" in statement for statement in statements)
        returned = queue.counts()
        returned["failed"] = 99
        assert queue.counts()["failed"] == 1


def test_favorite_reads_do_not_wait_for_marker_writes_and_failures_change_nothing(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    for name in ("first.png", "second.png"):
        image(batch_root(cat) / name)
    cat.reconcile()
    first, second = (layout.image_id(cat.areas[0], f"batch/{name}") for name in ("first.png", "second.png"))
    store = cat.favorites
    assert store.add(first)
    started = threading.Event()
    release = threading.Event()
    put = cat.blob_store.put

    def paused(key, data, content_type):
        started.set()
        assert release.wait(5)
        return put(key, data, content_type)

    monkeypatch.setattr(cat.blob_store, "put", paused)
    with ThreadPoolExecutor(2) as pool:
        write = pool.submit(store.add, second)
        try:
            assert started.wait(5)
            assert pool.submit(store.count).result(2) == 1
        finally:
            release.set()
        assert write.result(5)
    assert store.ids() == {first, second}

    def failed(*_args):
        raise OSError("write failed")

    monkeypatch.setattr(cat.blob_store, "delete", failed)
    with pytest.raises(OSError):
        store.remove(first)
    assert store.contains(first)
    store.reload()
    assert store.contains(first)
