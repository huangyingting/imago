"""CPU regression coverage for catalog, cache, and scheduler scaling."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gzip
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import sqlite3
import threading

import piexif
from PIL import Image
from PIL.PngImagePlugin import PngInfo
import pytest

from krea2pipe import http_api, metadata
from krea2pipe.favorites import FavoriteStore
from krea2pipe.http_api import HttpApiServer, ImageCatalog, RuntimeStatus
from krea2pipe.jobs import SubmittedJobQueue
from krea2pipe.labels import Label, LabelStore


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
    result = ImageCatalog(tmp_path / "output", tmp_path / "state")
    monkeypatch.setattr(result, "warm_thumbnails", lambda *_args, **_kwargs: None)
    return result


def test_gallery_index_rehydrates_records_and_search_without_opening_images(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    path = cat.output_root / "first.png"
    image(path, "amber observatory")
    assert cat.search(query="observatory")[2] == 1
    cold = catalog(tmp_path, monkeypatch)
    assert len(cold._records) == 1
    monkeypatch.setattr(Image, "open", lambda *_args, **_kwargs: pytest.fail("unchanged image reopened"))
    assert cold.search(query="observatory")[2] == 1
    assert cold.list()[0][0].relative_path == "first.png"


def test_gallery_index_prunes_deleted_and_replaced_records(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    path = cat.output_root / "first.png"
    image(path, "old")
    record = cat.list()[0][0]
    replacement = path.with_name("replacement.png")
    image(replacement, "new observatory")
    replacement.replace(path)
    cat.register_output_paths([str(path)])
    cold = catalog(tmp_path, monkeypatch)
    assert cold.search(query="old")[2] == 0
    assert cold.search(query="observatory")[2] == 1
    cold.delete(record.image_id)
    assert not catalog(tmp_path, monkeypatch).search(query="observatory")[0]


def test_scan_does_not_block_hot_reads_and_merges_api_writes(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    old = cat.output_root / "old.png"
    image(old)
    record = cat.list()[0][0]
    scanned = threading.Event()
    release = threading.Event()
    original = cat._record

    def paused(*args):
        result = original(*args)
        if args[2] == old:
            scanned.set()
            assert release.wait(5)
        return result

    monkeypatch.setattr(cat, "_record", paused)
    with ThreadPoolExecutor(2) as pool:
        scan = pool.submit(cat.reconcile)
        try:
            assert scanned.wait(5)
            assert pool.submit(cat.get, record.image_id).result(2) == record
            fresh = cat.output_root / "fresh.png"
            image(fresh, "new observatory")
            assert cat.register_output_paths([str(fresh)])
            cat.delete(record.image_id)
        finally:
            release.set()
        scan.result(5)
    assert [r.relative_path for r in cat.list()[0]] == ["fresh.png"]
    assert cat.search(query="observatory")[2] == 1
    assert record.image_id not in cat._search_documents


def test_scan_does_not_resurrect_registered_then_deleted_new_record(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    cat.reconcile()
    path = cat.output_root / "new.png"
    image(path)
    scanned = threading.Event()
    release = threading.Event()
    original = cat._record

    def paused(*args):
        result = original(*args)
        if threading.current_thread().name.startswith("scan"):
            scanned.set()
            assert release.wait(5)
        return result

    monkeypatch.setattr(cat, "_record", paused)
    with ThreadPoolExecutor(1, thread_name_prefix="scan") as pool:
        scan = pool.submit(cat.reconcile)
        try:
            assert scanned.wait(5)
            cat.register_output_paths([str(path)])
            cat.delete(cat._image_id(path.name))
        finally:
            release.set()
        scan.result(5)
    assert cat.list()[0] == []
    assert not cat._search_documents


def test_invalidation_during_scan_is_not_lost(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    image(cat.output_root / "first.png")
    cat.reconcile()
    original = cat._image_files

    def invalidated(root):
        yield from original(root)
        cat.invalidate()

    monkeypatch.setattr(cat, "_image_files", invalidated)
    cat.reconcile()
    assert cat._reconciled_at == 0


def test_scan_preserves_registered_replacement_and_its_metadata(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    path = cat.output_root / "image.png"
    image(path, "old lighthouse")
    record = cat.list()[0][0]
    started = threading.Event()
    release = threading.Event()
    original = cat._record

    def paused(*args):
        result = original(*args)
        if threading.current_thread().name.startswith("scan"):
            started.set()
            assert release.wait(5)
        return result

    monkeypatch.setattr(cat, "_record", paused)
    with ThreadPoolExecutor(1, thread_name_prefix="scan") as pool:
        scan = pool.submit(cat.reconcile)
        try:
            assert started.wait(5)
            replacement = path.with_name("replacement.png")
            image(replacement, "new observatory")
            replacement.replace(path)
            cat.register_output_paths([str(path)])
        finally:
            release.set()
        scan.result(5)
    current = cat.get(record.image_id)
    assert current.revision != record.revision
    assert cat.generation_data(current.image_id)["prompt"]["positive"] == "new observatory"
    assert cat.search(query="observatory")[2] == 1
    assert cat.search(query="lighthouse")[2] == 0


def test_unchanged_scan_reuses_stat_records_documents_and_sorted_snapshot(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    image(cat.output_root / "a.png")
    image(cat.output_root / "b.png")
    cat.reconcile()
    ordered = cat._ordered_snapshot()

    def unexpected(*_args, **_kwargs):
        raise AssertionError("unchanged files must not be reopened or resolved")

    monkeypatch.setattr(cat, "_safe_file", unexpected)
    monkeypatch.setattr(http_api.Image, "open", unexpected)
    cat.reconcile()
    assert cat._ordered_snapshot() is ordered
    assert cat.search(query="amber forest")[2] == 2


def test_catalog_keeps_accessible_images_when_child_directory_is_denied(
    tmp_path, monkeypatch, caplog,
):
    cat = catalog(tmp_path, monkeypatch)
    image(cat.output_root / "accessible.png")
    denied = cat.output_root / "denied"
    image(denied / "hidden.png")
    image(cat.output_root / "readable" / "other.png")
    original = os.scandir

    def scandir(path):
        if Path(path) == denied:
            raise PermissionError("directory access denied")
        return original(path)

    monkeypatch.setattr(http_api.os, "scandir", scandir)
    records, _cursor = cat.list()
    assert {record.relative_path for record in records} == {
        "accessible.png", "readable/other.png",
    }
    assert "catalog skipped inaccessible directory" in caplog.text
    assert str(denied) in caplog.text


@pytest.mark.parametrize("operation", ["is_dir", "is_file", "stat"])
def test_catalog_keeps_accessible_images_when_entry_metadata_is_denied(
    tmp_path, monkeypatch, caplog, operation,
):
    cat = catalog(tmp_path, monkeypatch)
    image(cat.output_root / "accessible.png")
    image(cat.output_root / "denied.png")
    original = os.scandir

    class DeniedEntry:
        def __init__(self, entry):
            self.entry = entry
            self.name = entry.name

        def __getattr__(self, name):
            if name == operation:
                def denied(**_kwargs):
                    raise PermissionError("entry access denied")
                return denied
            return getattr(self.entry, name)

    @contextmanager
    def scandir(path):
        with original(path) as entries:
            yield (
                DeniedEntry(entry) if entry.name == "denied.png" else entry
                for entry in entries
            )

    monkeypatch.setattr(http_api.os, "scandir", scandir)
    records, _cursor = cat.list()
    assert [record.relative_path for record in records] == ["accessible.png"]
    assert "catalog skipped inaccessible entry" in caplog.text
    assert "denied.png" in caplog.text


def test_unfiltered_cursor_uses_cached_position(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    for index in range(5):
        image(cat.output_root / f"{index}.png")
    cat.reconcile()
    ordered = cat._ordered_snapshot()

    class NoIteration(tuple):
        def __iter__(self):
            raise AssertionError("cursor lookup must not walk the ordered catalog")

    cat._ordered_records = NoIteration(ordered)
    page, _cursor = cat.list(limit=1, cursor=ordered[2].image_id)
    assert page == [ordered[3]]


def test_bulk_stale_ids_scan_once_and_thumbnail_cleanup_scans_once(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    for name in ("a.png", "b.png", "keep.png"):
        image(cat.output_root / name)
    cat.reconcile()
    by_name = {r.relative_path: r for r in cat.snapshot()}
    cat.thumbnail_root.mkdir(parents=True)
    for record in by_name.values():
        cat._thumbnail_path(record, 512).write_bytes(b"cached tile")
    walks = []
    cache_scans = []
    reconcile = cat.reconcile
    scandir = os.scandir

    def counted_reconcile(**kwargs):
        walks.append(1)
        return reconcile(**kwargs)

    def counted_scandir(path):
        if Path(path) == cat.thumbnail_root:
            cache_scans.append(1)
        return scandir(path)

    monkeypatch.setattr(cat, "reconcile", counted_reconcile)
    monkeypatch.setattr(http_api.os, "scandir", counted_scandir)
    stale = [f"{index:032x}" for index in range(5)]
    deleted, missing, failed = cat.delete_many([
        by_name["a.png"].image_id, *stale, by_name["b.png"].image_id,
    ])
    assert len(deleted) == 2 and missing == stale and failed == []
    assert len(walks) == len(cache_scans) == 1
    assert list(cat.thumbnail_root.iterdir()) == [
        cat._thumbnail_path(by_name["keep.png"], 512),
    ]


def test_thumbnail_budget_prioritizes_visible_waiters():
    budget = http_api._ThumbnailBudget(workers=1)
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
    budget = http_api._ThumbnailBudget(workers=1)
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
    cat = ImageCatalog(tmp_path / "output", tmp_path / "state")
    for index in range(12):
        image(cat.output_root / f"{index}.png")
    records = cat.list()[0]
    lock = threading.Lock()
    saturated = threading.Event()
    release = threading.Event()
    active = 0
    peak = 0

    def encode(_source, target, _side):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(active, peak)
            if active == http_api.THUMBNAIL_ENCODE_WORKERS:
                saturated.set()
        try:
            assert release.wait(5)
            target.write_bytes(b"tile")
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(cat, "_encode_thumbnail", encode)
    with ThreadPoolExecutor(12) as pool:
        futures = [pool.submit(cat.thumbnail, r.image_id, 128) for r in records]
        try:
            assert saturated.wait(5)
        finally:
            release.set()
        assert all(f.result(5).exists() for f in futures)
    assert peak == http_api.THUMBNAIL_ENCODE_WORKERS
    assert not cat._thumbnail_gates
    assert not cat._thumbnail_budget._priorities


def test_thumbnail_replacement_during_encode_never_keeps_stale_tile(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    path = cat.output_root / "image.png"
    image(path)
    record = cat.list()[0][0]
    original = cat._encode_thumbnail

    def replaced(source, target, side):
        original(source, target, side)
        image(path, "replacement")
        cat.register_output_paths([str(path)])

    monkeypatch.setattr(cat, "_encode_thumbnail", replaced)
    with pytest.raises(http_api.ImageNotFoundError):
        cat.thumbnail(record.image_id, 128, expected_revision=record.revision)
    assert not cat._thumbnail_path(record, 128).exists()
    assert not cat._thumbnail_gates


def test_new_outputs_jump_ahead_of_thumbnail_backfill(tmp_path, monkeypatch):
    monkeypatch.setattr(http_api, "THUMBNAIL_WARM_WORKERS", 1)
    cat = ImageCatalog(tmp_path / "output", tmp_path / "state")
    for index in range(4):
        image(cat.output_root / f"old-{index}.png")
    started = threading.Event()
    release = threading.Event()
    order = []
    original = cat._encode_thumbnail

    def encode(source, target, side):
        if side == max(http_api.WARM_THUMBNAIL_SIDES):
            order.append(target.name[:32])
            if len(order) == 1:
                started.set()
                assert release.wait(5)
        original(source, target, side)

    monkeypatch.setattr(cat, "_encode_thumbnail", encode)
    try:
        assert cat.warm_missing_thumbnails() == 4
        assert started.wait(5)
        fresh = cat.output_root / "fresh.png"
        image(fresh)
        cat.register_output_paths([str(fresh)])
    finally:
        release.set()
    assert cat.wait_for_thumbnail_warm(10)
    assert order[1] == cat._image_id("fresh.png")
    cat.close()


def test_generation_metadata_cache_is_bounded_and_returns_copies(tmp_path, monkeypatch):
    monkeypatch.setattr(http_api, "MAX_CACHED_MANIFESTS", 2)
    cat = catalog(tmp_path, monkeypatch)
    for index in range(4):
        image(cat.output_root / f"{index}.png")
    cat.reconcile()
    assert len(cat._manifest_cache) == 2
    assert len(cat._search_documents) == 4
    record = cat.list()[0][0]
    first = cat.generation_data(record.image_id)
    first["prompt"]["positive"] = "mutated by caller"
    assert cat.generation_data(record.image_id)["prompt"]["positive"] == "amber forest"
    assert len(cat._manifest_cache) == 2


def test_metadata_changed_during_uncached_read_is_not_cached_under_old_revision(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    path = cat.output_root / "image.png"
    image(path, "old")
    record = cat.list()[0][0]
    cat._manifest_cache.clear()
    original = metadata.read_generation_manifest

    def replaced(file):
        image(path, "new")
        return original(file)

    monkeypatch.setattr(http_api, "read_generation_manifest", replaced)
    with pytest.raises(http_api.ImageNotFoundError):
        cat.generation_data(record.image_id)
    assert record.image_id not in cat._manifest_cache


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
    path = cat.output_root / "truncated.jpg"
    path.parent.mkdir(parents=True)
    Image.new("RGB", (16, 16), "navy").save(path, exif=b"Exif\0\0II*\0")
    with Image.open(path) as opened:
        opened.load()
        assert opened.size == (16, 16)
    with pytest.raises(ValueError, match="invalid krea2pipe EXIF metadata"):
        metadata.read_generation_manifest(path)

    records, _cursor = cat.list()
    assert [record.relative_path for record in records] == ["truncated.jpg"]
    assert cat.search(query="truncated")[2] == 1
    with pytest.raises(
        http_api.InvalidGenerationDataError, match="invalid krea2pipe EXIF metadata",
    ):
        cat.generation_data(records[0].image_id)
    assert "could not index image metadata" in caplog.text
    assert str(path) in caplog.text


def test_generation_data_etag_revalidates_and_changes_with_revision(tmp_path, monkeypatch):
    cat = catalog(tmp_path, monkeypatch)
    path = cat.output_root / "image.png"
    image(path)
    record = cat.list()[0][0]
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
        queue.cancel_queued()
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


def test_favorite_reads_do_not_wait_for_snapshot_write_and_failures_rollback(tmp_path, monkeypatch):
    store = FavoriteStore(tmp_path)
    store.add("first")
    ids = store.ids()
    assert store.ids() is ids
    started = threading.Event()
    release = threading.Event()
    original = store._write_locked

    def paused(entries):
        started.set()
        assert release.wait(5)
        original(entries)

    monkeypatch.setattr(store, "_write_locked", paused)
    with ThreadPoolExecutor(2) as pool:
        write = pool.submit(store.add, "second")
        try:
            assert started.wait(5)
            assert pool.submit(store.count).result(2) == 1
        finally:
            release.set()
        assert write.result(5)
    assert store.ids() == {"first", "second"}

    def failed(_entries):
        raise OSError("write failed")

    monkeypatch.setattr(store, "_write_locked", failed)
    with pytest.raises(OSError):
        store.remove("first")
    assert store.contains("first")
    assert FavoriteStore(tmp_path).contains("first")


def test_identical_labels_skip_snapshot_and_thumbnail_rewrites(tmp_path, monkeypatch):
    store = LabelStore(tmp_path / "state")
    source = tmp_path / "tile.webp"
    source.write_bytes(b"tile")
    label = Label("a.jpg", "clean")
    store.record([label], thumbnails={"a.jpg": source})
    recorded = store.get("a.jpg")

    def unexpected(*_args):
        raise AssertionError("unchanged label should not rewrite the dataset")

    monkeypatch.setattr(store, "_save_locked", unexpected)
    monkeypatch.setattr("krea2pipe.labels.shutil.copyfile", unexpected)
    assert store.record([label, label], thumbnails={"a.jpg": source}) == 2
    assert store.get("a.jpg") == recorded
    assert store.summary()["total"] == 1


def test_label_snapshot_failure_does_not_publish_in_memory(tmp_path, monkeypatch):
    store = LabelStore(tmp_path)
    store.record([Label("a.jpg", "clean")])

    def failed(_labels):
        raise OSError("write failed")

    monkeypatch.setattr(store, "_save_locked", failed)
    with pytest.raises(OSError):
        store.record([Label("a.jpg", "defect")])
    assert store.get("a.jpg").verdict == "clean"
    assert LabelStore(tmp_path).get("a.jpg").verdict == "clean"


def test_label_reads_do_not_wait_for_disk_snapshot(tmp_path, monkeypatch):
    store = LabelStore(tmp_path)
    store.record([Label("a.jpg", "clean")])
    started = threading.Event()
    release = threading.Event()
    original = store._save_locked

    def paused(labels):
        started.set()
        assert release.wait(5)
        original(labels)

    monkeypatch.setattr(store, "_save_locked", paused)
    with ThreadPoolExecutor(2) as pool:
        write = pool.submit(store.record, [Label("a.jpg", "defect")])
        try:
            assert started.wait(5)
            assert pool.submit(store.get, "a.jpg").result(2).verdict == "clean"
        finally:
            release.set()
        assert write.result(5) == 1
    assert store.get("a.jpg").verdict == "defect"
