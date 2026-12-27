"""The storage-authoritative gallery: the blob store is the only record of an image."""

from __future__ import annotations

import io
import json
import threading
import time
from http.client import HTTPConnection
from pathlib import Path

import pytest
import torch
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from imago import image_output, metadata
from imago.http_api import HttpApiServer
from imago.image_catalog import ImageCatalog, ImageNotFoundError
from imago.runtime_status import RuntimeStatus
from imago.storage import layout
from imago.storage.disk import DiskBlobStore

OWNER = layout.workspace_area(layout.OWNER_WORKSPACE_ID)


def _png_bytes(prompt: str = "amber lighthouse", size: tuple[int, int] = (64, 48), color: str = "teal") -> bytes:
    manifest = {
        "schema": metadata.SCHEMA,
        "schema_version": metadata.SCHEMA_VERSION,
        "prompt": {"positive": prompt, "negative": ""},
        "image": {"width": size[0], "height": size[1]},
    }
    info = PngInfo()
    info.add_itxt(metadata.PNG_KEY, json.dumps(manifest), zip=True)
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG", pnginfo=info)
    return buffer.getvalue()


def _catalog(tmp_path: Path) -> ImageCatalog:
    return ImageCatalog.on_disk(tmp_path / "media", tmp_path / "state")


def _put(catalog: ImageCatalog, key: str, data: bytes | None = None) -> str:
    catalog.blob_store.put(key, data or _png_bytes(), layout.content_type(key))
    return key


def test_the_index_is_built_from_the_store_and_follows_it(tmp_path):
    catalog = _catalog(tmp_path)
    create = _put(catalog, f"{OWNER}create/2026-12/a.png", _png_bytes("silver aurora"))
    batch = _put(catalog, f"{layout.SYSTEM_AREA}source/HOST/b.png")
    idle = _put(catalog, f"{layout.SYSTEM_AREA}idle/2026-12/c.png")
    _put(catalog, f"{OWNER}compare/run/case/d.png")
    _put(catalog, f"{OWNER}inputs/references/e.png")
    (tmp_path / "media" / "workspaces" / "owner" / "create" / "notes.txt").write_text("not an image")

    records, _cursor, total = catalog.search()
    assert total == 3
    assert {record.key: record.origin for record in records} == {create: "create", batch: "source", idle: "idle"}
    assert all(record.image_id == layout.image_id(record.area, record.key[len(record.area):]) for record in records)
    # Comparison results exist but stay out of the gallery.
    assert catalog.resolve_key(f"{OWNER}compare/run/case/d.png").origin == "compare"
    found, _cursor, _total = catalog.search(query="silver aurora")
    assert [record.key for record in found] == [create]

    # A file deleted by hand leaves at the next listing; one added appears.
    (tmp_path / "media" / Path(batch)).unlink()
    added = _put(catalog, f"{OWNER}create/2026-12/added.png")
    catalog.reconcile()
    keys = {record.key for record in catalog.search()[0]}
    assert keys == {create, idle, added}


def test_a_read_of_an_image_removed_by_hand_answers_not_found_and_drops_it(tmp_path):
    catalog = _catalog(tmp_path)
    key = _put(catalog, f"{OWNER}create/a.png")
    record = catalog.resolve_key(key)
    (tmp_path / "media" / Path(key)).unlink()
    with pytest.raises(ImageNotFoundError):
        catalog.read_image_bytes(record)
    with pytest.raises(ImageNotFoundError):
        catalog.get(record.image_id, _reconcile=False)


def test_the_watcher_picks_up_changes_made_outside_the_service(tmp_path):
    catalog = _catalog(tmp_path)
    seen: list[tuple[list[str], list[str]]] = []
    catalog.add_listener(lambda updated, removed: seen.append(([r.key for r in updated], removed)))
    catalog.start()
    try:
        time.sleep(0.5)
        key = _put(catalog, f"{OWNER}create/watched.png")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not any(key in updated for updated, _ in seen):
            time.sleep(0.1)
        record = catalog.get(layout.image_id(OWNER, "create/watched.png"), _reconcile=False)
        (tmp_path / "media" / Path(key)).unlink()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not any(record.image_id in removed for _, removed in seen):
            time.sleep(0.1)
        assert any(record.image_id in removed for _, removed in seen)
        with pytest.raises(ImageNotFoundError):
            catalog.get(record.image_id, _reconcile=False)
    finally:
        catalog.close()


def test_start_does_not_wait_for_the_first_listing_but_reads_do(tmp_path, monkeypatch):
    catalog = _catalog(tmp_path)
    key = _put(catalog, f"{OWNER}create/a.png")
    listing = threading.Event()
    original = ImageCatalog._inspect

    def slow_inspect(self, key, info):
        listing.wait(10)
        return original(self, key, info)

    monkeypatch.setattr(ImageCatalog, "_inspect", slow_inspect)
    started = time.monotonic()
    catalog.start()
    try:
        assert time.monotonic() - started < 1
        threading.Timer(0.3, listing.set).start()
        # A read during the first listing waits for it instead of missing the image.
        record = catalog.resolve_key(key)
        assert record.key == key
        assert catalog.search()[2] == 1
    finally:
        catalog.close()


def test_delete_trashes_in_the_area_and_restore_keeps_id_thumbnails_and_mark(tmp_path):
    catalog = _catalog(tmp_path)
    key = _put(catalog, f"{OWNER}create/a.png")
    record = catalog.resolve_key(key)
    thumbnail, _record, side = catalog.thumbnail_blob(record.image_id, 512)
    assert thumbnail.startswith(f"{OWNER}.thumbnails/") and side == 512
    catalog.favorites.add(record.image_id)

    catalog.delete(record.image_id)
    assert catalog.blob_store.head(key) is None
    [entry] = catalog.trash.entries()
    assert entry.key.startswith(f"{OWNER}.trash/") and entry.origin == "create" and entry.favorite
    assert catalog.blob_store.head(thumbnail) is not None
    assert catalog.favorites.count() == 0

    restored, missing, conflicts = catalog.trash.restore([entry.entry_id])
    assert [target for _entry, target in restored] == [key] and not missing and not conflicts
    again = catalog.get(record.image_id, _reconcile=False)
    assert again.revision == record.revision
    assert catalog.favorites.count() == 1

    catalog.delete(record.image_id)
    [entry] = catalog.trash.entries()
    assert catalog.trash.purge([entry.entry_id]) == ([entry.entry_id], [])
    assert catalog.blob_store.head(thumbnail) is None
    assert not catalog.favorites.contains(record.image_id)
    assert catalog.trash.entries() == []


def test_a_restore_onto_a_taken_key_is_a_conflict_and_expired_entries_go(tmp_path):
    catalog = _catalog(tmp_path)
    key = _put(catalog, f"{OWNER}create/a.png")
    record = catalog.resolve_key(key)
    catalog.delete(record.image_id)
    _put(catalog, key, _png_bytes(color="red"))
    [entry] = catalog.trash.entries()
    assert catalog.trash.restore([entry.entry_id]) == ([], [], [entry.entry_id])
    assert catalog.trash.purge_expired(now_ns=entry.expires_at_ns - 1) == 0
    assert catalog.trash.purge_expired(now_ns=entry.expires_at_ns) == 1


def test_prune_removes_thumbnails_of_images_gone_or_replaced(tmp_path):
    catalog = _catalog(tmp_path)
    kept = catalog.resolve_key(_put(catalog, f"{OWNER}create/kept.png"))
    gone_key = _put(catalog, f"{OWNER}create/gone.png")
    gone = catalog.resolve_key(gone_key)
    catalog.thumbnail_blob(kept.image_id, 256)
    catalog.thumbnail_blob(gone.image_id, 256)
    assert catalog.wait_for_thumbnail_warm()

    def thumbnails_of(image_id):
        return {
            info.key for info in catalog.blob_store.list(layout.thumbnail_prefix(OWNER))
            if layout.parse_thumbnail_key(info.key)[0] == image_id
        }

    kept_thumbnails, gone_thumbnails = thumbnails_of(kept.image_id), thumbnails_of(gone.image_id)
    assert kept_thumbnails and gone_thumbnails
    (tmp_path / "media" / Path(gone_key)).unlink()
    catalog.reconcile()
    assert catalog.prune_thumbnails() == len(gone_thumbnails)
    assert thumbnails_of(kept.image_id) == kept_thumbnails
    assert thumbnails_of(gone.image_id) == set()


def test_renders_written_through_the_store_are_registered(tmp_path):
    catalog = _catalog(tmp_path)
    keys = image_output.save_image_batch(
        torch.rand(1, 8, 8, 3), str(tmp_path / "media" / "workspaces" / "owner"),
        subdir="create/%month", extension="png",
    )
    assert keys[0].startswith(f"{OWNER}create/") and keys[0].endswith(".png")
    assert catalog.register_outputs(keys)
    [record] = catalog.search()[0]
    assert record.key == keys[0] and record.origin == "create"


def test_concurrent_thumbnail_requests_encode_once(tmp_path, monkeypatch):
    catalog = _catalog(tmp_path)
    record = catalog.resolve_key(_put(catalog, f"{OWNER}create/a.png"))
    # Indexing warms thumbnails in the background; start from none.
    assert catalog.wait_for_thumbnail_warm()
    catalog.delete_thumbnails(record.area, record.image_id)
    calls = []
    original = ImageCatalog._encode_thumbnail

    def encode(data, side):
        calls.append(side)
        time.sleep(0.1)
        return original(data, side)

    monkeypatch.setattr(ImageCatalog, "_encode_thumbnail", staticmethod(encode))
    threads = [threading.Thread(target=catalog.thumbnail_blob, args=(record.image_id, 512)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert calls == [512]


def test_an_image_replaced_behind_the_service_is_never_served_under_its_old_etag(tmp_path):
    catalog = _catalog(tmp_path)
    key = _put(catalog, f"{OWNER}create/replaced.png", _png_bytes(color="red"))
    # Another size: a same-size rewrite within one file-time tick keeps the disk ETag.
    replacement = _png_bytes(color="blue", size=(96, 72))
    with HttpApiServer("127.0.0.1", 0, catalog, RuntimeStatus("source"), backfill_thumbnails=False) as server:
        record = catalog.resolve_key(key)
        # A thumbnail warm reading the new file would re-index it first (also right).
        assert catalog.wait_for_thumbnail_warm()
        (tmp_path / "media" / Path(key)).write_bytes(replacement)
        conn = HTTPConnection(*server.address, timeout=10)
        try:
            conn.request("GET", f"/v1/images/{record.image_id}")
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 404
            conn.request("GET", f"/v1/images/{record.image_id}")
            resp = conn.getresponse()
            body = resp.read()
            assert resp.status == 200 and body == replacement
            assert resp.getheader("ETag") != f'"{record.image_id}-{record.revision}"'
        finally:
            conn.close()


class _PresigningDiskStore(DiskBlobStore):
    """A disk store that signs URLs as the Azure store does."""

    def presign_get(self, key, *, ttl_seconds=900, download_name=None, inline=True):
        return f"https://storage.example.test/imago/{key}?sig=test&ttl={ttl_seconds}"


def test_http_range_requests_and_302_presigned_redirect(tmp_path):
    raw = _png_bytes("range test", size=(128, 96))
    catalog = _catalog(tmp_path / "a")
    key = _put(catalog, f"{OWNER}create/range.png", raw)
    record = catalog.resolve_key(key)
    with HttpApiServer("127.0.0.1", 0, catalog, RuntimeStatus("source"), backfill_thumbnails=False) as server:
        conn = HTTPConnection(*server.address, timeout=10)
        try:
            conn.request("GET", f"/v1/images/{record.image_id}", headers={"Range": "bytes=0-15"})
            resp = conn.getresponse()
            body = resp.read()
            assert resp.status == 206
            assert resp.getheader("Content-Range") == f"bytes 0-15/{len(raw)}"
            assert body == raw[:16]
            conn.request("GET", f"/v1/images/{record.image_id}", headers={"Range": f"bytes={len(raw) + 10}-"})
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 416
        finally:
            conn.close()

    cloud = _PresigningDiskStore(tmp_path / "b" / "media")
    catalog = ImageCatalog(cloud, state_dir=tmp_path / "b" / "state")
    cloud.put(f"{OWNER}create/cloud.png", raw, "image/png")
    record = catalog.resolve_key(f"{OWNER}create/cloud.png")
    with HttpApiServer("127.0.0.1", 0, catalog, RuntimeStatus("source"), backfill_thumbnails=False) as server:
        conn = HTTPConnection(*server.address, timeout=10)
        try:
            conn.request("GET", f"/v1/images/{record.image_id}")
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 302
            assert "no-store" in (resp.getheader("Cache-Control") or "")
            assert (resp.getheader("Location") or "").startswith("https://storage.example.test/imago/")
            conn.request("GET", f"/v1/images/{record.image_id}/thumbnail?max_side=512")
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 302
            assert ".thumbnails/" in (resp.getheader("Location") or "")
        finally:
            conn.close()
