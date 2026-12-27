"""Tests for the Phase 1 (#281) DB-authoritative catalog, sweeper, Range, and 302 SAS serving."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from http.client import HTTPConnection
import io
import json
from pathlib import Path

from PIL import Image
from PIL.PngImagePlugin import PngInfo
import pytest

from imago import metadata
from imago.db.catalog import CatalogRepository
from imago.db.engine import ControlPlaneDatabase
from imago.db.schema import images
from imago.db.sweeper import BlobSweeper
from imago.http_api import HttpApiServer
from imago.image_catalog import ImageCatalog
from imago.runtime_status import RuntimeStatus
from imago.storage.base import BlobStore, image_blob_key
from imago.storage.disk import DiskBlobStore


def _png_bytes(prompt: str = "amber lighthouse", size: tuple[int, int] = (64, 48)) -> bytes:
    manifest = {
        "schema": metadata.SCHEMA,
        "schema_version": metadata.SCHEMA_VERSION,
        "prompt": {"positive": prompt, "negative": ""},
        "image": {"width": size[0], "height": size[1]},
    }
    info = PngInfo()
    info.add_itxt(metadata.PNG_KEY, json.dumps(manifest), zip=True)
    buf = io.BytesIO()
    Image.new("RGB", size, "teal").save(buf, format="PNG", pnginfo=info)
    return buf.getvalue()


class _PresigningDiskStore(DiskBlobStore):
    """Test wrapper that returns a signed URL for presign_get like AzureBlobStore."""

    def presign_get(
        self,
        key: str,
        *,
        ttl_seconds: int = 900,
        download_name: str | None = None,
        inline: bool = True,
    ) -> str | None:
        return f"https://storage.example.test/imago/{key}?sig=test&ttl={ttl_seconds}"


def test_publish_uploads_image_and_thumbnail_before_db_commit_and_never_lists(tmp_path, monkeypatch):
    db = ControlPlaneDatabase(tmp_path / "state")
    store = DiskBlobStore(tmp_path / "blobs")
    repo = CatalogRepository(db, store)

    # 1. If BlobStore.put fails, no DB row is created.
    def failing_put(*_args, **_kwargs):
        raise OSError("transient storage failure")

    monkeypatch.setattr(store, "put", failing_put)
    with pytest.raises(OSError, match="transient storage failure"):
        repo.publish(raw_bytes=_png_bytes(), relative_path="fail.png", origin="job")
    assert repo.list_all_active() == []
    monkeypatch.undo()

    # 2. Normal publish writes both original blob and 512px WebP thumbnail, then commits DB row.
    row = repo.publish(
        raw_bytes=_png_bytes("quiet fjord"),
        relative_path="jobs/fjord.png",
        origin="job",
    )
    assert store.head(row.blob_key) is not None
    assert row.thumbnail_key is not None
    assert store.head(row.thumbnail_key) is not None

    # 3. Normal reads/searches NEVER call BlobStore.list().
    monkeypatch.setattr(
        store,
        "list",
        lambda *_args, **_kwargs: pytest.fail("gallery reads must never list BlobStore"),
    )
    rows, cursor, total = repo.search(terms=("fjord",))
    assert total == 1 and cursor is None and rows[0].image_id == row.image_id
    assert repo.get(row.image_id) is not None
    db.close()


def test_sweeper_deletes_only_old_orphans_and_expired_trash(tmp_path):
    db = ControlPlaneDatabase(tmp_path / "state")
    store = DiskBlobStore(tmp_path / "blobs")
    repo = CatalogRepository(db, store)

    live = repo.publish(raw_bytes=_png_bytes("live"), relative_path="live.png", origin="job")
    trashed = repo.publish(raw_bytes=_png_bytes("old trash"), relative_path="trash.png", origin="job")
    recent_orphan = image_blob_key("default", "orphan-recent", "png", revision="r1")
    old_orphan = image_blob_key("default", "orphan-old", "png", revision="r1")
    store.put(recent_orphan, b"recent", "image/png")
    store.put(old_orphan, b"old", "image/png")

    # Backdate old_orphan mtime so it exceeds the grace period.
    old_path = store.root / old_orphan
    past = (datetime.now(timezone.utc) - timedelta(hours=4)).timestamp()
    import os
    os.utime(old_path, (past, past))

    # Soft-delete trashed image and backdate deleted_at beyond retention.
    trashed_row = repo.soft_delete(trashed.image_id)
    assert trashed_row is not None
    with db.begin() as conn:
        conn.execute(
            images.update()
            .where(images.c.id == trashed.image_id)
            .values(deleted_at=datetime.now(timezone.utc) - timedelta(days=45))
        )

    sweeper = BlobSweeper(
        db,
        store,
        orphan_grace_seconds=3600,
        trash_retention_days=30,
    )
    report = sweeper.run_once()
    assert report.expired_trash_purged == 1
    assert report.orphan_blobs_deleted == 1
    assert store.head(live.blob_key) is not None
    assert store.head(recent_orphan) is not None
    assert store.head(old_orphan) is None
    assert store.head(trashed.blob_key) is None
    assert repo.get(trashed.image_id, include_deleted=True) is None
    db.close()


def test_http_range_requests_and_302_presigned_redirect(tmp_path, monkeypatch):
    # Part A: DiskBlobStore serves 206 Partial Content and 416 Range Not Satisfiable.
    raw = _png_bytes("range test", size=(128, 96))
    db = ControlPlaneDatabase(tmp_path / "state-a")
    disk = DiskBlobStore(tmp_path / "blobs-a")
    cat = ImageCatalog(tmp_path / "out-a", tmp_path / "state-a", db=db, blob_store=disk)
    record = cat.publish_bytes(raw, relative_path="range.png", origin="job")
    monkeypatch.setattr(
        disk,
        "list",
        lambda *_args, **_kwargs: pytest.fail("HTTP serving must never list BlobStore"),
    )
    with HttpApiServer(
        "127.0.0.1",
        0,
        cat,
        RuntimeStatus("source"),
        backfill_thumbnails=False,
    ) as server:
        conn = HTTPConnection(*server.address, timeout=10)
        try:
            conn.request("GET", f"/v1/images/{record.image_id}", headers={"Range": "bytes=0-15"})
            resp = conn.getresponse()
            body = resp.read()
            assert resp.status == 206
            assert resp.getheader("Accept-Ranges") == "bytes"
            assert resp.getheader("Content-Range") == f"bytes 0-15/{len(raw)}"
            assert body == raw[:16]

            conn.request("GET", f"/v1/images/{record.image_id}", headers={"Range": f"bytes={len(raw) + 10}-"})
            resp2 = conn.getresponse()
            resp2.read()
            assert resp2.status == 416
            assert resp2.getheader("Content-Range") == f"bytes */{len(raw)}"
        finally:
            conn.close()
    db.close()

    # Part B: Presigning BlobStore serves 302 Found to the SAS URL with Cache-Control: no-store.
    db2 = ControlPlaneDatabase(tmp_path / "state-b")
    cloud = _PresigningDiskStore(tmp_path / "blobs-b")
    cat2 = ImageCatalog(tmp_path / "out-b", tmp_path / "state-b", db=db2, blob_store=cloud)
    record2 = cat2.publish_bytes(raw, relative_path="cloud.png", origin="job")
    with HttpApiServer(
        "127.0.0.1",
        0,
        cat2,
        RuntimeStatus("source"),
        backfill_thumbnails=False,
    ) as server:
        conn = HTTPConnection(*server.address, timeout=10)
        try:
            conn.request("GET", f"/v1/images/{record2.image_id}")
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 302
            assert "no-store" in (resp.getheader("Cache-Control") or "")
            loc = resp.getheader("Location") or ""
            assert loc.startswith("https://storage.example.test/imago/")
            assert "sig=test" in loc

            conn.request("GET", f"/v1/images/{record2.image_id}/thumbnail?max_side=512")
            tresp = conn.getresponse()
            tresp.read()
            assert tresp.status == 302
            assert "no-store" in (tresp.getheader("Cache-Control") or "")
            assert ".webp" in (tresp.getheader("Location") or "")
        finally:
            conn.close()
    db2.close()
