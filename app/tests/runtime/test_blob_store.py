"""Provider contract tests for BlobStore (DiskBlobStore and AzureBlobStore)."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from imago.storage.azure_blob import AzureBlobStore
import threading
import time

from imago.storage import layout
from imago.storage.base import (
    BlobAlreadyExistsError,
    BlobChange,
    BlobNotFoundError,
    BlobStore,
    validate_blob_key,
)
from imago.storage.disk import DiskBlobStore
from imago.storage.factory import StorageConfig, build_blob_store


def _run_blob_store_contract(store: BlobStore) -> None:
    area = layout.workspace_area("ws-1")
    key = f"{area}create/2026-12-27/a.png"
    payload = b"0123456789abcdef" * 4

    assert store.head(key) is None
    meta = store.put(key, payload, "image/png")
    assert meta.key == key
    assert meta.size == len(payload)
    assert meta.etag

    # Write-once semantics: duplicate put with same key fails.
    with pytest.raises(BlobAlreadyExistsError):
        store.put(key, b"overwrite", "image/png")

    headed = store.head(key)
    assert headed is not None
    assert headed.size == len(payload)
    assert headed.etag == meta.etag

    # Full read + Range reads.
    with store.open(key) as stream:
        assert stream.length == len(payload)
        assert stream.read_all() == payload

    with store.open(key, byte_range=(10, 15)) as partial:
        assert partial.read_all() == payload[10:16]

    # Listing skips the dot directories below the prefix, but lists inside one.
    image_id = layout.image_id(area, "create/2026-12-27/a.png")
    thumbnail = layout.thumbnail_key(area, image_id, "0" * 24, 512)
    store.put(thumbnail, b"webp-bytes", "image/webp")
    assert {m.key for m in store.list(area)} == {key}
    assert {m.key for m in store.list(layout.thumbnail_prefix(area))} == {thumbnail}

    # Rename moves without overwriting.
    trashed = layout.trash_key(1, layout.parse_image_key(key, area))
    moved = store.rename(key, trashed)
    assert moved.key == trashed and store.head(key) is None
    with store.open(trashed) as stream:
        assert stream.read_all() == payload
    with pytest.raises(BlobNotFoundError):
        store.rename(key, trashed)
    store.put(key, b"taken again", "image/png")
    with pytest.raises(BlobAlreadyExistsError):
        store.rename(trashed, key)
    assert store.head(trashed) is not None

    # Delete is idempotent.
    assert store.delete(key) is True
    assert store.delete(key) is False
    assert store.head(key) is None
    with pytest.raises(BlobNotFoundError):
        store.open(key)


def test_disk_blob_store_contract(tmp_path):
    store = DiskBlobStore(tmp_path / "blobs")
    _run_blob_store_contract(store)
    assert store.presign_get("workspaces/ws-1/source/a.png") is None


def _collect_changes(store: BlobStore, prefix: str, action, *, poll_interval: float) -> list[BlobChange]:
    stop = threading.Event()
    seen: list[BlobChange] = []
    started = threading.Event()

    def run() -> None:
        started.set()
        for batch in store.watch(prefix, stop=stop, poll_interval=poll_interval):
            seen.extend(batch)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    started.wait(5)
    time.sleep(0.5)
    action()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and not any(change.kind == "deleted" for change in seen):
        time.sleep(0.1)
    stop.set()
    thread.join(10)
    return seen


def test_disk_watch_reports_changes_below_the_prefix_and_skips_dot_directories(tmp_path):
    store = DiskBlobStore(tmp_path / "blobs")
    key = "source/day/a.png"

    def action() -> None:
        store.put(key, b"png", "image/png")
        store.put(".thumbnails/ab/x.webp", b"webp", "image/webp")
        store.put("source/.trash/hidden.png", b"png", "image/png")
        time.sleep(1)
        store.delete(key)

    seen = _collect_changes(store, "source/", action, poll_interval=1.0)
    assert BlobChange("added", key) in seen
    assert BlobChange("deleted", key) in seen
    assert all(change.key.startswith("source/") and "/." not in change.key for change in seen)


def test_blob_keys_accept_only_the_reserved_dot_segments():
    assert validate_blob_key(".trash/1-x/source/a.png")
    assert validate_blob_key("workspaces/w/.favorites/abc")
    for bad in (".hidden/a.png", "source/.git/config", "a/.thumbnail/b"):
        with pytest.raises(ValueError):
            validate_blob_key(bad)


def test_blob_key_validation_rejects_traversal_and_bad_characters():
    for bad in ("", "/abs/path", "../escape", "a/../b", "a\\b", "a\x00b"):
        with pytest.raises(ValueError):
            validate_blob_key(bad)
    assert validate_blob_key("workspaces/default/images/abc.png") == "workspaces/default/images/abc.png"


def test_storage_config_forbids_plaintext_secrets_in_toml():
    with pytest.raises(ValueError, match="plaintext Azure connection string"):
        StorageConfig.from_mapping({
            "provider": "azure-blob",
            "azure-container": "imago",
            "azure-connection-string": "DefaultEndpointsProtocol=https;AccountKey=secret",
        })
    cfg_missing = StorageConfig.from_mapping({
        "provider": "azure-blob",
        "azure-container": "imago",
    })
    with pytest.raises(ValueError, match="azure-account-url"):
        build_blob_store(cfg_missing, default_disk_root="/tmp/imago-test-state")

    cfg = StorageConfig.from_mapping({"provider": "disk"})
    assert cfg.provider == "disk"
    store = build_blob_store(cfg, default_disk_root="/tmp/imago-test-state")
    assert isinstance(store, DiskBlobStore)


class _FakeAzureBlobClient:
    def __init__(self, backing: dict[str, dict], key: str) -> None:
        self._backing = backing
        self._key = key
        self.url = f"https://imagoacct.blob.core.windows.net/imago/{key}"

    def upload_blob(
        self,
        data,
        *,
        length=None,
        overwrite=False,
        content_settings=None,
        metadata=None,
    ):
        if not overwrite and self._key in self._backing:
            from azure.core.exceptions import ResourceExistsError
            raise ResourceExistsError("already exists")
        raw = data if isinstance(data, (bytes, bytearray)) else data.read()
        etag = f'"etag-{len(raw)}-{self._key}"'
        self._backing[self._key] = {
            "data": bytes(raw),
            "content_type": getattr(content_settings, "content_type", "application/octet-stream"),
            "etag": etag,
            "metadata": dict(metadata or {}),
            "last_modified": datetime.now(timezone.utc),
        }
        return {"etag": etag}

    def get_blob_properties(self):
        entry = self._backing.get(self._key)
        if entry is None:
            from azure.core.exceptions import ResourceNotFoundError
            raise ResourceNotFoundError("not found")
        return SimpleNamespace(
            size=len(entry["data"]),
            etag=entry["etag"],
            last_modified=entry["last_modified"],
            content_settings=SimpleNamespace(content_type=entry["content_type"]),
            metadata=entry["metadata"],
        )

    def download_blob(self, offset=None, length=None):
        entry = self._backing.get(self._key)
        if entry is None:
            from azure.core.exceptions import ResourceNotFoundError
            raise ResourceNotFoundError("not found")
        data = entry["data"]
        start = offset or 0
        end = len(data) if length is None else start + length
        sliced = data[start:end]
        downloader = MagicMock()
        downloader.chunks.return_value = iter([sliced]) if sliced else iter([])
        downloader.readall.return_value = sliced
        return downloader

    def delete_blob(self):
        if self._key not in self._backing:
            from azure.core.exceptions import ResourceNotFoundError
            raise ResourceNotFoundError("not found")
        del self._backing[self._key]


def _make_fake_azure_store(monkeypatch, *, use_connection_string: bool = False) -> AzureBlobStore:
    backing: dict[str, dict] = {}
    container = MagicMock()
    container.container_name = "imago"
    container.get_blob_client.side_effect = lambda key: _FakeAzureBlobClient(backing, key)

    def _list_blobs(name_starts_with=""):
        out = []
        for k, entry in sorted(backing.items()):
            if k.startswith(name_starts_with):
                out.append(
                    SimpleNamespace(
                        name=k,
                        size=len(entry["data"]),
                        etag=entry["etag"],
                        last_modified=entry["last_modified"],
                        content_settings=SimpleNamespace(content_type=entry["content_type"]),
                    )
                )
        return iter(out)

    container.list_blobs.side_effect = _list_blobs

    service = MagicMock()
    service.account_name = "imagoacct"
    service.url = "https://imagoacct.blob.core.windows.net"
    service.get_container_client.return_value = container
    service.get_user_delegation_key.return_value = SimpleNamespace(signed_oid="oid-1")
    if use_connection_string:
        service.credential = SimpleNamespace(account_key="ZmFrZS1rZXk=")
    else:
        service.credential = SimpleNamespace()

    monkeypatch.setattr(
        "imago.storage.azure_blob.generate_blob_sas",
        lambda **kwargs: f"sig=fake&perm={kwargs.get('permission')}&cd={kwargs.get('content_disposition', '')}",
    )

    store = AzureBlobStore(
        container="imago",
        account_url="https://imagoacct.blob.core.windows.net",
        connection_string=(
            "DefaultEndpointsProtocol=https;AccountName=imagoacct;AccountKey=ZmFrZS1rZXk="
            if use_connection_string
            else None
        ),
        service_client=service,
    )
    return store


def test_azure_blob_store_contract_and_user_delegation_sas(monkeypatch):
    store = _make_fake_azure_store(monkeypatch, use_connection_string=False)
    _run_blob_store_contract(store)

    key = f"{layout.workspace_area('ws-1')}create/img002.png"
    store.put(key, b"png-bytes", "image/png")
    url = store.presign_get(key, ttl_seconds=600, download_name="sunset.png", inline=True)
    assert url is not None
    assert url.startswith("https://imagoacct.blob.core.windows.net/imago/")
    assert "sig=fake" in url
    assert "sunset.png" in url
    # Second call reuses the cached User Delegation Key.
    url2 = store.presign_get(key, ttl_seconds=600)
    assert url2 is not None
    assert store._service.get_user_delegation_key.call_count == 1


def test_azure_blob_store_account_key_sas(monkeypatch):
    store = _make_fake_azure_store(monkeypatch, use_connection_string=True)
    key = f"{layout.SYSTEM_AREA}idle/img003.webp"
    store.put(key, b"webp-bytes", "image/webp")
    url = store.presign_get(key, ttl_seconds=300, download_name="photo.webp", inline=False)
    assert url is not None
    assert "attachment" in url
    assert store._service.get_user_delegation_key.call_count == 0


def test_azure_watch_compares_listings(monkeypatch):
    store = _make_fake_azure_store(monkeypatch)
    key = f"{layout.workspace_area('ws-1')}create/a.png"

    def action() -> None:
        store.put(key, b"png", "image/png")
        store.put(layout.favorite_key(layout.workspace_area("ws-1"), "0" * 32), b"", "application/octet-stream")
        time.sleep(0.6)
        store.delete(key)

    seen = _collect_changes(store, "workspaces/ws-1/", action, poll_interval=0.2)
    assert BlobChange("added", key) in seen
    assert BlobChange("deleted", key) in seen
    assert all(".favorites" not in change.key for change in seen)
