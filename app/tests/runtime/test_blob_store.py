"""Provider contract tests for BlobStore (DiskBlobStore and AzureBlobStore)."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from imago.storage.azure_blob import AzureBlobStore
from imago.storage.base import (
    BlobAlreadyExistsError,
    BlobNotFoundError,
    BlobStore,
    image_blob_key,
    thumbnail_blob_key,
    validate_blob_key,
)
from imago.storage.disk import DiskBlobStore
from imago.storage.factory import StorageConfig, build_blob_store


def _run_blob_store_contract(store: BlobStore) -> None:
    key = image_blob_key("ws-1", "img001", "png", revision="rev1")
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

    # Prefix listing.
    other = thumbnail_blob_key("ws-1", "img001", 512, revision="rev1")
    store.put(other, b"webp-bytes", "image/webp")
    listed = {m.key for m in store.list("workspaces/ws-1/")}
    assert {key, other}.issubset(listed)

    # Delete is idempotent.
    assert store.delete(key) is True
    assert store.delete(key) is False
    assert store.head(key) is None
    with pytest.raises(BlobNotFoundError):
        store.open(key)


def test_disk_blob_store_contract(tmp_path):
    store = DiskBlobStore(tmp_path / "blobs")
    _run_blob_store_contract(store)
    assert store.presign_get("workspaces/ws-1/images/a.png") is None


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

    key = image_blob_key("ws-1", "img002", "png", revision="r1")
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
    key = image_blob_key("ws-1", "img003", "webp", revision="r1")
    store.put(key, b"webp-bytes", "image/webp")
    url = store.presign_get(key, ttl_seconds=300, download_name="photo.webp", inline=False)
    assert url is not None
    assert "attachment" in url
    assert store._service.get_user_delegation_key.call_count == 0
