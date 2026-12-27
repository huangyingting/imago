"""Azure Blob Storage provider with Managed Identity and SAS presigning.

Authenticates via Microsoft Entra Managed Identity (``DefaultAzureCredential``)
when ``account_url`` is configured, falling back to an explicit connection
string only when the operator provides one (e.g. local Azurite testing).
Authorized reads are served via short-lived SAS URLs: User Delegation SAS when
using Managed Identity, or Account SAS when using a connection string.
"""

from __future__ import annotations

import io
import threading
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Any, BinaryIO
from urllib.parse import quote

from azure.core.exceptions import ResourceExistsError, ResourceNotFoundError
from azure.storage.blob import (
    BlobSasPermissions,
    BlobServiceClient,
    ContentSettings,
    generate_blob_sas,
)

from .base import (
    DEFAULT_PRESIGN_TTL_SECONDS,
    DEFAULT_WATCH_POLL_SECONDS,
    MAX_PRESIGN_TTL_SECONDS,
    BlobAlreadyExistsError,
    BlobChange,
    BlobInfo,
    BlobNotFoundError,
    BlobStream,
    as_binary_stream,
    hidden_below,
    normalize_byte_range,
    validate_blob_key,
    validate_prefix,
)

#: Refresh user delegation keys this many seconds before expiry.
_DELEGATION_KEY_LIFETIME = timedelta(hours=1)
_DELEGATION_KEY_REFRESH_MARGIN = timedelta(minutes=10)


class _ChunkedIteratorReader:
    """File-like adapter over an Azure ``StorageStreamDownloader.chunks()`` iterator."""

    def __init__(self, chunks: Iterator[bytes]) -> None:
        self._chunks = iter(chunks)
        self._buffer = bytearray()
        self._closed = False

    def read(self, size: int = -1) -> bytes:
        if self._closed:
            return b""
        if size is None or size < 0:
            parts = [bytes(self._buffer)] if self._buffer else []
            self._buffer.clear()
            parts.extend(self._chunks)
            return b"".join(parts)
        while len(self._buffer) < size:
            try:
                self._buffer.extend(next(self._chunks))
            except StopIteration:
                break
        out = bytes(self._buffer[:size])
        del self._buffer[:size]
        return out

    def close(self) -> None:
        self._closed = True
        self._buffer.clear()


def _parse_connection_string_account(connection_string: str) -> tuple[str | None, str | None]:
    parts: dict[str, str] = {}
    for segment in connection_string.split(";"):
        if "=" in segment:
            k, _, v = segment.partition("=")
            parts[k.strip()] = v.strip()
    return parts.get("AccountName"), parts.get("AccountKey")


def _content_disposition(download_name: str | None, *, inline: bool) -> str | None:
    if not download_name:
        return None
    kind = "inline" if inline else "attachment"
    safe_ascii = "".join(ch if 32 <= ord(ch) < 127 and ch not in {'"', "\\", ";"} else "_" for ch in download_name)
    encoded = quote(download_name, safe="")
    return f'{kind}; filename="{safe_ascii}"; filename*=UTF-8\'\'{encoded}'


def _normalize_dt(value: datetime | None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _blob_info_from_props(key: str, props: Any) -> BlobInfo:
    settings = getattr(props, "content_settings", None)
    content_type = (
        getattr(settings, "content_type", None)
        if settings is not None
        else None
    ) or "application/octet-stream"
    etag = str(getattr(props, "etag", "") or "")
    size = int(getattr(props, "size", 0) or 0)
    last_modified = _normalize_dt(getattr(props, "last_modified", None))
    return BlobInfo(
        key=key,
        size=size,
        content_type=content_type,
        etag=etag,
        last_modified=last_modified,
    )


class AzureBlobStore:
    """Azure Blob Storage implementation of :class:`BlobStore`."""

    def __init__(
        self,
        *,
        container: str,
        account_url: str | None = None,
        connection_string: str | None = None,
        credential: Any | None = None,
        service_client: BlobServiceClient | None = None,
        create_container: bool = False,
    ) -> None:
        if not container or not isinstance(container, str):
            raise ValueError("azure-blob requires a non-empty container name")
        self.container = container.strip()
        self._account_key: str | None = None
        self._delegation_lock = threading.Lock()
        self._delegation_key: tuple[Any, datetime] | None = None

        if service_client is not None:
            self._service = service_client
            self._account_name = service_client.account_name
            if connection_string:
                parsed_name, parsed_key = _parse_connection_string_account(connection_string)
                self._account_name = self._account_name or parsed_name
                self._account_key = parsed_key
        elif connection_string:
            self._service = BlobServiceClient.from_connection_string(connection_string)
            parsed_name, parsed_key = _parse_connection_string_account(connection_string)
            self._account_name = self._service.account_name or parsed_name
            self._account_key = parsed_key
        elif account_url:
            if credential is None:
                from azure.identity import DefaultAzureCredential

                credential = DefaultAzureCredential()
            self._service = BlobServiceClient(account_url=account_url, credential=credential)
            self._account_name = self._service.account_name
        else:
            raise ValueError(
                "azure-blob requires either account_url (Managed Identity) or connection_string"
            )

        self._container = self._service.get_container_client(self.container)
        if create_container:
            try:
                self._container.create_container()
            except ResourceExistsError:
                pass

    @property
    def provider_name(self) -> str:
        return "azure-blob"

    def put(
        self,
        key: str,
        data: BinaryIO | bytes | bytearray | memoryview,
        content_type: str,
    ) -> BlobInfo:
        validated = validate_blob_key(key)
        blob = self._container.get_blob_client(validated)
        stream, should_close = as_binary_stream(data)
        try:
            payload = stream.read()
            result = blob.upload_blob(
                io.BytesIO(payload),
                length=len(payload),
                overwrite=False,
                content_settings=ContentSettings(
                    content_type=content_type or "application/octet-stream"
                ),
            )
        except ResourceExistsError as exc:
            raise BlobAlreadyExistsError(f"blob already exists: {validated}") from exc
        finally:
            if should_close:
                stream.close()

        etag = ""
        last_modified = datetime.now(timezone.utc)
        if isinstance(result, dict):
            etag = str(result.get("etag") or "")
            if isinstance(result.get("last_modified"), datetime):
                last_modified = _normalize_dt(result["last_modified"])
        return BlobInfo(
            key=validated,
            size=len(payload),
            content_type=content_type or "application/octet-stream",
            etag=etag,
            last_modified=last_modified,
        )

    def open(
        self,
        key: str,
        byte_range: tuple[int, int] | None = None,
    ) -> BlobStream:
        validated = validate_blob_key(key)
        blob = self._container.get_blob_client(validated)
        try:
            props = blob.get_blob_properties()
        except ResourceNotFoundError as exc:
            raise BlobNotFoundError(f"blob not found: {validated}") from exc
        info = _blob_info_from_props(validated, props)
        resolved = normalize_byte_range(byte_range, info.size)
        try:
            if resolved is None:
                downloader = blob.download_blob()
                return BlobStream(_ChunkedIteratorReader(downloader.chunks()), info)  # type: ignore[arg-type]
            start, end = resolved
            downloader = blob.download_blob(offset=start, length=end - start + 1)
            return BlobStream(
                _ChunkedIteratorReader(downloader.chunks()),  # type: ignore[arg-type]
                info,
                start=start,
                end=end,
            )
        except ResourceNotFoundError as exc:
            raise BlobNotFoundError(f"blob not found: {validated}") from exc

    def head(self, key: str) -> BlobInfo | None:
        validated = validate_blob_key(key)
        blob = self._container.get_blob_client(validated)
        try:
            props = blob.get_blob_properties()
        except ResourceNotFoundError:
            return None
        return _blob_info_from_props(validated, props)

    def delete(self, key: str) -> bool:
        validated = validate_blob_key(key)
        blob = self._container.get_blob_client(validated)
        try:
            blob.delete_blob()
        except ResourceNotFoundError:
            return False
        return True

    def rename(self, source: str, target: str) -> BlobInfo:
        """Copy through the client, then delete the source. Images are a few
        megabytes, and this needs no source authorization beyond our own."""
        validated_source = validate_blob_key(source)
        validated = validate_blob_key(target)
        if self.head(validated_source) is None:
            raise BlobNotFoundError(f"blob not found: {validated_source}")
        if self.head(validated) is not None:
            raise BlobAlreadyExistsError(f"blob already exists: {validated}")
        with self.open(validated_source) as stream:
            payload = stream.read_all()
            content_type = stream.info.content_type
        info = self.put(validated, payload, content_type)
        self.delete(validated_source)
        return info

    def list(self, prefix: str = "") -> Iterator[BlobInfo]:
        validated_prefix = validate_prefix(prefix)
        for item in self._container.list_blobs(
            name_starts_with=validated_prefix or None
        ):
            name = getattr(item, "name", "")
            if not name or hidden_below(name, validated_prefix):
                continue
            yield _blob_info_from_props(name, item)

    def watch(
        self,
        prefix: str = "",
        *,
        stop: threading.Event,
        poll_interval: float = DEFAULT_WATCH_POLL_SECONDS,
    ) -> Iterator[list[BlobChange]]:
        """Changes found by comparing listings every ``poll_interval`` seconds.

        The storage account's change feed can replace this later without
        changing callers.
        """
        known = {info.key: info.etag for info in self.list(prefix)}
        while not stop.wait(poll_interval):
            current = {info.key: info.etag for info in self.list(prefix)}
            batch = [
                BlobChange("added" if key not in known else "modified", key)
                for key, etag in current.items()
                if known.get(key) != etag
            ]
            batch += [BlobChange("deleted", key) for key in known.keys() - current.keys()]
            known = current
            if batch:
                yield batch

    def _get_user_delegation_key(self) -> Any:
        now = datetime.now(timezone.utc)
        with self._delegation_lock:
            if (
                self._delegation_key is not None
                and self._delegation_key[1] - _DELEGATION_KEY_REFRESH_MARGIN > now
            ):
                return self._delegation_key[0]
            expiry = now + _DELEGATION_KEY_LIFETIME
            key = self._service.get_user_delegation_key(
                key_start_time=now - timedelta(minutes=5),
                key_expiry_time=expiry,
            )
            self._delegation_key = (key, expiry)
            return key

    def _sign_sas(
        self,
        key: str,
        *,
        permission: BlobSasPermissions,
        ttl_seconds: int,
        content_disposition: str | None = None,
        content_type: str | None = None,
    ) -> str:
        validated = validate_blob_key(key)
        ttl = max(1, min(int(ttl_seconds), MAX_PRESIGN_TTL_SECONDS))
        now = datetime.now(timezone.utc)
        expiry = now + timedelta(seconds=ttl)
        account_name = self._account_name
        if not account_name:
            raise ValueError("Azure storage account name is unavailable for SAS signing")
        kwargs: dict[str, Any] = {
            "account_name": account_name,
            "container_name": self.container,
            "blob_name": validated,
            "permission": permission,
            "start": now - timedelta(minutes=1),
            "expiry": expiry,
        }
        if content_disposition:
            kwargs["content_disposition"] = content_disposition
        if content_type:
            kwargs["content_type"] = content_type
        if self._account_key:
            kwargs["account_key"] = self._account_key
        else:
            kwargs["user_delegation_key"] = self._get_user_delegation_key()
        sas = generate_blob_sas(**kwargs)
        blob_url = self._container.get_blob_client(validated).url
        return f"{blob_url}?{sas}"

    def presign_get(
        self,
        key: str,
        *,
        ttl_seconds: int = DEFAULT_PRESIGN_TTL_SECONDS,
        download_name: str | None = None,
        inline: bool = True,
    ) -> str | None:
        return self._sign_sas(
            key,
            permission=BlobSasPermissions(read=True),
            ttl_seconds=ttl_seconds,
            content_disposition=_content_disposition(download_name, inline=inline),
        )

    def presign_put(
        self,
        key: str,
        *,
        ttl_seconds: int = DEFAULT_PRESIGN_TTL_SECONDS,
        content_type: str | None = None,
    ) -> str | None:
        return self._sign_sas(
            key,
            permission=BlobSasPermissions(create=True, write=True),
            ttl_seconds=ttl_seconds,
            content_type=content_type,
        )
