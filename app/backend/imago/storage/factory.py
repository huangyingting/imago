"""Configuration and factory for constructing a BlobStore provider."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .base import DEFAULT_PRESIGN_TTL_SECONDS, MAX_PRESIGN_TTL_SECONDS, BlobStore
from .disk import DiskBlobStore

STORAGE_PROVIDERS = ("disk", "azure-blob")


@dataclass(frozen=True)
class StorageConfig:
    """Operator-configured blob storage settings (``[storage]`` in ``imago.toml``)."""

    provider: str = "disk"
    disk_root: str | None = None
    azure_account_url: str | None = None
    azure_container: str | None = None
    azure_connection_string_env: str | None = None
    azure_connection_string_file: str | None = None
    presign_ttl_seconds: int = DEFAULT_PRESIGN_TTL_SECONDS

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> StorageConfig:
        if not raw:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError("[storage] must be a TOML table")
        if "azure-connection-string" in raw or "azure_connection_string" in raw:
            raise ValueError(
                "[storage] must not embed a plaintext Azure connection string; "
                "use Managed Identity (azure-account-url) or azure-connection-string-env / "
                "azure-connection-string-file"
            )
        allowed = {
            "provider",
            "disk-root",
            "azure-account-url",
            "azure-container",
            "azure-connection-string-env",
            "azure-connection-string-file",
            "presign-ttl-seconds",
        }
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"unknown [storage] setting: {sorted(unknown)[0]}")
        provider = str(raw.get("provider", "disk")).strip()
        if provider not in STORAGE_PROVIDERS:
            raise ValueError(
                f"storage.provider must be one of: {', '.join(STORAGE_PROVIDERS)}"
            )
        ttl = raw.get("presign-ttl-seconds", DEFAULT_PRESIGN_TTL_SECONDS)
        if isinstance(ttl, bool) or not isinstance(ttl, int) or not 1 <= ttl <= MAX_PRESIGN_TTL_SECONDS:
            raise ValueError(
                f"storage.presign-ttl-seconds must be an integer between 1 and {MAX_PRESIGN_TTL_SECONDS}"
            )
        return cls(
            provider=provider,
            disk_root=_optional_str(raw.get("disk-root"), "storage.disk-root"),
            azure_account_url=_optional_str(raw.get("azure-account-url"), "storage.azure-account-url"),
            azure_container=_optional_str(raw.get("azure-container"), "storage.azure-container"),
            azure_connection_string_env=_optional_str(
                raw.get("azure-connection-string-env"),
                "storage.azure-connection-string-env",
            ),
            azure_connection_string_file=_optional_str(
                raw.get("azure-connection-string-file"),
                "storage.azure-connection-string-file",
            ),
            presign_ttl_seconds=ttl,
        )

    def resolve_azure_connection_string(self) -> str | None:
        if self.azure_connection_string_env and self.azure_connection_string_file:
            raise ValueError(
                "configure at most one of storage.azure-connection-string-env or "
                "storage.azure-connection-string-file"
            )
        if self.azure_connection_string_env:
            value = os.environ.get(self.azure_connection_string_env, "").strip()
            if not value:
                raise ValueError(
                    f"environment variable {self.azure_connection_string_env} is not set"
                )
            return value
        if self.azure_connection_string_file:
            path = Path(self.azure_connection_string_file).expanduser()
            value = path.read_text(encoding="utf-8").strip()
            if not value:
                raise ValueError(f"secret file {path} is empty")
            return value
        return None


def _optional_str(value: object, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def build_blob_store(
    config: StorageConfig,
    *,
    default_disk_root: str | os.PathLike[str],
) -> BlobStore:
    """Instantiate the configured :class:`BlobStore` provider."""
    if config.provider == "disk":
        root = Path(config.disk_root) if config.disk_root else Path(default_disk_root)
        return DiskBlobStore(root)
    if config.provider == "azure-blob":
        from .azure_blob import AzureBlobStore

        if not config.azure_container:
            raise ValueError("storage.azure-container is required for azure-blob")
        conn_str = config.resolve_azure_connection_string()
        if not config.azure_account_url and not conn_str:
            raise ValueError(
                "azure-blob requires storage.azure-account-url (Managed Identity) "
                "or storage.azure-connection-string-env / azure-connection-string-file"
            )
        return AzureBlobStore(
            container=config.azure_container,
            account_url=config.azure_account_url,
            connection_string=conn_str,
        )
    raise ValueError(f"unsupported storage provider: {config.provider!r}")
