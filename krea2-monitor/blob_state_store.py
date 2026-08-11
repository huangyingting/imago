"""Azure Blob-backed durable state for timer-triggered monitor executions."""
from __future__ import annotations

import json
from typing import Any

from azure.core import MatchConditions
from azure.core.exceptions import (
    AzureError,
    ResourceExistsError,
    ResourceModifiedError,
    ResourceNotFoundError,
)
from azure.core.credentials import TokenCredential
from azure.storage.blob import BlobClient, ContentSettings

from state_store import BaseStateStore, StateStoreError, validate_state_data


class BlobStateStore(BaseStateStore):
    """Persist monitor state in one blob with optimistic concurrency checks."""

    def __init__(
        self,
        account_url: str,
        container_name: str,
        blob_name: str,
        credential: TokenCredential,
    ):
        self._blob_client = BlobClient(
            account_url=account_url,
            container_name=container_name,
            blob_name=blob_name,
            credential=credential,
        )
        self._etag: str | None = None

        try:
            downloader = self._blob_client.download_blob()
            payload = downloader.readall()
            data = json.loads(payload.decode("utf-8"))
            self._etag = downloader.properties.etag
        except ResourceNotFoundError:
            data = {}
        except (AzureError, UnicodeError, json.JSONDecodeError) as exc:
            raise StateStoreError(
                f"Cannot load monitor state blob {container_name}/{blob_name}: {exc}"
            ) from exc

        super().__init__(
            validate_state_data(
                data, f"Monitor state blob {container_name}/{blob_name}"
            )
        )

    def _save(self) -> None:
        try:
            payload = json.dumps(
                self._data, indent=2, sort_keys=True
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise StateStoreError(f"Cannot serialize monitor state: {exc}") from exc

        try:
            if self._etag is None:
                self._blob_client.upload_blob(
                    payload,
                    overwrite=False,
                    content_settings=ContentSettings(
                        content_type="application/json"
                    ),
                )
            else:
                self._blob_client.upload_blob(
                    payload,
                    overwrite=True,
                    etag=self._etag,
                    match_condition=MatchConditions.IfNotModified,
                    content_settings=ContentSettings(
                        content_type="application/json"
                    ),
                )
            self._etag = self._blob_client.get_blob_properties().etag
        except (ResourceExistsError, ResourceModifiedError) as exc:
            raise StateStoreError(
                "Monitor state changed concurrently; stopping to avoid unsafe actions"
            ) from exc
        except AzureError as exc:
            raise StateStoreError(f"Cannot save monitor state blob: {exc}") from exc
