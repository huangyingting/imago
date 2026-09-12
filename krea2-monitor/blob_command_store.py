"""Azure Blob-backed guest command records."""
from __future__ import annotations

import copy
import json
from typing import Any, Dict, Iterable

from azure.core import MatchConditions
from azure.core.credentials import TokenCredential
from azure.core.exceptions import (
    AzureError,
    ResourceExistsError,
    ResourceModifiedError,
    ResourceNotFoundError,
)
from azure.storage.blob import BlobServiceClient, ContentSettings

from command_store import (
    COMMAND_STATUSES,
    CommandNotFoundError,
    CommandStoreConflictError,
    CommandStoreError,
    CommandValidationError,
    TERMINAL_COMMAND_STATUSES,
    _same_idempotent_command,
    _updated_record,
    _valid_command_id,
    new_command_record,
    parse_timestamp,
    validate_command_record,
)


class BlobCommandStore:
    """Persist each command independently to avoid unrelated VM contention."""

    def __init__(
        self,
        account_url: str,
        container_name: str,
        prefix: str,
        credential: TokenCredential,
    ):
        self._container = BlobServiceClient(
            account_url=account_url,
            credential=credential,
        ).get_container_client(container_name)
        normalized = prefix.strip("/")
        self._prefix = f"{normalized}/" if normalized else ""

    def _blob_name(self, command_id: str) -> str:
        return f"{self._prefix}{_valid_command_id(command_id)}.json"

    def _read(self, command_id: str) -> tuple[Dict[str, Any], str]:
        blob = self._container.get_blob_client(self._blob_name(command_id))
        try:
            downloader = blob.download_blob()
            payload = json.loads(downloader.readall().decode("utf-8"))
        except ResourceNotFoundError as exc:
            raise CommandNotFoundError(f"Unknown command {command_id!r}") from exc
        except (AzureError, UnicodeError, json.JSONDecodeError) as exc:
            raise CommandStoreError(f"Cannot read command {command_id}: {exc}") from exc
        return (
            validate_command_record(payload, f"Command blob {blob.blob_name!r}"),
            downloader.properties.etag,
        )

    def _create(self, record: Dict[str, Any]) -> None:
        blob = self._container.get_blob_client(self._blob_name(record["id"]))
        try:
            blob.upload_blob(
                json.dumps(record, indent=2, sort_keys=True).encode("utf-8"),
                overwrite=False,
                content_settings=ContentSettings(content_type="application/json"),
            )
        except ResourceExistsError as exc:
            raise CommandStoreConflictError(
                f"Command {record['id']} already exists"
            ) from exc
        except AzureError as exc:
            raise CommandStoreError(f"Cannot create command blob: {exc}") from exc

    def _replace(self, record: Dict[str, Any], etag: str) -> None:
        blob = self._container.get_blob_client(self._blob_name(record["id"]))
        try:
            blob.upload_blob(
                json.dumps(record, indent=2, sort_keys=True).encode("utf-8"),
                overwrite=True,
                etag=etag,
                match_condition=MatchConditions.IfNotModified,
                content_settings=ContentSettings(content_type="application/json"),
            )
        except ResourceModifiedError as exc:
            raise CommandStoreConflictError(
                f"Command {record['id']} changed concurrently"
            ) from exc
        except AzureError as exc:
            raise CommandStoreError(f"Cannot update command blob: {exc}") from exc

    def submit(
        self,
        vm_name: str,
        action: str,
        *,
        vm_resource_id: str,
        service_name: str | None = None,
        reason: str,
        requested_at: str,
        requested_by: str,
        expires_at: str,
        idempotency_key: str | None = None,
    ) -> Dict[str, Any]:
        record = new_command_record(
            vm_name,
            action,
            vm_resource_id=vm_resource_id,
            service_name=service_name,
            reason=reason,
            requested_at=requested_at,
            requested_by=requested_by,
            expires_at=expires_at,
            idempotency_key=idempotency_key,
        )
        try:
            self._create(record)
        except CommandStoreConflictError:
            if idempotency_key is None:
                raise
            existing, _ = self._read(record["id"])
            if not _same_idempotent_command(existing, record):
                raise CommandStoreConflictError(
                    "Idempotency key was already used for a different command"
                )
            return copy.deepcopy(existing)
        return copy.deepcopy(record)

    def get(self, command_id: str) -> Dict[str, Any]:
        record, _ = self._read(command_id)
        return copy.deepcopy(record)

    def list(
        self,
        *,
        vm_name: str | None = None,
        statuses: Iterable[str] | None = None,
        limit: int | None = 100,
    ) -> list[Dict[str, Any]]:
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0
        ):
            raise CommandValidationError("limit must be a positive integer")
        status_filter = set(statuses) if statuses is not None else None
        if status_filter is not None and not status_filter <= COMMAND_STATUSES:
            raise CommandValidationError("statuses contains an invalid command status")

        records = []
        try:
            blobs = self._container.list_blobs(name_starts_with=self._prefix)
            for item in blobs:
                if not item.name.endswith(".json"):
                    continue
                command_id = item.name.rsplit("/", 1)[-1][:-5]
                record, _ = self._read(command_id)
                if vm_name is not None and record["vm_name"] != vm_name:
                    continue
                if status_filter is not None and record["status"] not in status_filter:
                    continue
                records.append(record)
        except CommandStoreError:
            raise
        except AzureError as exc:
            raise CommandStoreError(f"Cannot list command blobs: {exc}") from exc
        records.sort(key=lambda item: (item["requested_at"], item["id"]), reverse=True)
        selected = records if limit is None else records[:limit]
        return copy.deepcopy(selected)

    def mark_dispatching(
        self, command_id: str, dispatched_at: str
    ) -> Dict[str, Any]:
        record, etag = self._read(command_id)
        updated = _updated_record(
            record,
            expected_status="pending",
            status="dispatching",
            dispatched_at=dispatched_at,
        )
        self._replace(updated, etag)
        return copy.deepcopy(updated)

    def complete(
        self,
        command_id: str,
        *,
        status: str,
        completed_at: str,
        exit_code: int | None = None,
        stdout: str = "",
        stderr: str = "",
        stdout_truncated: bool = False,
        stderr_truncated: bool = False,
        error: str | None = None,
    ) -> Dict[str, Any]:
        if status not in {"succeeded", "failed", "indeterminate", "expired"}:
            raise CommandValidationError("invalid command completion status")
        record, etag = self._read(command_id)
        expected = "pending" if status == "expired" else "dispatching"
        updated = _updated_record(
            record,
            expected_status=expected,
            status=status,
            completed_at=completed_at,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            stdout_truncated=stdout_truncated,
            stderr_truncated=stderr_truncated,
            error=error,
        )
        self._replace(updated, etag)
        return copy.deepcopy(updated)

    def cancel(self, command_id: str, completed_at: str) -> Dict[str, Any]:
        record, etag = self._read(command_id)
        updated = _updated_record(
            record,
            expected_status="pending",
            status="cancelled",
            completed_at=completed_at,
        )
        self._replace(updated, etag)
        return copy.deepcopy(updated)

    def prune(self, completed_before: str) -> int:
        cutoff = parse_timestamp(completed_before)
        removed = 0
        try:
            blobs = list(self._container.list_blobs(name_starts_with=self._prefix))
            for item in blobs:
                if not item.name.endswith(".json"):
                    continue
                command_id = item.name.rsplit("/", 1)[-1][:-5]
                record, etag = self._read(command_id)
                completed_at = record.get("completed_at")
                if (
                    record["status"] in TERMINAL_COMMAND_STATUSES
                    and completed_at is not None
                    and parse_timestamp(completed_at) < cutoff
                ):
                    self._container.get_blob_client(item.name).delete_blob(
                        etag=etag,
                        match_condition=MatchConditions.IfNotModified,
                    )
                    removed += 1
        except ResourceModifiedError as exc:
            raise CommandStoreConflictError(
                "A command changed while completed records were pruned"
            ) from exc
        except CommandStoreError:
            raise
        except AzureError as exc:
            raise CommandStoreError(f"Cannot prune command blobs: {exc}") from exc
        return removed
