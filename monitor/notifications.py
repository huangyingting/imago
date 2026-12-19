"""Deduplicated email notifications for durable VM containment incidents."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable

from azure.communication.email import EmailClient
from azure.core.credentials import TokenCredential
from azure.core.exceptions import AzureError, ResourceExistsError, ResourceNotFoundError
from azure.storage.blob import BlobClient, ContentSettings

from service_config import vm_state_key
from durability import fsync_directory
from management import NotificationError

log = logging.getLogger("imagomonitor.notifications")


class FileNotificationMarker:
    def __init__(self, path: Path):
        self.path = path

    def upload_blob(self, data: bytes, *, overwrite: bool, content_settings: Any = None) -> None:
        temporary = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if not overwrite:
                fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "wb") as output:
                    output.write(data)
                    output.flush()
                    os.fsync(output.fileno())
            else:
                fd, temporary = tempfile.mkstemp(prefix=".notification-", dir=self.path.parent)
                with os.fdopen(fd, "wb") as output:
                    output.write(data)
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(temporary, self.path)
            fsync_directory(str(self.path.parent))
        except FileExistsError as exc:
            raise ResourceExistsError("Notification marker already exists") from exc
        except OSError as exc:
            raise NotificationError(f"Cannot write notification marker {self.path}: {exc}") from exc
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)

    def delete_blob(self) -> None:
        try:
            self.path.unlink()
            fsync_directory(str(self.path.parent))
        except FileNotFoundError as exc:
            raise ResourceNotFoundError("Notification marker is absent") from exc
        except OSError as exc:
            raise NotificationError(f"Cannot clear notification marker {self.path}: {exc}") from exc


class ContainmentNotifier:
    """Send at most one email while each VM containment condition is active."""

    def __init__(
        self,
        *,
        account_url: str | None = None,
        container_name: str | None = None,
        prefix: str = "notifications",
        credential: TokenCredential | None = None,
        email_endpoint: str,
        sender: str,
        recipients: Iterable[str],
        email_client: EmailClient | None = None,
        marker_directory: str | None = None,
    ) -> None:
        normalized_recipients = tuple(
            recipient.strip() for recipient in recipients if recipient.strip()
        )
        if not normalized_recipients:
            raise NotificationError("At least one notification recipient is required")
        self._account_url = account_url
        self._container_name = container_name
        self._prefix = prefix.strip("/") or "notifications"
        self._credential = credential
        self._marker_directory = Path(marker_directory) if marker_directory else None
        self._sender = sender.strip()
        self._recipients = normalized_recipients
        if not self._sender:
            raise NotificationError("A notification sender is required")
        if self._marker_directory is None and (not account_url or not container_name or credential is None):
            raise NotificationError("Blob notification markers require storage and a credential")
        self._email_client = email_client or EmailClient(
            email_endpoint.rstrip("/"), credential
        )

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    def _marker(self, vm_key: str, incident_type: str) -> BlobClient | FileNotificationMarker:
        digest = hashlib.sha256(
            f"{vm_key}\0{incident_type}".encode("utf-8")
        ).hexdigest()
        if self._marker_directory is not None:
            return FileNotificationMarker(self._marker_directory / f"{digest}.json")
        return BlobClient(
            account_url=self._account_url,
            container_name=self._container_name,
            blob_name=f"{self._prefix}/{digest}.json",
            credential=self._credential,
        )

    def _clear_marker(self, vm_key: str, incident_type: str) -> None:
        try:
            self._marker(vm_key, incident_type).delete_blob()
        except ResourceNotFoundError:
            return
        except AzureError as exc:
            raise NotificationError(
                f"Cannot clear {incident_type} notification marker: {exc}"
            ) from exc

    def _claim_and_send(
        self,
        vm: Dict[str, Any],
        incident_type: str,
        reason: str,
    ) -> None:
        vm_key = vm_state_key(vm)
        marker = self._marker(vm_key, incident_type)
        record = {
            "created_at": self._timestamp(),
            "incident_type": incident_type,
            "reason": reason,
            "recipient_count": len(self._recipients),
            "status": "claimed",
            "vm_name": vm["name"],
            "vm_resource_id": vm_key,
        }
        try:
            marker.upload_blob(
                json.dumps(record, sort_keys=True).encode("utf-8"),
                overwrite=False,
                content_settings=ContentSettings(content_type="application/json"),
            )
        except ResourceExistsError:
            return
        except AzureError as exc:
            raise NotificationError(
                f"Cannot claim {incident_type} notification marker: {exc}"
            ) from exc

        subject = f"[imago-monitor] {vm['name']} entered {incident_type}"
        body = "\n".join(
            (
                f"VM: {vm['name']}",
                f"Subscription: {vm['subscription_id']}",
                f"Resource group: {vm['resource_group']}",
                f"Azure VM: {vm['vm_name']}",
                f"Containment: {incident_type}",
                f"Reason: {reason}",
                "",
                "Automatic monitoring containment remains active until an operator repairs and explicitly unlocks or enables the VM.",
            )
        )
        try:
            result = self._send(subject, body)
            record.update(
                {
                    "completed_at": self._timestamp(),
                    "operation_id": result.get("id"),
                    "status": result.get("status", "Succeeded"),
                }
            )
            marker.upload_blob(
                json.dumps(record, sort_keys=True).encode("utf-8"),
                overwrite=True,
                content_settings=ContentSettings(content_type="application/json"),
            )
        except Exception as exc:
            # Keep the claim on an ambiguous provider failure. At-most-once alerting
            # is preferable to duplicate incident mail after a process crash.
            raise NotificationError(
                f"Email attempt for {vm['name']} {incident_type} failed: {exc}"
            ) from exc

    def _send(self, subject: str, body: str) -> Dict[str, Any]:
        operation_id = str(uuid.uuid4())
        self._email_client.begin_send(
            {
                "senderAddress": self._sender,
                "recipients": {
                    "to": [
                        {"address": recipient} for recipient in self._recipients
                    ]
                },
                "content": {"subject": subject, "plainText": body},
                "userEngagementTrackingDisabled": True,
            },
            operation_id=operation_id,
            polling=False,
            connection_timeout=10,
            read_timeout=20,
        )
        return {"id": operation_id, "status": "Accepted"}

    def send_test(self) -> Dict[str, Any]:
        """Send one operator-requested delivery test without incident markers."""
        try:
            return self._send(
                "[imago-monitor] Email notification test",
                "This is a one-time delivery test from imago-monitor.",
            )
        except Exception as exc:
            raise NotificationError(f"Test email failed: {exc}") from exc

    def reconcile(self, config: Dict[str, Any], state: Any) -> None:
        """Send new containment alerts and re-arm markers after recovery."""
        for vm in config["vms"]:
            vm_key = vm_state_key(vm)
            state.bind_vm_key(vm["name"], vm_key)
            vm_state = state.get_vm_state(vm["name"])
            incidents = {
                "recovery_lockout": (
                    bool(vm_state.get("recovery_lockout")),
                    vm_state.get("recovery_lockout_reason")
                    or "Recovery lockout activated",
                ),
                "permanent_disable": (
                    bool(vm_state.get("permanently_disabled")),
                    vm_state.get("disabled_reason")
                    or "VM permanently disabled by useful-work policy",
                ),
            }
            for incident_type, (active, reason) in incidents.items():
                if active:
                    self._claim_and_send(vm, incident_type, reason)
                else:
                    self._clear_marker(vm_key, incident_type)


def build_local_notifier(config: Dict[str, Any]) -> ContainmentNotifier | None:
    settings = config.get("global", {}).get("notifications")
    if settings is None:
        return None
    from azure_client import build_credential

    credential_name = settings.get("credential")
    if credential_name:
        credential = build_credential(credential_name, config.get("credentials", {})[credential_name])
    else:
        credential = build_credential("local-notifications", {"auth_type": "managed_identity"})
    state_path = config.get("global", {}).get("state_file", "/var/lib/imago-monitor/state.json")
    return ContainmentNotifier(
        marker_directory=settings.get("marker_dir") or str(Path(state_path).parent / "notifications"),
        credential=credential, email_endpoint=settings["email_endpoint"],
        sender=settings["sender"], recipients=settings["recipients"],
    )
