"""ETag-protected operator controls for the Azure Function monitor."""
from __future__ import annotations

import copy
import json
import threading
from typing import Any, Dict

from azure.core import MatchConditions
from azure.core.exceptions import (
    AzureError,
    ResourceExistsError,
    ResourceModifiedError,
    ResourceNotFoundError,
)
from azure.core.credentials import TokenCredential
from azure.storage.blob import BlobClient, ContentSettings
from service_config import canonical_service_name


CONTROL_SCHEMA_VERSION = 1
CONTROL_MODES = frozenset({"managed", "observe", "suspended"})
_ALLOWED_DESIRED_POWER = frozenset({"deallocated"})


class ControlStoreError(RuntimeError):
    """Raised when durable operator control cannot be loaded or saved."""


class ControlValidationError(ControlStoreError):
    """Raised when an operator control or control document is invalid."""


class ControlStoreConflictError(ControlStoreError):
    """Raised when another request changed control before this write."""


def default_vm_control() -> Dict[str, Any]:
    """Return the implicit control for a VM without an explicit override."""
    return {
        "mode": "managed",
        "desired_power": None,
        "reason": None,
        "generation": 0,
        "requested_at": None,
        "requested_by": None,
    }


def _check_generation(existing: Any, expected: int | None) -> None:
    if expected is None:
        return
    if isinstance(expected, bool) or not isinstance(expected, int) or expected < 0:
        raise ControlValidationError("expected_generation must be a non-negative integer")
    current = (existing or {}).get("generation", 0)
    if current != expected:
        raise ControlStoreConflictError(
            f"Monitor control generation changed (expected {expected}, current {current})"
        )


def _validate_optional_text(
    value: Any,
    field: str,
    *,
    maximum_length: int,
) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ControlValidationError(
            f"{field} must be a non-empty string or null"
        )
    normalized = value.strip()
    if len(normalized) > maximum_length:
        raise ControlValidationError(
            f"{field} must be at most {maximum_length} characters"
        )
    return normalized


def validate_vm_control(control: Any, context: str) -> Dict[str, Any]:
    """Validate and normalize one persisted VM control record."""
    if not isinstance(control, dict):
        raise ControlValidationError(f"{context} must be a JSON object")

    mode = control.get("mode")
    if mode not in CONTROL_MODES:
        raise ControlValidationError(
            f"{context}.mode must be one of {', '.join(sorted(CONTROL_MODES))}"
        )

    desired_power = control.get("desired_power")
    if desired_power is not None and desired_power not in _ALLOWED_DESIRED_POWER:
        raise ControlValidationError(
            f"{context}.desired_power must be deallocated or null"
        )
    if desired_power is not None and mode != "suspended":
        raise ControlValidationError(
            f"{context}.desired_power is allowed only when mode is suspended"
        )

    reason = _validate_optional_text(
        control.get("reason"),
        f"{context}.reason",
        maximum_length=500,
    )
    if mode == "suspended" and reason is None:
        raise ControlValidationError(
            f"{context}.reason is required for suspended mode"
        )

    generation = control.get("generation")
    if (
        isinstance(generation, bool)
        or not isinstance(generation, int)
        or generation <= 0
    ):
        raise ControlValidationError(
            f"{context}.generation must be a positive integer"
        )

    requested_at = _validate_optional_text(
        control.get("requested_at"),
        f"{context}.requested_at",
        maximum_length=64,
    )
    requested_by = _validate_optional_text(
        control.get("requested_by"),
        f"{context}.requested_by",
        maximum_length=200,
    )
    if requested_at is None or requested_by is None:
        raise ControlValidationError(
            f"{context}.requested_at and requested_by are required"
        )

    normalized = {
        "mode": mode,
        "desired_power": desired_power,
        "reason": reason,
        "generation": generation,
        "requested_at": requested_at,
        "requested_by": requested_by,
    }
    if "service_overrides" in control:
        overrides = control["service_overrides"]
        if not isinstance(overrides, dict) or len(overrides) > 100:
            raise ControlValidationError(
                f"{context}.service_overrides must be an object with at most 100 entries"
            )
        normalized_overrides = {}
        for service, enabled in overrides.items():
            try:
                canonical = canonical_service_name(service)
            except ValueError as exc:
                raise ControlValidationError(f"{context}: {exc}") from exc
            if canonical != service or not isinstance(enabled, bool):
                raise ControlValidationError(
                    f"{context}.service_overrides must map canonical service names "
                    "to booleans"
                )
            normalized_overrides[canonical] = enabled
        normalized["service_overrides"] = normalized_overrides
    if "service_set_managed" in control:
        if not isinstance(control["service_set_managed"], bool):
            raise ControlValidationError(f"{context}.service_set_managed must be boolean")
        normalized["service_set_managed"] = control["service_set_managed"]
    return normalized


def validate_control_data(data: Any, source: str) -> Dict[str, Any]:
    """Validate a complete control document."""
    if not isinstance(data, dict):
        raise ControlValidationError(f"{source} must contain a JSON object")
    if data.get("schema_version") != CONTROL_SCHEMA_VERSION:
        raise ControlValidationError(
            f"{source}.schema_version must be {CONTROL_SCHEMA_VERSION}"
        )
    vms = data.get("vms")
    if not isinstance(vms, dict):
        raise ControlValidationError(f"{source}.vms must be a JSON object")

    normalized_vms: Dict[str, Dict[str, Any]] = {}
    for vm_name, control in vms.items():
        if not isinstance(vm_name, str) or not vm_name.strip():
            raise ControlValidationError(
                f"{source} contains an invalid VM name"
            )
        normalized_vms[vm_name] = validate_vm_control(
            control,
            f"{source}.vms[{vm_name!r}]",
        )
    return {
        "schema_version": CONTROL_SCHEMA_VERSION,
        "vms": normalized_vms,
    }


class BlobControlStore:
    """Persist operator controls separately from monitor runtime state."""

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
        self._lock = threading.Lock()

        source = f"Monitor control blob {container_name}/{blob_name}"
        try:
            downloader = self._blob_client.download_blob()
            payload = downloader.readall()
            data = json.loads(payload.decode("utf-8"))
            self._etag = downloader.properties.etag
        except ResourceNotFoundError:
            data = {
                "schema_version": CONTROL_SCHEMA_VERSION,
                "vms": {},
            }
        except (AzureError, UnicodeError, json.JSONDecodeError) as exc:
            raise ControlStoreError(f"Cannot load {source}: {exc}") from exc

        self._data = validate_control_data(data, source)

    @property
    def etag(self) -> str | None:
        """Return the ETag loaded or assigned by the latest successful write."""
        return self._etag

    def all(self) -> Dict[str, Dict[str, Any]]:
        """Return explicit controls keyed by configured monitor VM name."""
        with self._lock:
            return copy.deepcopy(self._data["vms"])

    def get_vm_control(self, vm_name: str) -> Dict[str, Any]:
        """Return an explicit control or the implicit managed default."""
        with self._lock:
            control = self._data["vms"].get(vm_name)
            if control is None:
                return default_vm_control()
            return copy.deepcopy(control)

    def bind_vm_key(self, legacy_key: str, stable_key: str) -> None:
        """Atomically migrate a display-name control to a stable VM key."""
        if legacy_key == stable_key:
            return
        with self._lock:
            controls = self._data["vms"]
            legacy = controls.get(legacy_key)
            stable = controls.get(stable_key)
            if legacy is None:
                return
            if stable is not None and stable != legacy:
                raise ControlStoreError(
                    f"Conflicting monitor controls exist for legacy key "
                    f"{legacy_key!r} and stable key {stable_key!r}"
                )
            previous = copy.deepcopy(self._data)
            if stable is None:
                controls[stable_key] = legacy
            del controls[legacy_key]
            try:
                self._save()
            except Exception:
                self._data = previous
                raise

    def set_vm_control(
        self,
        vm_name: str,
        *,
        mode: str,
        desired_power: str | None,
        reason: str | None,
        requested_at: str,
        requested_by: str,
        expected_generation: int | None = None,
    ) -> Dict[str, Any]:
        """Conditionally persist an idempotent control update."""
        if not isinstance(vm_name, str) or not vm_name.strip():
            raise ControlValidationError("vm_name must be a non-empty string")

        with self._lock:
            existing = self._data["vms"].get(vm_name)
            if expected_generation is not None and (
                isinstance(expected_generation, bool) or
                not isinstance(expected_generation, int) or expected_generation < 0
            ):
                raise ControlValidationError("expected_generation must be a non-negative integer")
            candidate = {
                "mode": mode,
                "desired_power": desired_power,
                "reason": reason,
                "generation": int(existing.get("generation", 0)) + 1
                if existing
                else 1,
                "requested_at": requested_at,
                "requested_by": requested_by,
            }
            for field in ("service_overrides", "service_set_managed"):
                if existing and field in existing:
                    candidate[field] = copy.deepcopy(existing[field])
            candidate = validate_vm_control(
                candidate,
                f"control for VM {vm_name!r}",
            )

            if existing and all(
                existing.get(field) == candidate.get(field)
                for field in ("mode", "desired_power", "reason")
            ):
                return copy.deepcopy(existing)

            _check_generation(existing, expected_generation)
            previous = copy.deepcopy(self._data)
            self._data["vms"][vm_name] = candidate
            try:
                self._save()
            except Exception:
                self._data = previous
                raise
            return copy.deepcopy(candidate)

    def set_service_monitoring(
        self,
        vm_name: str,
        *,
        service_name: str,
        enabled: bool,
        requested_at: str,
        requested_by: str,
    ) -> Dict[str, Any]:
        """Set one durable service override without changing VM power policy."""
        if not isinstance(vm_name, str) or not vm_name.strip():
            raise ControlValidationError("vm_name must be a non-empty string")
        try:
            service_name = canonical_service_name(service_name)
        except ValueError as exc:
            raise ControlValidationError(str(exc)) from exc
        if not isinstance(enabled, bool):
            raise ControlValidationError("enabled must be a boolean")

        with self._lock:
            existing = self._data["vms"].get(vm_name)
            overrides = copy.deepcopy((existing or {}).get("service_overrides", {}))
            if existing and overrides.get(service_name) is enabled:
                return copy.deepcopy(existing)
            overrides[service_name] = enabled
            candidate = {
                **(existing or default_vm_control()),
                "generation": (existing or {}).get("generation", 0) + 1,
                "requested_at": requested_at,
                "requested_by": requested_by,
                "service_overrides": overrides,
            }
            candidate = validate_vm_control(
                candidate, f"control for VM {vm_name!r}"
            )
            previous = copy.deepcopy(self._data)
            self._data["vms"][vm_name] = candidate
            try:
                self._save()
            except Exception:
                self._data = previous
                raise
            return copy.deepcopy(candidate)

    def set_monitored_services(
        self,
        vm_name: str,
        *,
        configured_services: list[str],
        services: list[str],
        requested_at: str,
        requested_by: str,
    ) -> Dict[str, Any]:
        """Atomically replace the effective service set, preserving VM policy."""
        if not isinstance(vm_name, str) or not vm_name.strip():
            raise ControlValidationError("vm_name must be a non-empty string")
        if not isinstance(services, list) or len(services) > 100:
            raise ControlValidationError("services must be a list of at most 100 names")
        try:
            desired = [canonical_service_name(name) for name in services]
            baseline = {canonical_service_name(name) for name in configured_services}
        except ValueError as exc:
            raise ControlValidationError(str(exc)) from exc
        if len(set(desired)) != len(desired):
            raise ControlValidationError("services must not contain duplicate units")

        with self._lock:
            existing = self._data["vms"].get(vm_name)
            old_overrides = (existing or {}).get("service_overrides", {})
            names = baseline | set(old_overrides) | set(desired)
            overrides = {name: name in desired for name in sorted(names)}
            if existing and old_overrides == overrides and existing.get("service_set_managed"):
                return copy.deepcopy(existing)
            candidate = {
                **(existing or default_vm_control()),
                "generation": (existing or {}).get("generation", 0) + 1,
                "requested_at": requested_at,
                "requested_by": requested_by,
                "service_overrides": overrides,
                "service_set_managed": True,
            }
            candidate = validate_vm_control(
                candidate, f"control for VM {vm_name!r}"
            )
            previous = copy.deepcopy(self._data)
            self._data["vms"][vm_name] = candidate
            try:
                self._save()
            except Exception:
                self._data = previous
                raise
            return copy.deepcopy(candidate)

    def _save(self) -> None:
        try:
            payload = json.dumps(
                self._data,
                indent=2,
                sort_keys=True,
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ControlStoreError(
                f"Cannot serialize monitor controls: {exc}"
            ) from exc

        try:
            if self._etag is None:
                uploaded = self._blob_client.upload_blob(
                    payload,
                    overwrite=False,
                    content_settings=ContentSettings(
                        content_type="application/json"
                    ),
                )
            else:
                uploaded = self._blob_client.upload_blob(
                    payload,
                    overwrite=True,
                    etag=self._etag,
                    match_condition=MatchConditions.IfNotModified,
                    content_settings=ContentSettings(
                        content_type="application/json"
                    ),
                )
            self._etag = uploaded["etag"]
        except (ResourceExistsError, ResourceModifiedError) as exc:
            raise ControlStoreConflictError(
                "Monitor controls changed concurrently; retry the request"
            ) from exc
        except AzureError as exc:
            raise ControlStoreError(
                f"Cannot save monitor control blob: {exc}"
            ) from exc
