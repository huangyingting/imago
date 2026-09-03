"""Azure control-plane helpers: multi-tenant credentials, power state,
start/stop, and remote command execution via Azure VM RunCommand (works
without SSH / open network ports, across tenants and subscriptions).
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from azure.core.exceptions import AzureError, ResourceNotFoundError
from azure.identity import (
    AuthenticationRecord,
    AzureCliCredential,
    CertificateCredential,
    ClientSecretCredential,
    DeviceCodeCredential,
    ManagedIdentityCredential,
    TokenCachePersistenceOptions,
)
from azure.mgmt.compute import ComputeManagementClient
from azure.mgmt.compute.models import RunCommandInput
from azure.core.credentials import TokenCredential

log = logging.getLogger("krea2monitor.azure")

_ENV_VAR_RE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
_RUN_COMMAND_CONFLICT_RETRIES = 2
_RUN_COMMAND_CONFLICT_BACKOFF_SECONDS = 10
_GUEST_STDOUT_CAPTURE_BYTES = 2048
_GUEST_STDERR_CAPTURE_BYTES = 1024
_RETRYABLE_START_ERROR_CODES = {
    "AllocationFailed",
    "InternalOperationError",
    "OperationPreempted",
    "OverconstrainedAllocationRequest",
    "SkuNotAvailable",
    "ZonalAllocationFailed",
}


def _is_run_command_conflict(exc: AzureError) -> bool:
    error_code = getattr(getattr(exc, "error", None), "code", None)
    return (
        getattr(exc, "status_code", None) == 409
        or error_code == "Conflict"
        or "(Conflict)" in str(exc)
    )


def _azure_error_codes(exc: AzureError) -> list[str]:
    """Return ARM's outer and nested detail codes for an Azure exception."""
    codes: list[str] = []
    pending = [getattr(exc, "error", None)]
    while pending:
        error = pending.pop()
        if error is None:
            continue
        if isinstance(error, dict):
            code = error.get("code")
            details = error.get("details") or []
        else:
            code = getattr(error, "code", None)
            details = getattr(error, "details", None) or []
        if code:
            codes.append(str(code))
        pending.extend(details)
    return codes


def _retryable_start_error(exc: AzureError) -> tuple[bool, Optional[str]]:
    """Classify capacity and transient VM start failures for later polls."""
    codes = _azure_error_codes(exc)
    retryable_code = next(
        (code for code in codes if code in _RETRYABLE_START_ERROR_CODES),
        None,
    )
    if retryable_code:
        return True, retryable_code

    status_code = getattr(exc, "status_code", None)
    if status_code in {408, 409, 429} or (
        isinstance(status_code, int) and status_code >= 500
    ):
        return True, codes[-1] if codes else f"HTTP {status_code}"

    # Some SDK response shapes omit the structured `error` object. Keep a
    # string fallback for the documented allocation codes without treating
    # arbitrary Azure failures (authorization, invalid config, quota) as safe
    # unknown-state retries.
    message = str(exc)
    retryable_code = next(
        (code for code in _RETRYABLE_START_ERROR_CODES if code in message),
        None,
    )
    return retryable_code is not None, retryable_code or (codes[-1] if codes else None)


class PersistentDeviceCodeCredential:
    """Persist both the token cache and selected account for headless reuse."""

    def __init__(self, cred_name: str, tenant_id: str, client_id: str):
        self._tenant_id = tenant_id
        self._client_id = client_id
        self._cache_options = TokenCachePersistenceOptions(
            name=f"krea2-monitor-{cred_name}",
            # Headless Linux services typically have no Secret Service.
            # The cache remains protected by the service user's home permissions.
            allow_unencrypted_storage=True,
        )
        record_dir = os.path.join(os.path.expanduser("~"), ".krea2-monitor")
        self._record_path = os.path.join(
            record_dir, f"{cred_name}-authentication-record.json"
        )
        self._token_lock = threading.Lock()
        self._record = self._load_record()
        self._credential = self._build_credential()

    def _load_record(self) -> Optional[AuthenticationRecord]:
        try:
            with open(self._record_path, encoding="utf-8") as record_file:
                return AuthenticationRecord.deserialize(record_file.read())
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"Cannot load device-code authentication record "
                f"{self._record_path}: {exc}"
            ) from exc

    def _build_credential(self) -> DeviceCodeCredential:
        return DeviceCodeCredential(
            tenant_id=self._tenant_id,
            client_id=self._client_id,
            authentication_record=self._record,
            cache_persistence_options=self._cache_options,
            prompt_callback=self._show_device_code,
        )

    @staticmethod
    def _show_device_code(
        verification_uri: str,
        user_code: str,
        _expires_on,
    ) -> None:
        print(
            f"Open {verification_uri} and enter code {user_code} to sign in.",
            flush=True,
        )

    def _ensure_record(self, scopes: tuple[str, ...]) -> None:
        if self._record is not None:
            return

        self._record = self._credential.authenticate(scopes=scopes)
        self._persist_record()
        self._credential.close()
        self._credential = self._build_credential()

    def _persist_record(self) -> None:
        record_dir = os.path.dirname(self._record_path)
        os.makedirs(record_dir, mode=0o700, exist_ok=True)
        temp_path = f"{self._record_path}.tmp"
        try:
            with open(temp_path, "w", encoding="utf-8") as record_file:
                record_file.write(self._record.serialize())
            os.chmod(temp_path, 0o600)
            os.replace(temp_path, self._record_path)
        except OSError as exc:
            raise RuntimeError(
                f"Cannot persist device-code authentication record "
                f"{self._record_path}: {exc}"
            ) from exc

    def authenticate(self, *, scopes: tuple[str, ...]) -> AuthenticationRecord:
        """Force a fresh device-code challenge and replace the saved account."""
        with self._token_lock:
            self._record = self._credential.authenticate(scopes=scopes)
            self._persist_record()
            self._credential.close()
            self._credential = self._build_credential()
            return self._record

    def get_token(self, *scopes: str, **kwargs):
        with self._token_lock:
            self._ensure_record(scopes)
            return self._credential.get_token(*scopes, **kwargs)

    def get_token_info(self, *scopes: str, **kwargs):
        with self._token_lock:
            self._ensure_record(scopes)
            return self._credential.get_token_info(*scopes, **kwargs)

    def close(self) -> None:
        with self._token_lock:
            self._credential.close()


def resolve_secret(value: str) -> str:
    """Resolve `${ENV_VAR}` style references to actual environment values.

    Keeping secrets out of the YAML config and in the process environment
    (or a secret manager that injects env vars) avoids storing credentials
    in source-controlled files.
    """
    if not value:
        return value
    m = _ENV_VAR_RE.match(value.strip())
    if m:
        env_name = m.group(1)
        resolved = os.environ.get(env_name)
        if resolved is None:
            raise RuntimeError(
                f"Environment variable {env_name} referenced in config is not set"
            )
        return resolved
    return value


def _format_run_command_output(messages: list[str]) -> str:
    """Remove Azure RunCommand stream wrappers while preserving both streams."""
    output_parts = []
    for message in messages:
        if "[stdout]" not in message:
            if message.strip():
                output_parts.append(message.strip())
            continue

        _, _, streams = message.partition("[stdout]")
        stdout, separator, stderr = streams.partition("[stderr]")
        output_parts.extend(
            part.strip()
            for part in (stdout, stderr if separator else "")
            if part.strip()
        )
    return "\n".join(output_parts)


@dataclass
class PowerState:
    code: str  # e.g. "PowerState/running", "PowerState/deallocated"

    @property
    def is_running(self) -> bool:
        return self.code == "PowerState/running"

    @property
    def is_stopped_or_deallocated(self) -> bool:
        return self.code in ("PowerState/stopped", "PowerState/deallocated")

    @property
    def is_transitioning(self) -> bool:
        return self.code in (
            "PowerState/starting",
            "PowerState/stopping",
            "PowerState/deallocating",
        )


@dataclass(frozen=True)
class StartResult:
    """Result of a VM start, including whether a later poll may retry it."""

    succeeded: bool
    retryable: bool = False
    error_code: Optional[str] = None
    error_message: str = ""

    def __bool__(self) -> bool:
        return self.succeeded


@dataclass(frozen=True)
class GuestCommandResult:
    """Confirmed guest exit status and captured output from Azure RunCommand."""

    confirmed: bool
    exit_code: Optional[int] = None
    stdout: str = ""
    stderr: str = ""
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    error: str = ""


def build_credential(cred_name: str, cred_cfg: dict) -> TokenCredential:
    """Build a credential for one tenant, supporting several auth modes.

    Different tenants are often managed by different user accounts / access
    models (some allow creating an App Registration + service principal,
    others only permit interactive user sign-in as a guest). `auth_type`
    lets each tenant in config.yaml pick whichever mode matches its access:

      - client_secret (default if client_secret present): unattended,
        recommended whenever you can create an App Registration.
      - certificate: unattended, using a client certificate instead of a
        shared secret.
      - device_code: interactive one-time sign-in with a persistent local
        token cache (~/.krea2-monitor/token_cache by default) so the daemon
        can silently refresh tokens afterwards without re-prompting on
        every run, for tenants where only a personal/work user login is
        available and no app registration can be created.
      - azure_cli: delegates to an existing `az login` session (optionally
        for a specific --tenant), useful if you already manage multiple
        tenants via the Azure CLI on this host.
      - managed_identity: uses the identity assigned to the Azure host. No
        secret or interactive login is required.
    """
    auth_type = cred_cfg.get(
        "auth_type", "client_secret" if "client_secret" in cred_cfg else "device_code"
    )

    if auth_type == "client_secret":
        return ClientSecretCredential(
            tenant_id=cred_cfg["tenant_id"],
            client_id=cred_cfg["client_id"],
            client_secret=resolve_secret(cred_cfg["client_secret"]),
        )

    if auth_type == "certificate":
        return CertificateCredential(
            tenant_id=cred_cfg["tenant_id"],
            client_id=cred_cfg["client_id"],
            certificate_path=cred_cfg["certificate_path"],
            password=resolve_secret(cred_cfg["certificate_password"])
            if cred_cfg.get("certificate_password")
            else None,
        )

    if auth_type == "device_code":
        return PersistentDeviceCodeCredential(
            cred_name=cred_name,
            tenant_id=cred_cfg["tenant_id"],
            client_id=cred_cfg.get(
                "client_id", "04b07795-8ddb-461a-bbee-02f9e1bf7b46"
            ),  # Azure CLI's public client ID, usable for device-code sign-in
        )

    if auth_type == "azure_cli":
        return AzureCliCredential(tenant_id=cred_cfg.get("tenant_id"))

    if auth_type == "managed_identity":
        client_id = cred_cfg.get("client_id")
        return (
            ManagedIdentityCredential(client_id=client_id)
            if client_id
            else ManagedIdentityCredential()
        )

    raise RuntimeError(f"Unknown auth_type {auth_type!r} for credential {cred_name!r}")


class TenantCredentialCache:
    """Caches credentials + ComputeManagementClient per tenant/subscription."""

    def __init__(self):
        self._credentials: Dict[str, TokenCredential] = {}
        self._clients: Dict[Tuple[str, str], ComputeManagementClient] = {}
        self._lock = threading.Lock()

    def credential_for(self, cred_name: str, cred_cfg: dict) -> TokenCredential:
        with self._lock:
            if cred_name not in self._credentials:
                self._credentials[cred_name] = build_credential(cred_name, cred_cfg)
            return self._credentials[cred_name]

    def compute_client(
        self, cred_name: str, cred_cfg: dict, subscription_id: str
    ) -> ComputeManagementClient:
        key = (cred_name, subscription_id)
        with self._lock:
            if key not in self._clients:
                credential = self._credentials.get(cred_name)
                if credential is None:
                    credential = build_credential(cred_name, cred_cfg)
                    self._credentials[cred_name] = credential
                self._clients[key] = ComputeManagementClient(
                    credential, subscription_id
                )
            return self._clients[key]


class VmController:
    """Operations against a single Azure VM."""

    def __init__(
        self,
        client: ComputeManagementClient,
        resource_group: str,
        vm_name: str,
    ):
        self.client = client
        self.resource_group = resource_group
        self.vm_name = vm_name

    def get_power_state(self) -> Optional[PowerState]:
        try:
            iv = self.client.virtual_machines.instance_view(
                self.resource_group, self.vm_name
            )
        except ResourceNotFoundError:
            log.error("VM %s/%s not found", self.resource_group, self.vm_name)
            return None
        except AzureError as exc:
            log.error("Failed to get instance view for %s: %s", self.vm_name, exc)
            return None

        for status in iv.statuses or []:
            if status.code and status.code.startswith("PowerState/"):
                return PowerState(code=status.code)
        return None

    def start(self) -> StartResult:
        log.info("Starting VM %s/%s", self.resource_group, self.vm_name)
        try:
            poller = self.client.virtual_machines.begin_start(
                self.resource_group, self.vm_name
            )
            poller.result()
            return StartResult(succeeded=True)
        except TimeoutError as exc:
            log.warning(
                "VM %s start outcome timed out and will be retried on a later poll: %s",
                self.vm_name,
                exc,
            )
            return StartResult(
                succeeded=False,
                retryable=True,
                error_code="Timeout",
                error_message=str(exc),
            )
        except AzureError as exc:
            retryable, error_code = _retryable_start_error(exc)
            log_method = log.warning if retryable else log.error
            log_method(
                "Failed to start VM %s (retryable=%s, code=%s): %s",
                self.vm_name,
                retryable,
                error_code,
                exc,
            )
            return StartResult(
                succeeded=False,
                retryable=retryable,
                error_code=error_code,
                error_message=str(exc),
            )

    def stop(self, deallocate: bool = True) -> bool:
        action = "Deallocating" if deallocate else "Powering off"
        log.info("%s VM %s/%s", action, self.resource_group, self.vm_name)
        try:
            if deallocate:
                poller = self.client.virtual_machines.begin_deallocate(
                    self.resource_group, self.vm_name
                )
            else:
                poller = self.client.virtual_machines.begin_power_off(
                    self.resource_group, self.vm_name
                )
            poller.result()
            return True
        except (AzureError, TimeoutError) as exc:
            log.error("Failed to stop VM %s: %s", self.vm_name, exc)
            return False

    def _run_command_messages(
        self,
        script_lines: list[str],
        timeout_seconds: int,
    ) -> Tuple[bool, list[str] | str]:
        for attempt in range(_RUN_COMMAND_CONFLICT_RETRIES + 1):
            try:
                poller = self.client.virtual_machines.begin_run_command(
                    self.resource_group,
                    self.vm_name,
                    RunCommandInput(
                        command_id="RunShellScript",
                        script=script_lines,
                    ),
                )
                result = poller.result(timeout=timeout_seconds)
                return (
                    True,
                    [
                        status.message
                        for status in result.value or []
                        if status.message
                    ],
                )
            except (AzureError, TimeoutError) as exc:
                if (
                    isinstance(exc, AzureError)
                    and _is_run_command_conflict(exc)
                    and attempt < _RUN_COMMAND_CONFLICT_RETRIES
                ):
                    log.warning(
                        "RunCommand busy on VM %s; retrying in %d seconds "
                        "(attempt %d/%d)",
                        self.vm_name,
                        _RUN_COMMAND_CONFLICT_BACKOFF_SECONDS,
                        attempt + 1,
                        _RUN_COMMAND_CONFLICT_RETRIES,
                    )
                    time.sleep(_RUN_COMMAND_CONFLICT_BACKOFF_SECONDS)
                    continue
                log.error("RunCommand error on VM %s: %s", self.vm_name, exc)
                return False, str(exc)

        raise AssertionError("RunCommand retry loop exhausted unexpectedly")

    def run_command(
        self,
        script_lines: list[str],
        timeout_seconds: int = 60,
    ) -> Tuple[bool, str]:
        """Execute a shell script and return Azure's combined output."""
        succeeded, messages = self._run_command_messages(
            script_lines, timeout_seconds
        )
        if not succeeded:
            return False, str(messages)
        return True, _format_run_command_output(messages)

    def run_guest_command(
        self,
        script_lines: list[str],
        timeout_seconds: int = 60,
    ) -> GuestCommandResult:
        """Execute trusted configured script lines and confirm the guest exit code."""
        marker = f"KREA2_GUEST_COMMAND_{uuid.uuid4().hex}"
        body = "\n".join(script_lines)
        wrapper = f"""\
_krea2_stdout=$(mktemp) || exit 125
_krea2_stderr=$(mktemp) || {{
  rm -f "$_krea2_stdout"
  exit 125
}}
(
{body}
) >"$_krea2_stdout" 2>"$_krea2_stderr"
_krea2_exit=$?
_krea2_stdout_size=$(wc -c <"$_krea2_stdout" 2>/dev/null) || _krea2_stdout_size=0
_krea2_stderr_size=$(wc -c <"$_krea2_stderr" 2>/dev/null) || _krea2_stderr_size=0
if [ "$_krea2_stdout_size" -gt {_GUEST_STDOUT_CAPTURE_BYTES} ]; then
    _krea2_stdout_truncated=1
else
    _krea2_stdout_truncated=0
fi
if [ "$_krea2_stderr_size" -gt {_GUEST_STDERR_CAPTURE_BYTES} ]; then
    _krea2_stderr_truncated=1
else
    _krea2_stderr_truncated=0
fi
printf '%s:EXIT:%s\\n' '{marker}' "$_krea2_exit"
printf '%s:STDOUT_TRUNCATED:%s\\n' '{marker}' "$_krea2_stdout_truncated"
printf '%s:STDERR_TRUNCATED:%s\\n' '{marker}' "$_krea2_stderr_truncated"
printf '%s:STDOUT\\n' '{marker}'
head -c {_GUEST_STDOUT_CAPTURE_BYTES} "$_krea2_stdout"
printf '\\n%s:STDERR\\n' '{marker}'
head -c {_GUEST_STDERR_CAPTURE_BYTES} "$_krea2_stderr"
printf '\\n%s:END\\n' '{marker}'
rm -f "$_krea2_stdout" "$_krea2_stderr"
exit 0
"""
        succeeded, messages = self._run_command_messages(
            [wrapper], timeout_seconds
        )
        if not succeeded:
            return GuestCommandResult(confirmed=False, error=str(messages))

        output = _format_run_command_output(messages)
        exit_marker = f"{marker}:EXIT:"
        stdout_truncated_marker = f"{marker}:STDOUT_TRUNCATED:"
        stderr_truncated_marker = f"{marker}:STDERR_TRUNCATED:"
        stdout_marker = f"{marker}:STDOUT\n"
        stderr_marker = f"\n{marker}:STDERR\n"
        end_marker = f"\n{marker}:END"
        try:
            exit_section = output.split(exit_marker, 1)[1]
            exit_text, streams = exit_section.split("\n", 1)
            stdout_truncated_section = streams.split(
                stdout_truncated_marker, 1
            )[1]
            stdout_truncated_text, streams = stdout_truncated_section.split(
                "\n", 1
            )
            stderr_truncated_section = streams.split(
                stderr_truncated_marker, 1
            )[1]
            stderr_truncated_text, streams = stderr_truncated_section.split(
                "\n", 1
            )
            stdout_section = streams.split(stdout_marker, 1)[1]
            stdout, stderr_section = stdout_section.split(stderr_marker, 1)
            stderr = stderr_section.split(end_marker, 1)[0]
            exit_code = int(exit_text.strip())
            if exit_code < 0 or exit_code > 255:
                raise ValueError("invalid guest exit code")
            if stdout_truncated_text not in {"0", "1"}:
                raise ValueError("invalid stdout truncation flag")
            if stderr_truncated_text not in {"0", "1"}:
                raise ValueError("invalid stderr truncation flag")
        except (IndexError, ValueError):
            return GuestCommandResult(
                confirmed=False,
                stdout=output,
                error="Azure RunCommand completed without a command result marker",
            )
        return GuestCommandResult(
            confirmed=True,
            exit_code=exit_code,
            stdout=stdout.rstrip("\n"),
            stderr=stderr.rstrip("\n"),
            stdout_truncated=stdout_truncated_text == "1",
            stderr_truncated=stderr_truncated_text == "1",
        )
