"""Azure Functions timer and management entry points for imago-monitor."""
from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from typing import Any, Dict

import azure.functions as func

from azure_client import TenantCredentialCache, build_credential
from blob_command_store import BlobCommandStore
from blob_state_store import BlobStateStore
from command_store import CommandStoreError
from control_store import BlobControlStore
from control_store import ControlStoreError
from guest_actions import commands_enabled
from management import (
    ManagementError, ManagementService, controls_for_config, error_result,
)
from management_auth import authorize, function_roles
from monitor import ConfigError, run_once, validate_config
from notifications import ContainmentNotifier, NotificationError
from state_store import StateStoreError

log = logging.getLogger("imagomonitor.function")
app = func.FunctionApp()
_CREDENTIAL_CACHE = TenantCredentialCache()
_REQUIRE_ENTRA = os.environ.get("IMAGO_MANAGEMENT_REQUIRE_ENTRA", "").strip().lower() in {"1", "true", "yes"}
_HTTP_AUTH = func.AuthLevel.ANONYMOUS if _REQUIRE_ENTRA else func.AuthLevel.FUNCTION


def load_function_config() -> Dict[str, Any]:
    raw_config = os.environ.get("IMAGO_MONITOR_CONFIG_JSON")
    if not raw_config:
        raise ConfigError("IMAGO_MONITOR_CONFIG_JSON is not set")
    try:
        config = json.loads(raw_config)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"IMAGO_MONITOR_CONFIG_JSON contains invalid JSON: {exc}") from exc
    return validate_config(config)


def _blob_storage_settings() -> tuple[str, str, Dict[str, str]]:
    account_url = os.environ.get("IMAGO_STATE_ACCOUNT_URL")
    container_name = os.environ.get("IMAGO_STATE_CONTAINER", "monitor-state")
    if not account_url:
        raise ConfigError("IMAGO_STATE_ACCOUNT_URL is not set")
    credential_config = {"auth_type": "managed_identity"}
    client_id = os.environ.get("IMAGO_MANAGED_IDENTITY_CLIENT_ID")
    if client_id:
        credential_config["client_id"] = client_id
    return account_url, container_name, credential_config


def build_blob_state_store() -> BlobStateStore:
    account_url, container, credential = _blob_storage_settings()
    return BlobStateStore(account_url=account_url, container_name=container,
                          blob_name=os.environ.get("IMAGO_STATE_BLOB", "state.json"),
                          credential=build_credential("function-state", credential))


def build_blob_control_store() -> BlobControlStore:
    account_url, container, credential = _blob_storage_settings()
    return BlobControlStore(account_url=account_url, container_name=container,
                            blob_name=os.environ.get("IMAGO_CONTROL_BLOB", "control.json"),
                            credential=build_credential("function-control", credential))


def build_blob_command_store() -> BlobCommandStore:
    account_url, container, credential = _blob_storage_settings()
    return BlobCommandStore(account_url=account_url, container_name=container,
                            prefix=os.environ.get("IMAGO_COMMAND_PREFIX", "commands"),
                            credential=build_credential("function-command", credential))


def build_containment_notifier() -> ContainmentNotifier | None:
    endpoint = os.environ.get("IMAGO_EMAIL_ENDPOINT")
    sender = os.environ.get("IMAGO_EMAIL_SENDER")
    recipients = os.environ.get("IMAGO_EMAIL_RECIPIENTS")
    if not endpoint or not sender or not recipients:
        return None
    account_url, container, credential = _blob_storage_settings()
    return ContainmentNotifier(
        account_url=account_url, container_name=container,
        prefix=os.environ.get("IMAGO_NOTIFICATION_PREFIX", "notifications"),
        credential=build_credential("function-notifications", credential),
        email_endpoint=endpoint, sender=sender, recipients=recipients.split(","),
    )


def _json_response(payload: Dict[str, Any], status_code: int = 200,
                   headers: Dict[str, str] | None = None) -> func.HttpResponse:
    return func.HttpResponse(
        json.dumps(payload, sort_keys=True), status_code=status_code,
        headers={"Content-Type": "application/json", **(headers or {})},
        mimetype="application/json",
    )


def _controls_for_config(store: BlobControlStore, config: Dict[str, Any]) -> Dict[str, Any]:
    return controls_for_config(store, config)


def _request_actor(req: func.HttpRequest) -> str:
    return function_roles(_headers(req), _REQUIRE_ENTRA)[1]


def _request_body(req: func.HttpRequest) -> Any:
    try:
        return req.get_json()
    except ValueError as exc:
        raise ManagementError(400, "Request body must be JSON") from exc


def _params(req: func.HttpRequest) -> dict[str, Any]:
    return req.params or {}


def _headers(req: func.HttpRequest) -> dict[str, str]:
    headers = getattr(req, "headers", None)
    return {key.lower(): value for key, value in headers.items()} if isinstance(headers, Mapping) else {}


def _service(config: dict[str, Any], *, controls: bool = False, state: bool = False,
             commands: bool = False, notifier: bool = False) -> ManagementService:
    return ManagementService(
        config, (lambda: build_blob_control_store()) if controls else None,
        (lambda: build_blob_state_store()) if state else None,
        (lambda: build_blob_command_store()) if commands else None,
        (lambda: build_containment_notifier()) if notifier else None,
        owner="function", takes_effect="no later than the next timer invocation",
    )


def _management(req: func.HttpRequest, operation: str) -> func.HttpResponse:
    try:
        config = {} if operation == "notification" else load_function_config()
        name = req.route_params.get("name", "") if operation.startswith("vm-") else ""
        roles, _ = function_roles(_headers(req), _REQUIRE_ENTRA)
        action = None
        if operation == "vm-commands":
            body = _request_body(req)
            action = body.get("action") if isinstance(body, dict) else None
        authorize(roles, operation, req.method.upper() if operation in ("command",) else "GET", action)
        if operation.startswith("vm-") and not any(
            vm["name"].casefold() == name.casefold() for vm in config["vms"]
        ):
            raise ManagementError(404, f"Unknown VM {name!r}")
        if operation in ("list-vms", "vm-control", "vm-services", "vm-service"):
            service = _service(config, controls=True, state=operation == "list-vms")
        elif operation.startswith("vm-") and operation in ("vm-reset", "vm-enable"):
            service = _service(config, state=True)
        elif operation in ("commands", "command", "vm-commands"):
            service = _service(config, commands=True)
        else:
            service = _service(config, notifier=True)
        if operation == "list-vms":
            result = service.list_vms()
        elif operation == "vm-control":
            result = service.set_control(name, _request_body(req), _request_actor(req))
        elif operation == "vm-services":
            result = service.replace_services(name, _request_body(req), _request_actor(req))
        elif operation == "vm-service":
            result = service.service(name, req.route_params.get("service", ""),
                                     req.method.upper(), _request_actor(req))
        elif operation in ("vm-reset", "vm-enable"):
            result = service.reset(name, "enable" if operation == "vm-enable" else "unlock-recovery")
        elif operation == "vm-commands":
            result = service.submit_command(name, body,
                                             _headers(req).get("idempotency-key"), _request_actor(req))
            return _json_response(result, 202)
        elif operation == "commands":
            params = _params(req)
            vm_name = params.get("vm")
            if vm_name and not any(vm["name"].casefold() == vm_name.casefold() for vm in config["vms"]):
                raise ManagementError(404, f"Unknown VM {vm_name!r}")
            result = service.list_commands(vm_name, params.get("limit", 100))
        elif operation == "command":
            result = service.command(req.route_params.get("command_id", ""), req.method.upper())
        else:
            result = service.test_notification()
        return _json_response(result, headers=service.headers())
    except NotificationError as exc:
        log.warning("Notification delivery test failed: %s", exc)
        return _json_response({"error": str(exc)}, 503)
    except (ManagementError, ConfigError, CommandStoreError, ControlStoreError, StateStoreError) as exc:
        status, payload = error_result(exc)
        return _json_response(payload, status)


@app.timer_trigger(schedule="%IMAGO_MONITOR_SCHEDULE%", arg_name="timer",
                   run_on_startup=False, use_monitor=True)
def monitor_timer(timer: func.TimerRequest) -> None:
    if timer.past_due:
        log.warning("Timer invocation is past due")
    config = load_function_config()
    state = build_blob_state_store()
    controls = _controls_for_config(build_blob_control_store(), config)
    commands = build_blob_command_store() if commands_enabled(config) else None
    log.info("Starting scheduled imago-monitor cycle")
    run_once(config, _CREDENTIAL_CACHE, state, controls, command_store=commands)
    notifier = build_containment_notifier()
    if notifier is not None:
        try:
            notifier.reconcile(config, state)
        except NotificationError:
            log.exception("Containment email notification reconciliation failed")
    log.info("Scheduled imago-monitor cycle completed")


@app.route(route="v1/notifications/test", methods=["POST"], auth_level=_HTTP_AUTH)
def management_test_notification(req: func.HttpRequest) -> func.HttpResponse:
    return _management(req, "notification")


@app.route(route="v1/vms", methods=["GET"], auth_level=_HTTP_AUTH)
def management_list_vms(req: func.HttpRequest) -> func.HttpResponse:
    return _management(req, "list-vms")


@app.route(route="v1/vms/{name}/control", methods=["PUT"], auth_level=_HTTP_AUTH)
def management_set_control(req: func.HttpRequest) -> func.HttpResponse:
    return _management(req, "vm-control")


@app.route(route="v1/vms/{name}/services", methods=["PUT"], auth_level=_HTTP_AUTH)
def management_replace_services(req: func.HttpRequest) -> func.HttpResponse:
    return _management(req, "vm-services")


@app.route(route="v1/vms/{name}/services/{service}", methods=["PUT", "DELETE"], auth_level=_HTTP_AUTH)
def management_service_monitoring(req: func.HttpRequest) -> func.HttpResponse:
    return _management(req, "vm-service")


@app.route(route="v1/vms/{name}/unlock-recovery", methods=["POST"], auth_level=_HTTP_AUTH)
def management_unlock_recovery(req: func.HttpRequest) -> func.HttpResponse:
    return _management(req, "vm-reset")


@app.route(route="v1/vms/{name}/enable", methods=["POST"], auth_level=_HTTP_AUTH)
def management_enable_vm(req: func.HttpRequest) -> func.HttpResponse:
    return _management(req, "vm-enable")


@app.route(route="v1/vms/{name}/commands", methods=["POST"], auth_level=_HTTP_AUTH)
def management_submit_command(req: func.HttpRequest) -> func.HttpResponse:
    return _management(req, "vm-commands")


@app.route(route="v1/commands", methods=["GET"], auth_level=_HTTP_AUTH)
def management_list_commands(req: func.HttpRequest) -> func.HttpResponse:
    return _management(req, "commands")


@app.route(route="v1/commands/{command_id}", methods=["GET", "DELETE"], auth_level=_HTTP_AUTH)
def management_command(req: func.HttpRequest) -> func.HttpResponse:
    return _management(req, "command")
