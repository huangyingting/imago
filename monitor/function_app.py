"""Azure Functions timer and management entry points for imago-monitor."""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict

import azure.functions as func

from azure_client import TenantCredentialCache, build_credential
from blob_command_store import BlobCommandStore
from blob_state_store import BlobStateStore
from command_store import (
    CommandNotFoundError,
    CommandStoreConflictError,
    CommandStoreError,
    CommandValidationError,
    utc_now,
)
from guest_actions import command_service_name, commands_enabled
from control_store import (
    BlobControlStore,
    ControlStoreConflictError,
    ControlStoreError,
    ControlValidationError,
)
from monitor import ConfigError, configured_services, run_once, validate_config
from notifications import ContainmentNotifier, NotificationError
from service_config import (
    azure_vm_resource_id,
    canonical_service_name,
    monitored_services,
    vm_state_key,
)
from state_store import (
    StateStoreError,
    cleared_all_recovery_state,
)

log = logging.getLogger("imagomonitor.function")

app = func.FunctionApp()
_CREDENTIAL_CACHE = TenantCredentialCache()


def load_function_config() -> Dict[str, Any]:
    raw_config = os.environ.get("IMAGO_MONITOR_CONFIG_JSON")
    if not raw_config:
        raise ConfigError("IMAGO_MONITOR_CONFIG_JSON is not set")
    try:
        config = json.loads(raw_config)
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"IMAGO_MONITOR_CONFIG_JSON contains invalid JSON: {exc}"
        ) from exc
    return validate_config(config)


def _blob_storage_settings() -> tuple[str, str, Dict[str, str]]:
    account_url = os.environ.get("IMAGO_STATE_ACCOUNT_URL")
    container_name = os.environ.get("IMAGO_STATE_CONTAINER", "monitor-state")
    if not account_url:
        raise ConfigError("IMAGO_STATE_ACCOUNT_URL is not set")

    credential_config: Dict[str, str] = {"auth_type": "managed_identity"}
    client_id = os.environ.get("IMAGO_MANAGED_IDENTITY_CLIENT_ID")
    if client_id:
        credential_config["client_id"] = client_id
    return account_url, container_name, credential_config


def build_blob_state_store() -> BlobStateStore:
    account_url, container_name, credential_config = _blob_storage_settings()
    blob_name = os.environ.get("IMAGO_STATE_BLOB", "state.json")

    return BlobStateStore(
        account_url=account_url,
        container_name=container_name,
        blob_name=blob_name,
        credential=build_credential("function-state", credential_config),
    )


def build_blob_control_store() -> BlobControlStore:
    account_url, container_name, credential_config = _blob_storage_settings()
    blob_name = os.environ.get("IMAGO_CONTROL_BLOB", "control.json")

    return BlobControlStore(
        account_url=account_url,
        container_name=container_name,
        blob_name=blob_name,
        credential=build_credential("function-control", credential_config),
    )


def build_blob_command_store() -> BlobCommandStore:
    account_url, container_name, credential_config = _blob_storage_settings()
    prefix = os.environ.get("IMAGO_COMMAND_PREFIX", "commands")
    return BlobCommandStore(
        account_url=account_url,
        container_name=container_name,
        prefix=prefix,
        credential=build_credential("function-command", credential_config),
    )


def build_containment_notifier() -> ContainmentNotifier | None:
    endpoint = os.environ.get("IMAGO_EMAIL_ENDPOINT")
    sender = os.environ.get("IMAGO_EMAIL_SENDER")
    recipients = os.environ.get("IMAGO_EMAIL_RECIPIENTS")
    if not endpoint or not sender or not recipients:
        return None
    account_url, container_name, credential_config = _blob_storage_settings()
    credential = build_credential("function-notifications", credential_config)
    return ContainmentNotifier(
        account_url=account_url,
        container_name=container_name,
        prefix=os.environ.get("IMAGO_NOTIFICATION_PREFIX", "notifications"),
        credential=credential,
        email_endpoint=endpoint,
        sender=sender,
        recipients=recipients.split(","),
    )


def _json_response(
    payload: Dict[str, Any],
    status_code: int = 200,
    headers: Dict[str, str] | None = None,
) -> func.HttpResponse:
    return func.HttpResponse(
        json.dumps(payload, sort_keys=True),
        status_code=status_code,
        headers={"Content-Type": "application/json", **(headers or {})},
        mimetype="application/json",
    )


def _configured_vm(config: Dict[str, Any], name: str) -> Dict[str, Any] | None:
    return next((vm for vm in config["vms"] if vm["name"] == name), None)


def _controls_for_config(
    store: BlobControlStore,
    config: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    controls: Dict[str, Dict[str, Any]] = {}
    for vm in config["vms"]:
        name = vm["name"]
        stable_key = vm_state_key(vm)
        store.bind_vm_key(name, stable_key)
        controls[name] = store.get_vm_control(stable_key)
    return controls


def _request_actor(req: func.HttpRequest) -> str:
    return req.headers.get("x-ms-client-principal-id") or "function-key"


def _public_vm_state(state: Dict[str, Any]) -> Dict[str, Any]:
    fields = (
        "cloud_recovery_issued",
        "recovery_started_at",
        "recovery_lockout",
        "recovery_lockout_reason",
        "recovery_service_name",
        "permanently_disabled",
        "disabled_reason",
        "last_power_state",
        "stopped_by_monitor",
        "start_retry_pending",
        "start_retry_attempts",
        "start_retry_last_attempt_at",
        "start_retry_error_code",
        "control_generation_applied",
        "control_mode_applied",
        "control_applied_at",
        "service_states",
    )
    return {field: state.get(field) for field in fields}


def _state_store_error_response(exc: StateStoreError) -> func.HttpResponse:
    status_code = 409 if "concurrently" in str(exc).lower() else 503
    log.warning("Management state operation failed: %s", exc)
    return _json_response({"error": str(exc)}, status_code)


def _control_store_error_response(exc: ControlStoreError) -> func.HttpResponse:
    status_code = 409 if isinstance(exc, ControlStoreConflictError) else 503
    log.warning("Management control operation failed: %s", exc)
    return _json_response({"error": str(exc)}, status_code)


def _command_store_error_response(exc: CommandStoreError) -> func.HttpResponse:
    if isinstance(exc, CommandNotFoundError):
        status_code = 404
    elif isinstance(exc, CommandValidationError):
        status_code = 400
    elif isinstance(exc, CommandStoreConflictError):
        status_code = 409
    else:
        status_code = 503
    log.warning("Management command operation failed: %s", exc)
    return _json_response({"error": str(exc)}, status_code)


@app.timer_trigger(
    schedule="%IMAGO_MONITOR_SCHEDULE%",
    arg_name="timer",
    run_on_startup=False,
    use_monitor=True,
)
def monitor_timer(timer: func.TimerRequest) -> None:
    if timer.past_due:
        log.warning("Timer invocation is past due")

    config = load_function_config()
    state = build_blob_state_store()
    controls = _controls_for_config(build_blob_control_store(), config)
    command_store = build_blob_command_store() if commands_enabled(config) else None
    log.info("Starting scheduled imago-monitor cycle")
    run_once(
        config,
        _CREDENTIAL_CACHE,
        state,
        controls,
        command_store=command_store,
    )
    notifier = build_containment_notifier()
    if notifier is not None:
        try:
            notifier.reconcile(config, state)
        except NotificationError:
            log.exception("Containment email notification reconciliation failed")
    log.info("Scheduled imago-monitor cycle completed")


@app.route(
    route="v1/notifications/test",
    methods=["POST"],
    auth_level=func.AuthLevel.FUNCTION,
)
def management_test_notification(req: func.HttpRequest) -> func.HttpResponse:
    """Send one operator-requested email to the configured recipients."""
    try:
        notifier = build_containment_notifier()
        if notifier is None:
            return _json_response({"error": "Email notifications are not configured"}, 503)
        result = notifier.send_test()
        return _json_response(
            {
                "status": result.get("status"),
                "operation_id": result.get("id"),
            }
        )
    except NotificationError as exc:
        log.warning("Notification delivery test failed: %s", exc)
        return _json_response({"error": str(exc)}, 503)


@app.route(
    route="v1/vms",
    methods=["GET"],
    auth_level=func.AuthLevel.FUNCTION,
)
def management_list_vms(req: func.HttpRequest) -> func.HttpResponse:
    """Return configured VM identities, durable controls, and cached state."""
    try:
        config = load_function_config()
        state = build_blob_state_store()
        controls = build_blob_control_store()
        result = []
        for vm in config["vms"]:
            name = vm["name"]
            stable_key = vm_state_key(vm)
            controls.bind_vm_key(name, stable_key)
            state.bind_vm_key(name, stable_key)
            control = controls.get_vm_control(stable_key)
            services = monitored_services(
                vm, config.get("global", {}), control.get("service_overrides"),
                control.get("service_set_managed", False),
            )
            result.append(
                {
                    "name": name,
                    "subscription_id": vm["subscription_id"],
                    "resource_group": vm["resource_group"],
                    "vm_name": vm["vm_name"],
                    "monitor_service": bool(services),
                    "services": [service["name"] for service in services],
                    "configured_services": [
                        service["name"]
                        for service in configured_services(vm, config.get("global", {}))
                    ],
                    "config_observe_only": vm.get("observe_only", False),
                    "control": control,
                    "state": _public_vm_state(state.get_vm_state(name)),
                }
            )
        headers = {"ETag": controls.etag} if controls.etag else None
        return _json_response({"vms": result}, headers=headers)
    except ConfigError as exc:
        log.error("Management API configuration error: %s", exc)
        return _json_response({"error": str(exc)}, 503)
    except ControlStoreError as exc:
        return _control_store_error_response(exc)
    except StateStoreError as exc:
        return _state_store_error_response(exc)


@app.route(
    route="v1/vms/{name}/control",
    methods=["PUT"],
    auth_level=func.AuthLevel.FUNCTION,
)
def management_set_control(req: func.HttpRequest) -> func.HttpResponse:
    """Create or replace one VM's durable operator control."""
    name = req.route_params.get("name", "")
    try:
        config = load_function_config()
        vm_cfg = _configured_vm(config, name)
        if vm_cfg is None:
            return _json_response({"error": f"Unknown VM {name!r}"}, 404)
        try:
            body = req.get_json()
        except ValueError:
            return _json_response({"error": "Request body must be JSON"}, 400)
        if not isinstance(body, dict):
            return _json_response({"error": "Request body must be a JSON object"}, 400)
        unknown_fields = set(body) - {"mode", "desired_power", "reason"}
        if unknown_fields:
            return _json_response(
                {
                    "error": "Unknown control fields: "
                    + ", ".join(sorted(unknown_fields))
                },
                400,
            )
        if "mode" not in body:
            return _json_response({"error": "mode is required"}, 400)

        controls = build_blob_control_store()
        stable_key = vm_state_key(vm_cfg)
        controls.bind_vm_key(name, stable_key)
        record = controls.set_vm_control(
            stable_key,
            mode=body.get("mode"),
            desired_power=body.get("desired_power"),
            reason=body.get("reason"),
            requested_at=datetime.now(timezone.utc).isoformat().replace(
                "+00:00", "Z"
            ),
            requested_by=_request_actor(req),
        )
        headers = {"ETag": controls.etag} if controls.etag else None
        return _json_response(
            {
                "name": name,
                "control": record,
                "takes_effect": "no later than the next timer invocation",
            },
            headers=headers,
        )
    except ConfigError as exc:
        log.error("Management API configuration error: %s", exc)
        return _json_response({"error": str(exc)}, 503)
    except ControlValidationError as exc:
        return _json_response({"error": str(exc)}, 400)
    except ControlStoreError as exc:
        return _control_store_error_response(exc)


@app.route(
    route="v1/vms/{name}/services",
    methods=["PUT"],
    auth_level=func.AuthLevel.FUNCTION,
)
def management_replace_services(req: func.HttpRequest) -> func.HttpResponse:
    """Atomically replace a VM's service set without changing its power policy."""
    name = req.route_params.get("name", "")
    try:
        config = load_function_config()
        vm_cfg = _configured_vm(config, name)
        if vm_cfg is None:
            return _json_response({"error": f"Unknown VM {name!r}"}, 404)
        try:
            body = req.get_json()
        except ValueError:
            return _json_response({"error": "Request body must be JSON"}, 400)
        if not isinstance(body, dict) or set(body) != {"services"}:
            return _json_response({"error": "Body must contain only services"}, 400)
        controls = build_blob_control_store()
        stable_key = vm_state_key(vm_cfg)
        controls.bind_vm_key(name, stable_key)
        baseline = [
            service["name"]
            for service in configured_services(vm_cfg, config.get("global", {}))
        ]
        record = controls.set_monitored_services(
            stable_key,
            configured_services=baseline,
            services=body["services"],
            requested_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            requested_by=_request_actor(req),
        )
        effective = monitored_services(
            vm_cfg, config.get("global", {}), record["service_overrides"],
            record["service_set_managed"],
        )
        headers = {"ETag": controls.etag} if controls.etag else None
        return _json_response(
            {"name": name, "services": [item["name"] for item in effective],
             "control": record, "takes_effect": "no later than the next timer invocation"},
            headers=headers,
        )
    except ConfigError as exc:
        log.error("Management API configuration error: %s", exc)
        return _json_response({"error": str(exc)}, 503)
    except ControlValidationError as exc:
        return _json_response({"error": str(exc)}, 400)
    except ControlStoreError as exc:
        return _control_store_error_response(exc)


@app.route(
    route="v1/vms/{name}/services/{service}",
    methods=["PUT", "DELETE"],
    auth_level=func.AuthLevel.FUNCTION,
)
def management_service_monitoring(req: func.HttpRequest) -> func.HttpResponse:
    """Enable or disable one monitored service without changing VM policy."""
    name = req.route_params.get("name", "")
    try:
        service = canonical_service_name(req.route_params.get("service", ""))
        config = load_function_config()
        vm_cfg = _configured_vm(config, name)
        if vm_cfg is None:
            return _json_response({"error": f"Unknown VM {name!r}"}, 404)
        controls = build_blob_control_store()
        stable_key = vm_state_key(vm_cfg)
        controls.bind_vm_key(name, stable_key)
        current = controls.get_vm_control(stable_key)
        configured = {
            canonical_service_name(item["name"])
            for item in configured_services(vm_cfg, config.get("global", {}))
        }
        overrides = current.get("service_overrides", {})
        enabled = req.method.upper() == "PUT"
        if not enabled and service not in configured and service not in overrides:
            return _json_response({"error": f"Unknown service {service!r}"}, 404)
        record = controls.set_service_monitoring(
            stable_key,
            service_name=service,
            enabled=enabled,
            requested_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            requested_by=_request_actor(req),
        )
        headers = {"ETag": controls.etag} if controls.etag else None
        return _json_response(
            {
                "name": name,
                "service": service,
                "enabled": enabled,
                "control": record,
                "takes_effect": "no later than the next timer invocation",
            },
            headers=headers,
        )
    except ConfigError as exc:
        log.error("Management API configuration error: %s", exc)
        return _json_response({"error": str(exc)}, 503)
    except ValueError as exc:
        return _json_response({"error": str(exc)}, 400)
    except ControlValidationError as exc:
        return _json_response({"error": str(exc)}, 400)
    except ControlStoreError as exc:
        return _control_store_error_response(exc)


@app.route(
    route="v1/vms/{name}/unlock-recovery",
    methods=["POST"],
    auth_level=func.AuthLevel.FUNCTION,
)
def management_unlock_recovery(req: func.HttpRequest) -> func.HttpResponse:
    """Clear one service-recovery incident without changing operator control."""
    name = req.route_params.get("name", "")
    try:
        config = load_function_config()
        vm_cfg = _configured_vm(config, name)
        if vm_cfg is None:
            return _json_response({"error": f"Unknown VM {name!r}"}, 404)
        state = build_blob_state_store()
        state.bind_vm_key(name, vm_state_key(vm_cfg))
        state.update_vm_state(name, **cleared_all_recovery_state())
        return _json_response(
            {
                "name": name,
                "state": _public_vm_state(state.get_vm_state(name)),
            }
        )
    except ConfigError as exc:
        log.error("Management API configuration error: %s", exc)
        return _json_response({"error": str(exc)}, 503)
    except StateStoreError as exc:
        return _state_store_error_response(exc)


@app.route(
    route="v1/vms/{name}/enable",
    methods=["POST"],
    auth_level=func.AuthLevel.FUNCTION,
)
def management_enable_vm(req: func.HttpRequest) -> func.HttpResponse:
    """Explicitly clear permanent-disable and recovery containment state."""
    name = req.route_params.get("name", "")
    try:
        config = load_function_config()
        vm_cfg = _configured_vm(config, name)
        if vm_cfg is None:
            return _json_response({"error": f"Unknown VM {name!r}"}, 404)
        state = build_blob_state_store()
        state.bind_vm_key(name, vm_state_key(vm_cfg))
        state.update_vm_state(
            name,
            permanently_disabled=False,
            disabled_reason=None,
            **cleared_all_recovery_state(),
        )
        return _json_response(
            {
                "name": name,
                "state": _public_vm_state(state.get_vm_state(name)),
            }
        )
    except ConfigError as exc:
        log.error("Management API configuration error: %s", exc)
        return _json_response({"error": str(exc)}, 503)
    except StateStoreError as exc:
        return _state_store_error_response(exc)


@app.route(
    route="v1/vms/{name}/commands",
    methods=["POST"],
    auth_level=func.AuthLevel.FUNCTION,
)
def management_submit_command(req: func.HttpRequest) -> func.HttpResponse:
    """Queue a configured one-shot guest action for the monitor action owner."""
    name = req.route_params.get("name", "")
    try:
        config = load_function_config()
        vm_cfg = _configured_vm(config, name)
        if vm_cfg is None:
            return _json_response({"error": f"Unknown VM {name!r}"}, 404)
        try:
            body = req.get_json()
        except ValueError:
            return _json_response({"error": "Request body must be JSON"}, 400)
        if not isinstance(body, dict):
            return _json_response({"error": "Request body must be a JSON object"}, 400)
        unknown_fields = set(body) - {"action", "reason", "service"}
        if unknown_fields:
            return _json_response(
                {
                    "error": "Unknown command fields: "
                    + ", ".join(sorted(unknown_fields))
                },
                400,
            )
        action = body.get("action")
        reason = body.get("reason")
        idempotency_key = req.headers.get("Idempotency-Key")
        if not idempotency_key:
            return _json_response(
                {"error": "Idempotency-Key header is required"},
                400,
            )
        if action not in vm_cfg.get("allowed_guest_actions", []):
            return _json_response(
                {"error": f"Action {action!r} is not allowed for VM {name!r}"},
                400,
            )
        try:
            selected_service = command_service_name(
                action,
                body.get("service"),
                vm_cfg,
                config,
            )
        except ValueError as exc:
            return _json_response({"error": str(exc)}, 400)
        requested_at = datetime.now(timezone.utc)
        expires_at = requested_at + timedelta(
            seconds=int(config.get("global", {}).get("command_ttl_seconds", 3600))
        )
        record = build_blob_command_store().submit(
            name,
            action,
            vm_resource_id=azure_vm_resource_id(vm_cfg),
            service_name=selected_service,
            reason=reason,
            requested_at=requested_at.isoformat().replace("+00:00", "Z"),
            requested_by=_request_actor(req),
            expires_at=expires_at.isoformat().replace("+00:00", "Z"),
            idempotency_key=idempotency_key,
        )
        return _json_response(
            {
                "command": record,
                "takes_effect": "no later than the next timer invocation",
            },
            202,
        )
    except ConfigError as exc:
        log.error("Management API configuration error: %s", exc)
        return _json_response({"error": str(exc)}, 503)
    except CommandStoreError as exc:
        return _command_store_error_response(exc)


@app.route(
    route="v1/commands",
    methods=["GET"],
    auth_level=func.AuthLevel.FUNCTION,
)
def management_list_commands(req: func.HttpRequest) -> func.HttpResponse:
    """List recent command records, optionally filtered by configured VM name."""
    try:
        config = load_function_config()
        vm_name = req.params.get("vm") if req.params else None
        if vm_name and _configured_vm(config, vm_name) is None:
            return _json_response({"error": f"Unknown VM {vm_name!r}"}, 404)
        try:
            limit = int(req.params.get("limit", "100")) if req.params else 100
        except ValueError:
            return _json_response({"error": "limit must be an integer"}, 400)
        commands = build_blob_command_store().list(
            vm_name=vm_name,
            limit=limit,
        )
        return _json_response({"commands": commands})
    except ConfigError as exc:
        log.error("Management API configuration error: %s", exc)
        return _json_response({"error": str(exc)}, 503)
    except CommandStoreError as exc:
        return _command_store_error_response(exc)


@app.route(
    route="v1/commands/{command_id}",
    methods=["GET", "DELETE"],
    auth_level=func.AuthLevel.FUNCTION,
)
def management_command(req: func.HttpRequest) -> func.HttpResponse:
    """Return one command, or cancel it while it remains pending."""
    command_id = req.route_params.get("command_id", "")
    try:
        load_function_config()
        store = build_blob_command_store()
        if req.method == "DELETE":
            record = store.cancel(command_id, utc_now())
        else:
            record = store.get(command_id)
        return _json_response({"command": record})
    except ConfigError as exc:
        log.error("Management API configuration error: %s", exc)
        return _json_response({"error": str(exc)}, 503)
    except CommandStoreError as exc:
        return _command_store_error_response(exc)
