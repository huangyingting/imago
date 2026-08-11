"""Azure Functions timer entry point for one krea2-monitor poll cycle."""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict

import azure.functions as func

from azure_client import TenantCredentialCache, build_credential
from blob_state_store import BlobStateStore
from monitor import ConfigError, run_once, validate_config

log = logging.getLogger("krea2monitor.function")

app = func.FunctionApp()
_CREDENTIAL_CACHE = TenantCredentialCache()


def load_function_config() -> Dict[str, Any]:
    raw_config = os.environ.get("KREA2_MONITOR_CONFIG_JSON")
    if not raw_config:
        raise ConfigError("KREA2_MONITOR_CONFIG_JSON is not set")
    try:
        config = json.loads(raw_config)
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"KREA2_MONITOR_CONFIG_JSON contains invalid JSON: {exc}"
        ) from exc
    return validate_config(config)


def build_blob_state_store() -> BlobStateStore:
    account_url = os.environ.get("KREA2_STATE_ACCOUNT_URL")
    container_name = os.environ.get("KREA2_STATE_CONTAINER", "monitor-state")
    blob_name = os.environ.get("KREA2_STATE_BLOB", "state.json")
    if not account_url:
        raise ConfigError("KREA2_STATE_ACCOUNT_URL is not set")

    credential_config: Dict[str, str] = {"auth_type": "managed_identity"}
    client_id = os.environ.get("KREA2_MANAGED_IDENTITY_CLIENT_ID")
    if client_id:
        credential_config["client_id"] = client_id

    return BlobStateStore(
        account_url=account_url,
        container_name=container_name,
        blob_name=blob_name,
        credential=build_credential("function-state", credential_config),
    )


@app.timer_trigger(
    schedule="%KREA2_MONITOR_SCHEDULE%",
    arg_name="timer",
    run_on_startup=False,
    use_monitor=True,
)
def monitor_timer(timer: func.TimerRequest) -> None:
    if timer.past_due:
        log.warning("Timer invocation is past due")

    config = load_function_config()
    state = build_blob_state_store()
    log.info("Starting scheduled krea2-monitor cycle")
    run_once(config, _CREDENTIAL_CACHE, state)
    log.info("Scheduled krea2-monitor cycle completed")
