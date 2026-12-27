"""Suspend monitoring and deallocate VMs after verified empty queues."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import pwd
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coordination import (
    STATE_PATH,
    atomic_json,
    load_assignments,
    load_state,
    shared_lock,
    validate_name,
)
from file_control_store import FileControlStore
from provision_guest import PROOF
from service_config import canonical_service_name, monitored_services, vm_state_key

LOG = logging.getLogger("imago-queue-stop")
CONFIG = Path(os.environ.get("IMAGO_MONITOR_CONFIG", "/etc/imago-monitor/config.yaml"))
# Management API base of the Azure Function action owner, ending in /api.
FUNCTION_URL = os.environ.get("IMAGO_QUEUE_STOP_FUNCTION_URL", "").rstrip("/")
FUNCTION_AUTH_SCOPE = os.environ.get("IMAGO_QUEUE_STOP_ENTRA_SCOPE")
REASON = "Automatic shutdown after confirmed empty imago queue"
MIN_EMPTY_SECONDS = 300
# Local operator account that owns the Azure CLI sign-in and the probe SSH key.
OPERATOR = os.environ.get("IMAGO_QUEUE_STOP_ACCOUNT", "")
# Guests are reached as <ssh-user>@<vm-name lowercased>.<ssh-domain>:<ssh-port>.
SSH_USER = os.environ.get("IMAGO_QUEUE_STOP_SSH_USER", "") or OPERATOR
SSH_DOMAIN = os.environ.get("IMAGO_QUEUE_STOP_SSH_DOMAIN", "")
SSH_PORT = os.environ.get("IMAGO_QUEUE_STOP_SSH_PORT", "22")
# Default to <operator home>/.ssh/imago-queue-stop{,-known-hosts}.
SSH_KEY = (
    Path(os.environ["IMAGO_QUEUE_STOP_SSH_KEY"])
    if os.environ.get("IMAGO_QUEUE_STOP_SSH_KEY")
    else None
)
SSH_KNOWN_HOSTS = (
    Path(os.environ["IMAGO_QUEUE_STOP_KNOWN_HOSTS"])
    if os.environ.get("IMAGO_QUEUE_STOP_KNOWN_HOSTS")
    else None
)

# The guest's forced-command proof program. It runs Imago's own drain check
# through the installed service driver, which prints
# {"empty": bool, "instance_id": str} and exits non-zero when it cannot tell.
REMOTE_PROBE = """import os
os.execv('/usr/local/libexec/imago-service', ['imago-service', '--check-source-drained'])
"""


def operator_account() -> pwd.struct_passwd:
    if not OPERATOR:
        raise RuntimeError("IMAGO_QUEUE_STOP_ACCOUNT is not set")
    return pwd.getpwnam(OPERATOR)


def ssh_files() -> tuple[Path, Path]:
    if SSH_KEY is not None and SSH_KNOWN_HOSTS is not None:
        return SSH_KEY, SSH_KNOWN_HOSTS
    home = Path(operator_account().pw_dir) / ".ssh"
    return (
        SSH_KEY or home / "imago-queue-stop",
        SSH_KNOWN_HOSTS or home / "imago-queue-stop-known-hosts",
    )


def ssh_destination(name: str) -> str:
    if not SSH_USER or not SSH_DOMAIN:
        raise RuntimeError(
            "IMAGO_QUEUE_STOP_SSH_DOMAIN and an SSH user or account are required"
        )
    return f"{SSH_USER}@{name.lower()}.{SSH_DOMAIN}"


def run(command: list[str], *, timeout: int = 60, as_operator: bool = False) -> str:
    options: dict[str, Any] = {}
    if as_operator:
        account = operator_account()
        env = os.environ.copy()
        env.update(HOME=account.pw_dir, USER=account.pw_name, LOGNAME=account.pw_name)
        env.pop("AZURE_CONFIG_DIR", None)
        options = {
            "user": account.pw_uid,
            "group": account.pw_gid,
            "extra_groups": os.getgrouplist(account.pw_name, account.pw_gid),
            "env": env,
        }
    result = subprocess.run(
        command, text=True, capture_output=True, timeout=timeout, check=False, **options
    )
    if result.returncode:
        raise RuntimeError(
            f"command failed ({result.returncode}): {result.stderr[-500:]}"
        )
    return result.stdout.strip()


def probe(name: str) -> dict[str, Any] | None:
    validate_name(name)
    try:
        key_file, known_hosts = ssh_files()
        destination = ssh_destination(name)
    except (KeyError, RuntimeError) as exc:
        LOG.warning("[%s] queue check unavailable: %s", name, exc)
        return None
    command = [
        "ssh",
        "-i",
        str(key_file),
        "-p",
        str(SSH_PORT),
        "-o",
        "BatchMode=yes",
        "-o",
        "PasswordAuthentication=no",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        f"UserKnownHostsFile={known_hosts}",
        "-o",
        "ConnectTimeout=12",
        destination,
        f"/usr/bin/python3 {PROOF}",
    ]
    try:
        value = json.loads(run(command, timeout=40, as_operator=True))
        if not isinstance(value, dict) or type(value.get("empty")) is not bool:
            raise ValueError("invalid probe result")
        if not isinstance(value.get("instance_id"), str) or not value["instance_id"]:
            raise ValueError("missing probe instance id")
        return value
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        LOG.warning("[%s] queue check unavailable: %s", name, exc)
        return None


def function_request(
    key: str, suffix: str = "", body: dict[str, Any] | None = None
) -> Any:
    data = None if body is None else json.dumps(body).encode()
    if FUNCTION_AUTH_SCOPE:
        token = run(["az", "account", "get-access-token", "--scope", FUNCTION_AUTH_SCOPE,
                     "--query", "accessToken", "-o", "tsv"], timeout=30, as_operator=True)
        if not token:
            raise RuntimeError("Function Entra token is empty")
        headers = {"Authorization": "Bearer " + token}
    else:
        headers = {"x-functions-key": key}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        FUNCTION_URL + "/v1/vms" + suffix,
        data=data,
        headers=headers,
        method="GET" if data is None else "PUT",
    )
    with urllib.request.urlopen(request, timeout=25) as response:
        return json.load(response)


def automatic_shutdown(control: dict[str, Any]) -> bool:
    """Return whether a control is this policy's own suspended deallocation."""
    return (control["mode"] == "suspended" and control["reason"] == REASON
            and control["desired_power"] == "deallocated")


def additional_vms() -> frozenset[str]:
    """Return explicitly opted-in VM names, independent of service monitoring."""
    value = os.environ.get("IMAGO_QUEUE_STOP_ADDITIONAL_VMS", "")
    if not value.strip():
        return frozenset()
    return frozenset(validate_name(name.strip()) for name in value.split(","))


def function_inventory(key: str) -> dict[str, dict[str, Any]]:
    data = function_request(key)
    if not isinstance(data, dict) or not isinstance(data.get("vms"), list):
        raise TypeError("invalid Function inventory")
    inventory = {}
    seen = set()
    additional = additional_vms()
    for vm in data["vms"]:
        name = validate_name(vm.get("name"))
        if name in seen:
            raise ValueError(f"duplicate Function VM {name}")
        seen.add(name)
        if (automatic_shutdown(vm["control"])
                or vm["monitor_service"] and "imago" in vm["services"]
                or name in additional):
            inventory[name] = vm
    return inventory


def local_inventory(path: Path = CONFIG) -> dict[str, dict[str, Any]]:
    from monitor import load_config

    config = load_config(str(path))
    control_file = config["global"].get("control_file")
    if not control_file:
        raise RuntimeError("local monitor control_file is required for queue shutdown")
    controls = FileControlStore(control_file)
    inventory = {}
    additional = additional_vms()
    for vm in config["vms"]:
        name = validate_name(vm["name"])
        control = controls.get_vm_control(vm_state_key(vm))
        if control["mode"] != "managed" and not automatic_shutdown(control):
            continue
        names = [
            canonical_service_name(service["name"])
            for service in monitored_services(
                vm, control.get("service_overrides"), control.get("service_set_managed", False),
            )
        ]
        if "imago" in names or name in additional:
            inventory[name] = {**vm, "control": control}
    return inventory


def save(state: dict[str, Any]) -> None:
    atomic_json(STATE_PATH, state)


def process_local(name: str, record: dict[str, Any], state: dict[str, Any]) -> None:
    from control_store import ControlStoreConflictError
    from management import ManagementService
    from state_store import StateStore

    from monitor import load_config

    config = load_config(str(CONFIG))
    vm = next((item for item in config["vms"] if item["name"] == name), None)
    if vm is None:
        raise RuntimeError(f"local VM {name!r} is no longer configured")
    global_cfg = config["global"]
    control_path = global_cfg.get("control_file")
    if not control_path:
        raise RuntimeError("local monitor control_file is required for queue shutdown")
    controls = FileControlStore(control_path)
    key = vm_state_key(vm)
    service = ManagementService(config, controls, lambda: StateStore(global_cfg["state_file"]),
        owner="local", takes_effect="next poll")
    def current() -> dict[str, Any]:
        return controls.get_vm_control(key)
    def applied(control: dict[str, Any]) -> bool:
        state_vm = service.state.get_vm_state(key)
        return (state_vm["control_generation_applied"] == control["generation"]
                and state_vm["control_mode_applied"] == "suspended"
                and state_vm["last_power_state"] == "PowerState/deallocated")
    def request() -> dict[str, Any]:
        return service.set_control(name, {
            "mode": "suspended", "desired_power": "deallocated", "reason": REASON,
            "expected_generation": record["previous_generation"],
        }, "queue-stop")["control"]
    try:
        _shutdown_decision(name, record, state, current, applied, request)
    except ControlStoreConflictError:
        LOG.warning("[%s] control changed concurrently; preserving reservation for recheck", name)


def process_function(
    name: str,
    record: dict[str, Any],
    state: dict[str, Any],
    key: str,
    inventory: dict[str, dict[str, Any]],
) -> None:
    vm = inventory.get(name)
    if vm is None:
        LOG.warning(
            "[%s] no longer in Function inventory; preserving reservation", name
        )
        return
    def latest() -> dict[str, Any]:
        found = function_inventory(key).get(name)
        if found is None:
            raise RuntimeError("VM disappeared from Function inventory")
        return found
    def current() -> dict[str, Any]:
        return latest()["control"]
    def applied(control: dict[str, Any]) -> bool:
        runtime = latest()["state"]
        return (runtime["control_generation_applied"] == control["generation"]
                and runtime["control_mode_applied"] == "suspended"
                and runtime["last_power_state"] == "PowerState/deallocated")
    def request() -> dict[str, Any]:
        from urllib.parse import quote
        return function_request(key, "/" + quote(name, safe="") + "/control", {
            "mode": "suspended", "desired_power": "deallocated", "reason": REASON,
            "expected_generation": record["previous_generation"],
        })["control"]
    _shutdown_decision(name, record, state, current, applied, request)


def _shutdown_decision(name: str, record: dict[str, Any], state: dict[str, Any],
                       current: Any, applied: Any, request: Any) -> None:
    control = current()
    if automatic_shutdown(control):
        if record.get("generation") not in (None, control["generation"]):
            state["records"].pop(name)
            state["observations"].pop(name, None)
            save(state)
            return
        record["generation"] = control["generation"]
        record["phase"] = "requested"
        save(state)
        if applied(control):
            record["phase"] = "retired"
            save(state)
            LOG.info("[%s] action owner confirmed deallocation", name)
        return
    if (control["mode"] != "managed"
            or control["generation"] != record["previous_generation"]):
        state["records"].pop(name)
        state["observations"].pop(name, None)
        save(state)
        LOG.warning("[%s] operator control changed; no shutdown requested", name)
        return
    check = probe(name)
    if check is None:
        return
    if not check["empty"]:
        state["records"].pop(name)
        state["observations"].pop(name, None)
        save(state)
        LOG.info("[%s] work appeared; monitoring retained", name)
        return
    latest = current()
    if (latest["mode"] != "managed"
            or latest["generation"] != record["previous_generation"]):
        state["records"].pop(name)
        state["observations"].pop(name, None)
        save(state)
        LOG.warning("[%s] operator control changed; no shutdown requested", name)
        return
    try:
        control = request()
    except urllib.error.HTTPError as exc:
        if exc.code != 409:
            raise
        LOG.warning("[%s] control changed concurrently; preserving reservation for recheck", name)
        return
    if not automatic_shutdown(control):
        raise RuntimeError("Action owner did not confirm suspended deallocation")
    record["phase"] = "requested"
    record["generation"] = control["generation"]
    save(state)
    LOG.info("[%s] deallocation requested from action owner", name)


def cycle(key: str, *, now: float | None = None) -> None:
    now = time.time() if now is None else now
    state = load_state()
    assignments = load_assignments()
    local = local_inventory()
    function = function_inventory(key)  # Unknown control plane means no changes.
    overlap = set(local) & set(function)
    if overlap:
        LOG.error("VMs in both monitors are skipped: %s", ", ".join(sorted(overlap)))
    # An operator may explicitly put a stopped VM back under monitoring.
    for name, record in list(state["records"].items()):
        if record.get("phase") != "retired":
            continue
        owner = {"local": local, "function": function}.get(record.get("kind"), {})
        if name in owner:
            control = owner[name]["control"]
            if control["mode"] == "managed" and control["generation"] > record.get("generation", 0):
                state["records"].pop(name)
                state["observations"].pop(name, None)
    save(state)
    # Resume durable work after interruption before considering new candidates.
    for name, record in list(state["records"].items()):
        if name in overlap or record.get("phase") == "retired":
            continue
        try:
            if record.get("kind") == "local":
                process_local(name, record, state)
            elif record.get("kind") == "function":
                process_function(name, record, state, key, function)
            else:
                raise ValueError("invalid reservation kind")
        except Exception as exc:  # noqa: BLE001 - isolate failure to this VM
            LOG.error("[%s] pending shutdown will be retried: %s", name, exc)
    candidates = {}
    for name, vm in local.items():
        if (name not in overlap and name not in state["records"]
                and vm["control"]["mode"] == "managed"):
            candidates[name] = ("local", vm)
    for name, vm in function.items():
        if (
            name not in overlap
            and name not in state["records"]
            and vm["control"]["mode"] == "managed"
            and not vm["state"]["recovery_lockout"]
            and not vm["state"]["permanently_disabled"]
        ):
            candidates[name] = ("function", vm)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        probes = dict(zip(candidates, pool.map(probe, candidates)))
    for name, (kind, vm) in candidates.items():
        result = probes[name]
        if result is None or not result["empty"]:
            state["observations"].pop(name, None)
            continue
        previous = state["observations"].get(name)
        last_assignment = assignments.get(name, 0)
        if (
            not previous
            or previous.get("instance_id") != result["instance_id"]
            or last_assignment > previous.get("since", 0)
            or now - last_assignment < MIN_EMPTY_SECONDS
        ):
            state["observations"][name] = {
                "since": now,
                "instance_id": result["instance_id"],
            }
            LOG.info("[%s] empty queue observed; awaiting confirmation", name)
            continue
        if now - previous.get("since", now) < MIN_EMPTY_SECONDS:
            continue
        record = {
            "name": name,
            "kind": kind,
            "phase": "reserved",
            "previous_generation": vm["control"]["generation"],
        }
        state["records"][name] = record
        state["observations"].pop(name, None)
        save(state)  # Block scheduled distribution before changing monitoring.
        try:
            if kind == "local":
                process_local(name, record, state)
            else:
                process_function(name, record, state, key, function)
        except Exception as exc:  # noqa: BLE001 - preserve reservation and retry
            LOG.error("[%s] shutdown reservation retained for retry: %s", name, exc)
    save(state)


def main() -> int:
    global FUNCTION_AUTH_SCOPE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--credential", type=Path)
    parser.add_argument("--entra-scope", default=FUNCTION_AUTH_SCOPE)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    FUNCTION_AUTH_SCOPE = args.entra_scope
    key = args.credential.read_text(encoding="utf-8").strip() if args.credential else ""
    if not key and not FUNCTION_AUTH_SCOPE:
        raise ValueError("Function credential or Entra scope is required")
    if not FUNCTION_URL.startswith("https://"):
        raise ValueError("IMAGO_QUEUE_STOP_FUNCTION_URL must be an HTTPS URL")
    operator_account()
    ssh_destination("probe")
    try:
        with shared_lock(blocking=False):
            cycle(key)
    except BlockingIOError:
        LOG.info("Prompt distributor is active; retry on the next timer")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
