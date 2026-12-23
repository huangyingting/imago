"""Suspend monitoring and deallocate VMs after verified empty queues."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import datetime as dt
import json
import logging
import os
import pwd
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import yaml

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
from service_config import canonical_service_name, monitored_services, vm_state_key

LOG = logging.getLogger("imago-queue-stop")
CONFIG = Path(os.environ.get("IMAGO_MONITOR_CONFIG", "/etc/imago-monitor/config.yaml"))
FUNCTION_URL = "https://<function-app>.azurewebsites.net/api/v1/vms"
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

# A status response can lag behind files just copied to the source directory.
# For a prospective shutdown, require the live source index and all current
# prompt files to agree, then re-read both APIs after the filesystem scan.
REMOTE_PROBE = r"""import hashlib,json,os,sqlite3,sys,tomllib,urllib.request
from pathlib import Path
BASE='http://127.0.0.1:8787'
def get(path):
 with urllib.request.urlopen(BASE+path,timeout=8) as r:return json.load(r)
def valid(s,j):
 q=s.get('queue',{});c=j.get('counts',{});current=s.get('current') or {}
 if s.get('mode')!='source' or s.get('ready') is not True:raise ValueError('source service not ready')
 if not isinstance(s.get('instance_id'),str) or not s['instance_id']:raise ValueError('instance id missing')
 for value in (q.get('pending'),c.get('queued'),c.get('running')):
  if type(value) is not int or value<0:raise ValueError('invalid queue count')
 return q['pending']==0 and c['queued']==0 and c['running']==0 and current.get('source') not in ('file','submitted')
s=get('/v1/status');j=get('/v1/jobs?limit=1')
if not valid(s,j):
 print(json.dumps({'empty':False,'instance_id':s['instance_id']}));sys.exit(0)
with open('/data/imago/imago.toml','rb') as f:cfg=tomllib.load(f)
if cfg.get('sources')!=['/data/imago/prompts/**/*.txt']:raise ValueError('unsupported source configuration')
c=sqlite3.connect('file:/data/imago/state/.imago-source-queue.sqlite3?mode=ro',uri=True,timeout=10)
sid=hashlib.blake2b(json.dumps({'sources':cfg['sources']},sort_keys=True,ensure_ascii=False).encode(),digest_size=16).hexdigest().upper()
rows=c.execute('SELECT path,device,inode,size,mtime_ns FROM source_files WHERE active=1 AND hex(source_id)=?',(sid,)).fetchall()
indexed={p:(dev,ino,size,mtime) for p,dev,ino,size,mtime in rows}
if len(indexed)!=len(rows):raise ValueError('duplicate indexed paths')
pending=c.execute('SELECT COALESCE(SUM(q.pending),0) FROM source_prompts q JOIN source_files f ON f.file_id=q.file_id AND f.source_id=q.source_id WHERE q.active=1 AND f.active=1 AND hex(q.source_id)=?',(sid,)).fetchone()[0]
if pending!=0:raise ValueError('source index is not empty')
actual={}
for f in Path('/data/imago/prompts').rglob('*.txt'):
 if f.is_file():
  p=str(f.resolve());st=f.stat();actual[p]=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)
if actual!=indexed:raise ValueError('prompt files not fully indexed or changed')
s2=get('/v1/status');j2=get('/v1/jobs?limit=1')
if s2.get('instance_id')!=s.get('instance_id') or not valid(s2,j2):raise ValueError('queue changed during validation')
print(json.dumps({'empty':True,'instance_id':s2['instance_id']}))"""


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
        "/usr/bin/python3 /usr/local/libexec/imago-queue-stop-proof-v1",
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
        FUNCTION_URL + suffix,
        data=data,
        headers=headers,
        method="GET" if data is None else "PUT",
    )
    with urllib.request.urlopen(request, timeout=25) as response:
        return json.load(response)


def function_inventory(key: str) -> dict[str, dict[str, Any]]:
    data = function_request(key)
    if not isinstance(data, dict) or not isinstance(data.get("vms"), list):
        raise TypeError("invalid Function inventory")
    inventory = {}
    seen = set()
    for vm in data["vms"]:
        name = validate_name(vm.get("name"))
        if name in seen:
            raise ValueError(f"duplicate Function VM {name}")
        seen.add(name)
        control = vm.get("control") or {}
        automatic = (control.get("mode") == "suspended" and control.get("reason") == REASON
                     and control.get("desired_power") == "deallocated")
        if automatic or vm.get("monitor_service", True) and "imago" in (
            vm.get("services") or []
        ):
            inventory[name] = vm
    return inventory


def local_inventory(path: Path = CONFIG) -> dict[str, dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict) or not isinstance(config.get("vms"), list):
        raise TypeError("invalid local monitor configuration")
    global_cfg = config.get("global", {})
    control_file = global_cfg.get("control_file")
    controls = FileControlStore(control_file) if control_file else None
    inventory = {}
    seen = set()
    for vm in config["vms"]:
        name = validate_name(vm.get("name"))
        if name in seen:
            raise ValueError(f"duplicate local VM {name}")
        seen.add(name)
        if controls is not None:
            control = controls.get_vm_control(vm_state_key(vm))
        else:
            control = {}
        if control.get("mode", "managed") != "managed" and not (
            control.get("mode") == "suspended" and control.get("reason") == REASON
            and control.get("desired_power") == "deallocated"
        ):
            continue
        names = [
            canonical_service_name(service["name"])
            for service in monitored_services(
                vm, control.get("service_overrides"), control.get("service_set_managed", False),
            )
        ]
        if "imago" in names:
            inventory[name] = {**vm, "control": control} if controls is not None else vm
    return inventory


def vm_block(text: str, name: str) -> str:
    validate_name(name)
    pattern = r"(?ms)^  - name: " + re.escape(name) + r"\s*\n.*?(?=^  - name: |^\S|\Z)"
    found = re.findall(pattern, text)
    if len(found) != 1:
        raise ValueError(f"cannot safely isolate {name} configuration")
    return found[0]


def config_without_vm(text: str, name: str) -> tuple[str, str]:
    old = yaml.safe_load(text)
    block = vm_block(text, name)
    candidate = text.replace(block, "", 1)
    expected = copy.deepcopy(old)
    expected["vms"] = [vm for vm in old["vms"] if vm.get("name") != name]
    if (
        len(expected["vms"]) != len(old["vms"]) - 1
        or yaml.safe_load(candidate) != expected
    ):
        raise ValueError("monitor config removal would change other settings")
    return candidate, block


def config_with_vm(text: str, name: str, block: str) -> str:
    old = yaml.safe_load(text)
    if any(vm.get("name") == name for vm in old["vms"]):
        return text
    match = re.search(r"(?m)^vms:\s*\n", text)
    if not match:
        raise ValueError("monitor config has no VM list")
    next_top = re.search(r"(?m)^\S", text[match.end() :])
    end = match.end() + next_top.start() if next_top else len(text)
    candidate = text[:end].rstrip() + "\n" + block.rstrip() + "\n" + text[end:]
    new = yaml.safe_load(candidate)
    expected = copy.deepcopy(old)
    expected["vms"].append(yaml.safe_load("vms:\n" + block)["vms"][0])
    if new != expected or expected["vms"][-1].get("name") != name:
        raise ValueError("monitor config restoration would change other settings")
    return candidate


def replace_config(new: str, old: str) -> str:
    # The installed validator covers the actual daemon's schema.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from monitor import load_config

    st = CONFIG.stat()
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%S%fZ")
    backup = str(CONFIG) + ".backup-" + stamp + "-queue-stop"
    shutil.copy2(CONFIG, backup)

    def install(candidate: str, expected: str) -> None:
        fd, tmp = tempfile.mkstemp(prefix=".queue-stop-", dir=CONFIG.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(candidate)
                fh.flush()
                os.fsync(fh.fileno())
                os.fchmod(fh.fileno(), st.st_mode & 0o7777)
                os.fchown(fh.fileno(), st.st_uid, st.st_gid)
            load_config(tmp)
            if CONFIG.read_text(encoding="utf-8") != expected:
                raise RuntimeError("monitor configuration changed concurrently")
            os.replace(tmp, CONFIG)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    install(new, old)
    try:
        run(["systemctl", "restart", "imago-monitor.service"], timeout=120)
        run(["systemctl", "is-active", "--quiet", "imago-monitor.service"], timeout=10)
    except Exception:
        # Never overwrite an unrelated concurrent edit while rolling back.
        if CONFIG.read_text(encoding="utf-8") == new:
            install(old, new)
            subprocess.run(
                ["systemctl", "restart", "imago-monitor.service"],
                check=False,
                timeout=120,
            )
        raise
    return backup


def remove_local(name: str) -> tuple[str, str]:
    text = CONFIG.read_text(encoding="utf-8")
    new, block = config_without_vm(text, name)
    return replace_config(new, text), block


def restore_local(name: str, block: str) -> None:
    text = CONFIG.read_text(encoding="utf-8")
    new = config_with_vm(text, name, block)
    if new != text:
        replace_config(new, text)


def power_state(record: dict[str, Any]) -> str | None:
    cmd = [
        "az",
        "vm",
        "get-instance-view",
        "--subscription",
        record["subscription_id"],
        "--resource-group",
        record["resource_group"],
        "--name",
        record["vm_name"],
        "--query",
        "instanceView.statuses[?starts_with(code, 'PowerState/')].code | [0]",
        "-o",
        "tsv",
    ]
    try:
        value = run(cmd, timeout=45, as_operator=True)
        return value if value.startswith("PowerState/") else None
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        LOG.warning("[%s] Azure power check unavailable: %s", record["name"], exc)
        return None


def deallocate(record: dict[str, Any]) -> None:
    cmd = [
        "az",
        "vm",
        "deallocate",
        "--subscription",
        record["subscription_id"],
        "--resource-group",
        record["resource_group"],
        "--name",
        record["vm_name"],
        "--no-wait",
    ]
    run(cmd, timeout=60, as_operator=True)


def save(state: dict[str, Any]) -> None:
    atomic_json(STATE_PATH, state)


def local_record(name: str, vm: dict[str, Any], block: str) -> dict[str, Any]:
    return {
        "name": name,
        "kind": "local",
        "phase": "reserved",
        "block": block,
        "subscription_id": vm["subscription_id"],
        "resource_group": vm["resource_group"],
        "vm_name": vm["vm_name"],
        "last_request_at": 0,
    }


def process_local(
    name: str, record: dict[str, Any], state: dict[str, Any], local: dict[str, Any]
) -> None:
    from control_store import ControlStoreConflictError
    from file_control_store import FileControlStore
    from management import ManagementService
    from service_config import vm_state_key
    from state_store import StateStore

    from monitor import load_config

    config = load_config(str(CONFIG))
    vm = next((item for item in config["vms"] if item["name"] == name), None)
    if vm is None:
        raise RuntimeError(f"local VM {name!r} is no longer configured")
    global_cfg = config.get("global", {})
    control_path = global_cfg.get("control_file")
    if not control_path:
        raise RuntimeError("local monitor control_file is required for queue shutdown")
    controls = FileControlStore(control_path)
    key = vm_state_key(vm)
    service = ManagementService(config, controls, lambda: StateStore(
        global_cfg.get("state_file", "/var/lib/imago-monitor/state.json")),
        owner="local", takes_effect="next poll")
    def current() -> dict[str, Any]:
        return controls.get_vm_control(key)
    def applied(control: dict[str, Any]) -> bool:
        state_vm = service.state.get_vm_state(key)
        return (state_vm.get("control_generation_applied") == control.get("generation")
                and state_vm.get("control_mode_applied") == "suspended"
                and state_vm.get("last_power_state") == "PowerState/deallocated")
    def request() -> dict[str, Any]:
        return service.set_control(name, {
            "mode": "suspended", "desired_power": "deallocated", "reason": REASON,
            "expected_generation": record["previous_generation"],
        }, "queue-stop")["control"]
    record.setdefault("previous_generation", current().get("generation", 0))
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
    def current() -> dict[str, Any]:
        latest = function_inventory(key).get(name)
        if latest is None:
            raise RuntimeError("VM disappeared from Function inventory")
        return latest.get("control") or {}
    def applied(control: dict[str, Any]) -> bool:
        latest = function_inventory(key).get(name) or {}
        runtime = latest.get("state") or {}
        return (runtime.get("control_generation_applied") == control.get("generation")
                and runtime.get("control_mode_applied") == "suspended"
                and runtime.get("last_power_state") == "PowerState/deallocated")
    def request() -> dict[str, Any]:
        from urllib.parse import quote
        result = function_request(key, "/" + quote(name, safe="") + "/control", {
            "mode": "suspended", "desired_power": "deallocated", "reason": REASON,
            "expected_generation": record["previous_generation"],
        })
        return result.get("control") or {}
    record.setdefault("previous_generation", (vm.get("control") or {}).get("generation", 0))
    _shutdown_decision(name, record, state, current, applied, request)


def _shutdown_decision(name: str, record: dict[str, Any], state: dict[str, Any],
                       current: Any, applied: Any, request: Any) -> None:
    control = current()
    auto = (control.get("mode") == "suspended" and control.get("reason") == REASON
            and control.get("desired_power") == "deallocated")
    if auto:
        if record.get("generation") not in (None, control.get("generation")):
            state["records"].pop(name)
            state["observations"].pop(name, None)
            save(state)
            return
        record["generation"] = control.get("generation")
        record["phase"] = "requested"
        save(state)
        if applied(control):
            record["phase"] = "retired"
            save(state)
            LOG.info("[%s] action owner confirmed deallocation", name)
        return
    if (control.get("mode") != "managed"
            or control.get("generation") != record["previous_generation"]):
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
    if (latest.get("mode") != "managed"
            or latest.get("generation") != record["previous_generation"]):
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
    if (control.get("mode") != "suspended" or control.get("desired_power") != "deallocated"
            or control.get("reason") != REASON):
        raise RuntimeError("Action owner did not confirm suspended deallocation")
    record["phase"] = "requested"
    record["generation"] = control.get("generation")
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
        if record.get("kind") == "local" and name in local:
            control = local[name].get("control") or {}
            if "control" not in local[name] or (control.get("mode", "managed") == "managed" and control.get(
                "generation", 0
            ) > record.get("generation", 0)):
                state["records"].pop(name)
                state["observations"].pop(name, None)
        elif record.get("kind") == "function" and name in function:
            control = function[name].get("control") or {}
            if control.get("mode") == "managed" and control.get(
                "generation", 0
            ) > record.get("generation", 0):
                state["records"].pop(name)
                state["observations"].pop(name, None)
    save(state)
    # Resume durable work after interruption before considering new candidates.
    for name, record in list(state["records"].items()):
        if name in overlap or record.get("phase") == "retired":
            continue
        try:
            if record.get("kind") == "local":
                process_local(name, record, state, local)
            elif record.get("kind") == "function":
                process_function(name, record, state, key, function)
            else:
                raise ValueError("invalid reservation kind")
        except Exception as exc:  # noqa: BLE001 - isolate failure to this VM
            LOG.error("[%s] pending shutdown will be retried: %s", name, exc)
    candidates = {}
    for name, vm in local.items():
        control = vm.get("control") or {}
        if (name not in overlap and name not in state["records"]
                and control.get("mode", "managed") == "managed"):
            candidates[name] = ("local", vm)
    for name, vm in function.items():
        control = vm.get("control") or {}
        st = vm.get("state") or {}
        if (
            name not in overlap
            and name not in state["records"]
            and control.get("mode") == "managed"
            and not st.get("recovery_lockout")
            and not st.get("permanently_disabled")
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
        if kind == "local":
            record = local_record(name, vm, "")
            record["previous_generation"] = (vm.get("control") or {}).get("generation", 0)
        else:
            record = {
                "name": name,
                "kind": "function",
                "phase": "reserved",
                "previous_generation": (vm.get("control") or {}).get("generation", 0),
            }
        state["records"][name] = record
        state["observations"].pop(name, None)
        save(state)  # Block scheduled distribution before changing monitoring.
        try:
            if kind == "local":
                process_local(name, record, state, local)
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
