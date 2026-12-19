#!/usr/bin/env python3
"""Install the unified gateway into the existing local krea2 monitor, with rollback."""

from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import os
import pwd
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
INSTALL = Path("/opt/krea2-monitor")
CONFIG = Path("/etc/krea2-monitor/config.yaml")
CONTROL = Path("/var/lib/krea2-monitor/unified-control.json")
LOCK = Path("/var/lib/krea2-queue-stop/coordination.lock")
QUEUE_STATE = Path("/var/lib/krea2-queue-stop/state.json")
UNIT = Path("/etc/systemd/system/unified-monitor-gateway.service")
CREDENTIAL = "/etc/krea2-monitor/queue-stop-function-key.cred"
PYTHON = str(INSTALL / "venv/bin/python")
SOCKET = "/run/unified-monitor-gateway/control.sock"
FUNCTION = "https://<function-app>.azurewebsites.net/api"


def run(command: list[str], **kwargs):
    return subprocess.run(command, check=True, text=True, **kwargs)


def candidate_config(original: str, control_path: str) -> str:
    old = yaml.safe_load(original)
    if not isinstance(old, dict) or not isinstance(old.get("global"), dict):
        raise ValueError("Invalid local monitor config")
    if "control_file" in old["global"]:
        raise ValueError("Local control_file already configured; refusing to overwrite")
    if original.count("global:\n") != 1:
        raise ValueError("Cannot safely isolate global configuration")
    candidate = original.replace(
        "global:\n", "global:\n  control_file: " + control_path + "\n", 1
    )
    expected = yaml.safe_load(original)
    expected["global"]["control_file"] = control_path
    if yaml.safe_load(candidate) != expected:
        raise ValueError("Unexpected local config changes")
    return candidate


def upgrade_config(original: str, control_path: str) -> str:
    config = yaml.safe_load(original)
    if not isinstance(config, dict) or not isinstance(config.get("global"), dict):
        raise ValueError("Invalid local monitor config")
    if config["global"].get("control_file") != control_path:
        raise ValueError("Local control_file does not match the installed unified control path")
    return original


def atomic_install(
    source: Path, destination: Path, old_stat: os.stat_result | None
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(
        prefix="." + destination.name + "-", dir=destination.parent
    )
    try:
        with os.fdopen(fd, "wb") as out, source.open("rb") as src:
            shutil.copyfileobj(src, out)
            owner = old_stat or INSTALL.stat()
            os.fchmod(
                out.fileno(), stat.S_IMODE(old_stat.st_mode) if old_stat else 0o644
            )
            os.fchown(out.fileno(), owner.st_uid, owner.st_gid)
            out.flush()
            os.fsync(out.fileno())
        os.replace(name, destination)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def wait_for_socket(path: Path, timeout: float = 30) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_socket():
            return
        time.sleep(0.2)
    raise TimeoutError(f"Gateway socket did not become ready: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply", action="store_true", help="Install after read-only preflight"
    )
    parser.add_argument("--upgrade", action="store_true", help="Upgrade an existing unified installation")
    parser.add_argument("--skip-remote-preflight", action="store_true",
                        help="Upgrade without remote inventory when DNS/network is unavailable")
    args = parser.parse_args()
    if os.geteuid() != 0:
        raise SystemExit("Run this installer as root")
    if args.skip_remote_preflight and not args.upgrade:
        raise SystemExit("--skip-remote-preflight requires --upgrade")
    lock_fd = os.open(LOCK, os.O_RDWR | os.O_NOFOLLOW)
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    try:
        queue = json.loads(QUEUE_STATE.read_text())
        if queue.get("version") != 1 or not isinstance(queue.get("records"), dict):
            raise RuntimeError("Invalid queue-stop state")
        if any(
            record.get("phase") != "retired" for record in queue["records"].values()
        ):
            raise RuntimeError("A queue shutdown reservation is in progress")
        run(["systemctl", "is-active", "--quiet", "krea2-monitor.service"])
        if args.upgrade:
            if not UNIT.is_file() or UNIT.is_symlink() or not CONTROL.is_file() or CONTROL.is_symlink():
                raise RuntimeError("An existing unified installation is required for upgrade")
        elif UNIT.exists() or UNIT.is_symlink() or CONTROL.exists() or CONTROL.is_symlink():
            raise RuntimeError(
                "Gateway unit or control file already exists; refusing to replace"
            )
        if CONFIG.is_symlink():
            raise RuntimeError("Refusing to replace a symlinked monitor config")
        original = CONFIG.read_text(encoding="utf-8")
        candidate = upgrade_config(original, str(CONTROL)) if args.upgrade else candidate_config(original, str(CONTROL))
        with tempfile.TemporaryDirectory(
            prefix="krea2-unified-", dir="/var/tmp"
        ) as temp:
            stage = Path(temp) / "stage"
            run(
                [
                    PYTHON,
                    str(ROOT / "infra/package_legacy_local.py"),
                    str(stage),
                    "--legacy-watcher",
                    str(INSTALL / "queue_stop/watch.py"),
                ]
            )
            shutil.copy2(
                INSTALL / "queue_stop/coordination.py",
                stage / "queue_stop/coordination.py",
            )
            run([PYTHON, "-m", "compileall", "-q", str(stage)])
            preview_control = stage / "preview-control.json"
            preview_control.write_text('{"schema_version":1,"vms":{}}')
            preview = stage / "preview-config.yaml"
            preview.write_text(candidate.replace(str(CONTROL), str(preview_control), 1))
            # Keep the Function key only in a pipe to the preflight process.
            key = b"" if args.skip_remote_preflight else subprocess.run(
                ["systemd-creds", "decrypt", "--name=monitor-api-key", CREDENTIAL, "-"],
                check=True, capture_output=True,
            ).stdout
            preflight = """import json,os,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from unified_gateway import UnifiedMonitor
fd=os.memfd_create('monitor-key');os.write(fd,sys.stdin.buffer.read())
app=UnifiedMonitor(sys.argv[2],sys.argv[3],f'/proc/self/fd/{fd}',sys.argv[4],sys.argv[5])
if sys.argv[6] == 'local':
 items=app._service(app._config()).list_vms()['vms']
 print('Unified local preflight: %d VMs; remote inventory not checked' % len(items))
else:
 items=app.list_vms()['vms']
 if any(v['ownership_conflict'] for v in items):raise SystemExit('Conflicting VM owners')
 cloud=[v for v in items if v['name']=='VM08' and v['owner']=='function']
 if len(cloud)!=1 or 'configured_services' not in cloud[0]:raise SystemExit('Existing Function does not yet expose the new service controls')
 print('Unified preflight: %d VMs; no ownership conflicts; Function route version present' % len(items))
os.close(fd)
"""
            result = subprocess.run(
                [
                    PYTHON,
                    "-c",
                    preflight,
                    str(stage),
                    str(preview),
                    FUNCTION,
                    str(LOCK),
                    str(QUEUE_STATE),
                    "local" if args.skip_remote_preflight else "remote",
                ],
                input=key,
                capture_output=True,
            )
            if result.returncode:
                raise RuntimeError(
                    "Unified preflight failed: "
                    + result.stderr.decode(errors="replace")[-600:]
                )
            print(result.stdout.decode().strip(), flush=True)
            run(
                [
                    "systemd-analyze",
                    "verify",
                    str(ROOT / "systemd/unified-monitor-gateway.service"),
                ],
                stdout=subprocess.DEVNULL,
            )
            if not args.apply:
                print("Read-only preflight completed; use --apply to " + ("upgrade" if args.upgrade else "install"))
                return
            if CONFIG.read_text(encoding="utf-8") != original:
                raise RuntimeError("Local monitor config changed during preflight")
            timestamp = datetime.datetime.now(datetime.timezone.utc).strftime(
                "%Y%m%dT%H%M%SZ"
            )
            backup = Path("/var/backups/krea2-monitor") / ("unified-" + timestamp)
            backup.mkdir(parents=True, mode=0o700)
            rel_files = [
                p.relative_to(stage)
                for p in stage.iterdir()
                if p.is_file()
                and p.suffix == ".py"
                and p.name != "preview-control.json"
            ]
            rel_files += [Path("hooks/__init__.py"), Path("queue_stop/watch.py")]
            originals = {}
            for relative in rel_files:
                target = INSTALL / relative
                if target.is_symlink():
                    raise RuntimeError(f"Refusing to replace symlink: {target}")
                if target.exists():
                    st = target.stat()
                    saved = backup / relative
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(target, saved)
                    originals[str(relative)] = (st.st_mode, st.st_uid, st.st_gid)
                else:
                    originals[str(relative)] = None
            config_stat = CONFIG.stat()
            shutil.copy2(CONFIG, backup / "config.yaml")
            if args.upgrade:
                shutil.copy2(UNIT, backup / "gateway.service")
            (backup / "manifest.json").write_text(json.dumps(originals, indent=2))
            stopped = False
            unit_installed = False
            control_created = False
            try:
                stopped = True
                if args.upgrade:
                    run(["systemctl", "stop", "unified-monitor-gateway.service"])
                run(["systemctl", "stop", "krea2-monitor.service"])
                if CONFIG.read_text(encoding="utf-8") != original:
                    raise RuntimeError(
                        "Local monitor config changed before installation"
                    )
                if not args.upgrade:
                    account = pwd.getpwnam("krea2monitor")
                    fd = os.open(
                        CONTROL, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
                    )
                    control_created = True
                    with os.fdopen(fd, "w") as f:
                        os.fchown(f.fileno(), account.pw_uid, account.pw_gid)
                        f.write('{"schema_version":1,"vms":{}}\n')
                        f.flush()
                        os.fsync(f.fileno())
                for relative in rel_files:
                    target = INSTALL / relative
                    old_stat = target.stat() if target.exists() else None
                    atomic_install(stage / relative, target, old_stat)
                if not args.upgrade:
                    config_source = stage / "final-config.yaml"
                    config_source.write_text(candidate)
                    atomic_install(config_source, CONFIG, config_stat)
                unit_source = ROOT / "systemd/unified-monitor-gateway.service"
                unit_installed = True
                atomic_install(unit_source, UNIT, UNIT.stat() if args.upgrade else None)
                os.chown(UNIT, 0, 0)
                run(["systemctl", "daemon-reload"])
                run(["systemctl", "start", "krea2-monitor.service"])
                run(["systemctl", "start", "unified-monitor-gateway.service"])
                run(["systemctl", "is-active", "--quiet", "krea2-monitor.service"])
                run(
                    [
                        "systemctl",
                        "is-active",
                        "--quiet",
                        "unified-monitor-gateway.service",
                    ]
                )
                wait_for_socket(Path(SOCKET))
                if args.skip_remote_preflight:
                    check = subprocess.run(
                        ["sudo", "-n", "-u", "azureuser", PYTHON, "-c",
                         "import socket,sys; s=socket.socket(socket.AF_UNIX); s.connect(sys.argv[1]); s.sendall(b'GET /v1/invalid HTTP/1.0\\r\\n\\r\\n'); response=s.recv(1024); assert b' 404 ' in response, response",
                         SOCKET],
                        capture_output=True, text=True,
                    )
                    if check.returncode:
                        raise RuntimeError("Gateway socket did not respond: " + (check.stderr or check.stdout)[-500:])
                    print("Gateway socket responds; remote inventory remains unverified", flush=True)
                    stopped = False
                    print("Unified local gateway upgraded; backup:", backup, flush=True)
                    return
                check = subprocess.run(
                    [
                        "sudo",
                        "-n",
                        "-u",
                        "azureuser",
                        PYTHON,
                        str(INSTALL / "monitorctl.py"),
                        "--socket",
                        SOCKET,
                        "list",
                    ],
                    capture_output=True,
                    text=True,
                )
                if check.returncode:
                    raise RuntimeError(
                        "Gateway inventory check failed: "
                        + (check.stderr or check.stdout)[-500:]
                    )
                inventory = json.loads(check.stdout)["vms"]
                if any(vm.get("ownership_conflict") for vm in inventory):
                    raise RuntimeError("Live gateway reports conflicting VM owners")
                if not any(
                    vm.get("name") == "VM08" and vm.get("owner") == "function"
                    for vm in inventory
                ):
                    raise RuntimeError(
                        "Live gateway does not report VM08 under the Function"
                    )
                run(
                    ["systemctl", "enable", "unified-monitor-gateway.service"],
                    stdout=subprocess.DEVNULL,
                )
                print("Unified local gateway " + ("upgraded" if args.upgrade else "installed") + "; backup:", backup, flush=True)
                stopped = False
            except BaseException:
                if stopped:
                    subprocess.run(
                        ["systemctl", "stop", "unified-monitor-gateway.service"],
                        check=False,
                    )
                    subprocess.run(
                        ["systemctl", "stop", "krea2-monitor.service"], check=False
                    )
                    for relative in rel_files:
                        target = INSTALL / relative
                        metadata = originals[str(relative)]
                        if metadata is None:
                            target.unlink(missing_ok=True)
                        else:
                            saved = backup / relative
                            # Restore original contents and ownership atomically.
                            atomic_install(
                                saved,
                                target,
                                target.stat() if target.exists() else None,
                            )
                            os.chmod(target, stat.S_IMODE(metadata[0]))
                            os.chown(target, metadata[1], metadata[2])
                    if not args.upgrade:
                        atomic_install(backup / "config.yaml", CONFIG, config_stat)
                    if control_created:
                        try:
                            value = json.loads(CONTROL.read_text())
                            if value == {"schema_version": 1, "vms": {}}:
                                CONTROL.unlink()
                        except (OSError, ValueError):
                            pass
                    if unit_installed:
                        if args.upgrade:
                            atomic_install(backup / "gateway.service", UNIT, UNIT.stat() if UNIT.exists() else None)
                        else:
                            subprocess.run(
                                ["systemctl", "disable", "unified-monitor-gateway.service"],
                                check=False,
                            )
                            UNIT.unlink(missing_ok=True)
                    subprocess.run(["systemctl", "daemon-reload"], check=False)
                    restart = subprocess.run(
                        ["systemctl", "start", "krea2-monitor.service"], check=False
                    )
                    if args.upgrade:
                        subprocess.run(["systemctl", "start", "unified-monitor-gateway.service"], check=False)
                    print(
                        "Rolled back local monitor; backup:",
                        backup,
                        "original daemon restart exit:",
                        restart.returncode,
                        file=sys.stderr,
                    )
                raise
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


if __name__ == "__main__":
    main()
