#!/usr/bin/env python3
"""Install and control the generic LoRA-training queue service."""

from __future__ import annotations

import argparse
import os
import pwd
import subprocess
import sys
from pathlib import Path
from typing import Iterable

import auto_queue
import pipeline
import service


SYSTEMD_DIRECTORY = Path("/etc/systemd/system")


def require_root() -> None:
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        raise pipeline.PipelineError("this command must run as root (use sudo)")


def render_unit(
    config: auto_queue.QueueConfig,
    *,
    python: Path,
    queue_path: Path,
) -> str:
    python = python.expanduser().resolve()
    queue_path = queue_path.expanduser().resolve()
    mounts = "\n".join(
        f"RequiresMountsFor={service.systemd_path(path)}"
        for path in sorted(
            {
                config.inbox,
                config.training_root,
                config.state_directory,
                config.model_root,
                config.imago_executable,
            },
            key=str,
        )
    )
    return f"""[Unit]
Description=Automatic character LoKR training queue
Wants=network-online.target
After=network-online.target
{mounts}

[Service]
Type=simple
User=root
WorkingDirectory={service.systemd_path(queue_path.parent)}
ExecStart={service.systemd_quote(python)} {service.systemd_quote(queue_path)} run --config {service.systemd_quote(config.path)}
Restart=always
RestartSec=30
KillSignal=SIGINT
KillMode=control-group
TimeoutStopSec=1800
SuccessExitStatus=130 SIGINT
Environment=PYTHONUNBUFFERED=1
Environment={service.systemd_quote(f"IMAGO_INSIGHTFACE_ROOT={config.training_root / 'models' / 'insightface'}")}
NoNewPrivileges=false
PrivateTmp=true
ProtectSystem=strict
ProtectHome=read-only
ReadWritePaths={service.systemd_path(config.training_root)} {service.systemd_path(config.state_directory)} {service.systemd_path(config.model_root / "loras" / "_evaluation")}

[Install]
WantedBy=multi-user.target
"""


def systemctl(*arguments: str) -> None:
    subprocess.run(["systemctl", *arguments], check=True)


def install(
    config: auto_queue.QueueConfig,
    *,
    python: Path,
    start: bool,
    systemd_directory: Path = SYSTEMD_DIRECTORY,
) -> Path:
    require_root()
    for path in (config.inbox, config.training_root, config.state_directory):
        path.mkdir(parents=True, exist_ok=True)
    account = pwd.getpwnam(config.user)
    os.chown(config.inbox, account.pw_uid, account.pw_gid)
    config.inbox.chmod(0o775)
    (config.model_root / "loras" / "_evaluation").mkdir(
        parents=True,
        exist_ok=True,
    )
    unit = systemd_directory / auto_queue.QUEUE_SERVICE
    pipeline.atomic_write(
        unit,
        render_unit(
            config,
            python=python,
            queue_path=Path(auto_queue.__file__),
        ),
    )
    systemctl("daemon-reload")
    systemctl("enable", auto_queue.QUEUE_SERVICE)
    if start:
        systemctl("start", auto_queue.QUEUE_SERVICE)
    return unit


def uninstall(
    *,
    systemd_directory: Path = SYSTEMD_DIRECTORY,
) -> None:
    require_root()
    systemctl("disable", "--now", auto_queue.QUEUE_SERVICE)
    (systemd_directory / auto_queue.QUEUE_SERVICE).unlink(missing_ok=True)
    systemctl("daemon-reload")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    sub = result.add_subparsers(dest="command", required=True)
    for name in ("render", "install", "status", "logs", "uninstall"):
        item = sub.add_parser(name)
        if name != "uninstall":
            item.add_argument("--config", type=Path, required=True)
        if name in {"render", "install"}:
            item.add_argument("--python", type=Path, default=Path(sys.executable))
        if name == "install":
            item.add_argument("--start", action="store_true")
    return result


def main(argv: Iterable[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        config = (
            auto_queue.load_config(args.config)
            if args.command != "uninstall"
            else None
        )
        if args.command == "render":
            assert config is not None
            print(
                render_unit(
                    config,
                    python=args.python,
                    queue_path=Path(auto_queue.__file__),
                ),
                end="",
            )
        elif args.command == "install":
            assert config is not None
            print(install(config, python=args.python, start=args.start))
        elif args.command == "status":
            assert config is not None
            auto_queue.main(["status", "--config", str(config.path)])
            systemctl("status", "--no-pager", auto_queue.QUEUE_SERVICE)
        elif args.command == "logs":
            subprocess.run(
                ["journalctl", "-u", auto_queue.QUEUE_SERVICE, "-f"],
                check=True,
            )
        else:
            uninstall()
        return 0
    except pipeline.PipelineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as exc:
        return exc.returncode or 1


if __name__ == "__main__":
    raise SystemExit(main())
