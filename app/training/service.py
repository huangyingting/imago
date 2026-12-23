#!/usr/bin/env python3
"""Install and control resumable character-training systemd services."""

from __future__ import annotations

import argparse
import getpass
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable

import pipeline


SYSTEMD_DIRECTORY = Path("/etc/systemd/system")
SERVICE_PREFIX = "character-training"


def service_name(config: pipeline.Config) -> str:
    return f"{SERVICE_PREFIX}-{config.name}.service"


def systemd_quote(value: str | Path) -> str:
    text = str(value)
    if "\n" in text or "\r" in text or "\0" in text:
        raise pipeline.PipelineError("systemd values cannot contain control characters")
    escaped = (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("$", "$$")
        .replace("%", "%%")
    )
    return f'"{escaped}"'


def systemd_path(value: str | Path) -> str:
    raw = str(value).encode("utf-8")
    safe = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/._-"
    return "".join(
        chr(byte) if byte in safe else f"\\x{byte:02x}"
        for byte in raw
    )


def validate_user(user: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*[$]?", user):
        raise pipeline.PipelineError(f"invalid service user: {user!r}")
    return user


def render_unit(
    config: pipeline.Config,
    *,
    user: str,
    python: Path,
    pipeline_path: Path,
) -> str:
    validate_user(user)
    python = python.expanduser().resolve()
    pipeline_path = pipeline_path.expanduser().resolve()
    mount_paths = sorted(
        {
            config.workspace,
            config.tool_root,
            config.models_directory,
            config.path.parent,
            *(
                {config.onetrainer_root, config.onetrainer_base_model}
                if config.backend == "onetrainer"
                else set()
            ),
        },
        key=str,
    )
    mounts = "\n".join(
        f"RequiresMountsFor={systemd_path(path)}" for path in mount_paths
    )
    manage_inference = pipeline.boolean(
        config.training,
        "manage_inference_service",
        False,
    )
    inference_directives = (
        "Conflicts=imago.service\n"
        if manage_inference
        else ""
    )
    restore_command = (
        "\nExecStopPost=+"
        f"{systemd_quote(python)} {systemd_quote(Path(__file__).resolve())} "
        f"restore-inference --config {systemd_quote(config.path)}"
        if manage_inference
        else ""
    )
    return f"""[Unit]
Description={config.profile['family_label']} character training ({config.name})
Wants=network-online.target
After=network-online.target
{inference_directives}\
{mounts}

[Service]
Type=simple
User={user}
WorkingDirectory={systemd_path(pipeline_path.parent)}
ExecStart={systemd_quote(python)} {systemd_quote(pipeline_path)} service --config {systemd_quote(config.path)}
Restart=on-failure
RestartSec=300
KillSignal=SIGINT
KillMode=mixed
TimeoutStopSec={1800 if config.backend == "onetrainer" else 300}
SuccessExitStatus=130
Environment=PYTHONUNBUFFERED=1
{restore_command}

[Install]
WantedBy=multi-user.target
"""


def systemctl(*arguments: str) -> None:
    subprocess.run(["systemctl", *arguments], check=True)


def require_root() -> None:
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        raise pipeline.PipelineError("this command must run as root (use sudo)")


def install(
    config: pipeline.Config,
    *,
    user: str,
    python: Path,
    start: bool,
    systemd_directory: Path = SYSTEMD_DIRECTORY,
) -> Path:
    require_root()
    pipeline_path = Path(pipeline.__file__).resolve()
    python = python.expanduser().resolve()
    if not python.is_file():
        raise pipeline.PipelineError(f"Python executable does not exist: {python}")
    if not os.access(python, os.X_OK):
        raise pipeline.PipelineError(f"Python executable is not executable: {python}")
    unit_path = systemd_directory / service_name(config)
    content = render_unit(
        config,
        user=user,
        python=python,
        pipeline_path=pipeline_path,
    )
    pipeline.atomic_write(unit_path, content)
    systemctl("daemon-reload")
    systemctl("enable", service_name(config))
    if start:
        if pipeline.boolean(
            config.training,
            "manage_inference_service",
            False,
        ):
            systemctl("disable", "--now", "imago.service")
        systemctl("start", service_name(config))
    return unit_path


def pause(config: pipeline.Config) -> Path | str:
    require_root()
    systemctl("disable", service_name(config))
    if config.backend == "onetrainer":
        systemctl("stop", service_name(config))
        restore_inference(config, require_complete=False)
        return "OneTrainer stopped after its SIGINT backup completed"
    return pipeline.request_pause(config)


def resume(config: pipeline.Config) -> None:
    require_root()
    if pipeline.boolean(config.training, "manage_inference_service", False):
        systemctl("disable", "--now", "imago.service")
    systemctl("enable", service_name(config))
    systemctl("start", service_name(config))


def restore_inference(
    config: pipeline.Config,
    *,
    require_complete: bool = True,
) -> bool:
    require_root()
    if not pipeline.boolean(
        config.training,
        "manage_inference_service",
        False,
    ):
        return False
    if require_complete and pipeline.completed_training_report(config) is None:
        return False
    systemctl("enable", "--now", "imago.service")
    return True


def uninstall(
    config: pipeline.Config,
    *,
    systemd_directory: Path = SYSTEMD_DIRECTORY,
) -> None:
    require_root()
    name = service_name(config)
    systemctl("disable", "--now", name)
    unit_path = systemd_directory / name
    try:
        unit_path.unlink()
    except FileNotFoundError:
        pass
    systemctl("daemon-reload")
    restore_inference(config, require_complete=False)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Install and control resumable character-training services."
    )
    sub = result.add_subparsers(dest="command", required=True)
    for command in (
        "render",
        "install",
        "pause",
        "resume",
        "status",
        "logs",
        "uninstall",
        "restore-inference",
    ):
        item = sub.add_parser(command)
        item.add_argument("--config", type=Path, required=True)
        if command in {"render", "install"}:
            item.add_argument("--user", default=getpass.getuser())
            item.add_argument(
                "--python",
                type=Path,
                default=Path(shutil.which("python3") or sys.executable),
            )
        if command == "install":
            item.add_argument("--start", action="store_true")
    return result


def main(argv: Iterable[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        config = pipeline.load_config(args.config)
        if args.command == "render":
            print(
                render_unit(
                    config,
                    user=args.user,
                    python=args.python,
                    pipeline_path=Path(pipeline.__file__),
                ),
                end="",
            )
        elif args.command == "install":
            print(
                install(
                    config,
                    user=args.user,
                    python=args.python,
                    start=args.start,
                )
            )
        elif args.command == "pause":
            print(pause(config))
        elif args.command == "resume":
            resume(config)
        elif args.command == "status":
            systemctl("status", "--no-pager", service_name(config))
        elif args.command == "logs":
            subprocess.run(
                ["journalctl", "-u", service_name(config), "-f"],
                check=True,
            )
        elif args.command == "uninstall":
            uninstall(config)
        elif args.command == "restore-inference":
            restore_inference(config)
        return 0
    except pipeline.PipelineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as exc:
        return exc.returncode or 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
