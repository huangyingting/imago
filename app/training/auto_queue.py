#!/usr/bin/env python3
"""Run a persistent drop-folder queue for character LoKR training."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import pwd
import re
import shutil
import stat
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

import pipeline


QUEUE_SERVICE = "imago-training.service"
INFERENCE_SERVICE = "imago.service"


@dataclass(frozen=True)
class QueueConfig:
    path: Path
    inbox: Path
    training_root: Path
    state_directory: Path
    user: str
    poll_seconds: int
    settle_seconds: int
    retry_seconds: int
    maximum_source_images: int
    epochs: int
    rolling_backup_count: int
    pipeline_python: Path
    imago_executable: Path
    model_root: Path
    diffusion_model: str
    text_encoder: str
    vae: str
    evaluation_strength: float
    evaluation_seed: int
    #: The model family projects train: the evaluation bundle's.
    family: str


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def absolute(
    value: object, name: str, *, base: Path, resolve_symlinks: bool = True,
) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise pipeline.PipelineError(f"{name} must be a non-empty path")
    path = Path(os.path.expandvars(value)).expanduser()
    path = path if path.is_absolute() else base / path
    return path.resolve() if resolve_symlinks else path.absolute()


def text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise pipeline.PipelineError(f"{name} must be a non-empty string")
    return value.strip()


def positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise pipeline.PipelineError(f"{name} must be a positive integer")
    return value


def load_config(path: Path) -> QueueConfig:
    path = path.expanduser().resolve()
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise pipeline.PipelineError(f"queue config does not exist: {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise pipeline.PipelineError(f"invalid queue config: {exc}") from exc
    queue = raw.get("queue")
    evaluation = raw.get("evaluation")
    if not isinstance(queue, dict) or not isinstance(evaluation, dict):
        raise pipeline.PipelineError("queue config requires [queue] and [evaluation]")
    base = path.parent
    bundle = pipeline.declared_bundle(text(evaluation.get("bundle"), "evaluation.bundle"))
    # Projects train the evaluation bundle's model family.
    profile = pipeline.training_profile(bundle["family"])
    defaults = onetrainer_defaults(profile)
    strength = evaluation.get("strength", profile["evaluation_strength"])
    if isinstance(strength, bool) or not isinstance(strength, (int, float)):
        raise pipeline.PipelineError("evaluation.strength must be numeric")
    seed = evaluation.get("seed", 424242)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise pipeline.PipelineError("evaluation.seed must be a non-negative integer")
    backups = positive_int(
        queue.get("rolling_backup_count", defaults["rolling_backup_count"]),
        "queue.rolling_backup_count",
    )
    if backups < 2:
        raise pipeline.PipelineError("queue.rolling_backup_count must be at least 2")
    return QueueConfig(
        path=path,
        inbox=absolute(queue.get("inbox"), "queue.inbox", base=base),
        training_root=absolute(
            queue.get("training_root"),
            "queue.training_root",
            base=base,
        ),
        state_directory=absolute(
            queue.get("state_directory"),
            "queue.state_directory",
            base=base,
        ),
        user=text(queue.get("user"), "queue.user"),
        poll_seconds=positive_int(queue.get("poll_seconds", 30), "queue.poll_seconds"),
        settle_seconds=positive_int(
            queue.get("settle_seconds", 120),
            "queue.settle_seconds",
        ),
        retry_seconds=positive_int(
            queue.get("retry_seconds", 300),
            "queue.retry_seconds",
        ),
        maximum_source_images=positive_int(
            queue.get("maximum_source_images", 500),
            "queue.maximum_source_images",
        ),
        epochs=positive_int(queue.get("epochs", defaults["epochs"]), "queue.epochs"),
        rolling_backup_count=backups,
        pipeline_python=absolute(
            queue.get("pipeline_python", sys.executable),
            "queue.pipeline_python",
            base=base,
        ),
        imago_executable=absolute(
            evaluation.get("imago_executable"),
            "evaluation.imago_executable",
            base=base,
            resolve_symlinks=False,
        ),
        model_root=imago_model_root(
            absolute(evaluation.get("imago_config"), "evaluation.imago_config", base=base)
        ),
        diffusion_model=bundle["model"],
        text_encoder=component_name(bundle, "text_encoder"),
        vae=component_name(bundle, "vae"),
        evaluation_strength=float(strength),
        evaluation_seed=seed,
        family=bundle["family"],
    )


def onetrainer_defaults(profile: dict[str, Any]) -> dict[str, Any]:
    """The family's OneTrainer defaults; the queue trains and evaluates
    OneTrainer checkpoints."""
    trainer = profile["trainers"].get("onetrainer")
    if trainer is None:
        raise pipeline.PipelineError(
            "the queue trains with OneTrainer, which model family "
            f"{profile['family']!r} does not support"
        )
    return trainer["settings"]["defaults"]


def imago_model_root(path: Path) -> Path:
    """The model library root the Imago service configuration at ``path`` uses."""
    try:
        value = tomllib.loads(path.read_text(encoding="utf-8")).get("model-root")
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise pipeline.PipelineError(f"cannot read Imago configuration {path}: {exc}") from exc
    return absolute(value, f"{path}: model-root", base=path.parent)


def component_name(bundle: dict[str, Any], role: str) -> str:
    """``bundle``'s ``role`` component, relative to its model category folder."""
    return pipeline.bundle_component(bundle, role).split("/", 1)[1]


def image_paths(folder: Path) -> list[Path]:
    result = [
        path
        for path in folder.rglob("*")
        if path.is_file()
        and not path.is_symlink()
        and path.suffix.lower() in pipeline.FIZGIG_IMAGE_EXTENSIONS
    ]
    return sorted(result, key=lambda path: path.relative_to(folder).as_posix())


def folder_snapshot(folder: Path) -> str:
    digest = hashlib.sha256()
    files: list[Path] = []
    for image in image_paths(folder):
        files.append(image)
        sidecar = image.with_suffix(".txt")
        if sidecar.is_file() and not sidecar.is_symlink():
            files.append(sidecar)
    for path in sorted(set(files), key=lambda item: item.relative_to(folder).as_posix()):
        relative = path.relative_to(folder).as_posix()
        stat = path.stat()
        digest.update(relative.encode())
        digest.update(b"\0")
        digest.update(str(stat.st_size).encode())
        digest.update(b"\0")
        digest.update(str(stat.st_mtime_ns).encode())
        digest.update(b"\0")
    return digest.hexdigest()


def folder_fingerprint(folder: Path) -> str:
    digest = hashlib.sha256()
    for image in image_paths(folder):
        for path in (image, image.with_suffix(".txt")):
            if not path.is_file() or path.is_symlink():
                continue
            digest.update(path.relative_to(folder).as_posix().encode())
            digest.update(b"\0")
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
    return digest.hexdigest()


def slug(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return (normalized or "character")[:40].rstrip("-")


def atomic_state(config: QueueConfig, name: str, value: Any) -> None:
    path = config.state_directory / name
    pipeline.atomic_json(path, value)
    path.chmod(0o644)


def read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return default


def discover(config: QueueConfig, now: datetime) -> list[dict[str, Any]]:
    config.inbox.mkdir(parents=True, exist_ok=True)
    config.state_directory.mkdir(parents=True, exist_ok=True)
    discovery_path = config.state_directory / "discovery.json"
    previous = read_json(discovery_path, {})
    if not isinstance(previous, dict):
        previous = {}
    current: dict[str, Any] = {}
    ready: list[dict[str, Any]] = []
    for folder in sorted(config.inbox.iterdir(), key=lambda path: path.name.lower()):
        if not folder.is_dir() or folder.is_symlink() or folder.name.startswith("."):
            continue
        images = image_paths(folder)
        if not images:
            continue
        snapshot = folder_snapshot(folder)
        key = str(folder.resolve())
        old = previous.get(key)
        stable_since = now
        if isinstance(old, dict) and old.get("snapshot") == snapshot:
            try:
                stable_since = datetime.fromisoformat(str(old["stable_since"]))
            except (KeyError, ValueError):
                stable_since = now
        current[key] = {
            "snapshot": snapshot,
            "stable_since": stable_since.isoformat(),
        }
        marker = folder / ".ready"
        if marker.is_file() or now - stable_since >= timedelta(
            seconds=config.settle_seconds
        ):
            fingerprint = folder_fingerprint(folder)
            ready.append(
                {
                    "folder": folder,
                    "images": images,
                    "fingerprint": fingerprint,
                    "snapshot": snapshot,
                    "id": f"{slug(folder.name)}-{fingerprint[:12]}",
                }
            )
    atomic_state(config, "discovery.json", current)
    return ready


def job_path(config: QueueConfig, job_id: str) -> Path:
    return config.state_directory / "jobs" / f"{job_id}.json"


def write_job(config: QueueConfig, job: dict[str, Any]) -> None:
    path = job_path(config, str(job["id"]))
    pipeline.atomic_json(path, job)
    path.chmod(0o644)


def eligible(config: QueueConfig, candidate: dict[str, Any], now: datetime) -> bool:
    job = read_json(job_path(config, candidate["id"]), {})
    if not isinstance(job, dict):
        return True
    if job.get("status") == "complete":
        return False
    retry = job.get("retry_after")
    if job.get("status") == "failed" and isinstance(retry, str):
        try:
            return now >= datetime.fromisoformat(retry)
        except ValueError:
            return True
    return True


def pending_jobs(config: QueueConfig, now: datetime) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for path in sorted((config.state_directory / "jobs").glob("*.json")):
        job = read_json(path, {})
        if not isinstance(job, dict) or job.get("status") == "complete":
            continue
        retry = job.get("retry_after")
        if job.get("status") == "failed" and isinstance(retry, str):
            try:
                if now < datetime.fromisoformat(retry):
                    continue
            except ValueError:
                pass
        required = ("id", "source", "fingerprint", "snapshot")
        if not all(isinstance(job.get(key), str) and job[key] for key in required):
            continue
        result.append(
            {
                "id": job["id"],
                "folder": Path(job["source"]),
                "fingerprint": job["fingerprint"],
                "snapshot": job["snapshot"],
                "images": [],
            }
        )
    return result


def _chown_dir_fd(dir_fd: int, display_path: Path, uid: int, gid: int) -> None:
    os.fchown(dir_fd, uid, gid)
    with os.scandir(dir_fd) as entries:
        for entry in entries:
            child_path = display_path / entry.name
            info = os.lstat(entry.name, dir_fd=dir_fd)
            mode = info.st_mode
            if stat.S_ISLNK(mode):
                raise pipeline.PipelineError(
                    f"symlink not allowed in training workspace: {child_path}"
                )
            if stat.S_ISDIR(mode):
                child_fd = os.open(
                    entry.name,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=dir_fd,
                )
                try:
                    _chown_dir_fd(child_fd, child_path, uid, gid)
                finally:
                    os.close(child_fd)
            elif stat.S_ISREG(mode):
                os.chown(entry.name, uid, gid, dir_fd=dir_fd, follow_symlinks=False)
            else:
                raise pipeline.PipelineError(
                    f"unsupported special file in training workspace: {child_path}"
                )


def chown_tree(path: Path, user: str) -> None:
    account = pwd.getpwnam(user)
    if path.is_symlink():
        raise pipeline.PipelineError(f"refusing to chown symlinked workspace: {path}")
    dir_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        _chown_dir_fd(dir_fd, path, account.pw_uid, account.pw_gid)
    finally:
        os.close(dir_fd)


def copy_sources(
    folder: Path,
    workspace: Path,
    maximum: int,
) -> dict[str, int]:
    images = image_paths(folder)
    if len(images) > maximum:
        raise pipeline.PipelineError(
            f"{folder} has {len(images)} images; maximum is {maximum}"
        )
    raw = workspace / "raw"
    reused_captions = 0
    for image in images:
        relative = image.relative_to(folder)
        destination = raw / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image, destination)
        sidecar = image.with_suffix(".txt")
        if sidecar.is_file() and sidecar.read_text(encoding="utf-8").strip():
            shutil.copy2(sidecar, destination.with_suffix(".txt"))
            reused_captions += 1
    return {
        "source_images": len(images),
        "existing_captions": reused_captions,
        "captions_to_generate_at_most": len(images) - reused_captions,
    }


def configure_project(
    config_path: Path,
    backups: int,
    epochs: int,
    *,
    manually_curated: bool,
) -> None:
    source = config_path.read_text(encoding="utf-8")
    source = re.sub(
        r"(?m)^rolling_backup_count = .*$",
        f"rolling_backup_count = {backups}",
        source,
    )
    source = re.sub(r"(?m)^epochs = .*$", f"epochs = {epochs}", source)
    if manually_curated:
        source = source.replace(
            "[preparation]\nenabled = true",
            "[preparation]\nenabled = false",
        )
    pipeline.atomic_write(config_path, source)


def copy_curated_dataset(workspace: Path, trigger: str) -> None:
    raw = workspace / "raw"
    images = workspace / "images"
    for source in image_paths(raw):
        relative = source.relative_to(raw)
        destination = images / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        caption = source.with_suffix(".txt").read_text(encoding="utf-8").strip()
        pipeline.atomic_write(
            destination.with_suffix(".txt"),
            f"{trigger}, {caption}\n",
        )


def _safe_workspace_target(path: Path, workspace: Path) -> bool:
    if path.is_symlink():
        return False
    try:
        resolved = path.resolve(strict=False)
        ws = workspace.resolve(strict=False)
    except OSError:
        return False
    return resolved != ws and resolved.is_relative_to(ws)


def completed_project_cleanup(project: pipeline.Config) -> dict[str, Any]:
    removed: list[str] = []
    warnings: list[str] = []
    workspace = project.workspace
    for path in (
        project.onetrainer_workspace / "backup",
        project.cache / "onetrainer",
    ):
        try:
            if path.is_dir() and _safe_workspace_target(path, workspace):
                shutil.rmtree(path)
                removed.append(str(path))
        except OSError as exc:
            warnings.append(f"{path}: {exc}")
    recommended = project.output / f"{project.name}-recommended.safetensors"
    if project.output.is_dir() and _safe_workspace_target(project.output, workspace):
        for path in sorted(project.output.glob("*.safetensors")):
            if path == recommended or not _safe_workspace_target(path, workspace):
                continue
            try:
                path.unlink()
                removed.append(str(path))
            except OSError as exc:
                warnings.append(f"{path}: {exc}")
    return {"removed": removed, "warnings": warnings, "completed_at": utc_now()}


def run_as(user: str, command: list[str], *, log: Path) -> None:
    account = pwd.getpwnam(user)
    prefix: list[str] = []
    if os.geteuid() != account.pw_uid:
        prefix = ["runuser", "--user", user, "--"]
    log.parent.mkdir(parents=True, exist_ok=True)
    if log.is_symlink():
        raise pipeline.PipelineError(f"refusing to write symlinked log file: {log}")
    fd = os.open(
        log,
        os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW,
        0o644,
    )
    with os.fdopen(fd, "a", encoding="utf-8") as handle:
        process = subprocess.Popen(
            [*prefix, *command],
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            returncode = process.wait()
        except KeyboardInterrupt:
            process.wait()
            raise
        if returncode:
            raise subprocess.CalledProcessError(returncode, [*prefix, *command])


def systemctl(*arguments: str, check: bool = True) -> None:
    subprocess.run(["systemctl", *arguments], check=check)


def prepare_project(
    config: QueueConfig,
    candidate: dict[str, Any],
) -> tuple[pipeline.Config, dict[str, int]]:
    workspace = config.training_root / candidate["id"]
    config_path = workspace / "training.toml"
    import_marker = workspace / "automation-import-complete.json"
    imported = read_json(import_marker, {})
    if not (
        config_path.is_file()
        and isinstance(imported, dict)
        and imported.get("fingerprint") == candidate["fingerprint"]
    ):
        if workspace.exists():
            resolved = workspace.resolve()
            if resolved.parent != config.training_root.resolve():
                raise pipeline.PipelineError(
                    f"refusing to rebuild workspace outside training root: {resolved}"
                )
            shutil.rmtree(resolved)
        trigger = f"ct_{candidate['fingerprint'][:10]}"
        pipeline.initialize(
            candidate["id"],
            trigger,
            workspace,
            False,
            backend="onetrainer",
            family=config.family,
        )
        caption_stats = copy_sources(
            candidate["folder"],
            workspace,
            config.maximum_source_images,
        )
        if folder_fingerprint(candidate["folder"]) != candidate["fingerprint"]:
            raise pipeline.PipelineError(
                f"source folder changed while it was being imported: "
                f"{candidate['folder']}"
            )
        manually_curated = (
            caption_stats["source_images"] > 0
            and caption_stats["existing_captions"] == caption_stats["source_images"]
        )
        configure_project(
            config_path,
            config.rolling_backup_count,
            config.epochs,
            manually_curated=manually_curated,
        )
        if manually_curated:
            copy_curated_dataset(workspace, trigger)
        pipeline.atomic_json(
            import_marker,
            {
                "fingerprint": candidate["fingerprint"],
                "snapshot": candidate["snapshot"],
                "captions": caption_stats,
                "completed_at": utc_now(),
            },
        )
        chown_tree(workspace, config.user)
    else:
        caption_stats = imported.get("captions", {})
        if not isinstance(caption_stats, dict):
            raise pipeline.PipelineError(f"invalid import marker: {import_marker}")
    pipeline.atomic_json(workspace / "automation-caption-input.json", caption_stats)
    chown_tree(workspace, config.user)
    return pipeline.load_config(config_path), caption_stats


def process(config: QueueConfig, candidate: dict[str, Any]) -> None:
    path = job_path(config, candidate["id"])
    previous = read_json(path, {})
    attempts = int(previous.get("attempts", 0)) + 1 if isinstance(previous, dict) else 1
    job: dict[str, Any] = {
        **(previous if isinstance(previous, dict) else {}),
        "schema": 1,
        "id": candidate["id"],
        "source": str(candidate["folder"]),
        "fingerprint": candidate["fingerprint"],
        "snapshot": candidate["snapshot"],
        "status": "initializing",
        "attempts": attempts,
        "updated_at": utc_now(),
    }
    write_job(config, job)
    project: pipeline.Config | None = None
    failure: BaseException | None = None
    try:
        project, caption_stats = prepare_project(config, candidate)
        job.update(
            {
                "workspace": str(project.workspace),
                "trigger": project.trigger,
                "captions": caption_stats,
                "status": "setup",
                "updated_at": utc_now(),
            }
        )
        write_job(config, job)
        run_as(
            config.user,
            [
                str(config.pipeline_python),
                str(Path(pipeline.__file__).resolve()),
                "setup",
                "--config",
                str(project.path),
                "--download-models",
            ],
            log=project.workspace / "logs" / "automation.log",
        )
        if not job.get("evaluation_complete"):
            stop_inference(config, job)
            job.update({"status": "training", "updated_at": utc_now()})
            write_job(config, job)
            run_as(
                config.user,
                [
                    str(config.pipeline_python),
                    str(Path(pipeline.__file__).resolve()),
                    "service",
                    "--config",
                    str(project.path),
                ],
                log=project.workspace / "logs" / "automation.log",
            )
            job.update({"status": "evaluating", "updated_at": utc_now()})
            write_job(config, job)
            run_as(
                config.user,
                [
                    str(project.tool_python),
                    str(Path(__file__).with_name("evaluate.py").resolve()),
                    "--config",
                    str(project.path),
                    "--imago-executable",
                    str(config.imago_executable),
                    "--model-root",
                    str(config.model_root),
                    "--diffusion-model",
                    config.diffusion_model,
                    "--text-encoder",
                    config.text_encoder,
                    "--vae",
                    config.vae,
                    "--maximum-checkpoints",
                    str(config.rolling_backup_count),
                    "--strength",
                    str(config.evaluation_strength),
                    "--seed",
                    str(config.evaluation_seed),
                ],
                log=project.workspace / "logs" / "automation.log",
            )
        report = read_json(project.workspace / "evaluation" / "evaluation-report.json", {})
        winner = report.get("winner") if isinstance(report, dict) else None
        if not isinstance(winner, dict) or not winner.get("recommended_adapter"):
            raise pipeline.PipelineError("evaluation did not publish a recommended adapter")
        job.update(
            {
                "status": "finalizing",
                "evaluation_complete": True,
                "updated_at": utc_now(),
                "evaluation_report": str(
                    project.workspace / "evaluation" / "EVALUATION.md"
                ),
                "recommended_adapter": winner["recommended_adapter"],
                "winner": winner,
            }
        )
        write_job(config, job)
        job["cleanup"] = completed_project_cleanup(project)
        write_job(config, job)
    except BaseException as exc:
        failure = exc
    finally:
        try:
            restore_inference(config, job)
        except BaseException as exc:
            if failure is None:
                failure = exc
            else:
                failure = RuntimeError(
                    f"{failure}; additionally failed to restore "
                    f"{INFERENCE_SERVICE}: {exc}"
                )
    if failure is not None:
        job.update(
            {
                "status": "failed",
                "updated_at": utc_now(),
                "error": str(failure),
                "retry_after": (
                    datetime.now(UTC) + timedelta(seconds=config.retry_seconds)
                ).isoformat(),
            }
        )
        write_job(config, job)
        raise failure
    job.update(
        {
            "status": "complete",
            "updated_at": utc_now(),
            "completed_at": utc_now(),
        }
    )
    job.pop("retry_after", None)
    job.pop("error", None)
    write_job(config, job)


def service_state(argument: str) -> bool:
    result = subprocess.run(
        ["systemctl", argument, "--quiet", INFERENCE_SERVICE],
        check=False,
    )
    return result.returncode == 0


def stop_inference(config: QueueConfig, job: dict[str, Any]) -> None:
    restoration = job.get("inference_restoration")
    if not isinstance(restoration, dict) or not restoration.get("pending"):
        restoration = {
            "was_active": service_state("is-active"),
            "was_enabled": service_state("is-enabled"),
            "pending": True,
            "recorded_at": utc_now(),
        }
        job["inference_restoration"] = restoration
        write_job(config, job)
    if service_state("is-active"):
        systemctl("stop", INFERENCE_SERVICE)


def restore_inference(config: QueueConfig, job: dict[str, Any]) -> None:
    restoration = job.get("inference_restoration")
    if not isinstance(restoration, dict) or not restoration.get("pending"):
        return
    systemctl("enable" if restoration.get("was_enabled") else "disable", INFERENCE_SERVICE)
    systemctl("start" if restoration.get("was_active") else "stop", INFERENCE_SERVICE)
    restoration["pending"] = False
    restoration["restored_at"] = utc_now()
    write_job(config, job)


def run_once(config: QueueConfig) -> bool:
    config.state_directory.mkdir(parents=True, exist_ok=True)
    lock_path = config.state_directory / "auto-queue.lock"
    lock_fd = os.open(
        lock_path,
        os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW,
        0o600,
    )
    locked = False
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except BlockingIOError:
            return False
        now = datetime.now(UTC)
        persisted = pending_jobs(config, now)
        persisted_ids = {candidate["id"] for candidate in persisted}
        discovered = [
            candidate
            for candidate in discover(config, now)
            if candidate["id"] not in persisted_ids and eligible(config, candidate, now)
        ]
        candidates = [*persisted, *discovered]
        if not candidates:
            return False
        process(config, candidates[0])
        return True
    finally:
        try:
            if locked:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


def status(config: QueueConfig) -> dict[str, Any]:
    jobs = []
    for path in sorted((config.state_directory / "jobs").glob("*.json")):
        value = read_json(path, None)
        if isinstance(value, dict):
            jobs.append(value)
    return {
        "inbox": str(config.inbox),
        "training_root": str(config.training_root),
        "jobs": jobs,
    }


def config_template(user: str, family: str | None = None) -> str:
    """The queue configuration for ``family``, by default the only family
    with a training profile."""
    profile = pipeline.training_profile(family)
    defaults = onetrainer_defaults(profile)
    return f"""[queue]
inbox = "/data/imago/training/inbox"
training_root = "/data/imago/training"
state_directory = "/data/imago/training/auto-queue"
user = {pipeline.toml_string(user)}
poll_seconds = 30
settle_seconds = 120
retry_seconds = 300
maximum_source_images = 500
epochs = {defaults["epochs"]}
rolling_backup_count = {defaults["rolling_backup_count"]}
pipeline_python = "/usr/bin/python3.12"

[evaluation]
imago_executable = "/data/imago/runtime/current/.venv/bin/imago"
# The Imago service configuration whose model-root evaluation renders from.
imago_config = "/data/imago/imago.toml"
# The declared model bundle checkpoints are evaluated with; projects train
# its model family.
bundle = {pipeline.toml_string(profile["bundle"])}
strength = {pipeline.toml_value(profile["evaluation_strength"])}
seed = 424242
"""


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    sub = result.add_subparsers(dest="command", required=True)
    for name in ("once", "run", "status"):
        item = sub.add_parser(name)
        item.add_argument("--config", type=Path, required=True)
    template = sub.add_parser("init-config")
    template.add_argument("--output", type=Path, required=True)
    template.add_argument("--user", default=pwd.getpwuid(os.getuid()).pw_name)
    template.add_argument(
        "--family",
        help="Model family to train (default: the only family with a training profile)",
    )
    return result


def main(argv: Iterable[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "init-config":
        try:
            template = config_template(args.user, args.family)
        except pipeline.PipelineError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        pipeline.atomic_write(args.output.expanduser().resolve(), template)
        print(args.output)
        return 0
    try:
        config = load_config(args.config)
        if args.command == "once":
            run_once(config)
        elif args.command == "status":
            print(json.dumps(status(config), ensure_ascii=False, indent=2))
        else:
            while True:
                try:
                    worked = run_once(config)
                except Exception as exc:
                    print(f"queue job failed: {exc}", file=sys.stderr, flush=True)
                    worked = False
                if not worked:
                    time.sleep(config.poll_seconds)
        return 0
    except pipeline.PipelineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as exc:
        print(f"error: command exited with {exc.returncode}", file=sys.stderr)
        return exc.returncode or 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
