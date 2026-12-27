"""Command-line front end for the standalone image-generation pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import signal
import sqlite3
import sys
import threading
import urllib.request
from contextlib import ExitStack, nullcontext
from logging.handlers import RotatingFileHandler
from pathlib import Path

import torch

from . import batch, job_requests, jobs
from .backends.base import import_model_libraries
from .backends.registry import require_expansion_prompt
from .backup import create_backup, restore_backup, storage_status
from .db.engine import ControlPlaneDatabase
from . import output_paths
from .storage import layout
from .storage import outputs as storage_outputs
from .storage.factory import StorageConfig, build_blob_store
from .cli_options import (
    build_config_parser,
    config_from_args,
    parse_args,
    require_choice,
    resolve_seed,
)
from .config import (
    DEFAULT_SOURCE_RECONCILE_INTERVAL,
    apply_pipeline_profile,
    render_effective_config,
    write_config_template,
)
from .deployment import DEPLOYMENT_JOURNAL_ENV, deployment_transaction_abandoned
from .http_api import HttpApiServer
from .image_catalog import ImageCatalog
from .runtime_status import RuntimeStatus
from .access_tokens import AccessTokenError, AccessTokenStore
from .auth import AuthConfig, AuthError, AuthService
from .store_check import check_stores
from .mcp_server import McpHttpServer, loopback_http_url
from .profiles import DEFAULT_PROFILE, get_profile, latest_revision, profile_names, resolve_profile
from .recipes import RecipeStore, InvalidRecipeRequest
from .residency import MemoryAdmissionError
from .validation import DeviceConfigurationError
from .workflow import OutputWriter, PipelineOutOfMemoryError, describe_image
from .workflow_config import WorkflowConfig
from . import render_loops

logger = logging.getLogger(__name__)


def _configure_logging(level_name: str, verbose: bool, log_file: str | None) -> None:
    if not isinstance(level_name, str) or level_name not in {
        "DEBUG", "INFO", "WARNING", "ERROR"
    }:
        raise SystemExit("log-level must be DEBUG, INFO, WARNING, or ERROR")
    if not isinstance(verbose, bool):
        raise SystemExit("verbose must be true or false")
    if log_file is not None and (not isinstance(log_file, str) or not log_file):
        raise SystemExit("log-file must be a non-empty path")
    level = logging.DEBUG if verbose else getattr(logging, level_name)
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        path = Path(log_file).expanduser()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            handlers.append(
                RotatingFileHandler(
                    path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
                )
            )
        except OSError as exc:
            raise SystemExit(f"cannot initialize log-file {path}: {exc}") from exc
    for handler in handlers:
        handler.setFormatter(formatter)
    root = logging.getLogger()
    for handler in root.handlers:
        handler.close()
    root.handlers.clear()
    root.setLevel(level)
    for handler in handlers:
        root.addHandler(handler)
    logging.captureWarnings(True)


def _resolve_input_mode(args: argparse.Namespace) -> str:
    """Validate input-only settings and return prompt, source, or theme."""
    if args.prompt is not None:
        if not isinstance(args.prompt, str) or not args.prompt.strip():
            raise SystemExit("--prompt must be a non-empty string")
        args.prompt = args.prompt.strip()
        return "prompt"

    mode = require_choice(args.prompt_mode, {"source", "theme"}, "prompt-mode")
    if mode == "source":
        if isinstance(args.sources, str):
            args.sources = [args.sources]
        if (
            not isinstance(args.sources, (list, tuple))
            or not args.sources
            or any(not isinstance(item, str) or not item.strip() for item in args.sources)
        ):
            raise SystemExit(
                "prompt-mode is 'source', but sources is not a non-empty path array"
            )
        args.sources = [item.strip() for item in args.sources]
    else:
        value = args.theme
        if not isinstance(value, str) or not value.strip():
            raise SystemExit(
                "prompt-mode is 'theme', but theme is not a non-empty string"
            )
        args.theme = value.strip()

    if mode == "source":
        if args.reconcile_interval is None:
            args.reconcile_interval = DEFAULT_SOURCE_RECONCILE_INTERVAL
        if (
            isinstance(args.reconcile_interval, bool)
            or not isinstance(args.reconcile_interval, (int, float))
            or not math.isfinite(args.reconcile_interval)
        ):
            raise SystemExit("reconcile-interval must be a finite number of seconds")
        if args.reconcile_interval < 0:
            raise SystemExit("reconcile-interval must be zero or greater")
    else:
        if args.prompt_count is None:
            args.prompt_count = render_loops.DEFAULT_THEME_PROMPT_COUNT
        if isinstance(args.prompt_count, bool) or not isinstance(args.prompt_count, int):
            raise SystemExit("prompt-count must be an integer")
        if args.prompt_count < 0:
            raise SystemExit("prompt-count must be zero or greater")

        try:
            require_expansion_prompt()
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        if (
            not isinstance(args.theme_system_prompt, str)
            or not args.theme_system_prompt.strip()
        ):
            raise SystemExit("theme-system-prompt must be a non-empty string")
        args.theme_system_prompt = args.theme_system_prompt.strip()
    return mode


def _idle_prompt_seed_from_args(
    args: argparse.Namespace,
    mode: str,
) -> int | None:
    if not isinstance(args.idle_generation, bool):
        raise SystemExit("idle-generation must be true or false")
    if not args.idle_generation:
        return None
    if mode == "prompt":
        return None
    if not args.service_mode:
        raise SystemExit("idle-generation requires service-mode")
    if mode == "theme" and (
        args.prompt_count is None or args.prompt_count == 0
    ):
        raise SystemExit(
            "idle-generation with theme mode requires a positive prompt-count"
        )
    return resolve_seed(args.idle_prompt_seed, "idle-prompt-seed")


def _idle_output_dir_from_args(
    args: argparse.Namespace,
    cfg: WorkflowConfig,
) -> str:
    value = args.idle_output_dir
    if not isinstance(value, str) or not value.strip():
        raise SystemExit("media-dir/system/idle must be a non-empty directory")
    value = value.strip()
    if not (cfg.service_mode or args.idle_generation):
        return value
    roots = {
        "the workspace area": Path(cfg.job_output_dir).expanduser().resolve(),
        "the prompt batch directory": Path(cfg.output_dir).expanduser().resolve(),
        "media-dir/system/idle": Path(value).expanduser().resolve(),
    }
    pairs = (
        ("the workspace area", "media-dir/system/idle"),
        ("the prompt batch directory", "media-dir/system/idle"),
    )
    for first_name, second_name in pairs:
        first = roots[first_name]
        second = roots[second_name]
        if (
            first == second
            or first.is_relative_to(second)
            or second.is_relative_to(first)
        ):
            raise SystemExit(
                f"{first_name} and {second_name} must be separate, "
                "non-overlapping directories"
            )
    return value


def _idle_scheduler_from_args(
    args: argparse.Namespace,
    mode: str,
    idle_output_dir: str | None = None,
) -> render_loops.IdleJobScheduler | None:
    prompt_seed = _idle_prompt_seed_from_args(args, mode)
    if prompt_seed is None:
        return None
    return render_loops.IdleJobScheduler(
        prompt_seed,
        args.state_dir,
        idle_output_dir or args.idle_output_dir,
    )


def _source_spec(args: argparse.Namespace) -> batch.SourceSpec:
    try:
        return batch.SourceSpec(args.sources)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


def _reset_status(
    cfg: WorkflowConfig,
    mode: str,
    args: argparse.Namespace,
    source_spec: batch.SourceSpec | None,
) -> int:
    if mode == "source":
        if source_spec is None:
            raise RuntimeError("source mode requires a resolved source specification")
        with batch.SourceQueue(
            source_spec,
            cfg.state_dir,
        ) as queue:
            queue.reconcile()
            reset = queue.reset()
    else:
        progress = batch.ThemeProgress(
            cfg.state_dir,
            args.theme,
            {
                "base": cfg.seed,
                "tiled_redraw": cfg.tiled_redraw_seed,
                "seedvr2": cfg.seedvr2.seed,
            },
            cfg.theme_system_prompt,
        )
        reset = progress.reset_all_revisions()
    print(f"reset {reset} completed {mode} prompts")
    return 0


def _run_backup_command(args: argparse.Namespace) -> int:
    """Create or restore a backup of the config, state, and favourite images."""
    if not args.config:
        raise SystemExit("backup operations require --config FILE")
    if args.restore_backup and (
        not Path(args.config).exists()
        or getattr(args, "_restore_config_unreadable", False)
    ):
        manifest = json.loads((Path(args.restore_backup) / "manifest.json").read_text(encoding="utf-8"))
        state = manifest["state"]
        media = manifest["media"]
    else:
        cfg = config_from_args(args)
        state = cfg.state_dir
        media = output_paths.media_root(cfg.job_output_dir)
    if args.backup:
        print(json.dumps(create_backup(args.config, state, media, args.backup), ensure_ascii=False, indent=2))
    else:
        with batch.OutputLock(state):
            print(json.dumps(restore_backup(args.restore_backup, args.config, state, media), ensure_ascii=False, indent=2))
    return 0


def _print_profiles() -> int:
    for name in profile_names():
        profile = get_profile(name)
        default = " (default)" if name == DEFAULT_PROFILE else ""
        print(f"{name}@{profile.revision}{default}: {profile.description}")
    return 0


def _print_profile(name: str) -> int:
    try:
        profile = get_profile(name)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(
        json.dumps(
            {
                "name": profile.name,
                "revision": profile.revision,
                "description": profile.description,
                "settings": resolve_profile(
                    profile.name,
                    profile.revision,
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _run_profile_update(args: argparse.Namespace) -> int:
    """Apply a packaged pipeline profile to the config file, restoring it if
    the merged result is invalid."""
    if not args.config:
        raise SystemExit("profile updates require --config FILE")
    profile_name = args.apply_profile
    revision = latest_revision(profile_name)
    result = apply_pipeline_profile(
        args.config,
        render_loops.config_destinations(),
        profile_name=profile_name,
        revision=revision,
        keep_overrides=args.keep_pipeline_overrides,
    )
    # Validate the merged value types and cross-setting invariants before
    # reporting success. Filesystem/model preflight remains a service concern.
    try:
        merged = parse_args(["--config", str(result.path)])
        config_from_args(merged)
    except (SystemExit, ValueError):
        shutil.copy2(result.backup, result.path)
        raise
    print(
        f"applied {result.profile}@{result.revision} to {result.path}"
    )
    print(f"backup: {result.backup}")
    if result.removed_pipeline_keys:
        print(
            "  replaced pipeline keys: "
            + ", ".join(result.removed_pipeline_keys)
        )
    return 0


def _install_shutdown_handlers(
    stack: ExitStack,
    stop_event: threading.Event,
) -> None:
    """The first SIGINT/SIGTERM requests a graceful stop; a second interrupts.
    The previous handlers are restored when ``stack`` closes."""
    def request_shutdown(
        _signum: int,
        _frame: object,
    ) -> None:
        if stop_event.is_set():
            raise KeyboardInterrupt
        stop_event.set()

    for shutdown_signal in (signal.SIGINT, signal.SIGTERM):
        previous = signal.signal(shutdown_signal, request_shutdown)
        stack.callback(signal.signal, shutdown_signal, previous)


def _open_startup_recipes(
    args: argparse.Namespace,
    cfg: WorkflowConfig,
    mode: str,
) -> tuple[RecipeStore, WorkflowConfig]:
    """Open the recipe store and resolve the startup configuration through
    the default recipe."""
    recipes = RecipeStore(
        cfg.state_dir,
        default_recipe_id=cfg.default_recipe_id,
        initial_config=cfg,
    )
    try:
        recipes.initialize(
            cfg,
            cfg.default_recipe_id,
            bootstrap_seed=args.seed,
        )
        cfg = recipes.resolve_default(
            cfg,
            prompt=cfg.prompt if mode == "prompt" else None,
        )
    except (InvalidRecipeRequest, OSError, ValueError) as exc:
        raise SystemExit(
            f"startup recipe unavailable: {exc}"
        ) from exc
    return recipes, cfg


def _open_service_queues(
    stack: ExitStack,
    cfg: WorkflowConfig,
    runtime: RuntimeStatus,
    idle_scheduler: render_loops.IdleJobScheduler | None,
) -> tuple[jobs.SubmittedJobQueue, jobs.IdleJobQueue]:
    """Open the persistent job queues, requeueing work a previous process
    left running."""
    submitted_jobs = stack.enter_context(
        jobs.SubmittedJobQueue(cfg.state_dir)
    )
    recovered = submitted_jobs.recover_running()
    if recovered:
        logger.warning(
            "requeued %d interrupted submitted job(s)",
            recovered,
        )
    idle_queue = stack.enter_context(
        jobs.IdleJobQueue(cfg.state_dir)
    )
    recovered_idle = idle_queue.recover_running()
    if recovered_idle:
        logger.warning(
            "requeued %d interrupted idle job(s)",
            recovered_idle,
        )
    if idle_scheduler is not None:
        idle_scheduler.adopt_existing(idle_queue)
        render_loops.update_idle_status(idle_queue, runtime)
    return submitted_jobs, idle_queue


def _start_service_endpoints(
    stack: ExitStack,
    args: argparse.Namespace,
    cfg: WorkflowConfig,
    runtime: RuntimeStatus,
    submitted_jobs: jobs.SubmittedJobQueue,
    recipes: RecipeStore | None,
    idle_output_dir: str,
    stop_event: threading.Event,
) -> None:
    """Serve the HTTP API and, when enabled, the MCP endpoint."""
    db = ControlPlaneDatabase(cfg.state_dir, database_url=cfg.database_url)
    stack.callback(db.close)
    # media-dir is the blob store: on disk its root, otherwise the container
    # holding the same tree (docs/architecture/storage.md).
    media_root = output_paths.media_root(cfg.job_output_dir)
    blob_store = build_blob_store(
        StorageConfig.from_mapping(cfg.storage_config or None),
        default_disk_root=media_root,
    )
    storage_outputs.bind(media_root, blob_store)
    areas = (
        f"{Path(cfg.job_output_dir).expanduser().resolve().relative_to(media_root).as_posix()}/",
        layout.SYSTEM_AREA,
    )
    auth_config = AuthConfig.from_mapping(cfg.auth_config or None)
    stack.enter_context(
        HttpApiServer(
            cfg.api_host,
            cfg.api_port,
            ImageCatalog(blob_store, state_dir=cfg.state_dir, areas=areas),
            runtime,
            submitted_jobs,
            cfg,
            image_describer=lambda data, content_type: describe_image(
                cfg.snapshot(),
                data,
                content_type,
            ),
            recipes=recipes,
            config_path=args.config,
            config_valid=render_loops.config_destinations(),
            auth_config=auth_config,
            db=db,
            watch_storage=True,
        )
    )
    if cfg.mcp_enabled:
        stack.enter_context(
            McpHttpServer(
                cfg.mcp_host,
                cfg.mcp_port,
                api_base_url=loopback_http_url(
                    cfg.api_host,
                    cfg.api_port,
                ),
                auth_enabled=auth_config.enabled,
                failure_callback=stop_event.set,
            )
        )


def _await_service_start(
    stack: ExitStack,
    cfg: WorkflowConfig,
    runtime: RuntimeStatus,
    submitted_jobs: jobs.SubmittedJobQueue,
    idle_queue: jobs.IdleJobQueue,
    idle_scheduler: render_loops.IdleJobScheduler | None,
    idle_output_dir: str,
    stop_event: threading.Event,
) -> bool:
    """Wait until models can render and the deployment lets this release
    start; ``False`` when a shutdown was requested first."""
    runtime.output_writer = stack.enter_context(OutputWriter())
    journal = os.environ.get(DEPLOYMENT_JOURNAL_ENV)
    if (
        journal
        and deployment_transaction_abandoned(Path(journal))
    ):
        raise OSError(
            f"deployment transaction requires recovery: {journal}"
        )
    if not render_loops.await_render_readiness(cfg, runtime, stop_event, idle_output_dir):
        return False
    render_loops.wait_for_deployment_start(stop_event)
    if idle_scheduler is not None:
        render_loops.update_idle_status(idle_queue, runtime)
    return True


def _log_startup(cfg: WorkflowConfig) -> None:
    for storage in storage_status([os.fspath(output_paths.media_root(cfg.job_output_dir))]):
        if storage["level"] != "ok":
            logger.warning("disk space %s: %.1f GiB free on %s", storage["level"], storage["free"] / 1024**3, storage["path"])
    logger.info(
        "starting device=%s batch-size=%d model-root=%s "
        "state-dir=%s prompt-batch-dir=%s",
        cfg.device,
        cfg.batch_size,
        cfg.model_root,
        cfg.state_dir,
        cfg.output_dir if cfg.save else "(saving disabled)",
    )


def _source_service_idle(base_url: str) -> tuple[str, bool]:
    """Return the running source service's instance ID and whether its source
    queue, submitted jobs, and current render are all idle."""
    def get(path: str) -> dict:
        with urllib.request.urlopen(base_url + path, timeout=8) as response:
            value = json.load(response)
        if not isinstance(value, dict):
            raise ValueError(f"{path} did not return an object")
        return value

    status = get("/v1/status")
    counts = get("/v1/jobs?limit=1").get("counts")
    if status.get("mode") != "source" or status.get("ready") is not True:
        raise ValueError("the source service is not ready")
    instance_id = status.get("instance_id")
    if not isinstance(instance_id, str) or not instance_id:
        raise ValueError("the service reported no instance ID")
    queue = status.get("queue")
    if not isinstance(queue, dict) or not isinstance(counts, dict):
        raise ValueError("the service reported no queue counts")
    values = (queue.get("pending"), counts.get("queued"), counts.get("running"))
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError("the service reported an invalid queue count")
    current = status.get("current") or {}
    return instance_id, not any(values) and current.get("source") not in ("file", "submitted")


def _check_source_drained(args: argparse.Namespace) -> int:
    """Report whether the running source service is drained.

    The service status and job counts are read before and after a read-only
    check of the source index, so work that arrives meanwhile is not missed."""
    if _resolve_input_mode(args) != "source":
        raise SystemExit("--check-source-drained requires prompt-mode 'source'")
    try:
        base_url = loopback_http_url(args.api_host, args.api_port)
        instance_id, empty = _source_service_idle(base_url)
        if empty:
            with batch.SourceQueue(
                _source_spec(args), args.state_dir, read_only=True
            ) as queue:
                empty = queue.drained()
        if empty:
            after, empty = _source_service_idle(base_url)
            if after != instance_id:
                raise ValueError("the service restarted during the check")
    except (OSError, ValueError, sqlite3.DatabaseError, batch.SourceQueueSchemaError) as exc:
        raise SystemExit(f"source drain check failed: {exc}") from exc
    print(json.dumps({"empty": empty, "instance_id": instance_id}))
    return 0


def _check_stores(args: argparse.Namespace) -> int:
    """Check, without writing, that this release opens every store in the
    configured state directory; the installer runs it before stopping the
    service it replaces."""
    state_dir = Path(args.state_dir).expanduser().resolve()
    problems = check_stores(state_dir)
    if problems:
        raise SystemExit(
            "this release cannot open these stores:\n"
            + "\n".join(f"  {problem}" for problem in problems)
        )
    print(f"stores in {state_dir} are compatible")
    return 0


def _access_tokens(args: argparse.Namespace) -> int:
    """Create, list or revoke personal access tokens in the control-plane DB."""
    db = ControlPlaneDatabase(
        Path(args.state_dir).expanduser().resolve(),
        database_url=getattr(args, "database_url", None),
    )
    try:
        store = AccessTokenStore(db)
        if args.create_access_token:
            token, secret = store.create(
                args.create_access_token,
                args.access_token_scope,
                args.access_token_days or None,
            )
            print(json.dumps({"token": token.as_json(), "secret": secret}, indent=2))
        elif args.revoke_access_token:
            if not store.revoke(args.revoke_access_token):
                raise SystemExit(f"access token not found: {args.revoke_access_token}")
            print(f"revoked {args.revoke_access_token}")
        else:
            print(json.dumps([token.as_json() for token in store.list()], indent=2))
    except (AccessTokenError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    finally:
        db.close()
    return 0


def _create_setup_code(args: argparse.Namespace) -> int:
    """Issue a single-use first-admin setup code in the control-plane DB."""
    db = ControlPlaneDatabase(
        Path(args.state_dir).expanduser().resolve(),
        database_url=getattr(args, "database_url", None),
    )
    try:
        auth = AuthService(db, AuthConfig.from_mapping(getattr(args, "auth_config", None) or None))
        code_id, code, expires_at = auth.issue_setup_code(
            ttl_minutes=args.setup_code_minutes,
        )
        print(
            json.dumps(
                {
                    "id": code_id,
                    "setup_code": code,
                    "expires_at": expires_at.isoformat(timespec="seconds"),
                },
                indent=2,
            )
        )
    except (AuthError, ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    finally:
        db.close()
    return 0


def _show_effective_config(args: argparse.Namespace) -> int:
    """Print the merged configuration after the checks a run would apply."""
    cfg = config_from_args(args)
    validation_args = argparse.Namespace(**vars(args))
    validation_mode = _resolve_input_mode(validation_args)
    _idle_prompt_seed_from_args(validation_args, validation_mode)
    _idle_output_dir_from_args(validation_args, cfg)
    print(render_effective_config(args, build_config_parser()), end="")
    return 0


def _check_run_mode(
    args: argparse.Namespace,
    cfg: WorkflowConfig,
    mode: str,
) -> None:
    if not args.reset_status and mode == "source" and not cfg.save:
        raise SystemExit("batch mode requires saving so completed lines can be resumed safely")
    if not args.reset_status and mode == "theme" and not cfg.save:
        raise SystemExit("theme mode requires saving so generation can resume safely")
    if (
        cfg.service_mode
        and not args.reset_status
        and mode == "source"
        and args.reconcile_interval == 0
    ):
        raise SystemExit(
            "service-mode source processing requires reconcile-interval greater than zero"
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.backup or args.restore_backup:
        return _run_backup_command(args)
    if args.list_profiles:
        return _print_profiles()
    if args.show_profile:
        return _print_profile(args.show_profile)
    if args.apply_profile:
        return _run_profile_update(args)
    if args.keep_pipeline_overrides:
        raise SystemExit(
            "--keep-pipeline-overrides requires a profile update"
        )
    if args.generate_config:
        if args.config:
            raise SystemExit("--config cannot be combined with --generate-config")
        path = write_config_template(args.generate_config, build_config_parser())
        print(f"wrote {path}")
        return 0
    if not args.config:
        raise SystemExit(
            "generation requires --config FILE; create one with --generate-config"
        )
    if args.show_effective_config:
        return _show_effective_config(args)
    if args.check_source_drained:
        return _check_source_drained(args)
    if args.check_stores:
        return _check_stores(args)
    if args.create_access_token or args.list_access_tokens or args.revoke_access_token:
        return _access_tokens(args)
    if args.create_setup_code:
        return _create_setup_code(args)
    _configure_logging(args.log_level, args.verbose, args.log_file)
    mode = _resolve_input_mode(args)
    source_spec = _source_spec(args) if mode == "source" else None
    cfg = config_from_args(args)
    idle_output_dir = _idle_output_dir_from_args(args, cfg)
    idle_scheduler = _idle_scheduler_from_args(
        args,
        mode,
        idle_output_dir,
    )
    recipes: RecipeStore | None = None
    _check_run_mode(args, cfg, mode)
    lock = (
        batch.OutputLock(cfg.state_dir)
        if cfg.save or args.reset_status
        else nullcontext()
    )
    runtime = (
        RuntimeStatus(mode)
        if cfg.service_mode and not args.reset_status and mode != "prompt"
        else None
    )
    stop_event = threading.Event()
    try:
        with ExitStack() as stack:
            if runtime is not None:
                _install_shutdown_handlers(stack, stop_event)
            stack.enter_context(lock)
            if not args.reset_status:
                recipes, cfg = _open_startup_recipes(args, cfg, mode)
            prepared_source_queue: batch.SourceQueue | None = None
            if runtime is not None and mode == "source":
                if source_spec is None:
                    raise RuntimeError(
                        "source mode requires a resolved source specification"
                    )
                prepared_source_queue = stack.enter_context(
                    batch.SourceQueue(source_spec, cfg.state_dir)
                )
                # A prompt file the queue cannot index is skipped, not fatal;
                # the status lists it so the Studio can show it.
                prepared_source_queue.on_invalid_files = runtime.set_invalid_source_files
                if prepared_source_queue.reconcile(
                    lambda: stop_event.is_set()
                ) is None:
                    runtime.stopping()
                    return 130
                render_loops.update_source_status(prepared_source_queue, runtime)

            submitted_jobs: jobs.SubmittedJobQueue | None = None
            idle_queue: jobs.IdleJobQueue | None = None
            if runtime is not None:
                submitted_jobs, idle_queue = _open_service_queues(
                    stack,
                    cfg,
                    runtime,
                    idle_scheduler,
                )
                # Before the HTTP, warm-up, and render threads can race into it.
                import_model_libraries()
                _start_service_endpoints(
                    stack,
                    args,
                    cfg,
                    runtime,
                    submitted_jobs,
                    recipes,
                    idle_output_dir,
                    stop_event,
                )
                if not _await_service_start(
                    stack,
                    cfg,
                    runtime,
                    submitted_jobs,
                    idle_queue,
                    idle_scheduler,
                    idle_output_dir,
                    stop_event,
                ):
                    runtime.stopping()
                    return 130
            _log_startup(cfg)
            if args.reset_status:
                return _reset_status(cfg, mode, args, source_spec)
            if mode == "prompt":
                render_loops.render(cfg)
                return 0
            if mode == "theme":
                render_loops.render_theme(cfg, args.theme, args.prompt_count, runtime, submitted_jobs, stop_event)
                result = 0
            else:
                if source_spec is None:
                    raise RuntimeError("source mode requires a resolved source specification")
                result = render_loops.run_source_queue(
                    cfg,
                    source_spec,
                    args.reconcile_interval,
                    runtime,
                    submitted_jobs,
                    stop_event,
                    prepared_source_queue,
                    idle_scheduler,
                    idle_queue,
                )
            if runtime is not None:
                # The service keeps serving submitted and idle jobs after
                # its source or theme is done.
                if submitted_jobs is None:
                    raise RuntimeError("service mode requires a submitted-job queue")
                render_loops.run_submitted_idle(cfg, submitted_jobs, runtime, stop_event, idle_scheduler, idle_queue)
                runtime.stopping()
            return result
    except KeyboardInterrupt:
        logger.warning("interrupted; the active prompt remains pending for the next run")
        return 130
    except torch.cuda.OutOfMemoryError:
        logger.error(
            "CUDA out of memory outside a tracked stage; reduce batch-size or resolution",
            exc_info=logger.isEnabledFor(logging.DEBUG),
        )
        return 1
    except (
        PipelineOutOfMemoryError,
        MemoryAdmissionError,
        batch.AlreadyRunningError,
        batch.SourceWatchError,
        batch.ThemeProgressError,
        job_requests.SubmittedJobSchemaError,
        DeviceConfigurationError,
        OSError,
        sqlite3.DatabaseError,
        ValueError,
    ) as exc:
        logger.error("%s", exc, exc_info=logger.isEnabledFor(logging.DEBUG))
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
