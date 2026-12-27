"""Local ASGI HTTP API server wrapping Imago's ControlPlane."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import socket
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import uvicorn
import uvloop

from .api.app import create_asgi_app
from .api.runtime import (
    JSON_GZIP_MIN_BYTES,
    LISTEN_BACKLOG,
    MAX_BATCH_JOB_REQUEST_BYTES,
    MAX_COMPARISON_REVIEW_REQUEST_BYTES,
    MAX_EVENT_STREAMS,
    MAX_JOB_REQUEST_BYTES,
    MAX_REGION_REQUEST_BYTES,
    UI_CONTENT_TYPES,
    matches_server_authority as _matches_server_authority,
)
from .auth.config import AuthConfig
from .auth.service import AuthService
from .comparison_runs import ComparisonStore
from .db.engine import ControlPlaneDatabase
from .edit_sessions import EditSessionStore
from .identity_references import IdentityReferenceStore
from .image_catalog import ImageCatalog
from .image_description import ImageDescription
from .jobs import SubmittedJobQueue
from .recipes import RecipeStore
from .runtime_status import RuntimeStatus
from .services import ControlPlane
from .workflow_runs import WorkflowRunStore
from .workflow_templates import WorkflowTemplateStore

if TYPE_CHECKING:
    from .workflow_config import WorkflowConfig

logger = logging.getLogger(__name__)

HTTP_SOCKET_TIMEOUT_SECONDS = 120.0
UI_ROOT = Path(__file__).with_name("web").resolve()

__all__ = [
    "HTTP_SOCKET_TIMEOUT_SECONDS",
    "HttpApiServer",
    "JSON_GZIP_MIN_BYTES",
    "LISTEN_BACKLOG",
    "MAX_BATCH_JOB_REQUEST_BYTES",
    "MAX_COMPARISON_REVIEW_REQUEST_BYTES",
    "MAX_EVENT_STREAMS",
    "MAX_JOB_REQUEST_BYTES",
    "MAX_REGION_REQUEST_BYTES",
    "UI_CONTENT_TYPES",
    "UI_ROOT",
    "_matches_server_authority",
]


def _bind_loopback_socket(host: str, port: int) -> socket.socket:
    """Bind a loopback IPv4/IPv6 TCP socket with an adequate listen backlog."""
    address = ipaddress.ip_address(host)
    if not address.is_loopback:
        raise ValueError("api-host must be a loopback IP address")
    family = socket.AF_INET6 if address.version == 6 else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        sock.listen(LISTEN_BACKLOG)
        sock.setblocking(False)
    except BaseException:
        sock.close()
        raise
    return sock


class _ImagoUvicornServer(uvicorn.Server):
    """Uvicorn server tuned for a dedicated background daemon thread."""

    def __init__(self, config: uvicorn.Config, ready: threading.Event) -> None:
        super().__init__(config)
        self._ready = ready
        self._loop: asyncio.AbstractEventLoop | None = None
        self._exit_event: asyncio.Event | None = None

    def install_signal_handlers(self) -> None:
        # Signal handling belongs to the main CLI thread.
        return

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        self._loop = asyncio.get_running_loop()
        self._exit_event = asyncio.Event()
        if self.should_exit:
            self._exit_event.set()
        await super().startup(sockets=sockets)
        self._ready.set()

    async def main_loop(self) -> None:
        if self._exit_event is None:
            self._exit_event = asyncio.Event()
        while not self.should_exit:
            await self._exit_event.wait()

    def request_exit(self) -> None:
        self.should_exit = True
        loop = self._loop
        exit_event = self._exit_event
        if loop is not None and exit_event is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(exit_event.set)
            except RuntimeError:
                pass


class HttpApiServer:
    """Context-managed loopback ASGI server wrapping a :class:`ControlPlane`."""

    def __init__(
        self,
        host: str,
        port: int,
        catalog: ImageCatalog,
        status: RuntimeStatus,
        submitted_jobs: SubmittedJobQueue | None = None,
        job_config: WorkflowConfig | None = None,
        deployment_marker: str | os.PathLike[str] | None = None,
        max_event_streams: int = MAX_EVENT_STREAMS,
        image_describer: Callable[[bytes, str], ImageDescription] | None = None,
        backfill_thumbnails: bool = True,
        recipes: RecipeStore | None = None,
        config_path: str | os.PathLike[str] | None = None,
        config_valid: dict[str, str] | None = None,
        identity_references: IdentityReferenceStore | None = None,
        comparison_store: ComparisonStore | None = None,
        workflow_templates: WorkflowTemplateStore | None = None,
        workflow_run_store: WorkflowRunStore | None = None,
        edit_session_store: EditSessionStore | None = None,
        region_redrawer: Callable[..., Any] | None = None,
        auth_config: AuthConfig | None = None,
        auth_service: AuthService | None = None,
        db: ControlPlaneDatabase | None = None,
        watch_storage: bool = False,
    ):
        self.host = host
        self.watch_storage = watch_storage
        self.port = port
        self.control_plane = ControlPlane(
            catalog=catalog,
            status=status,
            submitted_jobs=submitted_jobs,
            job_config=job_config,
            deployment_marker=deployment_marker,
            max_event_streams=max_event_streams,
            image_describer=image_describer,
            backfill_thumbnails=backfill_thumbnails,
            recipes=recipes,
            config_path=config_path,
            config_valid=config_valid,
            identity_references=identity_references,
            comparison_store=comparison_store,
            workflow_templates=workflow_templates,
            workflow_run_store=workflow_run_store,
            edit_session_store=edit_session_store,
            region_redrawer=region_redrawer,
            auth_config=auth_config,
            auth_service=auth_service,
            db=db,
        )
        self.defaults_service = self.control_plane.defaults_service
        self.run_service = self.control_plane.run_service
        self.storage_service = self.control_plane.storage_service
        self.auth = self.control_plane.auth
        self.access_tokens = self.control_plane.access_tokens

        # Store and runtime handles exposed for callers and tests.
        self.backfill_thumbnails = self.control_plane.backfill_thumbnails
        self.catalog = self.control_plane.catalog
        self.status = self.control_plane.status
        self.favorites = self.control_plane.favorites
        self.image_describer = self.control_plane.image_describer
        self.submitted_jobs = self.control_plane.submitted_jobs
        self.job_config = self.control_plane.job_config
        self.workflow_templates = self.control_plane.workflow_templates
        self.workflow_runs = self.control_plane.workflow_runs
        self.edit_sessions = self.control_plane.edit_sessions
        self.comparisons = self.control_plane.comparisons
        self.identity_references = self.control_plane.identity_references
        self.recipes = self.control_plane.recipes
        self.deployment_marker = self.control_plane.deployment_marker
        self.deployment_journal = self.control_plane.deployment_journal
        self.events = self.control_plane.events

        self._socket: socket.socket | None = None
        self._address: tuple[str, int] | None = None
        self._server: _ImagoUvicornServer | None = None
        self._thread: threading.Thread | None = None
        self._switch_interval = sys.getswitchinterval()

    @property
    def address(self) -> tuple[str, int]:
        if self._address is None:
            raise RuntimeError("HTTP API is not running")
        return self._address

    def __enter__(self) -> HttpApiServer:
        # A render holds the GIL while launching kernels; a 1 ms switch
        # interval lets the ASGI event loop answer requests mid-render.
        self._switch_interval = sys.getswitchinterval()
        sys.setswitchinterval(min(self._switch_interval, 0.001))
        try:
            if self.submitted_jobs is not None:
                self.run_service.prune_all()
            sock = _bind_loopback_socket(self.host, self.port)
            self._socket = sock
            bound_host, bound_port = sock.getsockname()[:2]
            self._address = (str(bound_host), int(bound_port))

            asgi_app = create_asgi_app(
                self.control_plane,
                server_address_getter=lambda: self.address,
                ui_root_getter=lambda: UI_ROOT,
            )
            config = uvicorn.Config(
                asgi_app,
                host=str(bound_host),
                port=int(bound_port),
                http="httptools",
                loop="uvloop",
                log_config=None,
                access_log=False,
                server_header=False,
                date_header=True,
                timeout_keep_alive=int(HTTP_SOCKET_TIMEOUT_SECONDS),
                timeout_graceful_shutdown=5,
                lifespan="off",
            )
            ready = threading.Event()
            startup_errors: list[BaseException] = []
            server = _ImagoUvicornServer(config, ready)
            self._server = server

            def _serve() -> None:
                try:
                    asyncio.run(
                        server.serve(sockets=[sock]),
                        loop_factory=uvloop.new_event_loop,
                    )
                except BaseException as exc:  # pragma: no cover - defensive
                    startup_errors.append(exc)
                finally:
                    ready.set()

            self._thread = threading.Thread(
                target=_serve,
                name="imago-http-api",
                daemon=True,
            )
            self.control_plane.attach_observers()
            self._thread.start()
            ready.wait(timeout=10.0)
            if startup_errors:
                raise startup_errors[0]
            if not server.started:
                raise RuntimeError("HTTP API failed to start")

            if self.watch_storage:
                # The service follows the store's changes; reads then never
                # list it (docs/architecture/storage.md).
                self.catalog.start()
            if self.backfill_thumbnails:
                threading.Thread(
                    target=self.control_plane._backfill_thumbnails,
                    name="thumbnail-backfill",
                    daemon=True,
                ).start()
                if self.job_config is not None:
                    threading.Thread(
                        target=self.defaults_service.warm_caches,
                        kwargs={
                            "include_comparisons": self.submitted_jobs is not None
                        },
                        name="composer-options-warm",
                        daemon=True,
                    ).start()
        except BaseException:
            self._shutdown()
            raise
        host, port = self.address
        display_host = f"[{host}]" if ":" in host else host
        logger.info("HTTP API listening on http://%s:%d", display_host, port)
        return self

    def __exit__(self, *_exc: object) -> None:
        self.catalog.close()
        self.status.stopping()
        self._shutdown()

    def _shutdown(self) -> None:
        """Stop serving and publishing cleanly, whether or not serving started."""
        self.control_plane.close()
        if self._server is not None:
            self._server.request_exit()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5)
        if self._socket is not None:
            try:
                self._socket.close()
            except OSError:
                pass
        self._server = None
        self._thread = None
        self._socket = None
        self._address = None
        sys.setswitchinterval(self._switch_interval)
