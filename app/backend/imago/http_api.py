"""Local HTTP monitoring and generated-image management."""

from __future__ import annotations

import gzip
import ipaddress
import json
import logging
import os
import shutil
import socket
import sqlite3
import sys
import threading
import time
from collections.abc import Iterable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from hashlib import blake2b
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, NamedTuple
from urllib.parse import parse_qs, urlsplit


from .comparisons import (
    comparison_options,
    ComparisonNotFoundError,
    ComparisonReviewConflictError,
    InvalidComparisonRequest,
)
from .comparison_runs import ComparisonStore, summarize_comparison_run
from .workflow_templates import (
    InvalidWorkflowRunRequest,
    InvalidWorkflowTemplateRequest,
    ProtectedWorkflowTemplateError,
    WorkflowRunNotFoundError,
    WorkflowTemplateNotFoundError,
    WorkflowTemplateStore,
)
from .run_store import RunStore
from .workflow_runs import WorkflowRunStore, summarize_workflow_run
from .edit_sessions import (
    EditSessionNotFoundError,
    EditSessionStore,
    InvalidEditSessionRequest,
    summarize_edit_session,
)
from .deployment import (
    DEPLOYMENT_JOURNAL_ENV,
    DEPLOYMENT_MARKER_ENV,
    deployment_active,
)
from .backup import storage_status
from .output_paths import (
    COMPARISON_OUTPUT_DIRECTORY,
    comparison_run_id_from_subdir,
    job_scope_from_subdir,
)
from .events import DEFAULT_MAX_SUBSCRIBERS, EventHub, SubscriberLimitError
from .favorites import FavoriteStore
from .image_description import (
    ImageDescription,
    InvalidImageDescription,
    MAX_UPLOAD_BYTES as MAX_IMAGE_DESCRIPTION_BYTES,
    SUPPORTED_CONTENT_TYPES as IMAGE_DESCRIPTION_CONTENT_TYPES,
)
from .identity_references import (
    IdentityReferenceStore,
    InvalidIdentityReference,
)
from .jobs import JobNotCancellableError, JobNotFoundError, SubmittedJob, SubmittedJobQueue
from .job_requests import InvalidJobRequest, SubmittedJobSchemaError
from .recipes import (
    InvalidRecipeRequest,
    ProtectedRecipeError,
    Recipe,
    RecipeNotFoundError,
    RecipeStore,
)

if TYPE_CHECKING:
    from .workflow_config import WorkflowConfig

from .image_catalog import (
    ArchiveTooLargeError,
    GenerationDataNotFoundError,
    ImageCatalog,
    ImageNotFoundError,
    ImageRecord,
    InvalidGenerationDataError,
    InvalidImageRequest,
)
from . import composer_options
from .backends.base import FEATURE_SETTINGS
from .composer_options import (
    _ModelLibraryCache,
    generation_defaults,
)
from .runtime_status import (
    RuntimeStatus,
)
from .http_routes.comparisons import ComparisonRoutes
from .http_routes.images import ImageRoutes
from .http_routes.jobs import JobRoutes
from .http_routes.recipes import RecipeRoutes
from .http_routes.references import ReferenceRoutes
from .http_routes.regions import RedrawPreviewStore, RegionRoutes
from .http_routes.service import ServiceRoutes
from .http_routes.edit_sessions import EditSessionRoutes
from .http_routes.workflows import WorkflowRoutes
from .residency import MemoryAdmissionError

logger = logging.getLogger(__name__)

# Smaller JSON bodies fit a TCP window; compressing them only adds latency.
JSON_GZIP_MIN_BYTES = 1_024
# The kernel accept queue. The stdlib default of 5 is far below what a gallery
# page opens at once, and the overflow is dropped rather than refused, costing
# the client a full SYN-retransmission timeout.
LISTEN_BACKLOG = 128
MAX_JOB_REQUEST_BYTES = 64 * 1024
MAX_BATCH_JOB_REQUEST_BYTES = 2 * 1024 * 1024
#: Region detection, segmentation and redraw requests carry images inline.
MAX_REGION_REQUEST_BYTES = 40 * 1024 * 1024
# A 32-case review can contain 68,000 Unicode characters of valid notes.
MAX_COMPARISON_REVIEW_REQUEST_BYTES = 512 * 1024
MAX_EVENT_STREAMS = DEFAULT_MAX_SUBSCRIBERS
HTTP_SOCKET_TIMEOUT_SECONDS = 120.0
STORAGE_STATUS_CACHE_SECONDS = 30.0
_ORIGINAL_BUILD_COMPOSER_OPTIONS = composer_options.build_composer_options


UI_ROOT = Path(__file__).with_name("web").resolve()
UI_CONTENT_TYPES = {
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".map": "application/json; charset=utf-8",
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".webp": "image/webp",
    ".webmanifest": "application/manifest+json",
    ".woff2": "font/woff2",
}


class _BacklogThreadingHTTPServer(ThreadingHTTPServer):
    # socketserver defaults the listen backlog to 5. A gallery page opens far
    # more connections than that at once, and an overflowing accept queue is
    # dropped silently rather than refused, so the client only recovers on its
    # SYN retransmission about a second later.
    request_queue_size = LISTEN_BACKLOG


class _IPv6ThreadingHTTPServer(_BacklogThreadingHTTPServer):
    address_family = socket.AF_INET6


def _matches_server_authority(
    authority: str,
    expected_host: str,
    expected_port: int,
) -> bool:
    if not authority or authority != authority.strip():
        return False
    try:
        parsed = urlsplit(f"//{authority}")
        if (
            parsed.username is not None
            or parsed.password is not None
            or parsed.path
            or parsed.query
            or parsed.fragment
            or parsed.port != expected_port
        ):
            return False
        request_address = ipaddress.ip_address(parsed.hostname or "")
        server_address = ipaddress.ip_address(expected_host)
    except ValueError:
        return False
    return request_address == server_address


class Request(NamedTuple):
    """A routed request: a POST or PUT carries its body (JSON or the raw
    upload) once it was read; a GET or DELETE has none."""

    target: Any
    parts: list[str]
    body: Any
    content_type: str


@dataclass(frozen=True)
class Route:
    """One endpoint: the requests it serves (``matches(target, parts)``), the
    call it makes and the services it needs (without them the endpoint does
    not exist); for a POST or PUT also its body kind (``json`` or an
    ``image`` upload), size limit and accepted query keys.

    ``invalid`` is the error code an invalid request (one of
    :data:`INVALID_REQUEST_ERRORS`) answers with, instead of its own;
    ``store_error`` the code and message a store failure answers with."""

    matches: Callable[[Any, list[str]], bool]
    call: Callable[[Any, Request], None]
    requires: tuple[str, ...] = ()
    body: str = "json"
    max_bytes: int = MAX_JOB_REQUEST_BYTES
    query: frozenset[str] = frozenset()
    invalid: str | None = None
    store_error: tuple[str, str] | None = None


def _handler(name: str) -> Callable[[Any, Request], None]:
    """A GET route's call: handler method ``name`` with the target and parts."""

    def call(handler: Any, request: Request) -> None:
        getattr(handler, name)(request.target, request.parts)

    return call


#: The services every job-producing endpoint needs.
_JOB_SERVICES = ("submitted_jobs", "job_config")
#: The services the reference endpoints need.
_REFERENCE_SERVICES = ("identity_references",)

#: The code and message a store failure answers with, by store, for the
#: reads; each write names what could not be done.
_TEMPLATE_STORE_ERROR = ("workflow_template_store_error", "workflow templates are unavailable")
_WORKFLOW_RUNS_UNAVAILABLE = ("workflow_run_store_error", "workflow runs are unavailable")
_COMPARISONS_UNAVAILABLE = ("comparison_store_error", "comparison history is unavailable")
_EDIT_SESSIONS_UNAVAILABLE = ("edit_session_store_error", "edit sessions are unavailable")


class HandlerCore(BaseHTTPRequestHandler):
    """Shared HTTP plumbing and routing; endpoints live in ``imago.http_routes``."""

    #: The owning server; set on the per-server subclass by
    #: ``HttpApiServer._handler_type``.
    api: "HttpApiServer"
    #: Whether the current request's response began, so a late failure
    #: does not write a second one.
    _responded = False

    def send_response(self, code: int, message: str | None = None) -> None:
        self._responded = True
        super().send_response(code, message)

    def handle_one_request(self) -> None:
        try:
            super().handle_one_request()
        except ConnectionError:
            # The client closed the connection mid-response (a closed tab, an
            # aborted fetch); there is nobody left to send an error to.
            self.close_connection = True

    @property
    def catalog(self) -> Any:
        return self.api.catalog

    @property
    def favorites(self) -> Any:
        return self.api.favorites

    @property
    def runtime(self) -> Any:
        return self.api.status

    @property
    def events(self) -> Any:
        return self.api.events

    @property
    def recipes(self) -> Any:
        return self.api.recipes

    @property
    def comparisons(self) -> Any:
        return self.api.comparisons

    @property
    def workflow_templates(self) -> Any:
        return self.api.workflow_templates

    @property
    def workflow_runs(self) -> Any:
        return self.api.workflow_runs

    @property
    def edit_sessions(self) -> Any:
        return self.api.edit_sessions

    @property
    def submitted_jobs(self) -> Any:
        return self.api.submitted_jobs

    @property
    def job_config(self) -> Any:
        return self.api.job_config

    @property
    def deployment_marker(self) -> Any:
        return self.api.deployment_marker

    @property
    def deployment_journal(self) -> Any:
        return self.api.deployment_journal

    @property
    def image_describer(self) -> Any:
        return self.api.image_describer

    @property
    def identity_references(self) -> Any:
        return self.api.identity_references

    @property
    def description_gate(self) -> Any:
        return self.api._description_gate

    server_version = "imago"
    sys_version = ""

    # Keep-alive matters here: a gallery page pulls dozens of
    # thumbnails, and HTTP/1.0 forced a fresh connection for each one.
    protocol_version = "HTTP/1.1"
    # Without a socket timeout, every idle keep-alive connection or
    # stalled request body pins a server thread forever. Event streams
    # write a heartbeat well inside this window.
    timeout = HTTP_SOCKET_TIMEOUT_SECONDS

    def parse_request(self) -> bool:
        if not super().parse_request():
            return False
        authorities = self.headers.get_all("Host", [])
        host, port = self.server.server_address[:2]
        if (
            len(authorities) == 1
            and _matches_server_authority(
                authorities[0],
                str(host),
                int(port),
            )
        ):
            return True
        self.send_error(
            HTTPStatus.MISDIRECTED_REQUEST,
            "request authority does not match the local API",
        )
        self.close_connection = True
        return False

    def setup(self) -> None:
        super().setup()
        # Headers and small JSON bodies are separate writes. Disabling
        # Nagle avoids a ~40 ms delayed-ACK stall on reused sockets.
        self.connection.setsockopt(
            socket.IPPROTO_TCP,
            socket.TCP_NODELAY,
            1,
        )

    def log_request(
        self,
        code: int | str = "-",
        size: int | str = "-",
    ) -> None:
        path = urlsplit(self.path).path
        quiet_poll = (
            code == HTTPStatus.OK
            and self.command == "GET"
            and path in {"/health", "/v1/status", "/v1/jobs"}
        )
        log = logger.debug if quiet_poll else logger.info
        log(
            'HTTP %s - "%s" %s %s',
            self.address_string(),
            self.requestline,
            code,
            size,
        )

    def log_message(self, format: str, *args: object) -> None:
        logger.info("HTTP %s - %s", self.address_string(), format % args)

    def _headers(
        self,
        status: HTTPStatus,
        content_type: str,
        length: int,
        *,
        cache_control: str = "no-store",
        disposition: str | None = None,
        etag: str | None = None,
        content_encoding: str | None = None,
        vary: str | None = None,
    ) -> None:
        self.send_response(status)
        if self.close_connection:
            # Tell the client too, otherwise it waits for a reply that
            # can never arrive on a socket about to be closed.
            self.send_header("Connection", "close")
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", cache_control)
        if etag is not None:
            self.send_header("ETag", etag)
        if content_encoding is not None:
            self.send_header("Content-Encoding", content_encoding)
        if vary is not None:
            self.send_header("Vary", vary)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; "
            "img-src 'self' blob: data:; "
            "style-src 'self'; "
            "script-src 'self'; "
            "connect-src 'self'; "
            "object-src 'none'; "
            "base-uri 'none'; "
            "frame-ancestors 'none'; "
            "form-action 'none'",
        )
        if disposition is not None:
            self.send_header("Content-Disposition", disposition)
        self.end_headers()

    def _accepted_encodings(self) -> dict[str, float]:
        encodings: dict[str, float] = {}
        for item in self.headers.get("Accept-Encoding", "").split(","):
            coding, *parameters = item.strip().lower().split(";")
            coding = coding.strip()
            if not coding:
                continue
            quality = 1.0
            for parameter in parameters:
                name, separator, value = parameter.strip().partition("=")
                if name.strip() == "q" and separator:
                    try:
                        quality = float(value)
                    except ValueError:
                        quality = 0.0
            encodings[coding] = quality if 0 <= quality <= 1 else 0.0
        return encodings

    def _json(
        self,
        status: HTTPStatus,
        body: dict[str, Any],
        *,
        cache_control: str = "no-store",
        etag: str | None = None,
        revalidate: bool = False,
    ) -> None:
        """Send JSON, gzip-compressed when large and accepted.

        ``revalidate`` derives an ETag from the body so unchanged
        configuration answers a conditional request with 304. Each
        content-coding gets its own strong ETag, as HTTP requires.
        """
        encodings = self._accepted_encodings()
        variant = (
            "gzip"
            if encodings.get("gzip", encodings.get("*", 0.0)) > 0
            else "identity"
        )
        if etag is not None:
            if etag.endswith('"'):
                etag = f'{etag[:-1]}-{variant}"'
            if self._matches_etag(etag):
                self._not_modified(etag, cache_control, "Accept-Encoding")
                return
        raw = json.dumps(
            body,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
        large = len(raw) >= JSON_GZIP_MIN_BYTES
        coding = "gzip" if large and variant == "gzip" else None
        if revalidate and etag is None:
            digest = blake2b(raw, digest_size=16).hexdigest()
            etag = f'"{digest}-{variant}"'
            cache_control = "private, no-cache"
            if self._matches_etag(etag):
                self._not_modified(etag, cache_control, "Accept-Encoding")
                return
        vary = "Accept-Encoding" if large or etag is not None else None
        if coding is not None:
            raw = gzip.compress(raw, compresslevel=5, mtime=0)
        self._headers(
            status, "application/json; charset=utf-8", len(raw),
            cache_control=cache_control, etag=etag,
            content_encoding=coding, vary=vary,
        )
        self.wfile.write(raw)

    def _domain_error(self, exc: Exception) -> None:
        """Answer one of :data:`DOMAIN_ERRORS` as the table says."""
        status, code, message = next(
            (status, code, message) for kind, status, code, message in DOMAIN_ERRORS
            if isinstance(exc, kind)
        )
        self._error(status, code, message(exc))

    def _server_error(self, code: str, message: str, log: str, *log_args: object) -> None:
        """Log the failure behind a 500 with its traceback, then answer it."""
        logger.exception(log, *log_args)
        self._error(HTTPStatus.INTERNAL_SERVER_ERROR, code, message)

    def _error(
        self,
        status: HTTPStatus,
        code: str,
        message: str,
    ) -> None:
        # A rejected request may still have an unread body sitting in
        # the socket, which would be parsed as the next request on a
        # kept-alive connection.
        if self.command in {"POST", "PUT", "PATCH"}:
            self.close_connection = True
        self._json(
            status,
            {"error": {"code": code, "message": message}},
        )

    def _not_modified(
        self, etag: str, cache_control: str, vary: str | None = None,
    ) -> None:
        self.send_response(HTTPStatus.NOT_MODIFIED)
        self.send_header("ETag", etag)
        self.send_header("Cache-Control", cache_control)
        if vary is not None:
            self.send_header("Vary", vary)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _matches_etag(self, etag: str) -> bool:
        header = self.headers.get("If-None-Match")
        if not header:
            return False
        candidates = {
            value.strip().removeprefix("W/")
            for value in header.split(",")
        }
        return etag in candidates or "*" in candidates

    def _file(
        self,
        path: Path,
        content_type: str,
        *,
        disposition: str | None = None,
        cache_control: str = "no-store",
        etag: str | None = None,
        expected_record: ImageRecord | None = None,
        content_encoding: str | None = None,
        vary: str | None = None,
    ) -> None:
        try:
            if (
                expected_record is None
                and etag is not None
                and self._matches_etag(etag)
            ):
                self._not_modified(etag, cache_control, vary)
                return
            with path.open("rb") as fh:
                stat = os.fstat(fh.fileno())
                if expected_record is not None and (
                    stat.st_dev != expected_record.device
                    or stat.st_ino != expected_record.inode
                    or stat.st_size != expected_record.size
                    or stat.st_mtime_ns != expected_record.mtime_ns
                    or stat.st_ctime_ns != expected_record.ctime_ns
                ):
                    raise FileNotFoundError(
                        "image revision changed before it was opened"
                    )
                if etag is not None and self._matches_etag(etag):
                    self._not_modified(etag, cache_control, vary)
                    return
                self._headers(
                    HTTPStatus.OK,
                    content_type,
                    stat.st_size,
                    cache_control=cache_control,
                    disposition=disposition,
                    etag=etag,
                    content_encoding=content_encoding,
                    vary=vary,
                )
                if self.command != "HEAD":
                    shutil.copyfileobj(fh, self.wfile)
        except FileNotFoundError:
            self._error(
                HTTPStatus.NOT_FOUND,
                "image_not_found",
                "image no longer exists",
            )
        except (ConnectionError, TimeoutError):
            # The declared Content-Length can no longer be satisfied,
            # so the connection cannot carry another request.
            self.close_connection = True
            logger.debug(
                "HTTP client disconnected while streaming %s",
                path,
            )

    def _ui(self, request_path: str) -> bool:
        if request_path == "/":
            relative = Path("index.html")
        elif request_path.startswith("/assets/"):
            relative = Path(request_path.removeprefix("/"))
        elif request_path in {"/favicon.svg", "/site.webmanifest"}:
            relative = Path(request_path.removeprefix("/"))
        else:
            return False
        if (
            not relative.parts
            or any(
                part in {"", ".", ".."} or part.startswith(".")
                for part in relative.parts
            )
        ):
            return False
        candidate = (UI_ROOT / relative).resolve()
        try:
            candidate.relative_to(UI_ROOT)
        except ValueError:
            return False
        if not candidate.is_file() or candidate.is_symlink():
            return False
        content_type = UI_CONTENT_TYPES.get(candidate.suffix.lower())
        if content_type is None:
            return False
        original_stat = candidate.stat()
        encodings = self._accepted_encodings()
        identity_quality = encodings.get(
            "identity", 0.0 if encodings.get("*") == 0 else 0.001,
        )
        choices = [(identity_quality, 0, candidate, None)]
        for preference, coding, suffix in ((1, "gzip", ".gz"), (2, "br", ".br")):
            quality = encodings.get(coding, encodings.get("*", 0.0))
            compressed = candidate.with_name(candidate.name + suffix)
            if (
                quality > 0 and compressed.is_file()
                and not compressed.is_symlink()
                and compressed.stat().st_mtime_ns >= original_stat.st_mtime_ns
            ):
                choices.append((quality, preference, compressed, coding))
        quality, _preference, representation, coding = max(choices)
        if quality <= 0:
            self._error(
                HTTPStatus.NOT_ACCEPTABLE, "not_acceptable",
                "no acceptable asset encoding is available",
            )
            return True
        representation_stat = representation.stat()
        self._file(
            representation,
            content_type,
            content_encoding=coding,
            vary="Accept-Encoding",
            etag=(
                f'"asset-{representation_stat.st_dev:x}-'
                f'{representation_stat.st_ino:x}-'
                f'{representation_stat.st_mtime_ns:x}-'
                f'{representation_stat.st_ctime_ns:x}-'
                f'{representation_stat.st_size:x}-{coding or "identity"}"'
            ),
            cache_control=(
                "public, max-age=31536000, immutable"
                if relative.parts[0] == "assets"
                else "no-cache"
            ),
        )
        return True

    @staticmethod
    def _query(
        raw_query: str,
        allowed: set[str],
    ) -> dict[str, str]:
        parsed = parse_qs(raw_query, keep_blank_values=True)
        unknown = set(parsed) - allowed
        if unknown:
            raise InvalidImageRequest(
                f"unknown query parameter: {sorted(unknown)[0]}"
            )
        if any(len(values) != 1 for values in parsed.values()):
            raise InvalidImageRequest(
                "query parameters may be supplied only once"
            )
        return {key: values[0] for key, values in parsed.items()}

    @staticmethod
    def _limit(query: dict[str, str], default: int) -> int:
        """The ``limit`` query parameter as an integer; the listing checks its range."""
        try:
            return int(query.get("limit", default))
        except ValueError as exc:
            raise InvalidImageRequest("limit must be an integer") from exc

    @staticmethod
    def _flag(value: str | None, name: str) -> bool:
        """Read a boolean query parameter strictly.

        A typo such as ``?favorite=yes`` silently returning the whole
        library is worse than a 400, so only the two spellings the
        interface emits are accepted.
        """
        if value is None:
            return False
        if value in {"true", "1"}:
            return True
        if value in {"false", "0", ""}:
            return False
        raise InvalidImageRequest(f"{name} must be true or false")

    #: GET endpoints in match order: exact paths first, then paths with identifiers.
    _GET_ROUTES: tuple[Route, ...] = (
        Route(lambda target, _: target.path == "/health", _handler("_get_health")),
        Route(lambda target, _: target.path == "/v1/status", _handler("_get_status")),
        Route(lambda target, _: target.path == "/v1/performance", _handler("_get_performance")),
        Route(lambda target, _: target.path == "/v1/memory", _handler("_get_memory")),
        Route(lambda target, _: target.path == "/v1/defaults", _handler("_get_defaults"), requires=("job_config",)),
        Route(lambda target, _: target.path == "/v1/loras", _handler("_get_loras"), requires=("job_config",)),
        Route(lambda target, _: target.path == "/v1/models", _handler("_get_models"), requires=("job_config",)),
        Route(lambda target, _: target.path == "/v1/capabilities", _handler("_get_capabilities"), requires=("job_config",)),
        Route(lambda target, _: target.path == "/v1/recipes", _handler("_get_recipes")),
        Route(
            lambda target, _: target.path == "/v1/comparisons/options", _handler("_get_comparisons_options"),
            requires=_JOB_SERVICES, invalid="invalid_request", store_error=_COMPARISONS_UNAVAILABLE,
        ),
        Route(
            lambda target, _: target.path == "/v1/comparisons", _handler("_get_comparisons"),
            requires=_JOB_SERVICES, invalid="invalid_request", store_error=_COMPARISONS_UNAVAILABLE,
        ),
        Route(
            lambda target, _: target.path == "/v1/workflow-templates", _handler("_get_workflow_templates"),
            store_error=_TEMPLATE_STORE_ERROR,
        ),
        Route(
            lambda target, _: target.path == "/v1/workflow-runs", _handler("_get_workflow_runs"),
            requires=_JOB_SERVICES, invalid="invalid_request", store_error=_WORKFLOW_RUNS_UNAVAILABLE,
        ),
        Route(
            lambda target, _: target.path == "/v1/edit-sessions", _handler("_get_edit_sessions"),
            requires=_JOB_SERVICES, invalid="invalid_request", store_error=_EDIT_SESSIONS_UNAVAILABLE,
        ),
        Route(lambda target, _: target.path == "/v1/regions/capabilities", _handler("_get_regions_capabilities")),
        Route(
            lambda target, _: target.path == "/v1/identity-references", _handler("_get_identity_references"),
            requires=_REFERENCE_SERVICES,
        ),
        Route(lambda target, _: target.path == "/v1/events", _handler("_get_events")),
        Route(lambda target, _: target.path == "/v1/jobs", _handler("_get_jobs"), requires=("submitted_jobs",)),
        Route(lambda target, _: target.path == "/v1/images", _handler("_get_images")),
        Route(lambda target, _: target.path == "/v1/images/resolve", _handler("_get_image_resolve")),
        Route(
            lambda _, parts: len(parts) == 4 and parts[:2] == ["v1", "comparisons"] and (parts[3] == "export"),
            _handler("_get_comparison_export"),
            requires=_JOB_SERVICES, store_error=("comparison_store_error", "comparison export is unavailable"),
        ),
        Route(
            lambda _, parts: len(parts) == 3 and parts[:2] == ["v1", "comparisons"], _handler("_get_comparison"),
            requires=_JOB_SERVICES, store_error=_COMPARISONS_UNAVAILABLE,
        ),
        Route(lambda _, parts: len(parts) == 5 and parts[:2] == ["v1", "workflow-templates"] and parts[3] == "previews", _handler("_get_workflow_template_preview")),
        Route(
            lambda _, parts: len(parts) == 3 and parts[:2] == ["v1", "workflow-runs"], _handler("_get_workflow_run"),
            requires=_JOB_SERVICES, store_error=_WORKFLOW_RUNS_UNAVAILABLE,
        ),
        Route(
            lambda _, parts: len(parts) == 3 and parts[:2] == ["v1", "edit-sessions"], _handler("_get_edit_session"),
            requires=_JOB_SERVICES, store_error=_EDIT_SESSIONS_UNAVAILABLE,
        ),
        Route(lambda _, parts: len(parts) == 4 and parts[:3] == ["v1", "regions", "previews"], _handler("_get_region_preview")),
        Route(
            lambda _, parts: len(parts) == 4 and parts[:2] == ["v1", "identity-references"] and (parts[3] == "thumbnail"),
            _handler("_get_identity_reference_thumbnail"), requires=_REFERENCE_SERVICES,
        ),
        Route(
            lambda _, parts: len(parts) == 3 and parts[:2] == ["v1", "identity-references"],
            _handler("_get_identity_reference"), requires=_REFERENCE_SERVICES,
        ),
        Route(
            lambda _, parts: len(parts) == 4 and parts[:2] == ["v1", "jobs"] and (parts[3] == "program"),
            _handler("_get_job_program"), requires=_JOB_SERVICES,
        ),
        Route(lambda _, parts: len(parts) == 3 and parts[:2] == ["v1", "jobs"], _handler("_get_job"), requires=("submitted_jobs",)),
        Route(lambda _, parts: len(parts) >= 3 and parts[:2] == ["v1", "images"], _handler("_get_image")),
    )
    #: DELETE endpoints in match order.
    _DELETE_ROUTES: tuple[Route, ...] = (
        Route(
            lambda _, parts: len(parts) == 3 and parts[:2] == ["v1", "comparisons"],
            lambda h, r: h._delete_comparison(parts=r.parts, target=r.target),
            requires=_JOB_SERVICES, store_error=("comparison_store_error", "comparison could not be deleted"),
        ),
        Route(
            lambda _, parts: len(parts) == 3 and parts[:2] == ["v1", "workflow-runs"],
            lambda h, r: h._delete_workflow_run(parts=r.parts, target=r.target),
            requires=_JOB_SERVICES, store_error=("workflow_run_store_error", "workflow run could not be deleted"),
        ),
        Route(
            lambda target, parts: len(parts) == 5 and parts[:2] == ["v1", "edit-sessions"] and parts[3] == "turns" and not target.query,
            lambda h, r: h._delete_edit_session_turn(parts=r.parts),
            requires=("submitted_jobs",),
            store_error=("edit_session_store_error", "edit turn could not be deleted"),
        ),
        Route(
            lambda target, parts: len(parts) == 3 and parts[:2] == ["v1", "edit-sessions"] and not target.query,
            lambda h, r: h._delete_edit_session(parts=r.parts),
            requires=("submitted_jobs",),
            store_error=("edit_session_store_error", "edit session could not be deleted"),
        ),
        Route(
            lambda target, parts: len(parts) == 4 and parts[:2] == ["v1", "workflow-templates"] and parts[3] == "preview" and not target.query,
            lambda h, r: h._delete_workflow_template_preview(parts=r.parts),
            store_error=_TEMPLATE_STORE_ERROR,
        ),
        Route(
            lambda target, parts: len(parts) == 3 and parts[:2] == ["v1", "workflow-templates"] and not target.query,
            lambda h, r: h._delete_workflow_template(parts=r.parts),
            store_error=_TEMPLATE_STORE_ERROR,
        ),
        Route(
            lambda target, parts: len(parts) == 3 and parts[:2] == ["v1", "recipes"] and not target.query,
            lambda h, r: h._delete_recipe(parts=r.parts),
        ),
        Route(
            lambda target, _: target.path == "/v1/jobs",
            lambda h, r: h._clear_queued_jobs(r.target.query), requires=("submitted_jobs",),
        ),
        Route(
            lambda _, parts: len(parts) == 3 and parts[:2] == ["v1", "jobs"],
            lambda h, r: h._cancel_job(r.parts[2], r.target.query), requires=("submitted_jobs",),
        ),
        Route(
            lambda target, parts: len(parts) == 4 and parts[:2] == ["v1", "images"] and parts[3] == "favorite" and not target.query,
            lambda h, r: h._set_favorite(r.parts[2], False),
        ),
        Route(
            lambda target, parts: len(parts) == 3 and parts[:2] == ["v1", "images"] and not target.query,
            lambda h, r: h._delete_image(parts=r.parts),
        ),
    )
    #: PUT endpoints in match order (``/v1/images/<id>/favorite`` takes no body).
    _PUT_ROUTES: tuple[Route, ...] = (
        Route(
            lambda target, _: target.path == "/v1/defaults",
            lambda h, r: h._put_recipe_or_defaults(is_defaults=True, parts=r.parts, payload=r.body),
            requires=("job_config",),
        ),
        Route(
            lambda _, parts: len(parts) == 3 and parts[:2] == ["v1", "recipes"],
            lambda h, r: h._put_recipe_or_defaults(is_defaults=False, parts=r.parts, payload=r.body),
        ),
        Route(
            lambda _, parts: len(parts) == 3 and parts[:2] == ["v1", "workflow-templates"],
            lambda h, r: h._put_workflow_template(parts=r.parts, payload=r.body),
            store_error=_TEMPLATE_STORE_ERROR,
        ),
        Route(
            lambda _, parts: len(parts) == 3 and parts[:2] == ["v1", "comparisons"],
            lambda h, r: h._put_comparison(parts=r.parts, payload=r.body), requires=_JOB_SERVICES,
            invalid="invalid_comparison", store_error=_COMPARISONS_UNAVAILABLE,
        ),
        Route(
            lambda _, parts: len(parts) == 4 and parts[:2] == ["v1", "comparisons"] and parts[3] == "review",
            lambda h, r: h._put_comparison_review(parts=r.parts, payload=r.body),
            requires=_JOB_SERVICES, max_bytes=MAX_COMPARISON_REVIEW_REQUEST_BYTES,
            invalid="invalid_comparison_review",
            store_error=("comparison_store_error", "comparison review could not be saved"),
        ),
    )
    #: PATCH endpoints in match order.
    _PATCH_ROUTES: tuple[Route, ...] = (
        Route(
            lambda _, parts: len(parts) == 3 and parts[:2] == ["v1", "edit-sessions"],
            lambda h, r: h._patch_edit_session(parts=r.parts, payload=r.body),
            requires=_JOB_SERVICES,
            invalid="invalid_edit_session",
            store_error=("edit_session_store_error", "edit session could not be updated"),
        ),
    )
    #: POST endpoints in match order: a route serves only when every
    #: service it ``requires`` is configured; otherwise the next matches.
    _POST_ROUTES: tuple[Route, ...] = (
        Route(
            lambda target, _: target.path in {"/v1/generation/validate", "/v1/program/preview"},
            lambda h, r: h._post_generation_preview(
                is_program_preview=r.target.path == "/v1/program/preview", payload=r.body,
            ),
            requires=_JOB_SERVICES,
        ),
        Route(
            lambda target, _: target.path == "/v1/jobs/batch", lambda h, r: h._post_jobs_batch(payload=r.body),
            requires=("submitted_jobs",), max_bytes=MAX_BATCH_JOB_REQUEST_BYTES,
            store_error=("job_store_error", "submitted-job state is unavailable"),
        ),
        Route(
            lambda target, _: target.path == "/v1/jobs", lambda h, r: h._post_jobs(payload=r.body),
            requires=("submitted_jobs",), store_error=("job_store_error", "submitted-job state is unavailable"),
        ),
        Route(
            lambda _, parts: len(parts) == 4 and parts[:2] == ["v1", "jobs"] and parts[3] == "promote",
            lambda h, r: h._post_promote(parts=r.parts, payload=r.body),
            requires=_JOB_SERVICES,
        ),
        Route(lambda target, _: target.path == "/v1/images/delete", lambda h, r: h._post_bulk_delete(payload=r.body)),
        Route(lambda target, _: target.path == "/v1/images/archive", lambda h, r: h._post_archive(payload=r.body)),
        Route(lambda target, _: target.path == "/v1/recipes", lambda h, r: h._post_recipes(payload=r.body)),
        Route(
            lambda target, _: target.path == "/v1/comparisons",
            lambda h, r: h._post_comparisons(payload=r.body), requires=_JOB_SERVICES,
            invalid="invalid_comparison",
            store_error=("comparison_store_error", "comparison run could not be created"),
        ),
        Route(
            lambda target, _: target.path == "/v1/comparisons/preview",
            lambda h, r: h._post_comparison_preview(payload=r.body), requires=_JOB_SERVICES,
            invalid="invalid_comparison",
        ),
        Route(
            lambda target, _: target.path == "/v1/workflow-templates",
            lambda h, r: h._post_workflow_templates(payload=r.body), store_error=_TEMPLATE_STORE_ERROR,
        ),
        Route(
            lambda _, parts: len(parts) == 4 and parts[:2] == ["v1", "workflow-templates"] and parts[3] == "preview",
            lambda h, r: h._post_workflow_template_preview(parts=r.parts, payload=r.body),
            store_error=_TEMPLATE_STORE_ERROR,
        ),
        Route(
            lambda target, _: target.path == "/v1/workflow-runs/preview",
            lambda h, r: h._post_workflow_run_preview(payload=r.body), requires=_JOB_SERVICES,
            invalid="invalid_workflow_run",
        ),
        Route(
            lambda target, _: target.path == "/v1/workflow-runs",
            lambda h, r: h._post_workflow_runs(payload=r.body), requires=_JOB_SERVICES,
            invalid="invalid_workflow_run",
            store_error=("workflow_run_store_error", "workflow run could not be created"),
        ),
        Route(
            lambda _, parts: len(parts) == 6 and parts[:2] == ["v1", "workflow-runs"] and parts[3] == "items" and parts[5] == "retry",
            lambda h, r: h._post_workflow_run_item_retry(parts=r.parts, payload=r.body),
            requires=_JOB_SERVICES, invalid="invalid_workflow_run",
            store_error=("workflow_run_store_error", "workflow item retry could not be enqueued"),
        ),
        Route(
            lambda _, parts: len(parts) == 4 and parts[:2] == ["v1", "workflow-runs"] and parts[3] == "cancel",
            lambda h, r: h._post_workflow_run_cancel(parts=r.parts), requires=_JOB_SERVICES,
            store_error=("workflow_run_store_error", "workflow run could not be cancelled"),
        ),
        Route(
            lambda _, parts: len(parts) == 4 and parts[:2] == ["v1", "workflow-runs"] and parts[3] == "promote",
            lambda h, r: h._post_workflow_run_promote(parts=r.parts, payload=r.body),
            requires=_JOB_SERVICES, invalid="invalid_workflow_run",
            store_error=("workflow_run_store_error", "workflow run promotion could not be enqueued"),
        ),
        Route(
            lambda _, parts: len(parts) == 4 and parts[:2] == ["v1", "workflow-runs"] and parts[3] == "retry-failed",
            lambda h, r: h._post_workflow_run_retry_failed(parts=r.parts),
            requires=_JOB_SERVICES, invalid="invalid_workflow_run",
            store_error=("workflow_run_store_error", "workflow run failed items could not be retried"),
        ),
        Route(
            lambda target, _: target.path == "/v1/edit-sessions",
            lambda h, r: h._post_edit_sessions(payload=r.body),
            requires=_JOB_SERVICES, invalid="invalid_edit_session",
            store_error=("edit_session_store_error", "edit session could not be created"),
        ),
        Route(
            lambda _, parts: len(parts) == 4 and parts[:2] == ["v1", "edit-sessions"] and parts[3] == "turns",
            lambda h, r: h._post_edit_session_turn(parts=r.parts, payload=r.body),
            requires=_JOB_SERVICES, invalid="invalid_edit_turn",
            store_error=("edit_session_store_error", "edit turn could not be enqueued"),
        ),
        Route(
            lambda _, parts: len(parts) == 6 and parts[:2] == ["v1", "edit-sessions"] and parts[3] == "turns" and parts[5] == "promote",
            lambda h, r: h._post_edit_session_turn_promote(parts=r.parts, payload=r.body),
            requires=_JOB_SERVICES, invalid="invalid_edit_promote",
            store_error=("edit_session_store_error", "edit turn promotion could not be enqueued"),
        ),
        Route(
            lambda _, parts: len(parts) == 6 and parts[:2] == ["v1", "edit-sessions"] and parts[3] == "turns" and parts[5] == "retry",
            lambda h, r: h._post_edit_session_turn_retry(parts=r.parts, payload=r.body),
            requires=_JOB_SERVICES, invalid="invalid_edit_turn",
            store_error=("edit_session_store_error", "edit turn retry could not be enqueued"),
        ),
        Route(
            lambda _, parts: len(parts) == 4 and parts[:2] == ["v1", "workflow-runs"] and parts[3] == "export-references",
            lambda h, r: h._post_workflow_run_export_references(parts=r.parts, payload=r.body),
            requires=(*_JOB_SERVICES, *_REFERENCE_SERVICES), invalid="invalid_workflow_run",
            store_error=("workflow_run_store_error", "workflow run could not be loaded"),
        ),
        Route(
            lambda target, _: target.path == "/v1/workflow-references/from-images",
            lambda h, r: h._post_workflow_references_from_images(payload=r.body), requires=_REFERENCE_SERVICES,
        ),
        *(
            Route(
                lambda target, _, endpoint=endpoint: target.path == f"/v1/regions/{endpoint}",
                lambda h, r, endpoint=endpoint: getattr(h, f"_post_regions_{endpoint}")(payload=r.body),
                requires=("job_config",), max_bytes=MAX_REGION_REQUEST_BYTES,
            )
            for endpoint in ("detect", "segment", "redraw", "save")
        ),
        Route(
            lambda target, _: target.path == "/v1/images/describe",
            lambda h, r: h._post_image_description(content_type=r.content_type, raw=r.body),
            requires=("image_describer",), body="image", max_bytes=MAX_IMAGE_DESCRIPTION_BYTES,
        ),
        *(
            Route(
                lambda target, _, endpoint=endpoint: target.path == endpoint,
                lambda h, r, edit=edit: h._post_reference_upload(
                    content_type=r.content_type, is_edit_reference=edit, raw=r.body, target=r.target,
                ),
                requires=_REFERENCE_SERVICES, body="image", max_bytes=MAX_IMAGE_DESCRIPTION_BYTES,
                query=frozenset({"kind"}) if edit else frozenset(),
            )
            for endpoint, edit in (("/v1/edit-references", True), ("/v1/identity-references", False))
        ),
    )

    def do_GET(self) -> None:
        target = urlsplit(self.path)
        parts = [part for part in target.path.split("/") if part]

        route = self._route(self._GET_ROUTES, target, parts)

        def serve() -> None:
            if self._ui(target.path):
                return
            if route is None:
                self._no_route(target, parts)
                return
            route.call(self, Request(target, parts, None, ""))

        self._dispatch(serve, route, missing_file="image no longer exists")

    def _dispatch(
        self, serve: Callable[[], None], route: Route | None, *, missing_file: str | None = None,
    ) -> None:
        """Run a request, turning domain and store failures into JSON errors
        the same way for every method, as ``route`` names them; with
        ``missing_file``, a file that vanished outside a store answers 404
        with that message. Any other failure answers 500 rather than
        dropping the connection."""
        self._responded = False
        store_error = route.store_error if route is not None else None
        try:
            serve()
        except DOMAIN_ERROR_TYPES as exc:
            if route is not None and route.invalid is not None and isinstance(exc, INVALID_REQUEST_ERRORS):
                self._error(HTTPStatus.BAD_REQUEST, route.invalid, str(exc))
            else:
                self._domain_error(exc)
        except FileNotFoundError as exc:
            if store_error is None and missing_file is not None:
                self._error(HTTPStatus.NOT_FOUND, "image_not_found", missing_file)
            else:
                self._server_error(*(store_error or ("io_error", str(exc))), "API request failed")
        except (ConnectionError, TimeoutError):
            # A stalled client: the base handler logs it and closes the
            # connection; writing an error after a partial body would not help.
            raise
        except OSError as exc:
            self._server_error(*(store_error or ("io_error", str(exc))), "API request failed")
        except (sqlite3.DatabaseError, SubmittedJobSchemaError):
            self._server_error(
                *(store_error or ("job_store_error", "submitted-job state is unavailable")),
                "submitted-job request failed",
            )
        except Exception:
            if self._responded:
                raise
            self._server_error("internal_error", "the request failed", "API request failed")

    def _no_route(self, target: Any, parts: list[str]) -> None:
        """404 for a path no method serves, 405 for one another method
        serves. An endpoint whose services are not configured does not
        exist."""
        served = any(
            self._configured(route) and route.matches(target, parts)
            for routes in (
                self._GET_ROUTES,
                self._POST_ROUTES,
                self._PUT_ROUTES,
                self._PATCH_ROUTES,
                self._DELETE_ROUTES,
            )
            for route in routes
        )
        if served:
            self._method_not_allowed()
        else:
            self._error(HTTPStatus.NOT_FOUND, "not_found", "endpoint not found")

    def _reject_cross_origin_mutation(self) -> bool:
        fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if fetch_site == "cross-site":
            self._error(
                HTTPStatus.FORBIDDEN,
                "cross_origin_forbidden",
                "cross-site mutation requests are forbidden",
            )
            return True
        origin = (self.headers.get("Origin") or "").strip()
        if origin:
            if origin.lower() == "null":
                self._error(
                    HTTPStatus.FORBIDDEN,
                    "cross_origin_forbidden",
                    "null origin mutation requests are forbidden",
                )
                return True
            parsed_origin = urlsplit(origin)
            host_header = (self.headers.get("Host") or "").strip()
            host, port = self.server.server_address[:2]
            origin_authority = parsed_origin.netloc
            forwarded_match = False
            if origin_authority:
                peer = str(self.client_address[0]) if self.client_address else ""
                try:
                    is_loopback_peer = bool(peer) and ipaddress.ip_address(peer).is_loopback
                except ValueError:
                    is_loopback_peer = False
                if is_loopback_peer:
                    forwarded_host = (
                        (self.headers.get("X-Forwarded-Host") or "")
                        .split(",", 1)[0]
                        .strip()
                    )
                    if forwarded_host and origin_authority.casefold() == forwarded_host.casefold():
                        forwarded_match = True
            if (
                not origin_authority
                or (
                    fetch_site != "same-origin"
                    and not forwarded_match
                    and origin_authority.casefold() != host_header.casefold()
                    and not _matches_server_authority(
                        origin_authority,
                        str(host),
                        int(port),
                    )
                )
            ):
                self._error(
                    HTTPStatus.FORBIDDEN,
                    "cross_origin_forbidden",
                    "cross-origin mutation requests are forbidden",
                )
                return True
        return False

    def _reject_cors_simple_content_type(self) -> bool:
        raw_ct = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if raw_ct in {
            "text/plain",
            "application/x-www-form-urlencoded",
            "multipart/form-data",
        }:
            self._error(
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                "unsupported_media_type",
                "simple cross-origin content types are not allowed",
            )
            return True
        return False

    def _accepts_mutation(self) -> bool:
        """Whether a POST, PUT or DELETE may proceed: same origin and no
        deployment under way. Otherwise the refusal is already sent."""
        if self._reject_cross_origin_mutation():
            return False
        if deployment_active(self.deployment_marker, self.deployment_journal):
            self._error(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "service_unavailable",
                "updates are paused during deployment",
            )
            return False
        return True

    def _submission_context(
        self, references_used: bool = True,
    ) -> tuple[AbstractContextManager[Any], Callable[[str], os.PathLike] | None]:
        """The guard that keeps a submission's uploaded references from being
        pruned until its jobs are queued (only when it uses references), and
        the resolver of reference IDs; neither without a reference store."""
        if self.identity_references is None:
            return nullcontext(), None
        guard = self.identity_references.submission_guard() if references_used else nullcontext()
        return guard, self.identity_references.resolve

    def do_DELETE(self) -> None:
        if not self._accepts_mutation():
            return
        target = urlsplit(self.path)
        parts = [part for part in target.path.split("/") if part]
        route = self._route(self._DELETE_ROUTES, target, parts)
        if route is None:
            self._no_route(target, parts)
            return
        self._dispatch(lambda: route.call(self, Request(target, parts, None, "")), route)

    def _configured(self, route: Route) -> bool:
        """Whether every service ``route`` needs is configured."""
        return all(getattr(self, service) is not None for service in route.requires)

    def _route(self, routes: tuple[Route, ...], target: Any, parts: list[str]) -> Route | None:
        """The first of ``routes`` serving ``target`` whose services are configured."""
        return next(
            (route for route in routes if route.matches(target, parts) and self._configured(route)),
            None,
        )

    def _read_route_body(self, route: Route, target: Any, parts: list[str]) -> Request | None:
        """Check ``route``'s query, content type and length, then read its
        body: parsed JSON or the raw upload. ``None`` once an error is sent."""
        if target.query and (not route.query or set(parse_qs(target.query)) != route.query):
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "this endpoint does not accept these query parameters",
            )
            return None
        if self.headers.get("Transfer-Encoding") is not None:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "transfer encoding is not supported",
            )
            return None
        upload = route.body == "image"
        content_type = self.headers.get_content_type()
        if content_type not in (IMAGE_DESCRIPTION_CONTENT_TYPES if upload else {"application/json"}):
            self._error(
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                "unsupported_media_type",
                (
                    "Content-Type must be image/png, image/jpeg, or image/webp"
                    if upload
                    else "Content-Type must be application/json"
                ),
            )
            return None
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            self._error(
                HTTPStatus.LENGTH_REQUIRED,
                "length_required",
                "Content-Length is required",
            )
            return None
        try:
            length = int(raw_length)
        except ValueError:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "Content-Length must be an integer",
            )
            return None
        if length < 0:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "Content-Length must not be negative",
            )
            return None
        if length > route.max_bytes:
            self._error(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                "request_too_large",
                f"{'image upload' if upload else 'job request'} must be at most {route.max_bytes} bytes",
            )
            return None
        raw = self.rfile.read(length)
        if len(raw) != length:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "request body ended before Content-Length bytes arrived",
            )
            return None
        if upload:
            return Request(target, parts, raw, content_type)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (
            UnicodeDecodeError,
            json.JSONDecodeError,
            RecursionError,
            ValueError,
        ):
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_json",
                "request body must be valid UTF-8 JSON",
            )
            return None
        return Request(target, parts, payload, content_type)

    def do_POST(self) -> None:
        if not self._accepts_mutation():
            return
        target = urlsplit(self.path)
        parts = [part for part in target.path.split("/") if part]
        if target.path in {"/v1/source/pause", "/v1/source/resume"}:
            if self._reject_cors_simple_content_type():
                return
            if target.query:
                self._error(HTTPStatus.BAD_REQUEST, "invalid_request", "source controls do not accept query parameters")
                return
            self.runtime.pause_source(target.path.endswith("/pause"))
            self._json(HTTPStatus.OK, {"source_paused": self.runtime.source_paused})
            return
        if (
            len(parts) == 4
            and parts[:2] == ["v1", "images"]
            and parts[3] == "describe"
            and self.image_describer is not None
        ):
            if self._reject_cors_simple_content_type():
                return
            # A stored image carries no request body, so this route
            # skips the upload machinery below entirely.
            self._dispatch(lambda: self._describe_catalog_image(parts[2], target.query), None)
            return
        route = self._route(self._POST_ROUTES, target, parts)
        if route is None:
            self._no_route(target, parts)
            return
        request = self._read_route_body(route, target, parts)
        if request is None:
            return
        self._dispatch(lambda: route.call(self, request), route)

    def do_PUT(self) -> None:
        if not self._accepts_mutation():
            return
        target = urlsplit(self.path)
        parts = [part for part in target.path.split("/") if part]
        if (
            len(parts) == 4
            and parts[:2] == ["v1", "images"]
            and parts[3] == "favorite"
            and not target.query
        ):
            self._dispatch(lambda: self._set_favorite(parts[2], True), None)
            return
        route = self._route(self._PUT_ROUTES, target, parts)
        if route is None:
            self._no_route(target, parts)
            return
        request = self._read_route_body(route, target, parts)
        if request is None:
            return
        self._dispatch(lambda: route.call(self, request), route)

    def _method_not_allowed(self) -> None:
        self._error(
            HTTPStatus.METHOD_NOT_ALLOWED,
            "method_not_allowed",
            "the endpoint does not support this method",
        )

    def do_PATCH(self) -> None:
        if not self._accepts_mutation():
            return
        target = urlsplit(self.path)
        parts = [part for part in target.path.split("/") if part]
        route = self._route(self._PATCH_ROUTES, target, parts)
        if route is None:
            self._no_route(target, parts)
            return
        request = self._read_route_body(route, target, parts)
        if request is None:
            return
        self._dispatch(lambda: route.call(self, request), route)


class HttpApiServer:
    """Context-managed loopback HTTP server running in a daemon thread."""

    def __init__(
        self,
        host: str,
        port: int,
        catalog: ImageCatalog,
        status: RuntimeStatus,
        submitted_jobs: SubmittedJobQueue | None = None,
        job_config: WorkflowConfig | None = None,
        deployment_marker: str | os.PathLike | None = None,
        max_event_streams: int = MAX_EVENT_STREAMS,
        favorites: FavoriteStore | None = None,
        image_describer: Callable[[bytes, str], ImageDescription] | None = None,
        backfill_thumbnails: bool = True,
        recipes: RecipeStore | None = None,
        config_path: str | os.PathLike | None = None,
        config_valid: dict[str, str] | None = None,
        identity_references: IdentityReferenceStore | None = None,
        comparison_store: ComparisonStore | None = None,
        workflow_templates: WorkflowTemplateStore | None = None,
        workflow_run_store: WorkflowRunStore | None = None,
        edit_session_store: EditSessionStore | None = None,
        region_redrawer: Callable[..., Any] | None = None,
    ):
        self.backfill_thumbnails = backfill_thumbnails
        self.host = host
        self.port = port
        self.catalog = catalog
        self.status = status
        # Favourites are cheap and always available: the store is a small JSON
        # document beside the thumbnail cache, so the gallery filter never has
        # to degrade because a dependency was not injected.
        self.favorites = favorites or FavoriteStore(
            catalog.thumbnail_root.parent
        )
        self.image_describer = image_describer
        self.submitted_jobs = submitted_jobs
        self.job_config = job_config
        self.workflow_templates = workflow_templates or WorkflowTemplateStore(
            catalog.thumbnail_root.parent
        )
        self.workflow_runs = self._run_store(workflow_run_store, WorkflowRunStore, "workflow run")
        self.edit_sessions = self._run_store(edit_session_store, EditSessionStore, "edit session")
        self.identity_references = (
            identity_references
            if identity_references is not None
            else (
                IdentityReferenceStore(
                    catalog.thumbnail_root.parent,
                    lambda: (
                        set(submitted_jobs.active_reference_ids())
                        | self.workflow_runs.protected_reference_ids()
                        | self.edit_sessions.protected_reference_ids()
                    ),
                )
                if submitted_jobs is not None and job_config is not None
                else None
            )
        )
        self.recipes = recipes or RecipeStore(
            catalog.thumbnail_root.parent,
            default_recipe_id=(
                job_config.default_recipe_id
                if job_config is not None
                else "default"
            ),
            initial_config=job_config,
        )
        self.comparisons = self._run_store(comparison_store, ComparisonStore, "comparison")
        self.config_path = (
            Path(config_path).expanduser()
            if config_path is not None
            else None
        )
        self.config_valid = dict(config_valid or {})
        self._defaults_lock = threading.RLock()
        self._storage_lock = threading.Lock()
        self._storage_cache: tuple[float, list[dict[str, Any]]] | None = None
        # Late-bound lambdas keep the module-level builders patchable.
        self._loras_cache = _ModelLibraryCache(
            lambda cfg: composer_options.build_lora_collections(cfg),
        )
        self._composer_cache = _ModelLibraryCache(self._build_composer_options)
        # Comparison targets validate every checkpoint and LoRA header.
        self._comparison_options_cache = _ModelLibraryCache(
            lambda cfg: comparison_options(cfg),
        )
        # Serializes deleting a run with deleting its output folder.
        self._run_delete_lock = threading.Lock()
        if self.job_config is not None:
            self.job_config._generation_defaults_lock = self._defaults_lock
            self.recipes.initialize(
                self.job_config,
                self.job_config.default_recipe_id,
            )
            resolved = self.recipes.resolve_default(
                self.job_config,
                prompt=self.job_config.prompt,
            )
            self._replace_live_generation_config(resolved)
        configured_marker = (
            os.environ.get(DEPLOYMENT_MARKER_ENV)
            if deployment_marker is None
            else os.fspath(deployment_marker)
        )
        self.deployment_marker = (
            Path(configured_marker).expanduser()
            if configured_marker
            else None
        )
        configured_journal = os.environ.get(DEPLOYMENT_JOURNAL_ENV)
        self.deployment_journal = (
            Path(configured_journal).expanduser()
            if configured_journal
            else None
        )
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._description_gate = threading.Lock()
        self.region_redrawer = region_redrawer
        self._region_analysis_lock = threading.Lock()
        self._region_redraw_gate = threading.Lock()
        self._region_previews = RedrawPreviewStore()
        # A process-specific microsecond epoch makes a cursor from an older
        # service instance fall outside this replay window after a restart.
        self.events = EventHub(
            max_subscribers=max_event_streams,
            initial_sequence=time.time_ns() // 1_000,
        )

    def _run_store(self, store: RunStore | None, kind: type[RunStore], label: str) -> RunStore:
        """``store``, which must share the submitted jobs' database so a run
        and its jobs commit together, or a new ``kind`` store there."""
        if store is None:
            return kind(
                self.catalog.thumbnail_root.parent,
                database_path=self.submitted_jobs.path if self.submitted_jobs is not None else None,
            )
        if self.submitted_jobs is not None and store.path != self.submitted_jobs.path.resolve():
            raise ValueError(f"{label} store and submitted jobs must share a database")
        return store

    @property
    def address(self) -> tuple[str, int]:
        if self._server is None:
            raise RuntimeError("HTTP API is not running")
        host, port = self._server.server_address[:2]
        return str(host), int(port)

    def __enter__(self) -> HttpApiServer:
        # A render holds the GIL while it launches kernels; a request thread
        # waits a whole switch interval for it after every I/O call, so a
        # 1 ms interval answers requests mid-render ~5x sooner.
        self._switch_interval = sys.getswitchinterval()
        sys.setswitchinterval(min(self._switch_interval, 0.001))
        address = ipaddress.ip_address(self.host)
        if not address.is_loopback:
            raise ValueError("api-host must be a loopback IP address")
        server_type = (
            _IPv6ThreadingHTTPServer
            if address.version == 6
            else _BacklogThreadingHTTPServer
        )
        try:
            if self.submitted_jobs is not None:
                self._prune_comparison_runs()
                self._prune_workflow_runs()
                self._prune_edit_sessions()
            handler = self._handler_type()
            self._server = server_type((self.host, self.port), handler)
            self._server.daemon_threads = True
            self._thread = threading.Thread(
                target=self._server.serve_forever,
                name="imago-http-api",
                daemon=True,
            )
            self.status.set_observer(self._publish_status)
            if self.submitted_jobs is not None:
                self.submitted_jobs.set_change_callback(self._publish_job)
            self._thread.start()
            if self.backfill_thumbnails:
                # Off the startup path: the walk and the encoding both take
                # longer than a client waits for the first page.
                threading.Thread(
                    target=self._backfill_thumbnails,
                    name="thumbnail-backfill",
                    daemon=True,
                ).start()
                if self.job_config is not None:
                    # The first Studio load would otherwise pay for scanning
                    # and validating the whole model library.
                    threading.Thread(
                        target=self._warm_composer_options,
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

    def _storage_status_cached(
        self,
        *,
        max_age: float = STORAGE_STATUS_CACHE_SECONDS,
        force: bool = False,
    ) -> list[dict[str, Any]]:
        now = time.monotonic()
        with self._storage_lock:
            if (
                not force
                and self._storage_cache is not None
                and now - self._storage_cache[0] < max_age
            ):
                return self._storage_cache[1]
        fresh = storage_status(
            [str(root) for root in self.catalog.output_roots.values()]
        )
        with self._storage_lock:
            self._storage_cache = (time.monotonic(), fresh)
        return fresh

    def _publish_status(self, reason: str, payload: dict[str, Any]) -> None:
        snapshot = dict(payload)
        outputs = snapshot.pop("outputs", None)
        if reason in {"completed", "outputs"}:
            registered = bool(outputs) and self.catalog.register_output_paths(
                outputs
            )
            if not registered:
                # Unexpected or externally moved output: force the regular
                # safe scan instead of publishing a success-shaped cache hit.
                self.catalog.invalidate()
                if outputs:
                    logger.warning(
                        "completed outputs could not be registered directly"
                    )
        snapshot["storage"] = self._storage_status_cached(
            force=reason in {"completed", "outputs"}
        )
        self.events.publish("status", snapshot)
        if reason in {"completed", "outputs"} and outputs:
            self.events.publish(
                "images",
                {"outputs": list(outputs), "count": len(outputs)},
            )

    def _publish_job(self, event: str, job: Any) -> None:
        payload: dict[str, Any] = {"event": event, "job": job.as_json()}
        scope = job_scope_from_subdir(job.output_subdir)
        if scope is not None:
            payload["scope"] = scope
        if self.submitted_jobs is not None:
            try:
                payload["counts"] = self.submitted_jobs.counts()
            except Exception:  # pragma: no cover - counts are advisory
                logger.debug("job counts unavailable for event", exc_info=True)
        if event == "cancelled":
            # A run reads a job the queue dropped as cancelled, not missing.
            for store in (self.workflow_runs, self.edit_sessions):
                if store is not None and store.mark_cancelled(job.job_id, job.output_subdir):
                    break
        self.events.publish("jobs", payload)

    def _select_default_recipe(
        self,
        value: object,
    ) -> dict[str, Any]:
        if self.job_config is None:
            raise InvalidRecipeRequest(
                "generation defaults require a configured service"
            )
        if not isinstance(value, dict):
            raise InvalidRecipeRequest("request body must be a JSON object")
        unknown = set(value) - {"recipe_id"}
        if unknown:
            raise InvalidRecipeRequest(
                f"unknown defaults field: {sorted(unknown)[0]}"
            )
        if "recipe_id" not in value:
            raise InvalidRecipeRequest("default selection is missing recipe_id")
        with self._defaults_lock:
            self.recipes.select_default(
                value["recipe_id"],
                self.job_config,
            )
            resolved = self.recipes.resolve_default(self.job_config)
            self._replace_live_generation_config(resolved)
            payload = self._generation_defaults_payload(include_options=False)
            snapshot = self.job_config.snapshot()
        payload["options"] = self._composer_options_for(snapshot)
        return payload

    def _update_generation_recipe(
        self,
        recipe_id: str,
        value: object,
    ) -> Recipe:
        if (
            recipe_id == self.recipes.default_recipe_id
            and self.job_config is None
        ):
            raise InvalidRecipeRequest(
                "generation defaults require a configured service"
            )
        with self._defaults_lock:
            recipe = self.recipes.update(recipe_id, value)
            if recipe_id == self.recipes.default_recipe_id:
                resolved = self.recipes.resolve_default(
                    self.job_config,
                    validate_resources=True,
                )
                self._replace_live_generation_config(resolved)
            return recipe

    def _replace_live_generation_config(
        self,
        resolved: WorkflowConfig,
    ) -> None:
        if self.job_config is None:
            raise InvalidRecipeRequest(
                "generation defaults require a configured service"
            )
        for name in (
            "prompt",
            "seed",
            "acceleration_mode",
            "width",
            "height",
            "steps",
            "workflow",
            "dit_model_name",
            "decode_vae_name",
            "extension",
            "negative_prompt",
            "prompt_style",
            "prompt_prefix",
            "negative_guidance_strength",
            "negative_guidance_steps",
            "prompt_adherence_strength",
            "cfg",
            "sampler_name",
            "scheduler",
            "visual_relay_mode",
            "visual_relay_source_prefix",
            "visual_relay_target_prefix",
            "run_final_cleanup",
            "final_cleanup_strength",
            "restoration_mode",
            "restoration_strength",
            "run_tonal_balance",
            "vae_degrid",
            "magic_prompt",
            "snapback",
            "loras",
            "lora_trigger_buckets",
            "enhancement_preset",
            "enhancement_revision",
            "upscale_model_name",
            "tiled_redraw_upscale_by",
            "tiled_redraw_steps",
            "tiled_redraw_sampler_name",
            "tiled_redraw_scheduler",
            "tiled_redraw_denoise",
            "tiled_redraw_traversal",
            "tiled_redraw_seed",
            "tiled_redraw_model_name",
            "tiled_redraw_loras",
            "run_tiled_redraw",
            "run_color_match",
            "color_match_method",
            "color_match_strength",
            "run_seedvr2",
            "run_blend",
            "blend_upscale_model_name",
            "blend_refiner_model_name",
            "blend_factor",
            "blend_mode",
            "run_model_upscale",
            "model_upscale_name",
            "model_upscale_resolution",
            "run_dlss5",
            "dlss5_position",
            "dlss5_intensity",
            "dlss5_style",
            "dlss5_tone",
            "dlss5_structure",
            "dlss5_skin",
            "dlss5_auto_mask",
            "dlss5_seed",
            # Everything a model's features own, which switching models resets.
            *dict.fromkeys(name for settings in FEATURE_SETTINGS.values() for name in settings.off),
        ):
            setattr(self.job_config, name, getattr(resolved, name))
        self.job_config.seedvr2 = resolved.seedvr2
        revision = getattr(resolved, "_generation_recipe_revision", None)
        if revision is not None:
            self.job_config._generation_recipe_revision = revision

    def _comparison_options_for(self, cfg: WorkflowConfig) -> dict[str, Any]:
        return self._comparison_options_cache.get(cfg)

    def config_snapshot(self) -> WorkflowConfig:
        """A copy of the live generation configuration; the copy is taken
        under the defaults lock, so a recipe update never tears it."""
        return self.job_config.snapshot()

    def _build_composer_options(self, cfg: WorkflowConfig) -> dict[str, Any]:
        builder = composer_options.build_composer_options
        if builder is _ORIGINAL_BUILD_COMPOSER_OPTIONS:
            return builder(
                cfg,
                lora_collections=self._loras_for(cfg)["lora_collections"],
            )
        return builder(cfg)

    def _loras_for(self, cfg: WorkflowConfig) -> dict[str, Any]:
        return self._loras_cache.get(cfg)

    def _warm_composer_options(self) -> None:
        """Build the Studio's and the comparison view's options before the
        first request asks for them."""
        try:
            snapshot = self.config_snapshot()
            self._loras_for(snapshot)
            self._composer_options_for(snapshot)
            if self.submitted_jobs is not None:
                self._comparison_options_for(snapshot)
        except Exception:
            logger.warning("could not pre-build composer options", exc_info=True)

    def _composer_options_for(self, cfg: WorkflowConfig) -> dict[str, Any]:
        return self._composer_cache.get(cfg)

    def _generation_defaults_payload(self, *, include_options: bool = True) -> dict[str, Any]:
        if self.job_config is None:
            raise InvalidRecipeRequest(
                "generation defaults require a configured service"
            )
        payload = generation_defaults(self.job_config, self.recipes)
        if include_options:
            payload["options"] = self._composer_options_for(self.job_config)
        return payload

    def _jobs_by_id(self, job_ids: Iterable[Any]) -> dict[str, SubmittedJob]:
        """The submitted jobs among ``job_ids`` that still exist."""
        if self.submitted_jobs is None:
            return {}
        return self.submitted_jobs.get_many(job_ids)

    def _catalog_image(self, output_path: str) -> dict[str, Any] | None:
        """A job output's catalog record, or None when it is not in the catalog."""
        try:
            record = self.catalog.resolve_output_path(output_path)
        except (ImageNotFoundError, InvalidImageRequest, OSError):
            return None
        return record.as_json(favorite=self.favorites.contains(record.image_id))

    def _comparison_run_payload(
        self,
        run: dict[str, Any],
        *,
        include_cases: bool,
        review: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """``run`` summarized; with ``include_cases``, its variants with
        their jobs. A listing passes each run's ``review``, read at once."""
        job_ids = self.comparisons.job_ids(run)
        return summarize_comparison_run(
            run,
            self._jobs_by_id(job_ids),
            image_lookup=self._catalog_image,
            review=review if review is not None else self.comparisons.reviews([run["id"]])[run["id"]],
            jobs_json=self.submitted_jobs.get_many_json(job_ids) if include_cases else None,
        )

    def _workflow_run_payload(
        self,
        run: dict[str, Any],
        *,
        include_items: bool,
    ) -> dict[str, Any]:
        return summarize_workflow_run(
            run,
            self._jobs_by_id(self.workflow_runs.job_ids(run)),
            include_items=include_items,
            image_lookup=self._catalog_image if include_items else None,
        )

    def _edit_session_payload(
        self,
        session: dict[str, Any],
        *,
        include_turns: bool,
    ) -> dict[str, Any]:
        return summarize_edit_session(
            session,
            self._jobs_by_id(self.edit_sessions.job_ids(session)),
            include_turns=include_turns,
            image_lookup=self._catalog_image,
        )

    def _delete_comparison_output(self, run_id: str) -> bool:
        if self.job_config is None:
            raise OSError("comparison generation is not enabled")
        if (
            comparison_run_id_from_subdir(
                f"{COMPARISON_OUTPUT_DIRECTORY}/{run_id}"
            )
            != run_id
        ):
            raise OSError("invalid comparison run ID")
        comparison_root = (
            Path(self.job_config.job_output_dir).expanduser().resolve()
            / COMPARISON_OUTPUT_DIRECTORY
        )
        if comparison_root.is_symlink():
            raise OSError(
                "comparison output directory must not be a symlink"
            )
        run_directory = comparison_root / run_id
        if run_directory.is_symlink():
            raise OSError(
                "comparison run directory must not be a symlink"
            )
        if run_directory.resolve().parent != comparison_root.resolve():
            raise OSError("comparison output directory is outside its root")
        if not run_directory.exists():
            return False
        if not run_directory.is_dir():
            raise OSError("comparison output path is not a directory")
        shutil.rmtree(run_directory)
        return True

    def _delete_run(
        self,
        store: RunStore,
        run_id: str,
        *,
        cancel_queued: bool,
        after_delete: Callable[[str], bool] | None = None,
    ) -> bool:
        """Delete ``run_id`` from ``store``, then ``after_delete`` its output
        (True when that changed the catalog). With ``cancel_queued`` its
        queued jobs are cancelled first, so none renders into a run that is
        gone; otherwise a run with queued or running jobs stays, and this
        returns False."""
        with self._run_delete_lock:
            if cancel_queued:
                store.cancel_queued(run_id, self.submitted_jobs)
                store.delete(run_id)
            else:
                store.get(run_id)
                if store.delete_idle(run_id) is None:
                    return False
            if after_delete is not None and after_delete(run_id):
                self.catalog.invalidate()
        return True

    def _prune_runs(self, store: RunStore, after_delete: Callable[[str], bool] | None = None) -> None:
        """Drop the oldest runs of ``store`` beyond its retained count once
        their jobs have left the queue, then ``after_delete`` each one's
        output (True when that changed the catalog)."""
        if self.submitted_jobs is None:
            return
        try:
            candidates = store.retention_candidates(self.submitted_jobs.active_job_ids())
        except (OSError, sqlite3.DatabaseError):
            logger.exception("%s retention scan failed", store.label)
            return
        catalog_changed = False
        for run_id in candidates:
            try:
                with self._run_delete_lock:
                    if store.delete_idle(run_id) is None:
                        continue
                    if after_delete is not None:
                        catalog_changed = after_delete(run_id) or catalog_changed
            except (OSError, sqlite3.DatabaseError):
                logger.exception("%s retention cleanup failed for %s", store.label, run_id)
        if catalog_changed:
            self.catalog.invalidate()

    def _prune_workflow_runs(self) -> None:
        """Workflow runs beyond the retained count go; their images stay in
        the gallery."""
        self._prune_runs(self.workflow_runs)

    def _prune_edit_sessions(self) -> None:
        self._prune_runs(self.edit_sessions)

    def _prune_comparison_runs(self) -> None:
        """Comparison runs beyond the retained count go with their images.
        Pruned when a comparison is created, the queue is cleared and at
        startup."""
        if self.job_config is not None:
            self._prune_runs(self.comparisons, self._delete_comparison_output)

    def _backfill_thumbnails(self) -> None:
        try:
            self.catalog.warm_missing_thumbnails()
        except Exception:  # pragma: no cover - advisory background work
            logger.exception("thumbnail backfill failed")

    def __exit__(self, *_exc: object) -> None:
        self.catalog.close()
        self.status.stopping()
        self._shutdown()

    def _shutdown(self) -> None:
        """Stop serving and publishing, whether or not serving started."""
        self.status.set_observer(None)
        if self.submitted_jobs is not None:
            self.submitted_jobs.set_change_callback(None)
        self.events.close()
        if self._server is not None:
            if self._thread is not None and self._thread.is_alive():
                self._server.shutdown()
            self._server.server_close()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5)
        self._server = None
        self._thread = None
        sys.setswitchinterval(self._switch_interval)

    def _handler_type(self) -> type[BaseHTTPRequestHandler]:
        return type("Handler", (ApiRequestHandler,), {"api": self})


def _lookup_key(exc: Exception) -> str:
    return str(exc.args[0])


#: Errors every route answers alike: the exception, its status, its error
#: code and its message. A route catches one itself only to answer it
#: differently.
DOMAIN_ERRORS: tuple[tuple[type[Exception], HTTPStatus, str, Callable[[Exception], str]], ...] = (
    (ImageNotFoundError, HTTPStatus.NOT_FOUND, "image_not_found", str),
    (
        GenerationDataNotFoundError, HTTPStatus.NOT_FOUND, "generation_data_not_found",
        lambda _exc: "image has no embedded imago generation data",
    ),
    (InvalidGenerationDataError, HTTPStatus.UNPROCESSABLE_ENTITY, "invalid_generation_data", str),
    (InvalidImageRequest, HTTPStatus.BAD_REQUEST, "invalid_request", str),
    (InvalidImageDescription, HTTPStatus.BAD_REQUEST, "invalid_image", str),
    (ArchiveTooLargeError, HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "archive_too_large", str),
    (JobNotFoundError, HTTPStatus.NOT_FOUND, "job_not_found", str),
    (JobNotCancellableError, HTTPStatus.CONFLICT, "job_not_cancellable", str),
    (InvalidJobRequest, HTTPStatus.BAD_REQUEST, "invalid_job", str),
    (RecipeNotFoundError, HTTPStatus.NOT_FOUND, "recipe_not_found", lambda _exc: "recipe not found"),
    (ProtectedRecipeError, HTTPStatus.CONFLICT, "protected_recipe", str),
    (InvalidRecipeRequest, HTTPStatus.BAD_REQUEST, "invalid_recipe", str),
    (WorkflowTemplateNotFoundError, HTTPStatus.NOT_FOUND, "workflow_template_not_found", _lookup_key),
    (ProtectedWorkflowTemplateError, HTTPStatus.CONFLICT, "protected_workflow_template", str),
    (InvalidWorkflowTemplateRequest, HTTPStatus.BAD_REQUEST, "invalid_workflow_template", str),
    (WorkflowRunNotFoundError, HTTPStatus.NOT_FOUND, "workflow_run_not_found", _lookup_key),
    (InvalidWorkflowRunRequest, HTTPStatus.BAD_REQUEST, "invalid_workflow_run", str),
    (EditSessionNotFoundError, HTTPStatus.NOT_FOUND, "edit_session_not_found", _lookup_key),
    (InvalidEditSessionRequest, HTTPStatus.BAD_REQUEST, "invalid_edit_session", str),
    (ComparisonNotFoundError, HTTPStatus.NOT_FOUND, "comparison_not_found", _lookup_key),
    (ComparisonReviewConflictError, HTTPStatus.CONFLICT, "comparison_review_conflict", str),
    (InvalidComparisonRequest, HTTPStatus.BAD_REQUEST, "invalid_comparison", str),
    (InvalidIdentityReference, HTTPStatus.BAD_REQUEST, "invalid_identity_reference", str),
    (MemoryAdmissionError, HTTPStatus.SERVICE_UNAVAILABLE, "insufficient_vram", str),
    (SubscriberLimitError, HTTPStatus.SERVICE_UNAVAILABLE, "too_many_streams", str),
)
DOMAIN_ERROR_TYPES = tuple(entry[0] for entry in DOMAIN_ERRORS)
#: The invalid requests a route with its own ``invalid`` code answers with it.
INVALID_REQUEST_ERRORS = (
    InvalidJobRequest,
    InvalidIdentityReference,
    InvalidWorkflowRunRequest,
    InvalidEditSessionRequest,
    InvalidComparisonRequest,
)


class ApiRequestHandler(
    ServiceRoutes, RecipeRoutes, JobRoutes, ImageRoutes,
    ComparisonRoutes, ReferenceRoutes, WorkflowRoutes, EditSessionRoutes,
    RegionRoutes, HandlerCore,
):
    """HTTP handler for one :class:`HttpApiServer`; state lives on ``self.api``."""
