"""ASGI transport primitives: responses, security guards, body parsing, and error mapping."""

from __future__ import annotations

import gzip
import ipaddress
import json
import logging
import os
import sqlite3
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from hashlib import blake2b
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, quote, urlsplit

import anyio
from starlette.requests import ClientDisconnect, Request as StarletteRequest
from starlette.responses import Response, StreamingResponse

from ..comparisons import (
    ComparisonNotFoundError,
    ComparisonReviewConflictError,
    InvalidComparisonRequest,
)
from ..deployment import deployment_active
from ..edit_sessions import (
    EditSessionNotFoundError,
    InvalidEditSessionRequest,
)
from ..events import DEFAULT_MAX_SUBSCRIBERS, SubscriberLimitError
from ..identity_references import InvalidIdentityReference
from ..image_catalog import (
    ArchiveTooLargeError,
    GenerationDataNotFoundError,
    ImageNotFoundError,
    ImageRecord,
    InvalidGenerationDataError,
    InvalidImageRequest,
)
from ..image_description import (
    InvalidImageDescription,
    MAX_UPLOAD_BYTES as MAX_IMAGE_DESCRIPTION_BYTES,
    SUPPORTED_CONTENT_TYPES as IMAGE_DESCRIPTION_CONTENT_TYPES,
)
from ..job_requests import InvalidJobRequest, SubmittedJobSchemaError
from ..jobs import JobNotCancellableError, JobNotFoundError
from ..recipes import (
    InvalidRecipeRequest,
    ProtectedRecipeError,
    RecipeNotFoundError,
)
from ..residency import MemoryAdmissionError
from ..workflow_templates import (
    InvalidWorkflowRunRequest,
    InvalidWorkflowTemplateRequest,
    ProtectedWorkflowTemplateError,
    WorkflowRunNotFoundError,
    WorkflowTemplateNotFoundError,
)

if TYPE_CHECKING:
    from pydantic import BaseModel

    from ..services.container import ControlPlane

logger = logging.getLogger("imago.http_api")

# Smaller JSON bodies fit a TCP window; compressing them only adds latency.
JSON_GZIP_MIN_BYTES = 1_024
LISTEN_BACKLOG = 128
MAX_JOB_REQUEST_BYTES = 64 * 1024
MAX_BATCH_JOB_REQUEST_BYTES = 2 * 1024 * 1024
#: Region detection, segmentation and redraw requests carry images inline.
MAX_REGION_REQUEST_BYTES = 40 * 1024 * 1024
# A 32-case review can contain 68,000 Unicode characters of valid notes.
MAX_COMPARISON_REVIEW_REQUEST_BYTES = 512 * 1024
MAX_EVENT_STREAMS = DEFAULT_MAX_SUBSCRIBERS
STREAM_CHUNK_BYTES = 64 * 1024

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

SECURITY_HEADERS: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'self'; "
        "img-src 'self' blob: data:; "
        "style-src 'self'; "
        "script-src 'self'; "
        "connect-src 'self'; "
        "object-src 'none'; "
        "base-uri 'none'; "
        "frame-ancestors 'none'; "
        "form-action 'none'"
    ),
}


def matches_server_authority(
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


@dataclass(slots=True)
class ApiContext:
    """Explicit per-request context passed to every route handler."""

    request: StarletteRequest
    plane: ControlPlane
    server_address: tuple[str, int]
    path: str
    raw_query: str
    parts: list[str]
    body: Any = None
    content_type: str = ""

    @property
    def method(self) -> str:
        return self.request.method.upper()

    @property
    def is_head(self) -> bool:
        return self.method == "HEAD"

    @property
    def defaults_service(self) -> Any:
        return self.plane.defaults_service

    @property
    def run_service(self) -> Any:
        return self.plane.run_service

    @property
    def storage_service(self) -> Any:
        return self.plane.storage_service

    def submission_context(
        self,
        references_used: bool = True,
    ) -> tuple[AbstractContextManager[Any], Callable[[str], os.PathLike] | None]:
        refs = self.plane.identity_references
        if refs is None:
            return nullcontext(), None
        guard = refs.submission_guard() if references_used else nullcontext()
        return guard, refs.resolve


@dataclass(frozen=True)
class ApiRoute:
    """Declarative ASGI + OpenAPI 3.1 endpoint specification."""

    method: str
    openapi_path: str
    matches: Callable[[str, str, list[str]], bool]
    handler: Callable[[ApiContext], Any]
    summary: str
    tag: str
    requires: tuple[str, ...] = ()
    body_kind: str | None = None  # None | "json" | "image" | "none"
    max_bytes: int = MAX_JOB_REQUEST_BYTES
    allowed_query: frozenset[str] = frozenset()
    invalid_code: str | None = None
    store_error: tuple[str, str] | None = None
    request_model: type[BaseModel] | None = None
    response_model: type[BaseModel] | None = None
    response_status: int = int(HTTPStatus.OK)
    response_media_type: str = "application/json"
    is_async: bool = False
    reject_simple_cors_ct: bool = False
    missing_file_message: str | None = None


def _base_headers(
    *,
    cache_control: str = "no-store",
    disposition: str | None = None,
    etag: str | None = None,
    content_encoding: str | None = None,
    vary: str | None = None,
    close_connection: bool = False,
) -> dict[str, str]:
    headers: dict[str, str] = {
        "Cache-Control": cache_control,
        **SECURITY_HEADERS,
    }
    if close_connection:
        headers["Connection"] = "close"
    if etag is not None:
        headers["ETag"] = etag
    if content_encoding is not None:
        headers["Content-Encoding"] = content_encoding
    if vary is not None:
        headers["Vary"] = vary
    if disposition is not None:
        headers["Content-Disposition"] = disposition
    return headers


def accepted_encodings(request: StarletteRequest) -> dict[str, float]:
    encodings: dict[str, float] = {}
    for item in request.headers.get("accept-encoding", "").split(","):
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


def matches_etag(request: StarletteRequest, etag: str) -> bool:
    header = request.headers.get("if-none-match")
    if not header:
        return False
    candidates = {
        value.strip().removeprefix("W/")
        for value in header.split(",")
    }
    return etag in candidates or "*" in candidates


def not_modified_response(
    etag: str,
    cache_control: str,
    vary: str | None = None,
) -> Response:
    headers: dict[str, str] = {
        "ETag": etag,
        "Cache-Control": cache_control,
        "Content-Length": "0",
    }
    if vary is not None:
        headers["Vary"] = vary
    return Response(content=b"", status_code=int(HTTPStatus.NOT_MODIFIED), headers=headers)


def json_response(
    ctx: ApiContext,
    status: HTTPStatus | int,
    body: dict[str, Any],
    *,
    cache_control: str = "no-store",
    etag: str | None = None,
    revalidate: bool = False,
    close_connection: bool = False,
) -> Response:
    """Serialize JSON with optional gzip compression (>= 1 KB) and ETag revalidation."""
    encodings = accepted_encodings(ctx.request)
    variant = (
        "gzip"
        if encodings.get("gzip", encodings.get("*", 0.0)) > 0
        else "identity"
    )
    if etag is not None:
        if etag.endswith('"'):
            etag = f'{etag[:-1]}-{variant}"'
        if matches_etag(ctx.request, etag):
            return not_modified_response(etag, cache_control, "Accept-Encoding")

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
        if matches_etag(ctx.request, etag):
            return not_modified_response(etag, cache_control, "Accept-Encoding")
    vary = "Accept-Encoding" if large or etag is not None else None
    if coding is not None:
        raw = gzip.compress(raw, compresslevel=5, mtime=0)
    headers = _base_headers(
        cache_control=cache_control,
        etag=etag,
        content_encoding=coding,
        vary=vary,
        close_connection=close_connection,
    )
    headers["Content-Length"] = str(len(raw))
    return Response(
        content=b"" if ctx.is_head else raw,
        status_code=int(status),
        headers=headers,
        media_type="application/json; charset=utf-8",
    )


def error_response(
    status: HTTPStatus | int,
    code: str,
    message: str,
    *,
    close_connection: bool = False,
) -> Response:
    raw = json.dumps(
        {"error": {"code": code, "message": message}},
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()
    headers = _base_headers(close_connection=close_connection)
    headers["Content-Length"] = str(len(raw))
    return Response(
        content=raw,
        status_code=int(status),
        headers=headers,
        media_type="application/json; charset=utf-8",
    )


def empty_response(status: HTTPStatus | int = HTTPStatus.NO_CONTENT) -> Response:
    headers = _base_headers()
    if int(status) == int(HTTPStatus.NO_CONTENT):
        return Response(content=b"", status_code=int(status), headers=headers)
    headers["Content-Length"] = "0"
    return Response(
        content=b"",
        status_code=int(status),
        headers=headers,
        media_type="application/json",
    )


def bytes_response(
    ctx: ApiContext,
    status: HTTPStatus | int,
    content: bytes,
    content_type: str,
    *,
    cache_control: str = "no-store",
    disposition: str | None = None,
    etag: str | None = None,
) -> Response:
    headers = _base_headers(
        cache_control=cache_control,
        disposition=disposition,
        etag=etag,
    )
    headers["Content-Length"] = str(len(content))
    return Response(
        content=b"" if ctx.is_head else content,
        status_code=int(status),
        headers=headers,
        media_type=content_type,
    )


def file_response(
    ctx: ApiContext,
    path: Path,
    content_type: str,
    *,
    disposition: str | None = None,
    cache_control: str = "no-store",
    etag: str | None = None,
    expected_record: ImageRecord | None = None,
    content_encoding: str | None = None,
    vary: str | None = None,
) -> Response:
    """Stream a local file with optional ``fstat`` revision verification and ETag 304."""
    try:
        if (
            expected_record is None
            and etag is not None
            and matches_etag(ctx.request, etag)
        ):
            return not_modified_response(etag, cache_control, vary)
        fh = path.open("rb")
    except FileNotFoundError:
        return error_response(
            HTTPStatus.NOT_FOUND,
            "image_not_found",
            "image no longer exists",
        )

    try:
        stat = os.fstat(fh.fileno())
        if expected_record is not None and (
            stat.st_dev != expected_record.device
            or stat.st_ino != expected_record.inode
            or stat.st_size != expected_record.size
            or stat.st_mtime_ns != expected_record.mtime_ns
            or stat.st_ctime_ns != expected_record.ctime_ns
        ):
            fh.close()
            return error_response(
                HTTPStatus.NOT_FOUND,
                "image_not_found",
                "image no longer exists",
            )
        if etag is not None and matches_etag(ctx.request, etag):
            fh.close()
            return not_modified_response(etag, cache_control, vary)
    except Exception:
        fh.close()
        raise

    headers = _base_headers(
        cache_control=cache_control,
        disposition=disposition,
        etag=etag,
        content_encoding=content_encoding,
        vary=vary,
    )
    headers["Content-Length"] = str(stat.st_size)

    if ctx.is_head:
        fh.close()
        return Response(
            content=b"",
            status_code=int(HTTPStatus.OK),
            headers=headers,
            media_type=content_type,
        )

    async def _stream() -> AsyncIterator[bytes]:
        try:
            while True:
                chunk = await anyio.to_thread.run_sync(fh.read, STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                yield chunk
        except (ConnectionError, TimeoutError, anyio.get_cancelled_exc_class()):
            logger.debug("HTTP client disconnected while streaming %s", path)
            raise
        finally:
            fh.close()

    return StreamingResponse(
        _stream(),
        status_code=int(HTTPStatus.OK),
        headers=headers,
        media_type=content_type,
    )


def archive_file_response(archive: Path, filename: str) -> Response:
    """Stream a temporary ZIP archive and remove it once streaming finishes."""
    size = archive.stat().st_size
    headers = _base_headers(
        disposition="attachment; filename*=UTF-8''" + quote(filename, safe=""),
    )
    headers["Content-Length"] = str(size)
    fh = archive.open("rb")

    async def _stream() -> AsyncIterator[bytes]:
        try:
            while True:
                chunk = await anyio.to_thread.run_sync(fh.read, STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                yield chunk
        finally:
            fh.close()
            archive.unlink(missing_ok=True)

    return StreamingResponse(
        _stream(),
        status_code=int(HTTPStatus.OK),
        headers=headers,
        media_type="application/zip",
    )


def ui_static_response(ctx: ApiContext, ui_root: Path) -> Response | None:
    """Serve built Studio SPA assets with brotli/gzip sidecar quality negotiation."""
    request_path = ctx.path
    if request_path == "/":
        relative = Path("index.html")
    elif request_path.startswith("/assets/"):
        relative = Path(request_path.removeprefix("/"))
    elif request_path in {"/favicon.svg", "/site.webmanifest"}:
        relative = Path(request_path.removeprefix("/"))
    else:
        return None
    if not relative.parts or any(
        part in {"", ".", ".."} or part.startswith(".")
        for part in relative.parts
    ):
        return None
    resolved_root = ui_root.resolve()
    candidate = (resolved_root / relative).resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError:
        return None
    if not candidate.is_file() or candidate.is_symlink():
        return None
    content_type = UI_CONTENT_TYPES.get(candidate.suffix.lower())
    if content_type is None:
        return None

    original_stat = candidate.stat()
    encodings = accepted_encodings(ctx.request)
    identity_quality = encodings.get(
        "identity",
        0.0 if encodings.get("*") == 0 else 0.001,
    )
    choices: list[tuple[float, int, Path, str | None]] = [
        (identity_quality, 0, candidate, None)
    ]
    for preference, coding, suffix in ((1, "gzip", ".gz"), (2, "br", ".br")):
        quality = encodings.get(coding, encodings.get("*", 0.0))
        compressed = candidate.with_name(candidate.name + suffix)
        if (
            quality > 0
            and compressed.is_file()
            and not compressed.is_symlink()
            and compressed.stat().st_mtime_ns >= original_stat.st_mtime_ns
        ):
            choices.append((quality, preference, compressed, coding))
    quality, _preference, representation, coding = max(choices)
    if quality <= 0:
        return error_response(
            HTTPStatus.NOT_ACCEPTABLE,
            "not_acceptable",
            "no acceptable asset encoding is available",
        )
    representation_stat = representation.stat()
    return file_response(
        ctx,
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


def check_host_header(
    request: StarletteRequest,
    server_address: tuple[str, int],
) -> Response | None:
    """Reject missing, duplicate, or foreign Host headers (DNS rebinding guard)."""
    authorities = [
        value.decode("latin-1")
        for key, value in request.scope.get("headers", ())
        if key == b"host"
    ]
    host, port = server_address
    if len(authorities) == 1 and matches_server_authority(
        authorities[0], str(host), int(port)
    ):
        return None
    return error_response(
        HTTPStatus.MISDIRECTED_REQUEST,
        "misdirected_request",
        "request authority does not match the local API",
        close_connection=True,
    )


def check_mutation_guards(
    request: StarletteRequest,
    plane: ControlPlane,
    server_address: tuple[str, int],
) -> Response | None:
    """Enforce same-origin CSRF protection and deployment pause on mutations."""
    fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
    if fetch_site == "cross-site":
        return error_response(
            HTTPStatus.FORBIDDEN,
            "cross_origin_forbidden",
            "cross-site mutation requests are forbidden",
            close_connection=True,
        )
    origin = (request.headers.get("origin") or "").strip()
    if origin:
        if origin.lower() == "null":
            return error_response(
                HTTPStatus.FORBIDDEN,
                "cross_origin_forbidden",
                "null origin mutation requests are forbidden",
                close_connection=True,
            )
        parsed_origin = urlsplit(origin)
        host_header = (request.headers.get("host") or "").strip()
        host, port = server_address
        origin_authority = parsed_origin.netloc
        forwarded_match = False
        if origin_authority:
            peer = request.client.host if request.client else ""
            try:
                is_loopback_peer = bool(peer) and ipaddress.ip_address(peer).is_loopback
            except ValueError:
                is_loopback_peer = False
            if is_loopback_peer:
                forwarded_host = (
                    (request.headers.get("x-forwarded-host") or "")
                    .split(",", 1)[0]
                    .strip()
                )
                if (
                    forwarded_host
                    and origin_authority.casefold() == forwarded_host.casefold()
                ):
                    forwarded_match = True
        if not origin_authority or (
            fetch_site != "same-origin"
            and not forwarded_match
            and origin_authority.casefold() != host_header.casefold()
            and not matches_server_authority(origin_authority, str(host), int(port))
        ):
            return error_response(
                HTTPStatus.FORBIDDEN,
                "cross_origin_forbidden",
                "cross-origin mutation requests are forbidden",
                close_connection=True,
            )
    if deployment_active(plane.deployment_marker, plane.deployment_journal):
        return error_response(
            HTTPStatus.SERVICE_UNAVAILABLE,
            "service_unavailable",
            "updates are paused during deployment",
            close_connection=True,
        )
    return None


def check_cors_simple_content_type(request: StarletteRequest) -> Response | None:
    raw_ct = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    if raw_ct in {
        "text/plain",
        "application/x-www-form-urlencoded",
        "multipart/form-data",
    }:
        return error_response(
            HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
            "unsupported_media_type",
            "simple cross-origin content types are not allowed",
            close_connection=True,
        )
    return None


async def read_request_body(
    request: StarletteRequest,
    raw_query: str,
    *,
    body_kind: str,
    max_bytes: int,
    allowed_query: frozenset[str],
) -> tuple[Any, str, Response | None]:
    """Validate framing, Content-Type, Content-Length, and decode JSON or image upload."""
    if raw_query and (
        not allowed_query or set(parse_qs(raw_query)) != allowed_query
    ):
        return (
            None,
            "",
            error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "this endpoint does not accept these query parameters",
                close_connection=True,
            ),
        )
    if request.headers.get("transfer-encoding") is not None:
        return (
            None,
            "",
            error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "transfer encoding is not supported",
                close_connection=True,
            ),
        )
    upload = body_kind == "image"
    content_type = (
        (request.headers.get("content-type") or "")
        .split(";", 1)[0]
        .strip()
        .lower()
    )
    accepted_types = (
        IMAGE_DESCRIPTION_CONTENT_TYPES if upload else {"application/json"}
    )
    if content_type not in accepted_types:
        return (
            None,
            "",
            error_response(
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                "unsupported_media_type",
                (
                    "Content-Type must be image/png, image/jpeg, or image/webp"
                    if upload
                    else "Content-Type must be application/json"
                ),
                close_connection=True,
            ),
        )
    raw_length = request.headers.get("content-length")
    if raw_length is None:
        return (
            None,
            "",
            error_response(
                HTTPStatus.LENGTH_REQUIRED,
                "length_required",
                "Content-Length is required",
                close_connection=True,
            ),
        )
    try:
        length = int(raw_length)
    except ValueError:
        return (
            None,
            "",
            error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "Content-Length must be an integer",
                close_connection=True,
            ),
        )
    if length < 0:
        return (
            None,
            "",
            error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "Content-Length must not be negative",
                close_connection=True,
            ),
        )
    if length > max_bytes:
        return (
            None,
            "",
            error_response(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                "request_too_large",
                f"{'image upload' if upload else 'job request'} must be at most {max_bytes} bytes",
                close_connection=True,
            ),
        )
    try:
        raw = await request.body()
    except ClientDisconnect:
        return (
            None,
            "",
            error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "request body ended before Content-Length bytes arrived",
                close_connection=True,
            ),
        )
    if len(raw) != length:
        return (
            None,
            "",
            error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "request body ended before Content-Length bytes arrived",
                close_connection=True,
            ),
        )
    if upload:
        return raw, content_type, None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        RecursionError,
        ValueError,
    ):
        return (
            None,
            "",
            error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_json",
                "request body must be valid UTF-8 JSON",
                close_connection=True,
            ),
        )
    return payload, content_type, None


def parse_query(raw_query: str, allowed: set[str]) -> dict[str, str]:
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


def parse_limit(query: dict[str, str], default: int) -> int:
    try:
        return int(query.get("limit", default))
    except ValueError as exc:
        raise InvalidImageRequest("limit must be an integer") from exc


def parse_flag(value: str | None, name: str) -> bool:
    if value is None:
        return False
    if value in {"true", "1"}:
        return True
    if value in {"false", "0", ""}:
        return False
    raise InvalidImageRequest(f"{name} must be true or false")


def _lookup_key(exc: Exception) -> str:
    return str(exc.args[0])


DOMAIN_ERRORS: tuple[
    tuple[type[Exception], HTTPStatus, str, Callable[[Exception], str]], ...
] = (
    (ImageNotFoundError, HTTPStatus.NOT_FOUND, "image_not_found", str),
    (
        GenerationDataNotFoundError,
        HTTPStatus.NOT_FOUND,
        "generation_data_not_found",
        lambda _exc: "image has no embedded imago generation data",
    ),
    (
        InvalidGenerationDataError,
        HTTPStatus.UNPROCESSABLE_ENTITY,
        "invalid_generation_data",
        str,
    ),
    (InvalidImageRequest, HTTPStatus.BAD_REQUEST, "invalid_request", str),
    (InvalidImageDescription, HTTPStatus.BAD_REQUEST, "invalid_image", str),
    (
        ArchiveTooLargeError,
        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
        "archive_too_large",
        str,
    ),
    (JobNotFoundError, HTTPStatus.NOT_FOUND, "job_not_found", str),
    (JobNotCancellableError, HTTPStatus.CONFLICT, "job_not_cancellable", str),
    (InvalidJobRequest, HTTPStatus.BAD_REQUEST, "invalid_job", str),
    (
        RecipeNotFoundError,
        HTTPStatus.NOT_FOUND,
        "recipe_not_found",
        lambda _exc: "recipe not found",
    ),
    (ProtectedRecipeError, HTTPStatus.CONFLICT, "protected_recipe", str),
    (InvalidRecipeRequest, HTTPStatus.BAD_REQUEST, "invalid_recipe", str),
    (
        WorkflowTemplateNotFoundError,
        HTTPStatus.NOT_FOUND,
        "workflow_template_not_found",
        _lookup_key,
    ),
    (
        ProtectedWorkflowTemplateError,
        HTTPStatus.CONFLICT,
        "protected_workflow_template",
        str,
    ),
    (
        InvalidWorkflowTemplateRequest,
        HTTPStatus.BAD_REQUEST,
        "invalid_workflow_template",
        str,
    ),
    (
        WorkflowRunNotFoundError,
        HTTPStatus.NOT_FOUND,
        "workflow_run_not_found",
        _lookup_key,
    ),
    (
        InvalidWorkflowRunRequest,
        HTTPStatus.BAD_REQUEST,
        "invalid_workflow_run",
        str,
    ),
    (
        EditSessionNotFoundError,
        HTTPStatus.NOT_FOUND,
        "edit_session_not_found",
        _lookup_key,
    ),
    (
        InvalidEditSessionRequest,
        HTTPStatus.BAD_REQUEST,
        "invalid_edit_session",
        str,
    ),
    (
        ComparisonNotFoundError,
        HTTPStatus.NOT_FOUND,
        "comparison_not_found",
        _lookup_key,
    ),
    (
        ComparisonReviewConflictError,
        HTTPStatus.CONFLICT,
        "comparison_review_conflict",
        str,
    ),
    (
        InvalidComparisonRequest,
        HTTPStatus.BAD_REQUEST,
        "invalid_comparison",
        str,
    ),
    (
        InvalidIdentityReference,
        HTTPStatus.BAD_REQUEST,
        "invalid_identity_reference",
        str,
    ),
    (
        MemoryAdmissionError,
        HTTPStatus.SERVICE_UNAVAILABLE,
        "insufficient_vram",
        str,
    ),
    (
        SubscriberLimitError,
        HTTPStatus.SERVICE_UNAVAILABLE,
        "too_many_streams",
        str,
    ),
)
DOMAIN_ERROR_TYPES = tuple(entry[0] for entry in DOMAIN_ERRORS)
INVALID_REQUEST_ERRORS = (
    InvalidJobRequest,
    InvalidIdentityReference,
    InvalidWorkflowRunRequest,
    InvalidEditSessionRequest,
    InvalidComparisonRequest,
)


def domain_error_response(
    exc: Exception,
    route: ApiRoute,
    *,
    close_connection: bool,
) -> Response:
    if route.invalid_code is not None and isinstance(exc, INVALID_REQUEST_ERRORS):
        return error_response(
            HTTPStatus.BAD_REQUEST,
            route.invalid_code,
            str(exc),
            close_connection=close_connection,
        )
    status, code, message_fn = next(
        (status, code, message_fn)
        for kind, status, code, message_fn in DOMAIN_ERRORS
        if isinstance(exc, kind)
    )
    return error_response(
        status,
        code,
        message_fn(exc),
        close_connection=close_connection,
    )


def server_error_response(
    code: str,
    message: str,
    log_message: str,
    *log_args: object,
    close_connection: bool = False,
) -> Response:
    logger.exception(log_message, *log_args)
    return error_response(
        HTTPStatus.INTERNAL_SERVER_ERROR,
        code,
        message,
        close_connection=close_connection,
    )


async def dispatch_route(ctx: ApiContext, route: ApiRoute) -> Response:
    """Execute ``route`` (sync in worker thread or async inline) with uniform error handling."""
    close_on_error = ctx.method in {"POST", "PUT", "PATCH"}
    store_error = route.store_error
    try:
        if route.is_async:
            return await route.handler(ctx)
        return await anyio.to_thread.run_sync(route.handler, ctx)
    except DOMAIN_ERROR_TYPES as exc:
        return domain_error_response(exc, route, close_connection=close_on_error)
    except FileNotFoundError as exc:
        if store_error is None and route.missing_file_message is not None:
            return error_response(
                HTTPStatus.NOT_FOUND,
                "image_not_found",
                route.missing_file_message,
                close_connection=close_on_error,
            )
        code, message = store_error or ("io_error", str(exc))
        return server_error_response(
            code, message, "API request failed", close_connection=close_on_error
        )
    except (ConnectionError, TimeoutError):
        raise
    except OSError as exc:
        code, message = store_error or ("io_error", str(exc))
        return server_error_response(
            code, message, "API request failed", close_connection=close_on_error
        )
    except (sqlite3.DatabaseError, SubmittedJobSchemaError):
        code, message = store_error or (
            "job_store_error",
            "submitted-job state is unavailable",
        )
        return server_error_response(
            code,
            message,
            "submitted-job request failed",
            close_connection=close_on_error,
        )
    except Exception:
        return server_error_response(
            "internal_error",
            "the request failed",
            "API request failed",
            close_connection=close_on_error,
        )
