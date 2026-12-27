"""First-party MCP surface backed by the local Imago HTTP API."""

from __future__ import annotations

import base64
from contextvars import ContextVar
import ipaddress
import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from http import HTTPStatus
from importlib.metadata import PackageNotFoundError, version
from typing import Annotated, Any, Literal, Never
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen

import uvicorn
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import CallToolResult, ImageContent, ToolAnnotations
from pydantic import Field
from starlette.requests import Request as StarletteRequest
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send

from .access_tokens import TOKEN_PREFIX
from .image_description import SUPPORTED_CONTENT_TYPES
from .limits import BASE_ONLY_PRESET, MAX_PROMPT_LENGTH, MAX_SEED, MAX_THUMBNAIL_SIDE
from .resolution import ratio_dimensions

logger = logging.getLogger(__name__)

DEFAULT_REQUEST_TIMEOUT = 15.0
BASE_LONG_EDGE = 1024
MAX_SCALE_FACTOR = 2
MIN_BASE_SHORT_EDGE = 256
MCP_ENHANCEMENT_PRESET = BASE_ONLY_PRESET
#: Exactly the parameters ``imago_generate`` sends.
MCP_BASE_PARAM_FIELDS = frozenset(
    {
        "seed",
        "width",
        "height",
        "workflow",
        "loras",
        "visual_relay_mode",
        "final_cleanup",
        "tonal_balance",
    }
)
MAX_JSON_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_PREVIEW_BYTES = 8 * 1024 * 1024
MAX_FULL_IMAGE_BYTES = 32 * 1024 * 1024
MAX_MCP_REQUEST_BYTES = 16 * 1024 * 1024
MAX_REFERENCE_UPLOAD_BYTES = 12 * 1024 * 1024
MCP_STARTUP_TIMEOUT = 15.0
MCP_SHUTDOWN_TIMEOUT = 15.0
IMAGE_MEDIA_TYPES = frozenset(SUPPORTED_CONTENT_TYPES)

#: Per-request Authorization header captured by the MCP ASGI middleware and
#: forwarded to the local Imago HTTP API.
_MCP_AUTHORIZATION: ContextVar[str | None] = ContextVar(
    "imago_mcp_authorization",
    default=None,
)


def _wrap_mcp_bearer_auth(app: ASGIApp, *, auth_enabled: bool) -> ASGIApp:
    """Capture ``Authorization: Bearer <pat>`` on MCP HTTP calls and enforce PAT when auth is enabled."""

    async def middleware(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        path = scope.get("path", "")
        if path == "/health":
            await app(scope, receive, send)
            return

        auth_headers = [
            value.decode("latin-1").strip()
            for key, value in scope.get("headers", ())
            if key == b"authorization"
        ]
        forwarded: str | None = None
        if auth_headers:
            if len(auth_headers) != 1:
                response = JSONResponse(
                    {
                        "error": {
                            "code": "invalid_token",
                            "message": "exactly one Authorization header is allowed",
                        }
                    },
                    status_code=int(HTTPStatus.UNAUTHORIZED),
                    headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
                )
                await response(scope, receive, send)
                return
            forwarded = auth_headers[0]
        if auth_enabled:
            scheme, _, secret = forwarded.partition(" ") if forwarded else ("", "", "")
            if scheme.lower() != "bearer" or not secret.strip().startswith(TOKEN_PREFIX):
                response = JSONResponse(
                    {
                        "error": {
                            "code": "unauthenticated",
                            "message": "MCP requires an Authorization: Bearer imago_pat_... personal access token",
                        }
                    },
                    status_code=int(HTTPStatus.UNAUTHORIZED),
                    headers={"WWW-Authenticate": 'Bearer realm="Imago MCP"'},
                )
                await response(scope, receive, send)
                return

        token = _MCP_AUTHORIZATION.set(forwarded)
        try:
            await app(scope, receive, send)
        finally:
            _MCP_AUTHORIZATION.reset(token)

    return middleware


class ImagoApiError(RuntimeError):
    """One explicit non-success response from the Imago API."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code

    def tool_message(self) -> str:
        return f"Imago API returned HTTP {self.status} ({self.code}): {self}"


class ImagoApiUnavailable(RuntimeError):
    """The local Imago API could not be reached or decoded."""


@dataclass(frozen=True, slots=True)
class ImagoImageContent:
    data: bytes
    mime_type: str


def loopback_http_url(host: str, port: int) -> str:
    """Build an HTTP origin for a numeric loopback address."""

    address = ipaddress.ip_address(host)
    if not address.is_loopback:
        raise ValueError("host must be a loopback IP address")
    authority = f"[{address}]" if address.version == 6 else str(address)
    return f"http://{authority}:{port}"


def transport_security(host: str, port: int) -> TransportSecuritySettings:
    address = ipaddress.ip_address(host)
    if not address.is_loopback:
        raise ValueError("host must be a loopback IP address")
    authorities = {f"[{host}]" if address.version == 6 else host,
                   f"[{address}]" if address.version == 6 else str(address)}
    if address in {ipaddress.ip_address("127.0.0.1"), ipaddress.ip_address("::1")}:
        authorities.update({"127.0.0.1", "localhost", "[::1]"})
    suffix = str(port) if port else "*"
    hosts = [f"{authority}:{suffix}" for authority in sorted(authorities)]
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True, allowed_hosts=hosts,
        allowed_origins=[f"http://{authority}" for authority in hosts],
    )


def _validate_api_base_url(value: str) -> str:
    parsed = urlsplit(value)
    if (
        parsed.scheme != "http"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
        or parsed.hostname is None
        or parsed.port is None
    ):
        raise ValueError(
            "Imago API URL must be an HTTP loopback origin with an explicit port"
        )
    try:
        address = ipaddress.ip_address(parsed.hostname)
    except ValueError as exc:
        raise ValueError("Imago API URL must use a numeric loopback host") from exc
    if not address.is_loopback:
        raise ValueError("Imago API URL must use a loopback host")
    return value.rstrip("/")


class ImagoApiClient:
    """Strict JSON client for one fixed local Imago API origin."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = DEFAULT_REQUEST_TIMEOUT,
    ) -> None:
        self.base_url = _validate_api_base_url(base_url)
        if timeout <= 0:
            raise ValueError("Imago API timeout must be positive")
        self.timeout = timeout

    def _url(
        self,
        path: str,
        query: dict[str, str | int | bool | None] | None = None,
    ) -> str:
        if (
            not path.startswith("/")
            or path.startswith("//")
            or "?" in path
            or "#" in path
        ):
            raise ValueError("Imago API path must be an absolute path without a query")
        encoded_query = urlencode(
            {
                key: (
                    "true"
                    if value is True
                    else "false"
                    if value is False
                    else value
                )
                for key, value in (query or {}).items()
                if value is not None
            }
        )
        url = f"{self.base_url}{path}"
        if encoded_query:
            url = f"{url}?{encoded_query}"
        return url

    def _send(
        self,
        request: Request,
        limit: int,
        *,
        inspect: Callable[[Any], None] | None = None,
    ) -> tuple[bytes, str]:
        """The response to ``request``: its body (read up to one byte past
        ``limit``, so the caller can tell it was too long) and its content
        type. An error status raises the API's error and an unreachable API
        :class:`ImagoApiUnavailable`; ``inspect(response)`` may reject the
        response before its body is read."""
        auth_header = _MCP_AUTHORIZATION.get()
        if auth_header and not request.has_header("Authorization"):
            request.add_header("Authorization", auth_header)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                if inspect is not None:
                    inspect(response)
                return response.read(limit + 1), response.headers.get_content_type()
        except HTTPError as exc:
            error = exc.read(MAX_JSON_RESPONSE_BYTES + 1)
            if len(error) > MAX_JSON_RESPONSE_BYTES:
                raise ImagoApiUnavailable(
                    "Imago API error response exceeded 16 MiB"
                ) from exc
            self._raise_api_error(exc.code, error)
        except (URLError, TimeoutError, OSError) as exc:
            raise ImagoApiUnavailable(
                f"Imago API is unavailable at {self.base_url}: {exc}"
            ) from exc

    @staticmethod
    def _decode_json(raw: bytes, content_type: str) -> dict[str, Any]:
        """A JSON response body as the object it must be."""
        if len(raw) > MAX_JSON_RESPONSE_BYTES:
            raise ImagoApiUnavailable("Imago API JSON response exceeded 16 MiB")
        if content_type != "application/json":
            raise ImagoApiUnavailable(
                f"Imago API returned unexpected content type {content_type!r}"
            )
        try:
            value = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise ImagoApiUnavailable(
                "Imago API returned malformed JSON"
            ) from exc
        if not isinstance(value, dict):
            raise ImagoApiUnavailable(
                "Imago API returned JSON that was not an object"
            )
        return value

    def request_json(
        self,
        method: str,
        path: str,
        *,
        query: dict[str, str | int | bool | None] | None = None,
        payload: dict[str, Any] | None = None,
        body: bytes | None = None,
        content_type: str | None = None,
    ) -> dict[str, Any]:
        """The JSON object ``method`` on ``path`` answers, sending
        ``payload`` as JSON or ``body`` as ``content_type``."""
        data = body
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(
                payload,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
            headers["Content-Type"] = "application/json"
        elif content_type is not None:
            headers["Content-Type"] = content_type
        request = Request(self._url(path, query), data=data, headers=headers, method=method)
        return self._decode_json(*self._send(request, MAX_JSON_RESPONSE_BYTES))

    def image_content(
        self,
        image_id: str,
        *,
        variant: Literal["preview", "full"],
        max_side: int,
    ) -> ImagoImageContent:
        if variant == "preview":
            path = f"/v1/images/{self._segment(image_id)}/thumbnail"
            query = {"max_side": max_side}
            byte_limit = MAX_PREVIEW_BYTES
        else:
            path = f"/v1/images/{self._segment(image_id)}"
            query = None
            byte_limit = MAX_FULL_IMAGE_BYTES
        too_large = (
            f"Imago {variant} image exceeds the "
            f"{byte_limit // (1024 * 1024)} MiB MCP limit"
        )

        def check_length(response: Any) -> None:
            content_length = response.headers.get("Content-Length")
            if content_length is None:
                return
            try:
                declared_length = int(content_length)
            except ValueError as exc:
                raise ImagoApiUnavailable(
                    "Imago API returned an invalid image content length"
                ) from exc
            if declared_length < 0 or declared_length > byte_limit:
                raise ImagoApiUnavailable(too_large)

        request = Request(
            self._url(path, query),
            headers={"Accept": ", ".join(sorted(IMAGE_MEDIA_TYPES))},
            method="GET",
        )
        raw, content_type = self._send(request, byte_limit, inspect=check_length)
        if content_type not in IMAGE_MEDIA_TYPES:
            raise ImagoApiUnavailable(
                f"Imago API returned unexpected image content type "
                f"{content_type!r}"
            )
        if len(raw) > byte_limit:
            raise ImagoApiUnavailable(too_large)
        return ImagoImageContent(raw, content_type)

    @staticmethod
    def _raise_api_error(status: int, raw: bytes) -> Never:
        code = "http_error"
        try:
            message = HTTPStatus(status).phrase
        except ValueError:
            message = "Request failed"
        try:
            payload = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            payload = None
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict):
                if isinstance(error.get("code"), str):
                    code = error["code"]
                if isinstance(error.get("message"), str):
                    message = error["message"]
        raise ImagoApiError(status, code, message)

    @staticmethod
    def _segment(value: str) -> str:
        return quote(value, safe="")

    def create_generation(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request_json("POST", "/v1/jobs", payload=payload)

    def canvas_multiple(self) -> int:
        """The side multiple of the model a generation that names no model
        renders with: the default recipe's model, as its descriptor declares."""
        defaults = self.request_json("GET", "/v1/defaults")
        try:
            model = defaults["params"]["model"]
            options = defaults["options"]
            entry = options["model_backends"][model]
            backend = options["backend_families"][entry["backend_id"]]
            multiple = backend["resolution"]["multiple"]
        except (KeyError, TypeError) as exc:
            raise ImagoApiUnavailable("Imago API returned malformed generation defaults") from exc
        if isinstance(multiple, bool) or not isinstance(multiple, int) or multiple <= 0:
            raise ImagoApiUnavailable("Imago API returned malformed generation defaults")
        return multiple

    def get_job(self, job_id: str) -> dict[str, Any]:
        return self.request_json(
            "GET",
            f"/v1/jobs/{self._segment(job_id)}",
        )

    def resolve_image_path(self, path: str) -> dict[str, Any]:
        return self.request_json(
            "GET",
            "/v1/images/resolve",
            query={"path": path},
        )

    def upload_reference_bytes(
        self,
        raw: bytes,
        *,
        mime_type: str,
        kind: Literal["source", "identity", "mask"],
    ) -> dict[str, Any]:
        if mime_type not in IMAGE_MEDIA_TYPES:
            raise ValueError(
                f"mime_type must be one of: {', '.join(sorted(IMAGE_MEDIA_TYPES))}"
            )
        if not raw:
            raise ValueError("image payload must not be empty")
        if len(raw) > MAX_REFERENCE_UPLOAD_BYTES:
            raise ValueError(
                f"image payload exceeds {MAX_REFERENCE_UPLOAD_BYTES // (1024 * 1024)} MiB"
            )
        return self.request_json(
            "POST",
            "/v1/identity-references" if kind == "identity" else "/v1/edit-references",
            query=None if kind == "identity" else {"kind": kind},
            body=raw,
            content_type=mime_type,
        )

    def import_reference_from_image(
        self,
        image_id: str,
        *,
        kind: Literal["source", "identity", "mask"],
    ) -> dict[str, Any]:
        return self.request_json(
            "POST",
            "/v1/workflow-references/from-images",
            payload={"kind": kind, "image_ids": [image_id]},
        )

    def list_workflow_templates(
        self,
        *,
        locale: str | None = None,
    ) -> dict[str, Any]:
        return self.request_json(
            "GET",
            "/v1/workflow-templates",
            query={"locale": locale} if locale else None,
        )

    def create_workflow_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request_json("POST", "/v1/workflow-runs", payload=payload)

    def get_workflow_run(self, run_id: str) -> dict[str, Any]:
        return self.request_json(
            "GET",
            f"/v1/workflow-runs/{self._segment(run_id)}",
        )

    def create_edit_session(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request_json("POST", "/v1/edit-sessions", payload=payload)

    def get_edit_session(self, session_id: str) -> dict[str, Any]:
        return self.request_json(
            "GET",
            f"/v1/edit-sessions/{self._segment(session_id)}",
        )

    def submit_edit_turn(
        self,
        session_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        return self.request_json(
            "POST",
            f"/v1/edit-sessions/{self._segment(session_id)}/turns",
            payload=payload,
        )

    def retry_edit_turn(
        self,
        session_id: str,
        turn_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        return self.request_json(
            "POST",
            f"/v1/edit-sessions/{self._segment(session_id)}/turns/{self._segment(turn_id)}/retry",
            payload=payload,
        )

    def promote_edit_turn(
        self,
        session_id: str,
        turn_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        return self.request_json(
            "POST",
            f"/v1/edit-sessions/{self._segment(session_id)}/turns/{self._segment(turn_id)}/promote",
            payload=payload,
        )


def _call_api(operation: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        return operation()
    except ImagoApiError as exc:
        raise ToolError(exc.tool_message()) from exc
    except ImagoApiUnavailable as exc:
        raise ToolError(str(exc)) from exc


def base_dimensions(
    aspect_ratio: str,
    scale_factor: Literal[1, 2] = 1,
    *,
    multiple: int,
) -> tuple[int, int]:
    """Resolve an aspect ratio at a 1024 or 2048 pixel long edge, with the
    short edge rounded to the model's side ``multiple``."""

    parts = aspect_ratio.split(":")
    if len(parts) != 2:
        raise ValueError("aspect_ratio must use WIDTH:HEIGHT, for example 16:9")
    try:
        ratio_width, ratio_height = (int(part) for part in parts)
    except ValueError as exc:
        raise ValueError(
            "aspect_ratio must use positive integers, for example 16:9"
        ) from exc
    if ratio_width <= 0 or ratio_height <= 0:
        raise ValueError("aspect_ratio values must be positive")
    long_ratio = max(ratio_width, ratio_height)
    short_ratio = min(ratio_width, ratio_height)
    if long_ratio > short_ratio * 4:
        raise ValueError("aspect_ratio must be between 1:4 and 4:1")
    if scale_factor not in {1, MAX_SCALE_FACTOR}:
        raise ValueError(f"scale_factor must be 1 or {MAX_SCALE_FACTOR}")
    width, height = ratio_dimensions(
        ratio_width, ratio_height, BASE_LONG_EDGE * scale_factor, multiple,
    )
    if min(width, height) < MIN_BASE_SHORT_EDGE:
        raise ValueError(
            f"aspect_ratio produces an edge below {MIN_BASE_SHORT_EDGE} pixels"
        )
    return width, height


def _job_payload(response: dict[str, Any]) -> dict[str, Any]:
    job = response.get("job")
    if (
        not isinstance(job, dict)
        or not isinstance(job.get("id"), str)
        or not isinstance(job.get("state"), str)
    ):
        raise ImagoApiUnavailable("Imago API returned a malformed job response")
    return job


def _validate_mcp_base_job(job: dict[str, Any]) -> None:
    request = job.get("request")
    params = request.get("params") if isinstance(request, dict) else None
    enhancement = (
        request.get("enhancement")
        if isinstance(request, dict)
        else None
    )
    effective = job.get("effective")
    effective_params = (
        effective.get("params")
        if isinstance(effective, dict)
        else None
    )
    width = params.get("width") if isinstance(params, dict) else None
    height = params.get("height") if isinstance(params, dict) else None
    if (
        not isinstance(params, dict)
        or frozenset(params) != MCP_BASE_PARAM_FIELDS
        or params["workflow"] != "standard"
        or not isinstance(effective_params, dict)
        or effective_params.get("workflow", "standard") != "standard"
        or params.get("loras") != []
        or params.get("visual_relay_mode") != "off"
        or params.get("final_cleanup") is not False
        or params.get("tonal_balance") is not False
        or not isinstance(width, int)
        or not isinstance(height, int)
        or max(width, height) not in {BASE_LONG_EDGE, BASE_LONG_EDGE * 2}
        or min(width, height) < MIN_BASE_SHORT_EDGE
        or not isinstance(enhancement, dict)
        or enhancement.get("preset") != MCP_ENHANCEMENT_PRESET
    ):
        raise ImagoApiUnavailable(
            "generation was not created with the restricted MCP base profile"
        )


def _generation_summary(response: dict[str, Any]) -> dict[str, Any]:
    job = _job_payload(response)
    _validate_mcp_base_job(job)
    request = job.get("request")
    params = request.get("params") if isinstance(request, dict) else None
    resolution = (
        {
            "width": params["width"],
            "height": params["height"],
        }
        if (
            isinstance(params, dict)
            and isinstance(params.get("width"), int)
            and isinstance(params.get("height"), int)
        )
        else None
    )
    result = job.get("result")
    paths = result.get("paths") if isinstance(result, dict) else None
    image_count = (
        len(paths)
        if isinstance(paths, list)
        and all(isinstance(path, str) for path in paths)
        else 0
    )
    summary: dict[str, Any] = {
        "job_id": job["id"],
        "state": job["state"],
        "image_ready": job["state"] == "succeeded" and image_count > 0,
        "image_count": image_count,
    }
    if resolution is not None:
        summary["resolution"] = resolution
    for name in (
        "attempts",
        "created_at",
        "started_at",
        "finished_at",
        "error",
    ):
        if job.get(name) is not None:
            summary[name] = job[name]
    return summary


def _call_generation(
    operation: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    response = _call_api(operation)
    try:
        return _generation_summary(response)
    except ImagoApiUnavailable as exc:
        raise ToolError(str(exc)) from exc


def _generation_image_id(
    client: ImagoApiClient,
    job_id: str,
) -> str:
    response = _call_api(lambda: client.get_job(job_id))
    try:
        job = _job_payload(response)
        _validate_mcp_base_job(job)
        if job["state"] != "succeeded":
            raise ToolError(
                f"generation {job_id} is {job['state']}; "
                "the image is available after it succeeds"
            )
        result = job.get("result")
        paths = result.get("paths") if isinstance(result, dict) else None
        if (
            not isinstance(paths, list)
            or not paths
            or not isinstance(paths[0], str)
        ):
            raise ImagoApiUnavailable(
                f"generation {job_id} succeeded without an output image"
            )
        resolved = _call_api(lambda: client.resolve_image_path(paths[0]))
        image = resolved.get("image")
        if not isinstance(image, dict) or not isinstance(image.get("id"), str):
            raise ImagoApiUnavailable(
                "Imago API returned a malformed resolved image response"
            )
        return image["id"]
    except ImagoApiUnavailable as exc:
        raise ToolError(str(exc)) from exc


def _image_tool_result(
    client: ImagoApiClient,
    image_id: str,
    *,
    job_id: str | None = None,
    variant: Literal["preview", "full"],
    max_side: int,
) -> CallToolResult:
    try:
        image = client.image_content(
            image_id,
            variant=variant,
            max_side=max_side,
        )
    except ImagoApiError as exc:
        raise ToolError(exc.tool_message()) from exc
    except ImagoApiUnavailable as exc:
        raise ToolError(str(exc)) from exc
    meta: dict[str, Any] = {
        **({"job_id": job_id} if job_id is not None else {"image_id": image_id}),
        "variant": variant,
        "mime_type": image.mime_type,
        "bytes": len(image.data),
        **({"max_side": max_side} if variant == "preview" else {}),
    }
    return CallToolResult(
        content=[
            ImageContent(
                data=base64.b64encode(image.data).decode("ascii"),
                mimeType=image.mime_type,
            )
        ],
        structuredContent={"image": meta},
    )


def _compact_workflow_template(template: dict[str, Any]) -> dict[str, Any]:
    shots = template.get("shots")
    return {
        "id": template.get("id"),
        "name": template.get("name"),
        "description": template.get("description"),
        "category": template.get("category"),
        "builtin": bool(template.get("builtin", False)),
        "available": bool(template.get("available", True)),
        "execution_mode": template.get("execution_mode"),
        "required_reference_mode": template.get("required_reference_mode"),
        "slots": template.get("slots", []),
        "variables": template.get("variables", []),
        "shot_count": len(shots) if isinstance(shots, list) else 0,
        "eligible_models": template.get("eligible_models", []),
        "recommended_model": template.get("recommended_model"),
    }


def _compact_workflow_run(response: dict[str, Any]) -> dict[str, Any]:
    run = response.get("run")
    if not isinstance(run, dict) or not isinstance(run.get("id"), str):
        raise ImagoApiUnavailable("Imago API returned a malformed workflow run response")
    items = []
    for raw_item in run.get("items") or []:
        if not isinstance(raw_item, dict):
            continue
        item_entry: dict[str, Any] = {
            "index": raw_item.get("index"),
            "label": raw_item.get("label"),
            "job_id": raw_item.get("job_id"),
            "state": raw_item.get("state"),
            "image_ids": list(raw_item.get("image_ids") or []),
        }
        if raw_item.get("error"):
            item_entry["error"] = raw_item["error"]
        items.append(item_entry)
    return {
        "run_id": run["id"],
        "template_id": run.get("template_id"),
        "template_name": run.get("template_name"),
        "name": run.get("name"),
        "state": run.get("state"),
        "model": run.get("model"),
        "counts": run.get("counts"),
        "items": items,
        "created_at": run.get("created_at"),
    }


def _compact_edit_turn(turn: dict[str, Any]) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": turn.get("id"),
        "job_id": turn.get("job_id"),
        "state": turn.get("state"),
        "instruction": turn.get("instruction"),
        "parent_turn_id": turn.get("parent_turn_id"),
        "model": turn.get("model"),
        "mode": turn.get("mode"),
        "draft": turn.get("draft"),
        "result_image_id": turn.get("result_image_id"),
        "result_width": turn.get("result_width"),
        "result_height": turn.get("result_height"),
    }
    if turn.get("mask_reference_id"):
        entry["mask_reference_id"] = turn["mask_reference_id"]
    if turn.get("promoted_image_id"):
        entry["promoted_image_id"] = turn["promoted_image_id"]
    if turn.get("promoted_state"):
        entry["promoted_state"] = turn["promoted_state"]
    if turn.get("error"):
        entry["error"] = turn["error"]
    return entry


def _compact_edit_session(response: dict[str, Any]) -> dict[str, Any]:
    session = response.get("session")
    if not isinstance(session, dict) or not isinstance(session.get("id"), str):
        raise ImagoApiUnavailable("Imago API returned a malformed edit session response")
    raw_turns = session.get("turns") or []
    turns = [_compact_edit_turn(t) for t in raw_turns if isinstance(t, dict)]
    summary: dict[str, Any] = {
        "session_id": session["id"],
        "title": session.get("title"),
        "model": session.get("model"),
        "mode": session.get("mode"),
        "reference_resolution": session.get("reference_resolution"),
        "source_reference_id": session.get("source_reference_id"),
        "source_width": session.get("source_width"),
        "source_height": session.get("source_height"),
        "source_origin": session.get("source_origin"),
        "source_quality": session.get("source_quality"),
        "turns": turns,
        "created_at": session.get("created_at"),
        "updated_at": session.get("updated_at"),
    }
    if isinstance(response.get("turn"), dict):
        summary["turn"] = _compact_edit_turn(response["turn"])
    return summary


def _package_version() -> str:
    try:
        return version("imago")
    except PackageNotFoundError:
        return "0.1.0"


def build_mcp_server(client: ImagoApiClient) -> MCPServer:
    """Build an MCP server whose handlers delegate to ``client``."""

    server = MCPServer(
        "imago",
        title="Imago image service",
        version=_package_version(),
        instructions=(
            "For standalone text-to-image generation, call imago_generate, poll "
            "imago_get_generation, then fetch pixels via imago_get_generation_image. "
            "For declarative multi-shot or reference workflows, inspect templates "
            "with imago_list_workflow_templates, upload or import references via "
            "imago_upload_reference, launch with imago_run_workflow_template, poll "
            "imago_get_workflow_run, and retrieve outputs via imago_get_image. "
            "For conversational multi-turn image editing (including masked region "
            "edits and 4K promotion), create a session with imago_create_edit_session, "
            "iterate with imago_submit_edit_turn / imago_retry_edit_turn / "
            "imago_promote_edit_turn, poll imago_get_edit_session, and fetch "
            "result_image_id or promoted_image_id via imago_get_image."
        ),
        log_level="WARNING",
    )
    read_only = ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )
    enqueue = ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=False,
    )

    @server.tool(
        name="imago_generate",
        title="Generate an Imago image",
        annotations=enqueue,
    )
    def generate(
        prompt: Annotated[
            str,
            Field(
                min_length=1,
                max_length=MAX_PROMPT_LENGTH,
                description="Positive generation prompt.",
            ),
        ],
        aspect_ratio: Annotated[
            str,
            Field(
                pattern=r"^[1-9][0-9]?:[1-9][0-9]?$",
                description=(
                    "Width:height ratio between 1:4 and 4:1, such as "
                    "1:1, 3:2, 4:3, or 16:9."
                ),
            ),
        ] = "1:1",
        scale_factor: Literal[1, 2] = 1,
        seed: (
            Annotated[int, Field(ge=0, le=MAX_SEED)]
            | Literal["random"]
        ) = "random",
    ) -> dict[str, Any]:
        """Queue one Base-only image with a 1024 or 2048 pixel long edge."""

        multiple = _call_api(lambda: {"multiple": client.canvas_multiple()})["multiple"]
        try:
            width, height = base_dimensions(aspect_ratio, scale_factor, multiple=multiple)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        payload = {
            "prompt": prompt,
            "params": {
                "seed": seed,
                "width": width,
                "height": height,
                "workflow": "standard",
                "loras": [],
                "visual_relay_mode": "off",
                "final_cleanup": False,
                "tonal_balance": False,
            },
            "enhancement": {"preset": MCP_ENHANCEMENT_PRESET},
        }
        return _call_generation(lambda: client.create_generation(payload))

    @server.tool(
        name="imago_get_generation",
        title="Get an Imago generation",
        annotations=read_only,
    )
    def get_generation(job_id: str) -> dict[str, Any]:
        """Get compact status for a generation; poll until image_ready is true."""

        return _call_generation(lambda: client.get_job(job_id))

    @server.tool(
        name="imago_get_generation_image",
        title="Retrieve a generated Imago image",
        annotations=read_only,
    )
    def get_generation_image(
        job_id: str,
        variant: Literal["preview", "full"] = "preview",
        max_side: Annotated[int, Field(ge=1, le=MAX_THUMBNAIL_SIDE)] = MAX_THUMBNAIL_SIDE,
    ) -> CallToolResult:
        """Return this job's preview or full image as inline MCP image content."""

        image_id = _generation_image_id(client, job_id)
        return _image_tool_result(
            client,
            image_id,
            job_id=job_id,
            variant=variant,
            max_side=max_side,
        )

    @server.tool(
        name="imago_get_image",
        title="Retrieve a catalog image by ID",
        annotations=read_only,
    )
    def get_image(
        image_id: Annotated[
            str,
            Field(
                min_length=1,
                description="Catalog image ID from a workflow run item or edit turn.",
            ),
        ],
        variant: Literal["preview", "full"] = "preview",
        max_side: Annotated[int, Field(ge=1, le=MAX_THUMBNAIL_SIDE)] = MAX_THUMBNAIL_SIDE,
    ) -> CallToolResult:
        """Return any catalog image (workflow output or edit turn) as inline MCP image content."""

        return _image_tool_result(
            client,
            image_id,
            variant=variant,
            max_side=max_side,
        )

    @server.tool(
        name="imago_list_workflow_templates",
        title="List available workflow templates",
        annotations=read_only,
    )
    def list_workflow_templates(
        category: Annotated[
            str | None,
            Field(description="Optional category filter (e.g. portrait-set, ecommerce, restoration, cutout)."),
        ] = None,
        locale: Annotated[
            str | None,
            Field(description="Optional BCP-47 locale tag for localized template labels (e.g. zh, en)."),
        ] = None,
    ) -> dict[str, Any]:
        """List built-in and custom workflow templates with their slots, variables, and eligible models."""

        response = _call_api(lambda: client.list_workflow_templates(locale=locale))
        raw_templates = response.get("templates")
        if not isinstance(raw_templates, list):
            raise ToolError("Imago API returned malformed workflow templates")
        templates = [
            _compact_workflow_template(tpl)
            for tpl in raw_templates
            if isinstance(tpl, dict)
            and (category is None or tpl.get("category") == category)
        ]
        return {
            "templates": templates,
            "categories": response.get("categories", []),
        }

    @server.tool(
        name="imago_upload_reference",
        title="Upload or import a reference image",
        annotations=enqueue,
    )
    def upload_reference(
        kind: Literal["source", "identity", "mask"] = "source",
        image_id: Annotated[
            str | None,
            Field(description="Existing Imago catalog image ID to import as a reference (zero transfer)."),
        ] = None,
        image_base64: Annotated[
            str | None,
            Field(description="Base64-encoded PNG, JPEG, or WebP image bytes (alternative to image_id)."),
        ] = None,
        mime_type: Annotated[
            str,
            Field(description="MIME type when uploading image_base64 (image/png, image/jpeg, or image/webp)."),
        ] = "image/png",
    ) -> dict[str, Any]:
        """Register a source, identity, or mask reference image and return its reference ID and quality report."""

        if bool(image_id) == bool(image_base64):
            raise ToolError(
                "provide exactly one of image_id or image_base64"
            )
        if image_id:
            response = _call_api(
                lambda: client.import_reference_from_image(image_id, kind=kind)
            )
            refs = response.get("references")
            if not isinstance(refs, list) or not refs or not isinstance(refs[0], dict):
                raise ToolError("Imago API returned malformed reference import response")
            return {"reference": refs[0]}

        assert image_base64 is not None
        try:
            raw = base64.b64decode(image_base64, validate=True)
        except (ValueError, TypeError) as exc:
            raise ToolError(f"image_base64 is not valid base64: {exc}") from exc
        try:
            response = _call_api(
                lambda: client.upload_reference_bytes(
                    raw,
                    mime_type=mime_type,
                    kind=kind,
                )
            )
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        ref = response.get("reference")
        if not isinstance(ref, dict):
            raise ToolError("Imago API returned malformed reference upload response")
        return {"reference": ref}

    @server.tool(
        name="imago_run_workflow_template",
        title="Run a workflow template",
        annotations=enqueue,
    )
    def run_workflow_template(
        template_id: Annotated[
            str,
            Field(min_length=1, description="Template ID from imago_list_workflow_templates."),
        ],
        slots: Annotated[
            dict[str, list[str]] | None,
            Field(description="Mapping of slot key to reference IDs (from imago_upload_reference)."),
        ] = None,
        variables: Annotated[
            dict[str, str] | None,
            Field(description="Mapping of template variable keys to values."),
        ] = None,
        model: Annotated[
            str | None,
            Field(description="Optional model override from the template's eligible_models."),
        ] = None,
        name: Annotated[
            str | None,
            Field(description="Optional human-readable run name."),
        ] = None,
        width: Annotated[int | None, Field(ge=64, le=8192)] = None,
        height: Annotated[int | None, Field(ge=64, le=8192)] = None,
        use_source_size: bool | None = None,
        output_format: Literal["png", "jpeg", "webp"] | None = None,
        seed: Annotated[int, Field(ge=0, le=MAX_SEED)] | None = None,
        seed_strategy: Literal["random", "fixed", "incremental"] | None = None,
        enhancement_preset: str | None = None,
        draft: bool | None = None,
        prompts: Annotated[
            list[str] | None,
            Field(description="Prompt lines for prompt_file templates."),
        ] = None,
    ) -> dict[str, Any]:
        """Enqueue a declarative workflow template run; poll imago_get_workflow_run for outputs."""

        payload: dict[str, Any] = {"template_id": template_id}
        if name:
            payload["name"] = name
        if model:
            payload["model"] = model
        if slots is not None:
            payload["slots"] = slots
        if variables is not None:
            payload["variables"] = variables
        if prompts is not None:
            payload["prompts"] = prompts
        settings: dict[str, Any] = {}
        if width is not None:
            settings["width"] = width
        if height is not None:
            settings["height"] = height
        if use_source_size is not None:
            settings["use_source_size"] = use_source_size
        if output_format is not None:
            settings["output_format"] = output_format
        if seed is not None:
            settings["seed"] = seed
        if seed_strategy is not None:
            settings["seed_strategy"] = seed_strategy
        if enhancement_preset is not None:
            settings["enhancement_preset"] = enhancement_preset
        if draft is not None:
            settings["draft"] = draft
        if settings:
            payload["settings"] = settings

        response = _call_api(lambda: client.create_workflow_run(payload))
        try:
            return _compact_workflow_run(response)
        except ImagoApiUnavailable as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(
        name="imago_get_workflow_run",
        title="Get workflow run status and outputs",
        annotations=read_only,
    )
    def get_workflow_run(
        run_id: Annotated[str, Field(min_length=1, description="Workflow run ID.")],
    ) -> dict[str, Any]:
        """Poll a workflow run's status and per-item output image_ids."""

        response = _call_api(lambda: client.get_workflow_run(run_id))
        try:
            return _compact_workflow_run(response)
        except ImagoApiUnavailable as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(
        name="imago_create_edit_session",
        title="Create a conversational image editing session",
        annotations=enqueue,
    )
    def create_edit_session(
        source_image_id: Annotated[
            str | None,
            Field(description="Catalog image ID to edit (auto-recovers pre-upscale base when available)."),
        ] = None,
        source_reference_id: Annotated[
            str | None,
            Field(description="Uploaded reference ID from imago_upload_reference (alternative to source_image_id)."),
        ] = None,
        title: Annotated[str | None, Field(description="Optional session title.")] = None,
        model: Annotated[str | None, Field(description="Optional editing model ID.")] = None,
        mode: Annotated[str | None, Field(description="Optional editing reference mode ID.")] = None,
        reference_resolution: Annotated[
            int | None,
            Field(ge=0, le=2048, description="Working canvas long edge in pixels (0 for auto, or e.g. 1024, 1536, 2048)."),
        ] = None,
    ) -> dict[str, Any]:
        """Start a multi-turn conversational editing session on a source image."""

        if bool(source_image_id) == bool(source_reference_id):
            raise ToolError(
                "provide exactly one of source_image_id or source_reference_id"
            )
        payload: dict[str, Any] = {}
        if source_image_id:
            payload["source_image_id"] = source_image_id
        if source_reference_id:
            payload["source_reference_id"] = source_reference_id
        if title:
            payload["title"] = title
        if model:
            payload["model"] = model
        if mode:
            payload["mode"] = mode
        if reference_resolution is not None:
            payload["reference_resolution"] = reference_resolution

        response = _call_api(lambda: client.create_edit_session(payload))
        try:
            return _compact_edit_session(response)
        except ImagoApiUnavailable as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(
        name="imago_get_edit_session",
        title="Get an edit session and all turns",
        annotations=read_only,
    )
    def get_edit_session(
        session_id: Annotated[str, Field(min_length=1, description="Edit session ID.")],
    ) -> dict[str, Any]:
        """Poll an edit session and inspect every turn's status and result_image_id."""

        response = _call_api(lambda: client.get_edit_session(session_id))
        try:
            return _compact_edit_session(response)
        except ImagoApiUnavailable as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(
        name="imago_submit_edit_turn",
        title="Submit a conversational edit turn",
        annotations=enqueue,
    )
    def submit_edit_turn(
        session_id: Annotated[str, Field(min_length=1, description="Edit session ID.")],
        instruction: Annotated[
            str,
            Field(
                min_length=1,
                max_length=MAX_PROMPT_LENGTH,
                description="Natural-language editing instruction (supports {{source}} / {{refN}} tokens).",
            ),
        ],
        parent_turn_id: Annotated[
            str | None,
            Field(description="Optional previous turn ID to branch/continue from (omit to edit the original source)."),
        ] = None,
        mask_reference_id: Annotated[
            str | None,
            Field(description="Optional mask reference ID (white = editable region, black = preserved pixels)."),
        ] = None,
        extra_reference_ids: Annotated[
            list[str] | None,
            Field(description="Optional extra reference image IDs (e.g. replacement object or style guide)."),
        ] = None,
        model: str | None = None,
        mode: str | None = None,
        reference_resolution: Annotated[int | None, Field(ge=0, le=2048)] = None,
        seed: (
            Annotated[int, Field(ge=0, le=MAX_SEED)]
            | Literal["random"]
            | None
        ) = None,
        draft: bool = True,
    ) -> dict[str, Any]:
        """Enqueue one conversational edit turn (optionally constrained by a painted mask)."""

        payload: dict[str, Any] = {
            "instruction": instruction,
            "draft": draft,
        }
        if parent_turn_id is not None:
            payload["parent_turn_id"] = parent_turn_id
        if mask_reference_id is not None:
            payload["mask_reference_id"] = mask_reference_id
        if extra_reference_ids is not None:
            payload["extra_reference_ids"] = extra_reference_ids
        if model is not None:
            payload["model"] = model
        if mode is not None:
            payload["mode"] = mode
        if reference_resolution is not None:
            payload["reference_resolution"] = reference_resolution
        if seed is not None:
            payload["seed"] = seed

        response = _call_api(lambda: client.submit_edit_turn(session_id, payload))
        try:
            return _compact_edit_session(response)
        except ImagoApiUnavailable as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(
        name="imago_retry_edit_turn",
        title="Retry an edit turn with a fresh seed",
        annotations=enqueue,
    )
    def retry_edit_turn(
        session_id: Annotated[str, Field(min_length=1)],
        turn_id: Annotated[str, Field(min_length=1)],
        seed: (
            Annotated[int, Field(ge=0, le=MAX_SEED)]
            | Literal["random"]
            | None
        ) = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Re-run an existing edit turn as a non-destructive sibling attempt (preserving its mask and parent)."""

        payload: dict[str, Any] = {}
        if seed is not None:
            payload["seed"] = seed
        if model is not None:
            payload["model"] = model
        response = _call_api(
            lambda: client.retry_edit_turn(session_id, turn_id, payload)
        )
        try:
            return _compact_edit_session(response)
        except ImagoApiUnavailable as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(
        name="imago_promote_edit_turn",
        title="Promote an edit turn to high-resolution 4K output",
        annotations=enqueue,
    )
    def promote_edit_turn(
        session_id: Annotated[str, Field(min_length=1)],
        turn_id: Annotated[str, Field(min_length=1)],
        enhancement_preset: Annotated[
            str | None,
            Field(description="Optional enhancement preset name for promotion (omit for server default)."),
        ] = None,
    ) -> dict[str, Any]:
        """Promote a succeeded base-resolution draft edit turn to full-resolution 4K output."""

        payload: dict[str, Any] = {}
        if enhancement_preset is not None:
            payload["enhancement"] = {"preset": enhancement_preset}
        response = _call_api(
            lambda: client.promote_edit_turn(session_id, turn_id, payload)
        )
        try:
            summary = _compact_edit_session(response)
        except ImagoApiUnavailable as exc:
            raise ToolError(str(exc)) from exc
        job = response.get("job")
        if isinstance(job, dict) and isinstance(job.get("id"), str):
            summary["promote_job_id"] = job["id"]
        return summary

    @server.custom_route("/health", methods=["GET"])
    async def health(_request: StarletteRequest) -> Response:
        return JSONResponse({"status": "ok"})

    return server


class McpHttpServer:
    """Run the MCP ASGI app alongside the existing threaded Imago API."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        api_base_url: str,
        auth_enabled: bool = False,
        failure_callback: Callable[[], None] | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.api_base_url = api_base_url
        self.auth_enabled = auth_enabled
        self.failure_callback = failure_callback
        self.mcp: MCPServer | None = None
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None
        self._failure: BaseException | None = None
        self._closing = threading.Event()

    @property
    def url(self) -> str:
        return f"{loopback_http_url(self.host, self.port)}/mcp"

    def __enter__(self) -> McpHttpServer:
        client = ImagoApiClient(self.api_base_url)
        self.mcp = build_mcp_server(client)
        app: ASGIApp = _wrap_mcp_bearer_auth(
            self.mcp.streamable_http_app(
                json_response=True,
                stateless_http=True,
                max_request_body_size=MAX_MCP_REQUEST_BYTES,
                transport_security=transport_security(self.host, self.port),
                host=self.host,
            ),
            auth_enabled=self.auth_enabled,
        )
        config = uvicorn.Config(
            app,
            host=self.host,
            port=self.port,
            lifespan="on",
            log_config=None,
            access_log=False,
            timeout_graceful_shutdown=10,
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(
            target=self._run,
            name="imago-mcp-http",
        )
        self._thread.start()
        deadline = time.monotonic() + MCP_STARTUP_TIMEOUT
        while time.monotonic() < deadline:
            if self._failure is not None:
                self._stop()
                raise RuntimeError("MCP HTTP server failed to start") from self._failure
            if self._server.started:
                logger.info(
                    "MCP server listening at %s",
                    self.url,
                )
                return self
            if not self._thread.is_alive():
                self._stop()
                raise RuntimeError("MCP HTTP server stopped during startup")
            time.sleep(0.01)
        self._stop()
        raise TimeoutError("MCP HTTP server did not become ready")

    def _run(self) -> None:
        try:
            if self._server is None:
                raise RuntimeError("MCP HTTP server was not configured")
            self._server.run()
        except BaseException as exc:
            self._failure = exc
        finally:
            if (
                not self._closing.is_set()
                and self._server is not None
                and self._server.started
                and self.failure_callback is not None
            ):
                logger.error("MCP HTTP server stopped unexpectedly")
                self.failure_callback()

    def _stop(self) -> bool:
        self._closing.set()
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is None:
            return True
        self._thread.join(timeout=MCP_SHUTDOWN_TIMEOUT)
        if self._thread.is_alive() and self._server is not None:
            self._server.force_exit = True
            self._thread.join(timeout=2)
        return not self._thread.is_alive()

    def __exit__(self, *_exc: object) -> None:
        if not self._stop():
            logger.error("MCP HTTP server did not stop cleanly")
