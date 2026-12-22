"""First-party MCP surface backed by the local Imago HTTP API."""

from __future__ import annotations

import base64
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
from starlette.types import ASGIApp

logger = logging.getLogger(__name__)

DEFAULT_REQUEST_TIMEOUT = 15.0
BASE_LONG_EDGE = 1024
MAX_SCALE_FACTOR = 2
MIN_BASE_SHORT_EDGE = 256
MCP_ENHANCEMENT_PRESET = "base-only"
MCP_BASE_PARAM_FIELDS = frozenset(
    {
        "seed",
        "width",
        "height",
        "loras",
        "visual_relay_mode",
        "final_cleanup",
        "tonal_balance",
    }
)
MCP_SEMANTIC_PARAM_FIELDS = frozenset(
    {"workflow"}
)
MAX_JSON_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_PREVIEW_BYTES = 8 * 1024 * 1024
MAX_FULL_IMAGE_BYTES = 32 * 1024 * 1024
MAX_MCP_REQUEST_BYTES = 1024 * 1024
MCP_STARTUP_TIMEOUT = 15.0
MCP_SHUTDOWN_TIMEOUT = 15.0
IMAGE_MEDIA_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})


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

    def request_json(
        self,
        method: str,
        path: str,
        *,
        query: dict[str, str | int | bool | None] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = self._url(path, query)
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(
                payload,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = Request(url, data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw = response.read(MAX_JSON_RESPONSE_BYTES + 1)
                content_type = response.headers.get_content_type()
        except HTTPError as exc:
            raw = exc.read(MAX_JSON_RESPONSE_BYTES + 1)
            if len(raw) > MAX_JSON_RESPONSE_BYTES:
                raise ImagoApiUnavailable(
                    "Imago API error response exceeded 16 MiB"
                ) from exc
            self._raise_api_error(exc.code, raw)
        except (URLError, TimeoutError, OSError) as exc:
            raise ImagoApiUnavailable(
                f"Imago API is unavailable at {self.base_url}: {exc}"
            ) from exc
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
        request = Request(
            self._url(path, query),
            headers={"Accept": ", ".join(sorted(IMAGE_MEDIA_TYPES))},
            method="GET",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                content_type = response.headers.get_content_type()
                content_length = response.headers.get("Content-Length")
                if content_length is not None:
                    try:
                        declared_length = int(content_length)
                    except ValueError as exc:
                        raise ImagoApiUnavailable(
                            "Imago API returned an invalid image content length"
                        ) from exc
                    if declared_length < 0 or declared_length > byte_limit:
                        raise ImagoApiUnavailable(
                            f"Imago {variant} image exceeds the "
                            f"{byte_limit // (1024 * 1024)} MiB MCP limit"
                        )
                raw = response.read(byte_limit + 1)
        except HTTPError as exc:
            error = exc.read(MAX_JSON_RESPONSE_BYTES + 1)
            if len(error) > MAX_JSON_RESPONSE_BYTES:
                raise ImagoApiUnavailable(
                    "Imago API error response exceeded 16 MiB"
                ) from exc
            self._raise_api_error(exc.code, error)
        except ImagoApiUnavailable:
            raise
        except (URLError, TimeoutError, OSError) as exc:
            raise ImagoApiUnavailable(
                f"Imago API is unavailable at {self.base_url}: {exc}"
            ) from exc
        if content_type not in IMAGE_MEDIA_TYPES:
            raise ImagoApiUnavailable(
                f"Imago API returned unexpected image content type "
                f"{content_type!r}"
            )
        if len(raw) > byte_limit:
            raise ImagoApiUnavailable(
                f"Imago {variant} image exceeds the "
                f"{byte_limit // (1024 * 1024)} MiB MCP limit"
            )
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
            multiple = defaults["options"]["model_backends"][model]["resolution"]["multiple"]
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
        raise ValueError("scale_factor must be 1 or 2")
    long_edge = BASE_LONG_EDGE * scale_factor
    short_edge = round(
        long_edge * short_ratio / long_ratio / multiple
    ) * multiple
    if short_edge < MIN_BASE_SHORT_EDGE:
        raise ValueError(
            f"aspect_ratio produces an edge below {MIN_BASE_SHORT_EDGE} pixels"
        )
    if ratio_width >= ratio_height:
        return long_edge, short_edge
    return short_edge, long_edge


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
        or frozenset(params)
        not in {
            MCP_BASE_PARAM_FIELDS,
            MCP_BASE_PARAM_FIELDS | MCP_SEMANTIC_PARAM_FIELDS,
        }
        or params.get("workflow", "standard") != "standard"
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
    job_id: str,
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
    return CallToolResult(
        content=[
            ImageContent(
                data=base64.b64encode(image.data).decode("ascii"),
                mimeType=image.mime_type,
            )
        ],
        structuredContent={
            "image": {
                "job_id": job_id,
                "variant": variant,
                "mime_type": image.mime_type,
                "bytes": len(image.data),
                **({"max_side": max_side} if variant == "preview" else {}),
            }
        },
    )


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
            "Call imago_generate with a prompt and optional aspect ratio. "
            "Poll imago_get_generation with the returned job ID, then call "
            "imago_get_generation_image with that same ID. Generation always "
            "uses Base-only output processing; scale_factor 1 is a 1024-pixel "
            "long edge and 2 is a 2048-pixel long edge."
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
                max_length=32_768,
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
            Annotated[int, Field(ge=0, le=(1 << 64) - 1)]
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
            "enhancement": {
                "preset": MCP_ENHANCEMENT_PRESET,
                "revision": 1,
            },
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
        max_side: Annotated[int, Field(ge=128, le=2048)] = 1024,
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
        failure_callback: Callable[[], None] | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.api_base_url = api_base_url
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
        app: ASGIApp = self.mcp.streamable_http_app(
            json_response=True,
            stateless_http=True,
            max_request_body_size=MAX_MCP_REQUEST_BYTES,
            transport_security=transport_security(self.host, self.port),
            host=self.host,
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
