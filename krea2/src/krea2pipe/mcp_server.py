"""First-party MCP surface backed by the local Krea2 HTTP API."""

from __future__ import annotations

import ipaddress
import json
import logging
import threading
import time
from collections.abc import Callable
from http import HTTPStatus
from importlib.metadata import PackageNotFoundError, version
from typing import Annotated, Any, Literal, Never
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen

import uvicorn
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field
from starlette.requests import Request as StarletteRequest
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

logger = logging.getLogger(__name__)

DEFAULT_REQUEST_TIMEOUT = 15.0
MAX_JSON_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_MCP_REQUEST_BYTES = 1024 * 1024
MCP_STARTUP_TIMEOUT = 15.0
MCP_SHUTDOWN_TIMEOUT = 15.0


class Krea2ApiError(RuntimeError):
    """One explicit non-success response from the Krea2 API."""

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
        return f"Krea2 API returned HTTP {self.status} ({self.code}): {self}"


class Krea2ApiUnavailable(RuntimeError):
    """The local Krea2 API could not be reached or decoded."""


def loopback_http_url(host: str, port: int) -> str:
    """Build an HTTP origin for a numeric loopback address."""

    address = ipaddress.ip_address(host)
    if not address.is_loopback:
        raise ValueError("host must be a loopback IP address")
    authority = f"[{address}]" if address.version == 6 else str(address)
    return f"http://{authority}:{port}"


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
            "Krea2 API URL must be an HTTP loopback origin with an explicit port"
        )
    try:
        address = ipaddress.ip_address(parsed.hostname)
    except ValueError as exc:
        raise ValueError("Krea2 API URL must use a numeric loopback host") from exc
    if not address.is_loopback:
        raise ValueError("Krea2 API URL must use a loopback host")
    return value.rstrip("/")


def validate_public_base_url(value: str) -> str:
    """Validate an optional URL used only to present browser-accessible assets."""

    if any(character.isspace() for character in value):
        raise ValueError("mcp-public-base-url must not contain whitespace")
    parsed = urlsplit(value)
    try:
        parsed.port
    except ValueError as exc:
        raise ValueError("mcp-public-base-url contains an invalid port") from exc
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.hostname is None
    ):
        raise ValueError(
            "mcp-public-base-url must be an HTTP(S) URL without credentials, "
            "query parameters, or a fragment"
        )
    if parsed.scheme == "http":
        try:
            address = ipaddress.ip_address(parsed.hostname)
        except ValueError as exc:
            raise ValueError(
                "mcp-public-base-url must use HTTPS unless it is loopback"
            ) from exc
        if not address.is_loopback:
            raise ValueError(
                "mcp-public-base-url must use HTTPS unless it is loopback"
            )
    return value.rstrip("/")


class Krea2ApiClient:
    """Strict JSON client for one fixed local Krea2 API origin."""

    def __init__(
        self,
        base_url: str,
        *,
        public_base_url: str | None = None,
        timeout: float = DEFAULT_REQUEST_TIMEOUT,
    ) -> None:
        self.base_url = _validate_api_base_url(base_url)
        self.public_base_url = (
            validate_public_base_url(public_base_url)
            if public_base_url is not None
            else self.base_url
        )
        if timeout <= 0:
            raise ValueError("Krea2 API timeout must be positive")
        self.timeout = timeout

    def request_json(
        self,
        method: str,
        path: str,
        *,
        query: dict[str, str | int | bool | None] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if (
            not path.startswith("/")
            or path.startswith("//")
            or "?" in path
            or "#" in path
        ):
            raise ValueError("Krea2 API path must be an absolute path without a query")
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
                raise Krea2ApiUnavailable(
                    "Krea2 API error response exceeded 16 MiB"
                ) from exc
            self._raise_api_error(exc.code, raw)
        except (URLError, TimeoutError, OSError) as exc:
            raise Krea2ApiUnavailable(
                f"Krea2 API is unavailable at {self.base_url}: {exc}"
            ) from exc
        if len(raw) > MAX_JSON_RESPONSE_BYTES:
            raise Krea2ApiUnavailable("Krea2 API JSON response exceeded 16 MiB")
        if content_type != "application/json":
            raise Krea2ApiUnavailable(
                f"Krea2 API returned unexpected content type {content_type!r}"
            )
        try:
            value = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise Krea2ApiUnavailable(
                "Krea2 API returned malformed JSON"
            ) from exc
        if not isinstance(value, dict):
            raise Krea2ApiUnavailable(
                "Krea2 API returned JSON that was not an object"
            )
        return value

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
        raise Krea2ApiError(status, code, message)

    @staticmethod
    def _segment(value: str) -> str:
        return quote(value, safe="")

    def status(self) -> dict[str, Any]:
        return self.request_json("GET", "/v1/status")

    def defaults(self) -> dict[str, Any]:
        return self.request_json("GET", "/v1/defaults")

    def create_generation(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request_json("POST", "/v1/jobs", payload=payload)

    def list_jobs(
        self,
        *,
        limit: int,
        cursor: str | None,
    ) -> dict[str, Any]:
        return self.request_json(
            "GET",
            "/v1/jobs",
            query={"limit": limit, "cursor": cursor},
        )

    def get_job(self, job_id: str) -> dict[str, Any]:
        return self.request_json(
            "GET",
            f"/v1/jobs/{self._segment(job_id)}",
        )

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        return self.request_json(
            "DELETE",
            f"/v1/jobs/{self._segment(job_id)}",
        )

    def list_images(
        self,
        *,
        limit: int,
        cursor: str | None,
        query_text: str | None,
        origin: Literal["job", "source"] | None,
        favorite: bool | None,
    ) -> dict[str, Any]:
        result = self.request_json(
            "GET",
            "/v1/images",
            query={
                "limit": limit,
                "cursor": cursor,
                "q": query_text,
                "origin": origin,
                "favorite": favorite,
            },
        )
        images = result.get("images")
        if isinstance(images, list):
            for image in images:
                if not isinstance(image, dict):
                    continue
                urls = image.get("urls")
                if not isinstance(urls, dict):
                    continue
                image["public_urls"] = {
                    key: self.asset_url(value)
                    for key, value in urls.items()
                    if isinstance(key, str) and isinstance(value, str)
                }
        result["asset_base_url"] = self.public_base_url
        return result

    def image_generation_data(self, image_id: str) -> dict[str, Any]:
        return self.request_json(
            "GET",
            f"/v1/images/{self._segment(image_id)}/generation-data",
        )

    def list_identity_references(self) -> dict[str, Any]:
        return self.request_json("GET", "/v1/identity-references")

    def asset_url(self, path: str) -> str:
        if not path.startswith("/") or path.startswith("//"):
            raise Krea2ApiUnavailable(
                "Krea2 API returned an unsafe asset URL"
            )
        return f"{self.public_base_url}{path}"

    def list_comparisons(self, *, limit: int) -> dict[str, Any]:
        return self.request_json(
            "GET",
            "/v1/comparisons",
            query={"limit": limit},
        )

    def get_comparison(self, run_id: str) -> dict[str, Any]:
        return self.request_json(
            "GET",
            f"/v1/comparisons/{self._segment(run_id)}",
        )

    def preview_comparison(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request_json(
            "POST",
            "/v1/comparisons/preview",
            payload=payload,
        )

    def create_comparison(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request_json(
            "POST",
            "/v1/comparisons",
            payload=payload,
        )


class _StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )


class LoraSelection(_StrictModel):
    name: str = Field(description="LoRA model ID from generation options.")
    strength: float = Field(description="LoRA strength accepted by the deployment.")
    triggers: list[str] | None = Field(
        default=None,
        description="Optional ordered trigger phrases for this LoRA.",
    )


class GenerationParams(_StrictModel):
    seed: int | Literal["random"] | None = None
    width: int | None = Field(default=None, ge=64, le=4096)
    height: int | None = Field(default=None, ge=64, le=4096)
    steps: int | None = Field(default=None, ge=1, le=100)
    model: str | None = None
    negative_prompt: str | None = None
    negative_guidance_strength: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )
    negative_guidance_steps: int | None = Field(default=None, ge=1, le=100)
    cfg: float | None = Field(default=None, gt=0)
    sampler: str | None = None
    scheduler: str | None = None
    anatomy_review: bool | None = None
    visual_relay_mode: Literal["off", "fast", "fidelity"] | None = None
    visual_relay_source_prefix: str | None = None
    visual_relay_target_prefix: str | None = None
    final_cleanup: bool | None = None
    final_cleanup_strength: float | None = Field(default=None, ge=0, le=1)
    tonal_balance: bool | None = None
    loras: list[LoraSelection] | None = Field(default=None, max_length=16)


class GenerationIdentity(_StrictModel):
    subject: str = Field(description="Managed subject reference ID.")
    scene: str | None = Field(
        default=None,
        description="Optional managed scene reference ID.",
    )


class GenerationControl(_StrictModel):
    image: str = Field(description="Managed structure reference ID.")
    type: Literal["depth"] = "depth"
    mode: Literal["fast", "fidelity"] | None = None
    strength: float = Field(default=0.7, ge=0, le=1)


class GenerationOutput(_StrictModel):
    subdir: str = Field(description="Contained subdirectory under job-output-dir.")
    format: Literal["png", "jpg", "webp"] | None = None


class TiledRedrawSettings(_StrictModel):
    enabled: bool
    upscale_model: str
    upscale_by: float = Field(gt=0)
    steps: int = Field(ge=1, le=100)
    sampler: str
    scheduler: str
    denoise: float = Field(ge=0, le=1)
    traversal: str
    seed: int | Literal["random"]


class ColorMatchSettings(_StrictModel):
    enabled: bool
    method: str
    strength: float = Field(ge=0, le=1)


class SeedVR2Settings(_StrictModel):
    enabled: bool
    model: str
    resolution: int = Field(gt=0)
    max_resolution: int = Field(gt=0)
    color_correction: str
    seed: int


class BlendSettings(_StrictModel):
    enabled: bool
    upscale_model: str
    refiner_model: str | None
    factor: float = Field(ge=0, le=1)
    mode: str


class GenerationEnhancement(_StrictModel):
    preset: str = Field(
        description="Versioned preset ID from generation options.",
    )
    revision: int | None = Field(default=None, ge=1)
    tiled_redraw: TiledRedrawSettings | None = None
    color_match: ColorMatchSettings | None = None
    seedvr2: SeedVR2Settings | None = None
    blend: BlendSettings | None = None


class ComparisonLora(_StrictModel):
    id: str = Field(description="Comparison LoRA target ID from the catalog.")
    strength: float


class ComparisonConfiguration(_StrictModel):
    model: str
    loras: list[ComparisonLora] | None = Field(default=None, max_length=16)


class ComparisonRequest(_StrictModel):
    """REST-backed suite or sweep request; the API enforces conditional rules."""

    kind: Literal["suite", "sweep"]
    name: str | None = None
    protocol: Literal["quick", "standard", "deep"] | None = None
    template_id: str | None = None
    configurations: list[ComparisonConfiguration] | None = Field(
        default=None,
        min_length=1,
        max_length=8,
    )
    base_model: str | None = None
    base_loras: list[ComparisonLora] | None = Field(
        default=None,
        max_length=16,
    )
    target_model: str | None = None
    target_loras: list[ComparisonLora] | None = Field(
        default=None,
        max_length=16,
    )
    strict_attribution: bool | None = None
    sweep_lora: str | None = None
    sweep_mode: Literal["strength", "trigger-isolation"] | None = None
    strength_start: float | None = None
    strength_end: float | None = None
    strength_step: float | None = None
    trigger_strength: float | None = None
    trigger_word: str | None = None
    prompt: str | None = None
    scenario_ids: list[str] | None = None
    seed_batches: int | None = Field(default=None, ge=1, le=4)
    include_sensitive: bool = False
    sampling_profile: Literal["canonical", "robustness"] | None = None
    sampler: str | None = None
    scheduler: str | None = None
    width: int | None = Field(default=None, ge=64, le=4096)
    height: int | None = Field(default=None, ge=64, le=4096)
    steps: int | None = Field(default=None, ge=1, le=100)
    preview_fingerprint: str | None = None


def _call_api(operation: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        return operation()
    except Krea2ApiError as exc:
        raise ToolError(exc.tool_message()) from exc
    except Krea2ApiUnavailable as exc:
        raise ToolError(str(exc)) from exc


def _package_version() -> str:
    try:
        return version("krea2pipe")
    except PackageNotFoundError:
        return "0.1.0"


def build_mcp_server(client: Krea2ApiClient) -> MCPServer:
    """Build an MCP server whose handlers delegate to ``client``."""

    server = MCPServer(
        "krea2",
        title="Krea2 image service",
        version=_package_version(),
        instructions=(
            "Use generation options before selecting model or LoRA IDs. "
            "Generation and comparison creation enqueue durable work and return "
            "IDs; poll the matching get tool for completion. Sensitive comparison "
            "templates require include_sensitive=true. Asset URLs come from the "
            "configured public base URL."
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
        name="krea2_get_status",
        title="Get Krea2 service status",
        annotations=read_only,
    )
    def get_status() -> dict[str, Any]:
        """Get worker readiness, current stage, queues, uptime, and last error."""

        return _call_api(client.status)

    @server.tool(
        name="krea2_get_generation_options",
        title="Get Krea2 generation options",
        annotations=read_only,
    )
    def get_generation_options() -> dict[str, Any]:
        """Get active defaults, recipes, models, LoRAs, sizes, and enhancement capabilities."""

        return _call_api(client.defaults)

    @server.tool(
        name="krea2_create_generation",
        title="Create a Krea2 image generation",
        annotations=enqueue,
    )
    def create_generation(
        prompt: Annotated[
            str,
            Field(
                min_length=1,
                max_length=32_768,
                description="Positive generation prompt.",
            ),
        ],
        params: GenerationParams | None = None,
        enhancement: GenerationEnhancement | None = None,
        identity: GenerationIdentity | None = None,
        control: GenerationControl | None = None,
        output: GenerationOutput | None = None,
    ) -> dict[str, Any]:
        """Queue one durable image job; omitted settings use the active default recipe."""

        payload: dict[str, Any] = {"prompt": prompt}
        for key, value in (
            ("params", params),
            ("enhancement", enhancement),
            ("identity", identity),
            ("control", control),
            ("output", output),
        ):
            if value is not None:
                payload[key] = value.model_dump(exclude_none=True)
        return _call_api(lambda: client.create_generation(payload))

    @server.tool(
        name="krea2_list_jobs",
        title="List Krea2 generation jobs",
        annotations=read_only,
    )
    def list_jobs(
        limit: Annotated[int, Field(ge=1, le=200)] = 50,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        """List recent durable image jobs, counts, and the next pagination cursor."""

        return _call_api(lambda: client.list_jobs(limit=limit, cursor=cursor))

    @server.tool(
        name="krea2_get_job",
        title="Get a Krea2 generation job",
        annotations=read_only,
    )
    def get_job(job_id: str) -> dict[str, Any]:
        """Get one job's state, effective settings, output paths, or error."""

        return _call_api(lambda: client.get_job(job_id))

    @server.tool(
        name="krea2_cancel_job",
        title="Cancel a queued Krea2 generation job",
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=False,
            openWorldHint=False,
        ),
    )
    def cancel_job(job_id: str) -> dict[str, Any]:
        """Cancel a job that is still queued; running or terminal jobs are rejected."""

        return _call_api(lambda: client.cancel_job(job_id))

    @server.tool(
        name="krea2_list_images",
        title="List Krea2 images",
        annotations=read_only,
    )
    def list_images(
        limit: Annotated[int, Field(ge=1, le=200)] = 50,
        cursor: str | None = None,
        query: str | None = None,
        origin: Literal["job", "source"] | None = None,
        favorite: bool | None = None,
    ) -> dict[str, Any]:
        """List image metadata and public image/thumbnail URLs with optional filters."""

        return _call_api(
            lambda: client.list_images(
                limit=limit,
                cursor=cursor,
                query_text=query,
                origin=origin,
                favorite=favorite,
            )
        )

    @server.tool(
        name="krea2_get_image_generation_data",
        title="Get Krea2 image generation data",
        annotations=read_only,
    )
    def get_image_generation_data(image_id: str) -> dict[str, Any]:
        """Get the embedded reproducibility manifest for one catalog image."""

        return _call_api(lambda: client.image_generation_data(image_id))

    @server.tool(
        name="krea2_list_references",
        title="List Krea2 managed image references",
        annotations=read_only,
    )
    def list_references() -> dict[str, Any]:
        """List recent reference IDs prepared in Studio for identity or depth control."""

        return _call_api(client.list_identity_references)

    @server.tool(
        name="krea2_list_comparisons",
        title="List Krea2 comparison options and runs",
        annotations=read_only,
    )
    def list_comparisons(
        limit: Annotated[int, Field(ge=1, le=100)] = 20,
    ) -> dict[str, Any]:
        """Get the versioned template/target catalog and recent comparison runs."""

        return _call_api(lambda: client.list_comparisons(limit=limit))

    @server.tool(
        name="krea2_preview_comparison",
        title="Preview a Krea2 comparison",
        annotations=read_only,
    )
    def preview_comparison(request: ComparisonRequest) -> dict[str, Any]:
        """Resolve an exact comparison plan and budget without creating jobs."""

        payload = request.model_dump(exclude_none=True)
        return _call_api(lambda: client.preview_comparison(payload))

    @server.tool(
        name="krea2_create_comparison",
        title="Create a Krea2 comparison",
        annotations=enqueue,
    )
    def create_comparison(request: ComparisonRequest) -> dict[str, Any]:
        """Atomically queue a previously inspectable suite or LoRA sweep."""

        payload = request.model_dump(exclude_none=True)
        return _call_api(lambda: client.create_comparison(payload))

    @server.tool(
        name="krea2_get_comparison",
        title="Get a Krea2 comparison run",
        annotations=read_only,
    )
    def get_comparison(run_id: str) -> dict[str, Any]:
        """Get a comparison's reconciled progress, cases, jobs, and image records."""

        return _call_api(lambda: client.get_comparison(run_id))

    @server.custom_route("/health", methods=["GET"])
    async def health(_request: StarletteRequest) -> Response:
        return JSONResponse({"status": "ok"})

    return server


class McpHttpServer:
    """Run the MCP ASGI app alongside the existing threaded Krea2 API."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        api_base_url: str,
        public_base_url: str | None = None,
        failure_callback: Callable[[], None] | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.api_base_url = api_base_url
        self.public_base_url = public_base_url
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
        client = Krea2ApiClient(
            self.api_base_url,
            public_base_url=self.public_base_url,
        )
        self.mcp = build_mcp_server(client)
        app: ASGIApp = self.mcp.streamable_http_app(
            json_response=True,
            stateless_http=True,
            max_request_body_size=MAX_MCP_REQUEST_BYTES,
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
            name="krea2-mcp-http",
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
