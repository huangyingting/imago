"""First-party MCP protocol, delegation, and transport tests."""

from __future__ import annotations

import base64
import json
import socket
import threading
from http.client import HTTPConnection
from contextlib import AbstractContextManager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from mcp import Client

from krea2pipe.mcp_server import (
    Krea2ApiClient,
    Krea2ApiError,
    Krea2ImageContent,
    McpHttpServer,
    base_dimensions,
    build_mcp_server,
    transport_security,
)


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _base_job(
    *,
    state: str = "queued",
    result: dict | None = None,
) -> dict:
    return {
        "job": {
            "id": "job-1",
            "state": state,
            "attempts": 0,
            "request": {
                "prompt": "test image",
                "params": {
                    "seed": "random",
                    "width": 1024,
                    "height": 1024,
                    "performance_mode": "standard",
                    "variation_mode": "stable",
                    "loras": [],
                    "anatomy_review": False,
                    "visual_relay_mode": "off",
                    "final_cleanup": False,
                    "tonal_balance": False,
                },
                "enhancement": {
                    "preset": "base-only",
                    "revision": 1,
                },
            },
            "effective": {
                "params": {
                    "performance_mode": "standard",
                    "variation_mode": "stable",
                },
            },
            "result": result,
        }
    }


class StubApi(AbstractContextManager["StubApi"]):
    def __init__(
        self,
        *,
        status: int = HTTPStatus.OK,
        payload: dict | None = None,
        path: str = "/v1/jobs/job-1",
        media: bytes | None = None,
        media_type: str = "image/webp",
    ) -> None:
        self.status = status
        self.payload = payload or _base_job()
        self.path = path
        self.media = media
        self.media_type = media_type
        self.requests: list[str] = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                owner.requests.append(self.path)
                if owner.media is not None and self.path.startswith(
                    "/v1/images/image-1"
                ):
                    self.send_response(owner.status)
                    self.send_header("Content-Type", owner.media_type)
                    self.send_header("Content-Length", str(len(owner.media)))
                    self.end_headers()
                    self.wfile.write(owner.media)
                    return
                if self.path != owner.path:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                raw = json.dumps(owner.payload).encode()
                self.send_response(owner.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, _format: str, *_args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever)

    @property
    def base_url(self) -> str:
        host, port = self.server.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> StubApi:
        self.thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def _unused_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def test_api_client_accepts_only_fixed_loopback_origins():
    with pytest.raises(ValueError, match="loopback"):
        Krea2ApiClient("https://api.example.com")
    with pytest.raises(ValueError, match="loopback"):
        Krea2ApiClient("http://localhost:8787")
    with pytest.raises(ValueError, match="explicit port"):
        Krea2ApiClient("http://127.0.0.1")

    client = Krea2ApiClient("http://127.0.0.1:8787")

    assert client.base_url == "http://127.0.0.1:8787"


@pytest.mark.parametrize(
    ("aspect_ratio", "scale_factor", "expected"),
    [
        ("1:1", 1, (1024, 1024)),
        ("16:9", 1, (1024, 576)),
        ("9:16", 2, (1152, 2048)),
        ("3:2", 2, (2048, 1368)),
        ("4:1", 1, (1024, 256)),
    ],
)
def test_base_dimensions_uses_ratio_and_bounded_scale(
    aspect_ratio,
    scale_factor,
    expected,
):
    assert base_dimensions(aspect_ratio, scale_factor) == expected


@pytest.mark.parametrize("aspect_ratio", ["wide", "1:0", "5:1", "1.5:1"])
def test_base_dimensions_rejects_invalid_ratios(aspect_ratio):
    with pytest.raises(ValueError, match="aspect_ratio"):
        base_dimensions(aspect_ratio)


def test_base_dimensions_rejects_scale_above_two():
    with pytest.raises(ValueError, match="scale_factor"):
        base_dimensions("1:1", 3)


def test_api_client_preserves_structured_rest_errors():
    with StubApi(
        status=HTTPStatus.BAD_REQUEST,
        payload={
            "error": {
                "code": "invalid_job",
                "message": "width must be divisible by 8",
            }
        },
    ) as api:
        client = Krea2ApiClient(api.base_url)
        with pytest.raises(Krea2ApiError) as raised:
            client.get_job("job-1")

    assert raised.value.status == 400
    assert raised.value.code == "invalid_job"
    assert str(raised.value) == "width must be divisible by 8"


@pytest.mark.anyio
async def test_mcp_lists_tools_and_delegates_generation(monkeypatch):
    client = Krea2ApiClient("http://127.0.0.1:8787")
    submitted: list[dict] = []

    def create_generation(payload: dict) -> dict:
        submitted.append(payload)
        return {
            "job": {
                "id": "job-1",
                "state": "queued",
                "attempts": 0,
                "request": payload,
                "effective": {
                    "params": {
                        "performance_mode": "standard",
                        "variation_mode": "stable",
                    },
                },
            }
        }

    monkeypatch.setattr(client, "create_generation", create_generation)
    server = build_mcp_server(client)

    async with Client(server, raise_exceptions=True) as mcp:
        tools = await mcp.list_tools()
        result = await mcp.call_tool(
            "krea2_generate",
            {
                "prompt": "A red kite above a winter beach",
                "aspect_ratio": "16:9",
                "scale_factor": 2,
            },
        )

    assert {tool.name for tool in tools.tools} == {
        "krea2_generate",
        "krea2_get_generation",
        "krea2_get_generation_image",
    }
    schemas = {tool.name: tool.input_schema for tool in tools.tools}
    assert set(schemas["krea2_generate"]["properties"]) == {
        "prompt",
        "aspect_ratio",
        "scale_factor",
        "seed",
    }
    assert set(schemas["krea2_get_generation"]["properties"]) == {"job_id"}
    assert set(schemas["krea2_get_generation_image"]["properties"]) == {
        "job_id",
        "variant",
        "max_side",
    }
    assert result.is_error is False
    assert result.structured_content == {
        "job_id": "job-1",
        "state": "queued",
        "image_ready": False,
        "image_count": 0,
        "resolution": {"width": 2048, "height": 1152},
        "attempts": 0,
    }
    assert submitted == [
        {
            "prompt": "A red kite above a winter beach",
            "params": {
                "seed": "random",
                "width": 2048,
                "height": 1152,
                "performance_mode": "standard",
                "variation_mode": "stable",
                "loras": [],
                "anatomy_review": False,
                "visual_relay_mode": "off",
                "final_cleanup": False,
                "tonal_balance": False,
            },
            "enhancement": {
                "preset": "base-only",
                "revision": 1,
            },
        }
    ]


def test_api_client_fetches_preview_and_full_image_bytes():
    data = b"inline-image-data"
    with StubApi(media=data, media_type="image/webp") as api:
        client = Krea2ApiClient(api.base_url)
        preview = client.image_content(
            "image-1",
            variant="preview",
            max_side=640,
        )
        full = client.image_content(
            "image-1",
            variant="full",
            max_side=1024,
        )

    assert preview == Krea2ImageContent(data, "image/webp")
    assert full == Krea2ImageContent(data, "image/webp")
    assert api.requests == [
        "/v1/images/image-1/thumbnail?max_side=640",
        "/v1/images/image-1",
    ]


@pytest.mark.anyio
async def test_mcp_returns_inline_preview_and_full_image_content(monkeypatch):
    client = Krea2ApiClient("http://127.0.0.1:8787")
    calls: list[tuple[str, str, int]] = []
    job = _base_job(
        state="succeeded",
        result={"paths": ["/data/krea2/media/jobs/image.png"]},
    )

    def image_content(image_id, *, variant, max_side):
        calls.append((image_id, variant, max_side))
        return Krea2ImageContent(b"image-bytes", "image/png")

    monkeypatch.setattr(client, "get_job", lambda _job_id: job)
    monkeypatch.setattr(
        client,
        "resolve_image_path",
        lambda _path: {"image": {"id": "image-1"}},
    )
    monkeypatch.setattr(client, "image_content", image_content)
    server = build_mcp_server(client)

    async with Client(server, raise_exceptions=True) as mcp:
        preview = await mcp.call_tool(
            "krea2_get_generation_image",
            {"job_id": "job-1", "max_side": 640},
        )
        full = await mcp.call_tool(
            "krea2_get_generation_image",
            {"job_id": "job-1", "variant": "full"},
        )

    assert preview.is_error is False
    assert preview.content[0].type == "image"
    assert base64.b64decode(preview.content[0].data) == b"image-bytes"
    assert preview.content[0].mime_type == "image/png"
    assert preview.structured_content == {
        "image": {
            "job_id": "job-1",
            "variant": "preview",
            "mime_type": "image/png",
            "bytes": 11,
            "max_side": 640,
        }
    }
    assert full.structured_content == {
        "image": {
            "job_id": "job-1",
            "variant": "full",
            "mime_type": "image/png",
            "bytes": 11,
        }
    }
    assert calls == [
        ("image-1", "preview", 640),
        ("image-1", "full", 1024),
    ]


@pytest.mark.anyio
async def test_mcp_returns_rest_failures_as_tool_errors(monkeypatch):
    client = Krea2ApiClient("http://127.0.0.1:8787")

    def fail() -> dict:
        raise Krea2ApiError(503, "not_ready", "worker is starting")

    monkeypatch.setattr(client, "get_job", lambda _job_id: fail())
    server = build_mcp_server(client)

    async with Client(server, raise_exceptions=True) as mcp:
        result = await mcp.call_tool(
            "krea2_get_generation",
            {"job_id": "job-1"},
        )

    assert result.is_error is True
    assert result.structured_content is None
    assert "HTTP 503 (not_ready): worker is starting" in result.content[0].text


@pytest.mark.anyio
async def test_mcp_rejects_jobs_outside_restricted_base_profile(monkeypatch):
    client = Krea2ApiClient("http://127.0.0.1:8787")
    job = _base_job()
    job["job"]["request"]["params"]["model"] = "other.safetensors"
    monkeypatch.setattr(client, "get_job", lambda _job_id: job)
    server = build_mcp_server(client)

    async with Client(server, raise_exceptions=True) as mcp:
        result = await mcp.call_tool(
            "krea2_get_generation",
            {"job_id": "job-1"},
        )

    assert result.is_error is True
    assert "restricted MCP base profile" in result.content[0].text


@pytest.mark.anyio
async def test_mcp_rejects_nonstandard_effective_semantic_modes(monkeypatch):
    client = Krea2ApiClient("http://127.0.0.1:8787")
    job = _base_job()
    job["job"]["effective"]["params"]["performance_mode"] = "fast"
    monkeypatch.setattr(client, "get_job", lambda _job_id: job)
    server = build_mcp_server(client)

    async with Client(server, raise_exceptions=True) as mcp:
        result = await mcp.call_tool(
            "krea2_get_generation",
            {"job_id": "job-1"},
        )

    assert result.is_error is True
    assert "restricted MCP base profile" in result.content[0].text


@pytest.mark.anyio
async def test_streamable_http_mcp_calls_local_api():
    with StubApi() as api:
        with McpHttpServer(
            "127.0.0.1",
            _unused_port(),
            api_base_url=api.base_url,
        ) as service:
            async with Client(service.url) as mcp:
                result = await mcp.call_tool(
                    "krea2_get_generation",
                    {"job_id": "job-1"},
                )

    assert result.is_error is False
    assert result.structured_content == {
        "job_id": "job-1",
        "state": "queued",
        "image_ready": False,
        "image_count": 0,
        "resolution": {"width": 1024, "height": 1024},
        "attempts": 0,
    }


def test_mcp_alternate_loopback_rejects_foreign_host_and_origin():
    policy = transport_security("127.0.0.2", 8790)
    assert policy.enable_dns_rebinding_protection
    assert policy.allowed_hosts == ["127.0.0.2:8790"]
    assert policy.allowed_origins == ["http://127.0.0.2:8790"]
    assert "[0:0:0:0:0:0:0:1]:8790" in transport_security("0:0:0:0:0:0:0:1", 8790).allowed_hosts
    with StubApi() as api, McpHttpServer("127.0.0.2", _unused_port(), api_base_url=api.base_url) as service:
        port = int(service.url.rsplit(":", 1)[1].split("/")[0])
        body = json.dumps({"jsonrpc":"2.0","id":1,"method":"tools/list"})
        for host, origin, expected in ((f"127.0.0.2:{port}", None, 200), (f"attacker.example:{port}", None, 421), (f"127.0.0.2:{port}", "http://attacker.example", 403)):
            connection = HTTPConnection("127.0.0.2", port, timeout=5)
            headers = {"Host":host, "Content-Type":"application/json", "Accept":"application/json, text/event-stream"}
            if origin: headers["Origin"] = origin
            connection.request("POST", "/mcp", body, headers)
            response = connection.getresponse()
            assert response.status == expected
            response.read()
            connection.close()


def test_streamable_http_startup_failure_is_fatal():
    callback = threading.Event()
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        port = int(occupied.getsockname()[1])
        with pytest.raises(RuntimeError, match="failed to start"):
            with McpHttpServer(
                "127.0.0.1",
                port,
                api_base_url="http://127.0.0.1:8787",
                failure_callback=callback.set,
            ):
                pass

    assert not callback.is_set()
