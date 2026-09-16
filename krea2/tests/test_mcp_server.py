"""First-party MCP protocol, delegation, and transport tests."""

from __future__ import annotations

import base64
import json
import socket
import threading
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
    build_mcp_server,
)


@pytest.fixture
def anyio_backend():
    return "asyncio"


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
        self.payload = payload or {"job": {"id": "job-1", "state": "queued"}}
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

    client = Krea2ApiClient(
        "http://127.0.0.1:8787",
        public_base_url="https://studio.example.com/krea2",
    )

    assert client.base_url == "http://127.0.0.1:8787"
    assert client.asset_url("/v1/images/abc") == (
        "https://studio.example.com/krea2/v1/images/abc"
    )


@pytest.mark.parametrize(
    "value",
    [
        "https://studio.example.com:invalid",
        "https://studio.example.com/contains space",
    ],
)
def test_api_client_rejects_invalid_public_base_urls(value):
    with pytest.raises(ValueError, match="mcp-public-base-url"):
        Krea2ApiClient(
            "http://127.0.0.1:8787",
            public_base_url=value,
        )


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
        return {"job": {"id": "job-1", "state": "queued"}}

    monkeypatch.setattr(client, "create_generation", create_generation)
    server = build_mcp_server(client)

    async with Client(server, raise_exceptions=True) as mcp:
        tools = await mcp.list_tools()
        result = await mcp.call_tool(
            "krea2_create_generation",
            {
                "prompt": "A red kite above a winter beach",
                "params": {
                    "width": 1536,
                    "height": 1024,
                    "loras": [
                        {
                            "name": "film.safetensors",
                            "strength": 0.7,
                        }
                    ],
                },
                "enhancement": {
                    "preset": "base-only",
                    "revision": 1,
                },
                "identity": {
                    "subject": "a" * 32,
                    "scene": "b" * 32,
                },
                "control": {
                    "image": "c" * 32,
                    "type": "depth",
                    "mode": "fidelity",
                    "strength": 0.6,
                },
                "output": {"subdir": "mcp-demo", "format": "webp"},
            },
        )

    assert {tool.name for tool in tools.tools} == {
        "krea2_create_generation",
        "krea2_get_job",
        "krea2_list_images",
        "krea2_get_image",
    }
    assert result.is_error is False
    assert result.structured_content == {
        "job": {"id": "job-1", "state": "queued"}
    }
    assert submitted == [
        {
            "prompt": "A red kite above a winter beach",
            "params": {
                "width": 1536,
                "height": 1024,
                "loras": [
                    {
                        "name": "film.safetensors",
                        "strength": 0.7,
                    }
                ],
            },
            "enhancement": {
                "preset": "base-only",
                "revision": 1,
            },
            "identity": {
                "subject": "a" * 32,
                "scene": "b" * 32,
            },
            "control": {
                "image": "c" * 32,
                "type": "depth",
                "mode": "fidelity",
                "strength": 0.6,
            },
            "output": {"subdir": "mcp-demo", "format": "webp"},
        }
    ]


@pytest.mark.anyio
async def test_mcp_returns_public_image_urls(monkeypatch):
    client = Krea2ApiClient(
        "http://127.0.0.1:8787",
        public_base_url="https://studio.example.com/krea2",
    )

    def request_json(_method, path, **_kwargs):
        if path == "/v1/images":
            return {
                "images": [
                    {
                        "id": "image-1",
                        "urls": {
                            "image": "/v1/images/image-1",
                            "thumbnail": (
                                "/v1/images/image-1/thumbnail"
                            ),
                        },
                    }
                ]
            }
        raise AssertionError(path)

    monkeypatch.setattr(client, "request_json", request_json)
    server = build_mcp_server(client)

    async with Client(server, raise_exceptions=True) as mcp:
        images = await mcp.call_tool("krea2_list_images")

    assert images.structured_content["images"][0]["public_urls"] == {
        "image": "https://studio.example.com/krea2/v1/images/image-1",
        "thumbnail": (
            "https://studio.example.com/krea2/v1/images/image-1/thumbnail"
        ),
    }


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

    def image_content(image_id, *, variant, max_side):
        calls.append((image_id, variant, max_side))
        return Krea2ImageContent(b"image-bytes", "image/png")

    monkeypatch.setattr(client, "image_content", image_content)
    server = build_mcp_server(client)

    async with Client(server, raise_exceptions=True) as mcp:
        preview = await mcp.call_tool(
            "krea2_get_image",
            {"image_id": "image-1", "max_side": 640},
        )
        full = await mcp.call_tool(
            "krea2_get_image",
            {"image_id": "image-1", "variant": "full"},
        )

    assert preview.is_error is False
    assert preview.content[0].type == "image"
    assert base64.b64decode(preview.content[0].data) == b"image-bytes"
    assert preview.content[0].mime_type == "image/png"
    assert preview.structured_content == {
        "image": {
            "id": "image-1",
            "variant": "preview",
            "mime_type": "image/png",
            "bytes": 11,
            "max_side": 640,
        }
    }
    assert full.structured_content == {
        "image": {
            "id": "image-1",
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
            "krea2_get_job",
            {"job_id": "job-1"},
        )

    assert result.is_error is True
    assert result.structured_content is None
    assert "HTTP 503 (not_ready): worker is starting" in result.content[0].text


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
                    "krea2_get_job",
                    {"job_id": "job-1"},
                )

    assert result.is_error is False
    assert result.structured_content == {
        "job": {"id": "job-1", "state": "queued"}
    }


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
