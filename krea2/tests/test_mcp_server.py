"""First-party MCP protocol, delegation, and transport tests."""

from __future__ import annotations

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
    ) -> None:
        self.status = status
        self.payload = payload or {
            "mode": "source",
            "state": "ready",
            "ready": True,
        }
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path != "/v1/status":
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
            client.status()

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
        "krea2_get_status",
        "krea2_get_generation_options",
        "krea2_create_generation",
        "krea2_list_jobs",
        "krea2_get_job",
        "krea2_cancel_job",
        "krea2_list_images",
        "krea2_get_image_generation_data",
        "krea2_list_references",
        "krea2_list_comparisons",
        "krea2_preview_comparison",
        "krea2_create_comparison",
        "krea2_get_comparison",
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
async def test_mcp_returns_public_image_urls_and_lists_references(monkeypatch):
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
        if path == "/v1/identity-references":
            return {
                "references": [
                    {
                        "id": "a" * 32,
                        "url": f"/v1/identity/references/{'a' * 32}",
                    }
                ]
            }
        raise AssertionError(path)

    monkeypatch.setattr(client, "request_json", request_json)
    server = build_mcp_server(client)

    async with Client(server, raise_exceptions=True) as mcp:
        images = await mcp.call_tool("krea2_list_images")
        references = await mcp.call_tool("krea2_list_references")

    assert images.structured_content["images"][0]["public_urls"] == {
        "image": "https://studio.example.com/krea2/v1/images/image-1",
        "thumbnail": (
            "https://studio.example.com/krea2/v1/images/image-1/thumbnail"
        ),
    }
    assert references.structured_content == {
        "references": [
            {
                "id": "a" * 32,
                "url": f"/v1/identity/references/{'a' * 32}",
            }
        ]
    }


@pytest.mark.anyio
async def test_mcp_returns_rest_failures_as_tool_errors(monkeypatch):
    client = Krea2ApiClient("http://127.0.0.1:8787")

    def fail() -> dict:
        raise Krea2ApiError(503, "not_ready", "worker is starting")

    monkeypatch.setattr(client, "status", fail)
    server = build_mcp_server(client)

    async with Client(server, raise_exceptions=True) as mcp:
        result = await mcp.call_tool("krea2_get_status")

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
                result = await mcp.call_tool("krea2_get_status")

    assert result.is_error is False
    assert result.structured_content == {
        "mode": "source",
        "state": "ready",
        "ready": True,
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
