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

from imago.mcp_server import (
    ImagoApiClient,
    ImagoApiError,
    ImagoApiUnavailable,
    ImagoImageContent,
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
                    "workflow": "standard",
                    "loras": [],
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
                    "workflow": "standard",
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
        ImagoApiClient("https://api.example.com")
    with pytest.raises(ValueError, match="loopback"):
        ImagoApiClient("http://localhost:8787")
    with pytest.raises(ValueError, match="explicit port"):
        ImagoApiClient("http://127.0.0.1")

    client = ImagoApiClient("http://127.0.0.1:8787")

    assert client.base_url == "http://127.0.0.1:8787"


@pytest.mark.parametrize(
    ("aspect_ratio", "scale_factor", "multiple", "expected"),
    [
        ("1:1", 1, 8, (1024, 1024)),
        ("16:9", 1, 8, (1024, 576)),
        ("9:16", 2, 8, (1152, 2048)),
        ("3:2", 2, 8, (2048, 1368)),
        ("3:2", 2, 32, (2048, 1376)),
        ("4:1", 1, 8, (1024, 256)),
    ],
)
def test_base_dimensions_uses_ratio_bounded_scale_and_model_multiple(
    aspect_ratio,
    scale_factor,
    multiple,
    expected,
):
    assert base_dimensions(aspect_ratio, scale_factor, multiple=multiple) == expected


@pytest.mark.parametrize("aspect_ratio", ["wide", "1:0", "5:1", "1.5:1"])
def test_base_dimensions_rejects_invalid_ratios(aspect_ratio):
    with pytest.raises(ValueError, match="aspect_ratio"):
        base_dimensions(aspect_ratio, multiple=8)


def test_base_dimensions_rejects_scale_above_two():
    with pytest.raises(ValueError, match="scale_factor"):
        base_dimensions("1:1", 3, multiple=8)


def test_api_client_reads_the_default_models_canvas_multiple():
    defaults = {
        "params": {"model": "qwen_image/model.safetensors"},
        "options": {
            "backend_families": {"qwen_image": {"resolution": {"multiple": 32}}},
            "model_backends": {"qwen_image/model.safetensors": {"backend_id": "qwen_image"}},
        },
    }
    with StubApi(payload=defaults, path="/v1/defaults") as api:
        assert ImagoApiClient(api.base_url).canvas_multiple() == 32
    with StubApi(payload={"params": {}}, path="/v1/defaults") as api:
        with pytest.raises(ImagoApiUnavailable, match="malformed generation defaults"):
            ImagoApiClient(api.base_url).canvas_multiple()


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
        client = ImagoApiClient(api.base_url)
        with pytest.raises(ImagoApiError) as raised:
            client.get_job("job-1")

    assert raised.value.status == 400
    assert raised.value.code == "invalid_job"
    assert str(raised.value) == "width must be divisible by 8"


@pytest.mark.anyio
async def test_mcp_lists_tools_and_delegates_generation(monkeypatch):
    client = ImagoApiClient("http://127.0.0.1:8787")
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
                        "workflow": "standard",
                    },
                },
            }
        }

    monkeypatch.setattr(client, "create_generation", create_generation)
    monkeypatch.setattr(client, "canvas_multiple", lambda: 32)
    server = build_mcp_server(client)

    async with Client(server, raise_exceptions=True) as mcp:
        tools = await mcp.list_tools()
        result = await mcp.call_tool(
            "imago_generate",
            {
                "prompt": "A red kite above a winter beach",
                "aspect_ratio": "16:9",
                "scale_factor": 2,
            },
        )

    assert {tool.name for tool in tools.tools} == {
        "imago_generate",
        "imago_get_generation",
        "imago_get_generation_image",
        "imago_get_image",
        "imago_list_workflow_templates",
        "imago_upload_reference",
        "imago_run_workflow_template",
        "imago_get_workflow_run",
        "imago_create_edit_session",
        "imago_get_edit_session",
        "imago_submit_edit_turn",
        "imago_retry_edit_turn",
        "imago_promote_edit_turn",
    }
    schemas = {tool.name: tool.input_schema for tool in tools.tools}
    assert set(schemas["imago_generate"]["properties"]) == {
        "prompt",
        "aspect_ratio",
        "scale_factor",
        "seed",
    }
    assert set(schemas["imago_get_generation"]["properties"]) == {"job_id"}
    assert set(schemas["imago_get_generation_image"]["properties"]) == {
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
                "workflow": "standard",
                "loras": [],
                "visual_relay_mode": "off",
                "final_cleanup": False,
                "tonal_balance": False,
            },
            "enhancement": {"preset": "base-only"},
        }
    ]


def test_api_client_fetches_preview_and_full_image_bytes():
    data = b"inline-image-data"
    with StubApi(media=data, media_type="image/webp") as api:
        client = ImagoApiClient(api.base_url)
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

    assert preview == ImagoImageContent(data, "image/webp")
    assert full == ImagoImageContent(data, "image/webp")
    assert api.requests == [
        "/v1/images/image-1/thumbnail?max_side=640",
        "/v1/images/image-1",
    ]


@pytest.mark.anyio
async def test_mcp_returns_inline_preview_and_full_image_content(monkeypatch):
    client = ImagoApiClient("http://127.0.0.1:8787")
    calls: list[tuple[str, str, int]] = []
    job = _base_job(
        state="succeeded",
        result={"paths": ["/data/imago/media/jobs/image.png"]},
    )

    def image_content(image_id, *, variant, max_side):
        calls.append((image_id, variant, max_side))
        return ImagoImageContent(b"image-bytes", "image/png")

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
            "imago_get_generation_image",
            {"job_id": "job-1", "max_side": 640},
        )
        full = await mcp.call_tool(
            "imago_get_generation_image",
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
    client = ImagoApiClient("http://127.0.0.1:8787")

    def fail() -> dict:
        raise ImagoApiError(503, "not_ready", "worker is starting")

    monkeypatch.setattr(client, "get_job", lambda _job_id: fail())
    server = build_mcp_server(client)

    async with Client(server, raise_exceptions=True) as mcp:
        result = await mcp.call_tool(
            "imago_get_generation",
            {"job_id": "job-1"},
        )

    assert result.is_error is True
    assert result.structured_content is None
    assert "HTTP 503 (not_ready): worker is starting" in result.content[0].text


@pytest.mark.anyio
async def test_mcp_rejects_jobs_outside_restricted_base_profile(monkeypatch):
    client = ImagoApiClient("http://127.0.0.1:8787")
    job = _base_job()
    job["job"]["request"]["params"]["model"] = "other.safetensors"
    monkeypatch.setattr(client, "get_job", lambda _job_id: job)
    server = build_mcp_server(client)

    async with Client(server, raise_exceptions=True) as mcp:
        result = await mcp.call_tool(
            "imago_get_generation",
            {"job_id": "job-1"},
        )

    assert result.is_error is True
    assert "restricted MCP base profile" in result.content[0].text


@pytest.mark.anyio
async def test_mcp_rejects_jobs_without_the_workflow_it_sends(monkeypatch):
    client = ImagoApiClient("http://127.0.0.1:8787")
    job = _base_job()
    del job["job"]["request"]["params"]["workflow"]
    monkeypatch.setattr(client, "get_job", lambda _job_id: job)
    server = build_mcp_server(client)

    async with Client(server, raise_exceptions=True) as mcp:
        result = await mcp.call_tool(
            "imago_get_generation",
            {"job_id": "job-1"},
        )

    assert result.is_error is True
    assert "restricted MCP base profile" in result.content[0].text


@pytest.mark.anyio
async def test_mcp_rejects_nonstandard_effective_semantic_modes(monkeypatch):
    client = ImagoApiClient("http://127.0.0.1:8787")
    job = _base_job()
    job["job"]["effective"]["params"]["workflow"] = "fast"
    monkeypatch.setattr(client, "get_job", lambda _job_id: job)
    server = build_mcp_server(client)

    async with Client(server, raise_exceptions=True) as mcp:
        result = await mcp.call_tool(
            "imago_get_generation",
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
                    "imago_get_generation",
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


@pytest.mark.anyio
async def test_mcp_workflow_templates_and_runs_delegation(monkeypatch):
    client = ImagoApiClient("http://127.0.0.1:8787")
    captured: list[tuple[str, object]] = []

    monkeypatch.setattr(
        client,
        "list_workflow_templates",
        lambda *, locale=None: {
            "categories": [{"id": "portrait-set", "label": "Portrait sets"}],
            "templates": [
                {
                    "id": "wedding-portrait-set",
                    "name": "Wedding Portrait Set",
                    "description": "6-shot wedding suite",
                    "category": "portrait-set",
                    "builtin": True,
                    "available": True,
                    "execution_mode": "fanout",
                    "required_reference_mode": "instruction",
                    "slots": [{"key": "subject", "label": "Subject", "required": True}],
                    "variables": [],
                    "shots": [{"id": "s1"}, {"id": "s2"}],
                    "eligible_models": ["m1"],
                    "recommended_model": "m1",
                },
                {
                    "id": "batch-remove-background",
                    "name": "Cutout",
                    "description": "Remove background",
                    "category": "cutout",
                    "builtin": True,
                    "available": True,
                    "execution_mode": "per_image",
                    "required_reference_mode": "remove_background",
                    "slots": [],
                    "variables": [],
                    "shots": [],
                    "eligible_models": ["m1"],
                    "recommended_model": "m1",
                },
            ],
        },
    )

    def import_ref(image_id: str, *, kind: str) -> dict:
        captured.append(("import_ref", (image_id, kind)))
        return {"references": [{"id": "ref-abc", "width": 1024, "height": 1024}]}

    def upload_bytes(raw: bytes, *, mime_type: str, kind: str) -> dict:
        captured.append(("upload_bytes", (raw, mime_type, kind)))
        return {"reference": {"id": "ref-mask", "width": 512, "height": 512}}

    def create_run(payload: dict) -> dict:
        captured.append(("create_run", payload))
        return {
            "run": {
                "id": "run-1",
                "template_id": payload["template_id"],
                "template_name": "Wedding Portrait Set",
                "state": "queued",
                "model": "m1",
                "counts": {"queued": 2, "succeeded": 0},
                "items": [
                    {"index": 0, "label": "Shot 1", "job_id": "j1", "state": "queued", "image_ids": []},
                ],
            }
        }

    def get_run(run_id: str) -> dict:
        captured.append(("get_run", run_id))
        return {
            "run": {
                "id": run_id,
                "template_id": "wedding-portrait-set",
                "state": "succeeded",
                "counts": {"queued": 0, "succeeded": 1},
                "items": [
                    {"index": 0, "label": "Shot 1", "job_id": "j1", "state": "succeeded", "image_ids": ["img-99"]},
                ],
            }
        }

    monkeypatch.setattr(client, "import_reference_from_image", import_ref)
    monkeypatch.setattr(client, "upload_reference_bytes", upload_bytes)
    monkeypatch.setattr(client, "create_workflow_run", create_run)
    monkeypatch.setattr(client, "get_workflow_run", get_run)
    monkeypatch.setattr(
        client,
        "image_content",
        lambda image_id, *, variant, max_side: ImagoImageContent(b"webp-data", "image/webp"),
    )

    server = build_mcp_server(client)
    async with Client(server, raise_exceptions=True) as mcp:
        listed = await mcp.call_tool(
            "imago_list_workflow_templates",
            {"category": "portrait-set"},
        )
        ref1 = await mcp.call_tool(
            "imago_upload_reference",
            {"kind": "source", "image_id": "img-src"},
        )
        ref2 = await mcp.call_tool(
            "imago_upload_reference",
            {
                "kind": "mask",
                "image_base64": base64.b64encode(b"fake-png").decode("ascii"),
                "mime_type": "image/png",
            },
        )
        bad_ref = await mcp.call_tool(
            "imago_upload_reference",
            {"kind": "source"},
        )
        run = await mcp.call_tool(
            "imago_run_workflow_template",
            {
                "template_id": "wedding-portrait-set",
                "slots": {"subject": ["ref-abc"]},
                "variables": {"style": "editorial"},
                "seed": 42,
                "draft": True,
            },
        )
        polled = await mcp.call_tool("imago_get_workflow_run", {"run_id": "run-1"})
        img = await mcp.call_tool("imago_get_image", {"image_id": "img-99", "max_side": 512})

    assert listed.is_error is False
    assert [t["id"] for t in listed.structured_content["templates"]] == ["wedding-portrait-set"]
    assert listed.structured_content["templates"][0]["shot_count"] == 2
    assert ref1.structured_content == {"reference": {"id": "ref-abc", "width": 1024, "height": 1024}}
    assert ref2.structured_content == {"reference": {"id": "ref-mask", "width": 512, "height": 512}}
    assert bad_ref.is_error is True
    assert "exactly one" in bad_ref.content[0].text
    assert run.structured_content["run_id"] == "run-1"
    assert polled.structured_content["items"][0]["image_ids"] == ["img-99"]
    assert img.is_error is False
    assert img.content[0].type == "image"
    assert img.structured_content == {
        "image": {
            "image_id": "img-99",
            "variant": "preview",
            "mime_type": "image/webp",
            "bytes": 9,
            "max_side": 512,
        }
    }
    assert captured[0] == ("import_ref", ("img-src", "source"))
    assert captured[1] == ("upload_bytes", (b"fake-png", "image/png", "mask"))
    assert captured[2][0] == "create_run"
    assert captured[2][1]["settings"] == {"seed": 42, "draft": True}


@pytest.mark.anyio
async def test_mcp_chat_edit_session_turns_mask_retry_and_promote(monkeypatch):
    client = ImagoApiClient("http://127.0.0.1:8787")
    calls: list[tuple[str, object]] = []

    def _session_payload(turn_state: str = "queued", *, mask_id: str | None = None) -> dict:
        turn = {
            "id": "turn-1",
            "job_id": "job-e1",
            "state": turn_state,
            "instruction": "Replace the jacket with denim",
            "parent_turn_id": None,
            "mask_reference_id": mask_id,
            "model": "m1",
            "mode": "instruction",
            "draft": True,
            "result_image_id": "img-e1" if turn_state == "succeeded" else None,
            "result_width": 1024 if turn_state == "succeeded" else None,
            "result_height": 1024 if turn_state == "succeeded" else None,
        }
        return {
            "session": {
                "id": "sess-1",
                "title": "Jacket Edit",
                "model": "m1",
                "mode": "instruction",
                "reference_resolution": 1536,
                "source_reference_id": "ref-src",
                "source_width": 1024,
                "source_height": 1024,
                "turns": [turn],
            },
            "turn": turn,
        }

    def create_sess(payload: dict) -> dict:
        calls.append(("create", payload))
        return {"session": {**_session_payload()["session"], "turns": []}}

    def get_sess(session_id: str) -> dict:
        calls.append(("get", session_id))
        return {"session": _session_payload("succeeded", mask_id="ref-mask")["session"]}

    def submit_turn(session_id: str, payload: dict) -> dict:
        calls.append(("turn", (session_id, payload)))
        return _session_payload("queued", mask_id=payload.get("mask_reference_id"))

    def retry_turn(session_id: str, turn_id: str, payload: dict) -> dict:
        calls.append(("retry", (session_id, turn_id, payload)))
        return _session_payload("queued", mask_id="ref-mask")

    def promote_turn(session_id: str, turn_id: str, payload: dict) -> dict:
        calls.append(("promote", (session_id, turn_id, payload)))
        return {
            "session": _session_payload("succeeded", mask_id="ref-mask")["session"],
            "job": {"id": "job-4k", "state": "queued"},
        }

    monkeypatch.setattr(client, "create_edit_session", create_sess)
    monkeypatch.setattr(client, "get_edit_session", get_sess)
    monkeypatch.setattr(client, "submit_edit_turn", submit_turn)
    monkeypatch.setattr(client, "retry_edit_turn", retry_turn)
    monkeypatch.setattr(client, "promote_edit_turn", promote_turn)

    server = build_mcp_server(client)
    async with Client(server, raise_exceptions=True) as mcp:
        created = await mcp.call_tool(
            "imago_create_edit_session",
            {"source_image_id": "img-orig", "title": "Jacket Edit", "reference_resolution": 1536},
        )
        bad = await mcp.call_tool("imago_create_edit_session", {})
        turned = await mcp.call_tool(
            "imago_submit_edit_turn",
            {
                "session_id": "sess-1",
                "instruction": "Replace the jacket with denim",
                "mask_reference_id": "ref-mask",
                "seed": 77,
            },
        )
        polled = await mcp.call_tool("imago_get_edit_session", {"session_id": "sess-1"})
        retried = await mcp.call_tool(
            "imago_retry_edit_turn",
            {"session_id": "sess-1", "turn_id": "turn-1", "seed": 88},
        )
        promoted = await mcp.call_tool(
            "imago_promote_edit_turn",
            {"session_id": "sess-1", "turn_id": "turn-1", "enhancement_preset": "balanced"},
        )

    assert created.is_error is False
    assert created.structured_content["session_id"] == "sess-1"
    assert bad.is_error is True
    assert turned.structured_content["turn"]["mask_reference_id"] == "ref-mask"
    assert polled.structured_content["turns"][0]["result_image_id"] == "img-e1"
    assert retried.is_error is False
    assert promoted.structured_content["promote_job_id"] == "job-4k"
    assert calls[0] == ("create", {"source_image_id": "img-orig", "title": "Jacket Edit", "reference_resolution": 1536})
    assert calls[1] == (
        "turn",
        (
            "sess-1",
            {
                "instruction": "Replace the jacket with denim",
                "draft": True,
                "mask_reference_id": "ref-mask",
                "seed": 77,
            },
        ),
    )
    assert calls[4] == ("promote", ("sess-1", "turn-1", {"enhancement": {"preset": "balanced"}}))
