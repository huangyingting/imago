"""ASGI routes: health, runtime status, configuration, capabilities, source controls, and async SSE."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from http import HTTPStatus
from typing import Any

from starlette.responses import Response, StreamingResponse

from ... import performance
from ...backends.registry import descriptor_for
from ...bundles import backend_for_model, declared_bundles, resolve_bundle
from ...components import COMPONENTS
from ...composer_options import expand_model_backends
from ...events import Event, encode as encode_event
from ...image_catalog import InvalidImageRequest
from ...residency import RESIDENCY
from ...stages import FINISH_SPECS, PRODUCT_SPECS, RENDER_SPECS
from ..runtime import (
    ApiContext,
    ApiRoute,
    error_response,
    json_response,
    parse_query,
)
from ..schemas import (
    CapabilitiesResponse,
    GenerationDefaultsWireResponse,
    HealthResponse,
    LorasCatalogResponse,
    MemoryResponse,
    ModelsCatalogResponse,
    PerformanceResponse,
    RuntimeStatusResponse,
    SourcePauseResponse,
)

logger = logging.getLogger("imago.http_api")

EVENT_HEARTBEAT_SECONDS = 15.0
EVENT_RETRY_MS = 3_000


def get_health(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        raise InvalidImageRequest("health does not accept query parameters")
    snapshot = ctx.plane.status.snapshot()
    status = HTTPStatus.OK if snapshot["ready"] else HTTPStatus.SERVICE_UNAVAILABLE
    return json_response(
        ctx,
        status,
        {
            "status": "ok" if snapshot["ready"] else snapshot["state"],
            "ready": snapshot["ready"],
            **(
                {"readiness_error": snapshot["readiness_error"]}
                if snapshot["readiness_error"] is not None
                else {}
            ),
        },
    )


def get_status(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        raise InvalidImageRequest("status does not accept query parameters")
    snapshot = ctx.plane.status.snapshot()
    snapshot["storage"] = ctx.storage_service.snapshot(force=True)
    return json_response(ctx, HTTPStatus.OK, snapshot)


def get_performance(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        raise InvalidImageRequest("performance does not accept query parameters")
    return json_response(ctx, HTTPStatus.OK, performance.PERFORMANCE.snapshot())


def get_memory(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        raise InvalidImageRequest("memory does not accept query parameters")
    return json_response(
        ctx,
        HTTPStatus.OK,
        {"residency": RESIDENCY.status(), "components": COMPONENTS.status()},
    )


def get_defaults(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        raise InvalidImageRequest("defaults does not accept query parameters")
    return json_response(
        ctx,
        HTTPStatus.OK,
        ctx.defaults_service.get_defaults(),
        revalidate=True,
    )


def get_loras(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        raise InvalidImageRequest("loras does not accept query parameters")
    return json_response(
        ctx,
        HTTPStatus.OK,
        ctx.defaults_service.loras(),
        revalidate=True,
    )


def get_models(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_request",
            "model catalog unavailable",
        )
    cfg = ctx.defaults_service.config_snapshot()
    installed = set(ctx.defaults_service.composer_options(cfg)["models"])
    bundles = {bundle.model: bundle for bundle in declared_bundles()}
    for model in installed - bundles.keys():
        backend = backend_for_model(cfg.model_root, model)
        bundles[model] = resolve_bundle(cfg, model, backend)
    models = []
    for model, bundle in sorted(bundles.items()):
        descriptor = descriptor_for(bundle.backend)
        models.append(
            {
                **bundle.as_json(cfg.model_root),
                "selectable": model in installed,
                "tasks": sorted(descriptor.tasks),
                "reference_modes": [mode.id for mode in descriptor.reference_modes],
            }
        )
    return json_response(
        ctx,
        HTTPStatus.OK,
        {"root": cfg.model_root, "models": models},
        revalidate=True,
    )


def get_capabilities(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_request",
            "capabilities unavailable",
        )
    options = ctx.defaults_service.composer_options()
    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "schema": 1,
            "models": expand_model_backends(options),
            "stages": {
                key: {
                    "id": spec.stage_id,
                    "revision": spec.revision,
                    "inputs": [
                        {"name": p.name, "kind": p.kind, "required": p.required}
                        for p in spec.inputs
                    ],
                    "outputs": [
                        {"name": p.name, "kind": p.kind} for p in spec.outputs
                    ],
                }
                for key, spec in {
                    **RENDER_SPECS,
                    **FINISH_SPECS,
                    **PRODUCT_SPECS,
                }.items()
            },
        },
        revalidate=True,
    )


async def get_events(ctx: ApiContext) -> Response:
    """Serve /v1/events as a zero-thread async Server-Sent Events stream."""
    query = parse_query(ctx.raw_query, {"last_event_id"})
    raw_cursor = ctx.request.headers.get("last-event-id") or query.get("last_event_id")
    cursor: int | None = None
    if raw_cursor:
        try:
            cursor = int(raw_cursor)
        except ValueError as exc:
            raise InvalidImageRequest("last_event_id must be an integer") from exc
        if cursor < 0:
            raise InvalidImageRequest("last_event_id must not be negative")

    subscription = ctx.plane.events.subscribe(cursor)
    status_snapshot = ctx.plane.status.snapshot()
    status_snapshot["storage"] = ctx.storage_service.snapshot()
    hello: dict[str, Any] = {
        "status": status_snapshot,
        "last_event_id": subscription.cursor,
        "heartbeat_seconds": EVENT_HEARTBEAT_SECONDS,
        "resumed": cursor is not None,
        "replay_complete": subscription.replay_complete,
    }
    if ctx.plane.submitted_jobs is not None:
        try:
            hello["counts"] = ctx.plane.submitted_jobs.counts()
        except Exception:  # pragma: no cover - advisory only
            logger.debug("job counts unavailable", exc_info=True)

    async def _stream() -> AsyncIterator[bytes]:
        try:
            yield f"retry: {EVENT_RETRY_MS}\n\n".encode()
            yield encode_event(Event(subscription.cursor, "hello", hello))
            while True:
                if await ctx.request.is_disconnected():
                    break
                batch = await subscription.drain_async(EVENT_HEARTBEAT_SECONDS)
                if batch is None:
                    break
                if not batch:
                    yield b": keep-alive\n\n"
                    continue
                yield b"".join(encode_event(item) for item in batch)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            logger.debug("event stream client disconnected")
        except OSError as exc:  # pragma: no cover - socket teardown
            logger.debug("event stream ended: %s", exc)
        finally:
            subscription.close()

    return StreamingResponse(
        _stream(),
        status_code=int(HTTPStatus.OK),
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-store, no-transform",
            "X-Content-Type-Options": "nosniff",
            "X-Accel-Buffering": "no",
            "Connection": "close",
        },
    )


def post_source_pause(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_request",
            "source controls do not accept query parameters",
            close_connection=True,
        )
    ctx.plane.status.pause_source(ctx.path.endswith("/pause"))
    return json_response(
        ctx, HTTPStatus.OK, {"source_paused": ctx.plane.status.source_paused}
    )


ROUTES: tuple[ApiRoute, ...] = (
    ApiRoute(
        method="GET",
        openapi_path="/health",
        matches=lambda path, _q, _p: path == "/health",
        handler=get_health,
        summary="Service readiness health check",
        tag="service",
        response_model=HealthResponse,
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/status",
        matches=lambda path, _q, _p: path == "/v1/status",
        handler=get_status,
        summary="Runtime worker status and storage capacity",
        tag="service",
        response_model=RuntimeStatusResponse,
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/performance",
        matches=lambda path, _q, _p: path == "/v1/performance",
        handler=get_performance,
        summary="Inference timing and stage performance snapshot",
        tag="service",
        response_model=PerformanceResponse,
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/memory",
        matches=lambda path, _q, _p: path == "/v1/memory",
        handler=get_memory,
        summary="GPU memory residency and loaded components snapshot",
        tag="service",
        response_model=MemoryResponse,
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/defaults",
        matches=lambda path, _q, _p: path == "/v1/defaults",
        handler=get_defaults,
        summary="Current generation defaults and normalized model options",
        tag="service",
        requires=("job_config",),
        response_model=GenerationDefaultsWireResponse,
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/loras",
        matches=lambda path, _q, _p: path == "/v1/loras",
        handler=get_loras,
        summary="Available LoRA collections",
        tag="service",
        requires=("job_config",),
        response_model=LorasCatalogResponse,
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/models",
        matches=lambda path, _q, _p: path == "/v1/models",
        handler=get_models,
        summary="Installed and declared model catalog",
        tag="service",
        requires=("job_config",),
        response_model=ModelsCatalogResponse,
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/capabilities",
        matches=lambda path, _q, _p: path == "/v1/capabilities",
        handler=get_capabilities,
        summary="Expanded model capabilities and pipeline stages",
        tag="service",
        requires=("job_config",),
        response_model=CapabilitiesResponse,
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/events",
        matches=lambda path, _q, _p: path == "/v1/events",
        handler=get_events,
        summary="Server-Sent Events live update stream",
        tag="service",
        allowed_query=frozenset({"last_event_id"}),
        response_media_type="text/event-stream",
        is_async=True,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/source/pause",
        matches=lambda path, _q, _p: path == "/v1/source/pause",
        handler=post_source_pause,
        summary="Pause automatic source-file rendering",
        tag="service",
        body_kind="none",
        reject_simple_cors_ct=True,
        response_model=SourcePauseResponse,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/source/resume",
        matches=lambda path, _q, _p: path == "/v1/source/resume",
        handler=post_source_pause,
        summary="Resume automatic source-file rendering",
        tag="service",
        body_kind="none",
        reject_simple_cors_ct=True,
        response_model=SourcePauseResponse,
    ),
)
