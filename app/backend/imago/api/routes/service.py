"""ASGI routes: health, runtime status, configuration, capabilities, source controls, and async SSE."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from http import HTTPStatus
from typing import Any

import anyio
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
    EncodedJson,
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


async def get_health(ctx: ApiContext) -> Response:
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


async def get_performance(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        raise InvalidImageRequest("performance does not accept query parameters")
    return json_response(ctx, HTTPStatus.OK, performance.PERFORMANCE.snapshot())


async def get_memory(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        raise InvalidImageRequest("memory does not accept query parameters")
    return json_response(
        ctx,
        HTTPStatus.OK,
        {"residency": RESIDENCY.status(), "components": COMPONENTS.status()},
    )


def _build_defaults_encoded(ctx: ApiContext) -> EncodedJson:
    service = ctx.defaults_service
    recipes = ctx.plane.recipes
    with service.lock:
        snapshot = service.config_snapshot()
        default_recipe = recipes.get_default()
        default_id = recipes.default_recipe_id
        original_id = recipes.original_recipe_id
        payload = service.defaults_payload(include_options=False)
    options = service.composer_options(snapshot)
    key = (
        repr(snapshot),
        default_id,
        original_id,
        id(default_recipe),
        default_recipe.updated_at,
        id(options),
    )

    if ctx.response_cache is None:
        return EncodedJson.from_value({**payload, "options": options})
    return ctx.response_cache.get_or_build(
        "defaults",
        key,
        (default_recipe, options),
        lambda: {**payload, "options": options},
    )


async def get_defaults(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        raise InvalidImageRequest("defaults does not accept query parameters")
    cache = ctx.response_cache
    if cache is not None:
        service = ctx.defaults_service
        recipes = ctx.plane.recipes
        with service.lock:
            snapshot = service.config_snapshot()
            default_recipe = recipes.get_default()
            default_id = recipes.default_recipe_id
            original_id = recipes.original_recipe_id
        options = service.peek_composer_options(snapshot)
        if options is not None:
            key = (
                repr(snapshot),
                default_id,
                original_id,
                id(default_recipe),
                default_recipe.updated_at,
                id(options),
            )
            cached = cache.peek("defaults", key)
            if cached is not None:
                return cached.response(ctx)
    encoded = await anyio.to_thread.run_sync(_build_defaults_encoded, ctx)
    return encoded.response(ctx)


def _build_loras_encoded(ctx: ApiContext) -> EncodedJson:
    payload = ctx.defaults_service.loras()
    if ctx.response_cache is None:
        return EncodedJson.from_value(payload)
    return ctx.response_cache.get_or_build(
        "loras", id(payload), payload, lambda: payload
    )


async def get_loras(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        raise InvalidImageRequest("loras does not accept query parameters")
    cache = ctx.response_cache
    if cache is not None:
        payload = ctx.defaults_service.peek_loras()
        if payload is not None:
            cached = cache.peek("loras", id(payload))
            if cached is not None:
                return cached.response(ctx)
    encoded = await anyio.to_thread.run_sync(_build_loras_encoded, ctx)
    return encoded.response(ctx)


def _build_models_encoded(ctx: ApiContext) -> EncodedJson:
    cfg = ctx.defaults_service.config_snapshot()
    options = ctx.defaults_service.composer_options(cfg)
    key = (cfg.model_root, id(options))

    def _build() -> dict[str, Any]:
        installed = set(options["models"])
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
                    "reference_modes": [
                        mode.id for mode in descriptor.reference_modes
                    ],
                }
            )
        return {"root": cfg.model_root, "models": models}

    if ctx.response_cache is None:
        return EncodedJson.from_value(_build())
    return ctx.response_cache.get_or_build("models", key, options, _build)


async def get_models(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_request",
            "model catalog unavailable",
        )
    cache = ctx.response_cache
    if cache is not None:
        cfg = ctx.defaults_service.config_snapshot()
        options = ctx.defaults_service.peek_composer_options(cfg)
        if options is not None:
            cached = cache.peek("models", (cfg.model_root, id(options)))
            if cached is not None:
                return cached.response(ctx)
    encoded = await anyio.to_thread.run_sync(_build_models_encoded, ctx)
    return encoded.response(ctx)


def _build_capabilities_encoded(ctx: ApiContext) -> EncodedJson:
    options = ctx.defaults_service.composer_options()

    def _build() -> dict[str, Any]:
        return {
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
        }

    if ctx.response_cache is None:
        return EncodedJson.from_value(_build())
    return ctx.response_cache.get_or_build(
        "capabilities", id(options), options, _build
    )


async def get_capabilities(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_request",
            "capabilities unavailable",
        )
    cache = ctx.response_cache
    if cache is not None:
        options = ctx.defaults_service.peek_composer_options()
        if options is not None:
            cached = cache.peek("capabilities", id(options))
            if cached is not None:
                return cached.response(ctx)
    encoded = await anyio.to_thread.run_sync(_build_capabilities_encoded, ctx)
    return encoded.response(ctx)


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
        is_async=True,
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
        is_async=True,
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/memory",
        matches=lambda path, _q, _p: path == "/v1/memory",
        handler=get_memory,
        summary="GPU memory residency and loaded components snapshot",
        tag="service",
        response_model=MemoryResponse,
        is_async=True,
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
        is_async=True,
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
        is_async=True,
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
        is_async=True,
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
        is_async=True,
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
