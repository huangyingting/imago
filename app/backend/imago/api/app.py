"""Starlette ASGI application assembling all modular Imago API routes."""

from __future__ import annotations

import logging
from collections.abc import Callable
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any

from starlette.requests import Request as StarletteRequest
from starlette.responses import Response
from starlette.types import ASGIApp, Receive, Scope, Send

from .routes import (
    ACCESS_TOKEN_ROUTES,
    ADMIN_ROUTES,
    AUTH_ROUTES,
    COMPARISON_ROUTES,
    EDIT_SESSION_ROUTES,
    IMAGE_ROUTES,
    JOB_ROUTES,
    RECIPE_ROUTES,
    REFERENCE_ROUTES,
    REGION_ROUTES,
    SERVICE_ROUTES,
    TRASH_ROUTES,
    WORKFLOW_ROUTES,
)
from .runtime import (
    ApiContext,
    ApiRoute,
    EncodedJson,
    ResponseCache,
    UiStaticCache,
    check_access_token,
    check_cors_simple_content_type,
    check_host_header,
    check_mutation_guards,
    dispatch_route,
    error_response,
    read_request_body,
    ui_static_response,
)
from .schemas import build_openapi_document

if TYPE_CHECKING:
    from ..services.container import ControlPlane

logger = logging.getLogger("imago.http_api")

#: Complete declarative route table in exact match precedence order.
ALL_ROUTES: tuple[ApiRoute, ...] = (
    *SERVICE_ROUTES,
    *AUTH_ROUTES,
    *ADMIN_ROUTES,
    *RECIPE_ROUTES,
    *COMPARISON_ROUTES,
    *WORKFLOW_ROUTES,
    *EDIT_SESSION_ROUTES,
    *REGION_ROUTES,
    *REFERENCE_ROUTES,
    *JOB_ROUTES,
    *IMAGE_ROUTES,
    *TRASH_ROUTES,
    *ACCESS_TOKEN_ROUTES,
)

_ROUTES_BY_METHOD: dict[str, tuple[ApiRoute, ...]] = {
    method: tuple(route for route in ALL_ROUTES if route.method == method)
    for method in ("GET", "POST", "PUT", "PATCH", "DELETE")
}


def _configured(plane: ControlPlane, route: ApiRoute) -> bool:
    return all(getattr(plane, service) is not None for service in route.requires)


def _match_route(
    plane: ControlPlane,
    method: str,
    path: str,
    raw_query: str,
    parts: list[str],
) -> ApiRoute | None:
    effective = "GET" if method == "HEAD" else method
    for route in _ROUTES_BY_METHOD.get(effective, ()):
        if route.matches(path, raw_query, parts) and _configured(plane, route):
            return route
    return None


def _path_served_by_other_method(
    plane: ControlPlane,
    path: str,
    raw_query: str,
    parts: list[str],
) -> bool:
    return any(
        _configured(plane, route) and route.matches(path, raw_query, parts)
        for route in ALL_ROUTES
    )


def _log_request(request: StarletteRequest, status_code: int) -> None:
    path = request.url.path
    method = request.method.upper()
    quiet_poll = (
        status_code == HTTPStatus.OK
        and method == "GET"
        and path in {"/health", "/v1/status", "/v1/jobs"}
    )
    log = logger.debug if quiet_poll else logger.info
    client = request.client.host if request.client else "-"
    query = request.scope.get("query_string", b"").decode("latin-1")
    target = f"{path}?{query}" if query else path
    log('HTTP %s - "%s %s HTTP/1.1" %s -', client, method, target, status_code)


def create_asgi_app(
    plane: ControlPlane,
    *,
    server_address_getter: Callable[[], tuple[str, int]],
    ui_root_getter: Callable[[], Path],
) -> ASGIApp:
    """Create the Starlette/ASGI application backed by ``plane``."""
    openapi_cache: EncodedJson | None = None
    response_cache = ResponseCache()
    ui_static_cache = UiStaticCache()

    async def handle_http(request: StarletteRequest) -> Response:
        server_address = server_address_getter()
        host_error = check_host_header(
            request,
            server_address,
            public_authority=plane.auth.config.public_authority,
        )
        if host_error is not None:
            return host_error
        access_token, principal, token_error = check_access_token(request, plane)
        if token_error is not None:
            return token_error

        method = request.method.upper()
        path = request.url.path
        raw_query = request.scope.get("query_string", b"").decode("latin-1")
        parts = [part for part in path.split("/") if part]
        ctx = ApiContext(
            request=request,
            plane=plane,
            server_address=server_address,
            path=path,
            raw_query=raw_query,
            parts=parts,
            response_cache=response_cache,
            access_token=access_token,
            principal=principal,
        )

        # Read-only OpenAPI 3.1 contract endpoint.
        if method in {"GET", "HEAD"} and path == "/openapi.json":
            if raw_query:
                return error_response(
                    HTTPStatus.BAD_REQUEST,
                    "invalid_request",
                    "openapi does not accept query parameters",
                )
            nonlocal openapi_cache
            if openapi_cache is None:
                openapi_cache = EncodedJson.from_value(
                    build_openapi_document(ALL_ROUTES)
                )
            return openapi_cache.response(ctx)

        # Built Studio SPA assets (GET / HEAD).
        if method in {"GET", "HEAD"}:
            static = ui_static_response(ctx, ui_root_getter(), ui_static_cache)
            if static is not None:
                return static

        # Enforce same-origin CSRF protection & deployment pause on mutations.
        if method in {"POST", "PUT", "PATCH", "DELETE"}:
            guard_error = check_mutation_guards(request, plane, server_address)
            if guard_error is not None:
                return guard_error

        route = _match_route(plane, method, path, raw_query, parts)
        if route is None:
            if _path_served_by_other_method(plane, path, raw_query, parts):
                return error_response(
                    HTTPStatus.METHOD_NOT_ALLOWED,
                    "method_not_allowed",
                    "the endpoint does not support this method",
                    close_connection=(method in {"POST", "PUT", "PATCH"}),
                )
            return error_response(
                HTTPStatus.NOT_FOUND,
                "not_found",
                "endpoint not found",
                close_connection=(method in {"POST", "PUT", "PATCH"}),
            )

        if route.reject_simple_cors_ct:
            ct_error = check_cors_simple_content_type(request)
            if ct_error is not None:
                return ct_error

        if route.body_kind in {"json", "image"}:
            payload, content_type, body_error = await read_request_body(
                request,
                raw_query,
                body_kind=route.body_kind,
                max_bytes=route.max_bytes,
                allowed_query=route.allowed_query,
            )
            if body_error is not None:
                return body_error
            ctx.body = payload
            ctx.content_type = content_type

        return await dispatch_route(ctx, route)

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            while True:
                message = await receive()
                if message["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif message["type"] == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                    return
            return

        if scope["type"] != "http":
            return

        request = StarletteRequest(scope, receive=receive, send=send)
        try:
            response = await handle_http(request)
        except (ConnectionError, TimeoutError):
            logger.debug("HTTP client disconnected on %s", scope.get("path", ""))
            return
        _log_request(request, response.status_code)
        try:
            await response(scope, receive, send)
        except (ConnectionError, TimeoutError):
            logger.debug("HTTP client disconnected while sending %s", scope.get("path", ""))

    return app
