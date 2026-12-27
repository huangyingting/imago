"""ASGI routes: personal access tokens for scripts and other clients.

Tokens are managed only from a signed-in browser session: a request that is
itself authenticated by a token cannot list, create or revoke tokens, so a
leaked token cannot mint more or hide itself.
"""

from __future__ import annotations

from http import HTTPStatus

from starlette.responses import Response

from ...access_tokens import TOKEN_ID_PATTERN, AccessTokenError
from ...image_catalog import InvalidImageRequest
from ..runtime import ApiContext, ApiRoute, empty_response, error_response, json_response
from ..schemas import (
    AccessTokenCreateRequest,
    AccessTokenCreateResponse,
    AccessTokensListResponse,
)


def _token_forbidden(ctx: ApiContext) -> Response | None:
    if ctx.access_token is None:
        return None
    return error_response(
        HTTPStatus.FORBIDDEN,
        "session_required",
        "access tokens are managed from a signed-in Studio session, not with a token",
        close_connection=ctx.method != "GET",
    )


def _token_owner_id(ctx: ApiContext) -> str | None:
    if ctx.principal is not None and ctx.principal.user_id is not None:
        return ctx.principal.user_id
    return None


def get_access_tokens(ctx: ApiContext) -> Response:
    if (forbidden := _token_forbidden(ctx)) is not None:
        return forbidden
    if ctx.raw_query:
        raise InvalidImageRequest("access tokens does not accept query parameters")
    user_id = _token_owner_id(ctx)
    return json_response(
        ctx,
        HTTPStatus.OK,
        {"tokens": [token.as_json() for token in ctx.plane.access_tokens.list(user_id=user_id)]},
    )


def post_access_token(ctx: ApiContext) -> Response:
    if (forbidden := _token_forbidden(ctx)) is not None:
        return forbidden
    payload = ctx.body
    if not isinstance(payload, dict) or set(payload) != {"name", "scopes", "expires_in_days"}:
        raise AccessTokenError("request must hold exactly name, scopes and expires_in_days")
    user_id = _token_owner_id(ctx)
    workspace_id = ctx.principal.workspace_id if ctx.principal is not None else "default"
    allow_admin = ctx.principal.is_admin() if ctx.principal is not None else True
    token, secret = ctx.plane.access_tokens.create(
        payload["name"],
        payload["scopes"],
        payload["expires_in_days"],
        user_id=user_id,
        workspace_id=workspace_id,
        allow_admin_scope=allow_admin,
    )
    return json_response(
        ctx, HTTPStatus.CREATED, {"token": token.as_json(), "secret": secret},
    )


def delete_access_token(ctx: ApiContext) -> Response:
    if (forbidden := _token_forbidden(ctx)) is not None:
        return forbidden
    token_id = ctx.parts[2]
    if not TOKEN_ID_PATTERN.fullmatch(token_id):
        raise AccessTokenError("invalid access token ID")
    user_id = _token_owner_id(ctx)
    if not ctx.plane.access_tokens.revoke(token_id, user_id=user_id):
        return error_response(
            HTTPStatus.NOT_FOUND, "access_token_not_found", "access token not found",
        )
    return empty_response(HTTPStatus.NO_CONTENT)


ROUTES: tuple[ApiRoute, ...] = (
    ApiRoute(
        method="GET",
        openapi_path="/v1/access-tokens",
        matches=lambda path, _q, _p: path == "/v1/access-tokens",
        handler=get_access_tokens,
        summary="List personal access tokens",
        tag="access-tokens",
        response_model=AccessTokensListResponse,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/access-tokens",
        matches=lambda path, _q, _p: path == "/v1/access-tokens",
        handler=post_access_token,
        summary="Create a personal access token; its secret is returned only once",
        tag="access-tokens",
        body_kind="json",
        request_model=AccessTokenCreateRequest,
        response_model=AccessTokenCreateResponse,
        response_status=int(HTTPStatus.CREATED),
    ),
    ApiRoute(
        method="DELETE",
        openapi_path="/v1/access-tokens/{token_id}",
        matches=lambda _path, q, parts: len(parts) == 3 and parts[:2] == ["v1", "access-tokens"] and not q,
        handler=delete_access_token,
        summary="Revoke a personal access token",
        tag="access-tokens",
        response_status=int(HTTPStatus.NO_CONTENT),
    ),
)
