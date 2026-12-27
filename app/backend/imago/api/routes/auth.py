"""ASGI routes: OIDC / GitHub sign-in, server-side sessions, and identity linking."""

from __future__ import annotations

from http import HTTPStatus
from urllib.parse import urlencode

from starlette.responses import Response

from ...auth.service import AuthError
from ..runtime import (
    ApiContext,
    ApiRoute,
    _base_headers,
    empty_response,
    error_response,
    json_response,
    parse_query,
)
from ..schemas import (
    AuthIdentitiesResponse,
    AuthLinkStartResponse,
    AuthMeResponse,
    AuthProvidersResponse,
)


def _client_ip(ctx: ApiContext) -> str:
    forwarded = (ctx.request.headers.get("x-forwarded-for") or "").split(",", 1)[0].strip()
    if forwarded:
        return forwarded
    return ctx.request.client.host if ctx.request.client else "unknown"


def _rate_limit_check(ctx: ApiContext) -> Response | None:
    allowed, retry_after = ctx.plane.auth.rate_limiter.allow(_client_ip(ctx))
    if allowed:
        return None
    response = error_response(
        HTTPStatus.TOO_MANY_REQUESTS,
        "rate_limited",
        "too many sign-in attempts; try again shortly",
        close_connection=True,
    )
    response.headers["Retry-After"] = str(retry_after)
    return response


def _redirect_response(location: str, *, set_cookie: str | None = None) -> Response:
    headers = _base_headers(cache_control="no-store")
    headers["Location"] = location
    headers["Content-Length"] = "0"
    if set_cookie:
        headers["Set-Cookie"] = set_cookie
    return Response(content=b"", status_code=int(HTTPStatus.FOUND), headers=headers)


def _wants_html(ctx: ApiContext) -> bool:
    accept = (ctx.request.headers.get("accept") or "").lower()
    return "text/html" in accept


def _require_session_user(ctx: ApiContext) -> tuple[str | None, Response | None]:
    if not ctx.plane.auth.enabled:
        return None, error_response(
            HTTPStatus.NOT_FOUND, "auth_disabled", "authentication is not enabled"
        )
    if ctx.access_token is not None:
        return None, error_response(
            HTTPStatus.FORBIDDEN,
            "session_required",
            "sign-in identities can only be managed from a browser session",
            close_connection=ctx.method != "GET",
        )
    if ctx.principal is None or ctx.principal.user_id is None:
        return None, error_response(
            HTTPStatus.UNAUTHORIZED, "unauthenticated", "sign in required"
        )
    return ctx.principal.user_id, None


def get_auth_me(ctx: ApiContext) -> Response:
    auth = ctx.plane.auth
    principal = ctx.principal
    if not auth.enabled:
        return json_response(
            ctx,
            HTTPStatus.OK,
            {
                "auth_enabled": False,
                "authenticated": True,
                "needs_setup": False,
                "registration_mode": auth.registration_mode(),
                "user": None,
                "auth_kind": "pat" if ctx.access_token is not None else "anonymous",
                "scopes": sorted(principal.scopes) if principal is not None else [
                    "admin", "generate", "manage", "read"
                ],
                "providers": [],
            },
        )
    authenticated = principal is not None and principal.auth_kind in {"session", "pat"}
    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "auth_enabled": True,
            "authenticated": authenticated,
            "needs_setup": auth.needs_setup(),
            "registration_mode": auth.registration_mode(),
            "user": principal.as_user_json() if authenticated and principal else None,
            "auth_kind": principal.auth_kind if authenticated and principal else None,
            "scopes": sorted(principal.scopes) if authenticated and principal else [],
            "providers": auth.providers_summary(),
        },
    )


def get_auth_providers(ctx: ApiContext) -> Response:
    auth = ctx.plane.auth
    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "auth_enabled": auth.enabled,
            "needs_setup": auth.needs_setup() if auth.enabled else False,
            "registration_mode": auth.registration_mode(),
            "providers": auth.providers_summary() if auth.enabled else [],
        },
    )


def get_auth_login(ctx: ApiContext) -> Response:
    if (limited := _rate_limit_check(ctx)) is not None:
        return limited
    provider_id = ctx.parts[3]
    query = parse_query(ctx.raw_query, {"invite", "setup_code", "redirect"})
    authorize_url, _state = ctx.plane.auth.begin_login(
        provider_id,
        flow="login",
        invite_token=query.get("invite"),
        setup_code=query.get("setup_code"),
        redirect_to=query.get("redirect", "/"),
    )
    return _redirect_response(authorize_url)


def get_auth_callback(ctx: ApiContext) -> Response:
    if (limited := _rate_limit_check(ctx)) is not None:
        return limited
    provider_id = ctx.parts[3]
    query = parse_query(
        ctx.raw_query,
        {"code", "state", "error", "error_description", "iss", "session_state"},
    )
    if query.get("error"):
        err_code = query["error"]
        err_msg = query.get("error_description") or f"sign-in was declined ({err_code})"
        if _wants_html(ctx):
            qs = urlencode({"auth_error": err_code, "auth_error_description": err_msg[:200]})
            return _redirect_response(f"/?{qs}")
        return error_response(HTTPStatus.UNAUTHORIZED, "provider_error", err_msg)

    try:
        session_token, _user, redirect_to, was_link = ctx.plane.auth.complete_callback(
            provider_id,
            code=query.get("code", ""),
            state=query.get("state", ""),
            user_agent=ctx.request.headers.get("user-agent"),
            ip_address=_client_ip(ctx),
        )
    except AuthError as exc:
        if _wants_html(ctx):
            qs = urlencode({"auth_error": exc.code, "auth_error_description": str(exc)[:200]})
            return _redirect_response(f"/?{qs}")
        raise

    cookie = (
        ctx.plane.auth.build_session_cookie_header(session_token)
        if session_token is not None and not was_link
        else None
    )
    return _redirect_response(redirect_to, set_cookie=cookie)


def post_auth_logout(ctx: ApiContext) -> Response:
    cookie_token = ctx.request.cookies.get(ctx.plane.auth.config.session_cookie_name)
    if cookie_token:
        ctx.plane.auth.revoke_session(cookie_token)
    response = empty_response(HTTPStatus.NO_CONTENT)
    if ctx.plane.auth.enabled:
        response.headers["Set-Cookie"] = ctx.plane.auth.build_clear_cookie_header()
    return response


def get_auth_identities(ctx: ApiContext) -> Response:
    user_id, err = _require_session_user(ctx)
    if err is not None:
        return err
    assert user_id is not None
    return json_response(
        ctx,
        HTTPStatus.OK,
        {"identities": ctx.plane.auth.list_identities(user_id)},
    )


def post_auth_link(ctx: ApiContext) -> Response:
    if (limited := _rate_limit_check(ctx)) is not None:
        return limited
    user_id, err = _require_session_user(ctx)
    if err is not None:
        return err
    assert user_id is not None
    provider_id = ctx.parts[3]
    authorize_url, _state = ctx.plane.auth.begin_login(
        provider_id,
        flow="link",
        current_user_id=user_id,
        redirect_to="/?linked=1",
    )
    return json_response(ctx, HTTPStatus.OK, {"authorize_url": authorize_url})


def delete_auth_identity(ctx: ApiContext) -> Response:
    user_id, err = _require_session_user(ctx)
    if err is not None:
        return err
    assert user_id is not None
    identity_id = ctx.parts[3]
    ctx.plane.auth.unlink_identity(user_id, identity_id)
    return empty_response(HTTPStatus.NO_CONTENT)


ROUTES: tuple[ApiRoute, ...] = (
    ApiRoute(
        method="GET",
        openapi_path="/v1/auth/me",
        matches=lambda path, _q, _p: path == "/v1/auth/me",
        handler=get_auth_me,
        summary="Return authentication mode, current user session, and configured sign-in providers",
        tag="auth",
        response_model=AuthMeResponse,
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/auth/providers",
        matches=lambda path, _q, _p: path == "/v1/auth/providers",
        handler=get_auth_providers,
        summary="List configured OIDC and GitHub OAuth sign-in providers",
        tag="auth",
        response_model=AuthProvidersResponse,
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/auth/login/{provider_id}",
        matches=lambda _path, _q, parts: len(parts) == 4 and parts[:3] == ["v1", "auth", "login"],
        handler=get_auth_login,
        summary="Start an OIDC or GitHub OAuth PKCE S256 sign-in flow",
        tag="auth",
        response_status=int(HTTPStatus.FOUND),
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/auth/callback/{provider_id}",
        matches=lambda _path, _q, parts: len(parts) == 4 and parts[:3] == ["v1", "auth", "callback"],
        handler=get_auth_callback,
        summary="Complete an OIDC or GitHub OAuth callback and issue a server-side session cookie",
        tag="auth",
        response_status=int(HTTPStatus.FOUND),
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/auth/logout",
        matches=lambda path, _q, _p: path == "/v1/auth/logout",
        handler=post_auth_logout,
        summary="Revoke the current server-side session and clear the session cookie",
        tag="auth",
        response_status=int(HTTPStatus.NO_CONTENT),
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/auth/identities",
        matches=lambda path, _q, _p: path == "/v1/auth/identities",
        handler=get_auth_identities,
        summary="List external sign-in identities linked to the signed-in user",
        tag="auth",
        response_model=AuthIdentitiesResponse,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/auth/link/{provider_id}",
        matches=lambda _path, _q, parts: len(parts) == 4 and parts[:3] == ["v1", "auth", "link"],
        handler=post_auth_link,
        summary="Start linking another OIDC or GitHub sign-in identity to the signed-in user",
        tag="auth",
        response_model=AuthLinkStartResponse,
    ),
    ApiRoute(
        method="DELETE",
        openapi_path="/v1/auth/identities/{identity_id}",
        matches=lambda _path, q, parts: len(parts) == 4 and parts[:3] == ["v1", "auth", "identities"] and not q,
        handler=delete_auth_identity,
        summary="Unlink a secondary external identity from the signed-in user",
        tag="auth",
        response_status=int(HTTPStatus.NO_CONTENT),
    ),
)
