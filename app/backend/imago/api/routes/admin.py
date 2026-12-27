"""ASGI routes: administrator user management, invitations, and registration settings."""

from __future__ import annotations

from http import HTTPStatus
from urllib.parse import urlencode

from starlette.responses import Response

from ...auth.service import AuthError
from ..runtime import ApiContext, ApiRoute, empty_response, error_response, json_response
from ..schemas import (
    AdminInvitationCreateRequest,
    AdminInvitationCreateResponse,
    AdminInvitationsListResponse,
    AdminSettingsEnvelope,
    AdminSettingsPatchRequest,
    AdminUserEnvelope,
    AdminUserPatchRequest,
    AdminUsersListResponse,
)


def _require_admin(ctx: ApiContext) -> Response | None:
    principal = ctx.principal
    if principal is None or not principal.is_admin() or "admin" not in principal.scopes:
        return error_response(
            HTTPStatus.FORBIDDEN,
            "admin_required",
            "administrator privileges are required",
            close_connection=ctx.method != "GET",
        )
    return None


def get_admin_users(ctx: ApiContext) -> Response:
    if (err := _require_admin(ctx)) is not None:
        return err
    return json_response(ctx, HTTPStatus.OK, {"users": ctx.plane.auth.list_users()})


def patch_admin_user(ctx: ApiContext) -> Response:
    if (err := _require_admin(ctx)) is not None:
        return err
    payload = ctx.body
    if not isinstance(payload, dict) or not payload or not set(payload).issubset({"role", "disabled"}):
        raise AuthError("invalid_request", "body must specify role and/or disabled")
    target_user_id = ctx.parts[3]
    actor_id = ctx.principal.user_id if ctx.principal else None
    updated = ctx.plane.auth.update_user(
        actor_user_id=actor_id,
        target_user_id=target_user_id,
        role=payload.get("role"),
        disabled=payload.get("disabled"),
    )
    return json_response(ctx, HTTPStatus.OK, {"user": updated})


def get_admin_invitations(ctx: ApiContext) -> Response:
    if (err := _require_admin(ctx)) is not None:
        return err
    return json_response(
        ctx,
        HTTPStatus.OK,
        {"invitations": ctx.plane.auth.list_invitations()},
    )


def post_admin_invitation(ctx: ApiContext) -> Response:
    if (err := _require_admin(ctx)) is not None:
        return err
    payload = ctx.body
    if not isinstance(payload, dict) or not set(payload).issubset(
        {"email", "role", "expires_in_days"}
    ):
        raise AuthError(
            "invalid_request",
            "invitation body accepts only email, role, and expires_in_days",
        )
    actor_id = ctx.principal.user_id if ctx.principal else None
    invitation, token = ctx.plane.auth.create_invitation(
        actor_user_id=actor_id,
        email=payload.get("email"),
        role=payload.get("role", "member"),
        expires_in_days=payload.get("expires_in_days", 7),
    )
    origin = ctx.plane.auth.config.public_origin or ""
    invite_url = f"{origin}/?{urlencode({'invite': token})}"
    return json_response(
        ctx,
        HTTPStatus.CREATED,
        {"invitation": invitation, "token": token, "invite_url": invite_url},
    )


def delete_admin_invitation(ctx: ApiContext) -> Response:
    if (err := _require_admin(ctx)) is not None:
        return err
    invite_id = ctx.parts[3]
    actor_id = ctx.principal.user_id if ctx.principal else None
    ctx.plane.auth.revoke_invitation(actor_user_id=actor_id, invite_id=invite_id)
    return empty_response(HTTPStatus.NO_CONTENT)


def get_admin_settings(ctx: ApiContext) -> Response:
    if (err := _require_admin(ctx)) is not None:
        return err
    return json_response(
        ctx,
        HTTPStatus.OK,
        {"settings": ctx.plane.auth.get_settings()},
    )


def patch_admin_settings(ctx: ApiContext) -> Response:
    if (err := _require_admin(ctx)) is not None:
        return err
    payload = ctx.body
    if not isinstance(payload, dict) or set(payload) != {"registration_mode"}:
        raise AuthError("invalid_request", "body must specify registration_mode")
    actor_id = ctx.principal.user_id if ctx.principal else None
    settings = ctx.plane.auth.update_settings(
        actor_user_id=actor_id,
        registration_mode=payload["registration_mode"],
    )
    return json_response(ctx, HTTPStatus.OK, {"settings": settings})


ROUTES: tuple[ApiRoute, ...] = (
    ApiRoute(
        method="GET",
        openapi_path="/v1/admin/users",
        matches=lambda path, _q, _p: path == "/v1/admin/users",
        handler=get_admin_users,
        summary="List all Imago user accounts (admin)",
        tag="admin",
        response_model=AdminUsersListResponse,
    ),
    ApiRoute(
        method="PATCH",
        openapi_path="/v1/admin/users/{user_id}",
        matches=lambda _path, q, parts: len(parts) == 4 and parts[:3] == ["v1", "admin", "users"] and not q,
        handler=patch_admin_user,
        summary="Change a user's role or disable/enable their account (admin)",
        tag="admin",
        body_kind="json",
        request_model=AdminUserPatchRequest,
        response_model=AdminUserEnvelope,
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/admin/invitations",
        matches=lambda path, _q, _p: path == "/v1/admin/invitations",
        handler=get_admin_invitations,
        summary="List user invitations (admin)",
        tag="admin",
        response_model=AdminInvitationsListResponse,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/admin/invitations",
        matches=lambda path, _q, _p: path == "/v1/admin/invitations",
        handler=post_admin_invitation,
        summary="Create a single-use invitation link (admin)",
        tag="admin",
        body_kind="json",
        request_model=AdminInvitationCreateRequest,
        response_model=AdminInvitationCreateResponse,
        response_status=int(HTTPStatus.CREATED),
    ),
    ApiRoute(
        method="DELETE",
        openapi_path="/v1/admin/invitations/{invite_id}",
        matches=lambda _path, q, parts: len(parts) == 4 and parts[:3] == ["v1", "admin", "invitations"] and not q,
        handler=delete_admin_invitation,
        summary="Revoke a pending invitation (admin)",
        tag="admin",
        response_status=int(HTTPStatus.NO_CONTENT),
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/admin/settings",
        matches=lambda path, _q, _p: path == "/v1/admin/settings",
        handler=get_admin_settings,
        summary="Read authentication and registration settings (admin)",
        tag="admin",
        response_model=AdminSettingsEnvelope,
    ),
    ApiRoute(
        method="PATCH",
        openapi_path="/v1/admin/settings",
        matches=lambda path, _q, _p: path == "/v1/admin/settings",
        handler=patch_admin_settings,
        summary="Update registration mode ('invite' or 'open') (admin)",
        tag="admin",
        body_kind="json",
        request_model=AdminSettingsPatchRequest,
        response_model=AdminSettingsEnvelope,
    ),
)
