"""ASGI routes: uploaded identity and edit reference images."""

from __future__ import annotations

from http import HTTPStatus
from urllib.parse import parse_qs

from starlette.responses import Response

from ...identity_references import InvalidIdentityReference
from ...image_catalog import InvalidImageRequest
from ...image_description import MAX_UPLOAD_BYTES as MAX_IMAGE_DESCRIPTION_BYTES
from ..runtime import (
    ApiContext,
    ApiRoute,
    error_response,
    file_response,
    json_response,
    server_error_response,
)
from ..schemas import ReferenceEnvelope, ReferencesListResponse

_REFERENCE_SERVICES = ("identity_references",)


def get_identity_references(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        raise InvalidImageRequest(
            "identity references does not accept query parameters"
        )
    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "references": [
                reference.as_json()
                for reference in ctx.plane.identity_references.list_recent()
            ]
        },
    )


def get_identity_reference_thumbnail(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        return error_response(
            HTTPStatus.NOT_FOUND,
            "not_found",
            "identity reference not found",
        )
    try:
        path = ctx.plane.identity_references.thumbnail(ctx.parts[2])
    except InvalidIdentityReference:
        return error_response(
            HTTPStatus.NOT_FOUND,
            "identity_reference_not_found",
            "identity reference not found",
        )
    return file_response(
        ctx,
        path,
        "image/webp",
        cache_control="private, max-age=31536000, immutable",
        etag=f'"{ctx.parts[2]}-thumbnail"',
    )


def get_identity_reference(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        return error_response(
            HTTPStatus.NOT_FOUND,
            "not_found",
            "identity reference not found",
        )
    try:
        path = ctx.plane.identity_references.resolve(ctx.parts[2])
    except InvalidIdentityReference:
        return error_response(
            HTTPStatus.NOT_FOUND,
            "identity_reference_not_found",
            "identity reference not found",
        )
    return file_response(
        ctx,
        path,
        "image/png",
        cache_control="private, max-age=31536000, immutable",
        etag=f'"{ctx.parts[2]}"',
    )


def post_reference_upload(ctx: ApiContext) -> Response:
    is_edit_reference = ctx.path == "/v1/edit-references"
    try:
        if is_edit_reference:
            kind = parse_qs(ctx.raw_query).get("kind", ["source"])
            if len(kind) != 1 or kind[0] not in {"source", "mask"}:
                raise InvalidIdentityReference(
                    "edit upload kind must be source or mask"
                )
            reference = ctx.plane.identity_references.put_edit(
                ctx.body, ctx.content_type, kind[0]
            )
        else:
            reference = ctx.plane.identity_references.put(
                ctx.body, ctx.content_type
            )
    except InvalidIdentityReference as exc:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_identity_reference",
            str(exc),
            close_connection=True,
        )
    except OSError:
        return server_error_response(
            "identity_reference_store_error",
            "identity reference storage is unavailable",
            "identity reference storage failed",
            close_connection=True,
        )
    return json_response(
        ctx, HTTPStatus.CREATED, {"reference": reference.as_json()}
    )


ROUTES: tuple[ApiRoute, ...] = (
    ApiRoute(
        method="GET",
        openapi_path="/v1/identity-references",
        matches=lambda path, _q, _p: path == "/v1/identity-references",
        handler=get_identity_references,
        summary="List recent uploaded reference images",
        tag="references",
        requires=_REFERENCE_SERVICES,
        response_model=ReferencesListResponse,
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/identity-references/{reference_id}/thumbnail",
        matches=lambda _path, _q, parts: len(parts) == 4 and parts[:2] == ["v1", "identity-references"] and parts[3] == "thumbnail",
        handler=get_identity_reference_thumbnail,
        summary="Fetch WebP thumbnail of an uploaded reference image",
        tag="references",
        requires=_REFERENCE_SERVICES,
        response_media_type="image/webp",
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/identity-references/{reference_id}",
        matches=lambda _path, _q, parts: len(parts) == 3 and parts[:2] == ["v1", "identity-references"],
        handler=get_identity_reference,
        summary="Fetch full uploaded reference image",
        tag="references",
        requires=_REFERENCE_SERVICES,
        response_media_type="image/png",
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/edit-references",
        matches=lambda path, _q, _p: path == "/v1/edit-references",
        handler=post_reference_upload,
        summary="Upload an edit source or mask reference image",
        tag="references",
        requires=_REFERENCE_SERVICES,
        body_kind="image",
        max_bytes=MAX_IMAGE_DESCRIPTION_BYTES,
        allowed_query=frozenset({"kind"}),
        response_model=ReferenceEnvelope,
        response_status=int(HTTPStatus.CREATED),
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/identity-references",
        matches=lambda path, _q, _p: path == "/v1/identity-references",
        handler=post_reference_upload,
        summary="Upload an identity/style/structure reference image",
        tag="references",
        requires=_REFERENCE_SERVICES,
        body_kind="image",
        max_bytes=MAX_IMAGE_DESCRIPTION_BYTES,
        response_model=ReferenceEnvelope,
        response_status=int(HTTPStatus.CREATED),
    ),
)
