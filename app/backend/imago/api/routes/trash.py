"""ASGI routes: the gallery trash (restore, purge and previews)."""

from __future__ import annotations

from http import HTTPStatus

from starlette.responses import Response

from ...image_catalog import InvalidImageRequest
from ...image_trash import TRASH_RETENTION_DAYS, parse_entry_ids
from ..runtime import ApiContext, ApiRoute, bytes_response, json_response
from ..schemas import (
    TrashEntryIdsRequest,
    TrashListResponse,
    TrashPurgeResponse,
    TrashRestoreResponse,
)


def get_trash(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        raise InvalidImageRequest("trash does not accept query parameters")
    trash = ctx.plane.catalog.trash
    trash.purge_expired()
    entries = trash.entries()
    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "entries": [entry.as_json() for entry in entries],
            "total": len(entries),
            "bytes": sum(entry.size for entry in entries),
            "retention_days": TRASH_RETENTION_DAYS,
        },
    )


def get_trash_thumbnail(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        raise InvalidImageRequest("trash thumbnails do not accept query parameters")
    content = ctx.plane.catalog.trash.thumbnail(ctx.parts[2])
    return bytes_response(
        ctx, HTTPStatus.OK, content, "image/webp", cache_control="private, max-age=300",
    )


def post_trash_restore(ctx: ApiContext) -> Response:
    plane = ctx.plane
    restored, missing, conflicts = plane.catalog.trash.restore(parse_entry_ids(ctx.body))
    paths = [str(path) for _entry, path in restored if path is not None]
    for entry, _path in restored:
        if entry.favorite:
            plane.favorites.add(entry.image_id, entry.relative_path)
    if restored:
        plane.events.publish(
            "images",
            {
                "outputs": paths or [entry.relative_path for entry, _ in restored],
                "count": len(restored),
            },
        )
    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "restored": [entry.image_id for entry, _path in restored],
            "missing": missing,
            "conflicts": conflicts,
        },
    )


def post_trash_purge(ctx: ApiContext) -> Response:
    purged, missing = ctx.plane.catalog.trash.purge(parse_entry_ids(ctx.body))
    return json_response(ctx, HTTPStatus.OK, {"purged": purged, "missing": missing})


def post_trash_empty(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        raise InvalidImageRequest("trash/empty does not accept query parameters")
    removed = ctx.plane.catalog.trash.purge_all()
    return json_response(ctx, HTTPStatus.OK, {"purged": removed})


ROUTES: tuple[ApiRoute, ...] = (
    ApiRoute(
        method="GET",
        openapi_path="/v1/trash",
        matches=lambda path, _q, _p: path == "/v1/trash",
        handler=get_trash,
        summary="List deleted images kept in the trash",
        tag="trash",
        response_model=TrashListResponse,
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/trash/{entry_id}/thumbnail",
        matches=lambda _path, _q, parts: len(parts) == 4 and parts[:2] == ["v1", "trash"] and parts[3] == "thumbnail",
        handler=get_trash_thumbnail,
        summary="Stream a WebP preview of a trashed image",
        tag="trash",
        response_media_type="image/webp",
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/trash/restore",
        matches=lambda path, _q, _p: path == "/v1/trash/restore",
        handler=post_trash_restore,
        summary="Restore trashed images to the gallery",
        tag="trash",
        body_kind="json",
        request_model=TrashEntryIdsRequest,
        response_model=TrashRestoreResponse,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/trash/purge",
        matches=lambda path, _q, _p: path == "/v1/trash/purge",
        handler=post_trash_purge,
        summary="Delete trashed images permanently",
        tag="trash",
        body_kind="json",
        request_model=TrashEntryIdsRequest,
        response_model=TrashPurgeResponse,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/trash/empty",
        matches=lambda path, _q, _p: path == "/v1/trash/empty",
        handler=post_trash_empty,
        summary="Delete every trashed image permanently",
        tag="trash",
        body_kind="none",
        reject_simple_cors_ct=True,
    ),
)
