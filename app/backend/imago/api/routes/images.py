"""ASGI routes: image catalog browsing, files, thumbnails, generation data, description, deletion, archives, favorites."""

from __future__ import annotations

from collections.abc import Callable
from http import HTTPStatus
from urllib.parse import quote

from starlette.responses import Response

from ...deployment import deployment_active
from ...image_catalog import (
    DEFAULT_PAGE_SIZE,
    IMAGE_ID_PATTERN,
    ImageNotFoundError,
    InvalidImageRequest,
    _build_image_archive,
)
from ...image_description import (
    CONTENT_TYPES_BY_FORMAT,
    InvalidImageDescription,
    MAX_UPLOAD_BYTES as MAX_IMAGE_DESCRIPTION_BYTES,
)
from ..runtime import (
    ApiContext,
    ApiRoute,
    archive_file_response,
    blob_response,
    empty_response,
    error_response,
    file_response,
    json_response,
    matches_etag,
    not_modified_response,
    parse_flag,
    parse_limit,
    parse_query,
    server_error_response,
)
from ..schemas import (
    BulkDeleteImagesResponse,
    BulkImageIdsRequest,
    FavoriteUpdateResponse,
    GenerationDataResponse,
    ImageDescriptionResponse,
    ImageEnvelope,
    ImagesListResponse,
)

DEFAULT_THUMBNAIL_SIDE = 512
IMAGE_CACHE_CONTROL = "private, max-age=300"
THUMBNAIL_CACHE_CONTROL = "private, max-age=31536000, immutable"
MAX_BULK_IMAGE_IDS = 500


def get_images(ctx: ApiContext) -> Response:
    query = parse_query(
        ctx.raw_query,
        {"limit", "cursor", "q", "origin", "favorite"},
    )
    limit = parse_limit(query, DEFAULT_PAGE_SIZE)
    favorite_ids = ctx.plane.favorites.ids()
    records, next_cursor, total = ctx.plane.catalog.search(
        limit=limit,
        cursor=query.get("cursor"),
        query=query.get("q"),
        origin=query.get("origin"),
        favorites=(
            favorite_ids
            if parse_flag(query.get("favorite"), "favorite")
            else None
        ),
    )
    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "images": [
                record.as_json(favorite=(record.image_id in favorite_ids))
                for record in records
            ],
            "next_cursor": next_cursor,
            "total": total,
            "favorites": ctx.plane.catalog.count_visible(favorite_ids),
            "max_bulk_ids": MAX_BULK_IMAGE_IDS,
        },
    )


def get_image_resolve(ctx: ApiContext) -> Response:
    query = parse_query(ctx.raw_query, {"path"})
    output_path = query.get("path")
    if not output_path:
        raise InvalidImageRequest("path query parameter is required")
    resolved = ctx.plane.catalog.resolve_output_path(output_path)
    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "image": resolved.as_json(
                favorite=ctx.plane.favorites.contains(resolved.image_id)
            )
        },
    )


def get_image_file(ctx: ApiContext) -> Response:
    image_id = ctx.parts[2]
    query = parse_query(ctx.raw_query, {"rev"})
    requested_revision = query.get("rev")
    record = ctx.plane.catalog.get(image_id, revision=requested_revision)
    media_type = CONTENT_TYPES_BY_FORMAT[record.image_format]
    disposition = "inline; filename*=UTF-8''" + quote(record.path.name, safe="")
    return blob_response(
        ctx,
        ctx.plane.catalog.blob_store,
        record.blob_key,
        media_type,
        disposition=disposition,
        download_name=record.path.name,
        cache_control=(
            IMAGE_CACHE_CONTROL
            if requested_revision is not None
            else "private, no-cache"
        ),
        etag=f'"{record.image_id}-{record.revision}"',
    )


def get_image_thumbnail(ctx: ApiContext) -> Response:
    image_id = ctx.parts[2]
    query = parse_query(ctx.raw_query, {"max_side", "rev"})
    try:
        max_side = int(query.get("max_side", DEFAULT_THUMBNAIL_SIDE))
    except ValueError as exc:
        raise InvalidImageRequest("max_side must be an integer") from exc
    requested_revision = query.get("rev")
    record = ctx.plane.catalog.get(image_id, revision=requested_revision)
    etag = f'"{record.image_id}-{record.revision}-{max_side}"'
    cache_control = (
        THUMBNAIL_CACHE_CONTROL
        if requested_revision is not None
        else "private, no-cache"
    )
    if matches_etag(ctx.request, etag):
        return not_modified_response(etag, cache_control)
    blob_key, _rec, _side = ctx.plane.catalog.thumbnail_blob(
        image_id,
        max_side,
        expected_revision=record.revision,
    )
    return blob_response(
        ctx,
        ctx.plane.catalog.blob_store,
        blob_key,
        "image/webp",
        cache_control=cache_control,
        etag=etag,
    )


def get_image_generation_data(ctx: ApiContext) -> Response:
    image_id = ctx.parts[2]
    if ctx.raw_query:
        raise InvalidImageRequest(
            "generation-data does not accept query parameters"
        )
    record = ctx.plane.catalog.get(image_id)
    return json_response(
        ctx,
        HTTPStatus.OK,
        ctx.plane.catalog.generation_data(
            image_id,
            expected_revision=record.revision,
        ),
        cache_control="private, no-cache",
        etag=f'"generation-{image_id}-{record.revision}"',
    )


def _describe(ctx: ApiContext, read: Callable[[], bytes], content_type: str) -> Response:
    gate = ctx.plane.description_gate
    if not gate.acquire(blocking=False):
        return error_response(
            HTTPStatus.CONFLICT,
            "description_busy",
            "another image description is already running",
            close_connection=True,
        )
    try:
        try:
            raw = read()
        except OSError as exc:
            return server_error_response(
                "io_error",
                str(exc),
                "image could not be read",
                close_connection=True,
            )
        result = ctx.plane.image_describer(raw, content_type)
    except InvalidImageDescription as exc:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_image",
            str(exc),
            close_connection=True,
        )
    except Exception:
        return server_error_response(
            "description_failed",
            "The vision-language model could not describe the image",
            "image description failed",
            close_connection=True,
        )
    finally:
        gate.release()
    return json_response(ctx, HTTPStatus.OK, result.as_json())


def post_image_description(ctx: ApiContext) -> Response:
    return _describe(ctx, lambda: ctx.body, ctx.content_type)


def post_describe_catalog_image(ctx: ApiContext) -> Response:
    image_id = ctx.parts[2]
    if ctx.raw_query:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_request",
            "this endpoint does not accept query parameters",
            close_connection=True,
        )
    if deployment_active(
        ctx.plane.deployment_marker,
        ctx.plane.deployment_journal,
    ):
        return error_response(
            HTTPStatus.SERVICE_UNAVAILABLE,
            "deployment_in_progress",
            "GPU requests are paused during deployment",
            close_connection=True,
        )
    record = ctx.plane.catalog.get(image_id)
    content_type = CONTENT_TYPES_BY_FORMAT.get(record.image_format)
    if content_type is None:
        return error_response(
            HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
            "unsupported_media_type",
            f"{record.image_format} images cannot be described",
            close_connection=True,
        )
    if record.size > MAX_IMAGE_DESCRIPTION_BYTES:
        return error_response(
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            "request_too_large",
            f"image must be at most {MAX_IMAGE_DESCRIPTION_BYTES} bytes",
            close_connection=True,
        )
    return _describe(ctx, lambda: ctx.plane.catalog.read_image_bytes(record), content_type)


def _requested_image_ids(payload: object) -> list[str]:
    if not isinstance(payload, dict):
        raise InvalidImageRequest("request body must be a JSON object")
    unknown = set(payload) - {"ids"}
    if unknown:
        raise InvalidImageRequest(f"unknown request field: {sorted(unknown)[0]}")
    ids = payload.get("ids")
    if not isinstance(ids, list) or not ids:
        raise InvalidImageRequest("ids must be a non-empty list of image IDs")
    if len(ids) > MAX_BULK_IMAGE_IDS:
        raise InvalidImageRequest(
            f"ids must hold at most {MAX_BULK_IMAGE_IDS} images"
        )
    seen: list[str] = []
    known: set[str] = set()
    for value in ids:
        if not isinstance(value, str) or not IMAGE_ID_PATTERN.fullmatch(value):
            raise InvalidImageRequest("ids must be image IDs")
        if value not in known:
            known.add(value)
            seen.append(value)
    return seen


def post_bulk_delete(ctx: ApiContext) -> Response:
    image_ids = _requested_image_ids(ctx.body)
    deleted, missing, failed = ctx.plane.catalog.delete_many(
        image_ids, favorite_ids=ctx.plane.favorites.ids() & frozenset(image_ids),
    )
    if deleted or missing:
        ctx.plane.favorites.discard_many([*deleted, *missing])
    if deleted:
        ctx.plane.events.publish(
            "images",
            {"outputs": [], "count": 0, "deleted": deleted},
        )
    return json_response(
        ctx,
        HTTPStatus.OK,
        {"deleted": deleted, "missing": missing, "failed": failed},
    )


def post_archive(ctx: ApiContext) -> Response:
    image_ids = _requested_image_ids(ctx.body)
    try:
        archive, packed, _skipped = _build_image_archive(
            ctx.plane.catalog,
            image_ids,
        )
    except ImageNotFoundError as exc:
        return error_response(
            HTTPStatus.NOT_FOUND,
            "image_not_found",
            str(exc),
            close_connection=True,
        )
    except OSError as exc:
        return server_error_response(
            "io_error",
            str(exc),
            "image archive could not be written",
            close_connection=True,
        )
    return archive_file_response(archive, f"imago-images-{packed}.zip")


def delete_image(ctx: ApiContext) -> Response:
    try:
        record = ctx.plane.catalog.delete(
            ctx.parts[2], favorite=ctx.plane.favorites.contains(ctx.parts[2]),
        )
        ctx.plane.favorites.remove(record.image_id)
        ctx.plane.events.publish(
            "images",
            {"outputs": [], "count": 0, "deleted": [record.image_id]},
        )
        return empty_response(HTTPStatus.NO_CONTENT)
    except ImageNotFoundError as exc:
        return error_response(HTTPStatus.NOT_FOUND, "image_not_found", str(exc))
    except OSError as exc:
        return server_error_response("io_error", str(exc), "image deletion failed")


def _set_favorite(ctx: ApiContext, favorite: bool) -> Response:
    record = ctx.plane.catalog.get(ctx.parts[2])
    try:
        if favorite:
            ctx.plane.favorites.add(record.image_id, record.relative_path)
        else:
            ctx.plane.favorites.remove(record.image_id)
    except OSError as exc:
        return server_error_response(
            "io_error",
            str(exc),
            "favorite update failed",
            close_connection=(ctx.method == "PUT"),
        )
    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "image": record.as_json(favorite=favorite),
            "favorites": ctx.plane.favorites.count(),
        },
    )


def put_favorite(ctx: ApiContext) -> Response:
    return _set_favorite(ctx, True)


def delete_favorite(ctx: ApiContext) -> Response:
    return _set_favorite(ctx, False)


ROUTES: tuple[ApiRoute, ...] = (
    ApiRoute(
        method="GET",
        openapi_path="/v1/images",
        matches=lambda path, _q, _p: path == "/v1/images",
        handler=get_images,
        summary="List and search catalog images",
        tag="images",
        allowed_query=frozenset({"limit", "cursor", "q", "origin", "favorite"}),
        response_model=ImagesListResponse,
        missing_file_message="image no longer exists",
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/images/resolve",
        matches=lambda path, _q, _p: path == "/v1/images/resolve",
        handler=get_image_resolve,
        summary="Resolve an output file path to its catalog record",
        tag="images",
        allowed_query=frozenset({"path"}),
        response_model=ImageEnvelope,
        missing_file_message="image no longer exists",
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/images/{image_id}/thumbnail",
        matches=lambda _path, _q, parts: len(parts) == 4 and parts[:2] == ["v1", "images"] and parts[3] == "thumbnail",
        handler=get_image_thumbnail,
        summary="Stream WebP thumbnail for a catalog image",
        tag="images",
        allowed_query=frozenset({"max_side", "rev"}),
        response_media_type="image/webp",
        missing_file_message="image no longer exists",
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/images/{image_id}/generation-data",
        matches=lambda _path, _q, parts: len(parts) == 4 and parts[:2] == ["v1", "images"] and parts[3] == "generation-data",
        handler=get_image_generation_data,
        summary="Read embedded generation metadata for a catalog image",
        tag="images",
        response_model=GenerationDataResponse,
        missing_file_message="image no longer exists",
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/images/{image_id}",
        matches=lambda _path, _q, parts: len(parts) == 3 and parts[:2] == ["v1", "images"],
        handler=get_image_file,
        summary="Stream full-resolution catalog image bytes",
        tag="images",
        allowed_query=frozenset({"rev"}),
        response_media_type="application/octet-stream",
        missing_file_message="image no longer exists",
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/images/delete",
        matches=lambda path, _q, _p: path == "/v1/images/delete",
        handler=post_bulk_delete,
        summary="Move multiple catalog images to the trash",
        tag="images",
        body_kind="json",
        request_model=BulkImageIdsRequest,
        response_model=BulkDeleteImagesResponse,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/images/archive",
        matches=lambda path, _q, _p: path == "/v1/images/archive",
        handler=post_archive,
        summary="Download multiple catalog images as a ZIP archive",
        tag="images",
        body_kind="json",
        request_model=BulkImageIdsRequest,
        response_media_type="application/zip",
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/images/describe",
        matches=lambda path, _q, _p: path == "/v1/images/describe",
        handler=post_image_description,
        summary="Describe an uploaded image with the vision-language model",
        tag="images",
        requires=("image_describer",),
        body_kind="image",
        max_bytes=MAX_IMAGE_DESCRIPTION_BYTES,
        response_model=ImageDescriptionResponse,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/images/{image_id}/describe",
        matches=lambda _path, _q, parts: len(parts) == 4 and parts[:2] == ["v1", "images"] and parts[3] == "describe",
        handler=post_describe_catalog_image,
        summary="Describe a stored catalog image with the vision-language model",
        tag="images",
        requires=("image_describer",),
        body_kind="none",
        reject_simple_cors_ct=True,
        response_model=ImageDescriptionResponse,
    ),
    ApiRoute(
        method="PUT",
        openapi_path="/v1/images/{image_id}/favorite",
        matches=lambda _path, q, parts: len(parts) == 4 and parts[:2] == ["v1", "images"] and parts[3] == "favorite" and not q,
        handler=put_favorite,
        summary="Mark a catalog image as favorite",
        tag="images",
        body_kind="none",
        response_model=FavoriteUpdateResponse,
    ),
    ApiRoute(
        method="DELETE",
        openapi_path="/v1/images/{image_id}/favorite",
        matches=lambda _path, q, parts: len(parts) == 4 and parts[:2] == ["v1", "images"] and parts[3] == "favorite" and not q,
        handler=delete_favorite,
        summary="Remove favorite mark from a catalog image",
        tag="images",
        response_model=FavoriteUpdateResponse,
    ),
    ApiRoute(
        method="DELETE",
        openapi_path="/v1/images/{image_id}",
        matches=lambda _path, q, parts: len(parts) == 3 and parts[:2] == ["v1", "images"] and not q,
        handler=delete_image,
        summary="Move a catalog image to the trash",
        tag="images",
        response_status=int(HTTPStatus.NO_CONTENT),
    ),
)
