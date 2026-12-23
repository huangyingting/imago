"""HTTP API routes. The image catalog: browsing, files, descriptions, deletion, archives, favorites."""

from __future__ import annotations

import shutil
from http import HTTPStatus
from typing import Any
from urllib.parse import quote

from ..http_api import (
    ArchiveTooLargeError,
    DEFAULT_PAGE_SIZE,
    DEFAULT_THUMBNAIL_SIDE,
    IMAGE_CACHE_CONTROL,
    IMAGE_ID_PATTERN,
    ImageNotFoundError,
    InvalidImageRequest,
    MAX_BULK_IMAGE_IDS,
    THUMBNAIL_CACHE_CONTROL,
    _build_image_archive,
    _deployment_active,
    logger,
)
from ..image_description import (
    CONTENT_TYPES_BY_FORMAT as IMAGE_DESCRIPTION_FORMATS,
    InvalidImageDescription,
    MAX_UPLOAD_BYTES as MAX_IMAGE_DESCRIPTION_BYTES,
)


class ImageRoutes:
    """The image catalog: browsing, files, descriptions, deletion, archives, favorites."""

    def _get_images(self, target: Any, parts: list[str]) -> None:
        query = self._query(
            target.query,
            {"limit", "cursor", "q", "origin", "favorite"},
        )
        try:
            limit = int(query.get("limit", DEFAULT_PAGE_SIZE))
        except ValueError as exc:
            raise InvalidImageRequest(
                "limit must be an integer"
            ) from exc
        favorite_ids = self.favorites.ids()
        records, next_cursor, total = self.catalog.search(
            limit=limit,
            cursor=query.get("cursor"),
            query=query.get("q"),
            origin=query.get("origin"),
            favorites=(
                favorite_ids
                if self._flag(query.get("favorite"), "favorite")
                else None
            ),
        )
        self._json(
            HTTPStatus.OK,
            {
                "images": [
                    record.as_json(
                        favorite=(
                            record.image_id in favorite_ids
                        )
                    )
                    for record in records
                ],
                "next_cursor": next_cursor,
                "total": total,
                "favorites": len(favorite_ids),
                "max_bulk_ids": MAX_BULK_IMAGE_IDS,
            },
        )
        return

    def _get_image_resolve(self, target: Any, parts: list[str]) -> None:
        query = self._query(target.query, {"path"})
        output_path = query.get("path")
        if not output_path:
            raise InvalidImageRequest(
                "path query parameter is required"
            )
        resolved = self.catalog.resolve_output_path(output_path)
        self._json(
            HTTPStatus.OK,
            {
                "image": resolved.as_json(
                    favorite=self.favorites.contains(
                        resolved.image_id
                    )
                )
            },
        )
        return

    def _get_image(self, target: Any, parts: list[str]) -> None:
        image_id = parts[2]
        if len(parts) == 3:
            query = self._query(target.query, {"rev"})
            record = self.catalog.get(image_id)
            requested_revision = query.get("rev")
            if (
                requested_revision is not None
                and requested_revision != record.revision
            ):
                raise ImageNotFoundError(
                    "image revision no longer exists: "
                    f"{image_id}"
                )
            media_type = {
                "PNG": "image/png",
                "JPEG": "image/jpeg",
                "WEBP": "image/webp",
            }[record.image_format]
            disposition = (
                "inline; filename*=UTF-8''"
                + quote(record.path.name, safe="")
            )
            self._file(
                record.path,
                media_type,
                disposition=disposition,
                cache_control=(
                    IMAGE_CACHE_CONTROL
                    if requested_revision is not None
                    else "private, no-cache"
                ),
                etag=f'"{record.image_id}-{record.revision}"',
                expected_record=record,
            )
            return
        if len(parts) == 4 and parts[3] == "thumbnail":
            # Versioned URLs can be cached immutably; reject an
            # old token rather than serving new bytes under it.
            query = self._query(
                target.query,
                {"max_side", "rev"},
            )
            try:
                max_side = int(
                    query.get(
                        "max_side",
                        DEFAULT_THUMBNAIL_SIDE,
                    )
                )
            except ValueError as exc:
                raise InvalidImageRequest(
                    "max_side must be an integer"
                ) from exc
            record = self.catalog.get(image_id)
            requested_revision = query.get("rev")
            if (
                requested_revision is not None
                and requested_revision != record.revision
            ):
                raise ImageNotFoundError(
                    "image revision no longer exists: "
                    f"{image_id}"
                )
            etag = (
                f'"{record.image_id}-{record.revision}'
                f'-{max_side}"'
            )
            cache_control = (
                THUMBNAIL_CACHE_CONTROL
                if requested_revision is not None
                else "private, no-cache"
            )
            if self._matches_etag(etag):
                self._not_modified(
                    etag,
                    cache_control,
                )
                return
            self._file(
                self.catalog.thumbnail(
                    image_id,
                    max_side,
                    expected_revision=record.revision,
                ),
                "image/webp",
                cache_control=cache_control,
                etag=etag,
            )
            return
        if len(parts) == 4 and parts[3] == "generation-data":
            if target.query:
                raise InvalidImageRequest(
                    "generation-data does not accept query parameters"
                )
            record = self.catalog.get(image_id)
            self._json(
                HTTPStatus.OK,
                self.catalog.generation_data(
                    image_id, expected_revision=record.revision,
                ),
                cache_control="private, no-cache",
                etag=f'"generation-{image_id}-{record.revision}"',
            )
            return
        self._error(
            HTTPStatus.NOT_FOUND,
            "not_found",
            "endpoint not found",
        )

    def _post_image_description(self, content_type: Any, raw: Any) -> None:
        if not self.description_gate.acquire(blocking=False):
            self._error(
                HTTPStatus.CONFLICT,
                "description_busy",
                "another image description is already running",
            )
            return
        try:
            result = self.image_describer(raw, content_type)
        except InvalidImageDescription as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_image",
                str(exc),
            )
            return
        except Exception:
            logger.exception("image description failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "description_failed",
                "The vision-language model could not describe the image",
            )
            return
        finally:
            self.description_gate.release()
        self._json(HTTPStatus.OK, result.as_json())
        return

    def _post_bulk_delete(self, payload: Any) -> None:
        self._delete_images(payload)
        return

    def _post_archive(self, payload: Any) -> None:
        self._archive_images(payload)
        return

    def _delete_image(self, parts: Any) -> None:
        try:
            record = self.catalog.delete(parts[2])
            self.favorites.remove(record.image_id)
            self.events.publish(
                "images",
                {
                    "outputs": [],
                    "count": 0,
                    "deleted": [record.image_id],
                },
            )
            self._headers(
                HTTPStatus.NO_CONTENT,
                "application/json",
                0,
            )
        except ImageNotFoundError as exc:
            self._error(
                HTTPStatus.NOT_FOUND,
                "image_not_found",
                str(exc),
            )
        except OSError as exc:
            logger.exception("image deletion failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "io_error",
                str(exc),
            )

    def _describe_catalog_image(
        self,
        image_id: str,
        raw_query: str,
    ) -> None:
        """Describe an image the service already stores.

        The bytes are on local disk, so re-uploading them from the
        browser would only cost bandwidth and a second decode.
        """
        if raw_query:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "this endpoint does not accept query parameters",
            )
            return
        if _deployment_active(
            self.deployment_marker,
            self.deployment_journal,
        ):
            self._error(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "service_unavailable",
                "GPU requests are paused during deployment",
            )
            return
        try:
            record = self.catalog.get(image_id)
        except ImageNotFoundError as exc:
            self._error(
                HTTPStatus.NOT_FOUND,
                "image_not_found",
                str(exc),
            )
            return
        content_type = IMAGE_DESCRIPTION_FORMATS.get(
            record.image_format
        )
        if content_type is None:
            self._error(
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                "unsupported_media_type",
                f"{record.image_format} images cannot be described",
            )
            return
        if record.size > MAX_IMAGE_DESCRIPTION_BYTES:
            self._error(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                "request_too_large",
                "image must be at most "
                f"{MAX_IMAGE_DESCRIPTION_BYTES} bytes",
            )
            return
        if not self.description_gate.acquire(blocking=False):
            self._error(
                HTTPStatus.CONFLICT,
                "description_busy",
                "another image description is already running",
            )
            return
        try:
            raw = record.path.read_bytes()
            result = self.image_describer(raw, content_type)
        except OSError as exc:
            logger.exception("catalog image could not be read")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "io_error",
                str(exc),
            )
            return
        except InvalidImageDescription as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_image",
                str(exc),
            )
            return
        except Exception:
            logger.exception("image description failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "description_failed",
                "The vision-language model could not describe the image",
            )
            return
        finally:
            self.description_gate.release()
        self._json(HTTPStatus.OK, result.as_json())

    def _requested_image_ids(self, payload: object) -> list[str]:
        if not isinstance(payload, dict):
            raise InvalidImageRequest(
                "request body must be a JSON object"
            )
        unknown = set(payload) - {"ids"}
        if unknown:
            raise InvalidImageRequest(
                f"unknown request field: {sorted(unknown)[0]}"
            )
        ids = payload.get("ids")
        if not isinstance(ids, list) or not ids:
            raise InvalidImageRequest(
                "ids must be a non-empty list of image IDs"
            )
        if len(ids) > MAX_BULK_IMAGE_IDS:
            raise InvalidImageRequest(
                f"ids must hold at most {MAX_BULK_IMAGE_IDS} images"
            )
        seen: list[str] = []
        known: set[str] = set()
        for value in ids:
            if not isinstance(value, str) or not IMAGE_ID_PATTERN.fullmatch(
                value
            ):
                raise InvalidImageRequest("ids must be image IDs")
            if value not in known:
                known.add(value)
                seen.append(value)
        return seen

    def _delete_images(self, payload: object) -> None:
        try:
            image_ids = self._requested_image_ids(payload)
        except InvalidImageRequest as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                str(exc),
            )
            return
        deleted, missing, failed = self.catalog.delete_many(image_ids)
        if deleted or missing:
            # A mark for a file that is gone would otherwise keep
            # inflating the favourites count forever.
            self.favorites.discard_many([*deleted, *missing])
        if deleted:
            # One event for the whole selection keeps every open tab
            # from refreshing the grid once per removed image.
            self.events.publish(
                "images",
                {"outputs": [], "count": 0, "deleted": deleted},
            )
        self._json(
            HTTPStatus.OK,
            {
                "deleted": deleted,
                "missing": missing,
                "failed": failed,
            },
        )

    def _archive_images(self, payload: object) -> None:
        try:
            image_ids = self._requested_image_ids(payload)
        except InvalidImageRequest as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                str(exc),
            )
            return
        try:
            archive, packed, _skipped = _build_image_archive(
                self.catalog,
                image_ids,
            )
        except ArchiveTooLargeError as exc:
            self._error(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                "archive_too_large",
                str(exc),
            )
            return
        except ImageNotFoundError as exc:
            self._error(
                HTTPStatus.NOT_FOUND,
                "image_not_found",
                str(exc),
            )
            return
        except OSError as exc:
            logger.exception("image archive could not be written")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "io_error",
                str(exc),
            )
            return
        try:
            size = archive.stat().st_size
            filename = f"imago-images-{packed}.zip"
            self._headers(
                HTTPStatus.OK,
                "application/zip",
                size,
                disposition=(
                    "attachment; filename*=UTF-8''"
                    + quote(filename, safe="")
                ),
            )
            with archive.open("rb") as fh:
                shutil.copyfileobj(fh, self.wfile)
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        finally:
            archive.unlink(missing_ok=True)

    def _set_favorite(self, image_id: str, favorite: bool) -> None:
        try:
            record = self.catalog.get(image_id)
        except ImageNotFoundError as exc:
            self._error(
                HTTPStatus.NOT_FOUND,
                "image_not_found",
                str(exc),
            )
            return
        try:
            if favorite:
                self.favorites.add(record.image_id, record.relative_path)
            else:
                self.favorites.remove(record.image_id)
        except OSError as exc:
            logger.exception("favorite update failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "io_error",
                str(exc),
            )
            return
        self._json(
            HTTPStatus.OK,
            {
                "image": record.as_json(favorite=favorite),
                "favorites": self.favorites.count(),
            },
        )
