"""HTTP API routes. Uploaded identity and edit reference images."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qs

from ..image_catalog import InvalidImageRequest
from ..runtime_status import logger
from ..identity_references import InvalidIdentityReference


class ReferenceRoutes:
    """Uploaded identity and edit reference images."""

    def _get_identity_references(self, target: Any, parts: list[str]) -> None:
        if self.identity_references is None:
            self._error(
                HTTPStatus.NOT_FOUND,
                "not_found",
                "endpoint not found",
            )
            return
        if target.query:
            raise InvalidImageRequest(
                "identity references does not accept query parameters"
            )
        self._json(
            HTTPStatus.OK,
            {
                "references": [
                    reference.as_json()
                    for reference
                    in self.identity_references.list_recent()
                ],
            },
        )
        return

    def _get_identity_reference_thumbnail(self, target: Any, parts: list[str]) -> None:
        if self.identity_references is None or target.query:
            self._error(
                HTTPStatus.NOT_FOUND,
                "not_found",
                "identity reference not found",
            )
            return
        try:
            path = self.identity_references.thumbnail(parts[2])
        except InvalidIdentityReference:
            self._error(
                HTTPStatus.NOT_FOUND,
                "identity_reference_not_found",
                "identity reference not found",
            )
            return
        self._file(
            path,
            "image/webp",
            cache_control=(
                "private, max-age=31536000, immutable"
            ),
            etag=f'"{parts[2]}-thumbnail"',
        )
        return

    def _get_identity_reference(self, target: Any, parts: list[str]) -> None:
        if self.identity_references is None or target.query:
            self._error(
                HTTPStatus.NOT_FOUND,
                "not_found",
                "identity reference not found",
            )
            return
        try:
            path = self.identity_references.resolve(parts[2])
        except InvalidIdentityReference:
            self._error(
                HTTPStatus.NOT_FOUND,
                "identity_reference_not_found",
                "identity reference not found",
            )
            return
        self._file(
            path,
            "image/png",
            cache_control="private, max-age=31536000, immutable",
            etag=f'"{parts[2]}"',
        )
        return

    def _post_reference_upload(self, content_type: Any, is_edit_reference: Any, raw: Any, target: Any) -> None:
        try:
            if is_edit_reference:
                kind = parse_qs(target.query).get("kind", ["source"])
                if len(kind) != 1 or kind[0] not in {"source", "mask"}:
                    raise InvalidIdentityReference("edit upload kind must be source or mask")
                reference = self.identity_references.put_edit(raw, content_type, kind[0])
            else:
                reference = self.identity_references.put(raw, content_type)
        except InvalidIdentityReference as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_identity_reference",
                str(exc),
            )
            return
        except OSError:
            logger.exception("identity reference storage failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "identity_reference_store_error",
                "identity reference storage is unavailable",
            )
            return
        self._json(
            HTTPStatus.CREATED,
            {"reference": reference.as_json()},
        )
        return
