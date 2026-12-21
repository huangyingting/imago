"""HTTP API routes. Anatomy defect labels for review datasets."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any

from ..http_api import _label_thumbnail_sources
from ..labels import DEFAULT_BATCH_SIZE, InvalidLabelRequest, Label, select_batch


class LabelRoutes:
    """Anatomy defect labels for review datasets."""

    def _get_labels(self, target: Any, parts: list[str]) -> None:
        if self.labels is None:
            self._error(
                HTTPStatus.NOT_FOUND,
                "not_found",
                "labelling is not enabled",
            )
            return
        recorded = self.labels.all()
        if target.path == "/v1/labels":
            if target.query:
                raise InvalidLabelRequest(
                    "labels does not accept query parameters"
                )
            self._json(
                HTTPStatus.OK,
                {
                    "labels": [
                        label.as_json()
                        for label in sorted(
                            recorded.values(),
                            key=lambda item: item.path,
                        )
                    ],
                    "summary": self.labels.summary(),
                },
            )
            return
        query = self._query(
            target.query,
            {"size", "include_labelled"},
        )
        try:
            size = int(query.get("size", DEFAULT_BATCH_SIZE))
        except ValueError as exc:
            raise InvalidLabelRequest(
                "size must be an integer"
            ) from exc
        include = query.get("include_labelled") == "true"
        records = self.catalog.snapshot()
        batch = select_batch(
            records,
            recorded,
            size=size,
            include_labelled=include,
        )
        remaining = sum(
            1
            for record in records
            if record.relative_path not in recorded
        )
        self._json(
            HTTPStatus.OK,
            {
                "images": [
                    dict(
                        record.as_json(),
                        verdict=(
                            recorded[record.relative_path].verdict
                            if record.relative_path in recorded
                            else None
                        ),
                    )
                    for record in batch
                ],
                "remaining": remaining,
                "total": len(records),
                "summary": self.labels.summary(),
            },
        )
        return

    def _post_labels(self, payload: Any) -> None:
        try:
            if not isinstance(payload, dict):
                raise InvalidLabelRequest(
                    "request body must be a JSON object"
                )
            entries = payload.get("labels")
            if not isinstance(entries, list):
                raise InvalidLabelRequest(
                    "labels must be a list"
                )
            staged: list[Label] = []
            for entry in entries:
                if not isinstance(entry, dict):
                    raise InvalidLabelRequest(
                        "each label must be a JSON object"
                    )
                path_value = entry.get("path")
                verdict = entry.get("verdict")
                if not isinstance(path_value, str):
                    raise InvalidLabelRequest(
                        "each label needs a path"
                    )
                if not isinstance(verdict, str):
                    raise InvalidLabelRequest(
                        "each label needs a verdict"
                    )
                note = entry.get("note", "")
                staged.append(
                    Label(
                        path=path_value,
                        verdict=verdict,
                        note=str(note) if note is not None else "",
                    )
                )
            staged = self.labels.validate(staged)
            thumbnails = _label_thumbnail_sources(self.catalog, staged)
            saved = self.labels.record(staged, thumbnails=thumbnails)
        except InvalidLabelRequest as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                str(exc),
            )
            return
        except OSError as exc:
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "label_store_unavailable",
                str(exc),
            )
            return
        self._json(
            HTTPStatus.OK,
            {
                "saved": saved,
                "captured": len(thumbnails),
                "summary": self.labels.summary(),
            },
        )
        return
