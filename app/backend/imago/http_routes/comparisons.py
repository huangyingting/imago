"""HTTP API routes. Model and LoRA comparison runs."""

from __future__ import annotations

import json
from http import HTTPStatus
from typing import Any

from ..comparisons import (
    InvalidComparisonRequest,
    attach_job_ids,
    plan_comparison,
    preview_comparison,
)
from ..comparison_runs import (
    comparison_export_json,
    comparison_export_markdown,
    comparison_review_summary,
)
from ..image_catalog import InvalidImageRequest


class ComparisonRoutes:
    """Model and LoRA comparison runs."""

    def _get_comparisons_options(self, target: Any, parts: list[str]) -> None:
        if target.query:
            raise InvalidImageRequest(
                "comparison options does not accept query parameters"
            )
        options = self.api.defaults_service.comparison_options()
        self._json(HTTPStatus.OK, {"options": options}, revalidate=True)

    def _get_comparisons(self, target: Any, parts: list[str]) -> None:
        limit = self._limit(self._query(target.query, {"limit"}), 20)
        runs = self.comparisons.list_recent(limit)
        reviews = self.comparisons.reviews([run["id"] for run in runs])
        self._json(
            HTTPStatus.OK,
            {
                "runs": [
                    self.api.run_service.comparison_run_payload(
                        run,
                        include_cases=False,
                        review=reviews[run["id"]],
                    )
                    for run in runs
                ],
            },
        )

    def _get_comparison_export(self, target: Any, parts: list[str]) -> None:
        query = self._query(target.query, {"format"})
        export_format = query.get("format")
        if export_format not in {"json", "markdown"}:
            raise InvalidImageRequest(
                "comparison export format must be json or "
                "markdown"
            )
        run = self.comparisons.get(parts[2])
        payload = self.api.run_service.comparison_run_payload(
            run,
            include_cases=True,
        )
        review = payload.pop("review")
        payload.pop("review_summary", None)
        if export_format == "json":
            raw = json.dumps(
                comparison_export_json(payload, review),
                allow_nan=False,
                ensure_ascii=False,
                indent=2,
            ).encode()
            content_type = "application/json; charset=utf-8"
            extension = "json"
        else:
            raw = comparison_export_markdown(
                payload,
                review,
            ).encode()
            content_type = "text/markdown; charset=utf-8"
            extension = "md"
        self._headers(
            HTTPStatus.OK,
            content_type,
            len(raw),
            disposition=(
                "attachment; filename="
                f'"comparison-{parts[2]}.{extension}"'
            ),
        )
        self.wfile.write(raw)

    def _get_comparison(self, target: Any, parts: list[str]) -> None:
        if target.query:
            raise InvalidImageRequest(
                "comparison detail does not accept query parameters"
            )
        run = self.comparisons.get(parts[2])
        self._json(
            HTTPStatus.OK,
            {
                "run": self.api.run_service.comparison_run_payload(
                    run,
                    include_cases=True,
                )
            },
        )

    def _post_comparisons(self, payload: Any) -> None:
        base_config = self.api.defaults_service.config_snapshot()
        plan, requests = plan_comparison(payload, base_config)
        run, _jobs = self.comparisons.submit(
            self.submitted_jobs, requests, base_config,
            run_id=None,
            mutate=lambda _run, staged: attach_job_ids(plan, [job.job_id for job in staged]),
            allow_reserved_output=True,
            allow_comparison_trigger_omissions=True,
        )
        self.api.run_service.prune_comparison_runs()
        self._json(
            HTTPStatus.ACCEPTED,
            {
                "run": self.api.run_service.comparison_run_payload(
                    run,
                    include_cases=True,
                )
            },
        )

    def _post_comparison_preview(self, payload: Any) -> None:
        preview = preview_comparison(payload, self.api.defaults_service.config_snapshot())
        self._json(
            HTTPStatus.OK,
            {"preview": preview},
        )

    def _put_comparison_review(self, parts: Any, payload: Any) -> None:
        run = self.comparisons.get(parts[2])
        review = self.comparisons.save_review(parts[2], payload)
        self._json(
            HTTPStatus.OK,
            {
                "review": review,
                "review_summary": comparison_review_summary(
                    review,
                    len(run["cases"]),
                ),
            },
        )

    def _put_comparison(self, parts: Any, payload: Any) -> None:
        if (
            not isinstance(payload, dict)
            or set(payload) != {"name"}
        ):
            raise InvalidComparisonRequest(
                "comparison update requires only a name"
            )
        run = self.comparisons.rename(
            parts[2],
            payload["name"],
        )
        self._json(
            HTTPStatus.OK,
            {
                "run": self.api.run_service.comparison_run_payload(
                    run,
                    include_cases=True,
                )
            },
        )

    def _delete_comparison(self, parts: Any, target: Any) -> None:
        if target.query:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "comparison deletion does not accept query parameters",
            )
            return
        if not self.api.run_service.delete_run(
            self.comparisons, parts[2], cancel_queued=False,
            after_delete=self.api.run_service.delete_comparison_output,
        ):
            self._error(
                HTTPStatus.CONFLICT,
                "comparison_active",
                "an active comparison cannot be deleted",
            )
            return
        self._headers(
            HTTPStatus.NO_CONTENT,
            "application/json",
            0,
        )
