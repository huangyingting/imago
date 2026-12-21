"""HTTP API routes. Model and LoRA comparison runs."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from http import HTTPStatus
from typing import Any

from ..comparisons import (
    ComparisonNotFoundError,
    ComparisonReviewConflictError,
    InvalidComparisonRequest,
    attach_job_ids,
    comparison_export_json,
    comparison_export_markdown,
    comparison_review_summary,
    plan_comparison,
    preview_comparison,
)
from ..http_api import InvalidImageRequest, logger
from ..jobs import InvalidJobRequest, JobNotFoundError, SubmittedJobSchemaError


class ComparisonRoutes:
    """Model and LoRA comparison runs."""

    def _get_comparisons(self, target: Any, parts: list[str]) -> None:
        if self.submitted_jobs is None or self.job_config is None:
            self._error(
                HTTPStatus.NOT_FOUND,
                "not_found",
                "comparison generation is not enabled",
            )
            return
        query = self._query(target.query, {"limit"})
        try:
            limit = int(query.get("limit", 20))
            runs = self.comparisons.list_recent(limit)
            with self.api._defaults_lock:
                snapshot = replace(self.job_config, loras=list(self.job_config.loras))
            options = self.api._comparison_options_for(snapshot)
        except (InvalidComparisonRequest, ValueError) as exc:
            raise InvalidImageRequest(str(exc)) from exc
        except (OSError, sqlite3.DatabaseError):
            logger.exception("comparison listing failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "comparison_store_error",
                "comparison history is unavailable",
            )
            return
        self._json(
            HTTPStatus.OK,
            {
                "options": options,
                "runs": [
                    self.api._comparison_run_payload(
                        run,
                        include_cases=False,
                    )
                    for run in runs
                ],
            },
        )
        return

    def _get_comparison_export(self, target: Any, parts: list[str]) -> None:
        if self.submitted_jobs is None or self.job_config is None:
            self._error(
                HTTPStatus.NOT_FOUND,
                "not_found",
                "comparison generation is not enabled",
            )
            return
        query = self._query(target.query, {"format"})
        export_format = query.get("format")
        if export_format not in {"json", "markdown"}:
            raise InvalidImageRequest(
                "comparison export format must be json or "
                "markdown"
            )
        try:
            run = self.comparisons.get(parts[2])
            payload = self.api._comparison_run_payload(
                run,
                include_cases=True,
            )
        except ComparisonNotFoundError as exc:
            self._error(
                HTTPStatus.NOT_FOUND,
                "comparison_not_found",
                str(exc.args[0]),
            )
            return
        except (OSError, sqlite3.DatabaseError):
            logger.exception("comparison export failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "comparison_store_error",
                "comparison export is unavailable",
            )
            return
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
        return

    def _get_comparison(self, target: Any, parts: list[str]) -> None:
        if target.query:
            raise InvalidImageRequest(
                "comparison detail does not accept query parameters"
            )
        if self.submitted_jobs is None or self.job_config is None:
            self._error(
                HTTPStatus.NOT_FOUND,
                "not_found",
                "comparison generation is not enabled",
            )
            return
        try:
            run = self.comparisons.get(parts[2])
        except ComparisonNotFoundError as exc:
            self._error(
                HTTPStatus.NOT_FOUND,
                "comparison_not_found",
                str(exc.args[0]),
            )
            return
        except (OSError, sqlite3.DatabaseError):
            logger.exception("comparison lookup failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "comparison_store_error",
                "comparison history is unavailable",
            )
            return
        self._json(
            HTTPStatus.OK,
            {
                "run": self.api._comparison_run_payload(
                    run,
                    include_cases=True,
                )
            },
        )
        return

    def _post_comparisons(self, payload: Any) -> None:
        run: dict[str, Any] | None = None
        try:
            with self.api._defaults_lock:
                plan, requests = plan_comparison(
                    payload,
                    self.job_config,
                )

                def persist_plan(
                    staged: Any,
                    transaction: sqlite3.Connection,
                ) -> None:
                    nonlocal run
                    run = self.comparisons.create(
                        attach_job_ids(
                            plan,
                            [job.job_id for job in staged],
                        ),
                        connection=transaction,
                    )

                self.submitted_jobs.submit_many(
                    requests,
                    self.job_config,
                    before_commit=persist_plan,
                    allow_reserved_output=True,
                    allow_comparison_trigger_omissions=True,
                )
        except (InvalidComparisonRequest, InvalidJobRequest) as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_comparison",
                str(exc),
            )
            return
        except (
            OSError,
            sqlite3.DatabaseError,
            SubmittedJobSchemaError,
        ):
            logger.exception("comparison creation failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "comparison_store_error",
                "comparison run could not be created",
            )
            return
        if run is None:
            raise RuntimeError(
                "comparison plan was not persisted"
            )
        self.api._prune_comparison_runs()
        self._json(
            HTTPStatus.ACCEPTED,
            {
                "run": self.api._comparison_run_payload(
                    run,
                    include_cases=True,
                )
            },
        )
        return

    def _post_comparison_preview(self, payload: Any) -> None:
        try:
            with self.api._defaults_lock:
                preview = preview_comparison(payload, self.job_config)
        except (InvalidComparisonRequest, InvalidJobRequest) as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_comparison",
                str(exc),
            )
            return
        self._json(
            HTTPStatus.OK,
            {"preview": preview},
        )
        return

    def _put_comparison_review(self, parts: Any, payload: Any) -> None:
        try:
            run = self.comparisons.get(parts[2])
            review = self.comparisons.save_review(parts[2], payload)
        except ComparisonNotFoundError as exc:
            self._error(
                HTTPStatus.NOT_FOUND,
                "comparison_not_found",
                str(exc.args[0]),
            )
        except ComparisonReviewConflictError as exc:
            self._error(
                HTTPStatus.CONFLICT,
                "comparison_review_conflict",
                str(exc),
            )
        except InvalidComparisonRequest as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_comparison_review",
                str(exc),
            )
        except (OSError, sqlite3.DatabaseError):
            logger.exception("comparison review update failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "comparison_store_error",
                "comparison review could not be saved",
            )
        else:
            self._json(
                HTTPStatus.OK,
                {
                    "review": review,
                    "review_summary": comparison_review_summary(
                        review,
                        len(run.get("cases", [])),
                    ),
                },
            )
        return

    def _put_comparison(self, parts: Any, payload: Any) -> None:
        try:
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
        except ComparisonNotFoundError as exc:
            self._error(
                HTTPStatus.NOT_FOUND,
                "comparison_not_found",
                str(exc.args[0]),
            )
        except InvalidComparisonRequest as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_comparison",
                str(exc),
            )
        except (OSError, sqlite3.DatabaseError):
            logger.exception("comparison update failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "comparison_store_error",
                "comparison history is unavailable",
            )
        else:
            self._json(
                HTTPStatus.OK,
                {
                    "run": self.api._comparison_run_payload(
                        run,
                        include_cases=True,
                    )
                },
            )
        return

    def _delete_comparison(self, parts: Any, target: Any) -> None:
        if target.query:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "comparison deletion does not accept query parameters",
            )
            return
        if self.submitted_jobs is None or self.job_config is None:
            self._error(
                HTTPStatus.NOT_FOUND,
                "not_found",
                "comparison generation is not enabled",
            )
            return
        with self.api._comparison_delete_lock:
            try:
                run = self.comparisons.get(parts[2])
            except ComparisonNotFoundError as exc:
                self._error(
                    HTTPStatus.NOT_FOUND,
                    "comparison_not_found",
                    str(exc.args[0]),
                )
                return
            try:
                active = []
                for case in run["cases"]:
                    for variant in case["variants"]:
                        job_id = variant.get("job_id")
                        if not isinstance(job_id, str):
                            continue
                        try:
                            job = self.submitted_jobs.get(job_id)
                        except JobNotFoundError:
                            continue
                        if job.state in {"queued", "running"}:
                            active.append(job_id)
                if active:
                    self._error(
                        HTTPStatus.CONFLICT,
                        "comparison_active",
                        "an active comparison cannot be deleted",
                    )
                    return
                self.api._delete_comparison_output(parts[2])
                self.comparisons.delete(parts[2])
                self.catalog.invalidate()
            except (OSError, sqlite3.DatabaseError):
                logger.exception("comparison deletion failed")
                self._error(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    "comparison_store_error",
                    "comparison could not be deleted",
                )
                return
        self._headers(
            HTTPStatus.NO_CONTENT,
            "application/json",
            0,
        )
        return
