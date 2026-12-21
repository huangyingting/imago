"""HTTP API routes. Submitted jobs: listing, submission, promotion, previews, and cancellation."""

from __future__ import annotations

import sqlite3
from contextlib import nullcontext
from http import HTTPStatus
from typing import Any

from ..http_api import DEFAULT_PAGE_SIZE, InvalidImageRequest, logger
from ..jobs import (
    InvalidJobRequest,
    JobNotCancellableError,
    JobNotFoundError,
    SubmittedJobSchemaError,
)
from ..output_paths import comparison_run_id_from_subdir


class JobRoutes:
    """Submitted jobs: listing, submission, promotion, previews, and cancellation."""

    def _get_jobs(self, target: Any, parts: list[str]) -> None:
        if self.submitted_jobs is None:
            self._error(
                HTTPStatus.NOT_FOUND,
                "not_found",
                "endpoint not found",
            )
            return
        query = self._query(
            target.query,
            {"limit", "cursor"},
        )
        try:
            limit = int(
                query.get("limit", DEFAULT_PAGE_SIZE)
            )
        except ValueError as exc:
            raise InvalidImageRequest(
                "limit must be an integer"
            ) from exc
        try:
            jobs, next_cursor = self.submitted_jobs.list_recent_json(
                limit=limit,
                cursor=query.get("cursor"),
            )
        except InvalidJobRequest as exc:
            raise InvalidImageRequest(str(exc)) from exc
        self._json(
            HTTPStatus.OK,
            {
                "jobs": jobs,
                "counts": self.submitted_jobs.counts(),
                "next_cursor": next_cursor,
            },
        )
        return

    def _get_job_program(self, target: Any, parts: list[str]) -> None:
        if target.query or self.submitted_jobs is None or self.job_config is None:
            self._error(HTTPStatus.BAD_REQUEST if target.query else HTTPStatus.NOT_FOUND, "invalid_request" if target.query else "not_found", "job program unavailable")
            return
        from ..planning import resolve_execution_plan
        job = self.submitted_jobs.get(parts[2])
        if job.config_snapshot is None:
            self._error(HTTPStatus.NOT_FOUND, "not_found", "job program unavailable")
            return
        self._json(HTTPStatus.OK, {"program": resolve_execution_plan(job.render_config(self.job_config)).as_json()})
        return

    def _get_job(self, target: Any, parts: list[str]) -> None:
        if target.query:
            raise InvalidImageRequest(
                "job status does not accept query parameters"
            )
        if self.submitted_jobs is None:
            self._error(
                HTTPStatus.NOT_FOUND,
                "not_found",
                "endpoint not found",
            )
            return
        self._json(
            HTTPStatus.OK,
            {"job": self.submitted_jobs.get(parts[2]).as_json()},
        )
        return

    def _post_jobs(self, payload: Any) -> None:
        try:
            if not isinstance(payload, dict):
                raise InvalidJobRequest(
                    "request body must be a JSON object"
                )
            # Default selection/updates and submitted-job snapshots
            # share one lock, so a job sees one complete recipe.
            identity_guard = (
                self.identity_references.submission_guard()
                if (
                    self.identity_references is not None
                    and (
                        payload.get("identity") is not None
                        or payload.get("control") is not None
                        or payload.get("style_reference") is not None
                        or payload.get("edit") is not None
                    )
                )
                else nullcontext()
            )
            with self.api._defaults_lock, identity_guard:
                default_output = (
                    self.recipes.default_output()
                    if self.job_config is not None
                    else None
                )
                job = self.submitted_jobs.submit(
                    payload,
                    self.job_config,
                    (
                        self.identity_references.resolve
                        if self.identity_references is not None
                        else None
                    ),
                    (
                        (
                            default_output.get("subdir", ""),
                            default_output.get("format"),
                        )
                        if default_output is not None
                        else None
                    ),
                )
        except InvalidJobRequest as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_job",
                str(exc),
            )
            return
        except (
            OSError,
            sqlite3.DatabaseError,
            SubmittedJobSchemaError,
        ):
            logger.exception("submitted-job creation failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "job_store_error",
                "submitted-job state is unavailable",
            )
            return
        self._json(
            HTTPStatus.ACCEPTED,
            {"job": job.as_json()},
        )

    def _post_promote(self, parts: Any, payload: Any) -> None:
        try:
            if not isinstance(payload, dict) or set(payload) - {"enhancement"}:
                raise InvalidJobRequest("promotion accepts only enhancement")
            original = self.submitted_jobs.get(parts[2])
            if not original.config_snapshot or not original.config_snapshot.get("draft") or original.state != "succeeded":
                raise InvalidJobRequest("promotion requires a succeeded draft job")
            request = {"prompt": original.prompt, "promote": original.job_id,
                       "params": {"seed": original.config_snapshot["seed"]}}
            if "enhancement" in payload:
                request["enhancement"] = payload["enhancement"]
            with self.api._defaults_lock:
                output = self.recipes.default_output()
                job = self.submitted_jobs.submit(
                    request,
                    self.job_config,
                    default_output=(
                        output["subdir"],
                        output.get("format"),
                    ),
                )
        except JobNotFoundError:
            self._error(HTTPStatus.NOT_FOUND, "job_not_found", "submitted job not found")
            return
        except InvalidJobRequest as exc:
            self._error(HTTPStatus.BAD_REQUEST, "invalid_job", str(exc))
            return
        self._json(HTTPStatus.ACCEPTED, {"job": job.as_json()})
        return

    def _post_generation_preview(self, is_program_preview: Any, payload: Any) -> None:
        try:
            if not isinstance(payload, dict):
                raise InvalidJobRequest("request body must be a JSON object")
            with self.api._defaults_lock:
                output = self.recipes.default_output()
                if is_program_preview and not payload.get("prompt"):
                    payload = {**payload, "prompt": "program preview"}
                preview = self.submitted_jobs.preview(
                    payload, self.job_config,
                    self.identity_references.resolve if self.identity_references is not None else None,
                    (output.get("subdir", ""), output.get("format")),
                )
        except InvalidJobRequest as exc:
            self._error(HTTPStatus.BAD_REQUEST, "invalid_job", str(exc))
            return
        self._json(HTTPStatus.OK, preview)
        return

    def _cancel_job(self, job_id: str, raw_query: str) -> None:
        if self.submitted_jobs is None:
            self._error(
                HTTPStatus.NOT_FOUND,
                "not_found",
                "endpoint not found",
            )
            return
        if raw_query:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "job cancellation does not accept query parameters",
            )
            return
        try:
            job = self.submitted_jobs.get(job_id)
            if job.state == "running":
                if not self.runtime.request_cancel(job_id):
                    self._error(HTTPStatus.CONFLICT, "job_not_cancellable", "job is not active in this worker")
                    return
                if not self.submitted_jobs.request_cancel(job_id):
                    self.runtime.clear_cancel(job_id)
                    self._error(HTTPStatus.CONFLICT, "job_not_cancellable", "job is not active in this worker")
                    return
                self._json(HTTPStatus.ACCEPTED, {"cancelling": True})
                return
            self.submitted_jobs.cancel(job_id)
        except JobNotFoundError as exc:
            self._error(
                HTTPStatus.NOT_FOUND,
                "job_not_found",
                str(exc),
            )
            return
        except JobNotCancellableError as exc:
            self._error(
                HTTPStatus.CONFLICT,
                "job_not_cancellable",
                str(exc),
            )
            return
        self._headers(HTTPStatus.NO_CONTENT, "application/json", 0)

    def _clear_queued_jobs(self, raw_query: str) -> None:
        if self.submitted_jobs is None:
            self._error(
                HTTPStatus.NOT_FOUND,
                "not_found",
                "endpoint not found",
            )
            return
        try:
            query = self._query(raw_query, {"state"})
        except InvalidImageRequest as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                str(exc),
            )
            return
        # Clearing the backlog is destructive, so the caller has to
        # name the state it means to drop instead of relying on a
        # bare DELETE on the collection.
        if query.get("state") != "queued":
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "clearing jobs requires state=queued",
            )
            return
        cancelled = self.submitted_jobs.cancel_queued_jobs()
        cleared = len(cancelled)
        counts = self.submitted_jobs.counts()
        if cleared:
            comparison_ids = sorted(
                {
                    run_id
                    for job in cancelled
                    if (
                        run_id := comparison_run_id_from_subdir(
                            job.output_subdir
                        )
                    )
                    is not None
                }
            )
            self.events.publish(
                "jobs",
                {
                    "event": "cleared",
                    "cleared": cleared,
                    "counts": counts,
                    "comparison_ids": comparison_ids,
                },
            )
            self.api._prune_comparison_runs()
        self._json(
            HTTPStatus.OK,
            {"cleared": cleared, "counts": counts},
        )
