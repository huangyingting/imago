"""HTTP API routes. Submitted jobs: listing, submission, promotion, previews, and cancellation."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any

from ..image_catalog import DEFAULT_PAGE_SIZE, InvalidImageRequest
from ..jobs import promotion_request
from ..job_requests import InvalidJobRequest
from ..limits import MAX_BATCH_JOBS
from ..output_paths import (
    comparison_run_id_from_subdir,
    edit_session_id_from_subdir,
    workflow_run_id_from_subdir,
)
from ..planning import resolve_execution_plan


class JobRoutes:
    """Submitted jobs: listing, submission, promotion, previews, and cancellation."""

    def _get_jobs(self, target: Any, parts: list[str]) -> None:
        query = self._query(
            target.query,
            {"limit", "cursor"},
        )
        limit = self._limit(query, DEFAULT_PAGE_SIZE)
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
        if target.query:
            self._error(HTTPStatus.BAD_REQUEST, "invalid_request", "job program unavailable")
            return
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
        self._json(
            HTTPStatus.OK,
            {"job": self.submitted_jobs.get(parts[2]).as_json()},
        )
        return

    def _post_jobs(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            raise InvalidJobRequest(
                "request body must be a JSON object"
            )
        guard, resolver = self._submission_context(payload.get("references") is not None)
        # Default selection/updates and submitted-job snapshots
        # share one lock, so a job sees one complete recipe.
        with self.api.defaults_service.lock, guard:
            default_output = (
                self.recipes.default_output()
                if self.job_config is not None
                else None
            )
            job = self.submitted_jobs.submit(
                payload,
                self.job_config,
                resolver,
                (
                    (
                        default_output["subdir"],
                        default_output.get("format"),
                    )
                    if default_output is not None
                    else None
                ),
            )
        self._json(
            HTTPStatus.ACCEPTED,
            {"job": job.as_json()},
        )

    def _post_jobs_batch(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            raise InvalidJobRequest("request body must be a JSON object")
        has_job = "job" in payload or "repeat" in payload
        has_items = "items" in payload
        if has_job and has_items:
            raise InvalidJobRequest(
                "batch request must supply either job/repeat or items, not both"
            )
        if has_job:
            unknown = set(payload) - {"job", "repeat"}
            if unknown:
                raise InvalidJobRequest(
                    f"unknown batch field: {sorted(unknown)[0]}"
                )
            job_payload = payload.get("job")
            if not isinstance(job_payload, dict):
                raise InvalidJobRequest("job must be a JSON object")
            repeat = payload.get("repeat", 1)
            if (
                isinstance(repeat, bool)
                or not isinstance(repeat, int)
                or repeat < 1
                or repeat > MAX_BATCH_JOBS
            ):
                raise InvalidJobRequest(
                    f"repeat must be an integer between 1 and {MAX_BATCH_JOBS}"
                )
            if repeat > 1 and isinstance(job_payload.get("params"), dict):
                job_payload = {
                    **job_payload,
                    "params": {**job_payload["params"], "seed": "random"},
                }
            elif repeat > 1 and "params" not in job_payload:
                job_payload = {**job_payload, "params": {"seed": "random"}}
            requests: list[object] = [job_payload for _ in range(repeat)]
            allow_partial = False
        elif has_items:
            unknown = set(payload) - {"items"}
            if unknown:
                raise InvalidJobRequest(
                    f"unknown batch field: {sorted(unknown)[0]}"
                )
            items = payload.get("items")
            if not isinstance(items, list) or not items:
                raise InvalidJobRequest("items must be a non-empty list")
            if len(items) > MAX_BATCH_JOBS:
                raise InvalidJobRequest(
                    f"at most {MAX_BATCH_JOBS} items may be submitted in one batch"
                )
            requests = items
            allow_partial = True
        else:
            raise InvalidJobRequest("batch request must supply job or items")

        references_used = any(
            isinstance(item, dict) and item.get("references") is not None
            for item in requests
        )
        guard, resolver = self._submission_context(references_used)
        with self.api.defaults_service.lock, guard:
            default_output = (
                self.recipes.default_output()
                if self.job_config is not None
                else None
            )
            jobs, errors = self.submitted_jobs.submit_batch(
                requests,
                self.job_config,
                resolver,
                (
                    (
                        default_output["subdir"],
                        default_output.get("format"),
                    )
                    if default_output is not None
                    else None
                ),
                allow_partial=allow_partial,
            )
        if not jobs:
            self._json(
                HTTPStatus.BAD_REQUEST,
                {
                    "error": {
                        "code": "invalid_job",
                        "message": (
                            errors[0]["message"]
                            if errors
                            else "no valid jobs in batch"
                        ),
                    },
                    "jobs": [],
                    "errors": errors,
                },
            )
            return
        self._json(
            HTTPStatus.ACCEPTED,
            {
                "jobs": [job.as_json() for job in jobs],
                "errors": errors,
            },
        )

    def _post_promote(self, parts: Any, payload: Any) -> None:
        if not isinstance(payload, dict) or set(payload) - {"enhancement"}:
            raise InvalidJobRequest("promotion accepts only enhancement")
        request = promotion_request(self.submitted_jobs.get(parts[2]), enhancement=payload.get("enhancement"))
        with self.api.defaults_service.lock:
            output = self.recipes.default_output()
            job = self.submitted_jobs.submit(
                request,
                self.job_config,
                default_output=(
                    output["subdir"],
                    output.get("format"),
                ),
            )
        self._json(HTTPStatus.ACCEPTED, {"job": job.as_json()})

    def _post_generation_preview(self, is_program_preview: Any, payload: Any) -> None:
        if not isinstance(payload, dict):
            raise InvalidJobRequest("request body must be a JSON object")
        with self.api.defaults_service.lock:
            output = self.recipes.default_output()
            if is_program_preview and not payload.get("prompt"):
                payload = {**payload, "prompt": "program preview"}
            preview = self.submitted_jobs.preview(
                payload, self.job_config,
                self.identity_references.resolve if self.identity_references is not None else None,
                (output.get("subdir", ""), output.get("format")),
            )
        self._json(HTTPStatus.OK, preview)
        return

    def _cancel_job(self, job_id: str, raw_query: str) -> None:
        if raw_query:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "job cancellation does not accept query parameters",
            )
            return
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
        self._headers(HTTPStatus.NO_CONTENT, "application/json", 0)

    def _clear_queued_jobs(self, raw_query: str) -> None:
        query = self._query(raw_query, {"state"})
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
            workflow_run_ids = sorted(
                {
                    run_id
                    for job in cancelled
                    if (
                        run_id := workflow_run_id_from_subdir(
                            job.output_subdir
                        )
                    )
                    is not None
                }
            )
            edit_session_ids = sorted(
                {
                    session_id
                    for job in cancelled
                    if (
                        session_id := edit_session_id_from_subdir(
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
                    "workflow_run_ids": workflow_run_ids,
                    "edit_session_ids": edit_session_ids,
                },
            )
            self.api.run_service.prune_comparison_runs()
        self._json(
            HTTPStatus.OK,
            {"cleared": cleared, "counts": counts},
        )
