"""ASGI routes: submitted jobs listing, submission, batching, promotion, preview, and cancellation."""

from __future__ import annotations

from http import HTTPStatus

from starlette.responses import Response

from ...image_catalog import DEFAULT_PAGE_SIZE, InvalidImageRequest
from ...job_requests import InvalidJobRequest
from ...jobs import promotion_request
from ...limits import MAX_BATCH_JOBS
from ...output_paths import (
    comparison_run_id_from_subdir,
    edit_session_id_from_subdir,
    workflow_run_id_from_subdir,
)
from ...planning import resolve_execution_plan
from ..runtime import (
    ApiContext,
    ApiRoute,
    MAX_BATCH_JOB_REQUEST_BYTES,
    empty_response,
    error_response,
    json_response,
    parse_limit,
    parse_query,
)
from ..schemas import (
    CancelJobResponse,
    ClearQueuedJobsResponse,
    GenerationPreviewResponse,
    JobEnvelope,
    JobProgramResponse,
    JobsListResponse,
    PromoteJobRequest,
    SubmitJobRequest,
    SubmitJobsBatchRequest,
    SubmitJobsBatchResponse,
)

_JOB_SERVICES = ("submitted_jobs", "job_config")
_JOB_STORE_ERROR = ("job_store_error", "submitted-job state is unavailable")


def get_jobs(ctx: ApiContext) -> Response:
    query = parse_query(ctx.raw_query, {"limit", "cursor"})
    limit = parse_limit(query, DEFAULT_PAGE_SIZE)
    try:
        jobs, next_cursor = ctx.plane.submitted_jobs.list_recent_json(
            limit=limit,
            cursor=query.get("cursor"),
        )
    except InvalidJobRequest as exc:
        raise InvalidImageRequest(str(exc)) from exc
    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "jobs": jobs,
            "counts": ctx.plane.submitted_jobs.counts(),
            "next_cursor": next_cursor,
        },
    )


def get_job_program(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_request",
            "job program unavailable",
        )
    job = ctx.plane.submitted_jobs.get(ctx.parts[2])
    if job.config_snapshot is None:
        return error_response(
            HTTPStatus.NOT_FOUND,
            "not_found",
            "job program unavailable",
        )
    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "program": resolve_execution_plan(
                job.render_config(ctx.plane.job_config)
            ).as_json()
        },
    )


def get_job(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        raise InvalidImageRequest("job status does not accept query parameters")
    return json_response(
        ctx,
        HTTPStatus.OK,
        {"job": ctx.plane.submitted_jobs.get(ctx.parts[2]).as_json()},
    )


def post_jobs(ctx: ApiContext) -> Response:
    payload = ctx.body
    if not isinstance(payload, dict):
        raise InvalidJobRequest("request body must be a JSON object")
    guard, resolver = ctx.submission_context(payload.get("references") is not None)
    with ctx.defaults_service.lock, guard:
        default_output = (
            ctx.plane.recipes.default_output()
            if ctx.plane.job_config is not None
            else None
        )
        job = ctx.plane.submitted_jobs.submit(
            payload,
            ctx.plane.job_config,
            resolver,
            (
                (default_output["subdir"], default_output.get("format"))
                if default_output is not None
                else None
            ),
        )
    return json_response(ctx, HTTPStatus.ACCEPTED, {"job": job.as_json()})


def post_jobs_batch(ctx: ApiContext) -> Response:
    payload = ctx.body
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
            raise InvalidJobRequest(f"unknown batch field: {sorted(unknown)[0]}")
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
            raise InvalidJobRequest(f"unknown batch field: {sorted(unknown)[0]}")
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
    guard, resolver = ctx.submission_context(references_used)
    with ctx.defaults_service.lock, guard:
        default_output = (
            ctx.plane.recipes.default_output()
            if ctx.plane.job_config is not None
            else None
        )
        jobs, errors = ctx.plane.submitted_jobs.submit_batch(
            requests,
            ctx.plane.job_config,
            resolver,
            (
                (default_output["subdir"], default_output.get("format"))
                if default_output is not None
                else None
            ),
            allow_partial=allow_partial,
        )
    if not jobs:
        return json_response(
            ctx,
            HTTPStatus.BAD_REQUEST,
            {
                "error": {
                    "code": "invalid_job",
                    "message": (
                        errors[0]["message"] if errors else "no valid jobs in batch"
                    ),
                },
                "jobs": [],
                "errors": errors,
            },
            close_connection=True,
        )
    return json_response(
        ctx,
        HTTPStatus.ACCEPTED,
        {"jobs": [job.as_json() for job in jobs], "errors": errors},
    )


def post_promote(ctx: ApiContext) -> Response:
    payload = ctx.body
    if not isinstance(payload, dict) or set(payload) - {"enhancement"}:
        raise InvalidJobRequest("promotion accepts only enhancement")
    request = promotion_request(
        ctx.plane.submitted_jobs.get(ctx.parts[2]),
        enhancement=payload.get("enhancement"),
    )
    with ctx.defaults_service.lock:
        output = ctx.plane.recipes.default_output()
        job = ctx.plane.submitted_jobs.submit(
            request,
            ctx.plane.job_config,
            default_output=(output["subdir"], output.get("format")),
        )
    return json_response(ctx, HTTPStatus.ACCEPTED, {"job": job.as_json()})


def post_generation_preview(ctx: ApiContext) -> Response:
    payload = ctx.body
    if not isinstance(payload, dict):
        raise InvalidJobRequest("request body must be a JSON object")
    is_program_preview = ctx.path == "/v1/program/preview"
    with ctx.defaults_service.lock:
        output = ctx.plane.recipes.default_output()
        if is_program_preview and not payload.get("prompt"):
            payload = {**payload, "prompt": "program preview"}
        preview = ctx.plane.submitted_jobs.preview(
            payload,
            ctx.plane.job_config,
            (
                ctx.plane.identity_references.resolve
                if ctx.plane.identity_references is not None
                else None
            ),
            (output.get("subdir", ""), output.get("format")),
        )
    return json_response(ctx, HTTPStatus.OK, preview)


def delete_job(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_request",
            "job cancellation does not accept query parameters",
        )
    job_id = ctx.parts[2]
    job = ctx.plane.submitted_jobs.get(job_id)
    if job.state == "running":
        if not ctx.plane.status.request_cancel(job_id):
            return error_response(
                HTTPStatus.CONFLICT,
                "job_not_cancellable",
                "job is not active in this worker",
            )
        if not ctx.plane.submitted_jobs.request_cancel(job_id):
            ctx.plane.status.clear_cancel(job_id)
            return error_response(
                HTTPStatus.CONFLICT,
                "job_not_cancellable",
                "job is not active in this worker",
            )
        return json_response(ctx, HTTPStatus.ACCEPTED, {"cancelling": True})
    ctx.plane.submitted_jobs.cancel(job_id)
    return empty_response(HTTPStatus.NO_CONTENT)


def delete_queued_jobs(ctx: ApiContext) -> Response:
    query = parse_query(ctx.raw_query, {"state"})
    if query.get("state") != "queued":
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_request",
            "clearing jobs requires state=queued",
        )
    cancelled = ctx.plane.submitted_jobs.cancel_queued_jobs()
    cleared = len(cancelled)
    counts = ctx.plane.submitted_jobs.counts()
    if cleared:
        comparison_ids = sorted(
            {
                run_id
                for job in cancelled
                if (run_id := comparison_run_id_from_subdir(job.output_subdir))
                is not None
            }
        )
        workflow_run_ids = sorted(
            {
                run_id
                for job in cancelled
                if (run_id := workflow_run_id_from_subdir(job.output_subdir))
                is not None
            }
        )
        edit_session_ids = sorted(
            {
                session_id
                for job in cancelled
                if (session_id := edit_session_id_from_subdir(job.output_subdir))
                is not None
            }
        )
        ctx.plane.events.publish(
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
        ctx.run_service.prune_comparison_runs()
    return json_response(
        ctx,
        HTTPStatus.OK,
        {"cleared": cleared, "counts": counts},
    )


ROUTES: tuple[ApiRoute, ...] = (
    ApiRoute(
        method="GET",
        openapi_path="/v1/jobs",
        matches=lambda path, _q, _p: path == "/v1/jobs",
        handler=get_jobs,
        summary="List recent submitted jobs and queue counts",
        tag="jobs",
        requires=("submitted_jobs",),
        allowed_query=frozenset({"limit", "cursor"}),
        response_model=JobsListResponse,
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/jobs/{job_id}/program",
        matches=lambda _path, _q, parts: len(parts) == 4 and parts[:2] == ["v1", "jobs"] and parts[3] == "program",
        handler=get_job_program,
        summary="Inspect resolved execution program for a submitted job",
        tag="jobs",
        requires=_JOB_SERVICES,
        response_model=JobProgramResponse,
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/jobs/{job_id}",
        matches=lambda _path, _q, parts: len(parts) == 3 and parts[:2] == ["v1", "jobs"],
        handler=get_job,
        summary="Fetch a single submitted job",
        tag="jobs",
        requires=("submitted_jobs",),
        response_model=JobEnvelope,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/generation/validate",
        matches=lambda path, _q, _p: path == "/v1/generation/validate",
        handler=post_generation_preview,
        summary="Validate and preview a generation request without enqueueing",
        tag="jobs",
        requires=_JOB_SERVICES,
        body_kind="json",
        request_model=SubmitJobRequest,
        response_model=GenerationPreviewResponse,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/program/preview",
        matches=lambda path, _q, _p: path == "/v1/program/preview",
        handler=post_generation_preview,
        summary="Preview the compiled execution program for a generation request",
        tag="jobs",
        requires=_JOB_SERVICES,
        body_kind="json",
        request_model=SubmitJobRequest,
        response_model=GenerationPreviewResponse,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/jobs/batch",
        matches=lambda path, _q, _p: path == "/v1/jobs/batch",
        handler=post_jobs_batch,
        summary="Submit repeated or multi-item generation jobs in one batch",
        tag="jobs",
        requires=("submitted_jobs",),
        body_kind="json",
        max_bytes=MAX_BATCH_JOB_REQUEST_BYTES,
        store_error=_JOB_STORE_ERROR,
        request_model=SubmitJobsBatchRequest,
        response_model=SubmitJobsBatchResponse,
        response_status=int(HTTPStatus.ACCEPTED),
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/jobs",
        matches=lambda path, _q, _p: path == "/v1/jobs",
        handler=post_jobs,
        summary="Submit a single generation job",
        tag="jobs",
        requires=("submitted_jobs",),
        body_kind="json",
        store_error=_JOB_STORE_ERROR,
        request_model=SubmitJobRequest,
        response_model=JobEnvelope,
        response_status=int(HTTPStatus.ACCEPTED),
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/jobs/{job_id}/promote",
        matches=lambda _path, _q, parts: len(parts) == 4 and parts[:2] == ["v1", "jobs"] and parts[3] == "promote",
        handler=post_promote,
        summary="Promote a draft job with enhancement stages",
        tag="jobs",
        requires=_JOB_SERVICES,
        body_kind="json",
        request_model=PromoteJobRequest,
        response_model=JobEnvelope,
        response_status=int(HTTPStatus.ACCEPTED),
    ),
    ApiRoute(
        method="DELETE",
        openapi_path="/v1/jobs",
        matches=lambda path, _q, _p: path == "/v1/jobs",
        handler=delete_queued_jobs,
        summary="Clear all queued jobs",
        tag="jobs",
        requires=("submitted_jobs",),
        allowed_query=frozenset({"state"}),
        response_model=ClearQueuedJobsResponse,
    ),
    ApiRoute(
        method="DELETE",
        openapi_path="/v1/jobs/{job_id}",
        matches=lambda _path, _q, parts: len(parts) == 3 and parts[:2] == ["v1", "jobs"],
        handler=delete_job,
        summary="Cancel a queued or running job",
        tag="jobs",
        requires=("submitted_jobs",),
        response_model=CancelJobResponse,
    ),
)
