"""ASGI routes: model and LoRA comparison runs."""

from __future__ import annotations

import json
from http import HTTPStatus

import anyio
from starlette.responses import Response

from ...comparison_runs import (
    comparison_export_json,
    comparison_export_markdown,
    comparison_review_summary,
)
from ...comparisons import (
    InvalidComparisonRequest,
    attach_job_ids,
    plan_comparison,
    preview_comparison,
)
from ...image_catalog import InvalidImageRequest
from ..runtime import (
    ApiContext,
    ApiRoute,
    EncodedJson,
    MAX_COMPARISON_REVIEW_REQUEST_BYTES,
    bytes_response,
    empty_response,
    error_response,
    json_response,
    parse_limit,
    parse_query,
)
from ..schemas import (
    ComparisonCreateRequest,
    ComparisonEnvelope,
    ComparisonOptionsResponse,
    ComparisonPreviewResponse,
    ComparisonRenameRequest,
    ComparisonReviewRequest,
    ComparisonReviewResponse,
    ComparisonsListResponse,
)

_JOB_SERVICES = ("submitted_jobs", "job_config")
_COMPARISONS_UNAVAILABLE = ("comparison_store_error", "comparison history is unavailable")


def _build_comparisons_options_encoded(ctx: ApiContext) -> EncodedJson:
    options = ctx.defaults_service.comparison_options()
    if ctx.response_cache is None:
        return EncodedJson.from_value({"options": options})
    return ctx.response_cache.get_or_build(
        "comparisons_options",
        id(options),
        options,
        lambda: {"options": options},
    )


async def get_comparisons_options(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        raise InvalidImageRequest(
            "comparison options does not accept query parameters"
        )
    cache = ctx.response_cache
    if cache is not None:
        options = ctx.defaults_service.peek_comparison_options()
        if options is not None:
            cached = cache.peek("comparisons_options", id(options))
            if cached is not None:
                return cached.response(ctx)
    encoded = await anyio.to_thread.run_sync(
        _build_comparisons_options_encoded, ctx
    )
    return encoded.response(ctx)


def get_comparisons(ctx: ApiContext) -> Response:
    limit = parse_limit(parse_query(ctx.raw_query, {"limit"}), 20)
    runs = ctx.plane.comparisons.list_recent(limit)
    reviews = ctx.plane.comparisons.reviews([run["id"] for run in runs])
    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "runs": [
                ctx.run_service.comparison_run_payload(
                    run,
                    include_cases=False,
                    review=reviews[run["id"]],
                )
                for run in runs
            ]
        },
    )


def get_comparison_export(ctx: ApiContext) -> Response:
    query = parse_query(ctx.raw_query, {"format"})
    export_format = query.get("format")
    if export_format not in {"json", "markdown"}:
        raise InvalidImageRequest(
            "comparison export format must be json or markdown"
        )
    run = ctx.plane.comparisons.get(ctx.parts[2])
    payload = ctx.run_service.comparison_run_payload(run, include_cases=True)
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
        raw = comparison_export_markdown(payload, review).encode()
        content_type = "text/markdown; charset=utf-8"
        extension = "md"
    return bytes_response(
        ctx,
        HTTPStatus.OK,
        raw,
        content_type,
        disposition=f'attachment; filename="comparison-{ctx.parts[2]}.{extension}"',
    )


def get_comparison(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        raise InvalidImageRequest(
            "comparison detail does not accept query parameters"
        )
    run = ctx.plane.comparisons.get(ctx.parts[2])
    return json_response(
        ctx,
        HTTPStatus.OK,
        {"run": ctx.run_service.comparison_run_payload(run, include_cases=True)},
    )


def post_comparisons(ctx: ApiContext) -> Response:
    base_config = ctx.defaults_service.config_snapshot()
    plan, requests = plan_comparison(ctx.body, base_config)
    run, _jobs = ctx.plane.comparisons.submit(
        ctx.plane.submitted_jobs,
        requests,
        base_config,
        run_id=None,
        mutate=lambda _run, staged: attach_job_ids(
            plan, [job.job_id for job in staged]
        ),
        allow_reserved_output=True,
        allow_comparison_trigger_omissions=True,
    )
    ctx.run_service.prune_comparison_runs()
    return json_response(
        ctx,
        HTTPStatus.ACCEPTED,
        {"run": ctx.run_service.comparison_run_payload(run, include_cases=True)},
    )


def post_comparison_preview(ctx: ApiContext) -> Response:
    preview = preview_comparison(ctx.body, ctx.defaults_service.config_snapshot())
    return json_response(ctx, HTTPStatus.OK, {"preview": preview})


def put_comparison_review(ctx: ApiContext) -> Response:
    run = ctx.plane.comparisons.get(ctx.parts[2])
    review = ctx.plane.comparisons.save_review(ctx.parts[2], ctx.body)
    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "review": review,
            "review_summary": comparison_review_summary(
                review, len(run["cases"])
            ),
        },
    )


def put_comparison(ctx: ApiContext) -> Response:
    payload = ctx.body
    if not isinstance(payload, dict) or set(payload) != {"name"}:
        raise InvalidComparisonRequest("comparison update requires only a name")
    run = ctx.plane.comparisons.rename(ctx.parts[2], payload["name"])
    return json_response(
        ctx,
        HTTPStatus.OK,
        {"run": ctx.run_service.comparison_run_payload(run, include_cases=True)},
    )


def delete_comparison(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_request",
            "comparison deletion does not accept query parameters",
        )
    if not ctx.run_service.delete_run(
        ctx.plane.comparisons,
        ctx.parts[2],
        cancel_queued=False,
        after_delete=ctx.run_service.delete_comparison_output,
    ):
        return error_response(
            HTTPStatus.CONFLICT,
            "comparison_active",
            "an active comparison cannot be deleted",
        )
    return empty_response(HTTPStatus.NO_CONTENT)


ROUTES: tuple[ApiRoute, ...] = (
    ApiRoute(
        method="GET",
        openapi_path="/v1/comparisons/options",
        matches=lambda path, _q, _p: path == "/v1/comparisons/options",
        handler=get_comparisons_options,
        summary="List validated comparison target options",
        tag="comparisons",
        requires=_JOB_SERVICES,
        invalid_code="invalid_request",
        store_error=_COMPARISONS_UNAVAILABLE,
        response_model=ComparisonOptionsResponse,
        is_async=True,
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/comparisons",
        matches=lambda path, _q, _p: path == "/v1/comparisons",
        handler=get_comparisons,
        summary="List recent comparison runs",
        tag="comparisons",
        requires=_JOB_SERVICES,
        allowed_query=frozenset({"limit"}),
        invalid_code="invalid_request",
        store_error=_COMPARISONS_UNAVAILABLE,
        response_model=ComparisonsListResponse,
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/comparisons/{run_id}/export",
        matches=lambda _path, _q, parts: len(parts) == 4 and parts[:2] == ["v1", "comparisons"] and parts[3] == "export",
        handler=get_comparison_export,
        summary="Export comparison run results as JSON or Markdown",
        tag="comparisons",
        requires=_JOB_SERVICES,
        allowed_query=frozenset({"format"}),
        store_error=("comparison_store_error", "comparison export is unavailable"),
        response_media_type="application/octet-stream",
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/comparisons/{run_id}",
        matches=lambda _path, _q, parts: len(parts) == 3 and parts[:2] == ["v1", "comparisons"],
        handler=get_comparison,
        summary="Fetch detailed comparison run with cases and review",
        tag="comparisons",
        requires=_JOB_SERVICES,
        store_error=_COMPARISONS_UNAVAILABLE,
        response_model=ComparisonEnvelope,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/comparisons/preview",
        matches=lambda path, _q, _p: path == "/v1/comparisons/preview",
        handler=post_comparison_preview,
        summary="Preview a comparison plan without enqueueing jobs",
        tag="comparisons",
        requires=_JOB_SERVICES,
        body_kind="json",
        invalid_code="invalid_comparison",
        request_model=ComparisonCreateRequest,
        response_model=ComparisonPreviewResponse,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/comparisons",
        matches=lambda path, _q, _p: path == "/v1/comparisons",
        handler=post_comparisons,
        summary="Create and enqueue a new comparison run",
        tag="comparisons",
        requires=_JOB_SERVICES,
        body_kind="json",
        invalid_code="invalid_comparison",
        store_error=("comparison_store_error", "comparison run could not be created"),
        request_model=ComparisonCreateRequest,
        response_model=ComparisonEnvelope,
        response_status=int(HTTPStatus.ACCEPTED),
    ),
    ApiRoute(
        method="PUT",
        openapi_path="/v1/comparisons/{run_id}/review",
        matches=lambda _path, _q, parts: len(parts) == 4 and parts[:2] == ["v1", "comparisons"] and parts[3] == "review",
        handler=put_comparison_review,
        summary="Save review scores and notes for a comparison run",
        tag="comparisons",
        requires=_JOB_SERVICES,
        body_kind="json",
        max_bytes=MAX_COMPARISON_REVIEW_REQUEST_BYTES,
        invalid_code="invalid_comparison_review",
        store_error=("comparison_store_error", "comparison review could not be saved"),
        request_model=ComparisonReviewRequest,
        response_model=ComparisonReviewResponse,
    ),
    ApiRoute(
        method="PUT",
        openapi_path="/v1/comparisons/{run_id}",
        matches=lambda _path, _q, parts: len(parts) == 3 and parts[:2] == ["v1", "comparisons"],
        handler=put_comparison,
        summary="Rename a comparison run",
        tag="comparisons",
        requires=_JOB_SERVICES,
        body_kind="json",
        invalid_code="invalid_comparison",
        store_error=_COMPARISONS_UNAVAILABLE,
        request_model=ComparisonRenameRequest,
        response_model=ComparisonEnvelope,
    ),
    ApiRoute(
        method="DELETE",
        openapi_path="/v1/comparisons/{run_id}",
        matches=lambda _path, _q, parts: len(parts) == 3 and parts[:2] == ["v1", "comparisons"],
        handler=delete_comparison,
        summary="Delete an idle comparison run and its output files",
        tag="comparisons",
        requires=_JOB_SERVICES,
        store_error=("comparison_store_error", "comparison could not be deleted"),
        response_status=int(HTTPStatus.NO_CONTENT),
    ),
)
