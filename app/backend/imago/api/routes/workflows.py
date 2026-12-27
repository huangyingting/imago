"""ASGI routes: guided workflow templates and batch workflow runs."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any

from starlette.responses import Response

from ...composer_options import expand_model_backends
from ...identity_references import InvalidIdentityReference
from ...image_catalog import ImageNotFoundError, InvalidImageRequest
from ...jobs import JobNotFoundError
from ...workflow_runs import (
    attach_workflow_job_ids,
    compile_workflow_run,
    parse_reference_export,
    preview_workflow_run,
    promote_workflow_run_items,
    retry_failed_workflow_run_items,
    retry_workflow_run_item,
)
from ...workflow_templates import (
    MAX_OUTPUT_SIDE,
    MAX_RUN_ITEMS,
    MIN_OUTPUT_SIDE,
    TEMPLATE_CATEGORIES,
    TEMPLATE_STORE_VERSION,
    InvalidWorkflowRunRequest,
    WorkflowTemplateNotFoundError,
    eligible_models_for_template,
    recommend_model_for_template,
    resolve_template_preview_path,
)
from ..runtime import (
    ApiContext,
    ApiRoute,
    empty_response,
    error_response,
    file_response,
    json_response,
    parse_limit,
    parse_query,
)
from ..schemas import (
    WorkflowReferencesFromImagesRequest,
    WorkflowReferencesFromImagesResponse,
    WorkflowRunCancelResponse,
    WorkflowRunCreateRequest,
    WorkflowRunEnvelope,
    WorkflowRunExportReferencesResponse,
    WorkflowRunPreviewResponse,
    WorkflowRunPromoteResponse,
    WorkflowRunRetryFailedResponse,
    WorkflowRunsListResponse,
    WorkflowTemplateEnvelope,
    WorkflowTemplatePreviewRequest,
    WorkflowTemplatesResponse,
    WorkflowTemplateUpsertRequest,
)

_JOB_SERVICES = ("submitted_jobs", "job_config")
_REFERENCE_SERVICES = ("identity_references",)
_TEMPLATE_STORE_ERROR = (
    "workflow_template_store_error",
    "workflow templates are unavailable",
)
_WORKFLOW_RUNS_UNAVAILABLE = (
    "workflow_run_store_error",
    "workflow runs are unavailable",
)


def catalog_vocabulary() -> dict[str, Any]:
    """The bounds and template categories (in display order) the template catalog publishes."""
    return {
        "max_slot_items": MAX_RUN_ITEMS,
        "output_side": {"min": MIN_OUTPUT_SIDE, "max": MAX_OUTPUT_SIDE},
        "categories": [
            {"id": category, "label": label}
            for category, label in TEMPLATE_CATEGORIES
        ],
    }


def _template_payload_with_models(
    template: Any,
    *,
    installed_models: list[str],
    model_backends: dict[str, Any],
    snapshot: Any,
) -> dict[str, Any]:
    payload = template.as_json()
    eligible = (
        eligible_models_for_template(
            template,
            installed_models,
            model_backends,
            base_config=snapshot,
        )
        if snapshot is not None
        else []
    )
    recommended = recommend_model_for_template(
        template,
        eligible,
        model_backends,
        default_model=snapshot.dit_model_name if snapshot is not None else None,
    )
    payload["eligible_models"] = eligible
    payload["recommended_model"] = recommended
    return payload


def get_workflow_template_preview(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        return error_response(
            HTTPStatus.NOT_FOUND,
            "workflow_template_preview_not_found",
            "template preview not found",
        )
    try:
        custom_root = (
            ctx.plane.workflow_templates.preview_root
            if ctx.plane.workflow_templates is not None
            else None
        )
        path, content_type = resolve_template_preview_path(
            ctx.parts[2],
            ctx.parts[4],
            custom_preview_root=custom_root,
        )
    except WorkflowTemplateNotFoundError:
        return error_response(
            HTTPStatus.NOT_FOUND,
            "workflow_template_preview_not_found",
            "template preview not found",
        )
    stat = path.stat()
    return file_response(
        ctx,
        path,
        content_type,
        cache_control="public, max-age=31536000, immutable",
        etag=f'"{ctx.parts[2]}-{ctx.parts[4]}-{stat.st_size}-{stat.st_mtime_ns}"',
    )


def get_workflow_templates(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        raise InvalidImageRequest(
            "workflow-templates does not accept query parameters"
        )
    templates = ctx.plane.workflow_templates.list_all()
    snapshot = None
    installed_models: list[str] = []
    model_backends: dict[str, Any] = {}
    if ctx.plane.job_config is not None:
        snapshot = ctx.defaults_service.config_snapshot()
        options = ctx.defaults_service.composer_options(snapshot)
        installed_models = list(options.get("models") or ())
        model_backends = expand_model_backends(options)
    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "version": TEMPLATE_STORE_VERSION,
            "templates": [
                _template_payload_with_models(
                    template,
                    installed_models=installed_models,
                    model_backends=model_backends,
                    snapshot=snapshot,
                )
                for template in templates
            ],
            "installed_models": installed_models,
            **catalog_vocabulary(),
        },
        revalidate=True,
    )


def post_workflow_templates(ctx: ApiContext) -> Response:
    template = ctx.plane.workflow_templates.create(ctx.body)
    return json_response(
        ctx, HTTPStatus.CREATED, {"template": template.as_json()}
    )


def put_workflow_template(ctx: ApiContext) -> Response:
    try:
        template = ctx.plane.workflow_templates.update(ctx.parts[2], ctx.body)
    except WorkflowTemplateNotFoundError:
        return error_response(
            HTTPStatus.NOT_FOUND,
            "workflow_template_not_found",
            "workflow template not found",
            close_connection=True,
        )
    return json_response(ctx, HTTPStatus.OK, {"template": template.as_json()})


def delete_workflow_template(ctx: ApiContext) -> Response:
    try:
        ctx.plane.workflow_templates.delete(ctx.parts[2])
    except WorkflowTemplateNotFoundError:
        return error_response(
            HTTPStatus.NOT_FOUND,
            "workflow_template_not_found",
            "workflow template not found",
        )
    return empty_response(HTTPStatus.NO_CONTENT)


def post_workflow_template_preview(ctx: ApiContext) -> Response:
    payload = ctx.body
    if not isinstance(payload, dict):
        raise InvalidImageRequest("preview payload must be a JSON object")
    allowed = {
        "kind",
        "image_ids",
        "labels",
        "before_image_id",
        "before_reference_id",
        "after_image_id",
        "input_image_id",
        "input_reference_id",
        "aspect_ratio",
    }
    unknown = set(payload) - allowed
    if unknown:
        raise InvalidImageRequest(f"unknown preview field: {sorted(unknown)[0]}")

    def _resolve_image_id(raw: object, field: str) -> Any:
        if not isinstance(raw, str) or not raw.strip():
            raise InvalidImageRequest(f"{field} must be a non-empty image ID")
        catalog = ctx.plane.catalog
        return catalog.read_image_bytes(catalog.get(raw.strip()))

    def _resolve_ref_id(raw: object, field: str) -> Any:
        if ctx.plane.identity_references is None:
            raise InvalidImageRequest("reference store is unavailable")
        if not isinstance(raw, str) or not raw.strip():
            raise InvalidImageRequest(f"{field} must be a non-empty reference ID")
        return ctx.plane.identity_references.resolve(raw.strip())

    raw_image_ids = payload.get("image_ids") or []
    if not isinstance(raw_image_ids, list):
        raise InvalidImageRequest("image_ids must be a list")
    raw_labels = payload.get("labels") or []
    if not isinstance(raw_labels, list):
        raise InvalidImageRequest("labels must be a list")

    before_path = None
    if payload.get("before_image_id") is not None:
        before_path = _resolve_image_id(
            payload["before_image_id"], "before_image_id"
        )
    elif payload.get("before_reference_id") is not None:
        before_path = _resolve_ref_id(
            payload["before_reference_id"], "before_reference_id"
        )

    after_path = None
    if payload.get("after_image_id") is not None:
        after_path = _resolve_image_id(
            payload["after_image_id"], "after_image_id"
        )

    input_path = None
    if payload.get("input_image_id") is not None:
        input_path = _resolve_image_id(
            payload["input_image_id"], "input_image_id"
        )
    elif payload.get("input_reference_id") is not None:
        input_path = _resolve_ref_id(
            payload["input_reference_id"], "input_reference_id"
        )

    frame_sources = []
    for idx, raw_id in enumerate(raw_image_ids):
        path = _resolve_image_id(raw_id, f"image_ids[{idx}]")
        label = (
            raw_labels[idx]
            if idx < len(raw_labels) and isinstance(raw_labels[idx], str)
            else ""
        )
        frame_sources.append((path, label))

    raw_kind = payload.get("kind")
    if raw_kind is not None:
        if not isinstance(raw_kind, str) or not raw_kind.strip():
            raise InvalidImageRequest("kind must be a non-empty string")
        kind = raw_kind.strip()
    elif before_path is not None and (
        after_path is not None or len(frame_sources) >= 1
    ):
        kind = "before_after"
        if after_path is None:
            after_path = frame_sources[0][0]
    elif len(frame_sources) >= 2:
        kind = "multi_shot"
    else:
        kind = "single"
        if after_path is None and frame_sources:
            after_path = frame_sources[0][0]

    raw_aspect = payload.get("aspect_ratio")
    aspect_ratio = (
        raw_aspect.strip()
        if isinstance(raw_aspect, str) and raw_aspect.strip()
        else None
    )

    try:
        template = ctx.plane.workflow_templates.set_preview(
            ctx.parts[2],
            kind=kind,
            before_path=before_path,
            after_path=after_path,
            input_path=input_path,
            frame_sources=frame_sources,
            aspect_ratio=aspect_ratio,
        )
    except WorkflowTemplateNotFoundError:
        return error_response(
            HTTPStatus.NOT_FOUND,
            "workflow_template_not_found",
            "workflow template not found",
            close_connection=True,
        )
    return json_response(ctx, HTTPStatus.OK, {"template": template.as_json()})


def delete_workflow_template_preview(ctx: ApiContext) -> Response:
    try:
        template = ctx.plane.workflow_templates.clear_preview(ctx.parts[2])
    except WorkflowTemplateNotFoundError:
        return error_response(
            HTTPStatus.NOT_FOUND,
            "workflow_template_not_found",
            "workflow template not found",
        )
    return json_response(ctx, HTTPStatus.OK, {"template": template.as_json()})


def get_workflow_runs(ctx: ApiContext) -> Response:
    limit = parse_limit(parse_query(ctx.raw_query, {"limit"}), 20)
    runs = ctx.plane.workflow_runs.list_recent(limit)
    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "runs": [
                ctx.run_service.workflow_run_payload(run, include_items=False)
                for run in runs
            ]
        },
    )


def get_workflow_run(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        raise InvalidImageRequest(
            "workflow run detail does not accept query parameters"
        )
    run = ctx.plane.workflow_runs.get(ctx.parts[2])
    return json_response(
        ctx,
        HTTPStatus.OK,
        {"run": ctx.run_service.workflow_run_payload(run, include_items=True)},
    )


def post_workflow_run_preview(ctx: ApiContext) -> Response:
    base_config = ctx.defaults_service.config_snapshot()
    preview = preview_workflow_run(
        ctx.body,
        ctx.plane.workflow_templates,
        base_config,
        expand_model_backends(ctx.defaults_service.composer_options(base_config)),
    )
    return json_response(ctx, HTTPStatus.OK, {"preview": preview})


def post_workflow_runs(ctx: ApiContext) -> Response:
    guard, resolver = ctx.submission_context()
    base_config = ctx.defaults_service.config_snapshot()
    with guard:
        plan, requests = compile_workflow_run(
            ctx.body,
            ctx.plane.workflow_templates,
            base_config,
            expand_model_backends(
                ctx.defaults_service.composer_options(base_config)
            ),
        )
        run, _jobs = ctx.plane.workflow_runs.submit(
            ctx.plane.submitted_jobs,
            requests,
            base_config,
            run_id=None,
            mutate=lambda _run, staged: attach_workflow_job_ids(
                plan, [job.job_id for job in staged]
            ),
            identity_resolver=resolver,
        )
    ctx.run_service.prune_workflow_runs()
    return json_response(
        ctx,
        HTTPStatus.ACCEPTED,
        {"run": ctx.run_service.workflow_run_payload(run, include_items=True)},
    )


def post_workflow_run_item_retry(ctx: ApiContext) -> Response:
    try:
        item_index = int(ctx.parts[4])
    except ValueError:
        raise InvalidWorkflowRunRequest("item index must be an integer") from None
    guard, resolver = ctx.submission_context()
    with guard:
        updated = retry_workflow_run_item(
            ctx.parts[2],
            item_index,
            ctx.body,
            runs=ctx.plane.workflow_runs,
            submitted_jobs=ctx.plane.submitted_jobs,
            base_config=ctx.defaults_service.config_snapshot(),
            identity_resolver=resolver,
        )
    return json_response(
        ctx,
        HTTPStatus.ACCEPTED,
        {
            "run": ctx.run_service.workflow_run_payload(
                updated, include_items=True
            )
        },
    )


def post_workflow_run_cancel(ctx: ApiContext) -> Response:
    updated, cancelled = ctx.plane.workflow_runs.cancel_queued(
        ctx.parts[2], ctx.plane.submitted_jobs
    )
    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "run": ctx.run_service.workflow_run_payload(
                updated, include_items=True
            ),
            "cancelled_job_ids": cancelled,
        },
    )


def post_workflow_run_promote(ctx: ApiContext) -> Response:
    updated, promoted_job_ids = promote_workflow_run_items(
        ctx.parts[2],
        ctx.body,
        runs=ctx.plane.workflow_runs,
        submitted_jobs=ctx.plane.submitted_jobs,
        base_config=ctx.defaults_service.config_snapshot(),
    )
    return json_response(
        ctx,
        HTTPStatus.ACCEPTED,
        {
            "run": ctx.run_service.workflow_run_payload(
                updated, include_items=True
            ),
            "promoted_job_ids": promoted_job_ids,
        },
    )


def post_workflow_run_retry_failed(ctx: ApiContext) -> Response:
    guard, resolver = ctx.submission_context()
    with guard:
        updated, retried_indices = retry_failed_workflow_run_items(
            ctx.parts[2],
            runs=ctx.plane.workflow_runs,
            submitted_jobs=ctx.plane.submitted_jobs,
            base_config=ctx.defaults_service.config_snapshot(),
            identity_resolver=resolver,
        )
    return json_response(
        ctx,
        HTTPStatus.ACCEPTED,
        {
            "run": ctx.run_service.workflow_run_payload(
                updated, include_items=True
            ),
            "retried_indices": retried_indices,
        },
    )


def _export_item_reference(
    ctx: ApiContext, item: dict[str, Any], kind: str
) -> Any:
    job_id = item.get("job_id")
    if not isinstance(job_id, str):
        return None
    try:
        job = ctx.plane.submitted_jobs.get(job_id)
    except JobNotFoundError:
        return None
    if job.state != "succeeded" or not job.result_paths:
        return None
    try:
        record = ctx.plane.catalog.resolve_key(job.result_paths[0])
        return ctx.plane.identity_references.put_image(
            ctx.plane.catalog.read_image_bytes(record), "source" if kind == "source" else None
        )
    except (
        ImageNotFoundError,
        InvalidImageRequest,
        InvalidIdentityReference,
        OSError,
    ):
        return None


def post_workflow_run_export_references(ctx: ApiContext) -> Response:
    kind, selected_indices = parse_reference_export(ctx.body)
    run = ctx.plane.workflow_runs.get(ctx.parts[2])
    items = list(run["items"])
    if selected_indices is not None:
        if any(idx >= len(items) for idx in selected_indices):
            return error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_workflow_run",
                "item index out of range for workflow run",
                close_connection=True,
            )
        chosen_items = [items[idx] for idx in selected_indices]
    else:
        chosen_items = items

    references: list[dict[str, Any]] = []
    skipped_indices: list[int] = []
    for item in chosen_items:
        idx = int(item.get("index", 0))
        ref = _export_item_reference(ctx, item, kind)
        if ref is None:
            skipped_indices.append(idx)
            continue
        references.append(
            {
                **ref.as_json(),
                "source_item_index": idx,
                "source_label": str(item.get("label") or f"Item {idx + 1}"),
            }
        )

    if not references:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_workflow_run",
            "no completed output images are available to chain into a next workflow",
            close_connection=True,
        )
    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "run_id": run["id"],
            "kind": kind,
            "references": references,
            "skipped_indices": skipped_indices,
        },
    )


def post_workflow_references_from_images(ctx: ApiContext) -> Response:
    payload = ctx.body
    if not isinstance(payload, dict):
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_workflow_run",
            "import payload must be a JSON object",
            close_connection=True,
        )
    kind = payload.get("kind", "source")
    if kind not in {"source", "identity", "mask"}:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_workflow_run",
            "kind must be 'source', 'identity', or 'mask'",
            close_connection=True,
        )
    raw_ids = payload.get("image_ids")
    if not isinstance(raw_ids, list) or not raw_ids:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_workflow_run",
            "image_ids must be a non-empty list of catalog image IDs",
            close_connection=True,
        )
    if len(raw_ids) > MAX_RUN_ITEMS:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_workflow_run",
            f"at most {MAX_RUN_ITEMS} images may be imported per request",
            close_connection=True,
        )
    deduped_ids: list[str] = []
    seen_ids: set[str] = set()
    for entry in raw_ids:
        if not isinstance(entry, str) or not entry.strip():
            return error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_workflow_run",
                "image_ids must contain non-empty strings",
                close_connection=True,
            )
        normalized = entry.strip()
        if normalized not in seen_ids:
            seen_ids.add(normalized)
            deduped_ids.append(normalized)

    references: list[dict[str, Any]] = []
    skipped_ids: list[str] = []
    for image_id in deduped_ids:
        try:
            record = ctx.plane.catalog.get(image_id)
            ref = ctx.plane.identity_references.put_image(
                ctx.plane.catalog.read_image_bytes(record), kind if kind in {"source", "mask"} else None
            )
        except (
            ImageNotFoundError,
            InvalidImageRequest,
            InvalidIdentityReference,
            OSError,
        ):
            skipped_ids.append(image_id)
            continue
        references.append(
            {
                **ref.as_json(),
                "source_image_id": record.image_id,
                "source_label": record.name,
            }
        )

    if not references:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_workflow_run",
            "none of the requested gallery images could be imported as references",
            close_connection=True,
        )
    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "kind": kind,
            "references": references,
            "skipped_ids": skipped_ids,
        },
    )


def delete_workflow_run(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_request",
            "workflow run deletion does not accept query parameters",
        )
    ctx.run_service.delete_run(
        ctx.plane.workflow_runs, ctx.parts[2], cancel_queued=True
    )
    return empty_response(HTTPStatus.NO_CONTENT)


ROUTES: tuple[ApiRoute, ...] = (
    ApiRoute(
        method="GET",
        openapi_path="/v1/workflow-templates",
        matches=lambda path, _q, _p: path == "/v1/workflow-templates",
        handler=get_workflow_templates,
        summary="List guided workflow templates and eligible models",
        tag="workflows",
        store_error=_TEMPLATE_STORE_ERROR,
        response_model=WorkflowTemplatesResponse,
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/workflow-templates/{template_id}/previews/{filename}",
        matches=lambda _path, _q, parts: len(parts) == 5 and parts[:2] == ["v1", "workflow-templates"] and parts[3] == "previews",
        handler=get_workflow_template_preview,
        summary="Fetch a workflow template preview image",
        tag="workflows",
        response_media_type="image/webp",
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/workflow-runs",
        matches=lambda path, _q, _p: path == "/v1/workflow-runs",
        handler=get_workflow_runs,
        summary="List recent workflow runs",
        tag="workflows",
        requires=_JOB_SERVICES,
        allowed_query=frozenset({"limit"}),
        invalid_code="invalid_request",
        store_error=_WORKFLOW_RUNS_UNAVAILABLE,
        response_model=WorkflowRunsListResponse,
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/workflow-runs/{run_id}",
        matches=lambda _path, _q, parts: len(parts) == 3 and parts[:2] == ["v1", "workflow-runs"],
        handler=get_workflow_run,
        summary="Fetch a detailed workflow run with its items",
        tag="workflows",
        requires=_JOB_SERVICES,
        store_error=_WORKFLOW_RUNS_UNAVAILABLE,
        response_model=WorkflowRunEnvelope,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/workflow-templates",
        matches=lambda path, _q, _p: path == "/v1/workflow-templates",
        handler=post_workflow_templates,
        summary="Create a custom workflow template",
        tag="workflows",
        body_kind="json",
        store_error=_TEMPLATE_STORE_ERROR,
        request_model=WorkflowTemplateUpsertRequest,
        response_model=WorkflowTemplateEnvelope,
        response_status=int(HTTPStatus.CREATED),
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/workflow-templates/{template_id}/preview",
        matches=lambda _path, _q, parts: len(parts) == 4 and parts[:2] == ["v1", "workflow-templates"] and parts[3] == "preview",
        handler=post_workflow_template_preview,
        summary="Generate and save preview images for a custom workflow template",
        tag="workflows",
        body_kind="json",
        store_error=_TEMPLATE_STORE_ERROR,
        request_model=WorkflowTemplatePreviewRequest,
        response_model=WorkflowTemplateEnvelope,
    ),
    ApiRoute(
        method="PUT",
        openapi_path="/v1/workflow-templates/{template_id}",
        matches=lambda _path, _q, parts: len(parts) == 3 and parts[:2] == ["v1", "workflow-templates"],
        handler=put_workflow_template,
        summary="Update a custom workflow template",
        tag="workflows",
        body_kind="json",
        store_error=_TEMPLATE_STORE_ERROR,
        request_model=WorkflowTemplateUpsertRequest,
        response_model=WorkflowTemplateEnvelope,
    ),
    ApiRoute(
        method="DELETE",
        openapi_path="/v1/workflow-templates/{template_id}/preview",
        matches=lambda _path, q, parts: len(parts) == 4 and parts[:2] == ["v1", "workflow-templates"] and parts[3] == "preview" and not q,
        handler=delete_workflow_template_preview,
        summary="Clear custom preview images from a workflow template",
        tag="workflows",
        store_error=_TEMPLATE_STORE_ERROR,
        response_model=WorkflowTemplateEnvelope,
    ),
    ApiRoute(
        method="DELETE",
        openapi_path="/v1/workflow-templates/{template_id}",
        matches=lambda _path, q, parts: len(parts) == 3 and parts[:2] == ["v1", "workflow-templates"] and not q,
        handler=delete_workflow_template,
        summary="Delete a custom workflow template",
        tag="workflows",
        store_error=_TEMPLATE_STORE_ERROR,
        response_status=int(HTTPStatus.NO_CONTENT),
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/workflow-runs/preview",
        matches=lambda path, _q, _p: path == "/v1/workflow-runs/preview",
        handler=post_workflow_run_preview,
        summary="Preview compiled items of a workflow run without enqueueing",
        tag="workflows",
        requires=_JOB_SERVICES,
        body_kind="json",
        invalid_code="invalid_workflow_run",
        request_model=WorkflowRunCreateRequest,
        response_model=WorkflowRunPreviewResponse,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/workflow-runs",
        matches=lambda path, _q, _p: path == "/v1/workflow-runs",
        handler=post_workflow_runs,
        summary="Create and enqueue a workflow run",
        tag="workflows",
        requires=_JOB_SERVICES,
        body_kind="json",
        invalid_code="invalid_workflow_run",
        store_error=("workflow_run_store_error", "workflow run could not be created"),
        request_model=WorkflowRunCreateRequest,
        response_model=WorkflowRunEnvelope,
        response_status=int(HTTPStatus.ACCEPTED),
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/workflow-runs/{run_id}/items/{item_index}/retry",
        matches=lambda _path, _q, parts: len(parts) == 6 and parts[:2] == ["v1", "workflow-runs"] and parts[3] == "items" and parts[5] == "retry",
        handler=post_workflow_run_item_retry,
        summary="Retry a single item in a workflow run",
        tag="workflows",
        requires=_JOB_SERVICES,
        body_kind="json",
        invalid_code="invalid_workflow_run",
        store_error=("workflow_run_store_error", "workflow item retry could not be enqueued"),
        response_model=WorkflowRunEnvelope,
        response_status=int(HTTPStatus.ACCEPTED),
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/workflow-runs/{run_id}/cancel",
        matches=lambda _path, _q, parts: len(parts) == 4 and parts[:2] == ["v1", "workflow-runs"] and parts[3] == "cancel",
        handler=post_workflow_run_cancel,
        summary="Cancel queued items in a workflow run",
        tag="workflows",
        requires=_JOB_SERVICES,
        body_kind="json",
        store_error=("workflow_run_store_error", "workflow run could not be cancelled"),
        response_model=WorkflowRunCancelResponse,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/workflow-runs/{run_id}/promote",
        matches=lambda _path, _q, parts: len(parts) == 4 and parts[:2] == ["v1", "workflow-runs"] and parts[3] == "promote",
        handler=post_workflow_run_promote,
        summary="Promote completed draft items in a workflow run",
        tag="workflows",
        requires=_JOB_SERVICES,
        body_kind="json",
        invalid_code="invalid_workflow_run",
        store_error=("workflow_run_store_error", "workflow run promotion could not be enqueued"),
        response_model=WorkflowRunPromoteResponse,
        response_status=int(HTTPStatus.ACCEPTED),
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/workflow-runs/{run_id}/retry-failed",
        matches=lambda _path, _q, parts: len(parts) == 4 and parts[:2] == ["v1", "workflow-runs"] and parts[3] == "retry-failed",
        handler=post_workflow_run_retry_failed,
        summary="Retry all failed items in a workflow run",
        tag="workflows",
        requires=_JOB_SERVICES,
        body_kind="json",
        invalid_code="invalid_workflow_run",
        store_error=("workflow_run_store_error", "workflow run failed items could not be retried"),
        response_model=WorkflowRunRetryFailedResponse,
        response_status=int(HTTPStatus.ACCEPTED),
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/workflow-runs/{run_id}/export-references",
        matches=lambda _path, _q, parts: len(parts) == 4 and parts[:2] == ["v1", "workflow-runs"] and parts[3] == "export-references",
        handler=post_workflow_run_export_references,
        summary="Export workflow run outputs as uploaded references for chaining",
        tag="workflows",
        requires=(*_JOB_SERVICES, *_REFERENCE_SERVICES),
        body_kind="json",
        invalid_code="invalid_workflow_run",
        store_error=("workflow_run_store_error", "workflow run could not be loaded"),
        response_model=WorkflowRunExportReferencesResponse,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/workflow-references/from-images",
        matches=lambda path, _q, _p: path == "/v1/workflow-references/from-images",
        handler=post_workflow_references_from_images,
        summary="Import gallery catalog images as workflow references",
        tag="workflows",
        requires=_REFERENCE_SERVICES,
        body_kind="json",
        request_model=WorkflowReferencesFromImagesRequest,
        response_model=WorkflowReferencesFromImagesResponse,
    ),
    ApiRoute(
        method="DELETE",
        openapi_path="/v1/workflow-runs/{run_id}",
        matches=lambda _path, _q, parts: len(parts) == 3 and parts[:2] == ["v1", "workflow-runs"],
        handler=delete_workflow_run,
        summary="Delete a workflow run and cancel any queued items",
        tag="workflows",
        requires=_JOB_SERVICES,
        store_error=("workflow_run_store_error", "workflow run could not be deleted"),
        response_status=int(HTTPStatus.NO_CONTENT),
    ),
)
