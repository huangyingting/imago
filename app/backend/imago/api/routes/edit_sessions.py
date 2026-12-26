"""ASGI routes: conversational multi-turn image editing sessions."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any

from starlette.responses import Response

from ...edit_sessions import (
    create_edit_session,
    delete_edit_turn,
    promote_edit_turn,
    rename_edit_session,
    retry_edit_turn,
    submit_edit_turn,
)
from ...image_catalog import InvalidImageRequest
from ..runtime import (
    ApiContext,
    ApiRoute,
    empty_response,
    error_response,
    json_response,
    parse_limit,
    parse_query,
)
from ..schemas import (
    EditSessionCreateRequest,
    EditSessionEnvelope,
    EditSessionPatchRequest,
    EditSessionsListResponse,
    EditSessionTurnAcceptedResponse,
    EditSessionTurnPromoteResponse,
    EditSessionTurnRequest,
)

_JOB_SERVICES = ("submitted_jobs", "job_config")
_EDIT_SESSIONS_UNAVAILABLE = (
    "edit_session_store_error",
    "edit sessions are unavailable",
)


def _installed_models_snapshot(ctx: ApiContext) -> tuple[Any, list[str]]:
    snapshot = ctx.defaults_service.config_snapshot()
    options = ctx.defaults_service.composer_options(snapshot)
    return snapshot, list(options.get("models") or ())


def _references_unavailable_response() -> Response:
    return error_response(
        HTTPStatus.SERVICE_UNAVAILABLE,
        "references_unavailable",
        "reference image storage is unavailable",
        close_connection=True,
    )


def _turn_accepted(
    ctx: ApiContext, session: dict[str, Any], turn: dict[str, Any]
) -> Response:
    hydrated = ctx.run_service.edit_session_payload(session, include_turns=True)
    hydrated_turn = next(
        (t for t in hydrated.get("turns", ()) if t["id"] == turn["id"]),
        None,
    )
    return json_response(
        ctx,
        HTTPStatus.ACCEPTED,
        {"session": hydrated, "turn": hydrated_turn},
    )


def get_edit_sessions(ctx: ApiContext) -> Response:
    limit = parse_limit(parse_query(ctx.raw_query, {"limit"}), 30)
    sessions = ctx.plane.edit_sessions.list_recent(limit)
    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "sessions": [
                ctx.run_service.edit_session_payload(
                    session, include_turns=False
                )
                for session in sessions
            ]
        },
    )


def get_edit_session(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        raise InvalidImageRequest(
            "edit session detail does not accept query parameters"
        )
    session = ctx.plane.edit_sessions.get(ctx.parts[2])
    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "session": ctx.run_service.edit_session_payload(
                session, include_turns=True
            )
        },
    )


def patch_edit_session(ctx: ApiContext) -> Response:
    session = rename_edit_session(
        ctx.parts[2],
        ctx.body,
        sessions=ctx.plane.edit_sessions,
    )
    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "session": ctx.run_service.edit_session_payload(
                session, include_turns=True
            )
        },
    )


def post_edit_sessions(ctx: ApiContext) -> Response:
    if ctx.plane.identity_references is None:
        return _references_unavailable_response()
    snapshot, installed_models = _installed_models_snapshot(ctx)
    with ctx.plane.identity_references.submission_guard():
        session = create_edit_session(
            ctx.body,
            sessions=ctx.plane.edit_sessions,
            identity_references=ctx.plane.identity_references,
            submitted_jobs=ctx.plane.submitted_jobs,
            catalog=ctx.plane.catalog,
            base_config=snapshot,
            installed_models=installed_models,
        )
    ctx.run_service.prune_edit_sessions()
    return json_response(
        ctx,
        HTTPStatus.CREATED,
        {
            "session": ctx.run_service.edit_session_payload(
                session, include_turns=True
            )
        },
    )


def post_edit_session_turn(ctx: ApiContext) -> Response:
    if ctx.plane.identity_references is None:
        return _references_unavailable_response()
    snapshot, installed_models = _installed_models_snapshot(ctx)
    with ctx.plane.identity_references.submission_guard():
        session, turn = submit_edit_turn(
            ctx.parts[2],
            ctx.body,
            sessions=ctx.plane.edit_sessions,
            identity_references=ctx.plane.identity_references,
            submitted_jobs=ctx.plane.submitted_jobs,
            base_config=snapshot,
            installed_models=installed_models,
        )
    return _turn_accepted(ctx, session, turn)


def post_edit_session_turn_promote(ctx: ApiContext) -> Response:
    session, promoted_job = promote_edit_turn(
        ctx.parts[2],
        ctx.parts[4],
        ctx.body,
        sessions=ctx.plane.edit_sessions,
        submitted_jobs=ctx.plane.submitted_jobs,
        base_config=ctx.defaults_service.config_snapshot(),
    )
    return json_response(
        ctx,
        HTTPStatus.ACCEPTED,
        {
            "session": ctx.run_service.edit_session_payload(
                session, include_turns=True
            ),
            "job": promoted_job.as_json(),
        },
    )


def post_edit_session_turn_retry(ctx: ApiContext) -> Response:
    if ctx.plane.identity_references is None:
        return _references_unavailable_response()
    snapshot, installed_models = _installed_models_snapshot(ctx)
    with ctx.plane.identity_references.submission_guard():
        session, turn = retry_edit_turn(
            ctx.parts[2],
            ctx.parts[4],
            ctx.body,
            sessions=ctx.plane.edit_sessions,
            identity_references=ctx.plane.identity_references,
            submitted_jobs=ctx.plane.submitted_jobs,
            base_config=snapshot,
            installed_models=installed_models,
        )
    return _turn_accepted(ctx, session, turn)


def delete_edit_session(ctx: ApiContext) -> Response:
    ctx.run_service.delete_run(
        ctx.plane.edit_sessions, ctx.parts[2], cancel_queued=True
    )
    return empty_response(HTTPStatus.NO_CONTENT)


def delete_edit_session_turn(ctx: ApiContext) -> Response:
    session = delete_edit_turn(
        ctx.parts[2],
        ctx.parts[4],
        sessions=ctx.plane.edit_sessions,
        submitted_jobs=ctx.plane.submitted_jobs,
    )
    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "session": ctx.run_service.edit_session_payload(
                session, include_turns=True
            )
        },
    )


ROUTES: tuple[ApiRoute, ...] = (
    ApiRoute(
        method="GET",
        openapi_path="/v1/edit-sessions",
        matches=lambda path, _q, _p: path == "/v1/edit-sessions",
        handler=get_edit_sessions,
        summary="List recent conversational edit sessions",
        tag="edit-sessions",
        requires=_JOB_SERVICES,
        allowed_query=frozenset({"limit"}),
        invalid_code="invalid_request",
        store_error=_EDIT_SESSIONS_UNAVAILABLE,
        response_model=EditSessionsListResponse,
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/edit-sessions/{session_id}",
        matches=lambda _path, _q, parts: len(parts) == 3 and parts[:2] == ["v1", "edit-sessions"],
        handler=get_edit_session,
        summary="Fetch a detailed edit session with all turns",
        tag="edit-sessions",
        requires=_JOB_SERVICES,
        store_error=_EDIT_SESSIONS_UNAVAILABLE,
        response_model=EditSessionEnvelope,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/edit-sessions",
        matches=lambda path, _q, _p: path == "/v1/edit-sessions",
        handler=post_edit_sessions,
        summary="Create a new multi-turn edit session",
        tag="edit-sessions",
        requires=_JOB_SERVICES,
        body_kind="json",
        invalid_code="invalid_edit_session",
        store_error=("edit_session_store_error", "edit session could not be created"),
        request_model=EditSessionCreateRequest,
        response_model=EditSessionEnvelope,
        response_status=int(HTTPStatus.CREATED),
    ),
    ApiRoute(
        method="PATCH",
        openapi_path="/v1/edit-sessions/{session_id}",
        matches=lambda _path, _q, parts: len(parts) == 3 and parts[:2] == ["v1", "edit-sessions"],
        handler=patch_edit_session,
        summary="Rename an edit session",
        tag="edit-sessions",
        requires=_JOB_SERVICES,
        body_kind="json",
        invalid_code="invalid_edit_session",
        store_error=("edit_session_store_error", "edit session could not be updated"),
        request_model=EditSessionPatchRequest,
        response_model=EditSessionEnvelope,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/edit-sessions/{session_id}/turns",
        matches=lambda _path, _q, parts: len(parts) == 4 and parts[:2] == ["v1", "edit-sessions"] and parts[3] == "turns",
        handler=post_edit_session_turn,
        summary="Enqueue a new editing turn in an edit session",
        tag="edit-sessions",
        requires=_JOB_SERVICES,
        body_kind="json",
        invalid_code="invalid_edit_turn",
        store_error=("edit_session_store_error", "edit turn could not be enqueued"),
        request_model=EditSessionTurnRequest,
        response_model=EditSessionTurnAcceptedResponse,
        response_status=int(HTTPStatus.ACCEPTED),
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/edit-sessions/{session_id}/turns/{turn_id}/promote",
        matches=lambda _path, _q, parts: len(parts) == 6 and parts[:2] == ["v1", "edit-sessions"] and parts[3] == "turns" and parts[5] == "promote",
        handler=post_edit_session_turn_promote,
        summary="Promote a draft edit turn with enhancement stages",
        tag="edit-sessions",
        requires=_JOB_SERVICES,
        body_kind="json",
        invalid_code="invalid_edit_promote",
        store_error=("edit_session_store_error", "edit turn promotion could not be enqueued"),
        response_model=EditSessionTurnPromoteResponse,
        response_status=int(HTTPStatus.ACCEPTED),
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/edit-sessions/{session_id}/turns/{turn_id}/retry",
        matches=lambda _path, _q, parts: len(parts) == 6 and parts[:2] == ["v1", "edit-sessions"] and parts[3] == "turns" and parts[5] == "retry",
        handler=post_edit_session_turn_retry,
        summary="Retry an edit turn",
        tag="edit-sessions",
        requires=_JOB_SERVICES,
        body_kind="json",
        invalid_code="invalid_edit_turn",
        store_error=("edit_session_store_error", "edit turn retry could not be enqueued"),
        response_model=EditSessionTurnAcceptedResponse,
        response_status=int(HTTPStatus.ACCEPTED),
    ),
    ApiRoute(
        method="DELETE",
        openapi_path="/v1/edit-sessions/{session_id}/turns/{turn_id}",
        matches=lambda _path, q, parts: len(parts) == 5 and parts[:2] == ["v1", "edit-sessions"] and parts[3] == "turns" and not q,
        handler=delete_edit_session_turn,
        summary="Delete a turn from an edit session",
        tag="edit-sessions",
        requires=("submitted_jobs",),
        store_error=("edit_session_store_error", "edit turn could not be deleted"),
        response_model=EditSessionEnvelope,
    ),
    ApiRoute(
        method="DELETE",
        openapi_path="/v1/edit-sessions/{session_id}",
        matches=lambda _path, q, parts: len(parts) == 3 and parts[:2] == ["v1", "edit-sessions"] and not q,
        handler=delete_edit_session,
        summary="Delete an edit session and cancel queued turns",
        tag="edit-sessions",
        requires=("submitted_jobs",),
        store_error=("edit_session_store_error", "edit session could not be deleted"),
        response_status=int(HTTPStatus.NO_CONTENT),
    ),
)
