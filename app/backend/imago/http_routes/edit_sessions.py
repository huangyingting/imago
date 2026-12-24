"""HTTP API routes. Conversational multi-turn image editing sessions."""

from __future__ import annotations

from http import HTTPStatus
import sqlite3
from typing import Any

from ..edit_sessions import (
    InvalidEditSessionRequest,
    create_edit_session,
    promote_edit_turn,
    retry_edit_turn,
    submit_edit_turn,
)
from ..identity_references import InvalidIdentityReference
from ..image_catalog import ImageNotFoundError, InvalidImageRequest
from ..job_requests import InvalidJobRequest, SubmittedJobSchemaError
from . import requires


class EditSessionRoutes:
    """Conversational multi-turn image editing endpoints."""

    def _installed_models_snapshot(self) -> tuple[Any, list[str]]:
        if self.job_config is None:
            return None, []
        with self.api._defaults_lock:
            snapshot = self.job_config.snapshot()
        options = self.api._composer_options_for(snapshot)
        return snapshot, list(options.get("models") or ())

    @requires("submitted_jobs", "job_config")
    def _get_edit_sessions(self, target: Any, parts: list[str]) -> None:
        query = self._query(target.query, {"limit"})
        try:
            limit = int(query.get("limit", 30))
            sessions = self.edit_sessions.list_recent(limit)
        except (InvalidEditSessionRequest, ValueError) as exc:
            raise InvalidImageRequest(str(exc)) from exc
        except (OSError, sqlite3.DatabaseError):
            self._server_error(
                "edit_session_store_error",
                "edit sessions are unavailable",
                "edit session listing failed",
            )
            return
        self._json(
            HTTPStatus.OK,
            {
                "sessions": [
                    self.api._edit_session_payload(session, include_turns=False)
                    for session in sessions
                ]
            },
        )

    @requires("submitted_jobs", "job_config")
    def _get_edit_session(self, target: Any, parts: list[str]) -> None:
        if target.query:
            raise InvalidImageRequest(
                "edit session detail does not accept query parameters"
            )
        try:
            session = self.edit_sessions.get(parts[2])
        except (OSError, sqlite3.DatabaseError):
            self._server_error(
                "edit_session_store_error",
                "edit sessions are unavailable",
                "edit session lookup failed",
            )
            return
        self._json(
            HTTPStatus.OK,
            {"session": self.api._edit_session_payload(session, include_turns=True)},
        )

    def _post_edit_sessions(self, payload: Any) -> None:
        if self.identity_references is None:
            self._error(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "references_unavailable",
                "reference image storage is unavailable",
            )
            return
        identity_guard = self.identity_references.submission_guard()
        try:
            snapshot, installed_models = self._installed_models_snapshot()
            with self.api._defaults_lock, identity_guard:
                session = create_edit_session(
                    payload,
                    sessions=self.edit_sessions,
                    identity_references=self.identity_references,
                    submitted_jobs=self.submitted_jobs,
                    catalog=self.catalog,
                    base_config=snapshot or self.job_config,
                    installed_models=installed_models,
                )
        except ImageNotFoundError:
            raise
        except (InvalidEditSessionRequest, InvalidIdentityReference) as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_edit_session",
                str(exc),
            )
            return
        except (OSError, sqlite3.DatabaseError):
            self._server_error(
                "edit_session_store_error",
                "edit session could not be created",
                "edit session creation failed",
            )
            return
        self.api._prune_edit_sessions()
        self._json(
            HTTPStatus.CREATED,
            {"session": self.api._edit_session_payload(session, include_turns=True)},
        )

    def _post_edit_session_turn(self, parts: list[str], payload: Any) -> None:
        if self.identity_references is None:
            self._error(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "references_unavailable",
                "reference image storage is unavailable",
            )
            return
        identity_guard = self.identity_references.submission_guard()
        try:
            snapshot, installed_models = self._installed_models_snapshot()
            with self.api._defaults_lock, identity_guard:
                session, turn = submit_edit_turn(
                    parts[2],
                    payload,
                    sessions=self.edit_sessions,
                    identity_references=self.identity_references,
                    submitted_jobs=self.submitted_jobs,
                    base_config=snapshot or self.job_config,
                    installed_models=installed_models,
                )
        except (
            InvalidEditSessionRequest,
            InvalidIdentityReference,
            InvalidJobRequest,
        ) as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_edit_turn",
                str(exc),
            )
            return
        except (OSError, sqlite3.DatabaseError, SubmittedJobSchemaError):
            self._server_error(
                "edit_session_store_error",
                "edit turn could not be enqueued",
                "edit turn creation failed",
            )
            return
        hydrated = self.api._edit_session_payload(session, include_turns=True)
        hydrated_turn = next(
            (t for t in hydrated.get("turns", ()) if t["id"] == turn["id"]),
            None,
        )
        self._json(
            HTTPStatus.ACCEPTED,
            {"session": hydrated, "turn": hydrated_turn},
        )

    def _post_edit_session_turn_promote(
        self,
        parts: list[str],
        payload: Any,
    ) -> None:
        try:
            with self.api._defaults_lock:
                session, promoted_job = promote_edit_turn(
                    parts[2],
                    parts[4],
                    payload,
                    sessions=self.edit_sessions,
                    submitted_jobs=self.submitted_jobs,
                    base_config=self.job_config,
                )
        except (InvalidEditSessionRequest, InvalidJobRequest) as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_edit_promote",
                str(exc),
            )
            return
        except (OSError, sqlite3.DatabaseError, SubmittedJobSchemaError):
            self._server_error(
                "edit_session_store_error",
                "edit turn promotion could not be enqueued",
                "edit turn promotion failed",
            )
            return
        self._json(
            HTTPStatus.ACCEPTED,
            {
                "session": self.api._edit_session_payload(session, include_turns=True),
                "job": promoted_job.as_json(),
            },
        )

    def _post_edit_session_turn_retry(
        self,
        parts: list[str],
        payload: Any,
    ) -> None:
        if self.identity_references is None:
            self._error(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "references_unavailable",
                "reference image storage is unavailable",
            )
            return
        identity_guard = self.identity_references.submission_guard()
        try:
            snapshot, installed_models = self._installed_models_snapshot()
            with self.api._defaults_lock, identity_guard:
                session, turn = retry_edit_turn(
                    parts[2],
                    parts[4],
                    payload,
                    sessions=self.edit_sessions,
                    identity_references=self.identity_references,
                    submitted_jobs=self.submitted_jobs,
                    base_config=snapshot or self.job_config,
                    installed_models=installed_models,
                )
        except (
            InvalidEditSessionRequest,
            InvalidIdentityReference,
            InvalidJobRequest,
        ) as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_edit_turn",
                str(exc),
            )
            return
        except (OSError, sqlite3.DatabaseError, SubmittedJobSchemaError):
            self._server_error(
                "edit_session_store_error",
                "edit turn retry could not be enqueued",
                "edit turn retry failed",
            )
            return
        hydrated = self.api._edit_session_payload(session, include_turns=True)
        hydrated_turn = next(
            (t for t in hydrated.get("turns", ()) if t["id"] == turn["id"]),
            None,
        )
        self._json(
            HTTPStatus.ACCEPTED,
            {"session": hydrated, "turn": hydrated_turn},
        )

    def _delete_edit_session(self, parts: list[str]) -> None:
        try:
            self.edit_sessions.delete(parts[2])
        except (OSError, sqlite3.DatabaseError):
            self._server_error(
                "edit_session_store_error",
                "edit session could not be deleted",
                "edit session deletion failed",
            )
            return
        self._headers(
            HTTPStatus.NO_CONTENT,
            "application/json",
            0,
        )
