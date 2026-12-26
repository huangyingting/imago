"""HTTP API routes. Conversational multi-turn image editing sessions."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any

from ..edit_sessions import (
    create_edit_session,
    delete_edit_turn,
    promote_edit_turn,
    rename_edit_session,
    retry_edit_turn,
    submit_edit_turn,
)
from ..image_catalog import InvalidImageRequest


class EditSessionRoutes:
    """Conversational multi-turn image editing endpoints."""

    def _installed_models_snapshot(self) -> tuple[Any, list[str]]:
        snapshot = self.api.defaults_service.config_snapshot()
        options = self.api.defaults_service.composer_options(snapshot)
        return snapshot, list(options.get("models") or ())

    def _references_unavailable(self) -> bool:
        """Whether edit sessions cannot store references; the refusal is
        then already sent."""
        if self.identity_references is not None:
            return False
        self._error(
            HTTPStatus.SERVICE_UNAVAILABLE,
            "references_unavailable",
            "reference image storage is unavailable",
        )
        return True

    def _get_edit_sessions(self, target: Any, parts: list[str]) -> None:
        limit = self._limit(self._query(target.query, {"limit"}), 30)
        sessions = self.edit_sessions.list_recent(limit)
        self._json(
            HTTPStatus.OK,
            {
                "sessions": [
                    self.api.run_service.edit_session_payload(session, include_turns=False)
                    for session in sessions
                ]
            },
        )

    def _get_edit_session(self, target: Any, parts: list[str]) -> None:
        if target.query:
            raise InvalidImageRequest(
                "edit session detail does not accept query parameters"
            )
        session = self.edit_sessions.get(parts[2])
        self._json(
            HTTPStatus.OK,
            {"session": self.api.run_service.edit_session_payload(session, include_turns=True)},
        )

    def _patch_edit_session(self, parts: list[str], payload: Any) -> None:
        session = rename_edit_session(
            parts[2],
            payload,
            sessions=self.edit_sessions,
        )
        self._json(
            HTTPStatus.OK,
            {"session": self.api.run_service.edit_session_payload(session, include_turns=True)},
        )

    def _post_edit_sessions(self, payload: Any) -> None:
        if self._references_unavailable():
            return
        snapshot, installed_models = self._installed_models_snapshot()
        with self.identity_references.submission_guard():
            session = create_edit_session(
                payload,
                sessions=self.edit_sessions,
                identity_references=self.identity_references,
                submitted_jobs=self.submitted_jobs,
                catalog=self.catalog,
                base_config=snapshot,
                installed_models=installed_models,
            )
        self.api.run_service.prune_edit_sessions()
        self._json(
            HTTPStatus.CREATED,
            {"session": self.api.run_service.edit_session_payload(session, include_turns=True)},
        )

    def _post_edit_session_turn(self, parts: list[str], payload: Any) -> None:
        if self._references_unavailable():
            return
        snapshot, installed_models = self._installed_models_snapshot()
        with self.identity_references.submission_guard():
            session, turn = submit_edit_turn(
                parts[2],
                payload,
                sessions=self.edit_sessions,
                identity_references=self.identity_references,
                submitted_jobs=self.submitted_jobs,
                base_config=snapshot,
                installed_models=installed_models,
            )
        self._turn_accepted(session, turn)

    def _turn_accepted(self, session: dict[str, Any], turn: dict[str, Any]) -> None:
        hydrated = self.api.run_service.edit_session_payload(session, include_turns=True)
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
        session, promoted_job = promote_edit_turn(
            parts[2],
            parts[4],
            payload,
            sessions=self.edit_sessions,
            submitted_jobs=self.submitted_jobs,
            base_config=self.api.defaults_service.config_snapshot(),
        )
        self._json(
            HTTPStatus.ACCEPTED,
            {
                "session": self.api.run_service.edit_session_payload(session, include_turns=True),
                "job": promoted_job.as_json(),
            },
        )

    def _post_edit_session_turn_retry(
        self,
        parts: list[str],
        payload: Any,
    ) -> None:
        if self._references_unavailable():
            return
        snapshot, installed_models = self._installed_models_snapshot()
        with self.identity_references.submission_guard():
            session, turn = retry_edit_turn(
                parts[2],
                parts[4],
                payload,
                sessions=self.edit_sessions,
                identity_references=self.identity_references,
                submitted_jobs=self.submitted_jobs,
                base_config=snapshot,
                installed_models=installed_models,
            )
        self._turn_accepted(session, turn)

    def _delete_edit_session(self, parts: list[str]) -> None:
        # Like a workflow run: its queued turns are cancelled first, so none
        # renders into a session that is gone.
        self.api.run_service.delete_run(self.edit_sessions, parts[2], cancel_queued=True)
        self._headers(
            HTTPStatus.NO_CONTENT,
            "application/json",
            0,
        )

    def _delete_edit_session_turn(self, parts: list[str]) -> None:
        session = delete_edit_turn(
            parts[2],
            parts[4],
            sessions=self.edit_sessions,
            submitted_jobs=self.submitted_jobs,
        )
        self._json(
            HTTPStatus.OK,
            {"session": self.api.run_service.edit_session_payload(session, include_turns=True)},
        )
