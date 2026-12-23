"""HTTP API routes. Guided workflow templates and workflow runs."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from http import HTTPStatus
import sqlite3
from typing import Any

from ..http_api import InvalidImageRequest, logger
from ..jobs import InvalidJobRequest, SubmittedJobSchemaError
from ..workflow_templates import (
    InvalidWorkflowRunRequest,
    InvalidWorkflowTemplateRequest,
    ProtectedWorkflowTemplateError,
    TEMPLATE_STORE_VERSION,
    WorkflowRunNotFoundError,
    WorkflowTemplateNotFoundError,
    attach_workflow_job_ids,
    cancel_workflow_run_queued_jobs,
    compile_workflow_run,
    eligible_models_for_template,
    preview_workflow_run,
    retry_workflow_run_item,
)


class WorkflowRoutes:
    """Guided workflow templates and batch workflow runs."""

    def _template_payload_with_models(
        self,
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
        preferred = template.defaults.get("model")
        if isinstance(preferred, str) and preferred in eligible:
            recommended = preferred
        elif snapshot is not None and snapshot.dit_model_name in eligible:
            recommended = snapshot.dit_model_name
        else:
            recommended = eligible[0] if eligible else None
        payload["eligible_models"] = eligible
        payload["recommended_model"] = recommended
        return payload

    def _get_workflow_templates(self, target: Any, parts: list[str]) -> None:
        if target.query:
            raise InvalidImageRequest(
                "workflow-templates does not accept query parameters"
            )
        try:
            templates = self.workflow_templates.list_all()
            snapshot = None
            installed_models: list[str] = []
            model_backends: dict[str, Any] = {}
            sizes: list[dict[str, Any]] = []
            enhancement_presets: list[dict[str, Any]] = []
            if self.job_config is not None:
                with self.api._defaults_lock:
                    snapshot = replace(
                        self.job_config,
                        loras=list(self.job_config.loras),
                    )
                options = self.api._composer_options_for(snapshot)
                installed_models = list(options.get("models") or ())
                model_backends = dict(options.get("model_backends") or {})
                sizes = list(options.get("sizes") or ())
                enhancement_presets = list(
                    (options.get("enhancement") or {}).get("presets") or ()
                )
        except OSError:
            logger.exception("workflow template listing failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "workflow_template_store_error",
                "workflow templates are unavailable",
            )
            return
        self._json(
            HTTPStatus.OK,
            {
                "version": TEMPLATE_STORE_VERSION,
                "templates": [
                    self._template_payload_with_models(
                        template,
                        installed_models=installed_models,
                        model_backends=model_backends,
                        snapshot=snapshot,
                    )
                    for template in templates
                ],
                "installed_models": installed_models,
                "model_backends": model_backends,
                "sizes": sizes,
                "enhancement_presets": enhancement_presets,
            },
        )

    def _post_workflow_templates(self, payload: Any) -> None:
        try:
            template = self.workflow_templates.create(payload)
        except InvalidWorkflowTemplateRequest as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_workflow_template",
                str(exc),
            )
            return
        except OSError:
            logger.exception("workflow template creation failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "workflow_template_store_error",
                "workflow templates are unavailable",
            )
            return
        self._json(
            HTTPStatus.CREATED,
            {"template": template.as_json()},
        )

    def _put_workflow_template(self, parts: list[str], payload: Any) -> None:
        try:
            template = self.workflow_templates.update(parts[2], payload)
        except ProtectedWorkflowTemplateError as exc:
            self._error(
                HTTPStatus.CONFLICT,
                "protected_workflow_template",
                str(exc),
            )
            return
        except WorkflowTemplateNotFoundError:
            self._error(
                HTTPStatus.NOT_FOUND,
                "workflow_template_not_found",
                "workflow template not found",
            )
            return
        except InvalidWorkflowTemplateRequest as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_workflow_template",
                str(exc),
            )
            return
        except OSError:
            logger.exception("workflow template update failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "workflow_template_store_error",
                "workflow templates are unavailable",
            )
            return
        self._json(
            HTTPStatus.OK,
            {"template": template.as_json()},
        )

    def _delete_workflow_template(self, parts: list[str]) -> None:
        try:
            self.workflow_templates.delete(parts[2])
        except ProtectedWorkflowTemplateError as exc:
            self._error(
                HTTPStatus.CONFLICT,
                "protected_workflow_template",
                str(exc),
            )
            return
        except WorkflowTemplateNotFoundError:
            self._error(
                HTTPStatus.NOT_FOUND,
                "workflow_template_not_found",
                "workflow template not found",
            )
            return
        except OSError:
            logger.exception("workflow template deletion failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "workflow_template_store_error",
                "workflow templates are unavailable",
            )
            return
        self._headers(
            HTTPStatus.NO_CONTENT,
            "application/json",
            0,
        )

    def _get_workflow_runs(self, target: Any, parts: list[str]) -> None:
        if self.submitted_jobs is None or self.job_config is None:
            self._error(
                HTTPStatus.NOT_FOUND,
                "not_found",
                "workflow runs are not enabled",
            )
            return
        query = self._query(target.query, {"limit"})
        try:
            limit = int(query.get("limit", 20))
            runs = self.workflow_runs.list_recent(limit)
        except (InvalidWorkflowRunRequest, ValueError) as exc:
            raise InvalidImageRequest(str(exc)) from exc
        except (OSError, sqlite3.DatabaseError):
            logger.exception("workflow run listing failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "workflow_run_store_error",
                "workflow runs are unavailable",
            )
            return
        self._json(
            HTTPStatus.OK,
            {
                "runs": [
                    self.api._workflow_run_payload(run, include_items=False)
                    for run in runs
                ]
            },
        )

    def _get_workflow_run(self, target: Any, parts: list[str]) -> None:
        if target.query:
            raise InvalidImageRequest(
                "workflow run detail does not accept query parameters"
            )
        if self.submitted_jobs is None or self.job_config is None:
            self._error(
                HTTPStatus.NOT_FOUND,
                "not_found",
                "workflow runs are not enabled",
            )
            return
        try:
            run = self.workflow_runs.get(parts[2])
        except WorkflowRunNotFoundError as exc:
            self._error(
                HTTPStatus.NOT_FOUND,
                "workflow_run_not_found",
                str(exc.args[0]),
            )
            return
        except (OSError, sqlite3.DatabaseError):
            logger.exception("workflow run lookup failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "workflow_run_store_error",
                "workflow runs are unavailable",
            )
            return
        self._json(
            HTTPStatus.OK,
            {"run": self.api._workflow_run_payload(run, include_items=True)},
        )

    def _post_workflow_run_preview(self, payload: Any) -> None:
        try:
            with self.api._defaults_lock:
                preview = preview_workflow_run(
                    payload,
                    self.workflow_templates,
                    self.job_config,
                )
        except WorkflowTemplateNotFoundError as exc:
            self._error(
                HTTPStatus.NOT_FOUND,
                "workflow_template_not_found",
                str(exc.args[0]),
            )
            return
        except (InvalidWorkflowRunRequest, InvalidJobRequest) as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_workflow_run",
                str(exc),
            )
            return
        self._json(HTTPStatus.OK, {"preview": preview})

    def _post_workflow_runs(self, payload: Any) -> None:
        run: dict[str, Any] | None = None
        identity_guard = (
            self.identity_references.submission_guard()
            if self.identity_references is not None
            else nullcontext()
        )
        try:
            with self.api._defaults_lock, identity_guard:
                plan, requests = compile_workflow_run(
                    payload,
                    self.workflow_templates,
                    self.job_config,
                )

                def persist_plan(
                    staged: Any,
                    transaction: sqlite3.Connection,
                ) -> None:
                    nonlocal run
                    run = self.workflow_runs.create(
                        attach_workflow_job_ids(
                            plan,
                            [job.job_id for job in staged],
                        ),
                        connection=transaction,
                    )

                self.submitted_jobs.submit_many(
                    requests,
                    self.job_config,
                    identity_resolver=(
                        self.identity_references.resolve
                        if self.identity_references is not None
                        else None
                    ),
                    before_commit=persist_plan,
                )
        except WorkflowTemplateNotFoundError as exc:
            self._error(
                HTTPStatus.NOT_FOUND,
                "workflow_template_not_found",
                str(exc.args[0]),
            )
            return
        except (InvalidWorkflowRunRequest, InvalidJobRequest) as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_workflow_run",
                str(exc),
            )
            return
        except (OSError, sqlite3.DatabaseError, SubmittedJobSchemaError):
            logger.exception("workflow run creation failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "workflow_run_store_error",
                "workflow run could not be created",
            )
            return
        if run is None:
            raise RuntimeError("workflow run was not persisted")
        self._json(
            HTTPStatus.ACCEPTED,
            {"run": self.api._workflow_run_payload(run, include_items=True)},
        )

    def _post_workflow_run_item_retry(
        self,
        parts: list[str],
        payload: Any,
    ) -> None:
        try:
            item_index = int(parts[4])
        except ValueError:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_workflow_run",
                "item index must be an integer",
            )
            return
        identity_guard = (
            self.identity_references.submission_guard()
            if self.identity_references is not None
            else nullcontext()
        )
        try:
            with self.api._defaults_lock, identity_guard:
                updated = retry_workflow_run_item(
                    parts[2],
                    item_index,
                    payload,
                    runs=self.workflow_runs,
                    submitted_jobs=self.submitted_jobs,
                    base_config=self.job_config,
                    identity_resolver=(
                        self.identity_references.resolve
                        if self.identity_references is not None
                        else None
                    ),
                )
        except WorkflowRunNotFoundError as exc:
            self._error(
                HTTPStatus.NOT_FOUND,
                "workflow_run_not_found",
                str(exc.args[0]),
            )
            return
        except (InvalidWorkflowRunRequest, InvalidJobRequest) as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_workflow_run",
                str(exc),
            )
            return
        except (OSError, sqlite3.DatabaseError, SubmittedJobSchemaError):
            logger.exception("workflow run item retry failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "workflow_run_store_error",
                "workflow item retry could not be enqueued",
            )
            return
        self._json(
            HTTPStatus.ACCEPTED,
            {"run": self.api._workflow_run_payload(updated, include_items=True)},
        )

    def _post_workflow_run_cancel(self, parts: list[str]) -> None:
        try:
            updated, cancelled = cancel_workflow_run_queued_jobs(
                parts[2],
                runs=self.workflow_runs,
                submitted_jobs=self.submitted_jobs,
            )
        except WorkflowRunNotFoundError as exc:
            self._error(
                HTTPStatus.NOT_FOUND,
                "workflow_run_not_found",
                str(exc.args[0]),
            )
            return
        except (OSError, sqlite3.DatabaseError):
            logger.exception("workflow run cancellation failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "workflow_run_store_error",
                "workflow run could not be cancelled",
            )
            return
        self._json(
            HTTPStatus.OK,
            {
                "run": self.api._workflow_run_payload(updated, include_items=True),
                "cancelled_job_ids": cancelled,
            },
        )

    def _delete_workflow_run(self, parts: list[str], target: Any) -> None:
        if target.query:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "workflow run deletion does not accept query parameters",
            )
            return
        if self.submitted_jobs is None or self.job_config is None:
            self._error(
                HTTPStatus.NOT_FOUND,
                "not_found",
                "workflow runs are not enabled",
            )
            return
        try:
            cancel_workflow_run_queued_jobs(
                parts[2],
                runs=self.workflow_runs,
                submitted_jobs=self.submitted_jobs,
            )
            self.workflow_runs.delete(parts[2])
        except WorkflowRunNotFoundError as exc:
            self._error(
                HTTPStatus.NOT_FOUND,
                "workflow_run_not_found",
                str(exc.args[0]),
            )
            return
        except (OSError, sqlite3.DatabaseError):
            logger.exception("workflow run deletion failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "workflow_run_store_error",
                "workflow run could not be deleted",
            )
            return
        self._headers(
            HTTPStatus.NO_CONTENT,
            "application/json",
            0,
        )
