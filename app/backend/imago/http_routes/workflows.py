"""HTTP API routes. Guided workflow templates and workflow runs."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from http import HTTPStatus
import sqlite3
from typing import Any

from ..http_api import ImageNotFoundError, InvalidImageRequest, logger
from ..identity_references import InvalidIdentityReference
from ..jobs import InvalidJobRequest, JobNotFoundError, SubmittedJobSchemaError
from ..backends.base import BACKEND_TOGGLES, FEATURE_SETTINGS
from ..workflow_templates import (
    TEMPLATE_CATEGORIES,
    InvalidWorkflowRunRequest,
    InvalidWorkflowTemplateRequest,
    MAX_OUTPUT_SIDE,
    MAX_RUN_ITEMS,
    MIN_OUTPUT_SIDE,
    ProtectedWorkflowTemplateError,
    TEMPLATE_STORE_VERSION,
    WorkflowRunNotFoundError,
    WorkflowTemplateNotFoundError,
    attach_workflow_job_ids,
    cancel_workflow_run_queued_jobs,
    compile_workflow_run,
    eligible_models_for_template,
    preview_workflow_run,
    recommend_model_for_template,
    retry_workflow_run_item,
)

_IMAGE_FORMAT_CONTENT_TYPES = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "WEBP": "image/webp",
}



def catalog_vocabulary() -> dict[str, Any]:
    """The bounds, template categories (in display order) and backend toggle
    labels the template catalog publishes."""
    return {
        # The most images one template slot may take.
        "max_slot_items": MAX_RUN_ITEMS,
        # Bounds of a requested output width or height.
        "output_side": {"min": MIN_OUTPUT_SIDE, "max": MAX_OUTPUT_SIDE},
        "categories": [{"id": category, "label": label} for category, label in TEMPLATE_CATEGORIES],
        "toggle_labels": {name: FEATURE_SETTINGS[name].label for name in BACKEND_TOGGLES},
    }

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
        recommended = recommend_model_for_template(
            template,
            eligible,
            model_backends,
            default_model=snapshot.dit_model_name if snapshot is not None else None,
        )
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
                **catalog_vocabulary(),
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

    def _post_workflow_run_export_references(
        self,
        parts: list[str],
        payload: Any,
    ) -> None:
        if self.identity_references is None:
            self._error(
                HTTPStatus.NOT_FOUND,
                "not_found",
                "reference storage is not enabled",
            )
            return
        if payload is None:
            payload = {}
        if not isinstance(payload, dict):
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_workflow_run",
                "export payload must be a JSON object",
            )
            return
        kind = payload.get("kind", "source")
        if kind not in {"source", "identity"}:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_workflow_run",
                "kind must be 'source' or 'identity'",
            )
            return
        raw_indices = payload.get("item_indices")
        selected_indices: list[int] | None = None
        if raw_indices is not None:
            if not isinstance(raw_indices, list) or not raw_indices:
                self._error(
                    HTTPStatus.BAD_REQUEST,
                    "invalid_workflow_run",
                    "item_indices must be a non-empty list of integers",
                )
                return
            seen: set[int] = set()
            selected_indices = []
            for entry in raw_indices:
                if isinstance(entry, bool) or not isinstance(entry, int) or entry < 0:
                    self._error(
                        HTTPStatus.BAD_REQUEST,
                        "invalid_workflow_run",
                        "item_indices must contain non-negative integers",
                    )
                    return
                if entry not in seen:
                    seen.add(entry)
                    selected_indices.append(entry)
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
            logger.exception("workflow run lookup failed during reference export")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "workflow_run_store_error",
                "workflow run could not be loaded",
            )
            return

        items = list(run.get("items") or ())
        if selected_indices is not None:
            if any(idx >= len(items) for idx in selected_indices):
                self._error(
                    HTTPStatus.BAD_REQUEST,
                    "invalid_workflow_run",
                    "item index out of range for workflow run",
                )
                return
            chosen_items = [items[idx] for idx in selected_indices]
        else:
            chosen_items = items

        references: list[dict[str, Any]] = []
        skipped_indices: list[int] = []
        for item in chosen_items:
            idx = int(item.get("index", 0))
            job_id = item.get("job_id")
            if not isinstance(job_id, str):
                skipped_indices.append(idx)
                continue
            try:
                job = self.submitted_jobs.get(job_id)
            except JobNotFoundError:
                skipped_indices.append(idx)
                continue
            if job.state != "succeeded" or not job.result_paths:
                skipped_indices.append(idx)
                continue
            try:
                record = self.catalog.resolve_output_path(job.result_paths[0])
                content_type = _IMAGE_FORMAT_CONTENT_TYPES.get(
                    record.image_format.upper()
                )
                if content_type is None:
                    skipped_indices.append(idx)
                    continue
                data = record.path.read_bytes()
                if kind == "source":
                    ref = self.identity_references.put_edit(data, content_type, "source")
                else:
                    ref = self.identity_references.put(data, content_type)
            except (
                ImageNotFoundError,
                InvalidImageRequest,
                InvalidIdentityReference,
                OSError,
            ):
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
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_workflow_run",
                "no completed output images are available to chain into a next workflow",
            )
            return

        self._json(
            HTTPStatus.OK,
            {
                "run_id": run["id"],
                "kind": kind,
                "references": references,
                "skipped_indices": skipped_indices,
            },
        )

    def _post_workflow_references_from_images(self, payload: Any) -> None:
        if self.identity_references is None:
            self._error(
                HTTPStatus.NOT_FOUND,
                "not_found",
                "reference storage is not enabled",
            )
            return
        if not isinstance(payload, dict):
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_workflow_run",
                "import payload must be a JSON object",
            )
            return
        kind = payload.get("kind", "source")
        if kind not in {"source", "identity", "mask"}:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_workflow_run",
                "kind must be 'source', 'identity', or 'mask'",
            )
            return
        raw_ids = payload.get("image_ids")
        if not isinstance(raw_ids, list) or not raw_ids:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_workflow_run",
                "image_ids must be a non-empty list of catalog image IDs",
            )
            return
        if len(raw_ids) > MAX_RUN_ITEMS:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_workflow_run",
                f"at most {MAX_RUN_ITEMS} images may be imported per request",
            )
            return
        deduped_ids: list[str] = []
        seen_ids: set[str] = set()
        for entry in raw_ids:
            if not isinstance(entry, str) or not entry.strip():
                self._error(
                    HTTPStatus.BAD_REQUEST,
                    "invalid_workflow_run",
                    "image_ids must contain non-empty strings",
                )
                return
            normalized = entry.strip()
            if normalized not in seen_ids:
                seen_ids.add(normalized)
                deduped_ids.append(normalized)

        references: list[dict[str, Any]] = []
        skipped_ids: list[str] = []
        for image_id in deduped_ids:
            try:
                record = self.catalog.get(image_id)
                content_type = _IMAGE_FORMAT_CONTENT_TYPES.get(
                    record.image_format.upper()
                )
                if content_type is None:
                    skipped_ids.append(image_id)
                    continue
                data = record.path.read_bytes()
                if kind in {"source", "mask"}:
                    ref = self.identity_references.put_edit(data, content_type, kind)
                else:
                    ref = self.identity_references.put(data, content_type)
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
                    "source_label": record.path.name,
                }
            )

        if not references:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_workflow_run",
                "none of the requested gallery images could be imported as references",
            )
            return

        self._json(
            HTTPStatus.OK,
            {
                "kind": kind,
                "references": references,
                "skipped_ids": skipped_ids,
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
