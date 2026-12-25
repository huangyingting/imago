"""HTTP API routes. Guided workflow templates and workflow runs."""

from __future__ import annotations

from contextlib import nullcontext
from http import HTTPStatus
import sqlite3
from typing import Any

from ..image_catalog import ImageNotFoundError, InvalidImageRequest
from ..identity_references import InvalidIdentityReference
from ..jobs import JobNotFoundError
from ..job_requests import InvalidJobRequest, SubmittedJobSchemaError
from ..workflow_templates import (
    TEMPLATE_CATEGORIES,
    InvalidWorkflowRunRequest,
    MAX_OUTPUT_SIDE,
    MAX_RUN_ITEMS,
    MIN_OUTPUT_SIDE,
    TEMPLATE_STORE_VERSION,
    WorkflowTemplateNotFoundError,
    eligible_models_for_template,
    recommend_model_for_template,
    resolve_template_preview_path,
)
from ..workflow_runs import (
    attach_workflow_job_ids,
    cancel_workflow_run_queued_jobs,
    compile_workflow_run,
    parse_reference_export,
    preview_workflow_run,
    promote_workflow_run_items,
    retry_failed_workflow_run_items,
    retry_workflow_run_item,
)
from . import requires




def catalog_vocabulary() -> dict[str, Any]:
    """The bounds and template categories (in display order) the template
    catalog publishes."""
    return {
        # The most images one template slot may take.
        "max_slot_items": MAX_RUN_ITEMS,
        # Bounds of a requested output width or height.
        "output_side": {"min": MIN_OUTPUT_SIDE, "max": MAX_OUTPUT_SIDE},
        "categories": [{"id": category, "label": label} for category, label in TEMPLATE_CATEGORIES],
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

    def _get_workflow_template_preview(self, target: Any, parts: list[str]) -> None:
        if target.query:
            self._error(
                HTTPStatus.NOT_FOUND,
                "workflow_template_preview_not_found",
                "template preview not found",
            )
            return
        try:
            custom_root = (
                self.workflow_templates.preview_root
                if self.workflow_templates is not None
                else None
            )
            path, content_type = resolve_template_preview_path(
                parts[2],
                parts[4],
                custom_preview_root=custom_root,
            )
        except WorkflowTemplateNotFoundError:
            self._error(
                HTTPStatus.NOT_FOUND,
                "workflow_template_preview_not_found",
                "template preview not found",
            )
            return
        stat = path.stat()
        self._file(
            path,
            content_type,
            cache_control="public, max-age=31536000, immutable",
            etag=f'"{parts[2]}-{parts[4]}-{stat.st_size}-{stat.st_mtime_ns}"',
        )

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
                    snapshot = self.job_config.snapshot()
                options = self.api._composer_options_for(snapshot)
                installed_models = list(options.get("models") or ())
                model_backends = dict(options.get("model_backends") or {})
                sizes = list(options.get("sizes") or ())
                enhancement_presets = list(
                    (options.get("enhancement") or {}).get("presets") or ()
                )
        except OSError:
            self._server_error(
                "workflow_template_store_error",
                "workflow templates are unavailable",
                "workflow template listing failed",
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
        except OSError:
            self._server_error(
                "workflow_template_store_error",
                "workflow templates are unavailable",
                "workflow template creation failed",
            )
            return
        self._json(
            HTTPStatus.CREATED,
            {"template": template.as_json()},
        )

    def _put_workflow_template(self, parts: list[str], payload: Any) -> None:
        try:
            template = self.workflow_templates.update(parts[2], payload)
        except WorkflowTemplateNotFoundError:
            self._error(
                HTTPStatus.NOT_FOUND,
                "workflow_template_not_found",
                "workflow template not found",
            )
            return
        except OSError:
            self._server_error(
                "workflow_template_store_error",
                "workflow templates are unavailable",
                "workflow template update failed",
            )
            return
        self._json(
            HTTPStatus.OK,
            {"template": template.as_json()},
        )

    def _delete_workflow_template(self, parts: list[str]) -> None:
        try:
            self.workflow_templates.delete(parts[2])
        except WorkflowTemplateNotFoundError:
            self._error(
                HTTPStatus.NOT_FOUND,
                "workflow_template_not_found",
                "workflow template not found",
            )
            return
        except OSError:
            self._server_error(
                "workflow_template_store_error",
                "workflow templates are unavailable",
                "workflow template deletion failed",
            )
            return
        self._headers(
            HTTPStatus.NO_CONTENT,
            "application/json",
            0,
        )

    def _post_workflow_template_preview(self, parts: list[str], payload: Any) -> None:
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
            return self.catalog.get(raw.strip()).path

        def _resolve_ref_id(raw: object, field: str) -> Any:
            if self.identity_references is None:
                raise InvalidImageRequest("reference store is unavailable")
            if not isinstance(raw, str) or not raw.strip():
                raise InvalidImageRequest(f"{field} must be a non-empty reference ID")
            return self.identity_references.resolve(raw.strip())

        raw_image_ids = payload.get("image_ids") or []
        if not isinstance(raw_image_ids, list):
            raise InvalidImageRequest("image_ids must be a list")
        raw_labels = payload.get("labels") or []
        if not isinstance(raw_labels, list):
            raise InvalidImageRequest("labels must be a list")

        before_path = None
        if payload.get("before_image_id") is not None:
            before_path = _resolve_image_id(payload["before_image_id"], "before_image_id")
        elif payload.get("before_reference_id") is not None:
            before_path = _resolve_ref_id(payload["before_reference_id"], "before_reference_id")

        after_path = None
        if payload.get("after_image_id") is not None:
            after_path = _resolve_image_id(payload["after_image_id"], "after_image_id")

        input_path = None
        if payload.get("input_image_id") is not None:
            input_path = _resolve_image_id(payload["input_image_id"], "input_image_id")
        elif payload.get("input_reference_id") is not None:
            input_path = _resolve_ref_id(payload["input_reference_id"], "input_reference_id")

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
        elif before_path is not None and (after_path is not None or len(frame_sources) >= 1):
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
        aspect_ratio = raw_aspect.strip() if isinstance(raw_aspect, str) and raw_aspect.strip() else None

        try:
            template = self.workflow_templates.set_preview(
                parts[2],
                kind=kind,
                before_path=before_path,
                after_path=after_path,
                input_path=input_path,
                frame_sources=frame_sources,
                aspect_ratio=aspect_ratio,
            )
        except WorkflowTemplateNotFoundError:
            self._error(
                HTTPStatus.NOT_FOUND,
                "workflow_template_not_found",
                "workflow template not found",
            )
            return
        except OSError:
            self._server_error(
                "workflow_template_store_error",
                "workflow templates are unavailable",
                "workflow template preview save failed",
            )
            return
        self._json(HTTPStatus.OK, {"template": template.as_json()})

    def _delete_workflow_template_preview(self, parts: list[str]) -> None:
        try:
            template = self.workflow_templates.clear_preview(parts[2])
        except WorkflowTemplateNotFoundError:
            self._error(
                HTTPStatus.NOT_FOUND,
                "workflow_template_not_found",
                "workflow template not found",
            )
            return
        except OSError:
            self._server_error(
                "workflow_template_store_error",
                "workflow templates are unavailable",
                "workflow template preview deletion failed",
            )
            return
        self._json(HTTPStatus.OK, {"template": template.as_json()})

    @requires("submitted_jobs", "job_config")
    def _get_workflow_runs(self, target: Any, parts: list[str]) -> None:
        query = self._query(target.query, {"limit"})
        try:
            limit = int(query.get("limit", 20))
            runs = self.workflow_runs.list_recent(limit)
        except (InvalidWorkflowRunRequest, ValueError) as exc:
            raise InvalidImageRequest(str(exc)) from exc
        except (OSError, sqlite3.DatabaseError):
            self._server_error(
                "workflow_run_store_error",
                "workflow runs are unavailable",
                "workflow run listing failed",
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

    @requires("submitted_jobs", "job_config")
    def _get_workflow_run(self, target: Any, parts: list[str]) -> None:
        if target.query:
            raise InvalidImageRequest(
                "workflow run detail does not accept query parameters"
            )
        try:
            run = self.workflow_runs.get(parts[2])
        except (OSError, sqlite3.DatabaseError):
            self._server_error(
                "workflow_run_store_error",
                "workflow runs are unavailable",
                "workflow run lookup failed",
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
        except (InvalidWorkflowRunRequest, InvalidJobRequest) as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_workflow_run",
                str(exc),
            )
            return
        except (OSError, sqlite3.DatabaseError, SubmittedJobSchemaError):
            self._server_error(
                "workflow_run_store_error",
                "workflow run could not be created",
                "workflow run creation failed",
            )
            return
        if run is None:
            raise RuntimeError("workflow run was not persisted")
        self.api._prune_workflow_runs()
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
        except (InvalidWorkflowRunRequest, InvalidJobRequest) as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_workflow_run",
                str(exc),
            )
            return
        except (OSError, sqlite3.DatabaseError, SubmittedJobSchemaError):
            self._server_error(
                "workflow_run_store_error",
                "workflow item retry could not be enqueued",
                "workflow run item retry failed",
            )
            return
        self._json(
            HTTPStatus.ACCEPTED,
            {"run": self.api._workflow_run_payload(updated, include_items=True)},
        )

    def _post_workflow_run_cancel(self, parts: list[str]) -> None:
        try:
            # Under the lock a retry holds, so cancelling never writes back a
            # run snapshot older than a retry's.
            with self.api._defaults_lock:
                updated, cancelled = cancel_workflow_run_queued_jobs(
                    parts[2],
                    runs=self.workflow_runs,
                    submitted_jobs=self.submitted_jobs,
                )
        except (OSError, sqlite3.DatabaseError):
            self._server_error(
                "workflow_run_store_error",
                "workflow run could not be cancelled",
                "workflow run cancellation failed",
            )
            return
        self._json(
            HTTPStatus.OK,
            {
                "run": self.api._workflow_run_payload(updated, include_items=True),
                "cancelled_job_ids": cancelled,
            },
        )

    def _post_workflow_run_promote(
        self,
        parts: list[str],
        payload: Any,
    ) -> None:
        try:
            with self.api._defaults_lock:
                updated, promoted_job_ids = promote_workflow_run_items(
                    parts[2],
                    payload,
                    runs=self.workflow_runs,
                    submitted_jobs=self.submitted_jobs,
                    base_config=self.job_config,
                )
        except (InvalidWorkflowRunRequest, InvalidJobRequest) as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_workflow_run",
                str(exc),
            )
            return
        except (OSError, sqlite3.DatabaseError, SubmittedJobSchemaError):
            self._server_error(
                "workflow_run_store_error",
                "workflow run promotion could not be enqueued",
                "workflow run promotion failed",
            )
            return
        self._json(
            HTTPStatus.ACCEPTED,
            {
                "run": self.api._workflow_run_payload(updated, include_items=True),
                "promoted_job_ids": promoted_job_ids,
            },
        )

    def _post_workflow_run_retry_failed(self, parts: list[str]) -> None:
        identity_guard = (
            self.identity_references.submission_guard()
            if self.identity_references is not None
            else nullcontext()
        )
        try:
            with self.api._defaults_lock, identity_guard:
                updated, retried_indices = retry_failed_workflow_run_items(
                    parts[2],
                    runs=self.workflow_runs,
                    submitted_jobs=self.submitted_jobs,
                    base_config=self.job_config,
                    identity_resolver=(
                        self.identity_references.resolve
                        if self.identity_references is not None
                        else None
                    ),
                )
        except (InvalidWorkflowRunRequest, InvalidJobRequest) as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_workflow_run",
                str(exc),
            )
            return
        except (OSError, sqlite3.DatabaseError, SubmittedJobSchemaError):
            self._server_error(
                "workflow_run_store_error",
                "workflow run failed items could not be retried",
                "workflow run retry-failed failed",
            )
            return
        self._json(
            HTTPStatus.ACCEPTED,
            {
                "run": self.api._workflow_run_payload(updated, include_items=True),
                "retried_indices": retried_indices,
            },
        )

    def _export_item_reference(self, item: dict[str, Any], kind: str) -> Any:
        """Store a run item's first output image as a ``kind`` reference, or
        None when the item has no readable succeeded output."""
        job_id = item.get("job_id")
        if not isinstance(job_id, str):
            return None
        try:
            job = self.submitted_jobs.get(job_id)
        except JobNotFoundError:
            return None
        if job.state != "succeeded" or not job.result_paths:
            return None
        try:
            record = self.catalog.resolve_output_path(job.result_paths[0])
            return self.identity_references.put_file(record.path, "source" if kind == "source" else None)
        except (ImageNotFoundError, InvalidImageRequest, InvalidIdentityReference, OSError):
            return None

    @requires("identity_references")
    def _post_workflow_run_export_references(
        self,
        parts: list[str],
        payload: Any,
    ) -> None:
        try:
            kind, selected_indices = parse_reference_export(payload)
        except InvalidWorkflowRunRequest as exc:
            self._error(HTTPStatus.BAD_REQUEST, "invalid_workflow_run", str(exc))
            return
        try:
            run = self.workflow_runs.get(parts[2])
        except (OSError, sqlite3.DatabaseError):
            self._server_error(
                "workflow_run_store_error",
                "workflow run could not be loaded",
                "workflow run lookup failed during reference export",
            )
            return

        items = list(run["items"])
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
            ref = self._export_item_reference(item, kind)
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

    @requires("identity_references")
    def _post_workflow_references_from_images(self, payload: Any) -> None:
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
                ref = self.identity_references.put_file(record.path, kind if kind in {"source", "mask"} else None)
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

    @requires("submitted_jobs", "job_config")
    def _delete_workflow_run(self, parts: list[str], target: Any) -> None:
        if target.query:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "workflow run deletion does not accept query parameters",
            )
            return
        try:
            with self.api._defaults_lock:
                cancel_workflow_run_queued_jobs(
                    parts[2],
                    runs=self.workflow_runs,
                    submitted_jobs=self.submitted_jobs,
                )
                self.workflow_runs.delete(parts[2])
        except (OSError, sqlite3.DatabaseError):
            self._server_error(
                "workflow_run_store_error",
                "workflow run could not be deleted",
                "workflow run deletion failed",
            )
            return
        self._headers(
            HTTPStatus.NO_CONTENT,
            "application/json",
            0,
        )
