"""Transport-agnostic control-plane container wiring stores and services."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..access_tokens import AccessTokenStore
from ..auth.config import AuthConfig
from ..auth.service import AuthService
from ..comparison_runs import ComparisonStore
from ..db.engine import ControlPlaneDatabase
from ..deployment import DEPLOYMENT_JOURNAL_ENV, DEPLOYMENT_MARKER_ENV
from ..edit_sessions import EditSessionStore
from ..events import DEFAULT_MAX_SUBSCRIBERS, EventHub
from ..api.routes.regions import RedrawPreviewStore
from ..identity_references import IdentityReferenceStore
from ..image_catalog import ImageCatalog
from ..image_description import ImageDescription
from ..jobs import SubmittedJobQueue
from ..output_paths import job_scope_from_subdir
from ..recipes import RecipeStore
from ..run_store import RunStore
from ..runtime_status import RuntimeStatus
from ..workflow_runs import WorkflowRunStore
from ..workflow_templates import WorkflowTemplateStore
from .defaults import DefaultsService
from .runs import RunManagementService
from .storage import StorageStatusService

if TYPE_CHECKING:
    from ..workflow_config import WorkflowConfig

logger = logging.getLogger(__name__)


class ControlPlane:
    """Owns stores, services, event publishing, and shared control-plane gates."""

    def __init__(
        self,
        *,
        catalog: ImageCatalog,
        status: RuntimeStatus,
        submitted_jobs: SubmittedJobQueue | None = None,
        job_config: WorkflowConfig | None = None,
        deployment_marker: str | os.PathLike[str] | None = None,
        max_event_streams: int = DEFAULT_MAX_SUBSCRIBERS,
        image_describer: Callable[[bytes, str], ImageDescription] | None = None,
        backfill_thumbnails: bool = True,
        recipes: RecipeStore | None = None,
        config_path: str | os.PathLike[str] | None = None,
        config_valid: dict[str, str] | None = None,
        identity_references: IdentityReferenceStore | None = None,
        comparison_store: ComparisonStore | None = None,
        workflow_templates: WorkflowTemplateStore | None = None,
        workflow_run_store: WorkflowRunStore | None = None,
        edit_session_store: EditSessionStore | None = None,
        region_redrawer: Callable[..., Any] | None = None,
        auth_config: AuthConfig | None = None,
        auth_service: AuthService | None = None,
        db: ControlPlaneDatabase | None = None,
    ) -> None:
        self.backfill_thumbnails = backfill_thumbnails
        self.catalog = catalog
        # The control-plane database holds accounts, sessions and tokens; images
        # live only in the blob store.
        self._owns_db = db is None
        self.db = db if db is not None else ControlPlaneDatabase(catalog.state_dir)
        self.blob_store = catalog.blob_store
        self.status = status
        self.favorites = catalog.favorites
        self.access_tokens = AccessTokenStore(self.db)
        resolved_auth_config = auth_config
        if resolved_auth_config is None and job_config is not None and job_config.auth_config:
            resolved_auth_config = AuthConfig.from_mapping(job_config.auth_config)
        self.auth = auth_service or AuthService(self.db, resolved_auth_config)
        self.image_describer = image_describer
        self.submitted_jobs = submitted_jobs
        self.job_config = job_config
        self.workflow_templates = workflow_templates or WorkflowTemplateStore(
            catalog.state_dir
        )
        self.workflow_runs = self._run_store(
            workflow_run_store, WorkflowRunStore, "workflow run"
        )
        self.edit_sessions = self._run_store(
            edit_session_store, EditSessionStore, "edit session"
        )
        self.comparisons = self._run_store(
            comparison_store, ComparisonStore, "comparison"
        )
        self.identity_references = (
            identity_references
            if identity_references is not None
            else (
                IdentityReferenceStore(
                    catalog.state_dir,
                    lambda: (
                        set(submitted_jobs.active_reference_ids())
                        | self.workflow_runs.protected_reference_ids()
                        | self.edit_sessions.protected_reference_ids()
                    ),
                )
                if submitted_jobs is not None and job_config is not None
                else None
            )
        )
        self.recipes = recipes or RecipeStore(
            catalog.state_dir,
            default_recipe_id=(
                job_config.default_recipe_id
                if job_config is not None
                else "default"
            ),
            initial_config=job_config,
        )

        self.defaults_service = DefaultsService(
            recipes=self.recipes,
            job_config=self.job_config,
            config_path=config_path,
            config_valid=config_valid,
        )
        self.storage_service = StorageStatusService(self.catalog)
        self.run_service = RunManagementService(
            catalog=self.catalog,
            favorites=self.favorites,
            submitted_jobs=self.submitted_jobs,
            job_config=self.job_config,
            comparisons=self.comparisons,
            workflow_runs=self.workflow_runs,
            edit_sessions=self.edit_sessions,
        )

        configured_marker = (
            os.environ.get(DEPLOYMENT_MARKER_ENV)
            if deployment_marker is None
            else os.fspath(deployment_marker)
        )
        self.deployment_marker = (
            Path(configured_marker).expanduser() if configured_marker else None
        )
        configured_journal = os.environ.get(DEPLOYMENT_JOURNAL_ENV)
        self.deployment_journal = (
            Path(configured_journal).expanduser() if configured_journal else None
        )

        self.description_gate = threading.Lock()
        self.region_redrawer = region_redrawer
        self.region_analysis_lock = threading.Lock()
        self.region_redraw_gate = threading.Lock()
        self.region_previews = RedrawPreviewStore()
        # A process-specific microsecond epoch prevents replaying stale cursors.
        self.events = EventHub(
            max_subscribers=max_event_streams,
            initial_sequence=time.time_ns() // 1_000,
        )
        try:
            purged = self.catalog.trash.purge_expired()
        except OSError as exc:
            logger.warning("could not purge expired trash entries: %s", exc)
        else:
            if purged:
                logger.info("purged %d expired trash entries", purged)
        self.catalog.add_listener(self._publish_catalog_changes)

    def _publish_catalog_changes(self, updated: list[Any], removed: list[str]) -> None:
        """Tell browsers about images the store gained or lost outside the
        service's own writes (a file copied in or deleted by hand)."""
        payload: dict[str, Any] = {"outputs": [record.key for record in updated], "count": len(updated)}
        if removed:
            payload["deleted"] = removed
        self.events.publish("images", payload)

    def _run_store(
        self,
        store: RunStore | None,
        kind: type[RunStore],
        label: str,
    ) -> RunStore:
        """Return ``store`` (sharing the jobs database) or construct one."""
        if store is None:
            return kind(
                self.catalog.state_dir,
                database_path=(
                    self.submitted_jobs.path
                    if self.submitted_jobs is not None
                    else None
                ),
            )
        if (
            self.submitted_jobs is not None
            and store.path != self.submitted_jobs.path.resolve()
        ):
            raise ValueError(
                f"{label} store and submitted jobs must share a database"
            )
        return store

    def publish_status(self, reason: str, payload: dict[str, Any]) -> None:
        snapshot = dict(payload)
        outputs = snapshot.pop("outputs", None)
        if reason in {"completed", "outputs"}:
            registered = bool(outputs) and self.catalog.register_outputs(
                outputs
            )
            if not registered:
                self.catalog.invalidate()
                if outputs:
                    logger.warning(
                        "completed outputs could not be registered directly"
                    )
        snapshot["storage"] = self.storage_service.snapshot(
            force=reason in {"completed", "outputs"}
        )
        self.events.publish("status", snapshot)
        if reason in {"completed", "outputs"} and outputs:
            self.events.publish(
                "images",
                {"outputs": list(outputs), "count": len(outputs)},
            )

    def publish_job(self, event: str, job: Any) -> None:
        payload: dict[str, Any] = {"event": event, "job": job.as_json()}
        scope = job_scope_from_subdir(job.output_subdir)
        if scope is not None:
            payload["scope"] = scope
        if self.submitted_jobs is not None:
            try:
                payload["counts"] = self.submitted_jobs.counts()
            except Exception:  # pragma: no cover - counts are advisory
                logger.debug("job counts unavailable for event", exc_info=True)
        if event == "cancelled":
            for store in (self.workflow_runs, self.edit_sessions):
                if store is not None and store.mark_cancelled(
                    job.job_id, job.output_subdir
                ):
                    break
        self.events.publish("jobs", payload)

    def attach_observers(self) -> None:
        self.status.set_observer(self.publish_status)
        if self.submitted_jobs is not None:
            self.submitted_jobs.set_change_callback(self.publish_job)

    def detach_observers(self) -> None:
        self.status.set_observer(None)
        if self.submitted_jobs is not None:
            self.submitted_jobs.set_change_callback(None)

    def start_background_work(self) -> None:
        if self.submitted_jobs is not None:
            self.run_service.prune_all()
        if self.backfill_thumbnails:
            threading.Thread(
                target=self._backfill_thumbnails,
                name="thumbnail-backfill",
                daemon=True,
            ).start()
            if self.job_config is not None:
                threading.Thread(
                    target=self.defaults_service.warm_caches,
                    kwargs={"include_comparisons": self.submitted_jobs is not None},
                    name="composer-options-warm",
                    daemon=True,
                ).start()

    def _backfill_thumbnails(self) -> None:
        try:
            self.catalog.warm_missing_thumbnails()
        except Exception:  # pragma: no cover - advisory background work
            logger.exception("thumbnail backfill failed")

    def close(self) -> None:
        self.detach_observers()
        self.events.close()
        if self._owns_db:
            self.db.close()
