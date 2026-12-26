"""Run hydration, deletion, and retention cleanup across run stores."""

from __future__ import annotations

import logging
import shutil
import sqlite3
import threading
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..comparison_runs import ComparisonStore, summarize_comparison_run
from ..edit_sessions import EditSessionStore, summarize_edit_session
from ..favorites import FavoriteStore
from ..image_catalog import ImageCatalog, ImageNotFoundError, InvalidImageRequest
from ..jobs import SubmittedJob, SubmittedJobQueue
from ..output_paths import COMPARISON_OUTPUT_DIRECTORY, comparison_run_id_from_subdir
from ..run_store import RunStore
from ..workflow_runs import WorkflowRunStore, summarize_workflow_run

if TYPE_CHECKING:
    from ..workflow_config import WorkflowConfig

logger = logging.getLogger(__name__)


class RunManagementService:
    """Summarizes, deletes, and prunes comparison, workflow, and edit runs."""

    def __init__(
        self,
        *,
        catalog: ImageCatalog,
        favorites: FavoriteStore,
        submitted_jobs: SubmittedJobQueue | None,
        job_config: WorkflowConfig | None,
        comparisons: ComparisonStore,
        workflow_runs: WorkflowRunStore,
        edit_sessions: EditSessionStore,
    ) -> None:
        self._catalog = catalog
        self._favorites = favorites
        self._submitted_jobs = submitted_jobs
        self._job_config = job_config
        self.comparisons = comparisons
        self.workflow_runs = workflow_runs
        self.edit_sessions = edit_sessions
        # Serializes deleting a run with deleting its output folder.
        self._delete_lock = threading.Lock()

    def jobs_by_id(self, job_ids: Iterable[Any]) -> dict[str, SubmittedJob]:
        """The submitted jobs among ``job_ids`` that still exist."""
        if self._submitted_jobs is None:
            return {}
        return self._submitted_jobs.get_many(job_ids)

    def catalog_image(self, output_path: str) -> dict[str, Any] | None:
        """A job output's catalog record, or None when it is not in the catalog."""
        try:
            record = self._catalog.resolve_output_path(output_path)
        except (ImageNotFoundError, InvalidImageRequest, OSError):
            return None
        return record.as_json(favorite=self._favorites.contains(record.image_id))

    def comparison_run_payload(
        self,
        run: dict[str, Any],
        *,
        include_cases: bool,
        review: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Summarize ``run``; with ``include_cases``, attach variants and jobs."""
        job_ids = self.comparisons.job_ids(run)
        return summarize_comparison_run(
            run,
            self.jobs_by_id(job_ids),
            image_lookup=self.catalog_image,
            review=(
                review
                if review is not None
                else self.comparisons.reviews([run["id"]])[run["id"]]
            ),
            jobs_json=(
                self._submitted_jobs.get_many_json(job_ids)
                if include_cases and self._submitted_jobs is not None
                else None
            ),
        )

    def workflow_run_payload(
        self,
        run: dict[str, Any],
        *,
        include_items: bool,
    ) -> dict[str, Any]:
        return summarize_workflow_run(
            run,
            self.jobs_by_id(self.workflow_runs.job_ids(run)),
            include_items=include_items,
            image_lookup=self.catalog_image if include_items else None,
        )

    def edit_session_payload(
        self,
        session: dict[str, Any],
        *,
        include_turns: bool,
    ) -> dict[str, Any]:
        return summarize_edit_session(
            session,
            self.jobs_by_id(self.edit_sessions.job_ids(session)),
            include_turns=include_turns,
            image_lookup=self.catalog_image,
        )

    def delete_comparison_output(self, run_id: str) -> bool:
        if self._job_config is None:
            raise OSError("comparison generation is not enabled")
        if (
            comparison_run_id_from_subdir(
                f"{COMPARISON_OUTPUT_DIRECTORY}/{run_id}"
            )
            != run_id
        ):
            raise OSError("invalid comparison run ID")
        comparison_root = (
            Path(self._job_config.job_output_dir).expanduser().resolve()
            / COMPARISON_OUTPUT_DIRECTORY
        )
        if comparison_root.is_symlink():
            raise OSError(
                "comparison output directory must not be a symlink"
            )
        run_directory = comparison_root / run_id
        if run_directory.is_symlink():
            raise OSError(
                "comparison run directory must not be a symlink"
            )
        if run_directory.resolve().parent != comparison_root.resolve():
            raise OSError("comparison output directory is outside its root")
        if not run_directory.exists():
            return False
        if not run_directory.is_dir():
            raise OSError("comparison output path is not a directory")
        shutil.rmtree(run_directory)
        return True

    def delete_run(
        self,
        store: RunStore,
        run_id: str,
        *,
        cancel_queued: bool,
        after_delete: Callable[[str], bool] | None = None,
    ) -> bool:
        """Delete ``run_id`` from ``store``, then ``after_delete`` its output."""
        with self._delete_lock:
            if cancel_queued:
                store.cancel_queued(run_id, self._submitted_jobs)
                store.delete(run_id)
            else:
                store.get(run_id)
                if store.delete_idle(run_id) is None:
                    return False
            if after_delete is not None and after_delete(run_id):
                self._catalog.invalidate()
        return True

    def prune_runs(
        self,
        store: RunStore,
        after_delete: Callable[[str], bool] | None = None,
    ) -> None:
        """Drop oldest runs beyond retention once their jobs leave the queue."""
        if self._submitted_jobs is None:
            return
        try:
            candidates = store.retention_candidates(
                self._submitted_jobs.active_job_ids()
            )
        except (OSError, sqlite3.DatabaseError):
            logger.exception("%s retention scan failed", store.label)
            return
        catalog_changed = False
        for run_id in candidates:
            try:
                with self._delete_lock:
                    if store.delete_idle(run_id) is None:
                        continue
                    if after_delete is not None:
                        catalog_changed = after_delete(run_id) or catalog_changed
            except (OSError, sqlite3.DatabaseError):
                logger.exception(
                    "%s retention cleanup failed for %s", store.label, run_id
                )
        if catalog_changed:
            self._catalog.invalidate()

    def prune_workflow_runs(self) -> None:
        self.prune_runs(self.workflow_runs)

    def prune_edit_sessions(self) -> None:
        self.prune_runs(self.edit_sessions)

    def prune_comparison_runs(self) -> None:
        if self._job_config is not None:
            self.prune_runs(self.comparisons, self.delete_comparison_output)

    def prune_all(self) -> None:
        self.prune_comparison_runs()
        self.prune_workflow_runs()
        self.prune_edit_sessions()
