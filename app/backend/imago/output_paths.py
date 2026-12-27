"""Reserved output path conventions shared by jobs and catalog views."""

from __future__ import annotations

import os
import re
from pathlib import Path

from .limits import ID_PATTERN

# A job writes below its workspace's area (docs/architecture/storage.md); the
# first directory of its output names how the image was made.
CREATE_OUTPUT_DIRECTORY = "create"
COMPARISON_OUTPUT_DIRECTORY = "compare"
WORKFLOW_OUTPUT_DIRECTORY = "workflows"
EDIT_OUTPUT_DIRECTORY = "edits"
REDRAW_OUTPUT_DIRECTORY = "redraw"
BATCH_OUTPUT_DIRECTORY = "batch"
SOURCE_OUTPUT_DIRECTORY = "source"
IDLE_OUTPUT_DIRECTORY = "idle"
PROMPTS_DIRECTORY = "prompts"
#: Directories only the service writes job outputs to.
SERVICE_OUTPUT_DIRECTORIES = frozenset({
    CREATE_OUTPUT_DIRECTORY, COMPARISON_OUTPUT_DIRECTORY, WORKFLOW_OUTPUT_DIRECTORY,
    EDIT_OUTPUT_DIRECTORY, REDRAW_OUTPUT_DIRECTORY, BATCH_OUTPUT_DIRECTORY,
})
#: Where a client's job output goes when it names no subdirectory: one folder a month.
DEFAULT_CREATE_SUBDIR = f"{CREATE_OUTPUT_DIRECTORY}/%month"
COMPARISON_RUN_ID_PATTERN = re.compile(ID_PATTERN)


def _scoped_id_from_subdir(subdir: str, directory: str) -> str | None:
    parts = subdir.split("/", 2)
    if (
        len(parts) >= 2
        and parts[0] == directory
        and COMPARISON_RUN_ID_PATTERN.fullmatch(parts[1])
    ):
        return parts[1]
    return None


def comparison_run_id_from_subdir(subdir: str) -> str | None:
    return _scoped_id_from_subdir(subdir, COMPARISON_OUTPUT_DIRECTORY)


def workflow_run_id_from_subdir(subdir: str) -> str | None:
    return _scoped_id_from_subdir(subdir, WORKFLOW_OUTPUT_DIRECTORY)


def edit_session_id_from_subdir(subdir: str) -> str | None:
    return _scoped_id_from_subdir(subdir, EDIT_OUTPUT_DIRECTORY)


def job_scope_from_subdir(subdir: str) -> dict[str, str] | None:
    """Identify which structured workspace resource owns a job output subdir."""
    for directory, kind in (
        (COMPARISON_OUTPUT_DIRECTORY, "comparison"),
        (WORKFLOW_OUTPUT_DIRECTORY, "workflow"),
        (EDIT_OUTPUT_DIRECTORY, "edit"),
    ):
        resource_id = _scoped_id_from_subdir(subdir, directory)
        if resource_id is not None:
            return {"kind": kind, "id": resource_id}
    return None


def media_root(job_output_dir: str | os.PathLike) -> Path:
    """media-dir, the blob store's root on disk, from the job output directory
    ``media-dir/workspaces/<workspace>`` the configuration derives from it."""
    workspace = Path(job_output_dir).expanduser().resolve()
    if workspace.parent.name != "workspaces":
        raise ValueError(f"job output directory is not a workspace area: {workspace}")
    return workspace.parent.parent
