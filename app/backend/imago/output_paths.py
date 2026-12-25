"""Reserved output path conventions shared by jobs and catalog views."""

from __future__ import annotations

import re

from .limits import ID_PATTERN

COMPARISON_OUTPUT_DIRECTORY = "comparisons"
WORKFLOW_OUTPUT_DIRECTORY = "workflows"
EDIT_OUTPUT_DIRECTORY = "edits"
IDLE_OUTPUT_DIRECTORY = "idle"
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
