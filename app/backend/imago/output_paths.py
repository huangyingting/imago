"""Reserved output path conventions shared by jobs and catalog views."""

from __future__ import annotations

import re

from .limits import ID_PATTERN

COMPARISON_OUTPUT_DIRECTORY = "comparisons"
WORKFLOW_OUTPUT_DIRECTORY = "workflows"
EDIT_OUTPUT_DIRECTORY = "edits"
IDLE_OUTPUT_DIRECTORY = "idle"
COMPARISON_RUN_ID_PATTERN = re.compile(ID_PATTERN)


def comparison_run_id_from_subdir(subdir: str) -> str | None:
    parts = subdir.split("/", 2)
    if (
        len(parts) >= 2
        and parts[0] == COMPARISON_OUTPUT_DIRECTORY
        and COMPARISON_RUN_ID_PATTERN.fullmatch(parts[1])
    ):
        return parts[1]
    return None
