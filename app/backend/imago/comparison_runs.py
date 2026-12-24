"""Comparison runs: the stored plans, their blind reviews, and the summaries
and exports the Studio and API read."""

from __future__ import annotations

import functools
import json
import logging
import sqlite3
from collections.abc import Callable, Mapping
from copy import deepcopy
from typing import Any

from .fields import text_field, utc_now
from .jobs import SubmittedJob
from .run_store import RunStore
from .comparisons import (
    COMPARISON_DEFECT_TAGS,
    COMPARISON_HARD_FAILURE_DEFECT_TAGS,
    COMPARISON_REVIEW_VERSION,
    COMPARISON_STORE_VERSION,
    ComparisonNotFoundError,
    ComparisonReviewConflictError,
    InvalidComparisonRequest,
    MAX_COMPARISON_NAME,
    MAX_REVIEW_CASE_NOTE,
    MAX_REVIEW_NOTE,
)

logger = logging.getLogger(__name__)

MAX_COMPARISON_RUNS = 200

_text = functools.partial(text_field, error=InvalidComparisonRequest)


def empty_comparison_review(run_id: str) -> dict[str, Any]:
    return {
        "schema": COMPARISON_REVIEW_VERSION,
        "run_id": run_id,
        "revision": 0,
        "updated_at": "",
        "blind": False,
        "cases": {},
        "overall": None,
        "notes": "",
    }


def comparison_review_summary(
    review: dict[str, Any],
    case_count: int,
) -> dict[str, Any]:
    cases = review.get("cases", {})
    if not isinstance(cases, dict):
        cases = {}
    reviewed = 0
    completed = 0
    decision_counts = {"a": 0, "b": 0, "same": 0}
    defect_counts: dict[str, int] = {}
    defect_case_count = 0
    hard_failure_count = 0
    hard_failure_case_count = 0
    for item in cases.values():
        if not isinstance(item, dict):
            continue
        decision = item.get("decision")
        preferred = item.get("preferred_variant_id")
        raw_defects = item.get("defects", {})
        defects = raw_defects if isinstance(raw_defects, dict) else {}
        has_defects = False
        has_hard_failure = False
        for tags in defects.values():
            if not isinstance(tags, list):
                continue
            for tag in tags:
                if not isinstance(tag, str):
                    continue
                has_defects = True
                defect_counts[tag] = defect_counts.get(tag, 0) + 1
                if tag in COMPARISON_HARD_FAILURE_DEFECT_TAGS:
                    hard_failure_count += 1
                    has_hard_failure = True
        if has_defects:
            defect_case_count += 1
        if has_hard_failure:
            hard_failure_case_count += 1
        if decision in decision_counts:
            decision_counts[decision] += 1
        if decision is not None or preferred is not None:
            completed += 1
        if (
            decision is not None
            or preferred is not None
            or has_defects
            or bool(item.get("notes"))
        ):
            reviewed += 1
    return {
        "reviewed_cases": reviewed,
        "unreviewed_cases": max(case_count - reviewed, 0),
        "completed_cases": completed,
        "remaining_cases": max(case_count - completed, 0),
        "total_cases": case_count,
        "decision_counts": decision_counts,
        "defect_count": sum(defect_counts.values()),
        "defect_case_count": defect_case_count,
        "defect_counts": dict(sorted(defect_counts.items())),
        "hard_failure_count": hard_failure_count,
        "hard_failure_case_count": hard_failure_case_count,
        "hard_failure_defect_tags": sorted(
            COMPARISON_HARD_FAILURE_DEFECT_TAGS
        ),
        "overall": review.get("overall"),
        "updated_at": review.get("updated_at"),
        "revision": review.get("revision", 0),
    }


def _review_text(value: object, field: str, maximum: int) -> str:
    if not isinstance(value, str):
        raise InvalidComparisonRequest(f"{field} must be a string")
    if len(value) > maximum:
        raise InvalidComparisonRequest(
            f"{field} must be at most {maximum} characters"
        )
    return value


def _validated_case_review(case_id: str, raw_case: object, run_case: dict[str, Any]) -> dict[str, Any]:
    """One case's review: the paired decision, or the preferred variant when
    the case has no review pair, plus defect tags by variant and notes."""
    if not isinstance(raw_case, dict):
        raise InvalidComparisonRequest(f"cases.{case_id} must be an object")
    unknown_case = set(raw_case) - {"decision", "preferred_variant_id", "defects", "notes"}
    if unknown_case:
        raise InvalidComparisonRequest(f"unknown cases.{case_id} field: {sorted(unknown_case)[0]}")
    decision = raw_case.get("decision")
    if decision is not None and (not isinstance(decision, str) or decision not in {"a", "b", "same"}):
        raise InvalidComparisonRequest(f"cases.{case_id}.decision must be a, b, same, or null")
    has_review_pair = "review_pair" in run_case
    if decision is not None and not has_review_pair:
        raise InvalidComparisonRequest(f"cases.{case_id}.decision must be null without a review pair")
    variants = {
        variant["id"]
        for variant in run_case.get("variants", [])
        if isinstance(variant, dict) and isinstance(variant.get("id"), str)
    }
    preferred = raw_case.get("preferred_variant_id")
    if preferred is not None and not isinstance(preferred, str):
        raise InvalidComparisonRequest(f"cases.{case_id}.preferred_variant_id must be a string or null")
    if preferred is not None and has_review_pair:
        raise InvalidComparisonRequest(f"cases.{case_id}.preferred_variant_id must be null for a paired review")
    if preferred is not None and preferred not in variants:
        raise InvalidComparisonRequest(f"cases.{case_id}.preferred_variant_id is not a case variant")
    raw_defects = raw_case.get("defects", {})
    if not isinstance(raw_defects, dict):
        raise InvalidComparisonRequest(f"cases.{case_id}.defects must be an object")
    if set(raw_defects) - variants:
        raise InvalidComparisonRequest(f"cases.{case_id}.defects references an unknown variant")
    for variant_id, tags in raw_defects.items():
        if (
            not isinstance(tags, list)
            or any(not isinstance(tag, str) or tag not in COMPARISON_DEFECT_TAGS for tag in tags)
            or len(set(tags)) != len(tags)
        ):
            raise InvalidComparisonRequest(f"cases.{case_id}.defects.{variant_id} is invalid")
    return {
        "decision": decision,
        "preferred_variant_id": preferred,
        "defects": dict(raw_defects),
        "notes": _review_text(raw_case.get("notes", ""), f"cases.{case_id}.notes", MAX_REVIEW_CASE_NOTE),
    }


def _validated_review(
    run: dict[str, Any],
    value: object,
    *,
    revision: int,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise InvalidComparisonRequest("review must be a JSON object")
    allowed = {
        "expected_revision",
        "blind",
        "cases",
        "overall",
        "notes",
    }
    unknown = set(value) - allowed
    if unknown:
        raise InvalidComparisonRequest(
            f"unknown review field: {sorted(unknown)[0]}"
        )
    blind = value.get("blind", True)
    if not isinstance(blind, bool):
        raise InvalidComparisonRequest("blind must be a boolean")
    overall = value.get("overall")
    if (
        overall is not None
        and (
            not isinstance(overall, str)
            or overall not in {"candidate", "hold", "reject"}
        )
    ):
        raise InvalidComparisonRequest(
            "overall must be candidate, hold, reject, or null"
        )
    raw_cases = value.get("cases", {})
    if not isinstance(raw_cases, dict):
        raise InvalidComparisonRequest("cases must be an object")
    run_cases = {
        case["id"]: case
        for case in run.get("cases", [])
        if isinstance(case, dict) and isinstance(case.get("id"), str)
    }
    unknown_cases = set(raw_cases) - set(run_cases)
    if unknown_cases:
        raise InvalidComparisonRequest(
            f"unknown review case: {sorted(unknown_cases)[0]}"
        )
    cases = {
        case_id: _validated_case_review(case_id, raw_case, run_cases[case_id])
        for case_id, raw_case in raw_cases.items()
    }
    return {
        "schema": COMPARISON_REVIEW_VERSION,
        "run_id": run["id"],
        "revision": revision,
        "updated_at": utc_now(),
        "blind": blind,
        "cases": cases,
        "overall": overall,
        "notes": _review_text(
            value.get("notes", ""),
            "notes",
            MAX_REVIEW_NOTE,
        ),
    }


class ComparisonStore(RunStore):
    """Comparison plans stored transactionally beside submitted jobs, with
    the review of each."""

    table = "comparison_runs"
    schema = COMPARISON_STORE_VERSION
    label = "comparison run"
    not_found = ComparisonNotFoundError
    invalid = InvalidComparisonRequest
    max_listed = 100
    retained = MAX_COMPARISON_RUNS

    @staticmethod
    def job_ids(run: dict[str, Any]) -> set[str]:
        return {
            variant["job_id"]
            for case in run.get("cases", [])
            if isinstance(case, dict)
            for variant in case.get("variants", [])
            if isinstance(variant, dict) and isinstance(variant.get("job_id"), str)
        }

    def _create_tables(self, connection: sqlite3.Connection) -> None:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS comparison_reviews (
                run_id TEXT PRIMARY KEY,
                revision INTEGER NOT NULL,
                updated_at TEXT NOT NULL,
                review_json TEXT NOT NULL
            )
            """
        )

    @staticmethod
    def _copy(run: dict[str, Any]) -> dict[str, Any]:
        return json.loads(json.dumps(run))

    @staticmethod
    def _decode_review(payload: str) -> dict[str, Any]:
        try:
            review = json.loads(payload)
        except (TypeError, ValueError) as exc:
            raise OSError("invalid comparison review") from exc
        if (
            not isinstance(review, dict)
            or review.get("schema") != COMPARISON_REVIEW_VERSION
            or not isinstance(review.get("run_id"), str)
            or not isinstance(review.get("revision"), int)
        ):
            raise OSError("invalid comparison review")
        return review

    def create(
        self,
        plan: dict[str, Any],
        *,
        connection: sqlite3.Connection | None = None,
    ) -> dict[str, Any]:
        run = self._copy(plan) if isinstance(plan, dict) else plan
        self._insert(run, connection)
        return self._copy(run)

    def get_review_for_run(
        self,
        run: dict[str, Any],
    ) -> dict[str, Any]:
        """Read the review associated with an already-loaded run snapshot."""

        run_id = run.get("id")
        if not isinstance(run_id, str):
            raise OSError("invalid comparison run")
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT review_json
                FROM comparison_reviews
                WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()
        if row is None:
            return empty_comparison_review(run_id)
        return self._decode_review(row[0])

    def save_review(
        self,
        run_id: str,
        value: object,
    ) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise InvalidComparisonRequest("review must be a JSON object")
        expected_revision = value.get("expected_revision")
        if (
            isinstance(expected_revision, bool)
            or not isinstance(expected_revision, int)
            or expected_revision < 0
        ):
            raise InvalidComparisonRequest(
                "expected_revision must be a non-negative integer"
            )
        with self._connect() as connection:
            run = self._read_for_update(connection, run_id)
            review_row = connection.execute(
                """
                SELECT revision
                FROM comparison_reviews
                WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()
            current_revision = int(review_row[0]) if review_row else 0
            if expected_revision != current_revision:
                raise ComparisonReviewConflictError(
                    "comparison review changed; reload it and try again"
                )
            review = _validated_review(
                run,
                value,
                revision=current_revision + 1,
            )
            encoded = json.dumps(
                review,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            connection.execute(
                """
                INSERT INTO comparison_reviews(
                    run_id, revision, updated_at, review_json
                )
                VALUES (?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    revision = excluded.revision,
                    updated_at = excluded.updated_at,
                    review_json = excluded.review_json
                """,
                (
                    run_id,
                    review["revision"],
                    review["updated_at"],
                    encoded,
                ),
            )
        return self._copy(review)

    def rename(self, run_id: str, name: object) -> dict[str, Any]:
        """Change only the mutable display name of an immutable run."""

        normalized_name = _text(name, "name", MAX_COMPARISON_NAME)
        with self._connect() as connection:
            run = self._read_for_update(connection, run_id)
            run["name"] = normalized_name
            connection.execute(
                """
                UPDATE comparison_runs
                SET run_json = ?
                WHERE run_id = ?
                """,
                (
                    json.dumps(
                        run,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    run_id,
                ),
            )
        return self._copy(run)

    def delete(self, run_id: str) -> dict[str, Any]:
        """Delete one retained run definition and return its snapshot."""

        with self._connect() as connection:
            run = self._read_for_update(connection, run_id)
            connection.execute(
                "DELETE FROM comparison_reviews WHERE run_id = ?",
                (run_id,),
            )
            connection.execute(
                "DELETE FROM comparison_runs WHERE run_id = ?",
                (run_id,),
            )
        return self._copy(run)


def comparison_summary(run: dict[str, Any]) -> dict[str, Any]:
    summary = {
        key: run[key]
        for key in (
            "id",
            "name",
            "kind",
            "protocol",
            "base_model",
            "base_loras",
            "target_model",
            "target_loras",
            "include_sensitive",
            "sampling_profile",
            "width",
            "height",
            "steps",
            "created_at",
        )
    }
    summary.update(
        {
            key: run[key]
            for key in (
                "catalog_version",
                "profile",
                "effect_mode",
                "coverage",
                "fingerprint",
                "render_count",
                "pixel_count",
                "template_id",
                "seed_batches",
                "strict_attribution",
                "sweep",
                "difference",
                "warnings",
                "configurations",
                "differences",
            )
            if key in run
        }
    )
    return summary | {
        "case_count": len(run["cases"]),
        "job_count": sum(
            len(case["variants"]) for case in run["cases"]
        ),
    }


def comparison_export_json(
    run: dict[str, Any],
    review: dict[str, Any],
) -> dict[str, Any]:
    outcomes: dict[str, Any] = {}
    for case in run.get("cases", []):
        pair = case.get("review_pair")
        case_review = review.get("cases", {}).get(case.get("id"), {})
        decision = case_review.get("decision")
        resolved_variant_id = None
        if isinstance(pair, dict) and decision in {"a", "b"}:
            resolved_variant_id = pair.get(f"{decision}_variant_id")
        outcomes[case["id"]] = {
            "decision": decision,
            "resolved_variant_id": resolved_variant_id,
            "preferred_variant_id": case_review.get(
                "preferred_variant_id"
            ),
        }
    return {
        "schema": 1,
        "exported_at": utc_now(),
        "run": run,
        "review": review,
        "review_summary": comparison_review_summary(
            review,
            len(run.get("cases", [])),
        ),
        "outcomes": outcomes,
    }


def _markdown_cell(value: object) -> str:
    return str(value or "").replace("\\", "\\\\").replace("|", "\\|").replace(
        "\n",
        "<br>",
    )


def comparison_export_markdown(
    run: dict[str, Any],
    review: dict[str, Any],
) -> str:
    summary = comparison_review_summary(
        review,
        len(run.get("cases", [])),
    )
    decisions = summary["decision_counts"]
    defect_counts = ", ".join(
        f"{tag}: {count}"
        for tag, count in summary["defect_counts"].items()
    ) or "none"
    hard_failure_tags = ", ".join(
        summary["hard_failure_defect_tags"]
    )
    defect_case_label = (
        "case" if summary["defect_case_count"] == 1 else "cases"
    )
    hard_failure_case_label = (
        "case" if summary["hard_failure_case_count"] == 1 else "cases"
    )
    lines = [
        f"# {_markdown_cell(run.get('name', 'Comparison'))}",
        "",
        f"- Run: `{run.get('id', '')}`",
        f"- Kind: {_markdown_cell(run.get('kind'))}",
        f"- Created: {_markdown_cell(run.get('created_at'))}",
        f"- Fingerprint: `{run.get('fingerprint', '')}`",
        "",
        "## Review summary",
        "",
        f"- Overall: {_markdown_cell(review.get('overall') or 'unreviewed')}",
        (
            f"- Completed cases: {summary['completed_cases']}/"
            f"{summary['total_cases']}"
        ),
        (
            f"- Reviewed cases: {summary['reviewed_cases']}/"
            f"{summary['total_cases']}"
        ),
        (
            f"- Decisions: A {decisions['a']}, B {decisions['b']}, "
            f"Same {decisions['same']}"
        ),
        (
            f"- Defects: {summary['defect_count']} across "
            f"{summary['defect_case_count']} {defect_case_label}"
        ),
        (
            f"- Hard failures: {summary['hard_failure_count']} across "
            f"{summary['hard_failure_case_count']} "
            f"{hard_failure_case_label}"
        ),
        f"- Hard-failure tags: {_markdown_cell(hard_failure_tags)}",
        f"- Defects by tag: {_markdown_cell(defect_counts)}",
        "",
        "## Stored review",
        "",
        f"- Schema: {review.get('schema', '')}",
        f"- Revision: {review.get('revision', 0)}",
        f"- Updated: {_markdown_cell(review.get('updated_at'))}",
        f"- Blind: {'yes' if review.get('blind') else 'no'}",
        f"- Overall: {_markdown_cell(review.get('overall') or 'unreviewed')}",
    ]
    if review.get("notes"):
        lines.extend(["", _markdown_cell(review["notes"])])
    lines.extend(
        [
            "",
            "| Case | Prompt | Seed | Decision | Resolved | Defects | Notes |",
            "| --- | --- | ---: | --- | --- | --- | --- |",
        ]
    )
    review_cases = review.get("cases", {})
    for case in run.get("cases", []):
        case_id = case.get("id", "")
        item = review_cases.get(case_id, {})
        decision = item.get("decision")
        pair = case.get("review_pair", {})
        resolved = (
            pair.get(f"{decision}_variant_id", "")
            if decision in {"a", "b"}
            else decision or item.get("preferred_variant_id", "")
        )
        defects = "; ".join(
            f"{variant}: {', '.join(tags)}"
            for variant, tags in item.get("defects", {}).items()
            if tags
        )
        lines.append(
            "| "
            + " | ".join(
                _markdown_cell(value)
                for value in (
                    case_id,
                    case.get("prompt", {}).get("prompt", ""),
                    case.get("seed", ""),
                    decision or "",
                    resolved,
                    defects,
                    item.get("notes", ""),
                )
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


#: Variant states that count as done.
_FINISHED_STATES = frozenset({"succeeded", "failed", "cancelled", "missing"})


def summarize_comparison_run(
    run: dict[str, Any],
    jobs_by_id: Mapping[str, SubmittedJob],
    *,
    image_lookup: Callable[[str], dict[str, Any] | None],
    review: dict[str, Any] | None,
    include_cases: bool,
) -> dict[str, Any]:
    """Reconcile a stored comparison run against its jobs' live states: each
    variant's job and catalog image, and the run's progress. A job that is
    gone, or succeeded without a catalog image, is ``missing``."""
    payload = deepcopy(run)
    states: list[str] = []
    for case in payload["cases"]:
        for variant in case["variants"]:
            job = jobs_by_id.get(variant["job_id"])
            variant["job"] = job.as_json() if job is not None else None
            variant["image"] = None
            if job is None:
                state = "missing"
            elif job.state != "succeeded":
                state = job.state
            elif not job.result_paths:
                logger.warning("comparison job %s succeeded without an output", job.job_id)
                state = "missing"
            else:
                variant["image"] = image_lookup(job.result_paths[0])
                if variant["image"] is None:
                    logger.warning("comparison output is not in the image catalog: %s", job.result_paths[0])
                state = "succeeded" if variant["image"] is not None else "missing"
            variant["state"] = state
            states.append(state)
    if any(state in {"queued", "running"} for state in states):
        state = "running" if "running" in states else "queued"
    elif states and all(state == "succeeded" for state in states):
        state = "succeeded"
    else:
        state = "failed"
    progress = {
        "state": state,
        "completed": sum(state in _FINISHED_STATES for state in states),
        "total": len(states),
        "succeeded": states.count("succeeded"),
        "failed": states.count("failed") + states.count("cancelled") + states.count("missing"),
    }
    review_summary = comparison_review_summary(review, len(payload["cases"]))
    if include_cases:
        return {**payload, "progress": progress, "review": review, "review_summary": review_summary}
    return {**comparison_summary(payload), "progress": progress, "review_summary": review_summary}
