"""Grade an anatomy report against the human labels collected in Krea2 Studio.

A detector cannot be tuned against renders nobody has adjudicated: without
negatives a false flag and a real catch look identical, and every "detection
rate" measured that way is unfalsifiable. This scorer closes that loop. It
reads the JSONL report written by ``krea2pipe.image_analysis`` and the labels
written by the Label view, and reports what the detector actually did on the
images a human has judged.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

__all__ = ["Score", "score_report", "main"]


@dataclass(frozen=True)
class Score:
    """Detector performance on the labelled subset of a report."""

    detected: int
    defects: int
    false_flags: int
    clean: int
    unlabelled: int

    @property
    def detection_rate(self) -> float:
        return self.detected / self.defects if self.defects else 0.0

    @property
    def false_flag_rate(self) -> float:
        return self.false_flags / self.clean if self.clean else 0.0

    @property
    def precision(self) -> float:
        flagged = self.detected + self.false_flags
        return self.detected / flagged if flagged else 0.0

    def render(self) -> str:
        return (
            f"detected    {self.detected}/{self.defects} "
            f"({self.detection_rate:.0%})\n"
            f"false flags {self.false_flags}/{self.clean} "
            f"({self.false_flag_rate:.0%})\n"
            f"precision   {self.precision:.2f}\n"
            f"unlabelled  {self.unlabelled} report entries skipped"
        )


def _load_labels(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    labels = payload.get("labels", payload)
    if isinstance(labels, dict):
        labels = list(labels.values())
    return {
        str(entry["path"]): str(entry["verdict"])
        for entry in labels
        if entry.get("path") and entry.get("verdict")
    }


def _match(image: str, labels: dict[str, str]) -> str | None:
    """Match a report image path to a label keyed by output-relative path.

    Labels are keyed relative to an output root the report does not know, so
    the longest suffix that identifies exactly one label wins. Matching on the
    bare file name alone would collide across subdirectories.
    """
    parts = Path(image).parts
    for depth in range(1, len(parts) + 1):
        candidate = "/".join(parts[len(parts) - depth:])
        if candidate in labels:
            return labels[candidate]
    return None


def score_report(report: Path, labels_file: Path) -> Score:
    labels = _load_labels(labels_file)
    detected = false_flags = defects = clean = unlabelled = 0
    for line in report.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        verdict = _match(str(record.get("image", "")), labels)
        if verdict == "defect":
            defects += 1
            detected += bool(record.get("flagged"))
        elif verdict == "clean":
            clean += 1
            false_flags += bool(record.get("flagged"))
        else:
            unlabelled += 1
    return Score(detected, defects, false_flags, clean, unlabelled)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="krea2pipe-score-anatomy",
        description=__doc__,
    )
    parser.add_argument("report", help="JSONL written by krea2pipe.image_analysis")
    parser.add_argument(
        "--labels",
        default="/data/krea2/state/anatomy-labels.json",
        help="label file written by the Krea2 Studio Label view",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    score = score_report(Path(args.report).expanduser(), Path(args.labels).expanduser())
    print(score.render())
    return 0


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(main())
