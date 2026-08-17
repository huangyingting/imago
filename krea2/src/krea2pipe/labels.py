"""Human anatomy labels used to calibrate the automated review.

The review gate is only as trustworthy as the set it was measured against, and
an unlabelled control set cannot distinguish a false flag from a real defect it
happened to catch. This module stores verdicts a person actually gave, so
detection and false-flag rates can be quoted against a known answer.

Labels are keyed by output-relative path rather than image id: ids are derived
from device and inode and therefore change when a file is rewritten, while the
path is what offline tooling and the manifests refer to.
"""

from __future__ import annotations

import json
import os
import random
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

#: Verdicts a labeller may record. ``skip`` keeps an image in the pool.
VERDICTS = ("defect", "clean", "skip")

#: Images handed out per labelling batch.
DEFAULT_BATCH_SIZE = 64

#: Upper bound on one batch, so a stray query cannot ask for the whole corpus.
MAX_BATCH_SIZE = 256


class InvalidLabelRequest(ValueError):
    """A label request was malformed."""


@dataclass(frozen=True)
class Label:
    """One human verdict about one rendered image."""

    path: str
    verdict: str
    note: str = ""
    labelled_at: str = ""

    def as_json(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "verdict": self.verdict,
            "note": self.note,
            "labelled_at": self.labelled_at,
        }


def _now() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


class LabelStore:
    """Thread-safe JSON-backed store of human anatomy verdicts."""

    def __init__(self, state_dir: str | os.PathLike, *, filename: str = "anatomy-labels.json"):
        self.path = Path(state_dir).expanduser().resolve() / filename
        self._lock = threading.RLock()
        self._labels: dict[str, Label] = {}
        self._loaded = False

    def _load_locked(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # A damaged file must not take the service down; labelling simply
            # starts from empty and the next save rewrites it.
            return
        for record in payload.get("labels", []):
            if not isinstance(record, dict):
                continue
            path = record.get("path")
            verdict = record.get("verdict")
            if not isinstance(path, str) or verdict not in VERDICTS:
                continue
            self._labels[path] = Label(
                path=path,
                verdict=verdict,
                note=str(record.get("note", "")),
                labelled_at=str(record.get("labelled_at", "")),
            )

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "updated_at": _now(),
            "labels": [
                label.as_json()
                for label in sorted(self._labels.values(), key=lambda item: item.path)
            ],
        }
        # Written via a sibling temp file so an interrupted save cannot leave a
        # half-written dataset behind.
        temp = self.path.with_suffix(".json.tmp")
        temp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        temp.replace(self.path)

    def all(self) -> dict[str, Label]:
        with self._lock:
            self._load_locked()
            return dict(self._labels)

    def get(self, path: str) -> Label | None:
        with self._lock:
            self._load_locked()
            return self._labels.get(path)

    def record(self, labels: Iterable[Label]) -> int:
        """Persist verdicts, replacing any earlier verdict for the same path."""
        staged = list(labels)
        for label in staged:
            if label.verdict not in VERDICTS:
                choices = ", ".join(VERDICTS)
                raise InvalidLabelRequest(f"verdict must be one of: {choices}")
            if not label.path:
                raise InvalidLabelRequest("label path must not be empty")
        with self._lock:
            self._load_locked()
            for label in staged:
                self._labels[label.path] = Label(
                    path=label.path,
                    verdict=label.verdict,
                    note=label.note,
                    labelled_at=label.labelled_at or _now(),
                )
            self._save_locked()
            return len(staged)

    def summary(self) -> dict[str, int]:
        with self._lock:
            self._load_locked()
            counts = {verdict: 0 for verdict in VERDICTS}
            for label in self._labels.values():
                counts[label.verdict] = counts.get(label.verdict, 0) + 1
            counts["total"] = len(self._labels)
            return counts


def select_batch(
    records: Sequence[Any],
    labelled: dict[str, Label],
    *,
    size: int = DEFAULT_BATCH_SIZE,
    include_labelled: bool = False,
    rng: random.Random | None = None,
) -> list[Any]:
    """Choose images for one labelling batch.

    Sampled at random rather than taken newest-first: consecutive renders share
    a prompt and composition, so a contiguous slice would describe one corner of
    the corpus and the resulting rates would not generalise.
    """
    if not 1 <= size <= MAX_BATCH_SIZE:
        raise InvalidLabelRequest(f"size must be between 1 and {MAX_BATCH_SIZE}")
    pool = [
        record
        for record in records
        if include_labelled or record.relative_path not in labelled
    ]
    if len(pool) <= size:
        return list(pool)
    chooser = rng or random.Random()
    return chooser.sample(pool, size)
