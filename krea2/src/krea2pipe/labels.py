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
import logging
import os
import random
import shutil
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

from .state import atomic_write_text

logger = logging.getLogger(__name__)

#: Verdicts a labeller may record. ``skip`` keeps an image in the pool.
VERDICTS = ("defect", "clean", "skip")

#: Images handed out per labelling batch.
DEFAULT_BATCH_SIZE = 64

#: Upper bound on one batch, so a stray query cannot ask for the whole corpus.
MAX_BATCH_SIZE = 256

#: Stable assets paired with ``anatomy-labels.json`` for future training.
THUMBNAIL_DIRECTORY = "anatomy-label-thumbnails"


class InvalidLabelRequest(ValueError):
    """A label request was malformed."""


@dataclass(frozen=True)
class Label:
    """One human verdict about one rendered image."""

    path: str
    verdict: str
    note: str = ""
    labelled_at: str = ""
    thumbnail: str = ""

    def as_json(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "verdict": self.verdict,
            "note": self.note,
            "labelled_at": self.labelled_at,
            "thumbnail": self.thumbnail,
        }


def _now() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


class LabelStore:
    """Thread-safe JSON-backed store of human anatomy verdicts."""

    def __init__(self, state_dir: str | os.PathLike, *, filename: str = "anatomy-labels.json"):
        self.path = Path(state_dir).expanduser().resolve() / filename
        self._lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._labels: dict[str, Label] = {}
        self._summary: dict[str, int] | None = None
        self._thumbnail_sources: dict[str, tuple[object, ...]] = {}
        self._loaded = False

    def _load_locked(self) -> None:
        if self._loaded:
            return
        if not self.path.exists():
            self._loaded = True
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except OSError:
            raise
        except ValueError:
            logger.warning("ignoring malformed label store %s", self.path)
            self._loaded = True
            return
        records = payload.get("labels") if isinstance(payload, dict) else None
        if not isinstance(records, list):
            logger.warning("ignoring malformed label store %s", self.path)
            self._loaded = True
            return
        loaded: dict[str, Label] = {}
        for record in records:
            if not isinstance(record, dict):
                continue
            path = record.get("path")
            verdict = record.get("verdict")
            if not isinstance(path, str) or verdict not in VERDICTS:
                continue
            loaded[path] = Label(
                path=path,
                verdict=verdict,
                note=str(record.get("note", "")),
                labelled_at=str(record.get("labelled_at", "")),
                thumbnail=str(record.get("thumbnail", "")),
            )
        self._labels = loaded
        self._loaded = True

    def _save_locked(self, labels: dict[str, Label]) -> None:
        payload = {
            "version": 2,
            "updated_at": _now(),
            "labels": [
                label.as_json()
                for label in labels.values()
            ],
        }
        atomic_write_text(
            self.path,
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        )

    def all(self) -> dict[str, Label]:
        with self._lock:
            self._load_locked()
            return dict(self._labels)

    def get(self, path: str) -> Label | None:
        with self._lock:
            self._load_locked()
            return self._labels.get(path)

    @staticmethod
    def _thumbnail_relative_path(label_path: str) -> PurePosixPath:
        relative = PurePosixPath(label_path)
        if (
            not label_path
            or "\\" in label_path
            or relative.is_absolute()
            or not relative.parts
            or not relative.name
            or any(part in {"", ".", ".."} for part in relative.parts)
        ):
            raise InvalidLabelRequest("label path must be a safe relative path")
        return PurePosixPath(THUMBNAIL_DIRECTORY, *relative.parts[:-1]) / (
            f"{relative.name}.webp"
        )

    def _capture_thumbnail_locked(self, label_path: str, source: Path) -> str:
        """Atomically copy one cache thumbnail into the stable dataset."""
        relative = self._thumbnail_relative_path(label_path)
        if not source.is_file() or source.is_symlink():
            raise OSError(f"thumbnail source is not a regular file: {source}")
        target = self.path.parent.joinpath(*relative.parts)
        stat = source.stat()
        identity = (
            str(source), stat.st_dev, stat.st_ino, stat.st_size,
            stat.st_mtime_ns, stat.st_ctime_ns,
        )
        cached = self._thumbnail_sources.get(label_path)
        if cached is not None and cached[:6] == identity:
            try:
                current = target.stat()
                if cached[6:] == (
                    current.st_dev, current.st_ino, current.st_size,
                    current.st_mtime_ns, current.st_ctime_ns,
                ):
                    return relative.as_posix()
            except FileNotFoundError:
                pass
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            prefix=f".{target.name}-",
            suffix=".tmp",
            dir=target.parent,
        )
        os.close(fd)
        try:
            shutil.copyfile(source, temporary)
            with open(temporary, "rb") as file:
                os.fsync(file.fileno())
            os.replace(temporary, target)
            current = target.stat()
            self._thumbnail_sources[label_path] = identity + (
                current.st_dev, current.st_ino, current.st_size,
                current.st_mtime_ns, current.st_ctime_ns,
            )
        except BaseException:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise
        return relative.as_posix()

    def validate(self, labels: Iterable[Label]) -> list[Label]:
        """Validate and materialize a batch without mutating the store."""
        staged = list(labels)
        for label in staged:
            if label.verdict not in VERDICTS:
                choices = ", ".join(VERDICTS)
                raise InvalidLabelRequest(f"verdict must be one of: {choices}")
            if not label.path:
                raise InvalidLabelRequest("label path must not be empty")
            self._thumbnail_relative_path(label.path)
        return staged

    def record(
        self,
        labels: Iterable[Label],
        *,
        thumbnails: Mapping[str, str | os.PathLike] | None = None,
    ) -> int:
        """Persist verdicts and optional stable training thumbnails.

        Thumbnail files are published before the JSON manifest. A failed copy
        therefore cannot create a label that points at a missing asset; a
        copied file left by a later manifest failure is harmless and is
        replaced atomically by the next save.
        """
        staged = self.validate(labels)
        if thumbnails is not None:
            missing = [
                label.path for label in staged if label.path not in thumbnails
            ]
            if missing:
                raise InvalidLabelRequest(
                    f"thumbnail missing for label path: {missing[0]}"
                )
        with self._write_lock:
            with self._lock:
                self._load_locked()
                candidate = dict(self._labels)
            unique = {label.path: label for label in staged}
            captured: dict[str, str] = {}
            recaptured: set[str] = set()
            if thumbnails is not None:
                for label in unique.values():
                    previous_source = self._thumbnail_sources.get(label.path)
                    captured[label.path] = self._capture_thumbnail_locked(
                        label.path,
                        Path(thumbnails[label.path]),
                    )
                    if previous_source != self._thumbnail_sources.get(label.path):
                        recaptured.add(label.path)
            for label in unique.values():
                previous = candidate.get(label.path)
                unchanged = (
                    previous is not None
                    and previous.verdict == label.verdict
                    and previous.note == label.note
                    and label.path not in recaptured
                )
                candidate[label.path] = Label(
                    path=label.path,
                    verdict=label.verdict,
                    note=label.note,
                    labelled_at=(
                        label.labelled_at
                        or (previous.labelled_at if unchanged else _now())
                    ),
                    thumbnail=(
                        captured.get(label.path)
                        or label.thumbnail
                        or (previous.thumbnail if previous is not None else "")
                    ),
                )
            with self._lock:
                changed = candidate != self._labels
            if changed:
                self._save_locked(candidate)
                with self._lock:
                    self._labels = candidate
                    self._summary = None
            return len(staged)

    def summary(self) -> dict[str, int]:
        with self._lock:
            self._load_locked()
            if self._summary is not None:
                return dict(self._summary)
            counts = {verdict: 0 for verdict in VERDICTS}
            for label in self._labels.values():
                counts[label.verdict] = counts.get(label.verdict, 0) + 1
            counts["total"] = len(self._labels)
            self._summary = counts
            return dict(counts)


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
