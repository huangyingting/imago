"""Tests for the thigh census and for scoring a report against human labels."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from krea2pipe.anatomy_review import (
    LIMB_CENSUS_MAX,
    LIMB_CENSUS_PROMPT,
    LIMB_CENSUS_PX,
    LIMB_CENSUS_VIEW,
    AnatomyReviewSettings,
    AnatomyVerdict,
    parse_limb_census,
    review_image,
    review_limb_census,
)
from krea2pipe.anatomy_score import Score, score_report


class FakeEncoder:
    """Records every call and replies from a queue."""

    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def analyze_images(self, images, prompt, **kwargs):
        self.calls.append({"prompt": prompt, "shape": images[0].shape, **kwargs})
        return self.replies.pop(0)


def _image(height: int = 64, width: int = 32):
    torch = pytest.importorskip("torch")
    return torch.zeros((1, height, width, 3))


def test_parse_limb_census_reads_the_first_digit():
    assert parse_limb_census("4") == 4
    assert parse_limb_census(" 2 thighs") == 2
    assert parse_limb_census("0") == 0


def test_parse_limb_census_returns_none_when_unreadable():
    # A missing count must not be coerced to zero: a parse failure would then
    # silently read as "no thighs" and could decide a render's fate.
    assert parse_limb_census("none") is None
    assert parse_limb_census("") is None


def test_census_crops_to_the_hip_band_and_uses_the_cheap_resolution():
    image = _image(height=100, width=40)
    encoder = FakeEncoder(["2"])

    assert review_limb_census(encoder, image, AnatomyReviewSettings()) == 2

    call = encoder.calls[0]
    assert call["prompt"] == LIMB_CENSUS_PROMPT
    assert call["grounding_px"] == LIMB_CENSUS_PX
    # The crop keeps the band below LIMB_CENSUS_VIEW's top edge.
    assert call["shape"][1] == 100 - int(LIMB_CENSUS_VIEW[1] * 100)
    assert call["shape"][2] == 40


def test_census_has_no_runtime_setting():
    # The experiment is retained as callable code, but production settings
    # intentionally expose no switch that can activate it.
    assert "limb_census" not in AnatomyReviewSettings.__dataclass_fields__


def test_standalone_census_returns_a_surplus_without_deciding_a_verdict():
    encoder = FakeEncoder([str(LIMB_CENSUS_MAX + 1)])

    count = review_limb_census(encoder, _image(), AnatomyReviewSettings())

    assert count == LIMB_CENSUS_MAX + 1


def test_standard_review_never_runs_the_retained_census():
    encoder = FakeEncoder(["RESULT: PASS", str(LIMB_CENSUS_MAX + 1)])
    settings = AnatomyReviewSettings(head_match=False)

    verdict = review_image(encoder, _image(), settings, clock=lambda: 0.0)

    assert verdict.flagged is False
    assert len(encoder.calls) == 1


def test_verdict_json_has_no_census_fields():
    verdict = AnatomyVerdict(attempt=1, seed=0, flagged=False, analysis="RESULT: PASS")
    assert "thigh_count" not in verdict.as_json()
    assert "limb_surplus" not in verdict.as_json()


def _write_report(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return path


def _write_labels(path: Path, labels: list[dict]) -> Path:
    path.write_text(json.dumps({"labels": labels}), encoding="utf-8")
    return path


def test_score_report_separates_detections_from_false_flags(tmp_path):
    report = _write_report(tmp_path / "r.jsonl", [
        {"image": "/data/krea2/media/source/VM01/a.jpg", "flagged": True},
        {"image": "/data/krea2/media/source/VM01/b.jpg", "flagged": False},
        {"image": "/data/krea2/media/source/VM01/c.jpg", "flagged": True},
        {"image": "/data/krea2/media/source/VM01/d.jpg", "flagged": False},
    ])
    labels = _write_labels(tmp_path / "l.json", [
        {"path": "VM01/a.jpg", "verdict": "defect"},
        {"path": "VM01/b.jpg", "verdict": "defect"},
        {"path": "VM01/c.jpg", "verdict": "clean"},
        {"path": "VM01/d.jpg", "verdict": "clean"},
    ])

    score = score_report(report, labels)

    assert score == Score(detected=1, defects=2, false_flags=1, clean=2, unlabelled=0)
    assert score.detection_rate == 0.5
    assert score.false_flag_rate == 0.5
    assert score.precision == 0.5


def test_score_report_skips_images_nobody_labelled(tmp_path):
    report = _write_report(tmp_path / "r.jsonl", [
        {"image": "/data/krea2/media/source/VM01/a.jpg", "flagged": True},
        {"image": "/data/krea2/media/source/VM01/unknown.jpg", "flagged": True},
    ])
    labels = _write_labels(tmp_path / "l.json", [
        {"path": "VM01/a.jpg", "verdict": "defect"},
    ])

    score = score_report(report, labels)

    assert score.unlabelled == 1
    assert score.detected == 1
    assert score.false_flags == 0


def test_score_report_matches_on_the_full_relative_path(tmp_path):
    # A bare file name would collide across subdirectories, so the deepest
    # suffix that identifies a label is what must match.
    report = _write_report(tmp_path / "r.jsonl", [
        {"image": "/data/krea2/media/source/VM01/a.jpg", "flagged": True},
    ])
    labels = _write_labels(tmp_path / "l.json", [
        {"path": "OTHER/a.jpg", "verdict": "clean"},
        {"path": "VM01/a.jpg", "verdict": "defect"},
    ])

    score = score_report(report, labels)

    assert score.detected == 1
    assert score.clean == 0
