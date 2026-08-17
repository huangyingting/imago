import json
import random

import pytest

from krea2pipe.labels import (
    InvalidLabelRequest,
    Label,
    LabelStore,
    select_batch,
)


class FakeRecord:
    def __init__(self, relative_path: str):
        self.relative_path = relative_path


def records(count: int) -> list[FakeRecord]:
    return [FakeRecord(f"VM01/{index:04d}.jpg") for index in range(count)]


def test_store_round_trips_labels(tmp_path):
    store = LabelStore(tmp_path)
    store.record([Label(path="VM01/a.jpg", verdict="defect", note="missing arm")])

    reopened = LabelStore(tmp_path)
    label = reopened.get("VM01/a.jpg")
    assert label is not None
    assert label.verdict == "defect"
    assert label.note == "missing arm"
    assert label.labelled_at


def test_store_replaces_an_earlier_verdict(tmp_path):
    store = LabelStore(tmp_path)
    store.record([Label(path="VM01/a.jpg", verdict="defect")])
    store.record([Label(path="VM01/a.jpg", verdict="clean")])

    assert store.summary() == {"defect": 0, "clean": 1, "skip": 0, "total": 1}


def test_store_rejects_an_unknown_verdict(tmp_path):
    store = LabelStore(tmp_path)
    with pytest.raises(InvalidLabelRequest):
        store.record([Label(path="VM01/a.jpg", verdict="maybe")])


def test_store_rejects_an_empty_path(tmp_path):
    store = LabelStore(tmp_path)
    with pytest.raises(InvalidLabelRequest):
        store.record([Label(path="", verdict="clean")])


def test_a_rejected_batch_is_not_partially_written(tmp_path):
    store = LabelStore(tmp_path)
    with pytest.raises(InvalidLabelRequest):
        store.record(
            [
                Label(path="VM01/a.jpg", verdict="clean"),
                Label(path="VM01/b.jpg", verdict="nonsense"),
            ]
        )
    assert store.summary()["total"] == 0


def test_store_survives_a_damaged_file(tmp_path):
    (tmp_path / "anatomy-labels.json").write_text("{not json", encoding="utf-8")
    store = LabelStore(tmp_path)
    assert store.summary()["total"] == 0
    store.record([Label(path="VM01/a.jpg", verdict="clean")])
    assert store.summary()["total"] == 1


def test_store_skips_unreadable_entries(tmp_path):
    (tmp_path / "anatomy-labels.json").write_text(
        json.dumps(
            {
                "labels": [
                    {"path": "VM01/a.jpg", "verdict": "clean"},
                    {"path": "VM01/b.jpg", "verdict": "bogus"},
                    {"verdict": "clean"},
                    "not-an-object",
                ]
            }
        ),
        encoding="utf-8",
    )
    store = LabelStore(tmp_path)
    assert store.summary()["total"] == 1


def test_batch_excludes_already_labelled_images():
    labelled = {"VM01/0000.jpg": Label(path="VM01/0000.jpg", verdict="clean")}
    batch = select_batch(records(4), labelled, size=8)
    assert [record.relative_path for record in batch] == [
        "VM01/0001.jpg",
        "VM01/0002.jpg",
        "VM01/0003.jpg",
    ]


def test_batch_can_revisit_labelled_images():
    labelled = {"VM01/0000.jpg": Label(path="VM01/0000.jpg", verdict="clean")}
    batch = select_batch(records(4), labelled, size=8, include_labelled=True)
    assert len(batch) == 4


def test_batch_samples_rather_than_taking_a_contiguous_slice():
    # Consecutive renders share a prompt, so a head slice would describe one
    # corner of the corpus and its rates would not generalise.
    batch = select_batch(records(200), {}, size=8, rng=random.Random(0))
    paths = [record.relative_path for record in batch]
    assert len(set(paths)) == 8
    assert paths != [f"VM01/{index:04d}.jpg" for index in range(8)]


def test_batch_rejects_an_out_of_range_size():
    with pytest.raises(InvalidLabelRequest):
        select_batch(records(4), {}, size=0)
    with pytest.raises(InvalidLabelRequest):
        select_batch(records(4), {}, size=1000)
