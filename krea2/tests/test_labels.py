import json
from pathlib import Path
import random

import pytest

from krea2pipe.labels import (
    InvalidLabelRequest,
    Label,
    LabelStore,
    THUMBNAIL_DIRECTORY,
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


def test_store_captures_a_stable_training_thumbnail(tmp_path):
    source = tmp_path / "cache" / "thumbnail.webp"
    source.parent.mkdir()
    source.write_bytes(b"cached-webp")
    store = LabelStore(tmp_path / "state")

    store.record(
        [Label(path="VM01/a.jpg", verdict="defect")],
        thumbnails={"VM01/a.jpg": source},
    )

    label = store.get("VM01/a.jpg")
    assert label is not None
    assert label.thumbnail == f"{THUMBNAIL_DIRECTORY}/VM01/a.jpg.webp"
    captured = store.path.parent / label.thumbnail
    assert captured.read_bytes() == b"cached-webp"
    source.unlink()
    assert captured.read_bytes() == b"cached-webp"

    reopened = LabelStore(tmp_path / "state")
    assert reopened.get("VM01/a.jpg").thumbnail == label.thumbnail


def test_thumbnail_backfill_preserves_version_one_label_metadata(tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    manifest = state / "anatomy-labels.json"
    manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "labels": [
                    {
                        "path": "VM01/a.jpg",
                        "verdict": "defect",
                        "note": "extra arm",
                        "labelled_at": "2026-08-17T01:02:03+00:00",
                    }
                ],
            }
        )
    )
    source = tmp_path / "thumbnail.webp"
    source.write_bytes(b"thumbnail")
    store = LabelStore(state)

    store.record(
        store.all().values(),
        thumbnails={"VM01/a.jpg": source},
    )

    label = store.get("VM01/a.jpg")
    assert label.verdict == "defect"
    assert label.note == "extra arm"
    assert label.labelled_at == "2026-08-17T01:02:03+00:00"
    assert label.thumbnail.endswith("VM01/a.jpg.webp")
    payload = json.loads(manifest.read_text())
    assert payload["version"] == 2


def test_store_replaces_a_captured_thumbnail_atomically(tmp_path):
    first = tmp_path / "first.webp"
    second = tmp_path / "second.webp"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    store = LabelStore(tmp_path / "state")

    store.record(
        [Label(path="VM01/a.jpg", verdict="defect")],
        thumbnails={"VM01/a.jpg": first},
    )
    store.record(
        [Label(path="VM01/a.jpg", verdict="clean")],
        thumbnails={"VM01/a.jpg": second},
    )

    label = store.get("VM01/a.jpg")
    assert (store.path.parent / label.thumbnail).read_bytes() == b"second"
    assert not list(
        (store.path.parent / THUMBNAIL_DIRECTORY / "VM01").glob("*.tmp")
    )


def test_store_preserves_a_thumbnail_when_only_the_verdict_changes(tmp_path):
    source = tmp_path / "thumbnail.webp"
    source.write_bytes(b"thumbnail")
    store = LabelStore(tmp_path / "state")
    store.record(
        [Label(path="VM01/a.jpg", verdict="defect")],
        thumbnails={"VM01/a.jpg": source},
    )

    store.record([Label(path="VM01/a.jpg", verdict="clean")])

    assert store.get("VM01/a.jpg").thumbnail.endswith("VM01/a.jpg.webp")


def test_store_requires_every_thumbnail_before_mutating(tmp_path):
    source = tmp_path / "thumbnail.webp"
    source.write_bytes(b"thumbnail")
    store = LabelStore(tmp_path / "state")

    with pytest.raises(InvalidLabelRequest, match="thumbnail missing"):
        store.record(
            [
                Label(path="VM01/a.jpg", verdict="clean"),
                Label(path="VM01/b.jpg", verdict="clean"),
            ],
            thumbnails={"VM01/a.jpg": source},
        )

    assert store.summary()["total"] == 0
    assert not (tmp_path / "state" / THUMBNAIL_DIRECTORY).exists()


@pytest.mark.parametrize(
    "path",
    ("../escape.jpg", "/absolute.jpg", r"VM01\windows.jpg", "."),
)
def test_store_rejects_unsafe_training_paths(tmp_path, path):
    store = LabelStore(tmp_path)
    with pytest.raises(InvalidLabelRequest, match="safe relative path"):
        store.record([Label(path=path, verdict="clean")])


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


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        {"labels": None},
        {"labels": {}},
    ],
)
def test_store_recovers_from_invalid_document_shapes(tmp_path, payload):
    (tmp_path / "anatomy-labels.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )
    store = LabelStore(tmp_path)
    assert store.summary()["total"] == 0
    store.record([Label(path="VM01/a.jpg", verdict="clean")])
    assert LabelStore(tmp_path).summary()["total"] == 1


def test_store_retries_after_a_transient_read_error(tmp_path, monkeypatch):
    path = tmp_path / "anatomy-labels.json"
    path.write_text(
        json.dumps(
            {"labels": [{"path": "VM01/a.jpg", "verdict": "clean"}]}
        ),
        encoding="utf-8",
    )
    store = LabelStore(tmp_path)
    read_text = Path.read_text

    def fail_once(file, *args, **kwargs):
        if file == path:
            raise OSError("temporary filesystem failure")
        return read_text(file, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_once)
    with pytest.raises(OSError, match="temporary filesystem failure"):
        store.summary()
    monkeypatch.setattr(Path, "read_text", read_text)

    assert store.summary()["clean"] == 1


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
