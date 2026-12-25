"""Tests for durable Identity Edit reference preprocessing."""

from __future__ import annotations

import os
import threading
from io import BytesIO

import pytest
from PIL import Image

from imago import identity_references as identity_references_module
from imago.identity_references import (
    IdentityReferenceStore,
    InvalidIdentityReference,
    MAX_REFERENCE_SIDE,
)


def _encoded_image(
    size: tuple[int, int],
    *,
    mode: str = "RGB",
    image_format: str = "PNG",
) -> bytes:
    buffer = BytesIO()
    color = (40, 80, 120, 128) if mode == "RGBA" else (40, 80, 120)
    Image.new(mode, size, color).save(buffer, format=image_format)
    return buffer.getvalue()


def test_identity_reference_store_normalizes_and_deduplicates(tmp_path):
    store = IdentityReferenceStore(tmp_path / "state")
    data = _encoded_image((3_000, 1_500), mode="RGBA")

    first = store.put(data, "image/png")
    second = store.put(data, "image/png")

    assert first.reference_id == second.reference_id
    assert first.path == second.path
    assert first.source_width == 3_000
    assert first.source_height == 1_500
    assert first.width == MAX_REFERENCE_SIDE
    assert first.height == MAX_REFERENCE_SIDE // 2
    assert first.path.parent.name == "identity-references"
    with Image.open(first.path) as prepared:
        assert prepared.format == "PNG"
        assert prepared.mode == "RGB"
        assert prepared.size == (MAX_REFERENCE_SIDE, MAX_REFERENCE_SIDE // 2)


@pytest.mark.parametrize(
    ("data", "content_type", "message"),
    [
        (b"", "image/png", "must not be empty"),
        (b"not an image", "image/png", "corrupt or unsupported"),
        (_encoded_image((32, 32)), "image/jpeg", "do not match"),
        (_encoded_image((32, 32)), "image/gif", "PNG, JPEG, or WebP"),
    ],
)
def test_identity_reference_store_rejects_invalid_uploads(
    tmp_path,
    data,
    content_type,
    message,
):
    store = IdentityReferenceStore(tmp_path / "state")

    with pytest.raises(InvalidIdentityReference, match=message):
        store.put(data, content_type)


def test_identity_reference_store_rejects_unmanaged_ids(tmp_path):
    store = IdentityReferenceStore(tmp_path / "state")

    with pytest.raises(InvalidIdentityReference, match="invalid"):
        store.resolve("../outside")
    with pytest.raises(InvalidIdentityReference, match="not found"):
        store.resolve("0" * 32)


def test_identity_reference_store_lists_recent_prepared_images(tmp_path):
    store = IdentityReferenceStore(tmp_path / "state")
    older = store.put(_encoded_image((40, 20)), "image/png")
    newer = store.put(_encoded_image((20, 40)), "image/png")
    os.utime(older.path, ns=(1_000_000_000, 1_000_000_000))
    os.utime(newer.path, ns=(2_000_000_000, 2_000_000_000))

    recent = store.list_recent()

    assert [reference.reference_id for reference in recent] == [
        newer.reference_id,
        older.reference_id,
    ]
    assert (recent[0].width, recent[0].height) == (20, 40)
    assert store.list_recent(limit=1) == [recent[0]]

    thumbnail = store.thumbnail(newer.reference_id)
    with Image.open(thumbnail) as preview:
        assert preview.format == "WEBP"
        assert preview.size == (20, 40)
    assert store.thumbnail(newer.reference_id) == thumbnail


def test_identity_reference_store_prunes_oldest_unprotected_history(
    tmp_path,
    monkeypatch,
):
    protected: set[str] = set()
    store = IdentityReferenceStore(
        tmp_path / "state",
        lambda: protected,
    )
    references = [
        store.put(_encoded_image((40 + index, 20)), "image/png")
        for index in range(4)
    ]
    protected.add(references[0].reference_id)
    for index, reference in enumerate(references, start=1):
        os.utime(reference.path, ns=(index, index))
    removed_thumbnail = store.thumbnail(references[1].reference_id)

    monkeypatch.setattr(
        identity_references_module,
        "MAX_STORED_REFERENCES",
        2,
    )
    newest = store.put(_encoded_image((80, 20)), "image/png")

    assert references[0].path.is_file()
    assert not references[1].path.exists()
    assert not references[2].path.exists()
    assert references[3].path.is_file()
    assert newest.path.is_file()
    assert not removed_thumbnail.exists()


def test_submission_guard_blocks_pruning_until_reference_is_protected(
    tmp_path,
    monkeypatch,
):
    protected: set[str] = set()
    store = IdentityReferenceStore(
        tmp_path / "state",
        lambda: protected,
    )
    original = store.put(_encoded_image((40, 20)), "image/png")
    os.utime(original.path, ns=(1, 1))
    monkeypatch.setattr(
        identity_references_module,
        "MAX_STORED_REFERENCES",
        1,
    )
    attempted = threading.Event()
    uploaded = []

    def upload() -> None:
        attempted.set()
        uploaded.append(
            store.put(_encoded_image((80, 20)), "image/png")
        )

    with store.submission_guard():
        thread = threading.Thread(target=upload)
        thread.start()
        assert attempted.wait(1)
        thread.join(timeout=0.05)
        assert thread.is_alive()
        protected.add(original.reference_id)

    thread.join(timeout=2)
    assert not thread.is_alive()
    assert original.path.is_file()
    assert uploaded[0].path.is_file()


def test_edit_uploads_check_the_pixel_limit_before_decoding(tmp_path, monkeypatch):
    from imago import image_description

    monkeypatch.setattr(image_description, "MAX_IMAGE_PIXELS", 100)
    data = _encoded_image((11, 10))
    decoded = []
    load = Image.Image.load

    def counting_load(image):
        decoded.append(image.size)
        return load(image)

    monkeypatch.setattr(Image.Image, "load", counting_load)
    store = IdentityReferenceStore(tmp_path / "state")
    with pytest.raises(InvalidIdentityReference, match="at most 100 pixels"):
        store.put_edit(data, "image/png", "source")
    assert decoded == []


def test_reference_previews_do_not_hold_the_store_lock(tmp_path):
    store = IdentityReferenceStore(tmp_path / "state")
    reference = store.put(_encoded_image((64, 64)), "image/png")
    with store.submission_guard():
        finished = []
        thread = threading.Thread(target=lambda: finished.append(store.thumbnail(reference.reference_id)))
        thread.start()
        thread.join(timeout=5)
    assert finished and finished[0].is_file()
