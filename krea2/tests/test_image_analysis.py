from pathlib import Path

import pytest
from PIL import Image

from krea2pipe.image_analysis import (
    discover_images,
    parse_anatomy_flag,
    parse_anatomy_verification,
)


def test_discover_images_sorts_deduplicates_and_limits(tmp_path: Path):
    nested = tmp_path / "nested"
    nested.mkdir()
    for path in (
        tmp_path / "b.png",
        tmp_path / "a.jpg",
        nested / "c.webp",
    ):
        Image.new("RGB", (4, 4)).save(path)

    images = discover_images(
        [tmp_path, tmp_path / "a.jpg"],
        recursive=True,
        limit=2,
    )

    assert [path.name for path in images] == ["a.jpg", "b.png"]


def test_discover_images_rejects_missing_input(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        discover_images([tmp_path / "missing"])


def test_parse_anatomy_flag_accepts_pass():
    assert parse_anatomy_flag("RESULT: PASS") is False


def test_parse_anatomy_flag_accepts_flag():
    analysis = (
        "RESULT: FLAG\n"
        "SEVERE ANATOMY:\n"
        "- Foreground person: three arms visibly attach to the same torso."
    )

    assert parse_anatomy_flag(analysis) is True


def test_parse_anatomy_flag_rejects_malformed_output():
    with pytest.raises(RuntimeError, match="did not start"):
        parse_anatomy_flag("No visible problems.")


@pytest.mark.parametrize(
    ("verification", "expected"),
    [
        ("VERIFICATION: CONFIRMED", True),
        ("VERIFICATION: REJECTED", False),
    ],
)
def test_parse_anatomy_verification(verification: str, expected: bool):
    assert parse_anatomy_verification(verification) is expected


def test_parse_anatomy_verification_rejects_malformed_output():
    with pytest.raises(RuntimeError, match="did not return"):
        parse_anatomy_verification("Probably confirmed.")
