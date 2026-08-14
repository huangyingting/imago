from pathlib import Path

import pytest
from PIL import Image

from krea2pipe.image_analysis import (
    build_analysis_prompt,
    discover_images,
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


def test_build_analysis_prompt_includes_generation_prompt():
    prompt = build_analysis_prompt("Review visible defects.", "A red fox.")

    assert prompt.startswith("Review visible defects.")
    assert "ORIGINAL GENERATION PROMPT:\nA red fox." in prompt


def test_build_analysis_prompt_marks_missing_provenance():
    prompt = build_analysis_prompt("Review visible defects.", None)

    assert "prompt adherence as unavailable" in prompt
