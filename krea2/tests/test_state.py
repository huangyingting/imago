from pathlib import Path

import pytest

from krea2pipe.state import atomic_write_text


def test_atomic_write_text_validates_before_replacing(tmp_path):
    path = tmp_path / "state.json"
    path.write_text("old", encoding="utf-8")

    def reject(temporary: Path) -> None:
        assert temporary.read_text(encoding="utf-8") == "new"
        raise ValueError("invalid replacement")

    with pytest.raises(ValueError, match="invalid replacement"):
        atomic_write_text(path, "new", validate=reject)

    assert path.read_text(encoding="utf-8") == "old"
    assert list(tmp_path.glob(f".{path.name}.*.tmp{path.suffix}")) == []


def test_atomic_write_text_replaces_content_and_preserves_mode(tmp_path):
    path = tmp_path / "state.json"
    path.write_text("old", encoding="utf-8")
    path.chmod(0o640)

    atomic_write_text(path, "new\n", mode=path.stat().st_mode)

    assert path.read_text(encoding="utf-8") == "new\n"
    assert path.stat().st_mode & 0o777 == 0o640
