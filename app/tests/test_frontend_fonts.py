"""Coverage checks for the compact Studio CJK webfont."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from fontTools.ttLib import TTFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "tools/build_cjk_subset.py"


def _load_subset_tool():
    spec = importlib.util.spec_from_file_location("build_cjk_subset", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_studio_cjk_subset_covers_all_runtime_strings():
    tool = _load_subset_tool()
    required = tool.required_codepoints()
    for weight, output in sorted(tool.OUTPUT_BY_WEIGHT.items()):
        font = TTFont(output)
        covered = set().union(
            *(table.cmap.keys() for table in font["cmap"].tables)
        )
        missing = required - covered

        assert not missing, (
            f"regenerate {output.relative_to(PROJECT_ROOT)} with "
            f"tools/build_cjk_subset.py --weight {weight}; "
            f"missing: {''.join(map(chr, sorted(missing)))}"
        )
