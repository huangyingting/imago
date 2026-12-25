"""CPU tests for the workflow & Chat Edit golden evaluation harness."""

from __future__ import annotations

import io
import importlib.util
from pathlib import Path

from PIL import Image

TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "run_workflow_golden_eval.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("run_workflow_golden_eval", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_golden_eval_dry_run_validates_all_template_and_edit_cases() -> None:
    tool = _load_tool()
    results = tool.validate_golden_cases_offline()
    assert len(results) == len(tool.GOLDEN_TEMPLATE_CASES) + len(tool.GOLDEN_EDIT_CASES)
    failures = [row for row in results if row["status"] != "passed"]
    assert failures == []


def test_measure_outside_mask_preservation_detects_leakage() -> None:
    tool = _load_tool()
    src = tool.synthesize_fixture_png("portrait")
    mask = tool.synthesize_fixture_png("mask_center")

    # Identical output -> exact preservation
    clean = tool.measure_outside_mask_preservation(src, src, mask)
    assert clean["outside_mad"] == 0.0
    assert clean["outside_psnr_db"] >= 90.0

    # Global brightness shift leaks outside mask -> detected cleanly
    shifted = Image.open(io.BytesIO(src)).convert("RGB")
    shifted = Image.eval(shifted, lambda v: min(255, v + 40))
    buf = io.BytesIO()
    shifted.save(buf, format="PNG")
    leaked = tool.measure_outside_mask_preservation(src, buf.getvalue(), mask)
    assert leaked["outside_mad"] > 20.0


def test_golden_eval_cli_dry_run_outputs_reports(tmp_path: Path) -> None:
    tool = _load_tool()
    out_json = tmp_path / "golden.json"
    out_md = tmp_path / "golden.md"
    code = tool.main(["--dry-run", "--output-json", str(out_json), "--output-md", str(out_md)])
    assert code == 0
    assert out_json.is_file()
    assert out_md.is_file()
    assert "edit-masked-local" in out_md.read_text(encoding="utf-8")
