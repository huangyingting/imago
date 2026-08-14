"""Architecture-level naming conventions."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).parents[1]
PACKAGE = ROOT / "src" / "krea2pipe"


def test_project_owned_python_symbols_do_not_use_runtime_brand_names():
    violations = []
    for path in PACKAGE.rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if "comfy" in node.name.casefold():
                    violations.append(f"{path.relative_to(ROOT)}:{node.lineno}:{node.name}")
            elif isinstance(node, ast.arg) and "comfy" in node.arg.casefold():
                violations.append(f"{path.relative_to(ROOT)}:{node.lineno}:{node.arg}")

    assert violations == []


def test_standalone_modules_use_semantic_names():
    names = {path.name for path in PACKAGE.glob("*.py")}

    assert "nodes.py" not in names
    assert "imageutil.py" not in names
    assert {"resolution.py", "image_ops.py", "image_output.py"} <= names
