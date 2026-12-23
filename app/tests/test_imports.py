"""Every module imports on its own: no import cycle depends on which module a
process happens to load first. No module defines a name twice, silently
replacing the first definition."""

from __future__ import annotations

import ast
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "backend" / "imago"
#: Vendored code imported only through its own entry points.
VENDORED = {"seedvr2", "dlss5nr", "__pycache__"}


def _modules() -> list[str]:
    return sorted(
        "imago." + ".".join(path.relative_to(PACKAGE).with_suffix("").parts).removesuffix(".__init__")
        if path.name != "__init__.py" or path.parent != PACKAGE else "imago"
        for path in PACKAGE.rglob("*.py")
        if not VENDORED.intersection(path.parts)
    )


def _import_alone(module: str) -> tuple[str, str]:
    result = subprocess.run(
        [sys.executable, "-c", f"import {module}"], capture_output=True, text=True,
        cwd=PACKAGE.parent,
    )
    return module, "" if result.returncode == 0 else (result.stderr.strip().splitlines() or ["?"])[-1]


def test_every_module_imports_first_in_a_fresh_interpreter():
    with ThreadPoolExecutor(16) as pool:
        failures = [(module, error) for module, error in pool.map(_import_alone, _modules()) if error]
    assert not failures, failures


def test_no_module_defines_a_name_twice():
    duplicates = []
    for path in PACKAGE.rglob("*.py"):
        if VENDORED.intersection(path.parts):
            continue
        tree = ast.parse(path.read_text())
        for scope in (tree, *(node for node in tree.body if isinstance(node, ast.ClassDef))):
            seen: set[str] = set()
            for node in scope.body:
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                # Property setters and overloads repeat a name on purpose.
                if node.name in seen and not node.decorator_list:
                    duplicates.append(f"{path.relative_to(PACKAGE)}:{node.lineno} {node.name}")
                seen.add(node.name)
    assert not duplicates, duplicates
