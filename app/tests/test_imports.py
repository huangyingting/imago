"""Every module imports on its own: no import cycle depends on which module a
process happens to load first."""

from __future__ import annotations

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
