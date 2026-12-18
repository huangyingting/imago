"""Architecture-level naming conventions."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).parents[1]
PACKAGE = ROOT / "backend" / "imago"
LEGACY_TERMS = (
    "usdu",
    "ultimate_sd_upscale",
    "negpip",
    "krea2edit",
    "krea2t-enhancer",
    "kreaseedvarianceenhancer",
)
BOUNDARY_NAMES = (
    "/data/ComfyUI/models",
    "comfy-kitchen",
    "comfy_kitchen",
    ".comfy_quant",
    "comfyui_model_assets",  # Existing provisioning manifest schema.
    "comfyui_lora_assets",  # Existing provisioning manifest schema.
)


def test_project_owned_python_symbols_use_project_vocabulary():
    violations = []
    for path in PACKAGE.rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = node.name.casefold()
                if "comfy" in name or any(term in name for term in LEGACY_TERMS):
                    violations.append(f"{path.relative_to(ROOT)}:{node.lineno}:{node.name}")
            elif isinstance(node, ast.arg):
                name = node.arg.casefold()
                if "comfy" in name or any(term in name for term in LEGACY_TERMS):
                    violations.append(
                        f"{path.relative_to(ROOT)}:{node.lineno}:{node.arg}"
                    )

    assert violations == []


def test_standalone_modules_use_semantic_names():
    names = {path.name for path in PACKAGE.glob("*.py")}

    assert "nodes.py" not in names
    assert "imageutil.py" not in names
    assert "usdu.py" not in names
    assert {
        "resolution.py",
        "image_ops.py",
        "image_output.py",
        "tiled_redraw.py",
    } <= names


def test_primary_project_surfaces_do_not_reference_legacy_names():
    violations = []
    suffixes = {".py", ".md", ".toml", ".sh"}
    exempt = {
        ROOT / "THIRD_PARTY_NOTICES.md",
        ROOT / "docs" / "migration.md",
        ROOT / "deploy" / "migrate-imago.py",
        ROOT / "tests" / "test_imago_migration.py",
        Path(__file__),
    }
    paths = [
        ROOT / "README.md",
        ROOT / "imago.toml",
        ROOT / "pyproject.toml",
    ]
    for directory in (PACKAGE, ROOT / "tests", ROOT / "docs", ROOT / "deploy", ROOT / "tools"):
        paths.extend(directory.rglob("*"))
    for path in paths:
        if (
            not path.is_file()
            or path.suffix not in suffixes
            or path in exempt
            or "third_party" in path.parts
        ):
            continue
        for line_number, line in enumerate(path.read_text().splitlines(), 1):
            normalized = line.casefold()
            for boundary in BOUNDARY_NAMES:
                normalized = normalized.replace(boundary.casefold(), "")
            terms = ("comfyui", *LEGACY_TERMS)
            if any(term in normalized for term in terms):
                violations.append(
                    f"{path.relative_to(ROOT)}:{line_number}:{line.strip()}"
                )

    assert violations == []
