"""The deploy script packages every local module the Function code imports."""
import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class FunctionPackageTests(unittest.TestCase):
    def test_package_holds_every_local_module_it_imports(self):
        script = (ROOT / "infra" / "deploy.sh").read_text()
        packaged = set(re.findall(r'\$PROJECT_ROOT/([a-z_]+)\.py', script)) | {"hooks"}
        local = {path.stem for path in ROOT.glob("*.py")} | {"hooks", "queue_stop"}
        missing = set()
        for module in packaged - {"hooks"}:
            for node in ast.walk(ast.parse((ROOT / f"{module}.py").read_text())):
                if isinstance(node, ast.Import):
                    names = [alias.name.split(".")[0] for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module.split(".")[0]]
                else:
                    continue
                missing.update((module, name) for name in names if name in local - packaged)
        self.assertEqual(sorted(missing), [])


if __name__ == "__main__":
    unittest.main()
