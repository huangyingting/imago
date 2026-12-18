"""Static deployment workflow contracts."""

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = (
    ROOT / ".github" / "workflows" / "deploy-monitor.yml"
).read_text()


class DeploymentContractTests(unittest.TestCase):
    def test_docs_and_tests_do_not_trigger_production_deployment(self):
        self.assertNotIn("- monitor/**", WORKFLOW)
        self.assertIn("- monitor/*.py", WORKFLOW)
        self.assertIn("- monitor/infra/**", WORKFLOW)
        self.assertIn("- monitor/requirements.txt", WORKFLOW)


if __name__ == "__main__":
    unittest.main()
