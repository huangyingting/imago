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

    def test_local_monitor_paths_match_the_service_contract(self):
        monitor = ROOT / "monitor"
        for name in ("monitor.py", "admin_cli.py", "config.example.yaml"):
            text = (monitor / name).read_text()
            self.assertIn("/var/lib/imago-monitor/state.json", text)
            self.assertIn("/var/lib/imago-monitor/commands", text)
            self.assertNotIn("/var/lib/monitor/", text)
        service = (monitor / "systemd" / "imago-monitor.service").read_text()
        self.assertIn("/etc/imago-monitor/config.yaml", service)
        self.assertIn("/etc/imago-monitor/secrets.env", service)
        self.assertIn("/etc/imago-monitor/config.yaml", (monitor / "queue_stop" / "watch.py").read_text())

    def test_current_gateway_and_queue_stop_use_canonical_imago_paths(self):
        monitor = ROOT / "monitor"
        gateway = (monitor / "systemd/unified-monitor-gateway.service").read_text()
        self.assertIn("https://<function-app>.azurewebsites.net/api", gateway)
        for name in ("systemd/unified-monitor-gateway.service", "systemd/imago-queue-stop.service"):
            text = (monitor / name).read_text()
            self.assertIn("/opt/imago-monitor", text)
            self.assertIn("/etc/imago-monitor", text)
            for legacy in ("krea2-monitor", "krea2monitor", "krea2-queue-stop"):
                self.assertNotIn(legacy, text)


if __name__ == "__main__":
    unittest.main()
