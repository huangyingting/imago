from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).parents[1]
for name in ("pipeline", "service", "auto_queue"):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)

auto_queue = sys.modules["auto_queue"]
spec = importlib.util.spec_from_file_location("queue_service", ROOT / "queue_service.py")
assert spec and spec.loader
queue_service = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue_service)


class QueueServiceTests(unittest.TestCase):
    def test_unit_is_persistent_mount_aware_and_write_bounded(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "queue.toml"
            path.write_text(
                auto_queue.config_template("trainer")
                .replace("/data/krea2-training/inbox", str(root / "inbox"))
                .replace("/data/krea2-training/auto-queue", str(root / "state"))
                .replace("/data/krea2-training", str(root / "training"))
                .replace("/data/ComfyUI/models", str(root / "models"))
                .replace(
                    "/data/krea2/releases/release-b/.venv/bin/krea2pipe",
                    str(root / "krea2pipe"),
                )
            )
            config = auto_queue.load_config(path)

            content = queue_service.render_unit(
                config,
                python=Path("/usr/bin/python3"),
                queue_path=ROOT / "auto_queue.py",
            )

            self.assertIn("Restart=always", content)
            self.assertIn("User=root", content)
            self.assertIn("KillMode=control-group", content)
            self.assertIn("SuccessExitStatus=130 SIGINT", content)
            self.assertIn(
                f"KREA2_INSIGHTFACE_ROOT={config.training_root / 'models' / 'insightface'}",
                content,
            )
            self.assertIn("ProtectSystem=strict", content)
            self.assertIn(str(config.training_root), content)
            self.assertIn(str(config.state_directory), content)
            self.assertIn(str(config.model_root / "loras" / "_evaluation"), content)


if __name__ == "__main__":
    unittest.main()
