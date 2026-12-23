from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).parents[1]
PIPELINE_SPEC = importlib.util.spec_from_file_location(
    "pipeline",
    ROOT / "pipeline.py",
)
assert PIPELINE_SPEC is not None and PIPELINE_SPEC.loader is not None
pipeline = importlib.util.module_from_spec(PIPELINE_SPEC)
sys.modules["pipeline"] = pipeline
PIPELINE_SPEC.loader.exec_module(pipeline)

SERVICE_SPEC = importlib.util.spec_from_file_location(
    "character_training_service",
    ROOT / "service.py",
)
assert SERVICE_SPEC is not None and SERVICE_SPEC.loader is not None
service = importlib.util.module_from_spec(SERVICE_SPEC)
SERVICE_SPEC.loader.exec_module(service)


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config_path = pipeline.initialize(
            "alice",
            "ohwx_alice",
            self.root / "alice",
            False,
            backend="fizgig",
        )
        self.config = pipeline.load_config(self.config_path)

    def tearDown(self):
        self.temp.cleanup()

    def test_service_name_is_project_scoped(self):
        self.assertEqual(
            service.service_name(self.config),
            "character-training-alice.service",
        )

    def test_render_unit_is_resumable_and_mount_aware(self):
        content = service.render_unit(
            self.config,
            user="trainer",
            python=Path("/usr/bin/python3"),
            pipeline_path=ROOT / "pipeline.py",
        )
        self.assertIn(" service --config ", content)
        self.assertIn("Restart=on-failure", content)
        self.assertIn("WantedBy=multi-user.target", content)
        self.assertIn(str(self.config.workspace), content)
        self.assertIn(str(self.config.models_directory), content)
        self.assertIn("User=trainer", content)
        self.assertIn("KillMode=mixed", content)
        self.assertIn("SuccessExitStatus=130", content)

    def test_onetrainer_unit_allows_backup_time_and_mounts_model(self):
        config_path = pipeline.initialize(
            "alice-ot",
            "ohwx_alice",
            self.root / "alice-ot",
            False,
            backend="onetrainer",
        )
        config = pipeline.load_config(config_path)
        content = service.render_unit(
            config,
            user="trainer",
            python=Path("/usr/bin/python3"),
            pipeline_path=ROOT / "pipeline.py",
        )
        self.assertIn("TimeoutStopSec=1800", content)
        self.assertIn(str(config.onetrainer_root), content)
        self.assertIn(str(config.onetrainer_base_model), content)

    def test_managed_inference_is_restored_only_after_completion(self):
        config = pipeline.load_config(self.config_path)
        config = replace(
            config,
            training={**config.training, "manage_inference_service": True},
        )
        content = service.render_unit(
            config,
            user="trainer",
            python=Path("/usr/bin/python3"),
            pipeline_path=ROOT / "pipeline.py",
        )
        self.assertIn("Conflicts=imago.service", content)
        self.assertIn("ExecStopPost=+", content)
        self.assertIn("restore-inference --config", content)

    def test_render_unit_rejects_invalid_user(self):
        with self.assertRaisesRegex(pipeline.PipelineError, "invalid service user"):
            service.render_unit(
                self.config,
                user="bad user",
                python=Path("/usr/bin/python3"),
                pipeline_path=ROOT / "pipeline.py",
            )

    def test_systemd_path_uses_directive_escaping(self):
        self.assertEqual(
            service.systemd_path("/data/my character/100%"),
            "/data/my\\x20character/100\\x25",
        )

    @mock.patch.object(service, "require_root")
    @mock.patch.object(service, "systemctl")
    def test_install_writes_and_enables_unit(self, systemctl, _require_root):
        python = self.root / "python3"
        python.write_bytes(b"python")
        python.chmod(0o700)
        systemd = self.root / "systemd"
        systemd.mkdir()
        unit = service.install(
            self.config,
            user="trainer",
            python=python,
            start=True,
            systemd_directory=systemd,
        )
        self.assertEqual(unit, systemd / "character-training-alice.service")
        self.assertIn(" service --config ", unit.read_text(encoding="utf-8"))
        self.assertEqual(
            systemctl.call_args_list,
            [
                mock.call("daemon-reload"),
                mock.call("enable", "character-training-alice.service"),
                mock.call("start", "character-training-alice.service"),
            ],
        )

    @mock.patch.object(service, "require_root")
    @mock.patch.object(service, "systemctl")
    def test_install_rejects_non_executable_python(self, systemctl, _require_root):
        python = self.root / "python3"
        python.write_bytes(b"python")

        with self.assertRaisesRegex(
            pipeline.PipelineError,
            "Python executable is not executable",
        ):
            service.install(
                self.config,
                user="trainer",
                python=python,
                start=False,
                systemd_directory=self.root / "systemd",
            )

        systemctl.assert_not_called()

    @mock.patch.object(service, "require_root")
    @mock.patch.object(service, "systemctl")
    @mock.patch.object(service.pipeline, "request_pause")
    def test_pause_disables_boot_restart(
        self,
        request_pause,
        systemctl,
        _require_root,
    ):
        pause_path = self.config.output / ".pause_requested"
        request_pause.return_value = pause_path
        calls = mock.Mock()
        calls.attach_mock(systemctl, "systemctl")
        calls.attach_mock(request_pause, "request_pause")
        self.assertEqual(service.pause(self.config), pause_path)
        self.assertEqual(
            calls.mock_calls,
            [
                mock.call.systemctl(
                    "disable",
                    "character-training-alice.service",
                ),
                mock.call.request_pause(self.config),
            ],
        )

    @mock.patch.object(service, "require_root")
    @mock.patch.object(service, "systemctl")
    def test_onetrainer_pause_disables_then_stops(self, systemctl, _require_root):
        config_path = pipeline.initialize(
            "alice-ot",
            "ohwx_alice",
            self.root / "alice-ot",
            False,
            backend="onetrainer",
        )
        config = pipeline.load_config(config_path)
        result = service.pause(config)
        self.assertIn("backup completed", result)
        self.assertEqual(
            systemctl.call_args_list,
            [
                mock.call("disable", "character-training-alice-ot.service"),
                mock.call("stop", "character-training-alice-ot.service"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
