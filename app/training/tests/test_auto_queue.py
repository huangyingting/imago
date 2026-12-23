from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import tomllib
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).parents[1]
PIPELINE_SPEC = importlib.util.spec_from_file_location("pipeline", ROOT / "pipeline.py")
assert PIPELINE_SPEC and PIPELINE_SPEC.loader
pipeline = importlib.util.module_from_spec(PIPELINE_SPEC)
sys.modules["pipeline"] = pipeline
PIPELINE_SPEC.loader.exec_module(pipeline)

QUEUE_SPEC = importlib.util.spec_from_file_location("auto_queue", ROOT / "auto_queue.py")
assert QUEUE_SPEC and QUEUE_SPEC.loader
auto_queue = importlib.util.module_from_spec(QUEUE_SPEC)
sys.modules["auto_queue"] = auto_queue
QUEUE_SPEC.loader.exec_module(auto_queue)


class AutoQueueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config_path = self.root / "queue.toml"
        imago_config = self.root / "service" / "imago.toml"
        imago_config.parent.mkdir()
        imago_config.write_text(
            f'model-root = "{self.root / "models"}"\n',
            encoding="utf-8",
        )
        self.config_path.write_text(
            auto_queue.config_template("trainer")
            .replace("/data/imago/training/inbox", str(self.root / "inbox"))
            .replace("/data/imago/training/auto-queue", str(self.root / "state"))
            .replace("/data/imago/training", str(self.root / "training"))
            .replace("/data/imago/imago.toml", str(imago_config))
            .replace(
                "/data/imago/runtime/current/.venv/bin/imago",
                str(self.root / "imago"),
            ),
            encoding="utf-8",
        )
        self.config = auto_queue.load_config(self.config_path)

    def tearDown(self):
        self.temp.cleanup()

    def test_default_contract_keeps_eight_backups(self):
        self.assertEqual(self.config.rolling_backup_count, 8)
        self.assertEqual(self.config.epochs, 31)
        self.assertEqual(self.config.settle_seconds, 120)

    def test_evaluation_defaults_use_the_active_release(self):
        self.assertEqual(
            tomllib.loads(auto_queue.config_template("trainer"))["evaluation"][
                "imago_executable"
            ],
            "/data/imago/runtime/current/.venv/bin/imago",
        )

    def test_evaluation_models_come_from_the_declared_bundle(self):
        bundle = pipeline.declared_bundle(pipeline.training_profile()["bundle"])
        self.assertEqual(self.config.family, bundle["family"])
        self.assertEqual(self.config.model_root, self.root / "models")
        self.assertEqual(self.config.diffusion_model, bundle["model"])
        self.assertTrue(
            pipeline.bundle_component(bundle, "text_encoder").endswith(
                "/" + self.config.text_encoder
            )
        )
        self.assertEqual(
            pipeline.bundle_component(bundle, "vae"), f"vae/{self.config.vae}"
        )
        self.config_path.write_text(
            self.config_path.read_text().replace(bundle["id"], "unknown-bundle"),
        )
        with self.assertRaisesRegex(pipeline.PipelineError, "unknown-bundle"):
            auto_queue.load_config(self.config_path)

    def test_evaluation_executable_follows_release_switches_without_reloading(self):
        current = self.root / "current"
        relative_executable = Path(".venv/bin/imago")
        for slot in ("release-a", "release-b"):
            executable = self.root / slot / relative_executable
            executable.parent.mkdir(parents=True)
            executable.write_text(slot)
        current.symlink_to(self.root / "release-a", target_is_directory=True)
        self.config_path.write_text(
            self.config_path.read_text().replace(
                str(self.root / "imago"),
                str(Path("current") / relative_executable),
            ),
        )
        config = auto_queue.load_config(self.config_path)
        self.assertEqual(config.imago_executable, current / relative_executable)
        self.assertEqual(config.imago_executable.read_text(), "release-a")
        current.unlink()
        current.symlink_to(self.root / "release-b", target_is_directory=True)
        self.assertEqual(config.imago_executable.read_text(), "release-b")

    def test_ready_marker_enqueues_folder_without_waiting(self):
        folder = self.config.inbox / "My Character"
        folder.mkdir(parents=True)
        (folder / "one.jpg").write_bytes(b"image")
        (folder / ".ready").write_text("")

        jobs = auto_queue.discover(self.config, datetime.now(UTC))

        self.assertEqual(len(jobs), 1)
        self.assertTrue(jobs[0]["id"].startswith("my-character-"))
        self.assertEqual(len(jobs[0]["images"]), 1)
        self.assertEqual(
            (self.config.state_directory / "discovery.json").stat().st_mode & 0o777,
            0o644,
        )

    def test_copy_sources_preserves_only_matching_nonempty_captions(self):
        folder = self.root / "drop"
        folder.mkdir()
        (folder / "one.jpg").write_bytes(b"one")
        (folder / "one.txt").write_text("existing caption\n")
        (folder / "two.png").write_bytes(b"two")
        (folder / "two.txt").write_text("")
        (folder / "ignored.sh").write_text("exit 1")
        workspace = self.root / "workspace"

        report = auto_queue.copy_sources(folder, workspace, 10)

        self.assertEqual(report["source_images"], 2)
        self.assertEqual(report["existing_captions"], 1)
        self.assertTrue((workspace / "raw" / "one.txt").is_file())
        self.assertFalse((workspace / "raw" / "ignored.sh").exists())

    def test_completed_fingerprint_is_not_requeued(self):
        folder = self.config.inbox / "person"
        folder.mkdir(parents=True)
        (folder / "one.jpg").write_bytes(b"image")
        (folder / ".ready").write_text("")
        candidate = auto_queue.discover(self.config, datetime.now(UTC))[0]
        auto_queue.write_job(
            self.config,
            {"id": candidate["id"], "status": "complete"},
        )
        self.assertEqual(
            auto_queue.job_path(self.config, candidate["id"]).stat().st_mode & 0o777,
            0o644,
        )

        self.assertFalse(
            auto_queue.eligible(
                self.config,
                candidate,
                datetime.now(UTC),
            )
        )

    def test_persisted_job_survives_source_folder_removal(self):
        auto_queue.write_job(
            self.config,
            {
                "id": "person-0123456789ab",
                "source": str(self.config.inbox / "removed"),
                "fingerprint": "0123456789abcdef",
                "snapshot": "snapshot",
                "status": "training",
            },
        )

        candidates = auto_queue.pending_jobs(self.config, datetime.now(UTC))

        self.assertEqual([item["id"] for item in candidates], ["person-0123456789ab"])
        self.assertEqual(candidates[0]["images"], [])

    @mock.patch.object(auto_queue, "chown_tree")
    def test_project_uses_automatic_trigger_and_eight_backups(self, _chown):
        folder = self.root / "drop"
        folder.mkdir()
        (folder / "one.jpg").write_bytes(b"image")
        fingerprint = auto_queue.folder_fingerprint(folder)
        candidate = {
            "id": "drop-0123456789ab",
            "folder": folder,
            "fingerprint": fingerprint,
            "snapshot": auto_queue.folder_snapshot(folder),
            "images": [folder / "one.jpg"],
        }

        project, captions = auto_queue.prepare_project(self.config, candidate)

        self.assertEqual(project.trigger, f"ct_{fingerprint[:10]}")
        self.assertEqual(project.onetrainer["rolling_backup_count"], 8)
        self.assertEqual(project.onetrainer["epochs"], 31)
        self.assertEqual(captions["existing_captions"], 0)
        marker = json.loads(
            (project.workspace / "automation-import-complete.json").read_text()
        )
        self.assertEqual(marker["fingerprint"], candidate["fingerprint"])

    @mock.patch.object(auto_queue, "chown_tree")
    def test_fully_captioned_project_preserves_curated_images(self, _chown):
        folder = self.root / "drop"
        folder.mkdir()
        (folder / "one.jpg").write_bytes(b"curated image")
        (folder / "one.txt").write_text("visible description\n")
        fingerprint = auto_queue.folder_fingerprint(folder)
        candidate = {
            "id": "drop-0123456789ab",
            "folder": folder,
            "fingerprint": fingerprint,
            "snapshot": auto_queue.folder_snapshot(folder),
            "images": [folder / "one.jpg"],
        }

        project, captions = auto_queue.prepare_project(self.config, candidate)

        self.assertFalse(project.preparation["enabled"])
        self.assertEqual(captions["existing_captions"], 1)
        self.assertEqual(
            (project.images / "one.jpg").read_bytes(),
            b"curated image",
        )
        self.assertEqual(
            (project.images / "one.txt").read_text(),
            f"ct_{fingerprint[:10]}, visible description\n",
        )

    @mock.patch.object(auto_queue, "chown_tree")
    def test_incomplete_import_is_rebuilt_before_reuse(self, _chown):
        folder = self.root / "drop"
        folder.mkdir()
        (folder / "one.jpg").write_bytes(b"complete")
        candidate = {
            "id": "drop-0123456789ab",
            "folder": folder,
            "fingerprint": auto_queue.folder_fingerprint(folder),
            "snapshot": auto_queue.folder_snapshot(folder),
            "images": [folder / "one.jpg"],
        }
        workspace = self.config.training_root / candidate["id"]
        workspace.mkdir(parents=True)
        (workspace / "training.toml").write_text("partial")
        (workspace / "stale").write_text("partial")

        project, _ = auto_queue.prepare_project(self.config, candidate)

        self.assertFalse((workspace / "stale").exists())
        self.assertEqual((project.source_images / "one.jpg").read_bytes(), b"complete")

    @mock.patch.object(auto_queue, "write_job")
    @mock.patch.object(auto_queue, "systemctl")
    def test_inference_service_original_state_is_restored(
        self,
        systemctl,
        _write_job,
    ):
        job = {
            "id": "job",
            "inference_restoration": {
                "was_active": True,
                "was_enabled": False,
                "pending": True,
            },
        }

        auto_queue.restore_inference(self.config, job)

        self.assertEqual(
            systemctl.call_args_list,
            [
                mock.call("disable", auto_queue.INFERENCE_SERVICE),
                mock.call("start", auto_queue.INFERENCE_SERVICE),
            ],
        )
        self.assertFalse(job["inference_restoration"]["pending"])

    @mock.patch.object(auto_queue.subprocess, "Popen")
    @mock.patch.object(auto_queue.pwd, "getpwnam")
    def test_run_as_waits_for_checkpointing_child_after_sigint(
        self,
        getpwnam,
        popen,
    ):
        getpwnam.return_value = mock.Mock(pw_uid=0)
        child = popen.return_value
        child.wait.side_effect = [KeyboardInterrupt(), 0]

        with self.assertRaises(KeyboardInterrupt):
            auto_queue.run_as(
                "trainer",
                ["/bin/true"],
                log=self.root / "run.log",
            )

        self.assertEqual(child.wait.call_count, 2)

    def test_completed_cleanup_removes_large_resumable_state(self):
        path = pipeline.initialize(
            "cleanup",
            "ct_cleanup",
            self.config.training_root / "cleanup",
            False,
            backend="onetrainer",
        )
        project = pipeline.load_config(path)
        backup = project.onetrainer_workspace / "backup"
        cache = project.cache / "onetrainer"
        backup.mkdir(parents=True)
        cache.mkdir(parents=True)
        (backup / "optimizer.pt").write_bytes(b"large")
        (cache / "latent.bin").write_bytes(b"large")
        recommended = project.output / "cleanup-recommended.safetensors"
        final = project.output / "cleanup.safetensors"
        recommended.write_bytes(b"best")
        final.write_bytes(b"last")

        result = auto_queue.completed_project_cleanup(project)

        self.assertFalse(backup.exists())
        self.assertFalse(cache.exists())
        self.assertTrue(recommended.exists())
        self.assertFalse(final.exists())
        self.assertEqual(result["warnings"], [])


if __name__ == "__main__":
    unittest.main()
