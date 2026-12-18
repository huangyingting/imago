from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


ROOT = Path(__file__).parents[1]
PIPELINE_SPEC = importlib.util.spec_from_file_location("pipeline", ROOT / "pipeline.py")
assert PIPELINE_SPEC and PIPELINE_SPEC.loader
pipeline = importlib.util.module_from_spec(PIPELINE_SPEC)
sys.modules["pipeline"] = pipeline
PIPELINE_SPEC.loader.exec_module(pipeline)

PREPARE_SPEC = importlib.util.spec_from_file_location(
    "prepare_dataset",
    ROOT / "prepare_dataset.py",
)
assert PREPARE_SPEC and PREPARE_SPEC.loader
prepare_dataset = importlib.util.module_from_spec(PREPARE_SPEC)
sys.modules["prepare_dataset"] = prepare_dataset
PREPARE_SPEC.loader.exec_module(prepare_dataset)

EVALUATE_SPEC = importlib.util.spec_from_file_location("evaluate", ROOT / "evaluate.py")
assert EVALUATE_SPEC and EVALUATE_SPEC.loader
evaluate = importlib.util.module_from_spec(EVALUATE_SPEC)
sys.modules["evaluate"] = evaluate
EVALUATE_SPEC.loader.exec_module(evaluate)


class EvaluateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        path = pipeline.initialize(
            "alice",
            "ohwx_alice",
            self.root / "alice",
            False,
            backend="onetrainer",
        )
        self.config = pipeline.load_config(path)

    def tearDown(self):
        self.temp.cleanup()

    def add_backup(self, epoch: int) -> None:
        path = self.config.onetrainer_workspace / "backup" / f"backup-{epoch}"
        (path / "lora").mkdir(parents=True)
        (path / "lora" / "lora.safetensors").write_bytes(bytes([epoch]))
        (path / "meta.json").write_text(
            json.dumps(
                {
                    "train_progress": {
                        "epoch": epoch,
                        "epoch_step": 0,
                        "epoch_sample": 0,
                        "global_step": epoch * 30,
                    }
                }
            )
        )

    def test_checkpoint_selection_is_bounded_to_latest_eight(self):
        for epoch in range(20, 32):
            self.add_backup(epoch)

        valid = [
            (
                (epoch * 30, epoch, 0),
                self.config.onetrainer_workspace / "backup" / f"backup-{epoch}",
            )
            for epoch in range(31, 19, -1)
        ]
        with mock.patch.object(
            pipeline,
            "valid_onetrainer_backups",
            return_value=valid,
        ):
            checkpoints = evaluate.retained_checkpoints(self.config, 8)

        self.assertEqual([item.epoch for item in checkpoints], list(range(24, 32)))

    def test_identity_score_rewards_consistency_and_coverage(self):
        reference = np.asarray([1.0, 0.0], dtype=np.float32)
        paths = [self.root / f"{index}.jpg" for index in range(4)]
        values = iter(
            [
                np.asarray([1.0, 0.0], dtype=np.float32),
                np.asarray([0.9, 0.1], dtype=np.float32),
                np.asarray([0.95, 0.05], dtype=np.float32),
                np.asarray([0.92, 0.08], dtype=np.float32),
            ]
        )
        original = evaluate.embedding
        evaluate.embedding = lambda _app, _path: next(values)
        try:
            result = evaluate.score_images(None, reference, paths)
        finally:
            evaluate.embedding = original

        self.assertEqual(result["face_coverage"], 1.0)
        self.assertGreater(result["score"], 0.9)

    def test_evaluation_config_has_a_valid_source_and_fixed_settings(self):
        path = self.root / "evaluation.toml"
        prompts = self.root / "prompts.txt"
        prompts.write_text("portrait\n", encoding="utf-8")

        evaluate.evaluation_config(
            path,
            model_root=self.root / "models",
            media_dir=self.root / "media",
            state=self.root / "state",
            prompts_file=prompts,
            adapter_name="_evaluation/alice.safetensors",
            strength=1.2,
            seed=424242,
            diffusion_model="dit.safetensors",
            text_encoder="text.safetensors",
            vae="vae.safetensors",
        )

        with path.open("rb") as handle:
            generated = tomllib.load(handle)
        self.assertEqual(generated["sources"], [str(prompts)])
        self.assertEqual(generated["media-dir"], str(self.root / "media"))
        self.assertNotIn("output-dir", generated)
        self.assertNotIn("job-output-dir", generated)
        self.assertEqual(generated["seed"], 424242)
        self.assertEqual(generated["pipeline-overrides"]["steps"], 8)
        self.assertFalse(generated["pipeline-overrides"]["run-seedvr2"])

    def test_cleanup_adapters_removes_only_project_evaluation_files(self):
        directory = self.root / "loras"
        directory.mkdir()
        stale = directory / "alice-epoch31.safetensors"
        other = directory / "bob-epoch31.safetensors"
        stale.write_bytes(b"stale")
        other.write_bytes(b"other")

        evaluate.cleanup_adapters(directory, "alice")

        self.assertFalse(stale.exists())
        self.assertTrue(other.exists())


if __name__ == "__main__":
    unittest.main()
