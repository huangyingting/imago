from __future__ import annotations

import importlib.util
import json
import multiprocessing
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


MODULE_PATH = Path(__file__).parents[1] / "pipeline.py"
SPEC = importlib.util.spec_from_file_location("character_training_pipeline", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
pipeline = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = pipeline
SPEC.loader.exec_module(pipeline)


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]], metadata=None):
    offset = 0
    header = {"__metadata__": metadata or {}}
    payload = bytearray()
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(data)],
        }
        payload.extend(data)
        offset += len(data)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.workspace = self.root / "alice"
        self.config_path = pipeline.initialize(
            "alice",
            "ohwx_alice",
            self.workspace,
            False,
        )
        self.config = pipeline.load_config(self.config_path)

    def tearDown(self):
        self.temp.cleanup()

    def add_images(self, count=12):
        for index in range(count):
            image = self.config.images / f"{index:03d}.png"
            image.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes([index]) * 32)
            image.with_suffix(".txt").write_text(
                f"{self.config.trigger}, adult woman, portrait {index}",
                encoding="utf-8",
            )

    def test_init_creates_an_isolated_project(self):
        self.assertTrue(self.config.images.is_dir())
        self.assertTrue(self.config.cache.is_dir())
        self.assertEqual(self.config.name, "alice")
        self.assertEqual(self.config.trigger, "ohwx_alice")
        self.assertEqual(self.config.tool_revision, pipeline.FIZGIG_REVISION)
        self.assertIn(
            "photorealistic full-body",
            self.config.prompts_file.read_text(encoding="utf-8"),
        )

    def test_dataset_report_requires_unique_captioned_images(self):
        self.add_images()
        report = pipeline.dataset_report(self.config, require_captions=True)
        self.assertEqual(report["images"], 12)
        self.assertEqual(report["errors"], [])

        (self.config.images / "000.txt").unlink()
        report = pipeline.dataset_report(self.config, require_captions=True)
        self.assertTrue(any("no non-empty" in item for item in report["errors"]))

    def test_automatic_epochs_targets_image_presentations(self):
        self.add_images(30)
        self.assertEqual(pipeline.automatic_epochs(self.config, 30), 40)
        self.assertEqual(pipeline.automatic_epochs(self.config, 12), 60)
        self.assertEqual(pipeline.automatic_epochs(self.config, 80), 20)

    def test_training_plan_uses_lokr_and_resumable_state(self):
        self.add_images(30)
        pipeline.write_dataset_config(self.config)
        commands = dict(pipeline.training_commands(self.config))
        train = commands["train"]
        self.assertEqual(train[train.index("--network_type") + 1], "lokr")
        self.assertEqual(train[train.index("--lokr_factor") + 1], "8")
        self.assertEqual(train[train.index("--max_train_epochs") + 1], "40")
        self.assertIn("--save_state", train)
        self.assertIn("--save_state_on_train_end", train)
        self.assertNotIn("--auto_recaption", train)
        self.assertIn("--ema_decay", train)

    def test_pause_requires_an_active_run_lock(self):
        with self.assertRaisesRegex(pipeline.PipelineError, "no active"):
            pipeline.request_pause(self.config)

    def test_active_run_can_be_paused(self):
        ready = multiprocessing.Event()
        release = multiprocessing.Event()

        def hold_lock():
            with pipeline.training_lock(self.config) as lock:
                pipeline.write_lock_state(lock, "active")
                ready.set()
                release.wait(5)

        process = multiprocessing.Process(target=hold_lock)
        process.start()
        self.assertTrue(ready.wait(5))
        try:
            pause = pipeline.request_pause(self.config)
            self.assertTrue(pause.is_file())
        finally:
            release.set()
            process.join(5)
        self.assertEqual(process.exitcode, 0)

    def test_run_command_recognizes_a_clean_trainer_pause(self):
        paused = pipeline.run_command(
            [
                sys.executable,
                "-c",
                "print('[pause] state saved - exiting (exit 0).')",
            ],
            cwd=self.workspace,
            log_path=self.workspace / "logs" / "pause-test.log",
        )
        self.assertTrue(paused)

    @mock.patch.object(pipeline, "production_service_state", return_value="active")
    @mock.patch.object(
        pipeline,
        "gpu_report",
        return_value={"name": "A100", "total_gib": 80.0, "free_gib": 70.0},
    )
    def test_accelerator_gate_blocks_active_production(self, _gpu, _service):
        report = pipeline.accelerator_report(
            self.config,
            enforce_availability=True,
        )
        self.assertTrue(any("krea2pipe.service is active" in item for item in report["errors"]))

    def test_model_verification_persists_pinned_hashes(self):
        for path in self.config.models.values():
            path.parent.mkdir(parents=True, exist_ok=True)
            write_safetensors(path, {})
        specs = {
            key: {
                "filename": path.name,
                "size": path.stat().st_size,
                "sha256": pipeline.sha256(path),
            }
            for key, path in self.config.models.items()
        }
        with mock.patch.dict(pipeline.MODEL_SPECS, specs, clear=True):
            self.assertEqual(pipeline.verify_models(self.config), [])
            manifest = json.loads(
                (self.config.generated / "model-verification.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                manifest["models"]["raw_dit"]["sha256"],
                specs["raw_dit"]["sha256"],
            )

    def test_caption_model_check_requires_only_text_encoder(self):
        path = self.config.models["text_encoder"]
        path.parent.mkdir(parents=True, exist_ok=True)
        write_safetensors(path, {})
        spec = {
            "text_encoder": {
                "filename": path.name,
                "size": path.stat().st_size,
                "sha256": pipeline.sha256(path),
            }
        }
        with mock.patch.dict(pipeline.MODEL_SPECS, spec, clear=True):
            self.assertEqual(
                pipeline.verify_models(self.config, ("text_encoder",)),
                [],
            )

    def test_latest_state_ignores_incomplete_newer_directory(self):
        older = self.config.output / "alice-000003-state"
        newer = self.config.output / "alice-000004-state"
        for path, epoch, complete in ((older, 3, True), (newer, 4, False)):
            path.mkdir()
            (path / "training_state.json").write_text(
                json.dumps({"epoch": epoch, "global_step": 20}),
                encoding="utf-8",
            )
            write_safetensors(path / "lora.safetensors", {})
            if complete:
                for filename in ("optimizer.pt", "rng.pt", "ema.pt"):
                    (path / filename).write_bytes(b"state")
        self.assertEqual(pipeline.latest_state(self.config), older)

    def test_changed_caption_invalidates_only_text_cache(self):
        self.add_images()
        for model in ("vae", "text_encoder"):
            self.config.models[model].parent.mkdir(parents=True, exist_ok=True)
            self.config.models[model].write_bytes(b"model")
        latent = self.config.cache / "000_1024x1024_krea2.safetensors"
        text = self.config.cache / "000_krea2_te.safetensors"
        latent.write_bytes(b"latent")
        text.write_bytes(b"text")
        current = pipeline.cache_inputs(self.config)
        pipeline.atomic_json(
            self.config.generated / "cache-inputs.json",
            current,
        )
        (self.config.images / "000.txt").write_text(
            f"{self.config.trigger}, changed description",
            encoding="utf-8",
        )
        changed = pipeline.cache_inputs(self.config)
        removed = pipeline.invalidate_stale_caches(
            self.config,
            changed,
            dry_run=False,
        )
        self.assertEqual(removed, [text])
        self.assertTrue(latent.exists())
        self.assertFalse(text.exists())

    def test_verify_lokr_checks_comfy_names_alpha_and_base_shapes(self):
        adapter = self.root / "adapter.safetensors"
        base = self.root / "base.safetensors"
        float_matrix = struct.pack("<4f", 1.0, 0.0, 0.0, 1.0)
        alpha = struct.pack("<f", 1.0)
        write_safetensors(
            adapter,
            {
                "diffusion_model.layer.lokr_w1": ("F32", [2, 2], float_matrix),
                "diffusion_model.layer.lokr_w2": ("F32", [2, 2], float_matrix),
                "diffusion_model.layer.alpha": ("F32", [], alpha),
            },
            {
                "ss_architecture": "krea2",
                "ss_network_module": "fizgig.krea2 (lokr, all-Linear)",
                "ss_lokr_factor": "2",
            },
        )
        write_safetensors(
            base,
            {
                "layer": (
                    "F32",
                    [4, 4],
                    bytes(4 * 4 * 4),
                )
            },
        )
        report = pipeline.verify_lokr(adapter, base, expected_modules=1)
        self.assertEqual(report["modules"], 1)
        self.assertEqual(report["base_shape_matches"], 1)
        self.assertEqual(report["architecture"], "krea2")
        self.assertGreater(report["finite_weight_bytes"], 0)

        with self.assertRaisesRegex(pipeline.PipelineError, "expected 8"):
            pipeline.verify_lokr(
                adapter,
                base,
                expected_modules=1,
                expected_factor=8,
            )

    def test_verify_lokr_rejects_non_unit_alpha(self):
        adapter = self.root / "adapter.safetensors"
        float_matrix = struct.pack("<4f", 1.0, 0.0, 0.0, 1.0)
        write_safetensors(
            adapter,
            {
                "diffusion_model.layer.lokr_w1": ("F32", [2, 2], float_matrix),
                "diffusion_model.layer.lokr_w2": ("F32", [2, 2], float_matrix),
                "diffusion_model.layer.alpha": (
                    "F32",
                    [],
                    struct.pack("<f", 2.0),
                ),
            },
        )
        with self.assertRaisesRegex(pipeline.PipelineError, "alpha 2"):
            pipeline.verify_lokr(adapter, None, expected_modules=1)

    def test_verify_lokr_rejects_nonfinite_weights(self):
        adapter = self.root / "adapter.safetensors"
        write_safetensors(
            adapter,
            {
                "diffusion_model.layer.lokr_w1": (
                    "F32",
                    [1, 1],
                    struct.pack("<f", float("nan")),
                ),
                "diffusion_model.layer.lokr_w2": (
                    "F32",
                    [1, 1],
                    struct.pack("<f", 0.0),
                ),
                "diffusion_model.layer.alpha": (
                    "F32",
                    [],
                    struct.pack("<f", 1.0),
                ),
            },
            {
                "ss_architecture": "krea2",
                "ss_network_module": "fizgig.krea2 (lokr)",
                "ss_lokr_factor": "8",
            },
        )
        with self.assertRaisesRegex(pipeline.PipelineError, "NaN or infinity"):
            pipeline.verify_lokr(adapter, None, expected_modules=1)

    def test_verify_lokr_requires_all_264_fizgig_modules(self):
        adapter = self.root / "complete-adapter.safetensors"
        one = struct.pack("<f", 1.0)
        tensors = {}
        for index in range(264):
            prefix = f"diffusion_model.layer_{index}"
            tensors[f"{prefix}.lokr_w1"] = ("F32", [1, 1], one)
            tensors[f"{prefix}.lokr_w2"] = ("F32", [1, 1], one)
            tensors[f"{prefix}.alpha"] = ("F32", [], one)
        write_safetensors(
            adapter,
            tensors,
            {
                "ss_architecture": "krea2",
                "ss_network_module": "fizgig.krea2 (lokr, all-Linear)",
                "ss_lokr_factor": "8",
            },
        )
        self.assertEqual(pipeline.verify_lokr(adapter, None)["modules"], 264)


if __name__ == "__main__":
    unittest.main()
