from __future__ import annotations

import importlib.util
import json
import multiprocessing
import os
import struct
import sys
import tempfile
import types
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock


MODULE_PATH = Path(__file__).parents[1] / "pipeline.py"
SPEC = importlib.util.spec_from_file_location("character_training_pipeline", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
pipeline = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = pipeline
SPEC.loader.exec_module(pipeline)
sys.modules["pipeline"] = pipeline

FETCH_MODULE_PATH = Path(__file__).parents[1] / "fetch_models.py"
FETCH_SPEC = importlib.util.spec_from_file_location(
    "character_training_fetch_models",
    FETCH_MODULE_PATH,
)
assert FETCH_SPEC is not None and FETCH_SPEC.loader is not None
fetch_models = importlib.util.module_from_spec(FETCH_SPEC)
FETCH_SPEC.loader.exec_module(fetch_models)


def model_spec(path: Path) -> dict:
    """A pinned model spec that the file at ``path`` matches."""
    return {
        "filename": path.name,
        "repository": "example/models",
        "remote_path": path.name,
        "revision": "a" * 40,
        "size": path.stat().st_size,
        "sha256": pipeline.sha256(path),
    }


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
            backend="fizgig",
        )
        self.config = pipeline.load_config(self.config_path)

    def tearDown(self):
        self.temp.cleanup()

    def add_images(self, count=12, *, manual=True):
        if manual:
            self.config = replace(
                self.config,
                preparation={"enabled": False},
            )
        for index in range(count):
            image = self.config.images / f"{index:03d}.png"
            image.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes([index]) * 32)
            image.with_suffix(".txt").write_text(
                f"{self.config.trigger}, adult woman, portrait {index}",
                encoding="utf-8",
            )

    def make_onetrainer_config(self):
        workspace = self.root / "onetrainer-alice"
        path = pipeline.initialize(
            "alice-ot",
            "ohwx_alice",
            workspace,
            False,
            backend="onetrainer",
        )
        return pipeline.load_config(path)

    def test_init_creates_an_isolated_project(self):
        self.assertTrue(self.config.source_images.is_dir())
        self.assertTrue(self.config.images.is_dir())
        self.assertTrue(self.config.cache.is_dir())
        self.assertEqual(self.config.name, "alice")
        self.assertEqual(self.config.trigger, "ohwx_alice")
        self.assertEqual(
            self.config.tool_revision, self.config.profile["toolkit"]["revision"]
        )
        self.assertIn(
            "photorealistic full-body",
            self.config.prompts_file.read_text(encoding="utf-8"),
        )

    def test_init_defaults_to_the_profiles_first_trainer(self):
        args = pipeline.parser().parse_args(
            [
                "init",
                "--name",
                "alice",
                "--trigger",
                "ohwx_alice",
                "--workspace",
                str(self.root / "cli"),
            ]
        )
        self.assertIsNone(args.backend)
        self.assertIsNone(args.family)
        path = pipeline.initialize(
            "alice", "ohwx_alice", self.root / "cli", False, backend=args.backend
        )
        config = pipeline.load_config(path)
        self.assertEqual(config.backend, config.profile["trainer_order"][0])
        self.assertEqual(config.backend, "onetrainer")

    def test_onetrainer_config_matches_the_profile_recipe(self):
        config = self.make_onetrainer_config()
        recipe = config.profile["trainers"]["onetrainer"]["settings"]["config"]
        generated = pipeline.write_onetrainer_configs(config)
        concepts = json.loads(
            config.onetrainer_concepts_path.read_text(encoding="utf-8")
        )
        self.assertEqual(config.backend, "onetrainer")
        for key in ("model_type", "peft_type", "lokr_dim", "lokr_decompose_factor"):
            self.assertEqual(generated[key], recipe[key])
        self.assertEqual(generated["peft_type"], "LOKR")
        self.assertEqual(generated["optimizer"], recipe["optimizer"])
        self.assertFalse(generated["continue_last_backup"])
        self.assertTrue(generated["rolling_backup"])
        self.assertEqual(generated["rolling_backup_count"], 8)
        self.assertEqual(generated["samples"], [])
        self.assertEqual(generated["base_model_name"], str(config.onetrainer_base_model))
        self.assertEqual(generated["save_filename_prefix"], "alice-ot-")
        self.assertEqual(concepts[0]["text"]["prompt_source"], "sample")
        self.assertEqual(concepts[0]["path"], str(config.images))
        self.assertNotIn("$", json.dumps([generated, concepts]))

    def test_validation_rejects_low_training_disk_space(self):
        config = replace(
            self.config,
            training={**self.config.training, "minimum_free_disk_gib": 40},
        )
        usage = types.SimpleNamespace(
            total=100 * 1024**3,
            used=80 * 1024**3,
            free=20 * 1024**3,
        )
        with mock.patch.object(pipeline.shutil, "disk_usage", return_value=usage):
            report = pipeline.validate(
                config,
                require_tool=False,
                require_models=False,
                require_captions=False,
                require_free_gpu=False,
            )
        self.assertFalse(report["ok"])
        self.assertIn("configured minimum is 40.0 GiB", "\n".join(report["errors"]))

    def test_existing_source_caption_is_reused_without_qwen(self):
        source = self.config.source_images / "portrait.jpg"
        source.write_bytes(b"source")
        source.with_suffix(".txt").write_text(
            "close-up portrait, blonde hair, window light\n",
            encoding="utf-8",
        )
        output = self.config.images / (
            "prep-portrait-0123456789abcdef-0123456789ab.jpg"
        )
        output.write_bytes(b"prepared")
        pipeline.atomic_json(
            self.config.generated / "preparation-report.json",
            {
                "status": "complete",
                "selected": [
                    {
                        "source": str(source),
                        "output": str(output),
                    }
                ],
            },
        )

        imported = pipeline.import_source_captions(
            self.config,
            dry_run=False,
        )

        self.assertEqual(imported, 1)
        self.assertEqual(
            output.with_suffix(".txt").read_text(encoding="utf-8"),
            "ohwx_alice, close-up portrait, blonde hair, window light\n",
        )

    def test_existing_prepared_caption_is_never_overwritten(self):
        source = self.config.source_images / "portrait.jpg"
        source.write_bytes(b"source")
        source.with_suffix(".txt").write_text("new source caption\n")
        output = self.config.images / (
            "prep-portrait-0123456789abcdef-0123456789ab.jpg"
        )
        output.write_bytes(b"prepared")
        output.with_suffix(".txt").write_text(
            "ohwx_alice, reviewed manual caption\n",
            encoding="utf-8",
        )
        pipeline.atomic_json(
            self.config.generated / "preparation-report.json",
            {
                "status": "complete",
                "selected": [
                    {
                        "source": str(source),
                        "output": str(output),
                    }
                ],
            },
        )

        imported = pipeline.import_source_captions(
            self.config,
            dry_run=False,
        )

        self.assertEqual(imported, 0)
        self.assertEqual(
            output.with_suffix(".txt").read_text(encoding="utf-8"),
            "ohwx_alice, reviewed manual caption\n",
        )

    def test_onetrainer_command_explicitly_selects_validated_backup(self):
        config = self.make_onetrainer_config()
        pipeline.write_onetrainer_configs(config)
        backup = config.onetrainer_workspace / "backup" / "valid"
        command = pipeline.onetrainer_training_command(config, resume=backup)
        self.assertEqual(command[0], str(config.onetrainer_python))
        self.assertIn(str(config.onetrainer_preset_path), command)
        self.assertIn("continue_last_backup=false", command)
        self.assertIn(f"lora_model_name={backup.resolve()}", command)

    def test_onetrainer_setup_pins_fork_dependencies_and_metadata_identity(self):
        config = self.make_onetrainer_config()
        trainer = config.profile["trainers"]["onetrainer"]
        with mock.patch.object(pipeline, "run_command") as run:
            pipeline.bootstrap(config, dry_run=True)
        commands = [call.args[0] for call in run.call_args_list]
        rendered = "\n".join(" ".join(command) for command in commands)
        self.assertIn(trainer["checkout"]["repository"], rendered)
        self.assertIn(trainer["checkout"]["revision"], rendered)
        for dependency in trainer["settings"]["dependencies"]:
            self.assertIn(dependency["repository"], rendered)
            self.assertIn(dependency["revision"], rendered)
        self.assertIn(f"checkout -B {trainer['checkout']['branch']}", rendered)
        self.assertIn("config core.abbrev 8", rendered)
        self.assertIn("bash ./install.sh", rendered)

    def test_onetrainer_backup_selection_skips_newer_partial_backup(self):
        config = self.make_onetrainer_config()
        generated = pipeline.write_onetrainer_configs(config)

        valid = config.onetrainer_workspace / "backup" / "older-valid"
        (valid / "lora").mkdir(parents=True)
        (valid / "optimizer").mkdir()
        (valid / "onetrainer_config").mkdir()
        pipeline.atomic_json(
            valid / "meta.json",
            {
                "train_progress": {
                    "epoch": 2,
                    "epoch_step": 0,
                    "epoch_sample": 0,
                    "global_step": 60,
                }
            },
        )
        write_safetensors(
            valid / "lora" / "lora.safetensors",
            {"adapter.weight": ("BF16", [1], struct.pack("<H", 0))},
        )
        (valid / "optimizer" / "optimizer.pt").write_bytes(b"optimizer")
        pipeline.atomic_json(valid / "onetrainer_config" / "args.json", generated)
        (valid / "onetrainer_config" / "concepts.json").write_text(
            config.onetrainer_concepts_path.read_text(encoding="utf-8"),
            encoding="utf-8",
        )

        partial = config.onetrainer_workspace / "backup" / "newer-partial"
        partial.mkdir(parents=True)
        pipeline.atomic_json(
            partial / "meta.json",
            {
                "train_progress": {
                    "epoch": 3,
                    "epoch_step": 0,
                    "epoch_sample": 0,
                    "global_step": 90,
                }
            },
        )
        pipeline.atomic_json(
            config.onetrainer_workspace / "pipeline-contract.json",
            pipeline.onetrainer_contract(config, generated),
        )
        with mock.patch.object(
            pipeline.subprocess,
            "check_output",
            return_value="",
        ) as load_optimizer:
            selected = pipeline.latest_onetrainer_backup(config)
        self.assertEqual(selected, valid)
        load_optimizer.assert_called_once()

    def test_multiline_captions_require_trigger_on_every_line(self):
        self.config = replace(self.config, minimum_images=1)
        self.add_images(1)
        sidecar = next(self.config.images.glob("*.txt"))
        sidecar.write_text(
            f"{self.config.trigger}, portrait\nside profile",
            encoding="utf-8",
        )
        report = pipeline.dataset_report(self.config, require_captions=True)
        self.assertEqual(report["trigger_missing"], ["000.png"])

    def test_preparation_command_uses_cpu_helper_and_configured_thresholds(self):
        raw = self.config.source_images / "one.jpg"
        raw.write_bytes(b"source")
        fingerprint, found = pipeline.preparation_fingerprint(
            self.config,
            self.config.source_images,
        )
        command = pipeline.preparation_command(
            self.config,
            self.config.source_images,
            fingerprint,
        )
        self.assertEqual(found, [raw])
        self.assertEqual(command[0], str(self.config.tool_python))
        self.assertEqual(Path(command[1]).name, "prepare_dataset.py")
        self.assertEqual(
            command[command.index("--minimum-identity-similarity") + 1],
            "0.3",
        )
        self.assertIn("--source-manifest", command)
        self.assertIn("--recursive", command)

    def test_prepare_rejects_a_nonpersistent_source_override(self):
        alternate = self.root / "alternate-raw"
        alternate.mkdir()
        with self.assertRaisesRegex(pipeline.PipelineError, "must match"):
            pipeline.prepare_dataset(
                self.config,
                source=alternate,
                force=False,
                dry_run=True,
            )

    def test_current_preparation_is_a_noop(self):
        self.config = replace(self.config, minimum_images=1)
        raw = self.config.source_images / "one.jpg"
        raw.write_bytes(b"source")
        output = (
            self.config.images
            / "prep-half-body-0000000000000000-000000000000.jpg"
        )
        output.write_bytes(b"prepared")
        contact_sheet = self.config.generated / "preparation-contact-sheet.jpg"
        contact_sheet.write_bytes(b"contact")
        fingerprint, _ = pipeline.preparation_fingerprint(
            self.config,
            self.config.source_images,
        )
        pipeline.atomic_json(
            self.config.generated / "preparation-report.json",
            {
                "status": "complete",
                "request_fingerprint": fingerprint,
                "contact_sheet": str(contact_sheet),
                "contact_sheet_alias": str(contact_sheet),
                "contact_sheet_sha256": pipeline.sha256(contact_sheet),
                "selected": [
                    {
                        "output": str(output),
                        "output_sha256": pipeline.sha256(output),
                    }
                ],
            },
        )
        self.config.tool_python.parent.mkdir(parents=True)
        self.config.tool_python.write_bytes(b"python")
        face_identity = pipeline.face_model_identity()
        with (
            mock.patch.object(pipeline, "run_command") as run,
            mock.patch.object(
                pipeline,
                "git_output",
                return_value=self.config.tool_revision,
            ),
            mock.patch.object(
                pipeline,
                "ensure_face_model_identity",
                return_value=face_identity,
            ) as validate_face_model,
        ):
            report = pipeline.prepare_dataset(
                self.config,
                source=None,
                force=False,
                dry_run=False,
            )
        run.assert_not_called()
        validate_face_model.assert_called_once_with(
            self.config,
            dry_run=False,
        )
        self.assertEqual(report["status"], "complete")
        raw.write_bytes(b"changed source")
        with self.assertRaisesRegex(pipeline.PipelineError, "current raw sources"):
            pipeline.write_dataset_config(self.config)

    def test_preparation_fingerprint_binds_implementation_and_face_model(self):
        raw = self.config.source_images / "one.jpg"
        raw.write_bytes(b"source")
        with (
            mock.patch.object(
                pipeline,
                "preparation_implementation_identity",
                return_value={"preparer_sha256": "a", "fizgig_revision": "one"},
            ),
            mock.patch.object(
                pipeline,
                "face_model_identity",
                return_value={"name": "buffalo_l", "files": [{"sha256": "one"}]},
            ),
        ):
            baseline, _ = pipeline.preparation_fingerprint(
                self.config,
                self.config.source_images,
            )
        with (
            mock.patch.object(
                pipeline,
                "preparation_implementation_identity",
                return_value={"preparer_sha256": "b", "fizgig_revision": "one"},
            ),
            mock.patch.object(
                pipeline,
                "face_model_identity",
                return_value={"name": "buffalo_l", "files": [{"sha256": "one"}]},
            ),
        ):
            implementation_changed, _ = pipeline.preparation_fingerprint(
                self.config,
                self.config.source_images,
            )
        with (
            mock.patch.object(
                pipeline,
                "preparation_implementation_identity",
                return_value={"preparer_sha256": "a", "fizgig_revision": "one"},
            ),
            mock.patch.object(
                pipeline,
                "face_model_identity",
                return_value={"name": "buffalo_l", "files": [{"sha256": "two"}]},
            ),
        ):
            face_model_changed, _ = pipeline.preparation_fingerprint(
                self.config,
                self.config.source_images,
            )
        self.assertNotEqual(baseline, implementation_changed)
        self.assertNotEqual(baseline, face_model_changed)

    def test_existing_face_model_is_loaded_before_its_identity_is_accepted(self):
        identity = {
            "name": "buffalo_l",
            "files": [{"path": "det_10g.onnx", "sha256": "one"}],
        }
        with (
            mock.patch.object(
                pipeline,
                "face_model_identity",
                side_effect=[identity, identity],
            ),
            mock.patch.object(
                pipeline.subprocess,
                "check_output",
                return_value=(
                    pipeline.FACE_MODEL_IDENTITY_PREFIX
                    + json.dumps(identity)
                ),
            ) as helper,
        ):
            actual = pipeline.ensure_face_model_identity(
                self.config,
                dry_run=False,
            )
        self.assertEqual(actual, identity)
        helper.assert_called_once()

    def test_cpu_only_preparation_does_not_run_gpu_preflight(self):
        summary = {"selected": 12}
        with (
            mock.patch.object(
                pipeline,
                "prepare_dataset",
                return_value={"summary": summary},
            ) as prepare,
            mock.patch.object(pipeline, "validate") as validate,
        ):
            pipeline.run_preparation(
                self.config,
                source=None,
                cpu_only=True,
                overwrite_captions=False,
                force=False,
                allow_busy_gpu=False,
                dry_run=False,
            )
        prepare.assert_called_once()
        validate.assert_not_called()

    def test_automated_preparation_rejects_unowned_output_images(self):
        (self.config.source_images / "one.jpg").write_bytes(b"source")
        foreign = (
            self.config.images
            / "prep-half-body-1111111111111111-222222222222.jpg"
        )
        foreign.write_bytes(b"not produced by this pipeline")
        with self.assertRaisesRegex(pipeline.PipelineError, "cannot be mixed"):
            pipeline.prepare_dataset(
                self.config,
                source=None,
                force=False,
                dry_run=True,
            )

    def test_enabled_preparation_never_falls_back_when_raw_is_empty(self):
        (self.config.images / "stale.jpg").write_bytes(b"stale")
        with self.assertRaisesRegex(pipeline.PipelineError, "has no raw images"):
            pipeline.automatic_preparation_required(self.config)

    def test_dataset_config_rejects_files_outside_active_manifest(self):
        selected = (
            self.config.images
            / "prep-half-body-1111111111111111-222222222222.jpg"
        )
        superseded = self.config.images / "foreign.avif"
        selected.write_bytes(b"selected")
        superseded.write_bytes(b"superseded")
        pipeline.atomic_json(
            self.config.generated / "preparation-report.json",
            {
                "status": "complete",
                "selected": [{"output": str(selected)}],
            },
        )
        with self.assertRaisesRegex(pipeline.PipelineError, "does not exactly match"):
            pipeline.write_dataset_config(self.config)

    def test_enabled_preparation_without_manifest_never_uses_physical_images(self):
        self.add_images(manual=False)
        self.assertEqual(pipeline.images(self.config), [])
        with self.assertRaisesRegex(pipeline.PipelineError, "no complete manifest"):
            pipeline.write_dataset_config(self.config)

    def test_caption_overwrite_requires_success_receipts(self):
        self.config = replace(
            self.config,
            preparation={"enabled": False},
        )
        self.add_images(1)
        sidecar = self.config.images / "000.txt"
        reviewed = sidecar.read_text(encoding="utf-8")

        def failed_caption(*_args, **kwargs):
            sidecar.write_text("partial replacement", encoding="utf-8")
            kwargs["line_callback"]("FAIL: 000.png (out of memory)")
            return False

        with mock.patch.object(
            pipeline,
            "run_command",
            side_effect=failed_caption,
        ):
            with self.assertRaisesRegex(pipeline.PipelineError, "confirmed 0/1"):
                pipeline.caption_images(
                    self.config,
                    overwrite=True,
                    dry_run=False,
                )
        self.assertEqual(sidecar.read_text(encoding="utf-8"), reviewed)

        def interrupted_caption(*_args, **_kwargs):
            sidecar.write_text("interrupted replacement", encoding="utf-8")
            raise KeyboardInterrupt

        with mock.patch.object(
            pipeline,
            "run_command",
            side_effect=interrupted_caption,
        ):
            with self.assertRaises(KeyboardInterrupt):
                pipeline.caption_images(
                    self.config,
                    overwrite=True,
                    dry_run=False,
                )
        self.assertEqual(sidecar.read_text(encoding="utf-8"), reviewed)

    def test_manual_dataset_rejects_mixed_case_and_unavailable_jxl_suffixes(self):
        self.config = replace(
            self.config,
            preparation={"enabled": False},
        )
        for name in ("portrait.Jpg", "portrait.jxl"):
            (self.config.images / name).write_bytes(b"image")
            (self.config.images / Path(name).with_suffix(".txt")).write_text(
                f"{self.config.trigger}, portrait",
                encoding="utf-8",
            )
        report = pipeline.dataset_report(self.config, require_captions=True)
        self.assertTrue(
            any("pinned Fizgig loader will ignore" in error for error in report["errors"])
        )
        with self.assertRaisesRegex(pipeline.PipelineError, "not supported exactly"):
            pipeline.write_dataset_config(self.config)

    def test_disabled_preparation_does_not_constrain_manual_dataset_limits(self):
        text = self.config_path.read_text(encoding="utf-8")
        text = text.replace(
            "[preparation]\nenabled = true",
            "[preparation]\nenabled = false",
        ).replace("maximum_images = 80", "maximum_images = 20")
        self.config_path.write_text(text, encoding="utf-8")
        config = pipeline.load_config(self.config_path)
        self.assertFalse(config.preparation["enabled"])
        self.assertEqual(config.maximum_images, 20)

    def test_config_without_preparation_section_stays_manual(self):
        text = self.config_path.read_text(encoding="utf-8")
        start = text.index("[preparation]\n")
        end = text.index("[dataset]\n", start)
        text = text[:start] + text[end:]
        text = text.replace("maximum_images = 80", "maximum_images = 20")
        self.config_path.write_text(text, encoding="utf-8")
        config = pipeline.load_config(self.config_path)
        self.assertFalse(config.preparation["enabled"])
        self.assertFalse(pipeline.automatic_preparation_required(config))

    def test_dry_run_auto_prepares_raw_sources_without_mutating_images(self):
        raw = self.config.source_images / "one.jpg"
        raw.write_bytes(b"source")
        before = list(self.config.images.iterdir())
        with mock.patch.object(pipeline, "prepare_dataset") as prepare:
            pipeline.run_training(
                self.config,
                resume_latest=False,
                allow_busy_gpu=False,
                dry_run=True,
            )
        prepare.assert_called_once_with(
            self.config,
            source=None,
            force=False,
            dry_run=True,
        )
        self.assertEqual(list(self.config.images.iterdir()), before)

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

    def test_run_command_reaps_process_when_callback_fails(self):
        child_pid = None

        def fail(line):
            nonlocal child_pid
            child_pid = int(line)
            raise RuntimeError("contract write failed")

        with self.assertRaisesRegex(RuntimeError, "contract write failed"):
            pipeline.run_command(
                [
                    sys.executable,
                    "-c",
                    (
                        "import os,time; "
                        "print(os.getpid(), flush=True); "
                        "time.sleep(60)"
                    ),
                ],
                cwd=self.workspace,
                log_path=self.workspace / "logs" / "callback-failure.log",
                line_callback=fail,
            )
        self.assertIsNotNone(child_pid)
        with self.assertRaises(ProcessLookupError):
            os.kill(child_pid, 0)

    def test_run_command_forwards_sigint_for_trainer_backup(self):
        class InterruptingOutput:
            def __iter__(self):
                raise KeyboardInterrupt
                yield

            def close(self):
                return None

        process = mock.Mock()
        process.stdout = InterruptingOutput()
        process.poll.return_value = None
        process.wait.return_value = 0
        with (
            mock.patch.object(pipeline.subprocess, "Popen", return_value=process),
            self.assertRaises(KeyboardInterrupt),
        ):
            pipeline.run_command(
                ["trainer"],
                cwd=self.workspace,
                log_path=self.workspace / "logs" / "interrupt.log",
            )
        process.send_signal.assert_called_once_with(pipeline.signal.SIGINT)
        process.terminate.assert_not_called()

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
        self.assertTrue(any("imago.service is active" in item for item in report["errors"]))

    def test_model_verification_persists_pinned_hashes(self):
        for path in self.config.models.values():
            path.parent.mkdir(parents=True, exist_ok=True)
            write_safetensors(path, {})
        specs = {
            key: model_spec(path) for key, path in self.config.models.items()
        }
        with mock.patch.dict(self.config.model_specs, specs, clear=True):
            self.assertEqual(pipeline.verify_models(self.config), [])
            manifest = json.loads(
                (self.config.generated / "model-verification.json").read_text(
                    encoding="utf-8"
                )
            )
            dit = self.config.fizgig_model("dit")
            self.assertEqual(
                manifest["models"][dit]["sha256"],
                specs[dit]["sha256"],
            )

    def test_model_verification_rehashes_same_size_restored_mtime_payload(self):
        key = self.config.fizgig_model("dit")
        path = self.config.models[key]
        path.parent.mkdir(parents=True, exist_ok=True)
        write_safetensors(path, {"payload": ("F32", [1], struct.pack("<f", 1.0))})
        stat = path.stat()
        spec = {key: model_spec(path)}
        with mock.patch.dict(self.config.model_specs, spec, clear=True):
            self.assertEqual(pipeline.verify_models(self.config, (key,)), [])
            payload = bytearray(path.read_bytes())
            payload[-1] ^= 1
            path.write_bytes(payload)
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            errors = pipeline.verify_models(self.config, (key,))
        self.assertTrue(any("SHA-256 mismatch" in error for error in errors))

    def test_model_fetch_rechecks_existing_file_with_restored_mtime(self):
        models = self.root / "fetch-models"
        models.mkdir()
        destination = models / "model.safetensors"
        destination.write_bytes(b"good")
        stat = destination.stat()
        spec = {"dit": model_spec(destination)}
        destination.write_bytes(b"evil")
        os.utime(destination, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        downloader = mock.Mock(side_effect=RuntimeError("redownload required"))
        fake_hub = types.SimpleNamespace(hf_hub_download=downloader)
        with (
            mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}),
            self.assertRaisesRegex(RuntimeError, "redownload required"),
        ):
            fetch_models.fetch(
                models,
                self.root / "model-verification.json",
                spec,
                dry_run=False,
            )
        downloader.assert_called_once()

    def test_caption_model_check_requires_only_the_caption_model(self):
        key = self.config.caption_model
        path = self.config.models[key]
        path.parent.mkdir(parents=True, exist_ok=True)
        write_safetensors(path, {})
        spec = {key: model_spec(path)}
        with mock.patch.dict(self.config.model_specs, spec, clear=True):
            self.assertEqual(
                pipeline.verify_models(self.config, (key,)),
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
                pipeline.atomic_json(
                    path / pipeline.RESUME_CONTRACT_FILENAME,
                    pipeline.seal_contract({"schema": 1, "project": "alice"}),
                )
        self.assertEqual(pipeline.latest_state(self.config), older)

    def test_latest_state_rejects_a_different_training_contract(self):
        state = self.config.output / "alice-000003-state"
        state.mkdir()
        (state / "training_state.json").write_text(
            json.dumps({"epoch": 3, "global_step": 20}),
            encoding="utf-8",
        )
        write_safetensors(state / "lora.safetensors", {})
        for filename in ("optimizer.pt", "rng.pt", "ema.pt"):
            (state / filename).write_bytes(b"state")
        pipeline.atomic_json(
            state / pipeline.RESUME_CONTRACT_FILENAME,
            pipeline.seal_contract({"schema": 1, "dataset": "old"}),
        )
        expected = pipeline.seal_contract({"schema": 1, "dataset": "new"})
        with self.assertRaisesRegex(
            pipeline.PipelineError,
            "different training, dataset, model, or tool contract",
        ):
            pipeline.latest_state(self.config, expected_contract=expected)

    def test_saved_state_log_binds_the_current_training_contract(self):
        self.add_images()
        pipeline.write_dataset_config(self.config)
        state = self.config.output / "alice-000003-state"
        state.mkdir()
        (state / "training_state.json").write_text(
            json.dumps({"epoch": 3, "global_step": 20}),
            encoding="utf-8",
        )
        bound = pipeline.bind_reported_state_contract(
            self.config,
            f"[state] saved -> {state}",
        )
        stored = json.loads(
            (state / pipeline.RESUME_CONTRACT_FILENAME).read_text(encoding="utf-8")
        )
        self.assertEqual(
            stored,
            pipeline.training_contract(
                self.config,
                pipeline.cache_inputs(self.config),
            ),
        )
        self.assertEqual(bound, state.resolve())

    def test_service_run_starts_when_no_resume_state_exists(self):
        with (
            mock.patch.object(pipeline, "completed_training_report", return_value=None),
            mock.patch.object(pipeline, "latest_state", return_value=None),
            mock.patch.object(pipeline, "run_training") as run,
        ):
            pipeline.run_service(
                self.config,
                allow_busy_gpu=False,
                dry_run=False,
            )
        run.assert_called_once_with(
            self.config,
            resume_latest=False,
            allow_busy_gpu=False,
            dry_run=False,
        )

    def test_service_run_resumes_latest_complete_state(self):
        state = self.config.output / "alice-000003-state"
        with (
            mock.patch.object(pipeline, "completed_training_report", return_value=None),
            mock.patch.object(pipeline, "latest_state", return_value=state),
            mock.patch.object(pipeline, "run_training") as run,
        ):
            pipeline.run_service(
                self.config,
                allow_busy_gpu=False,
                dry_run=False,
            )
        run.assert_called_once_with(
            self.config,
            resume_latest=True,
            allow_busy_gpu=False,
            dry_run=False,
        )

    def test_service_run_does_not_repeat_completed_training(self):
        report = {
            "adapter": str(self.config.final_lokr),
            "sha256": "a" * 64,
        }
        with (
            mock.patch.object(
                pipeline,
                "completed_training_report",
                return_value=report,
            ),
            mock.patch.object(pipeline, "latest_state") as latest,
            mock.patch.object(pipeline, "run_training") as run,
        ):
            pipeline.run_service(
                self.config,
                allow_busy_gpu=False,
                dry_run=False,
            )
        latest.assert_not_called()
        run.assert_not_called()

    def test_completed_training_report_checks_config_and_adapter(self):
        self.config.final_lokr.write_bytes(b"verified adapter")
        artifact = {
            "adapter": str(self.config.final_lokr),
            "sha256": pipeline.sha256(self.config.final_lokr),
            "size_bytes": self.config.final_lokr.stat().st_size,
            "training_config_sha256": pipeline.sha256(self.config.path),
        }
        pipeline.atomic_json(
            self.config.generated / "artifact-report.json",
            artifact,
        )
        pipeline.atomic_json(
            self.config.journal,
            {"stages": {"verify": {"status": "done"}}},
        )
        self.assertEqual(
            pipeline.completed_training_report(self.config),
            artifact,
        )
        self.config.final_lokr.write_bytes(b"corrupt")
        with self.assertRaisesRegex(pipeline.PipelineError, "size changed"):
            pipeline.completed_training_report(self.config)
        self.config.final_lokr.write_bytes(b"modified adapter")
        with self.assertRaisesRegex(pipeline.PipelineError, "checksum changed"):
            pipeline.completed_training_report(self.config)

    def test_training_contract_changes_with_caption_and_config(self):
        self.add_images()
        pipeline.write_dataset_config(self.config)
        first = pipeline.training_contract(
            self.config,
            pipeline.cache_inputs(self.config),
        )
        (self.config.images / "000.txt").write_text(
            f"{self.config.trigger}, changed description",
            encoding="utf-8",
        )
        second = pipeline.training_contract(
            self.config,
            pipeline.cache_inputs(self.config),
        )
        self.assertNotEqual(first["contract_sha256"], second["contract_sha256"])
        self.config_path.write_text(
            self.config_path.read_text(encoding="utf-8").replace(
                "learning_rate = 0.00005",
                "learning_rate = 0.00001",
            ),
            encoding="utf-8",
        )
        third = pipeline.training_contract(
            self.config,
            pipeline.cache_inputs(self.config),
        )
        self.assertNotEqual(second["contract_sha256"], third["contract_sha256"])

    def test_config_rejects_non_finite_numbers(self):
        source = self.config_path.read_text(encoding="utf-8")
        for value in ("nan", "inf", "-inf"):
            with self.subTest(value=value):
                self.config_path.write_text(
                    source.replace(
                        "learning_rate = 0.00005",
                        f"learning_rate = {value}",
                    ),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(
                    pipeline.PipelineError,
                    "learning_rate must be a finite number",
                ):
                    pipeline.load_config(self.config_path)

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
        report = pipeline.verify_lokr(
            adapter, base, self.config.profile, "fizgig", expected_modules=1
        )
        self.assertEqual(report["modules"], 1)
        self.assertEqual(report["base_shape_matches"], 1)
        self.assertEqual(report["architecture"], "krea2")
        self.assertGreater(report["finite_weight_bytes"], 0)

        with self.assertRaisesRegex(pipeline.PipelineError, "expected 8"):
            pipeline.verify_lokr(
                adapter,
                base,
                self.config.profile,
                "fizgig",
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
            pipeline.verify_lokr(
                adapter, None, self.config.profile, "fizgig", expected_modules=1
            )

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
            pipeline.verify_lokr(
                adapter, None, self.config.profile, "fizgig", expected_modules=1
            )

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
        report = pipeline.verify_lokr(adapter, None, self.config.profile, "fizgig")
        self.assertEqual(report["modules"], 264)

    def test_verify_onetrainer_lokr_requires_girlslike_metadata(self):
        adapter = self.root / "onetrainer-adapter.safetensors"
        one = struct.pack("<H", 0x3F80)
        alpha = struct.pack("<H", 0x47C3)
        tensors = {}
        for index in range(256):
            prefix = f"diffusion_model.blocks.{index}.attn.q"
            tensors[f"{prefix}.lokr_w1"] = ("BF16", [1, 1], one)
            tensors[f"{prefix}.lokr_w2"] = ("BF16", [1, 1], one)
            tensors[f"{prefix}.alpha"] = ("BF16", [], alpha)
        ot_config = {
            "training_method": "LORA",
            "model_type": "KREA_2",
            "output_model_format": "COMFY_LORA",
            "peft_type": "LOKR",
            "lokr_dim": 100000,
            "lora_alpha": 100000.0,
            "lokr_decompose_factor": 24,
            "lokr_full_matrix": False,
            "lokr_vec_trick": True,
            "timestep_distribution": "NEG_SQUARE",
            "optimizer": {"optimizer": "AUTOMAGIC3"},
        }
        profile = self.config.profile
        checkout = profile["trainers"]["onetrainer"]["checkout"]

        def write(config_values):
            write_safetensors(
                adapter,
                tensors,
                {
                    "modelspec.architecture": "Krea-2/lora",
                    "ot_revision": checkout["revision"][:8],
                    "ot_branch": "krea2_lora",
                    "ot_config": json.dumps(config_values),
                },
            )

        write(ot_config)
        report = pipeline.verify_onetrainer_lokr(profile, adapter)
        self.assertEqual(report["modules"], 256)
        self.assertEqual(report["lokr_factor"], 24)

        write({**ot_config, "optimizer": {"optimizer": "ADAMW"}, "lokr_dim": 16})
        with self.assertRaisesRegex(
            pipeline.PipelineError, "does not match the pinned recipe: lokr_dim, optimizer"
        ):
            pipeline.verify_onetrainer_lokr(profile, adapter)


if __name__ == "__main__":
    unittest.main()
