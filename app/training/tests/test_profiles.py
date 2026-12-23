"""Training profiles: the pipeline reads every family fact from the profile
its descriptor publishes, and the family it trains today is unchanged."""

from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).parents[1]
FIXTURES = Path(__file__).parent / "fixtures" / "sample-project"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


pipeline = load("pipeline")
prepare_dataset = load("prepare_dataset")
fetch_models = load("fetch_models")
evaluate = load("evaluate")
auto_queue = load("auto_queue")

#: The pipeline's modules, which must not name a model family.
TRAINING_MODULES = (
    "pipeline.py",
    "fetch_models.py",
    "evaluate.py",
    "auto_queue.py",
    "prepare_dataset.py",
    "service.py",
    "queue_service.py",
)


def family_names() -> set[str]:
    """Identifiers and labels of every declared model family."""
    catalog = pipeline.bundle_catalog()
    names = {bundle["backend"] for bundle in catalog["bundles"]}
    names |= {bundle["family"] for bundle in catalog["bundles"]}
    names |= {profile["family_label"] for profile in catalog["training"].values()}
    try:
        from imago.backends.registry import registered_descriptors
    except ImportError:
        return names
    for descriptor in registered_descriptors():
        names |= {descriptor.backend_id, descriptor.family, descriptor.family_label}
    return {name for name in names if name}


def name_pattern(name: str) -> re.Pattern[str]:
    """``name`` in any spelling: case, separators, or none ("Krea 2",
    "krea2", "KREA_2", "Krea-2")."""
    tokens = re.findall(r"[a-z]+|[0-9]+", name.casefold())
    return re.compile(
        r"(?<![a-z0-9])" + r"[\s_.-]?".join(re.escape(token) for token in tokens),
        re.IGNORECASE,
    )


def pinned(path: str, size: int = 1) -> dict:
    return {
        "repository": "example/models",
        "revision": "b" * 40,
        "path": path,
        "size_bytes": size,
        "sha256": "c" * 64,
    }


def second_family_catalog() -> dict:
    """The published catalog plus a hand-built family that trains with
    OneTrainer only, from files outside every bundle."""
    catalog = copy.deepcopy(pipeline.bundle_catalog())
    toolkit = next(iter(catalog["training"].values()))["toolkit"]
    catalog["bundles"].append(
        {
            "id": "example-base",
            "name": "Example Base",
            "model": "example/example-base.safetensors",
            "backend": "example",
            "family": "example",
            "components": [
                {"role": "dit", "asset": "diffusion_models/example/example-base.safetensors"},
            ],
        }
    )
    catalog["training"]["example"] = {
        "backend": "example",
        "family_label": "Example",
        "bundle": "example-base",
        "resolution": [768, 768],
        "assets": [
            {"key": "base", "file": pinned("transformer/base.safetensors")},
            {"key": "captioner", "file": pinned("captioner/captioner.safetensors")},
        ],
        "toolkit": toolkit,
        "captioner": {"backend": "florence", "asset": "captioner"},
        "adapter": {"format": "lokr", "module_prefix": "transformer.", "targets": ["dit"]},
        "trainers": [
            {
                "kind": "onetrainer",
                "checkout": {
                    "repository": "https://github.com/example/OneTrainer.git",
                    "revision": "d" * 40,
                },
                "settings": {
                    "preset": "training_presets/example.json",
                    "dependencies": [],
                    "base_model": {
                        "repository": "example/base",
                        "revision": "e" * 40,
                        "directory": "Example-Base",
                        "files": ["model_index.json"],
                    },
                    "config": {
                        "__version": 11,
                        "model_type": "EXAMPLE",
                        "workspace_dir": "$workspace",
                        "base_model_name": "$base_model",
                        "output_model_destination": "$output",
                        "concept_file_name": "$concepts",
                        "resolution": "$resolution",
                        "epochs": "$epochs",
                        "peft_type": "LOKR",
                        "lokr_dim": 64,
                        "lora_alpha": 1.0,
                        "lokr_decompose_factor": 4,
                        "timestep_distribution": "UNIFORM",
                        "optimizer": {"optimizer": "ADAMW"},
                        "backup_after": "$backup_every",
                        "rolling_backup": "$rolling_backup",
                        "rolling_backup_count": "$rolling_backup_count",
                        "save_filename_prefix": "$filename_prefix",
                    },
                    "concept": {"name": "$name", "path": "$images", "seed": "$seed"},
                    "recipe_keys": ["model_type", "lokr_dim", "optimizer.optimizer"],
                    "metadata": {
                        "architecture": "Example/lora",
                        "config_keys": ["model_type", "peft_type"],
                    },
                    "modules": 12,
                    "defaults": {
                        "epochs": 10,
                        "backup_every_epochs": 2,
                        "rolling_backup": True,
                        "rolling_backup_count": 3,
                    },
                },
            }
        ],
        "sample_prompts": ["{trigger}, studio portrait"] * 4,
        "minimum_free_vram_gib": 24,
        "evaluation_strength": 1.0,
    }
    return catalog


class TrainingProfileTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp()).resolve()

    def tearDown(self):
        shutil.rmtree(self.root)

    def normalized(self, text: str) -> str:
        return text.replace(str(self.root), "{root}").replace(sys.executable, "{python}")

    def sample_project(self, backend: str) -> pipeline.Config:
        """The sample init the fixtures were captured from: a manually
        curated set of twelve captioned images."""
        path = pipeline.initialize(
            "alice", "ohwx_alice", self.root / backend / "alice", False, backend=backend
        )
        path.write_text(
            path.read_text().replace(
                "[preparation]\nenabled = true", "[preparation]\nenabled = false"
            )
        )
        config = pipeline.load_config(path)
        for index in range(12):
            image = config.images / f"{index:03d}.png"
            image.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes([index]) * 32)
            image.with_suffix(".txt").write_text(
                f"ohwx_alice, adult woman, portrait {index}", encoding="utf-8"
            )
        return config

    def assert_fixture(self, name: str, text: str) -> None:
        self.assertEqual(
            self.normalized(text),
            (FIXTURES / name).read_text(encoding="utf-8"),
            name,
        )

    def test_generated_trainer_configs_are_unchanged(self):
        for backend, files in (
            (
                "onetrainer",
                (
                    "dataset.toml",
                    "run-plan.json",
                    "onetrainer-config.json",
                    "onetrainer-concepts.json",
                ),
            ),
            ("fizgig", ("dataset.toml", "run-plan.json")),
        ):
            with self.subTest(backend=backend):
                config = self.sample_project(backend)
                pipeline.plan(config)
                for name in files:
                    self.assert_fixture(
                        f"{backend}/{name}",
                        (config.generated / name).read_text(encoding="utf-8"),
                    )
                if backend == "fizgig":
                    self.assert_fixture(
                        "fizgig/cache-inputs.json",
                        json.dumps(pipeline.cache_inputs(config), indent=2),
                    )

    def test_setup_and_model_fetching_are_unchanged(self):
        for backend in ("onetrainer", "fizgig"):
            with self.subTest(backend=backend):
                config = self.sample_project(backend)
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    pipeline.bootstrap(config, dry_run=True)
                self.assert_fixture(f"{backend}/bootstrap.txt", output.getvalue())

                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    fetch_models.fetch(
                        config.models_directory,
                        config.generated / "model-verification.json",
                        config.model_specs,
                        keys=[config.caption_model] if backend == "onetrainer" else None,
                        dry_run=True,
                    )
                self.assert_fixture(f"{backend}/models-plan.txt", output.getvalue())

        output = io.StringIO()
        with (
            contextlib.redirect_stdout(output),
            mock.patch.object(pipeline.subprocess, "run") as helper,
        ):
            pipeline.fetch_models(self.sample_project_config("onetrainer"), dry_run=True)
        self.assertIn("--family", helper.call_args.args[0])
        snapshot = [
            line for line in output.getvalue().splitlines() if "snapshot_download" in line
        ]
        self.assert_fixture("onetrainer/base-model.txt", "\n".join(snapshot) + "\n")

    def sample_project_config(self, backend: str) -> pipeline.Config:
        return pipeline.load_config(self.root / backend / "alice" / "training.toml")

    def test_evaluation_config_is_unchanged(self):
        profile = pipeline.training_profile()
        destination = self.root / "evaluation.toml"
        evaluate.evaluation_config(
            destination,
            release={"config-schema": 7, "pipeline-profile": "profile", "profile-revision": 3},
            model_root=self.root / "models",
            media_dir=self.root / "media",
            state=self.root / "state",
            prompts_file=self.root / "prompts.txt",
            adapter_name="_evaluation/alice-epoch31.safetensors",
            strength=profile["evaluation_strength"],
            seed=424242,
            diffusion_model="model.safetensors",
            text_encoder="te.safetensors",
            vae="vae.safetensors",
            resolution=tuple(profile["resolution"]),
        )
        self.assert_fixture("evaluation.toml", destination.read_text(encoding="utf-8"))

    def test_the_published_profile_resolves_every_model_file(self):
        profile = pipeline.training_profile()
        self.assertEqual(
            list(profile["trainers"]), list(profile["trainer_order"])
        )
        for key, spec in profile["model_specs"].items():
            self.assertRegex(spec["revision"], r"^[0-9a-f]{40}$", key)
            self.assertGreater(spec["size"], 0, key)
            self.assertRegex(spec["sha256"], r"^[0-9a-f]{64}$", key)
        bundle = pipeline.declared_bundle(profile["bundle"])
        self.assertEqual(bundle["family"], profile["family"])
        for asset in profile["assets"]:
            if "bundle_role" in asset:
                component = next(
                    item for item in bundle["components"]
                    if item["role"] == asset["bundle_role"]
                )
                self.assertEqual(
                    profile["model_specs"][asset["key"]]["sha256"], component["sha256"]
                )

    def test_a_second_family_with_a_profile_is_accepted(self):
        catalog = second_family_catalog()
        profile = pipeline.training_profile("example", catalog=catalog)
        self.assertEqual(profile["family"], "example")
        self.assertEqual(profile["trainer_order"], ["onetrainer"])
        self.assertEqual(
            profile["model_specs"]["base"]["remote_path"], "transformer/base.safetensors"
        )

        with mock.patch.object(pipeline, "bundle_catalog", return_value=catalog):
            with self.assertRaisesRegex(pipeline.PipelineError, "example, krea2"):
                pipeline.training_profile()
            with self.assertRaisesRegex(
                pipeline.PipelineError, "trains with onetrainer, not the fizgig backend"
            ):
                pipeline.initialize(
                    "bob", "ohwx_bob", self.root / "fizgig-bob", False,
                    backend="fizgig", family="example",
                )
            path = pipeline.initialize(
                "bob", "ohwx_bob", self.root / "bob", False, family="example"
            )
            source = path.read_text(encoding="utf-8")
            config = pipeline.load_config(path)
            generated = pipeline.write_onetrainer_configs(config)

        self.assertIn('family = "example"', source)
        self.assertIn('backend = "florence"', source)
        self.assertNotIn("lokr_factor", source)
        self.assertIn("Example character LoKR", source)
        self.assertEqual(config.family, "example")
        self.assertEqual(config.backend, "onetrainer")
        self.assertEqual(set(config.models), {"base", "captioner"})
        self.assertEqual(config.resolution, (768, 768))
        self.assertEqual(
            config.onetrainer_base_model, self.root / "models" / "Example-Base"
        )
        self.assertEqual(generated["model_type"], "EXAMPLE")
        self.assertEqual(generated["resolution"], "768")
        self.assertEqual(generated["epochs"], 10)
        self.assertEqual(generated["rolling_backup_count"], 3)
        self.assertEqual(generated["save_filename_prefix"], "bob-")
        self.assertEqual(
            json.loads(config.onetrainer_concepts_path.read_text(encoding="utf-8")),
            [{"name": "bob", "path": str(config.images), "seed": 42}],
        )
        self.assertEqual(
            config.prompts_file.read_text(encoding="utf-8").splitlines(),
            ["ohwx_bob, studio portrait"] * 4,
        )

    def test_families_without_a_training_profile_are_rejected(self):
        catalog = pipeline.bundle_catalog()
        untrained = sorted(
            {bundle["family"] for bundle in catalog["bundles"]} - set(catalog["training"])
        )
        self.assertTrue(untrained)
        supported = ", ".join(sorted(catalog["training"]))
        with self.assertRaisesRegex(
            pipeline.PipelineError,
            f"{untrained[0]!r} has no training profile; families that support "
            f"training: {supported}",
        ):
            pipeline.training_profile(untrained[0])

    def test_profiles_the_pipeline_cannot_drive_are_rejected(self):
        for change, message in (
            (lambda raw: raw["trainers"][0].update(kind="kohya"), "drives onetrainer, fizgig"),
            (lambda raw: raw["adapter"].update(format="lora"), "verifies only 'lokr'"),
            (lambda raw: raw["captioner"].update(asset="missing"), "undeclared asset"),
            (
                lambda raw: raw["trainers"][0]["settings"]["config"].update(dataset="$dataset"),
                r"unknown values: \$dataset",
            ),
            (lambda raw: raw["trainers"][0]["settings"].pop("recipe_keys"), "lacks recipe_keys"),
        ):
            catalog = second_family_catalog()
            change(catalog["training"]["example"])
            with self.subTest(message=message), self.assertRaisesRegex(
                pipeline.PipelineError, message
            ):
                pipeline.training_profile("example", catalog=catalog)

    def test_training_modules_name_no_model_family(self):
        patterns = {name: name_pattern(name) for name in family_names()}
        self.assertIn("krea2", patterns)
        leaks = [
            f"{module}:{number}: {name!r} in {line.strip()}"
            for module in TRAINING_MODULES
            for number, line in enumerate(
                (ROOT / module).read_text(encoding="utf-8").splitlines(), 1
            )
            for name, pattern in patterns.items()
            if pattern.search(line)
        ]
        self.assertEqual(leaks, [])


if __name__ == "__main__":
    unittest.main()
