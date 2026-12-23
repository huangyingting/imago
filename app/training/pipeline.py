#!/usr/bin/env python3
"""Reproducible character LoKR training orchestration for any model family
whose descriptor declares a training profile."""

from __future__ import annotations

import array
import argparse
import contextlib
import decimal
import fcntl
import functools
import hashlib
import json
import math
import os
import re
import signal
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Iterable

import tomllib

from prepare_dataset import (
    FACE_MODEL_IDENTITY_PREFIX,
    FACE_MODEL_NAME,
    IMAGE_EXTENSIONS,
    MANAGED_IMAGE_PATTERN,
    PREPARATION_CONTRACT_VERSION,
)


#: Trainers this pipeline drives. A model family's training profile declares
#: which of them it supports, with their pins and recipes.
TRAINING_BACKENDS = ("onetrainer", "fizgig")
RESUME_CONTRACT_FILENAME = "pipeline-contract.json"
FIZGIG_IMAGE_EXTENSIONS = IMAGE_EXTENSIONS | {".avif", ".jxl"}
FIZGIG_EXACT_IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".PNG",
    ".JPG",
    ".JPEG",
    ".WEBP",
    ".BMP",
    ".avif",
    ".AVIF",
}
#: Imago's packaged bundle catalog, which also publishes every model family's
#: training profile, and the provisioning manifest it is generated from.
BUNDLE_CATALOG = (
    Path(__file__).resolve().parents[1] / "backend" / "imago" / "model_bundles.json"
)
MODEL_MANIFEST = Path(__file__).resolve().parents[2] / "infra" / "models.yml"
#: The only adapter format the pipeline verifies.
ADAPTER_FORMAT = "lokr"
#: Model roles the Fizgig trainer maps to a family's training assets.
FIZGIG_ASSET_ROLES = ("dit", "vae", "text_encoder", "preview_adapter")
#: Fizgig scripts a family names for its architecture.
FIZGIG_SCRIPTS = ("train", "cache_latents", "cache_text")
#: Settings every OneTrainer profile declares.
ONETRAINER_SETTINGS = (
    "preset",
    "dependencies",
    "base_model",
    "config",
    "concept",
    "recipe_keys",
    "metadata",
    "modules",
    "defaults",
)
#: Project values a OneTrainer template may place as ``"$name"``.
ONETRAINER_CONFIG_VALUES = frozenset(
    {
        "workspace",
        "cache",
        "base_model",
        "output",
        "concepts",
        "resolution",
        "epochs",
        "backup_every",
        "rolling_backup",
        "rolling_backup_count",
        "filename_prefix",
    }
)
ONETRAINER_CONCEPT_VALUES = frozenset({"name", "images", "seed"})
TEMPLATE_VALUE = re.compile(r"\$([a-z_]+)")
#: Fizgig ``[training]`` knobs that are not part of a family's recipe.
FIZGIG_DEFAULTS = {
    "auto_recaption": False,
    "save_every_epochs": 1,
    "keep_last_states": 2,
    "compile_blocks": "auto",
}
#: ``[training]`` knobs shared by every trainer; the family's profile adds
#: ``minimum_free_vram_gib``.
SHARED_DEFAULTS = {
    "seed": 42,
    "minimum_free_disk_gib": 40,
    "manage_inference_service": False,
}


class PipelineError(RuntimeError):
    """An actionable training-pipeline error."""


@functools.lru_cache(maxsize=1)
def bundle_catalog() -> dict[str, Any]:
    """Imago's bundle catalog with the published training profiles."""
    return json.loads(BUNDLE_CATALOG.read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def manifest_assets() -> dict[str, dict[str, Any]]:
    """The provisioning manifest's model assets by destination."""
    import yaml

    manifest = yaml.safe_load(MODEL_MANIFEST.read_text(encoding="utf-8"))
    return {item["destination"]: item for item in manifest["model_assets"]}


def declared_bundle(
    bundle_id: str,
    catalog: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The declared model bundle ``bundle_id``."""
    bundles = (catalog or bundle_catalog())["bundles"]
    for bundle in bundles:
        if bundle["id"] == bundle_id:
            return bundle
    declared = ", ".join(bundle["id"] for bundle in bundles)
    raise PipelineError(
        f"model bundle {bundle_id!r} is not declared ({declared})"
    )


def bundle_component(bundle: dict[str, Any], role: str) -> str:
    """Asset path of ``bundle``'s ``role`` component, relative to the model root."""
    for component in bundle["components"]:
        if component["role"] == role:
            return component["asset"]
    raise PipelineError(f"model bundle {bundle['id']!r} declares no {role} component")


def manifest_model_spec(asset: str) -> dict[str, Any]:
    """Download spec of the pinned Hugging Face file the manifest declares as
    ``asset``."""
    entry = manifest_assets().get(asset)
    if entry is None:
        raise PipelineError(f"{asset}: the provisioning manifest does not declare it")
    match = re.fullmatch(
        r"https://huggingface\.co/([^/]+/[^/]+)/resolve/([0-9a-f]{40})/(.+)",
        entry["url"],
    )
    if match is None:
        raise PipelineError(f"{asset}: manifest URL is not a pinned Hugging Face file")
    repository, revision, remote_path = match.groups()
    return {
        "filename": Path(remote_path).name,
        "repository": repository,
        "remote_path": remote_path,
        "revision": revision,
        "size": entry["size_bytes"],
        "sha256": entry["sha256"],
    }


def pinned_file_spec(value: dict[str, Any]) -> dict[str, Any]:
    """Download spec of a pinned file a training profile declares."""
    return {
        "filename": Path(value["path"]).name,
        "repository": value["repository"],
        "remote_path": value["path"],
        "revision": value["revision"],
        "size": value["size_bytes"],
        "sha256": value["sha256"],
    }


def training_profile(
    family: str | None = None,
    *,
    catalog: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The training profile of model ``family``, by default of the only family
    that declares one, with its model files resolved to download specs."""
    catalog = catalog or bundle_catalog()
    profiles = catalog.get("training") or {}
    supported = ", ".join(sorted(profiles)) or "none"
    if family is None:
        if len(profiles) != 1:
            raise PipelineError(
                "name the model family to train; families that support "
                f"training: {supported}"
            )
        family = next(iter(profiles))
    if family not in profiles:
        raise PipelineError(
            f"model family {family!r} has no training profile; families that "
            f"support training: {supported}"
        )
    return resolve_profile(family, profiles[family], catalog)


def template_values(value: Any) -> set[str]:
    """Names of the ``"$name"`` values in a configuration template."""
    if isinstance(value, dict):
        return set().union(*(template_values(item) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(template_values(item) for item in value))
    if isinstance(value, str) and (match := TEMPLATE_VALUE.fullmatch(value)):
        return {match.group(1)}
    return set()


def fill_template(value: Any, values: dict[str, Any]) -> Any:
    """``value`` with each ``"$name"`` replaced by ``values[name]``."""
    if isinstance(value, dict):
        return {key: fill_template(item, values) for key, item in value.items()}
    if isinstance(value, list):
        return [fill_template(item, values) for item in value]
    if isinstance(value, str) and (match := TEMPLATE_VALUE.fullmatch(value)):
        return values[match.group(1)]
    return value


def resolve_profile(
    family: str,
    raw: dict[str, Any],
    catalog: dict[str, Any],
) -> dict[str, Any]:
    """Check a published training profile against the trainers this pipeline
    drives and resolve its model files."""

    def invalid(message: str) -> PipelineError:
        return PipelineError(f"training profile of {family!r}: {message}")

    try:
        bundle = declared_bundle(raw["bundle"], catalog)
        specs: dict[str, dict[str, Any]] = {}
        for asset in raw["assets"]:
            specs[asset["key"]] = (
                manifest_model_spec(bundle_component(bundle, asset["bundle_role"]))
                if "bundle_role" in asset
                else pinned_file_spec(asset["file"])
            )
        trainers = {trainer["kind"]: trainer for trainer in raw["trainers"]}
        adapter_format = raw["adapter"]["format"]
        captioner = raw["captioner"]["asset"]
    except (KeyError, TypeError) as exc:
        raise invalid(f"missing {exc}") from exc
    unsupported = sorted(set(trainers) - set(TRAINING_BACKENDS))
    if unsupported or not trainers:
        raise invalid(
            f"declares trainers {', '.join(unsupported) or 'none'}; this pipeline "
            f"drives {', '.join(TRAINING_BACKENDS)}"
        )
    if adapter_format != ADAPTER_FORMAT:
        raise invalid(
            f"trains {adapter_format!r} adapters; this pipeline verifies only "
            f"{ADAPTER_FORMAT!r}"
        )
    if captioner not in specs:
        raise invalid(f"the captioner loads undeclared asset {captioner!r}")
    fizgig = trainers.get("fizgig")
    if fizgig is not None:
        settings = fizgig.get("settings", {})
        roles = settings.get("assets", {})
        if set(roles) != set(FIZGIG_ASSET_ROLES) or not set(roles.values()) <= set(specs):
            raise invalid(
                "the Fizgig trainer must map "
                f"{', '.join(FIZGIG_ASSET_ROLES)} to declared assets"
            )
        missing = [
            key
            for key in ("architecture", "scripts", "flow_shift", "modules", "preview_steps", "defaults")
            if key not in settings
        ] + [
            f"scripts.{name}"
            for name in FIZGIG_SCRIPTS
            if name not in settings.get("scripts", {})
        ]
        if missing:
            raise invalid(f"the Fizgig trainer lacks {', '.join(missing)}")
    onetrainer = trainers.get("onetrainer")
    if onetrainer is not None:
        settings = onetrainer.get("settings", {})
        missing = [key for key in ONETRAINER_SETTINGS if key not in settings]
        if "checkout" not in onetrainer:
            missing.insert(0, "checkout")
        if missing:
            raise invalid(f"the OneTrainer trainer lacks {', '.join(missing)}")
        for name, allowed in (
            ("config", ONETRAINER_CONFIG_VALUES),
            ("concept", ONETRAINER_CONCEPT_VALUES),
        ):
            unknown = sorted(template_values(settings[name]) - allowed)
            if unknown:
                raise invalid(
                    f"the OneTrainer {name} template uses unknown values: "
                    + ", ".join(f"${value}" for value in unknown)
                )
    return {
        **raw,
        "family": family,
        "model_specs": specs,
        "trainers": trainers,
        "trainer_order": [trainer["kind"] for trainer in raw["trainers"]],
    }


def training_defaults(profile: dict[str, Any]) -> dict[str, Any]:
    """Defaults of a project's ``[training]`` knobs, in configuration order:
    the family's Fizgig recipe, Fizgig's own knobs, then the shared ones."""
    fizgig = profile["trainers"].get("fizgig")
    return {
        **(
            {**fizgig["settings"]["defaults"], **FIZGIG_DEFAULTS}
            if fizgig is not None
            else {}
        ),
        "seed": SHARED_DEFAULTS["seed"],
        "minimum_free_vram_gib": profile["minimum_free_vram_gib"],
        "minimum_free_disk_gib": SHARED_DEFAULTS["minimum_free_disk_gib"],
        "manage_inference_service": SHARED_DEFAULTS["manage_inference_service"],
    }


PRECISIONS = {"fp8", "int8", "nf4", "bf16"}
FLOAT_DTYPES = {
    "BF16": ("H", 2, 0x7F80),
    "F16": ("H", 2, 0x7C00),
    "F32": ("I", 4, 0x7F800000),
    "F64": ("Q", 8, 0x7FF0000000000000),
}


def now() -> str:
    return datetime.now(UTC).isoformat()


def toml_string(value: str | Path) -> str:
    return json.dumps(str(value), ensure_ascii=False)


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as handle:
        handle.write(content)
        temp = Path(handle.name)
    os.replace(temp, path)


def atomic_json(path: Path, value: Any) -> None:
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def resolve_path(value: str, *, relative_to: Path) -> Path:
    path = Path(os.path.expandvars(value)).expanduser()
    return path.resolve() if path.is_absolute() else (relative_to / path).resolve()


def require_table(data: dict[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name)
    if not isinstance(value, dict):
        raise PipelineError(f"missing [{name}] table")
    return value


def require_string(table: dict[str, Any], key: str, section: str) -> str:
    value = table.get(key)
    if not isinstance(value, str) or not value.strip():
        raise PipelineError(f"[{section}].{key} must be a non-empty string")
    return value.strip()


def integer(table: dict[str, Any], key: str, default: int) -> int:
    value = table.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise PipelineError(f"{key} must be an integer")
    return value


def number(table: dict[str, Any], key: str, default: float) -> float:
    value = table.get(key, default)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise PipelineError(f"{key} must be a finite number")
    return float(value)


def boolean(table: dict[str, Any], key: str, default: bool) -> bool:
    value = table.get(key, default)
    if not isinstance(value, bool):
        raise PipelineError(f"{key} must be true or false")
    return value


@dataclass(frozen=True)
class Config:
    path: Path
    raw: dict[str, Any]
    name: str
    trigger: str
    workspace: Path
    author: str
    license: str
    description: str
    tool_root: Path
    tool_repository: str
    tool_revision: str
    models_directory: Path
    models: dict[str, Path]
    source_images: Path
    preparation: dict[str, Any]
    images: Path
    cache: Path
    resolution: tuple[int, int]
    batch_size: int
    num_repeats: int
    minimum_images: int
    recommended_images: int
    maximum_images: int
    caption_instruction: Path
    caption_tokens: int
    training: dict[str, Any]
    preview: dict[str, Any]
    backend: str
    onetrainer: dict[str, Any] | None
    prompts_file: Path
    #: The model family trained and its training profile (:func:`training_profile`).
    family: str
    profile: dict[str, Any]

    @property
    def tool_python(self) -> Path:
        return self.tool_root / "venv" / "bin" / "python"

    @property
    def model_specs(self) -> dict[str, dict[str, Any]]:
        """Pinned download specs of the family's training models, by key."""
        return self.profile["model_specs"]

    @property
    def trainer(self) -> dict[str, Any]:
        """The profile's entry for the selected trainer."""
        return self.profile["trainers"][self.backend]

    @property
    def defaults(self) -> dict[str, Any]:
        """Defaults of the ``[training]`` knobs."""
        return training_defaults(self.profile)

    @property
    def caption_model(self) -> str:
        """Key of the model the toolkit captions with."""
        return self.profile["captioner"]["asset"]

    def fizgig_model(self, role: str) -> str:
        """Key of the model the Fizgig trainer uses as ``role``."""
        return self.profile["trainers"]["fizgig"]["settings"]["assets"][role]

    @property
    def onetrainer_root(self) -> Path:
        if self.onetrainer is None:
            raise PipelineError("[onetrainer] is required for the OneTrainer backend")
        return Path(str(self.onetrainer["root"]))

    @property
    def onetrainer_python(self) -> Path:
        return self.onetrainer_root / "venv" / "bin" / "python"

    @property
    def onetrainer_base_model(self) -> Path:
        if self.onetrainer is None:
            raise PipelineError("[onetrainer] is required for the OneTrainer backend")
        return Path(str(self.onetrainer["base_model"]))

    @property
    def onetrainer_workspace(self) -> Path:
        return self.workspace / "onetrainer"

    @property
    def onetrainer_config_path(self) -> Path:
        return self.generated / "onetrainer-config.json"

    @property
    def onetrainer_concepts_path(self) -> Path:
        return self.generated / "onetrainer-concepts.json"

    @property
    def onetrainer_preset_path(self) -> Path:
        return self.onetrainer_root / self.onetrainer_trainer["settings"]["preset"]

    @property
    def onetrainer_trainer(self) -> dict[str, Any]:
        """The profile's OneTrainer entry: pinned fork, recipe and contract."""
        trainer = self.profile["trainers"].get("onetrainer")
        if trainer is None:
            raise PipelineError(
                f"model family {self.family!r} does not support the OneTrainer backend"
            )
        return trainer

    @property
    def output(self) -> Path:
        return self.workspace / "output"

    @property
    def generated(self) -> Path:
        return self.workspace / "generated"

    @property
    def dataset_config(self) -> Path:
        return self.generated / "dataset.toml"

    @property
    def journal(self) -> Path:
        return self.generated / "pipeline-state.json"

    @property
    def final_lokr(self) -> Path:
        return self.output / f"{self.name}.safetensors"


def validate_preparation_settings(
    preparation: dict[str, Any],
    *,
    workspace: Path,
    minimum_images: int,
    maximum_images: int,
) -> str | Path:
    enabled = boolean(preparation, "enabled", True)
    preparation["enabled"] = enabled
    source_directory = preparation.get("source_directory", workspace / "raw")
    if not isinstance(source_directory, (str, Path)):
        raise PipelineError("[preparation].source_directory must be a path")
    if not enabled:
        return source_directory

    preparation["recursive"] = boolean(preparation, "recursive", True)
    target_images = integer(preparation, "target_images", 30)
    if not minimum_images <= target_images <= maximum_images:
        raise PipelineError(
            "[preparation].target_images must be within the dataset minimum and maximum"
        )
    maximum_source_images = integer(preparation, "maximum_source_images", 500)
    if maximum_source_images < target_images:
        raise PipelineError(
            "[preparation].maximum_source_images cannot be smaller than target_images"
        )
    if integer(preparation, "maximum_source_pixels", 64_000_000) < 1_000_000:
        raise PipelineError(
            "[preparation].maximum_source_pixels must be at least 1000000"
        )
    minimum_edge = integer(preparation, "minimum_edge", 512)
    maximum_edge = integer(preparation, "maximum_edge", 2048)
    if minimum_edge < 256 or maximum_edge < minimum_edge:
        raise PipelineError("[preparation] image edge limits are invalid")
    if not 1 <= integer(preparation, "jpeg_quality", 95) <= 100:
        raise PipelineError("[preparation].jpeg_quality must be 1..100")
    if integer(preparation, "maximum_faces", 1) != 1:
        raise PipelineError(
            "[preparation].maximum_faces must be 1 for identity training"
        )
    if integer(preparation, "minimum_face_edge", 40) < 16:
        raise PipelineError("[preparation].minimum_face_edge must be at least 16")
    if number(preparation, "minimum_blur", 60.0) < 0:
        raise PipelineError("[preparation].minimum_blur cannot be negative")
    minimum_luminance = number(preparation, "minimum_luminance", 25.0)
    maximum_luminance = number(preparation, "maximum_luminance", 235.0)
    if not 0 <= minimum_luminance < maximum_luminance <= 255:
        raise PipelineError("[preparation] luminance limits are invalid")
    maximum_perceptual_distance = integer(
        preparation,
        "maximum_perceptual_distance",
        4,
    )
    if not 0 <= maximum_perceptual_distance <= 256:
        raise PipelineError(
            "[preparation].maximum_perceptual_distance must be 0..256"
        )
    if integer(preparation, "maximum_derived_portraits", 4) < 0:
        raise PipelineError(
            "[preparation].maximum_derived_portraits cannot be negative"
        )
    if integer(preparation, "minimum_derived_edge", 512) < 256:
        raise PipelineError("[preparation].minimum_derived_edge must be at least 256")
    defaults = {
        "maximum_clipped_fraction": 0.35,
        "minimum_detection_score": 0.45,
        "secondary_face_area_ratio": 0.20,
        "minimum_identity_similarity": 0.30,
        "portrait_face_fraction": 0.28,
        "half_body_face_fraction": 0.10,
        "portrait_share": 0.25,
        "half_body_share": 0.40,
        "full_body_share": 0.35,
        "derived_portrait_face_fraction": 0.32,
    }
    for key, default in defaults.items():
        value = number(preparation, key, default)
        if not 0 <= value <= 1:
            raise PipelineError(f"[preparation].{key} must be between 0 and 1")
    portrait_fraction = number(preparation, "portrait_face_fraction", 0.28)
    half_body_fraction = number(preparation, "half_body_face_fraction", 0.10)
    if portrait_fraction <= half_body_fraction:
        raise PipelineError(
            "portrait_face_fraction must be greater than half_body_face_fraction"
        )
    derived_fraction = number(
        preparation,
        "derived_portrait_face_fraction",
        0.32,
    )
    if derived_fraction <= 0 or derived_fraction < portrait_fraction:
        raise PipelineError(
            "derived_portrait_face_fraction must be positive and at least "
            "portrait_face_fraction"
        )
    shares = sum(
        number(preparation, key, default)
        for key, default in (
            ("portrait_share", 0.25),
            ("half_body_share", 0.40),
            ("full_body_share", 0.35),
        )
    )
    if not math.isclose(shares, 1.0, abs_tol=1e-6):
        raise PipelineError("[preparation] framing shares must sum to 1")
    return source_directory


def load_config(path: Path) -> Config:
    path = path.expanduser().resolve()
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise PipelineError(f"config does not exist: {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise PipelineError(f"invalid TOML in {path}: {exc}") from exc
    if raw.get("schema_version") != 1:
        raise PipelineError("schema_version must be 1")

    project = require_table(raw, "project")
    tool = require_table(raw, "tool")
    models_raw = require_table(raw, "models")
    preparation_value = raw.get("preparation")
    if preparation_value is None:
        preparation_raw: dict[str, Any] = {"enabled": False}
    elif not isinstance(preparation_value, dict):
        raise PipelineError("[preparation] must be a table")
    else:
        preparation_raw = preparation_value
    dataset = require_table(raw, "dataset")
    caption = require_table(raw, "caption")
    training = require_table(raw, "training")
    preview = require_table(raw, "preview")
    family = (
        require_string(project, "family", "project")
        if "family" in project
        else None
    )
    profile = training_profile(family)
    defaults = training_defaults(profile)
    backend = require_string(training, "backend", "training").lower()
    if backend not in profile["trainers"]:
        raise PipelineError(
            f"[training].backend must be one of: {', '.join(profile['trainer_order'])}"
        )
    onetrainer = raw.get("onetrainer")
    base = path.parent

    name = require_string(project, "name", "project")
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", name):
        raise PipelineError(
            "[project].name must start with a lowercase letter or digit and "
            "contain only lowercase letters, digits, dots, underscores, or dashes"
        )
    trigger = require_string(project, "trigger", "project")
    if "\n" in trigger or "," in trigger:
        raise PipelineError("[project].trigger cannot contain a newline or comma")
    workspace = resolve_path(
        require_string(project, "workspace", "project"),
        relative_to=base,
    )
    if backend == "onetrainer":
        if not isinstance(onetrainer, dict):
            raise PipelineError("[onetrainer] is required for the OneTrainer backend")
        checkout = profile["trainers"]["onetrainer"]["checkout"]
        repository = require_string(onetrainer, "repository", "onetrainer")
        revision = require_string(onetrainer, "revision", "onetrainer")
        if repository.rstrip("/") not in {
            checkout["repository"],
            checkout["repository"].removesuffix(".git"),
        }:
            raise PipelineError(
                f"[onetrainer].repository must be {checkout['repository']}"
            )
        if revision != checkout["revision"]:
            raise PipelineError(
                f"[onetrainer].revision must be {checkout['revision']}"
            )
        onetrainer = dict(onetrainer)
        onetrainer["root"] = resolve_path(
            require_string(onetrainer, "root", "onetrainer"),
            relative_to=workspace,
        )
        onetrainer["base_model"] = resolve_path(
            require_string(onetrainer, "base_model", "onetrainer"),
            relative_to=workspace,
        )
    tool_root = resolve_path(
        require_string(tool, "root", "tool"),
        relative_to=base,
    )
    tool_repository = require_string(tool, "repository", "tool")
    tool_revision = require_string(tool, "revision", "tool")
    toolkit = profile["toolkit"]
    if tool_repository.rstrip("/") != toolkit["repository"].rstrip("/"):
        raise PipelineError(
            f"[tool].repository must remain pinned to {toolkit['repository']}"
        )
    if tool_revision != toolkit["revision"]:
        raise PipelineError(
            f"[tool].revision must remain pinned to {toolkit['revision']}"
        )
    models_directory = resolve_path(
        require_string(tool, "models_directory", "tool"),
        relative_to=base,
    )
    models = {
        key: resolve_path(
            require_string(models_raw, key, "models"),
            relative_to=base,
        )
        for key in profile["model_specs"]
    }

    resolution_raw = dataset.get("resolution", list(profile["resolution"]))
    if (
        not isinstance(resolution_raw, list)
        or len(resolution_raw) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in resolution_raw)
    ):
        raise PipelineError("[dataset].resolution must be [width, height]")
    resolution = (resolution_raw[0], resolution_raw[1])
    if any(item < 256 or item > 2048 or item % 64 for item in resolution):
        raise PipelineError("dataset resolution values must be 256..2048 and divisible by 64")

    training = dict(training)
    if "fizgig" in profile["trainers"]:
        precision = require_string(training, "precision", "training").lower()
        if precision not in PRECISIONS:
            raise PipelineError(
                f"[training].precision must be one of: {', '.join(sorted(PRECISIONS))}"
            )
        training["precision"] = precision
        compile_blocks = str(
            training.get("compile_blocks", defaults["compile_blocks"])
        ).lower()
        if compile_blocks not in {"auto", "on", "outside", "off"}:
            raise PipelineError(
                "[training].compile_blocks must be auto, on, outside, or off"
            )
        training["compile_blocks"] = compile_blocks
    batch_size = integer(dataset, "batch_size", 1)
    num_repeats = integer(dataset, "num_repeats", 1)
    minimum_images = integer(dataset, "minimum_images", 12)
    recommended_images = integer(dataset, "recommended_images", 20)
    maximum_images = integer(dataset, "maximum_images", 80)
    if batch_size != 1:
        raise PipelineError(
            "[dataset].batch_size must be 1 so per-image loss and LR controls remain valid"
        )
    if num_repeats < 1:
        raise PipelineError("[dataset].num_repeats must be at least 1")
    if not 1 <= minimum_images <= recommended_images <= maximum_images:
        raise PipelineError(
            "dataset image limits must satisfy 1 <= minimum <= recommended <= maximum"
        )
    caption_backend = profile["captioner"]["backend"]
    if require_string(caption, "backend", "caption").lower() != caption_backend:
        raise PipelineError(f"[caption].backend must be {caption_backend}")
    if "fizgig" in profile["trainers"]:
        if integer(training, "lokr_factor", defaults["lokr_factor"]) < 1:
            raise PipelineError("[training].lokr_factor must be at least 1")
        if integer(training, "target_image_steps", defaults["target_image_steps"]) < 1:
            raise PipelineError("[training].target_image_steps must be at least 1")
        if number(training, "learning_rate", defaults["learning_rate"]) <= 0:
            raise PipelineError("[training].learning_rate must be positive")
    preparation = dict(preparation_raw)
    source_directory = validate_preparation_settings(
        preparation,
        workspace=workspace,
        minimum_images=minimum_images,
        maximum_images=maximum_images,
    )
    if "fizgig" in profile["trainers"]:
        boolean(training, "adaptive_learning_rate", defaults["adaptive_learning_rate"])
        boolean(training, "auto_recaption", defaults["auto_recaption"])
    boolean(training, "manage_inference_service", defaults["manage_inference_service"])
    boolean(preview, "enabled", True)
    if number(training, "minimum_free_disk_gib", defaults["minimum_free_disk_gib"]) < 1:
        raise PipelineError("[training].minimum_free_disk_gib must be at least 1")

    return Config(
        path=path,
        raw=raw,
        name=name,
        trigger=trigger,
        workspace=workspace,
        author=str(project.get("author", "")).strip(),
        license=str(project.get("license", "other")).strip() or "other",
        description=str(project.get("description", "")).strip(),
        tool_root=tool_root,
        backend=backend,
        onetrainer=onetrainer,
        tool_repository=tool_repository,
        tool_revision=tool_revision,
        models_directory=models_directory,
        models=models,
        source_images=resolve_path(
            str(source_directory),
            relative_to=base,
        ),
        preparation=preparation,
        images=resolve_path(
            require_string(dataset, "image_directory", "dataset"),
            relative_to=base,
        ),
        cache=resolve_path(
            require_string(dataset, "cache_directory", "dataset"),
            relative_to=base,
        ),
        resolution=resolution,
        batch_size=batch_size,
        num_repeats=num_repeats,
        minimum_images=minimum_images,
        recommended_images=recommended_images,
        maximum_images=maximum_images,
        caption_instruction=resolve_path(
            require_string(caption, "instruction_file", "caption"),
            relative_to=base,
        ),
        caption_tokens=integer(caption, "maximum_tokens", 160),
        training=training,
        preview=dict(preview),
        prompts_file=resolve_path(
            require_string(preview, "prompts_file", "preview"),
            relative_to=base,
        ),
        family=profile["family"],
        profile=profile,
    )


def toml_value(value: Any) -> str:
    """``value`` as a TOML literal; decimals keep their positional form."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return format(decimal.Decimal(repr(value)), "f")
    if isinstance(value, str):
        return toml_string(value)
    raise PipelineError(f"cannot write {value!r} to a training configuration")


def toml_lines(values: dict[str, Any]) -> str:
    return "\n".join(f"{key} = {toml_value(value)}" for key, value in values.items())


def config_text(
    name: str,
    trigger: str,
    workspace: Path,
    *,
    backend: str,
    profile: dict[str, Any],
) -> str:
    root = workspace.parent
    models = root / "models"
    tool_root = root / "tools" / "Fizgig"
    model_lines = "\n".join(
        f"{key} = {toml_string(models / spec['filename'])}"
        for key, spec in profile["model_specs"].items()
    )
    width, height = profile["resolution"]
    fizgig = profile["trainers"].get("fizgig")
    preview_steps = (
        f"steps = {fizgig['settings']['preview_steps']}\n" if fizgig is not None else ""
    )
    text = f"""schema_version = 1

[project]
name = {toml_string(name)}
trigger = {toml_string(trigger)}
workspace = {toml_string(workspace)}
author = ""
license = "other"
description = {toml_string(f"{profile['family_label']} character LoKR trained from a consented dataset.")}
family = {toml_string(profile["family"])}

[tool]
repository = {toml_string(profile["toolkit"]["repository"])}
revision = {toml_string(profile["toolkit"]["revision"])}
root = {toml_string(tool_root)}
models_directory = {toml_string(models)}

[models]
{model_lines}

[preparation]
enabled = true
source_directory = {toml_string(workspace / "raw")}
recursive = true
target_images = 30
maximum_source_images = 500
maximum_source_pixels = 64000000
minimum_edge = 512
maximum_edge = 2048
jpeg_quality = 95
minimum_blur = 60.0
minimum_luminance = 25.0
maximum_luminance = 235.0
maximum_clipped_fraction = 0.35
minimum_detection_score = 0.45
secondary_face_area_ratio = 0.20
maximum_faces = 1
minimum_face_edge = 40
minimum_identity_similarity = 0.30
maximum_perceptual_distance = 4
portrait_face_fraction = 0.28
half_body_face_fraction = 0.10
portrait_share = 0.25
half_body_share = 0.40
full_body_share = 0.35
maximum_derived_portraits = 4
minimum_derived_edge = 512
derived_portrait_face_fraction = 0.32

[dataset]
image_directory = {toml_string(workspace / "images")}
cache_directory = {toml_string(workspace / "cache")}
resolution = [{width}, {height}]
batch_size = 1
num_repeats = 1
minimum_images = 12
recommended_images = 20
maximum_images = 80

[caption]
backend = {toml_string(profile["captioner"]["backend"])}
instruction_file = {toml_string(workspace / "caption-instruction.txt")}
maximum_tokens = 160

[training]
backend = {toml_string(backend)}
# Each trainer's recipe comes from the model family's training profile.
# OneTrainer's is fixed (see README.md); the recipe knobs below configure only
# the Fizgig trainer. seed and minimum_free_vram_gib are shared by both
# backends.
{toml_lines(training_defaults(profile))}

[preview]
enabled = true
prompts_file = {toml_string(workspace / "sample-prompts.txt")}
every_epochs = 1
width = {width}
height = {height}
{preview_steps}seed = 42
"""
    if backend == "onetrainer":
        trainer = profile["trainers"]["onetrainer"]
        text += f"""

[onetrainer]
repository = {toml_string(trainer["checkout"]["repository"])}
revision = {toml_string(trainer["checkout"]["revision"])}
root = {toml_string(workspace.parent / "tools" / "OneTrainer")}
base_model = {toml_string(models / trainer["settings"]["base_model"]["directory"])}
{toml_lines(trainer["settings"]["defaults"])}
"""
    return text


def initialize(
    name: str,
    trigger: str,
    workspace: Path,
    force: bool,
    *,
    backend: str | None = None,
    family: str | None = None,
) -> Path:
    workspace = workspace.expanduser().resolve()
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", name):
        raise PipelineError(
            "name must use lowercase letters, digits, dots, underscores, or dashes"
        )
    if not trigger.strip() or "\n" in trigger or "," in trigger:
        raise PipelineError("trigger must be non-empty and cannot contain a newline or comma")
    profile = training_profile(family)
    backend = backend or profile["trainer_order"][0]
    if backend not in profile["trainers"]:
        raise PipelineError(
            f"model family {profile['family']!r} trains with "
            f"{', '.join(profile['trainer_order'])}, not the {backend} backend"
        )
    config_path = workspace / "training.toml"
    managed = [
        config_path,
        workspace / "caption-instruction.txt",
        workspace / "sample-prompts.txt",
    ]
    existing = [path for path in managed if path.exists()]
    if existing and not force:
        raise PipelineError(
            "refusing to overwrite existing project files: "
            + ", ".join(str(path) for path in existing)
        )
    for directory in (
        workspace / "raw",
        workspace / "images",
        workspace / "cache",
        workspace / "output",
        workspace / "generated",
        workspace / "logs",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    atomic_write(
        config_path,
        config_text(name, trigger.strip(), workspace, backend=backend, profile=profile),
    )
    atomic_write(
        workspace / "caption-instruction.txt",
        (
            "Write one concise factual training caption for this image. Describe the "
            "adult subject's framing, camera angle, expression, hairstyle, clothing, "
            "pose, setting, and lighting. Do not guess identity, ethnicity, occupation, "
            "or private traits. Do not mention image quality or use poetic language. "
            "Return only the caption, without a prefix or quotation marks.\n"
        ),
    )
    prompts = [
        prompt.replace("{trigger}", trigger)
        for prompt in profile["sample_prompts"]
    ]
    atomic_write(workspace / "sample-prompts.txt", "\n".join(prompts) + "\n")
    return config_path


def physical_images(config: Config) -> list[Path]:
    if not config.images.is_dir():
        return []
    return sorted(
        (
            path
            for path in config.images.iterdir()
            if path.is_file() and path.suffix.lower() in FIZGIG_IMAGE_EXTENSIONS
        ),
        key=lambda path: path.name.lower(),
    )


def load_preparation_report(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def pending_preparation_report(config: Config) -> Path:
    report = config.generated / "preparation-report.json"
    return report.with_name(f"{report.stem}.pending{report.suffix}")


def managed_image_path(config: Config, value: Any) -> Path | None:
    if not isinstance(value, (str, Path)):
        return None
    path = Path(value).expanduser().resolve()
    if path.parent != config.images or not MANAGED_IMAGE_PATTERN.fullmatch(path.name):
        return None
    return path


def report_owned_images(config: Config, report: dict[str, Any] | None) -> set[Path]:
    if report is None:
        return set()
    values: list[Any] = []
    selected = report.get("selected", [])
    if isinstance(selected, list):
        for item in selected:
            if isinstance(item, dict):
                values.append(item.get("output"))
    for key in ("superseded_outputs", "planned_outputs"):
        extra = report.get(key, [])
        if isinstance(extra, list):
            values.extend(extra)
    return {
        path
        for value in values
        if (path := managed_image_path(config, value)) is not None
    }


def active_prepared_images(config: Config) -> list[Path] | None:
    if not boolean(config.preparation, "enabled", True):
        return None
    report = load_preparation_report(config.generated / "preparation-report.json")
    if report is None or report.get("status") != "complete":
        return None
    selected = report.get("selected")
    if not isinstance(selected, list):
        return None
    paths = [
        path
        for item in selected
        if isinstance(item, dict)
        and (path := managed_image_path(config, item.get("output"))) is not None
        and path.is_file()
    ]
    return sorted(set(paths), key=lambda path: path.name.lower())


def images(config: Config) -> list[Path]:
    prepared = active_prepared_images(config)
    if boolean(config.preparation, "enabled", True):
        return [] if prepared is None else prepared
    return [
        path
        for path in physical_images(config)
        if path.suffix in FIZGIG_EXACT_IMAGE_EXTENSIONS
    ]


def incompatible_manual_images(config: Config) -> list[Path]:
    if boolean(config.preparation, "enabled", True):
        return []
    return [
        path
        for path in physical_images(config)
        if path.suffix not in FIZGIG_EXACT_IMAGE_EXTENSIONS
    ]


def raw_images(config: Config, source: Path | None = None) -> list[Path]:
    source = (source or config.source_images).expanduser().resolve()
    if not source.is_dir():
        return []
    recursive = boolean(config.preparation, "recursive", True)
    iterator = source.rglob("*") if recursive else source.iterdir()
    maximum = integer(config.preparation, "maximum_source_images", 500)
    found: list[Path] = []
    for path in iterator:
        if (
            path.is_file()
            and not path.is_symlink()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ):
            found.append(path)
            if len(found) > maximum:
                raise PipelineError(
                    f"source contains more than the configured {maximum} images"
                )
    return sorted(
        found,
        key=lambda path: str(path.relative_to(source)).casefold(),
    )


def preparation_implementation_identity(config: Config) -> dict[str, Any]:
    return {
        "preparer_sha256": sha256(Path(__file__).with_name("prepare_dataset.py")),
        "fizgig_revision": config.tool_revision,
    }


def preparation_snapshot(
    config: Config,
    source: Path,
    *,
    face_identity: dict[str, Any] | None = None,
) -> tuple[str, list[Path], dict[str, Any]]:
    found = raw_images(config, source)
    maximum = integer(config.preparation, "maximum_source_images", 500)
    if len(found) > maximum:
        raise PipelineError(
            f"source contains {len(found)} images; configured maximum is {maximum}"
        )
    entries = [
        {
            "path": str(path.relative_to(source)),
            "size": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in found
    ]
    implementation = preparation_implementation_identity(config)
    current_face_identity = (
        face_identity if face_identity is not None else face_model_identity()
    )
    payload = {
        "schema": PREPARATION_CONTRACT_VERSION,
        "source": str(source),
        "settings": config.preparation,
        "dataset_limits": {
            "minimum": config.minimum_images,
            "maximum": config.maximum_images,
        },
        "implementation": implementation,
        "face_model": current_face_identity,
        "files": entries,
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    fingerprint = hashlib.sha256(encoded).hexdigest()
    manifest = {
        "schema": PREPARATION_CONTRACT_VERSION,
        "fingerprint": fingerprint,
        "source": str(source),
        "implementation": implementation,
        "face_model": current_face_identity,
        "files": entries,
    }
    return fingerprint, found, manifest


def preparation_fingerprint(
    config: Config,
    source: Path,
) -> tuple[str, list[Path]]:
    fingerprint, found, _ = preparation_snapshot(config, source)
    return fingerprint, found


def preparation_is_current(config: Config, fingerprint: str) -> bool:
    report_path = config.generated / "preparation-report.json"
    if pending_preparation_report(config).exists():
        return False
    report = load_preparation_report(report_path)
    if (
        report is None
        or report.get("status") != "complete"
        or report.get("request_fingerprint") != fingerprint
    ):
        return False
    selected = report.get("selected")
    if not isinstance(selected, list) or len(selected) < config.minimum_images:
        return False
    selected_paths = {
        path
        for item in selected
        if isinstance(item, dict)
        and (path := managed_image_path(config, item.get("output"))) is not None
    }
    if len(selected_paths) != len(selected):
        return False
    if set(physical_images(config)) != selected_paths:
        return False
    contact_sheet = Path(str(report.get("contact_sheet", "")))
    if (
        contact_sheet.parent != config.generated
        or not contact_sheet.is_file()
        or sha256(contact_sheet) != report.get("contact_sheet_sha256")
    ):
        return False
    contact_alias = Path(str(report.get("contact_sheet_alias", "")))
    if (
        contact_alias.parent != config.generated
        or not contact_alias.is_file()
        or sha256(contact_alias) != report.get("contact_sheet_sha256")
    ):
        return False
    for item in selected:
        if not isinstance(item, dict):
            return False
        output = managed_image_path(config, item.get("output"))
        if (
            output is None
            or not output.is_file()
            or sha256(output) != item.get("output_sha256")
        ):
            return False
    return True


def preparation_command(
    config: Config,
    source: Path,
    fingerprint: str,
) -> list[str]:
    settings = config.preparation
    helper = Path(__file__).with_name("prepare_dataset.py")
    command = [
        str(config.tool_python),
        str(helper),
        "--source",
        str(source),
        "--output",
        str(config.images),
        "--report",
        str(config.generated / "preparation-report.json"),
        "--contact-sheet",
        str(config.generated / "preparation-contact-sheet.jpg"),
        "--request-fingerprint",
        fingerprint,
        "--source-manifest",
        str(config.generated / "preparation-source-manifest.json"),
        "--project-name",
        config.name,
        "--target-images",
        str(integer(settings, "target_images", 30)),
        "--minimum-images",
        str(config.minimum_images),
        "--maximum-source-images",
        str(integer(settings, "maximum_source_images", 500)),
        "--maximum-source-pixels",
        str(integer(settings, "maximum_source_pixels", 64_000_000)),
        "--minimum-edge",
        str(integer(settings, "minimum_edge", 512)),
        "--maximum-edge",
        str(integer(settings, "maximum_edge", 2048)),
        "--jpeg-quality",
        str(integer(settings, "jpeg_quality", 95)),
        "--minimum-blur",
        str(number(settings, "minimum_blur", 60.0)),
        "--minimum-luminance",
        str(number(settings, "minimum_luminance", 25.0)),
        "--maximum-luminance",
        str(number(settings, "maximum_luminance", 235.0)),
        "--maximum-clipped-fraction",
        str(number(settings, "maximum_clipped_fraction", 0.35)),
        "--minimum-detection-score",
        str(number(settings, "minimum_detection_score", 0.45)),
        "--secondary-face-area-ratio",
        str(number(settings, "secondary_face_area_ratio", 0.20)),
        "--maximum-faces",
        str(integer(settings, "maximum_faces", 1)),
        "--minimum-face-edge",
        str(integer(settings, "minimum_face_edge", 40)),
        "--minimum-identity-similarity",
        str(number(settings, "minimum_identity_similarity", 0.30)),
        "--maximum-perceptual-distance",
        str(integer(settings, "maximum_perceptual_distance", 4)),
        "--portrait-face-fraction",
        str(number(settings, "portrait_face_fraction", 0.28)),
        "--half-body-face-fraction",
        str(number(settings, "half_body_face_fraction", 0.10)),
        "--portrait-share",
        str(number(settings, "portrait_share", 0.25)),
        "--half-body-share",
        str(number(settings, "half_body_share", 0.40)),
        "--full-body-share",
        str(number(settings, "full_body_share", 0.35)),
        "--maximum-derived-portraits",
        str(integer(settings, "maximum_derived_portraits", 4)),
        "--minimum-derived-edge",
        str(integer(settings, "minimum_derived_edge", 512)),
        "--derived-portrait-face-fraction",
        str(number(settings, "derived_portrait_face_fraction", 0.32)),
    ]
    if boolean(settings, "recursive", True):
        command.append("--recursive")
    return command


def prepare_dataset(
    config: Config,
    *,
    source: Path | None,
    force: bool,
    dry_run: bool,
) -> dict[str, Any] | None:
    if (
        source is not None
        and source.expanduser().resolve() != config.source_images
    ):
        raise PipelineError(
            "--source must match [preparation].source_directory; update the "
            "configuration for a persistent source change"
        )
    source = config.source_images
    if not boolean(config.preparation, "enabled", True):
        raise PipelineError("automated preparation is disabled in [preparation]")
    current_report = load_preparation_report(
        config.generated / "preparation-report.json"
    )
    interrupted_report = load_preparation_report(
        pending_preparation_report(config)
    )
    owned = report_owned_images(config, current_report) | report_owned_images(
        config,
        interrupted_report,
    )
    unmanaged = [
        image
        for image in physical_images(config)
        if image not in owned
    ]
    if unmanaged:
        sample = ", ".join(path.name for path in unmanaged[:3])
        raise PipelineError(
            "automated and manually curated datasets cannot be mixed; "
            f"move unmanaged files out of {config.images} first ({sample})"
        )
    if not dry_run:
        if not config.tool_python.is_file():
            raise PipelineError("Fizgig environment is missing; run setup first")
        if git_output(config.tool_root, "rev-parse", "HEAD") != config.tool_revision:
            raise PipelineError(
                f"Fizgig checkout is not pinned to {config.tool_revision}"
            )
    face_identity = ensure_face_model_identity(config, dry_run=dry_run)
    fingerprint, found, source_manifest = preparation_snapshot(
        config,
        source,
        face_identity=face_identity,
    )
    if not found:
        raise PipelineError(f"no supported raw images found in {source}")
    if preparation_is_current(config, fingerprint) and not force and not dry_run:
        print("Prepared dataset is current; CPU analysis is unchanged.")
        return json.loads(
            (config.generated / "preparation-report.json").read_text(encoding="utf-8")
        )
    if not dry_run:
        atomic_json(
            config.generated / "preparation-source-manifest.json",
            source_manifest,
        )
    command = preparation_command(config, source, fingerprint)
    run_command(
        command,
        cwd=Path(__file__).parent,
        log_path=None if dry_run else config.workspace / "logs" / "prepare.log",
        dry_run=dry_run,
    )
    if dry_run:
        return None
    final_fingerprint, _, _ = preparation_snapshot(config, source)
    if final_fingerprint != fingerprint:
        raise PipelineError(
            "raw sources changed during preparation; rerun before captioning or training"
        )
    report_path = config.generated / "preparation-report.json"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise PipelineError("dataset preparer did not write a valid report") from exc
    if report.get("status") != "complete":
        raise PipelineError(
            f"dataset preparation failed: {report.get('error', 'unknown error')}"
        )
    if not preparation_is_current(config, fingerprint):
        raise PipelineError(
            "prepared outputs do not match the completed preparation manifest"
        )
    return report


def automatic_preparation_required(config: Config) -> bool:
    if not boolean(config.preparation, "enabled", True):
        return False
    if raw_images(config):
        return True
    raise PipelineError(
        f"automated preparation is enabled but {config.source_images} has no raw images"
    )


def caption_path(image: Path) -> Path:
    return image.with_suffix(".txt")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def face_model_directory() -> Path:
    root = Path(
        os.environ.get(
            "IMAGO_INSIGHTFACE_ROOT",
            str(Path.home() / ".insightface"),
        )
    ).expanduser()
    return root.resolve() / "models" / FACE_MODEL_NAME


def face_model_identity() -> dict[str, Any]:
    directory = face_model_directory()
    files = []
    if directory.is_dir():
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                files.append(
                    {
                        "path": str(path.relative_to(directory)),
                        "size": path.stat().st_size,
                        "sha256": sha256(path),
                    }
                )
    return {
        "name": FACE_MODEL_NAME,
        "files": files,
    }


def ensure_face_model_identity(config: Config, *, dry_run: bool) -> dict[str, Any]:
    identity = face_model_identity()
    if dry_run:
        return identity
    helper = Path(__file__).with_name("prepare_dataset.py")
    try:
        output = subprocess.check_output(
            [str(config.tool_python), str(helper), "--print-face-model-identity"],
            text=True,
            stderr=subprocess.STDOUT,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "output", None)
        suffix = f": {str(detail).strip()}" if detail else ""
        raise PipelineError(f"could not initialize the InsightFace model{suffix}") from exc
    marker = next(
        (
            line.removeprefix(FACE_MODEL_IDENTITY_PREFIX)
            for line in reversed(output.splitlines())
            if line.startswith(FACE_MODEL_IDENTITY_PREFIX)
        ),
        None,
    )
    if marker is None:
        raise PipelineError("InsightFace helper did not report its model identity")
    try:
        reported = json.loads(marker)
    except json.JSONDecodeError as exc:
        raise PipelineError("InsightFace helper reported an invalid model identity") from exc
    current = face_model_identity()
    if reported != current or not current["files"]:
        raise PipelineError("InsightFace model identity is empty or changed during inspection")
    return current


def dataset_report(config: Config, *, require_captions: bool) -> dict[str, Any]:
    found = images(config)
    errors: list[str] = []
    warnings: list[str] = []
    incompatible = incompatible_manual_images(config)
    if incompatible:
        errors.append(
            f"{len(incompatible)} manual images use suffixes the pinned Fizgig "
            f"loader will ignore; first: {incompatible[0].name}"
        )
    missing: list[str] = []
    trigger_missing: list[str] = []
    trigger_only = 0
    hashes: dict[str, list[str]] = {}
    stems: dict[str, list[str]] = {}

    if len(found) < config.minimum_images:
        errors.append(
            f"dataset has {len(found)} images; at least {config.minimum_images} are required"
        )
    elif len(found) < config.recommended_images:
        warnings.append(
            f"dataset has {len(found)} images; {config.recommended_images}+ is recommended"
        )
    if len(found) > config.maximum_images:
        errors.append(
            f"dataset has {len(found)} images; configured maximum is {config.maximum_images}"
        )

    for image in found:
        hashes.setdefault(sha256(image), []).append(image.name)
        stems.setdefault(image.stem.casefold(), []).append(image.name)
        sidecar = caption_path(image)
        if not sidecar.is_file():
            missing.append(image.name)
            continue
        text = sidecar.read_text(encoding="utf-8").strip()
        if not text:
            missing.append(image.name)
            continue
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if any(
            not line.casefold().startswith(config.trigger.casefold())
            for line in lines
        ):
            trigger_missing.append(image.name)
        if all(
            line.strip(" ,.;").casefold() == config.trigger.casefold()
            for line in lines
        ):
            trigger_only += 1

    duplicates = [names for names in hashes.values() if len(names) > 1]
    duplicate_stems = [names for names in stems.values() if len(names) > 1]
    if duplicates:
        errors.append(
            "duplicate image content: "
            + "; ".join(", ".join(group) for group in duplicates)
        )
    if duplicate_stems:
        errors.append(
            "image basenames collide in Fizgig's cache: "
            + "; ".join(", ".join(group) for group in duplicate_stems)
        )
    if require_captions and missing:
        errors.append(f"{len(missing)} images have no non-empty .txt caption")
    if require_captions and trigger_missing:
        errors.append(f"{len(trigger_missing)} captions do not start with the trigger")
    if found and trigger_only > len(found) // 2:
        warnings.append(
            "more than half of captions contain only the trigger; descriptive captions "
            "usually generalize better"
        )
    return {
        "images": len(found),
        "missing_captions": missing,
        "trigger_missing": trigger_missing,
        "duplicates": duplicates,
        "duplicate_stems": duplicate_stems,
        "warnings": warnings,
        "errors": errors,
    }


def safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            raw_length = handle.read(8)
            if len(raw_length) != 8:
                raise PipelineError(f"not a safetensors file: {path}")
            length = struct.unpack("<Q", raw_length)[0]
            if length < 2 or length > 100 * 1024 * 1024 or 8 + length > size:
                raise PipelineError(f"invalid safetensors header length in {path}")
            header = json.loads(handle.read(length))
    except FileNotFoundError as exc:
        raise PipelineError(f"missing file: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise PipelineError(f"cannot read safetensors header from {path}: {exc}") from exc
    if not isinstance(header, dict):
        raise PipelineError(f"invalid safetensors header object in {path}")
    return header, 8 + length


def tensor_entry(header: dict[str, Any], key: str) -> dict[str, Any] | None:
    value = header.get(key)
    return value if isinstance(value, dict) else None


def scalar_value(path: Path, entry: dict[str, Any], data_start: int) -> float:
    shape = entry.get("shape")
    offsets = entry.get("data_offsets")
    dtype = entry.get("dtype")
    if (
        shape != []
        or not isinstance(offsets, list)
        or len(offsets) != 2
        or any(isinstance(value, bool) or not isinstance(value, int) for value in offsets)
        or offsets[0] < 0
        or offsets[1] < offsets[0]
        or data_start + offsets[1] > path.stat().st_size
    ):
        raise PipelineError(f"alpha tensor in {path} is not scalar")
    size = offsets[1] - offsets[0]
    with path.open("rb") as handle:
        handle.seek(data_start + offsets[0])
        raw = handle.read(size)
    if dtype == "F32" and len(raw) == 4:
        return struct.unpack("<f", raw)[0]
    if dtype == "F64" and len(raw) == 8:
        return struct.unpack("<d", raw)[0]
    if dtype == "F16" and len(raw) == 2:
        return struct.unpack("<e", raw)[0]
    if dtype == "BF16" and len(raw) == 2:
        bits = struct.unpack("<H", raw)[0] << 16
        return struct.unpack("<f", struct.pack("<I", bits))[0]
    raise PipelineError(f"unsupported alpha dtype {dtype!r} in {path}")


def validate_float_tensor(
    path: Path,
    name: str,
    entry: dict[str, Any],
    data_start: int,
) -> int:
    dtype = entry.get("dtype")
    shape = entry.get("shape")
    offsets = entry.get("data_offsets")
    if dtype not in FLOAT_DTYPES:
        raise PipelineError(f"{name} uses unsupported dtype {dtype!r}")
    if (
        not isinstance(shape, list)
        or not shape
        or any(isinstance(item, bool) or not isinstance(item, int) or item < 1 for item in shape)
    ):
        raise PipelineError(f"{name} has an invalid shape")
    if (
        not isinstance(offsets, list)
        or len(offsets) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in offsets)
    ):
        raise PipelineError(f"{name} has invalid data offsets")
    typecode, element_bytes, exponent_mask = FLOAT_DTYPES[dtype]
    expected = math.prod(shape) * element_bytes
    if offsets[0] < 0 or offsets[1] - offsets[0] != expected:
        raise PipelineError(f"{name} tensor byte count does not match its shape")
    if data_start + offsets[1] > path.stat().st_size:
        raise PipelineError(f"{name} tensor extends beyond the end of {path}")

    remaining = expected
    with path.open("rb") as handle:
        handle.seek(data_start + offsets[0])
        while remaining:
            raw = handle.read(min(16 * 1024 * 1024, remaining))
            if not raw:
                raise PipelineError(f"{name} tensor is truncated")
            values = array.array(typecode)
            values.frombytes(raw)
            if sys.byteorder != "little":
                values.byteswap()
            if any(value & exponent_mask == exponent_mask for value in values):
                raise PipelineError(f"{name} contains NaN or infinity")
            remaining -= len(raw)
    return expected


def config_value(values: dict[str, Any], path: str) -> Any:
    """The value at dotted ``path`` of nested configuration ``values``."""
    value: Any = values
    for part in path.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    return value


def verify_lokr(
    adapter: Path,
    base_model: Path | None,
    profile: dict[str, Any],
    trainer: str,
    *,
    expected_modules: int | None = None,
    require_unit_alpha: bool = True,
    expected_factor: int | None = None,
    expected_alpha: float | None = None,
) -> dict[str, Any]:
    """Verify ``adapter`` as the LoKR output of ``trainer`` for the family of
    training ``profile``: module layout, finite weights, alpha, factor, the
    trainer's metadata and, given ``base_model``, the base tensor shapes."""
    entry = profile["trainers"][trainer]
    settings = entry["settings"]
    module_prefix = profile["adapter"]["module_prefix"]
    if expected_modules is None:
        expected_modules = settings["modules"]
    header, data_start = safetensors_header(adapter)
    metadata = header.get("__metadata__")
    if not isinstance(metadata, dict):
        metadata = {}
    groups: dict[str, dict[str, dict[str, Any]]] = {}
    unsupported: list[str] = []
    unexpected: list[str] = []
    for key, value in header.items():
        if key == "__metadata__" or not isinstance(value, dict):
            continue
        matched = False
        for suffix in (".lokr_w1", ".lokr_w2", ".alpha"):
            if key.endswith(suffix):
                groups.setdefault(key[: -len(suffix)], {})[suffix[1:]] = value
                matched = True
                break
        if not matched and ".lokr_" in key:
            unsupported.append(key)
        elif not matched:
            unexpected.append(key)
    if unsupported:
        raise PipelineError(
            "adapter contains decomposed/unsupported LoKR tensors: "
            + ", ".join(unsupported[:5])
        )
    if unexpected:
        raise PipelineError(
            "adapter contains unexpected non-LoKR tensors: "
            + ", ".join(unexpected[:5])
        )
    if len(groups) != expected_modules:
        raise PipelineError(
            f"adapter contains {len(groups)} LoKR modules; expected {expected_modules}"
        )

    base_header: dict[str, Any] | None = None
    if base_model is not None:
        base_header, _ = safetensors_header(base_model)
    shape_matches = 0
    scanned_bytes = 0
    missing_base: list[str] = []
    for module, tensors in groups.items():
        if not module.startswith(module_prefix):
            raise PipelineError(
                f"LoKR module name does not start with {module_prefix!r}: {module}"
            )
        if set(tensors) != {"lokr_w1", "lokr_w2", "alpha"}:
            raise PipelineError(f"incomplete LoKR tensor pair: {module}")
        shape1 = tensors["lokr_w1"].get("shape")
        shape2 = tensors["lokr_w2"].get("shape")
        if (
            not isinstance(shape1, list)
            or not isinstance(shape2, list)
            or len(shape1) != 2
            or len(shape2) != 2
        ):
            raise PipelineError(f"LoKR matrices must be two-dimensional: {module}")
        scanned_bytes += validate_float_tensor(
            adapter,
            f"{module}.lokr_w1",
            tensors["lokr_w1"],
            data_start,
        )
        scanned_bytes += validate_float_tensor(
            adapter,
            f"{module}.lokr_w2",
            tensors["lokr_w2"],
            data_start,
        )
        alpha = scalar_value(adapter, tensors["alpha"], data_start)
        if require_unit_alpha and not math.isclose(
            alpha,
            1.0,
            rel_tol=0.0,
            abs_tol=1e-3,
        ):
            raise PipelineError(
                f"{module} has alpha {alpha:g}; imago-compatible Fizgig "
                "full-matrix LoKR output must use alpha 1"
            )
        if expected_alpha is not None and not math.isclose(
            alpha,
            expected_alpha,
            rel_tol=0.002,
            abs_tol=1e-3,
        ):
            raise PipelineError(
                f"{module} has alpha {alpha:g}; expected {expected_alpha:g}"
            )
        if base_header is not None:
            target = module.removeprefix(module_prefix)
            candidates = (
                f"model.diffusion_model.{target}.weight",
                f"model.diffusion_model.{target}",
                f"diffusion_model.{target}.weight",
                f"diffusion_model.{target}",
                f"{target}.weight",
                target,
            )
            base_entry = next(
                (tensor_entry(base_header, candidate) for candidate in candidates
                 if tensor_entry(base_header, candidate) is not None),
                None,
            )
            if base_entry is None:
                missing_base.append(module)
                continue
            expected = [shape1[0] * shape2[0], shape1[1] * shape2[1]]
            if base_entry.get("shape") != expected:
                raise PipelineError(
                    f"{module} produces {expected}, but base tensor is "
                    f"{base_entry.get('shape')}"
                )
            shape_matches += 1
    if base_header is not None and missing_base:
        raise PipelineError(
            f"{len(missing_base)} LoKR modules have no matching base tensor; "
            f"first: {missing_base[0]}"
        )
    report = {
        "adapter": str(adapter),
        "sha256": sha256(adapter),
        "size_bytes": adapter.stat().st_size,
        "modules": len(groups),
        "base_shape_matches": shape_matches,
        "finite_weight_bytes": scanned_bytes,
        "verified_at": now(),
    }
    if trainer == "fizgig":
        report.update(
            {
                "architecture": metadata.get("ss_architecture"),
                "network": metadata.get("ss_network_module"),
                "lokr_factor": metadata.get("ss_lokr_factor"),
            }
        )
        architecture = settings["architecture"]
        if metadata.get("ss_architecture") != architecture:
            raise PipelineError(
                f"adapter architecture is {metadata.get('ss_architecture')!r}, "
                f"not {architecture}"
            )
        if "lokr" not in str(metadata.get("ss_network_module", "")).lower():
            raise PipelineError("adapter metadata does not identify a LoKR network")
        factor_value = metadata.get("ss_lokr_factor", "0")
    elif trainer == "onetrainer":
        checkout = entry["checkout"]
        architecture = settings["metadata"]["architecture"]
        if metadata.get("modelspec.architecture") != architecture:
            raise PipelineError(f"OneTrainer adapter metadata is not {architecture}")
        if metadata.get("ot_revision") != checkout["revision"][:8]:
            raise PipelineError(
                "OneTrainer adapter was not produced by the pinned fork"
            )
        if "branch" in checkout and metadata.get("ot_branch") != checkout["branch"]:
            raise PipelineError("OneTrainer adapter has an unexpected branch identity")
        try:
            ot_config = json.loads(str(metadata["ot_config"]))
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise PipelineError("OneTrainer adapter has invalid ot_config metadata") from exc
        if not isinstance(ot_config, dict):
            raise PipelineError("OneTrainer adapter has invalid ot_config metadata")
        mismatches = [
            key.split(".", 1)[0]
            for key in settings["metadata"]["config_keys"]
            if config_value(ot_config, key) != config_value(settings["config"], key)
        ]
        if mismatches:
            raise PipelineError(
                "OneTrainer adapter metadata does not match the pinned recipe: "
                + ", ".join(mismatches)
            )
        factor_value = ot_config.get("lokr_decompose_factor", 0)
        report.update(
            {
                "architecture": metadata.get("modelspec.architecture"),
                "network": "LOKR",
                "lokr_factor": factor_value,
                "onetrainer_revision": metadata.get("ot_revision"),
            }
        )
    else:
        raise PipelineError(f"unknown trainer: {trainer}")
    try:
        actual_factor = int(factor_value)
        if actual_factor < 1:
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise PipelineError("adapter metadata has no valid LoKR factor") from exc
    if expected_factor is not None and actual_factor != expected_factor:
        raise PipelineError(
            f"adapter LoKR factor is {actual_factor}, expected {expected_factor}"
        )
    return report


def verify_onetrainer_lokr(profile: dict[str, Any], adapter: Path) -> dict[str, Any]:
    recipe = profile["trainers"]["onetrainer"]["settings"]["config"]
    return verify_lokr(
        adapter,
        None,
        profile,
        "onetrainer",
        require_unit_alpha=False,
        expected_factor=recipe["lokr_decompose_factor"],
        expected_alpha=recipe["lora_alpha"],
    )


def verify_trained_adapter(config: Config) -> dict[str, Any]:
    """Verify the project's final adapter against its trainer's contract."""
    if config.backend == "onetrainer":
        return verify_onetrainer_lokr(config.profile, config.final_lokr)
    return verify_lokr(
        config.final_lokr,
        config.models[config.fizgig_model("dit")],
        config.profile,
        "fizgig",
        expected_factor=integer(
            config.training, "lokr_factor", config.defaults["lokr_factor"]
        ),
    )


def write_dataset_config(config: Config) -> None:
    prepared = active_prepared_images(config)
    if boolean(config.preparation, "enabled", True) and prepared is None:
        raise PipelineError(
            "automated preparation is enabled but no complete manifest is active"
        )
    if prepared is not None and set(physical_images(config)) != set(prepared):
        raise PipelineError(
            "physical image directory does not exactly match the active "
            "preparation manifest"
        )
    if prepared is not None:
        fingerprint, found = preparation_fingerprint(
            config,
            config.source_images,
        )
        if not found or not preparation_is_current(config, fingerprint):
            raise PipelineError(
                "active preparation manifest does not match the current raw sources"
            )
    incompatible = incompatible_manual_images(config)
    if incompatible:
        raise PipelineError(
            f"manual image suffix is not supported exactly by pinned Fizgig: "
            f"{incompatible[0].name}"
        )
    text = f"""[general]
resolution = [{config.resolution[0]}, {config.resolution[1]}]
caption_extension = ".txt"
batch_size = {config.batch_size}
num_repeats = {config.num_repeats}
enable_bucket = true
bucket_no_upscale = true

[[datasets]]
image_directory = {toml_string(config.images)}
cache_directory = {toml_string(config.cache)}
"""
    atomic_write(config.dataset_config, text)


def file_identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def model_contract(config: Config, key: str) -> dict[str, Any]:
    """The configured path and pinned identity of training model ``key``."""
    spec = config.model_specs[key]
    return {
        "path": str(config.models[key]),
        "size": spec["size"],
        "sha256": spec["sha256"],
        "revision": spec["revision"],
        "remote_path": spec["remote_path"],
    }


def fizgig_architecture(config: Config) -> str:
    return config.profile["trainers"]["fizgig"]["settings"]["architecture"]


def cache_inputs(config: Config) -> dict[str, Any]:
    return {
        "schema": 1,
        "architecture": fizgig_architecture(config),
        "resolution": list(config.resolution),
        "vae": model_contract(config, config.fizgig_model("vae")),
        "text_encoder": model_contract(config, config.fizgig_model("text_encoder")),
        "items": {
            image.name: {
                "stem": image.stem,
                "image_sha256": sha256(image),
                "caption_sha256": sha256(caption_path(image)),
            }
            for image in images(config)
        },
    }


def invalidate_stale_caches(
    config: Config,
    current: dict[str, Any],
    *,
    dry_run: bool,
) -> list[Path]:
    manifest_path = config.generated / "cache-inputs.json"
    try:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        previous = {}
    previous_items = previous.get("items")
    if not isinstance(previous_items, dict):
        previous_items = {}
    current_items = current["items"]
    invalidate_all_latents = (
        previous.get("schema") != current["schema"]
        or previous.get("architecture") != current["architecture"]
        or previous.get("resolution") != current["resolution"]
        or previous.get("vae") != current["vae"]
    )
    invalidate_all_text = (
        previous.get("schema") != current["schema"]
        or previous.get("architecture") != current["architecture"]
        or previous.get("text_encoder") != current["text_encoder"]
    )
    targets: set[Path] = set()
    # Fizgig names caches after the stem and its architecture.
    architecture = current["architecture"]
    for name, item in current_items.items():
        old = previous_items.get(name)
        image_changed = (
            not isinstance(old, dict)
            or old.get("image_sha256") != item["image_sha256"]
        )
        caption_changed = (
            not isinstance(old, dict)
            or old.get("caption_sha256") != item["caption_sha256"]
        )
        stem = item["stem"]
        if invalidate_all_latents or image_changed:
            if config.cache.is_dir():
                pattern = re.compile(
                    rf"{re.escape(stem)}_[0-9]+x[0-9]+_{re.escape(architecture)}\.safetensors"
                )
                targets.update(
                    path
                    for path in config.cache.iterdir()
                    if path.is_file() and pattern.fullmatch(path.name)
                )
        if invalidate_all_text or caption_changed:
            targets.add(config.cache / f"{stem}_{architecture}_te.safetensors")
    existing = sorted(path for path in targets if path.is_file())
    for path in existing:
        print(f"{'Would invalidate' if dry_run else 'Invalidating'} stale cache: {path}")
        if not dry_run:
            path.unlink()
    return existing


def run_command(
    command: list[str],
    *,
    cwd: Path,
    log_path: Path | None = None,
    dry_run: bool = False,
    line_callback: Callable[[str], None] | None = None,
    env: dict[str, str] | None = None,
) -> bool:
    print("+ " + " ".join(json.dumps(part) if " " in part else part for part in command))
    if dry_run:
        return False
    if log_path is None:
        subprocess.run(command, cwd=cwd, check=True, env=env)
        return False
    paused = False
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n[{now()}] $ {' '.join(command)}\n")
        process = subprocess.Popen(
            command,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        assert process.stdout is not None
        try:
            for line in process.stdout:
                print(line, end="")
                log.write(line)
                if line_callback is not None:
                    line_callback(line.rstrip("\r\n"))
                if "[pause] state saved" in line and "exiting" in line:
                    paused = True
        except KeyboardInterrupt:
            if process.poll() is None:
                try:
                    process.send_signal(signal.SIGINT)
                except ProcessLookupError:
                    pass
            try:
                process.wait(timeout=1800)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
        except BaseException:
            if process.poll() is None:
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
        finally:
            process.stdout.close()
        return_code = process.wait()
    if return_code:
        raise PipelineError(
            f"command exited with {return_code}; see {log_path}"
        )
    return paused


def git_output(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), *args],
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()


def ensure_pinned_checkout(
    root: Path,
    repository: str,
    revision: str,
    *,
    label: str,
    dry_run: bool,
) -> None:
    if not root.exists():
        if not dry_run:
            root.parent.mkdir(parents=True, exist_ok=True)
        run_command(
            [
                "git",
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                repository,
                str(root),
            ],
            cwd=root.parent,
            dry_run=dry_run,
        )
        run_command(
            ["git", "-C", str(root), "checkout", "--detach", revision],
            cwd=root.parent,
            dry_run=dry_run,
        )
        return
    if not (root / ".git").is_dir():
        raise PipelineError(f"{label} root exists but is not a Git checkout: {root}")
    if git_output(root, "rev-parse", "HEAD") != revision:
        raise PipelineError(
            f"{label} checkout is not pinned to {revision}; use a separate root "
            "or move it to the configured revision"
        )
    origin = git_output(root, "remote", "get-url", "origin").rstrip("/")
    accepted = {
        repository.rstrip("/"),
        repository.removesuffix(".git").rstrip("/"),
    }
    if repository.startswith("https://github.com/"):
        slug = repository.removeprefix("https://github.com/").removesuffix(".git")
        accepted.add(f"git@github.com:{slug}.git")
    if origin not in accepted:
        raise PipelineError(f"unexpected {label} origin: {origin}")
    dirty = git_output(root, "status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise PipelineError(
            f"{label} has modified tracked files; restore the pinned checkout before "
            "executing it"
        )


def onetrainer_dependencies(config: Config) -> list[dict[str, str]]:
    """Editable dependencies the pinned OneTrainer checkout installs."""
    return config.onetrainer_trainer["settings"]["dependencies"]


def bootstrap_onetrainer(config: Config, *, dry_run: bool) -> None:
    checkout = config.onetrainer_trainer["checkout"]
    ensure_pinned_checkout(
        config.onetrainer_root,
        checkout["repository"],
        checkout["revision"],
        label="OneTrainer",
        dry_run=dry_run,
    )
    # The fork records its local branch in adapter metadata.
    expected_branch = checkout.get("branch")
    branch = (
        ""
        if dry_run and not config.onetrainer_root.exists()
        else git_output(config.onetrainer_root, "branch", "--show-current")
    )
    if expected_branch and branch != expected_branch:
        run_command(
            [
                "git",
                "-C",
                str(config.onetrainer_root),
                "checkout",
                "-B",
                expected_branch,
                checkout["revision"],
            ],
            cwd=config.onetrainer_root.parent,
            dry_run=dry_run,
        )
    abbreviation = (
        ""
        if dry_run and not config.onetrainer_root.exists()
        else subprocess.run(
            [
                "git",
                "-C",
                str(config.onetrainer_root),
                "config",
                "--get",
                "core.abbrev",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        ).stdout.strip()
    )
    if abbreviation != "8":
        run_command(
            [
                "git",
                "-C",
                str(config.onetrainer_root),
                "config",
                "core.abbrev",
                "8",
            ],
            cwd=config.onetrainer_root.parent,
            dry_run=dry_run,
        )
    for dependency in onetrainer_dependencies(config):
        ensure_pinned_checkout(
            config.onetrainer_root / "src" / dependency["name"],
            dependency["repository"],
            dependency["revision"],
            label=f"OneTrainer dependency {dependency['name']}",
            dry_run=dry_run,
        )
    if not config.onetrainer_python.is_file():
        run_command(
            ["bash", "./install.sh"],
            cwd=config.onetrainer_root,
            log_path=config.workspace / "logs" / "bootstrap-onetrainer.log",
            dry_run=dry_run,
            env={
                **os.environ,
                "OT_PREFER_VENV": "true",
                "OT_PYTHON_CMD": sys.executable,
            },
        )


def bootstrap(config: Config, *, dry_run: bool) -> None:
    ensure_pinned_checkout(
        config.tool_root,
        config.tool_repository,
        config.tool_revision,
        label="Fizgig",
        dry_run=dry_run,
    )
    if not config.tool_python.is_file():
        run_command(
            [sys.executable, "install_fizgig.py"],
            cwd=config.tool_root,
            log_path=config.workspace / "logs" / "bootstrap.log",
            dry_run=dry_run,
        )
    if config.backend == "onetrainer":
        bootstrap_onetrainer(config, dry_run=dry_run)


def fetch_models(config: Config, *, dry_run: bool) -> None:
    if not config.tool_python.is_file() and not dry_run:
        raise PipelineError("Fizgig is not installed; run setup first")
    if not dry_run:
        config.models_directory.mkdir(parents=True, exist_ok=True)
    helper = Path(__file__).with_name("fetch_models.py")
    run_command(
        [
            sys.executable if dry_run else str(config.tool_python),
            str(helper),
            "--models-dir",
            str(config.models_directory),
            "--manifest",
            str(config.generated / "model-verification.json"),
            "--family",
            config.family,
            *(
                ["--key", config.caption_model]
                if config.backend == "onetrainer"
                else []
            ),
            *(["--dry-run"] if dry_run else []),
        ],
        cwd=helper.parent,
        log_path=None if dry_run else config.workspace / "logs" / "models.log",
        dry_run=False,
    )
    if config.backend == "onetrainer":
        base_model = config.onetrainer_trainer["settings"]["base_model"]
        script = (
            "import json,sys\n"
            "from pathlib import Path\n"
            "from huggingface_hub import snapshot_download\n"
            "repo,revision,destination=sys.argv[1:]\n"
            "snapshot_download(repo_id=repo,revision=revision,local_dir=destination)\n"
            "root=Path(destination)\n"
            "files=[p for p in root.rglob('*') if p.is_file() and '.cache' not in p.parts "
            "and p.name != '.imago-source.json']\n"
            "manifest={'schema':1,'repository':repo,'revision':revision,"
            "'files':{str(p.relative_to(root)):{'size':p.stat().st_size} for p in files}}\n"
            "(root/'.imago-source.json').write_text(json.dumps(manifest,indent=2)+'\\n')\n"
        )
        run_command(
            [
                str(config.onetrainer_python),
                "-c",
                script,
                base_model["repository"],
                base_model["revision"],
                str(config.onetrainer_base_model),
            ],
            cwd=config.onetrainer_root,
            log_path=None if dry_run else config.workspace / "logs" / "base-model.log",
            dry_run=dry_run,
            env={
                **os.environ,
                "HF_HUB_DISABLE_XET": os.environ.get("HF_HUB_DISABLE_XET", "1"),
            },
        )
    if not dry_run:
        errors = verify_models(config)
        if config.backend == "onetrainer":
            errors.extend(verify_onetrainer_base_model(config))
        if errors:
            raise PipelineError("\n".join(errors))


def verify_onetrainer_base_model(config: Config) -> list[str]:
    root = config.onetrainer_base_model
    base_model = config.onetrainer_trainer["settings"]["base_model"]
    if not root.is_dir():
        return [f"OneTrainer base model is missing: {root}"]
    required = tuple(root / name for name in base_model["files"])
    errors = [f"OneTrainer base model file is missing: {path}" for path in required if not path.is_file()]
    weights = [
        path
        for path in root.rglob("*.safetensors")
        if ".cache" not in path.parts and path.stat().st_size > 0
    ]
    if not weights:
        errors.append(f"OneTrainer base model has no safetensors weights: {root}")
    source = root / ".imago-source.json"
    if source.is_file():
        try:
            manifest = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"invalid OneTrainer base model source manifest: {exc}")
        else:
            if manifest.get("repository") != base_model["repository"]:
                errors.append(
                    "OneTrainer base model source repository does not match "
                    f"{base_model['repository']}"
                )
            if manifest.get("revision") != base_model["revision"]:
                errors.append(
                    f"OneTrainer base model revision is not pinned to {base_model['revision']}"
                )
            recorded_files = manifest.get("files")
            if not isinstance(recorded_files, dict):
                errors.append("OneTrainer base model source manifest has no file list")
            else:
                for relative, identity in recorded_files.items():
                    candidate = root / str(relative)
                    if (
                        not isinstance(identity, dict)
                        or not candidate.is_file()
                        or candidate.stat().st_size != identity.get("size")
                    ):
                        errors.append(
                            f"OneTrainer base model file changed or is missing: {candidate}"
                        )
                        break
    return errors


def gpu_report() -> dict[str, Any]:
    try:
        line = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.STDOUT,
        ).splitlines()[0]
        name, total, free = (part.strip() for part in line.split(",", 2))
        return {
            "name": name,
            "total_gib": int(total) / 1024,
            "free_gib": int(free) / 1024,
        }
    except (FileNotFoundError, subprocess.CalledProcessError, IndexError, ValueError):
        return {"name": None, "total_gib": 0.0, "free_gib": 0.0}


def production_service_state() -> str | None:
    try:
        result = subprocess.run(
            ["systemctl", "is-active", "imago.service"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    state = result.stdout.strip()
    return state if state and state != "unknown" else None


def accelerator_report(config: Config, *, enforce_availability: bool) -> dict[str, Any]:
    errors: list[str] = []
    gpu = gpu_report()
    service_state = production_service_state()
    minimum_free = number(
        config.training, "minimum_free_vram_gib", config.defaults["minimum_free_vram_gib"]
    )
    if not gpu["name"]:
        errors.append("NVIDIA GPU is not visible")
    elif enforce_availability and gpu["free_gib"] < minimum_free:
        errors.append(
            f"only {gpu['free_gib']:.1f} GiB VRAM is free; configured minimum is "
            f"{minimum_free:.1f} GiB. Finish or stop inference workloads first"
        )
    if enforce_availability and service_state in {"active", "activating", "reloading"}:
        errors.append(
            f"imago.service is {service_state}; stop it deliberately before training "
            "so queued inference cannot contend for the GPU"
        )
    return {
        "errors": errors,
        "gpu": gpu,
        "production_service": service_state,
    }


def storage_report(config: Config) -> dict[str, Any]:
    path = config.workspace
    while not path.exists() and path != path.parent:
        path = path.parent
    usage = shutil.disk_usage(path)
    free_gib = usage.free / (1024**3)
    minimum_free = number(
        config.training, "minimum_free_disk_gib", config.defaults["minimum_free_disk_gib"]
    )
    errors = []
    if free_gib < minimum_free:
        errors.append(
            f"only {free_gib:.1f} GiB is free on the training filesystem at {path}; "
            f"configured minimum is {minimum_free:.1f} GiB"
        )
    return {
        "errors": errors,
        "path": str(path),
        "total_gib": usage.total / (1024**3),
        "free_gib": free_gib,
        "minimum_free_gib": minimum_free,
    }


def check_model_file(path: Path, spec: dict[str, Any]) -> str:
    """SHA-256 of ``path`` once its size and digest match the pinned ``spec``."""
    size = path.stat().st_size
    if size != spec["size"]:
        raise PipelineError(f"expected {spec['size']} bytes, found {size} at {path}")
    print(f"Hashing model for reproducibility: {path}")
    digest = sha256(path)
    if digest != spec["sha256"]:
        raise PipelineError(
            f"SHA-256 mismatch at {path}; expected {spec['sha256']}, found {digest}"
        )
    return digest


def model_record(path: Path, spec: dict[str, Any], digest: str) -> dict[str, Any]:
    """The model-verification entry for the file at ``path`` checked against
    the pinned ``spec``."""
    return {
        "identity": file_identity(path),
        "sha256": digest,
        "repository": spec["repository"],
        "remote_path": spec["remote_path"],
        "revision": spec["revision"],
    }


def trainer_models(config: Config) -> list[str]:
    """Keys of the models the selected trainer and its previews load."""
    if config.backend == "onetrainer":
        return [config.caption_model]
    roles = ["dit", "vae", "text_encoder"]
    if boolean(config.preview, "enabled", True):
        roles.append("preview_adapter")
    return [config.fizgig_model(role) for role in roles]


def verify_models(
    config: Config,
    required: Iterable[str] | None = None,
) -> list[str]:
    manifest_path = config.generated / "model-verification.json"

    if required is None:
        required = trainer_models(config)
    verified: dict[str, Any] = {}
    errors: list[str] = []
    for key in required:
        path = config.models[key]
        try:
            safetensors_header(path)
            digest = check_model_file(path, config.model_specs[key])
        except (OSError, PipelineError) as exc:
            errors.append(f"{key}: {exc}")
            continue
        verified[key] = model_record(path, config.model_specs[key], digest)
    if not errors:
        atomic_json(
            manifest_path,
            {
                "schema": 1,
                "verified_at": now(),
                "models": verified,
            },
        )
    return errors


def validate(
    config: Config,
    *,
    require_tool: bool,
    require_models: bool,
    require_captions: bool,
    require_free_gpu: bool,
    model_keys: Iterable[str] | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    if require_tool:
        if not config.tool_python.is_file():
            errors.append("Fizgig environment is missing; run setup")
        elif not (config.tool_root / ".git").is_dir():
            errors.append("Fizgig tool root is not a Git checkout")
        else:
            try:
                revision = git_output(config.tool_root, "rev-parse", "HEAD")
            except subprocess.CalledProcessError:
                errors.append("cannot read Fizgig revision")
            else:
                if revision != config.tool_revision:
                    errors.append(
                        f"Fizgig is at {revision}, expected {config.tool_revision}"
                    )
                dirty = git_output(
                    config.tool_root,
                    "status",
                    "--porcelain",
                    "--untracked-files=no",
                )
                if dirty:
                    errors.append("Fizgig has modified tracked files")
        if config.backend == "onetrainer":
            checkout = config.onetrainer_trainer["checkout"]
            expected_branch = checkout.get("branch")
            if not config.onetrainer_python.is_file():
                errors.append("OneTrainer environment is missing; run setup")
            elif not (config.onetrainer_root / ".git").is_dir():
                errors.append("OneTrainer root is not a Git checkout")
            else:
                try:
                    revision = git_output(
                        config.onetrainer_root,
                        "rev-parse",
                        "HEAD",
                    )
                except subprocess.CalledProcessError:
                    errors.append("cannot read OneTrainer revision")
                else:
                    if revision != checkout["revision"]:
                        errors.append(
                            f"OneTrainer is at {revision}, expected {checkout['revision']}"
                        )
                    branch = git_output(
                        config.onetrainer_root,
                        "branch",
                        "--show-current",
                    )
                    if expected_branch and branch != expected_branch:
                        errors.append(
                            f"OneTrainer must be on local branch {expected_branch} so "
                            "output metadata identifies the pinned fork"
                        )
                    abbreviation = subprocess.run(
                        [
                            "git",
                            "-C",
                            str(config.onetrainer_root),
                            "config",
                            "--get",
                            "core.abbrev",
                        ],
                        text=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    ).stdout.strip()
                    if abbreviation != "8":
                        errors.append(
                            "OneTrainer Git core.abbrev must be 8 so output revision "
                            "metadata is deterministic"
                        )
                    dirty = git_output(
                        config.onetrainer_root,
                        "status",
                        "--porcelain",
                        "--untracked-files=no",
                    )
                    if dirty:
                        errors.append("OneTrainer has modified tracked files")
            for dependency_entry in onetrainer_dependencies(config):
                name = dependency_entry["name"]
                expected_revision = dependency_entry["revision"]
                dependency = config.onetrainer_root / "src" / name
                if not (dependency / ".git").is_dir():
                    errors.append(f"OneTrainer dependency is missing: {dependency}")
                    continue
                try:
                    actual_revision = git_output(dependency, "rev-parse", "HEAD")
                except subprocess.CalledProcessError:
                    errors.append(f"cannot read OneTrainer dependency revision: {name}")
                else:
                    if actual_revision != expected_revision:
                        errors.append(
                            f"OneTrainer dependency {name} is at {actual_revision}, "
                            f"expected {expected_revision}"
                        )
                    dirty = git_output(
                        dependency,
                        "status",
                        "--porcelain",
                        "--untracked-files=no",
                    )
                    if dirty:
                        errors.append(
                            f"OneTrainer dependency {name} has modified tracked files"
                        )
    if require_models:
        errors.extend(verify_models(config, model_keys))
        if config.backend == "onetrainer" and model_keys is None:
            errors.extend(verify_onetrainer_base_model(config))

    report = dataset_report(config, require_captions=require_captions)
    errors.extend(report["errors"])
    warnings.extend(report["warnings"])
    if require_tool and config.tool_python.is_file() and report["images"]:
        image_paths = [str(path) for path in images(config)]
        probe = (
            "import json,sys\n"
            "from PIL import Image\n"
            "bad=[]; small=[]\n"
            "for p in sys.argv[1:]:\n"
            " try:\n"
            "  with Image.open(p) as im:\n"
            "   size=im.size; im.verify()\n"
            "  if min(size)<256: small.append([p,list(size)])\n"
            " except Exception as e: bad.append([p,type(e).__name__,str(e)])\n"
            "print(json.dumps({'bad':bad,'small':small}))\n"
        )
        try:
            decoded = json.loads(
                subprocess.check_output(
                    [str(config.tool_python), "-c", probe, *image_paths],
                    text=True,
                    stderr=subprocess.STDOUT,
                )
            )
        except (subprocess.CalledProcessError, json.JSONDecodeError) as exc:
            errors.append(f"image validation failed to run: {exc}")
        else:
            if decoded["bad"]:
                errors.append(
                    f"{len(decoded['bad'])} source images cannot be decoded; "
                    f"first: {decoded['bad'][0][0]} ({decoded['bad'][0][1]})"
                )
            if decoded["small"]:
                warnings.append(
                    f"{len(decoded['small'])} source images have an edge below 256 px; "
                    "dedicated high-resolution face crops are preferable"
                )
    if (
        config.backend == "fizgig"
        and boolean(config.preview, "enabled", True)
        and not config.prompts_file.is_file()
    ):
        errors.append(f"preview prompts file is missing: {config.prompts_file}")
    accelerator = accelerator_report(
        config,
        enforce_availability=require_free_gpu,
    )
    errors.extend(accelerator["errors"])
    storage = storage_report(config)
    errors.extend(storage["errors"])
    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "dataset": report,
        "gpu": accelerator["gpu"],
        "production_service": accelerator["production_service"],
        "storage": storage,
    }


def assert_valid(report: dict[str, Any]) -> None:
    for warning in report["warnings"]:
        print(f"warning: {warning}", file=sys.stderr)
    if report["errors"]:
        raise PipelineError("\n".join(report["errors"]))


def caption_images(config: Config, *, overwrite: bool, dry_run: bool) -> int:
    import_source_captions(config, dry_run=dry_run)
    found = images(config)
    selected = [
        image
        for image in found
        if overwrite
        or not caption_path(image).is_file()
        or not caption_path(image).read_text(encoding="utf-8").strip()
    ]
    if not selected:
        print("Captions are complete; nothing to generate.")
        return 0
    if not config.caption_instruction.is_file():
        raise PipelineError(f"caption instruction is missing: {config.caption_instruction}")
    list_path = config.generated / "caption-images.txt"
    if not dry_run:
        atomic_write(list_path, "\n".join(str(path) for path in selected) + "\n")
    command = [
        str(config.tool_python),
        "src/fizgig/scripts/batch_caption.py",
        "--backend",
        config.profile["captioner"]["backend"],
        "--list_file",
        str(list_path),
        "--trigger",
        config.trigger,
        "--max_new_tokens",
        str(config.caption_tokens),
        "--text_encoder",
        str(config.models[config.caption_model]),
        "--instruction_file",
        str(config.caption_instruction),
        "--device",
        "cuda",
    ]
    confirmed: set[str] = set()
    previous_captions = {
        caption_path(image): (
            caption_path(image).read_text(encoding="utf-8")
            if caption_path(image).is_file()
            else None
        )
        for image in selected
    }

    def caption_progress(line: str) -> None:
        if line.startswith("OK: "):
            confirmed.add(line.removeprefix("OK: ").strip())

    def restore_unconfirmed() -> None:
        for image in selected:
            if image.name in confirmed:
                continue
            sidecar = caption_path(image)
            previous = previous_captions[sidecar]
            if previous is None:
                sidecar.unlink(missing_ok=True)
            else:
                atomic_write(sidecar, previous)

    try:
        run_command(
            command,
            cwd=config.tool_root,
            log_path=config.workspace / "logs" / "caption.log",
            dry_run=dry_run,
            line_callback=caption_progress,
        )
    except (KeyboardInterrupt, OSError, PipelineError, subprocess.SubprocessError):
        if not dry_run:
            restore_unconfirmed()
        raise
    if not dry_run:
        expected = {image.name for image in selected}
        missing_receipts = sorted(expected - confirmed)
        if missing_receipts:
            restore_unconfirmed()
            raise PipelineError(
                f"caption backend confirmed {len(confirmed)}/{len(expected)} images; "
                f"first unconfirmed: {missing_receipts[0]}"
            )
        report = dataset_report(config, require_captions=True)
        assert_valid(
            {
                "errors": report["errors"],
                "warnings": report["warnings"],
            }
        )
    return len(selected)


def import_source_captions(config: Config, *, dry_run: bool) -> int:
    if not boolean(config.preparation, "enabled", True):
        return 0
    report = load_preparation_report(
        config.generated / "preparation-report.json"
    )
    if report is None or report.get("status") != "complete":
        return 0
    imported = 0
    for item in report.get("selected", []):
        if not isinstance(item, dict):
            continue
        source_value = item.get("source")
        output_value = item.get("output")
        if not isinstance(source_value, str) or not isinstance(output_value, str):
            continue
        source = Path(source_value).expanduser().resolve()
        output = managed_image_path(config, output_value)
        if output is None:
            continue
        destination = caption_path(output)
        if destination.is_file() and destination.read_text(
            encoding="utf-8"
        ).strip():
            continue
        sidecar = source.with_suffix(".txt")
        if not sidecar.is_file():
            continue
        raw = sidecar.read_text(encoding="utf-8").strip()
        if not raw:
            continue
        lines = [
            line.strip()
            for line in raw.splitlines()
            if line.strip()
        ]
        normalized = "\n".join(
            line
            if line.startswith(config.trigger)
            else f"{config.trigger}, {line}"
            for line in lines
        )
        if not normalized:
            continue
        if not dry_run:
            atomic_write(destination, normalized + "\n")
        imported += 1
    if imported:
        print(
            f"Reused {imported} existing source captions; "
            "only missing captions will be generated."
        )
    return imported


def automatic_epochs(config: Config, image_count: int) -> int:
    explicit = integer(config.training, "epochs", 0)
    if explicit > 0:
        return explicit
    defaults = config.defaults
    target = integer(config.training, "target_image_steps", defaults["target_image_steps"])
    minimum = integer(config.training, "minimum_epochs", defaults["minimum_epochs"])
    maximum = integer(config.training, "maximum_epochs", defaults["maximum_epochs"])
    if minimum < 1 or maximum < minimum:
        raise PipelineError("training epoch bounds are invalid")
    presentations = max(
        1,
        math.ceil(image_count * config.num_repeats / config.batch_size),
    )
    return max(minimum, min(maximum, math.ceil(target / presentations)))


def seal_contract(value: dict[str, Any]) -> dict[str, Any]:
    payload = dict(value)
    payload.pop("contract_sha256", None)
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    payload["contract_sha256"] = hashlib.sha256(encoded).hexdigest()
    return payload


def training_contract(
    config: Config,
    current_cache_inputs: dict[str, Any],
) -> dict[str, Any]:
    if not config.dataset_config.is_file():
        raise PipelineError("dataset configuration is missing")
    models = {key: model_contract(config, key) for key in trainer_models(config)}
    preparation_report = load_preparation_report(
        config.generated / "preparation-report.json"
    )
    prompts_digest = (
        sha256(config.prompts_file)
        if boolean(config.preview, "enabled", True)
        and config.prompts_file.is_file()
        else None
    )
    return seal_contract(
        {
            "schema": 1,
            "project": config.name,
            "trigger": config.trigger,
            "config_sha256": sha256(config.path),
            "orchestrator_sha256": sha256(Path(__file__)),
            "dataset_config_sha256": sha256(config.dataset_config),
            "preparation_fingerprint": (
                preparation_report.get("request_fingerprint")
                if preparation_report is not None
                else None
            ),
            "cache_inputs": current_cache_inputs,
            "training": config.training,
            "preview": config.preview,
            "preview_prompts_sha256": prompts_digest,
            "tool": {
                "repository": config.tool_repository,
                "revision": config.tool_revision,
            },
            "models": models,
        }
    )


def read_resume_contract(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(
            (path / RESUME_CONTRACT_FILENAME).read_text(encoding="utf-8")
        )
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    if not isinstance(value, dict):
        return None
    expected = value.get("contract_sha256")
    if not isinstance(expected, str) or seal_contract(value)["contract_sha256"] != expected:
        return None
    return value


def bind_resume_contract(
    config: Config,
    state: Path,
    contract: dict[str, Any],
) -> None:
    state = state.expanduser().resolve()
    if state.parent != config.output or not state.name.startswith(f"{config.name}-"):
        raise PipelineError(f"trainer reported an unsafe state path: {state}")
    if not (state / "training_state.json").is_file():
        raise PipelineError(f"trainer reported an incomplete state path: {state}")
    atomic_json(state / RESUME_CONTRACT_FILENAME, contract)
    atomic_json(config.generated / "training-contract.json", contract)


def bind_reported_state_contract(config: Config, line: str) -> Path | None:
    matched = re.search(r"\[state\] saved -> (.+)$", line)
    if matched is None:
        return None
    state = Path(matched.group(1).strip())
    if not state.is_absolute():
        state = config.tool_root / state
    bind_resume_contract(
        config,
        state,
        training_contract(config, cache_inputs(config)),
    )
    return state.resolve()


def latest_state(
    config: Config,
    *,
    expected_contract: dict[str, Any] | None = None,
) -> Path | None:
    candidates: list[tuple[int, Path, dict[str, Any]]] = []
    for path in config.output.glob(f"{config.name}-*-state"):
        required = (
            path / "training_state.json",
            path / "lora.safetensors",
            path / "optimizer.pt",
            path / "rng.pt",
            path / RESUME_CONTRACT_FILENAME,
        )
        if number(config.training, "ema_decay", 0.0) > 0:
            required += (path / "ema.pt",)
        if not path.is_dir() or any(not item.is_file() for item in required):
            continue
        try:
            state = json.loads((path / "training_state.json").read_text(encoding="utf-8"))
            epoch = state["epoch"]
            if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
                continue
            if not path.name.endswith(f"-{epoch:06d}-state"):
                continue
            safetensors_header(path / "lora.safetensors")
            contract = read_resume_contract(path)
            if contract is None:
                continue
        except (OSError, KeyError, json.JSONDecodeError, PipelineError):
            continue
        candidates.append((epoch, path, contract))
    if not candidates:
        return None
    _, latest, contract = max(candidates, key=lambda item: item[0])
    if (
        expected_contract is not None
        and contract["contract_sha256"] != expected_contract["contract_sha256"]
    ):
        raise PipelineError(
            f"latest resumable state {latest} was created with a different "
            "training, dataset, model, or tool contract"
        )
    return latest


def onetrainer_settings(config: Config) -> dict[str, Any]:
    """The ``[onetrainer]`` knobs with the family's defaults, validated."""
    defaults = config.onetrainer_trainer["settings"]["defaults"]
    table = config.onetrainer or {}
    values = {
        "epochs": integer(table, "epochs", defaults["epochs"]),
        "backup_every_epochs": integer(
            table, "backup_every_epochs", defaults["backup_every_epochs"]
        ),
        "rolling_backup": boolean(table, "rolling_backup", defaults["rolling_backup"]),
        "rolling_backup_count": integer(
            table, "rolling_backup_count", defaults["rolling_backup_count"]
        ),
    }
    if values["epochs"] < 1:
        raise PipelineError("[onetrainer].epochs must be positive")
    if values["backup_every_epochs"] < 1:
        raise PipelineError("[onetrainer].backup_every_epochs must be positive")
    if values["rolling_backup_count"] < 2:
        raise PipelineError("[onetrainer].rolling_backup_count must be at least 2")
    return values


def write_onetrainer_configs(config: Config) -> dict[str, Any]:
    """Write the family's OneTrainer recipe and concept for this project."""
    if config.backend != "onetrainer" or config.onetrainer is None:
        raise PipelineError("OneTrainer configuration requested for a different backend")
    settings = config.onetrainer_trainer["settings"]
    concept = fill_template(
        settings["concept"],
        {
            "name": config.name,
            "images": str(config.images),
            "seed": integer(config.training, "seed", config.defaults["seed"]),
        },
    )
    values = onetrainer_settings(config)
    training = fill_template(
        settings["config"],
        {
            "workspace": str(config.onetrainer_workspace),
            "cache": str(config.cache / "onetrainer"),
            "base_model": str(config.onetrainer_base_model),
            "output": str(config.final_lokr),
            "concepts": str(config.onetrainer_concepts_path),
            "resolution": str(config.resolution[0]),
            "epochs": values["epochs"],
            "backup_every": values["backup_every_epochs"],
            "rolling_backup": values["rolling_backup"],
            "rolling_backup_count": values["rolling_backup_count"],
            "filename_prefix": f"{config.name}-",
        },
    )
    atomic_json(config.onetrainer_concepts_path, [concept])
    atomic_json(config.onetrainer_config_path, training)
    return training


def onetrainer_recipe_matches(
    saved: dict[str, Any],
    expected: dict[str, Any],
    keys: Iterable[str],
) -> bool:
    """Whether a backup's saved configuration shares the recipe ``keys``
    (dotted for nested values) with the expected configuration."""
    return all(config_value(saved, key) == config_value(expected, key) for key in keys)


def onetrainer_contract(
    config: Config,
    generated: dict[str, Any],
) -> dict[str, Any]:
    dataset: dict[str, dict[str, str]] = {}
    for image in images(config):
        sidecar = caption_path(image)
        if not sidecar.is_file():
            raise PipelineError(
                f"cannot validate OneTrainer backup without caption: {sidecar}"
            )
        dataset[image.name] = {
            "image_sha256": sha256(image),
            "caption_sha256": sha256(sidecar),
        }
    trainer = config.onetrainer_trainer
    base_model = trainer["settings"]["base_model"]
    return seal_contract(
        {
            "schema": 1,
            "backend": "onetrainer",
            "project": config.name,
            "trigger": config.trigger,
            "config_sha256": sha256(config.path),
            "orchestrator_sha256": sha256(Path(__file__)),
            "recipe": generated,
            "concepts_sha256": sha256(config.onetrainer_concepts_path),
            "dataset": dataset,
            "tools": {
                "onetrainer": trainer["checkout"]["revision"],
                "fizgig": config.tool_revision,
                "dependencies": {
                    dependency["name"]: dependency["revision"]
                    for dependency in onetrainer_dependencies(config)
                },
            },
            "base_model": {
                "repository": base_model["repository"],
                "revision": base_model["revision"],
                "path": str(config.onetrainer_base_model),
            },
        }
    )


def onetrainer_backup_progress(
    config: Config,
    path: Path,
    expected_config: dict[str, Any],
    *,
    validate_optimizer: bool = True,
) -> tuple[int, int, int] | None:
    required = (
        path / "meta.json",
        path / "lora" / "lora.safetensors",
        path / "optimizer" / "optimizer.pt",
        path / "onetrainer_config" / "args.json",
        path / "onetrainer_config" / "concepts.json",
    )
    if not path.is_dir():
        return None
    try:
        if any(
            not item.is_file() or item.stat().st_size == 0 for item in required
        ):
            return None
        meta = json.loads(required[0].read_text(encoding="utf-8"))
        progress = meta["train_progress"]
        epoch = progress["epoch"]
        epoch_step = progress["epoch_step"]
        global_step = progress["global_step"]
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in (epoch, epoch_step, global_step)
        ) or global_step < 1:
            return None
        header, data_start = safetensors_header(required[1])
        tensors = [
            (key, value)
            for key, value in header.items()
            if key != "__metadata__" and isinstance(value, dict)
        ]
        if not tensors:
            return None
        for key, entry in tensors:
            if entry.get("shape") == []:
                if not math.isfinite(scalar_value(required[1], entry, data_start)):
                    return None
            else:
                validate_float_tensor(required[1], key, entry, data_start)
        saved_config = json.loads(required[3].read_text(encoding="utf-8"))
        saved_concepts = json.loads(required[4].read_text(encoding="utf-8"))
        expected_concepts = json.loads(
            config.onetrainer_concepts_path.read_text(encoding="utf-8")
        )
        if (
            not isinstance(saved_config, dict)
            or not onetrainer_recipe_matches(
                saved_config,
                expected_config,
                config.onetrainer_trainer["settings"]["recipe_keys"],
            )
            or saved_concepts != expected_concepts
        ):
            return None
        if validate_optimizer:
            probe = (
                "import sys,torch\n"
                "v=torch.load(sys.argv[1],map_location='cpu',weights_only=True)\n"
                "assert isinstance(v,dict) and isinstance(v.get('param_groups'),list)\n"
                "assert isinstance(v.get('state'),dict)\n"
            )
            subprocess.check_output(
                [
                    str(config.onetrainer_python),
                    "-c",
                    probe,
                    str(required[2]),
                ],
                text=True,
                stderr=subprocess.STDOUT,
            )
    except (
        KeyError,
        OSError,
        json.JSONDecodeError,
        PipelineError,
        subprocess.CalledProcessError,
    ):
        return None
    return global_step, epoch, epoch_step


def onetrainer_meta_progress(path: Path) -> tuple[int, int, int] | None:
    try:
        value = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        progress = value["train_progress"]
        epoch = progress["epoch"]
        epoch_step = progress["epoch_step"]
        global_step = progress["global_step"]
        if any(
            isinstance(item, bool) or not isinstance(item, int) or item < 0
            for item in (epoch, epoch_step, global_step)
        ) or global_step < 1:
            return None
    except (KeyError, OSError, json.JSONDecodeError):
        return None
    return global_step, epoch, epoch_step


def valid_onetrainer_backups(
    config: Config,
    *,
    validate_optimizer: bool = True,
) -> list[tuple[tuple[int, int, int], Path]]:
    expected = write_onetrainer_configs(config)
    backup_root = config.onetrainer_workspace / "backup"
    if not backup_root.is_dir():
        return []
    paths = [path for path in backup_root.iterdir() if path.is_dir()]
    if not paths:
        return []
    contract_path = config.onetrainer_workspace / "pipeline-contract.json"
    try:
        saved_contract = json.loads(contract_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError) as exc:
        raise PipelineError(
            f"OneTrainer backups exist without a valid pipeline contract: {backup_root}"
        ) from exc
    current_contract = onetrainer_contract(config, expected)
    if (
        not isinstance(saved_contract, dict)
        or saved_contract.get("contract_sha256")
        != current_contract["contract_sha256"]
    ):
        raise PipelineError(
            "OneTrainer backups were created with a different training, dataset, "
            "model, or tool contract; restore the original inputs or use a new project"
        )
    ranked = sorted(
        (
            (progress, path)
            for path in paths
            if (progress := onetrainer_meta_progress(path)) is not None
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    valid: list[tuple[tuple[int, int, int], Path]] = []
    for _, path in ranked:
        progress = onetrainer_backup_progress(
            config,
            path,
            expected,
            validate_optimizer=validate_optimizer,
        )
        if progress is not None:
            valid.append((progress, path))
    return valid


def latest_onetrainer_backup(
    config: Config,
    *,
    validate_optimizer: bool = True,
) -> Path | None:
    backups = valid_onetrainer_backups(
        config,
        validate_optimizer=validate_optimizer,
    )
    return backups[0][1] if backups else None


def onetrainer_training_command(
    config: Config,
    *,
    resume: Path | None = None,
) -> list[str]:
    command = [
        str(config.onetrainer_python),
        "scripts/train.py",
        "--preset-path",
        str(config.onetrainer_preset_path),
        "--config-path",
        str(config.onetrainer_config_path),
        "--config-value",
        "continue_last_backup=false",
    ]
    if resume is not None:
        command.extend(
            ["--config-value", f"lora_model_name={resume.resolve()}"]
        )
    return command


def resumable_state(config: Config) -> Path | None:
    if config.backend == "onetrainer":
        return latest_onetrainer_backup(config)
    return latest_state(config)


def training_commands(
    config: Config,
    *,
    resume: Path | None = None,
) -> list[tuple[str, list[str]]]:
    count = len(images(config))
    epochs = automatic_epochs(config, count)
    settings = config.profile["trainers"]["fizgig"]["settings"]
    scripts = settings["scripts"]
    defaults = config.defaults
    width, height = config.profile["resolution"]

    def model(role: str) -> str:
        return str(config.models[config.fizgig_model(role)])

    train = [
        str(config.tool_python),
        scripts["train"],
        "--dit",
        model("dit"),
        "--dataset_config",
        str(config.dataset_config),
        "--output_dir",
        str(config.output),
        "--output_name",
        config.name,
        "--network_type",
        ADAPTER_FORMAT,
        "--lokr_factor",
        str(integer(config.training, "lokr_factor", defaults["lokr_factor"])),
        "--learning_rate",
        str(number(config.training, "learning_rate", defaults["learning_rate"])),
        "--max_train_epochs",
        str(epochs),
        "--save_every_n_epochs",
        str(integer(config.training, "save_every_epochs", defaults["save_every_epochs"])),
        "--save_state",
        "--save_state_on_train_end",
        "--keep_last_n_states",
        str(integer(config.training, "keep_last_states", defaults["keep_last_states"])),
        "--seed",
        str(integer(config.training, "seed", defaults["seed"])),
        "--discrete_flow_shift",
        str(settings["flow_shift"]),
        "--gradient_accumulation_steps",
        str(
            integer(
                config.training,
                "gradient_accumulation_steps",
                defaults["gradient_accumulation_steps"],
            )
        ),
        "--max_grad_norm",
        str(
            number(
                config.training,
                "maximum_gradient_norm",
                defaults["maximum_gradient_norm"],
            )
        ),
        "--ema_decay",
        str(number(config.training, "ema_decay", defaults["ema_decay"])),
        "--optimizer_type",
        require_string(config.training, "optimizer", "training"),
        "--compile_blocks",
        require_string(config.training, "compile_blocks", "training"),
        "--blocks_to_swap",
        str(integer(config.training, "blocks_to_swap", defaults["blocks_to_swap"])),
        "--log_per_image_loss",
        "--per_image_lr",
        "--trigger_word",
        config.trigger,
        "--metadata_trigger_phrase",
        config.trigger,
        "--metadata_title",
        config.name,
        "--metadata_license",
        config.license,
        "--text_encoder",
        model("text_encoder"),
    ]
    if config.author:
        train.extend(["--metadata_author", config.author])
    if config.description:
        train.extend(["--metadata_description", config.description])
    if boolean(config.training, "auto_recaption", defaults["auto_recaption"]):
        train.append("--auto_recaption")
    if boolean(
        config.training, "adaptive_learning_rate", defaults["adaptive_learning_rate"]
    ):
        train.extend(
            [
                "--adaptive_lr",
                "--adaptive_lr_min",
                str(number(config.training, "adaptive_minimum", defaults["adaptive_minimum"])),
                "--adaptive_lr_max",
                str(number(config.training, "adaptive_maximum", defaults["adaptive_maximum"])),
            ]
        )
    precision = require_string(config.training, "precision", "training")
    if precision == "int8":
        train.extend(["--quant_int8", "bf16"])
    elif precision == "nf4":
        train.append("--quantize_4bit")
    elif precision == "bf16":
        train.append("--no_fp8")
    if boolean(config.preview, "enabled", True):
        train.extend(
            [
                "--sample_prompts",
                str(config.prompts_file),
                "--sample_every_n_epochs",
                str(integer(config.preview, "every_epochs", 1)),
                "--sample_width",
                str(integer(config.preview, "width", width)),
                "--sample_height",
                str(integer(config.preview, "height", height)),
                "--sample_steps",
                str(integer(config.preview, "steps", settings["preview_steps"])),
                "--sample_seed",
                str(integer(config.preview, "seed", 42)),
                "--sample_at_first",
                "--turbo_lora",
                model("preview_adapter"),
                "--vae",
                model("vae"),
            ]
        )
    if resume is not None:
        train.extend(["--resume", str(resume)])
    return [
        (
            "cache-latents",
            [
                str(config.tool_python),
                scripts["cache_latents"],
                "--dataset_config",
                str(config.dataset_config),
                "--vae",
                model("vae"),
                "--skip_existing",
            ],
        ),
        (
            "cache-text",
            [
                str(config.tool_python),
                scripts["cache_text"],
                "--dataset_config",
                str(config.dataset_config),
                "--text_encoder",
                model("text_encoder"),
                "--skip_existing",
            ],
        ),
        ("train", train),
    ]


def update_journal(
    config: Config,
    *,
    stage: str,
    status: str,
    command: list[str] | None = None,
    error: str | None = None,
) -> None:
    try:
        state = json.loads(config.journal.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        state = {
            "schema": 1,
            "project": config.name,
            "config": str(config.path),
            "config_sha256": sha256(config.path),
            "created_at": now(),
            "stages": {},
        }
    state["updated_at"] = now()
    state["config_sha256"] = sha256(config.path)
    state["stages"][stage] = {
        "status": status,
        "updated_at": now(),
        "command": command,
        "error": error,
    }
    atomic_json(config.journal, state)


def add_artifact_context(config: Config, report: dict[str, Any]) -> dict[str, Any]:
    snapshot = config.generated / "training-config.toml"
    report["training_config_sha256"] = sha256(
        snapshot if snapshot.is_file() else config.path
    )
    report["fizgig_revision"] = config.tool_revision
    report["training_backend"] = config.backend
    if config.backend == "onetrainer":
        report["onetrainer_revision"] = config.onetrainer_trainer["checkout"]["revision"]
    report["model_identities"] = {
        key: file_identity(path)
        for key, path in config.models.items()
        if path.is_file()
    }
    cache_manifest = config.generated / "cache-inputs.json"
    if cache_manifest.is_file():
        report["cache_inputs_sha256"] = sha256(cache_manifest)
    model_manifest = config.generated / "model-verification.json"
    if model_manifest.is_file():
        report["model_verification_sha256"] = sha256(model_manifest)
    return report


@contextlib.contextmanager
def training_lock(config: Config):
    lock_path = config.generated / "training.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise PipelineError(
                f"another training pipeline owns {lock_path}"
            ) from exc
        write_lock_state(handle, "starting")
        try:
            yield handle
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def write_lock_state(handle: Any, state: str) -> None:
    handle.seek(0)
    handle.truncate()
    handle.write(json.dumps({"pid": os.getpid(), "state": state}) + "\n")
    handle.flush()


def request_pause(config: Config) -> Path:
    if config.backend == "onetrainer":
        raise PipelineError(
            "OneTrainer pauses by SIGINT; use service.py pause so systemd can "
            "signal it and wait for the backup"
        )
    lock_path = config.generated / "training.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.seek(0)
            try:
                state = json.loads(handle.read())
            except json.JSONDecodeError as exc:
                raise PipelineError("active training lock has invalid state") from exc
            if state.get("state") != "active":
                raise PipelineError(
                    "training pipeline is still starting; retry pause after preflight"
                )
        else:
            fcntl.flock(handle, fcntl.LOCK_UN)
            raise PipelineError("no active training pipeline is running")
    pause = config.output / ".pause_requested"
    pause.parent.mkdir(parents=True, exist_ok=True)
    pause.touch(exist_ok=True)
    return pause


def record_preparation_caption_state(config: Config) -> None:
    report_path = config.generated / "preparation-report.json"
    if not report_path.is_file():
        return
    report = json.loads(report_path.read_text(encoding="utf-8"))
    selected = report.get("selected", [])
    selected_images = [
        Path(str(item["output"]))
        for item in selected
        if isinstance(item, dict) and "output" in item
    ]
    report["captions"] = {
        "complete": all(caption_path(image).is_file() for image in selected_images),
        "present": sum(caption_path(image).is_file() for image in selected_images),
        "required": len(selected_images),
    }
    atomic_json(report_path, report)


def run_preparation(
    config: Config,
    *,
    source: Path | None,
    cpu_only: bool,
    overwrite_captions: bool,
    force: bool,
    allow_busy_gpu: bool,
    dry_run: bool,
) -> None:
    if dry_run:
        prepare_dataset(
            config,
            source=source,
            force=force,
            dry_run=True,
        )
        if not cpu_only:
            print("# Generate missing captions after CPU preparation")
        return
    with training_lock(config) as lock:
        write_lock_state(lock, "preparing")
        report = prepare_dataset(
            config,
            source=source,
            force=force,
            dry_run=dry_run,
        )
        if cpu_only:
            if report is not None:
                print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
            return
        write_lock_state(lock, "captioning")
        preflight = validate(
            config,
            require_tool=True,
            require_models=True,
            require_captions=False,
            require_free_gpu=not allow_busy_gpu,
            model_keys=(config.caption_model,),
        )
        assert_valid(preflight)
        caption_images(config, overwrite=overwrite_captions, dry_run=False)
        record_preparation_caption_state(config)
        assert_valid(
            validate(
                config,
                require_tool=True,
                require_models=True,
                require_captions=True,
                require_free_gpu=not allow_busy_gpu,
                model_keys=(config.caption_model,),
            )
        )


def run_standalone_caption(
    config: Config,
    *,
    overwrite: bool,
    dry_run: bool,
) -> None:
    def execute() -> None:
        report = validate(
            config,
            require_tool=True,
            require_models=True,
            require_captions=False,
            require_free_gpu=True,
            model_keys=(config.caption_model,),
        )
        assert_valid(report)
        caption_images(config, overwrite=overwrite, dry_run=dry_run)

    if dry_run:
        execute()
        return
    with training_lock(config) as lock:
        write_lock_state(lock, "captioning")
        execute()


def run_training(
    config: Config,
    *,
    resume_latest: bool,
    allow_busy_gpu: bool,
    dry_run: bool,
) -> None:
    if config.backend == "onetrainer":
        run_onetrainer_training(
            config,
            resume_latest=resume_latest,
            allow_busy_gpu=allow_busy_gpu,
            dry_run=dry_run,
        )
        return
    if dry_run:
        if automatic_preparation_required(config):
            prepare_dataset(
                config,
                source=None,
                force=False,
                dry_run=True,
            )
            print(
                json.dumps(
                    {
                        "project": config.name,
                        "status": "training plan deferred until preparation "
                        "publishes a complete manifest",
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        write_dataset_config(config)
        print(json.dumps(plan(config), ensure_ascii=False, indent=2))
        return
    with training_lock(config) as lock:
        pause_flag = config.output / ".pause_requested"
        if pause_flag.exists():
            pause_flag.unlink()
            print(f"Removed stale pause request: {pause_flag}")
        if automatic_preparation_required(config):
            write_lock_state(lock, "preparing")
            prepare_dataset(
                config,
                source=None,
                force=False,
                dry_run=False,
            )
        write_lock_state(lock, "active")
        atomic_write(
            config.generated / "training-config.toml",
            config.path.read_text(encoding="utf-8"),
        )
        preflight = validate(
            config,
            require_tool=True,
            require_models=True,
            require_captions=False,
            require_free_gpu=not allow_busy_gpu,
        )
        assert_valid(preflight)
        write_dataset_config(config)
        caption_images(config, overwrite=False, dry_run=False)
        record_preparation_caption_state(config)
        captions = validate(
            config,
            require_tool=True,
            require_models=True,
            require_captions=True,
            require_free_gpu=not allow_busy_gpu,
        )
        assert_valid(captions)
        current_cache_inputs = cache_inputs(config)
        invalidate_stale_caches(config, current_cache_inputs, dry_run=False)
        current_training_contract = training_contract(
            config,
            current_cache_inputs,
        )
        resume = (
            latest_state(config, expected_contract=current_training_contract)
            if resume_latest
            else None
        )
        if resume_latest and resume is None:
            raise PipelineError(
                "no complete resumable state directory with a pipeline contract exists"
            )
        atomic_json(
            config.generated / "training-contract.json",
            current_training_contract,
        )

        for stage, command in training_commands(config, resume=resume):
            if not allow_busy_gpu:
                gate = accelerator_report(config, enforce_availability=True)
                if gate["errors"]:
                    error = f"{stage} preflight failed: " + "\n".join(gate["errors"])
                    update_journal(
                        config,
                        stage=stage,
                        status="blocked",
                        command=command,
                        error=error,
                    )
                    raise PipelineError(error)
            update_journal(config, stage=stage, status="running", command=command)
            try:
                paused = run_command(
                    command,
                    cwd=config.tool_root,
                    log_path=config.workspace / "logs" / f"{stage}.log",
                    dry_run=False,
                    line_callback=(
                        lambda line: bind_reported_state_contract(config, line)
                    )
                    if stage == "train"
                    else None,
                )
            except Exception as exc:
                update_journal(
                    config,
                    stage=stage,
                    status="failed",
                    command=command,
                    error=str(exc),
                )
                raise
            if stage == "train":
                atomic_json(
                    config.generated / "cache-inputs.json",
                    cache_inputs(config),
                )
            if stage == "train" and paused:
                state = latest_state(
                    config,
                    expected_contract=training_contract(
                        config,
                        cache_inputs(config),
                    ),
                )
                if state is None:
                    error = "trainer reported a pause but no complete state was saved"
                    update_journal(
                        config,
                        stage=stage,
                        status="failed",
                        command=command,
                        error=error,
                    )
                    raise PipelineError(error)
                update_journal(config, stage=stage, status="paused", command=command)
                print(f"Training paused cleanly; resume state: {state}")
                return
            update_journal(config, stage=stage, status="done", command=command)
            if stage == "cache-text":
                atomic_json(config.generated / "cache-inputs.json", current_cache_inputs)
        report = add_artifact_context(config, verify_trained_adapter(config))
        atomic_json(config.generated / "artifact-report.json", report)
        update_journal(config, stage="verify", status="done")
        print(json.dumps(report, ensure_ascii=False, indent=2))


def run_onetrainer_training(
    config: Config,
    *,
    resume_latest: bool,
    allow_busy_gpu: bool,
    dry_run: bool,
) -> None:
    if dry_run:
        if automatic_preparation_required(config):
            prepare_dataset(config, source=None, force=False, dry_run=True)
            print(
                json.dumps(
                    {
                        "project": config.name,
                        "backend": "onetrainer",
                        "status": "training plan deferred until preparation "
                        "publishes a complete manifest",
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        write_onetrainer_configs(config)
        print(json.dumps(plan(config), ensure_ascii=False, indent=2))
        return
    with training_lock(config) as lock:
        if automatic_preparation_required(config):
            write_lock_state(lock, "preparing")
            prepare_dataset(config, source=None, force=False, dry_run=False)
        write_lock_state(lock, "active")
        atomic_write(
            config.generated / "training-config.toml",
            config.path.read_text(encoding="utf-8"),
        )
        preflight = validate(
            config,
            require_tool=True,
            require_models=True,
            require_captions=False,
            require_free_gpu=not allow_busy_gpu,
        )
        assert_valid(preflight)
        caption_images(config, overwrite=False, dry_run=False)
        record_preparation_caption_state(config)
        assert_valid(
            validate(
                config,
                require_tool=True,
                require_models=True,
                require_captions=True,
                require_free_gpu=not allow_busy_gpu,
            )
        )
        expected_config = write_onetrainer_configs(config)
        backup_root = config.onetrainer_workspace / "backup"
        has_backups = backup_root.is_dir() and any(
            path.is_dir() for path in backup_root.iterdir()
        )
        if not has_backups:
            atomic_json(
                config.onetrainer_workspace / "pipeline-contract.json",
                onetrainer_contract(config, expected_config),
            )
        available_resume = (
            latest_onetrainer_backup(config) if has_backups else None
        )
        resume = available_resume if resume_latest else None
        if resume_latest and resume is None:
            raise PipelineError(
                "no complete OneTrainer backup matching the current recipe exists"
            )
        if not resume_latest and available_resume is not None:
            raise PipelineError(
                f"a complete OneTrainer backup already exists at {available_resume}; "
                "use --resume-latest or a new project workspace"
            )
        command = onetrainer_training_command(config, resume=resume)
        if not allow_busy_gpu:
            gate = accelerator_report(config, enforce_availability=True)
            if gate["errors"]:
                error = "train preflight failed: " + "\n".join(gate["errors"])
                update_journal(
                    config,
                    stage="train",
                    status="blocked",
                    command=command,
                    error=error,
                )
                raise PipelineError(error)
        update_journal(config, stage="train", status="running", command=command)
        try:
            run_command(
                command,
                cwd=config.onetrainer_root,
                log_path=config.workspace / "logs" / "train-onetrainer.log",
                dry_run=False,
            )
        except Exception as exc:
            update_journal(
                config,
                stage="train",
                status="failed",
                command=command,
                error=str(exc),
            )
            raise
        update_journal(config, stage="train", status="done", command=command)
        report = add_artifact_context(config, verify_trained_adapter(config))
        atomic_json(config.generated / "artifact-report.json", report)
        update_journal(config, stage="verify", status="done")
        print(json.dumps(report, ensure_ascii=False, indent=2))


def plan(config: Config) -> dict[str, Any]:
    if config.backend == "onetrainer":
        write_dataset_config(config)
        recipe = write_onetrainer_configs(config)
        resume = latest_onetrainer_backup(
            config,
            validate_optimizer=False,
        )
        value = {
            "project": config.name,
            "backend": "onetrainer",
            "trigger": config.trigger,
            "images": len(images(config)),
            "resolution": list(config.resolution),
            "epochs": onetrainer_settings(config)["epochs"],
            "network_type": ADAPTER_FORMAT,
            "lokr_factor": recipe["lokr_decompose_factor"],
            "lokr_dim": recipe["lokr_dim"],
            "optimizer": recipe["optimizer"]["optimizer"],
            "timestep_distribution": recipe["timestep_distribution"],
            "resume_state": str(resume) if resume is not None else None,
            "commands": [
                {
                    "stage": "train",
                    "argv": onetrainer_training_command(config, resume=resume),
                }
            ],
        }
        atomic_json(config.generated / "run-plan.json", value)
        return value
    write_dataset_config(config)
    count = len(images(config))
    epochs = automatic_epochs(config, count)
    commands = training_commands(config)
    value = {
        "project": config.name,
        "backend": config.backend,
        "trigger": config.trigger,
        "images": count,
        "resolution": list(config.resolution),
        "epochs": epochs,
        "target_image_steps": integer(
            config.training, "target_image_steps", config.defaults["target_image_steps"]
        ),
        "network_type": ADAPTER_FORMAT,
        "lokr_factor": integer(config.training, "lokr_factor", config.defaults["lokr_factor"]),
        "commands": [
            {"stage": stage, "argv": command}
            for stage, command in commands
        ],
    }
    atomic_json(config.generated / "run-plan.json", value)
    return value


def print_status(config: Config) -> None:
    report = dataset_report(config, require_captions=False)
    status: dict[str, Any] = {
        "project": config.name,
        "workspace": str(config.workspace),
        "dataset": report,
        "gpu": gpu_report(),
        "backend": config.backend,
        "latest_state": (
            str(state) if (state := resumable_state(config)) is not None else None
        ),
        "final_lokr": str(config.final_lokr) if config.final_lokr.is_file() else None,
    }
    if config.journal.is_file():
        status["pipeline"] = json.loads(config.journal.read_text(encoding="utf-8"))
    preparation_report = config.generated / "preparation-report.json"
    if preparation_report.is_file():
        status["preparation"] = json.loads(
            preparation_report.read_text(encoding="utf-8")
        )
    pending_report = pending_preparation_report(config)
    if pending_report.is_file():
        status["preparation_pending"] = json.loads(
            pending_report.read_text(encoding="utf-8")
        )
    print(json.dumps(status, ensure_ascii=False, indent=2))


def completed_training_report(config: Config) -> dict[str, Any] | None:
    artifact_path = config.generated / "artifact-report.json"
    if not config.journal.is_file():
        return None
    try:
        journal = json.loads(config.journal.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise PipelineError(f"invalid pipeline journal: {config.journal}") from exc
    verify_stage = journal.get("stages", {}).get("verify", {})
    if verify_stage.get("status") != "done":
        return None
    if not config.final_lokr.is_file():
        raise PipelineError(
            f"pipeline journal says verification completed, but final adapter is missing: "
            f"{config.final_lokr}"
        )
    try:
        report = json.loads(artifact_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise PipelineError(
            f"pipeline journal says verification completed, but artifact report is missing: "
            f"{artifact_path}"
        ) from exc
    except (json.JSONDecodeError, OSError) as exc:
        raise PipelineError(f"invalid artifact report: {artifact_path}") from exc
    if not isinstance(report, dict):
        raise PipelineError(f"invalid artifact report: {artifact_path}")
    try:
        reported_adapter = Path(str(report["adapter"])).expanduser().resolve()
        reported_size = int(report["size_bytes"])
        reported_sha256 = str(report["sha256"])
        training_config_sha256 = str(report["training_config_sha256"])
    except (KeyError, TypeError, ValueError) as exc:
        raise PipelineError(
            f"artifact report is missing completion fields: {artifact_path}"
        ) from exc
    if reported_adapter != config.final_lokr.resolve():
        raise PipelineError(
            f"artifact report belongs to {reported_adapter}, not {config.final_lokr}"
        )
    if training_config_sha256 != sha256(config.path):
        raise PipelineError(
            "completed training used a different configuration; use a new project "
            "name/workspace for a new run or restore the completed configuration"
        )
    if reported_size != config.final_lokr.stat().st_size:
        raise PipelineError(f"completed adapter size changed: {config.final_lokr}")
    if reported_sha256 != sha256(config.final_lokr):
        raise PipelineError(f"completed adapter checksum changed: {config.final_lokr}")
    return report


def run_service(
    config: Config,
    *,
    allow_busy_gpu: bool,
    dry_run: bool,
) -> None:
    completed = completed_training_report(config)
    if completed is not None:
        print(
            json.dumps(
                {
                    "project": config.name,
                    "status": "complete",
                    "adapter": completed["adapter"],
                    "sha256": completed["sha256"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    resume = resumable_state(config)
    print(
        json.dumps(
            {
                "project": config.name,
                "status": "resuming" if resume is not None else "starting",
                "resume_state": str(resume) if resume is not None else None,
            },
            ensure_ascii=False,
        )
    )
    run_training(
        config,
        resume_latest=resume is not None,
        allow_busy_gpu=allow_busy_gpu,
        dry_run=dry_run,
    )


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description=(
            "Automate character LoKR dataset preparation and training for a "
            "model family that declares a training profile."
        )
    )
    sub = result.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="Create a character training workspace")
    init.add_argument("--name", required=True)
    init.add_argument("--trigger", required=True)
    init.add_argument("--workspace", type=Path, required=True)
    init.add_argument(
        "--family",
        help="Model family to train (default: the only family with a training profile)",
    )
    init.add_argument(
        "--backend",
        choices=TRAINING_BACKENDS,
        help="Trainer (default: the first one the family's profile declares)",
    )
    init.add_argument("--force", action="store_true")

    for command, help_text in (
        ("setup", "Install the pinned preparation and training backends"),
        ("fetch-models", "Download the model family's pinned training models"),
        ("doctor", "Validate tools, models, dataset, captions, and GPU"),
        ("prepare", "Prepare raw images and optionally caption the selection"),
        ("caption", "Generate missing caption sidecars"),
        ("plan", "Write and print the exact training plan"),
        ("run", "Caption, cache, train, preview, checkpoint, and verify"),
        ("verify", "Verify the final LoKR tensor and base-shape contract"),
        ("pause", "Request a graceful pause at the next epoch boundary"),
        ("status", "Show dataset and pipeline status"),
        ("service", "Start or safely resume an idempotent service run"),
        ("all", "Set up, optionally fetch models, then run the full pipeline"),
    ):
        item = sub.add_parser(command, help=help_text)
        item.add_argument("--config", type=Path, required=True)
        if command in {
            "setup",
            "fetch-models",
            "prepare",
            "caption",
            "run",
            "service",
            "all",
        }:
            item.add_argument("--dry-run", action="store_true")
        if command in {"setup", "all"}:
            item.add_argument("--download-models", action="store_true")
        if command == "caption":
            item.add_argument("--overwrite", action="store_true")
        if command == "prepare":
            item.add_argument("--source", type=Path)
            item.add_argument("--cpu-only", action="store_true")
            item.add_argument("--overwrite-captions", action="store_true")
            item.add_argument("--force", action="store_true")
            item.add_argument("--allow-busy-gpu", action="store_true")
        if command in {"run", "all"}:
            item.add_argument("--resume-latest", action="store_true")
        if command in {"run", "service", "all"}:
            item.add_argument("--allow-busy-gpu", action="store_true")
    return result


def main(argv: Iterable[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "init":
            path = initialize(
                args.name,
                args.trigger,
                args.workspace,
                args.force,
                backend=args.backend,
                family=args.family,
            )
            print(path)
            return 0
        config = load_config(args.config)
        if args.command == "setup":
            bootstrap(config, dry_run=args.dry_run)
            if args.download_models:
                fetch_models(config, dry_run=args.dry_run)
        elif args.command == "fetch-models":
            fetch_models(config, dry_run=args.dry_run)
        elif args.command == "doctor":
            report = validate(
                config,
                require_tool=True,
                require_models=True,
                require_captions=True,
                require_free_gpu=True,
            )
            print(json.dumps(report, ensure_ascii=False, indent=2))
            assert_valid(report)
        elif args.command == "prepare":
            run_preparation(
                config,
                source=args.source,
                cpu_only=args.cpu_only,
                overwrite_captions=args.overwrite_captions,
                force=args.force,
                allow_busy_gpu=args.allow_busy_gpu,
                dry_run=args.dry_run,
            )
        elif args.command == "caption":
            run_standalone_caption(
                config,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )
        elif args.command == "plan":
            print(json.dumps(plan(config), ensure_ascii=False, indent=2))
        elif args.command == "run":
            run_training(
                config,
                resume_latest=args.resume_latest,
                allow_busy_gpu=args.allow_busy_gpu,
                dry_run=args.dry_run,
            )
        elif args.command == "verify":
            report = add_artifact_context(config, verify_trained_adapter(config))
            atomic_json(config.generated / "artifact-report.json", report)
            print(json.dumps(report, ensure_ascii=False, indent=2))
        elif args.command == "pause":
            print(request_pause(config))
        elif args.command == "status":
            print_status(config)
        elif args.command == "service":
            run_service(
                config,
                allow_busy_gpu=args.allow_busy_gpu,
                dry_run=args.dry_run,
            )
        elif args.command == "all":
            bootstrap(config, dry_run=args.dry_run)
            if args.download_models:
                fetch_models(config, dry_run=args.dry_run)
            run_training(
                config,
                resume_latest=args.resume_latest,
                allow_busy_gpu=args.allow_busy_gpu,
                dry_run=args.dry_run,
            )
        return 0
    except PipelineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as exc:
        print(f"error: command exited with {exc.returncode}", file=sys.stderr)
        return exc.returncode or 1
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
