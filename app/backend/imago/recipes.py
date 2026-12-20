"""Persistent named recipes for submitted text-to-image generations."""

from __future__ import annotations

import json
import os
import threading
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .dlss5 import LEGACY_CONTROLS as LEGACY_DLSS5_CONTROLS
from .loaders import resolve_model, upscale_model_scale
from .jobs import (
    InvalidJobRequest,
    JobEnhancement,
    JobParameters,
    normalize_job_output,
    validate_lora_trigger_policy,
)
from .sampling import SAMPLERS, SCHEDULERS
from .backends.registry import descriptor_for
from .bundles import BundleError, backend_for_model
from .state import atomic_write_text
from .workflow import (
    LoraTriggerBucket,
    WorkflowConfig,
    assemble_effective_prompt,
)

MAX_RECIPES = 100
MAX_RECIPE_NAME = 80
MAX_RECIPE_DESCRIPTION = 280
FAST_RECIPE_STEPS = 4
MIN_RECIPE_STEPS = 6
MAX_RECIPE_STEPS = 12
RECIPE_STORE_VERSION = 1
REQUIRED_RECIPE_PARAMS = frozenset(
    {
        "seed",
        "width",
        "height",
        "steps",
        "model",
        "negative_prompt",
        "negative_guidance_strength",
        "negative_guidance_steps",
        "cfg",
        "sampler",
        "scheduler",
        "anatomy_review",
        "loras",
    }
)


class InvalidRecipeRequest(ValueError):
    """A generation-recipe request is malformed."""


class RecipeNotFoundError(KeyError):
    """A requested recipe does not exist."""


class ProtectedRecipeError(RuntimeError):
    """A caller attempted to mutate the protected Original recipe."""


def _now() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def _text(
    value: object,
    field: str,
    maximum: int,
    *,
    allow_empty: bool = False,
) -> str:
    if not isinstance(value, str):
        raise InvalidRecipeRequest(f"{field} must be a string")
    normalized = value.strip()
    if not normalized and not allow_empty:
        raise InvalidRecipeRequest(f"{field} must not be empty")
    if len(normalized) > maximum:
        raise InvalidRecipeRequest(
            f"{field} must be at most {maximum} characters"
        )
    return normalized


def _output(value: object) -> dict[str, str]:
    try:
        subdir, output_format = normalize_job_output(value)
    except InvalidJobRequest as exc:
        raise InvalidRecipeRequest(str(exc)) from exc
    output = {"subdir": subdir}
    if output_format is not None:
        output["format"] = output_format
    return output


def normalize_settings(
    value: object,
    base_config: WorkflowConfig | None = None,
    *,
    allow_runtime_steps: bool = False,
    validate_refiner: bool = False,
) -> tuple[dict[str, Any], JobParameters, JobEnhancement | None]:
    """Validate settings while retaining the useful ``random`` seed token."""
    if not isinstance(value, dict):
        raise InvalidRecipeRequest("settings must be a JSON object")
    unknown = set(value) - {"params", "enhancement", "output"}
    if unknown:
        raise InvalidRecipeRequest(
            f"unknown settings field: {sorted(unknown)[0]}"
        )
    raw_params = value.get("params", {})
    if not isinstance(raw_params, dict):
        raise InvalidRecipeRequest("params must be a JSON object")
    missing = REQUIRED_RECIPE_PARAMS - raw_params.keys()
    if missing:
        raise InvalidRecipeRequest(
            f"recipe params are missing {sorted(missing)[0]}"
        )
    preserved_random = (
        isinstance(raw_params.get("seed"), str)
        and raw_params["seed"].strip().lower() == "random"
    )
    checked = dict(raw_params)
    if preserved_random:
        checked["seed"] = 0
    inherited = base_config or WorkflowConfig()
    try:
        parsed = JobParameters.from_json(checked)
        backend = descriptor_for(backend_for_model(inherited.model_root, parsed.model))
    except (InvalidJobRequest, BundleError) as exc:
        raise InvalidRecipeRequest(str(exc)) from exc
    moss = backend.family == "moss_image"
    supports_decode_vae = "decode_vae" in backend.backend_params
    if backend.backend_id == "moss_image" and parsed.moss_workflow is None:
        parsed = replace(parsed, moss_workflow="standard")
    if not allow_runtime_steps:
        if moss:
            if not 1 <= parsed.steps <= 100:
                raise InvalidRecipeRequest("params.steps must be between 1 and 100")
        elif backend.family != "krea2":
            min_steps = backend.composer.steps_min
            max_steps = backend.composer.steps_max
            if not min_steps <= parsed.steps <= max_steps:
                raise InvalidRecipeRequest(
                    f"params.steps must be between {min_steps} and {max_steps}"
                )
        elif (
            parsed.performance_mode == "fast"
            and parsed.steps != FAST_RECIPE_STEPS
        ):
            raise InvalidRecipeRequest(
                "params.steps must be 4 when performance_mode is fast"
            )
        elif (
            parsed.performance_mode != "fast"
            and not MIN_RECIPE_STEPS <= parsed.steps <= MAX_RECIPE_STEPS
        ):
            raise InvalidRecipeRequest(
                f"params.steps must be between {MIN_RECIPE_STEPS} and "
                f"{MAX_RECIPE_STEPS}"
            )
    if parsed.cfg is None or parsed.cfg <= 0:
        raise InvalidRecipeRequest("params.cfg must be greater than zero")
    if parsed.sampler not in SAMPLERS:
        raise InvalidRecipeRequest(
            f"unsupported sampler {parsed.sampler!r}"
        )
    if parsed.scheduler not in SCHEDULERS and not (
        moss and parsed.scheduler == "moss"
    ):
        raise InvalidRecipeRequest(
            f"unsupported scheduler {parsed.scheduler!r}"
        )
    if (
        parsed.negative_guidance_strength is None
        or not 0 <= parsed.negative_guidance_strength <= 1
    ):
        raise InvalidRecipeRequest(
            "params.negative_guidance_strength must be between 0 and 1"
        )
    if parsed.negative_guidance_strength:
        if parsed.cfg != 1:
            raise InvalidRecipeRequest(
                "params.negative_guidance_strength requires cfg=1"
            )
        if not parsed.negative_prompt:
            raise InvalidRecipeRequest(
                "params.negative_guidance_strength requires a negative prompt"
            )
    normalized = parsed.as_json()
    if parsed.decode_vae is None and supports_decode_vae and backend.backend_id == "krea2":
        decode_vae = inherited.decode_vae_name or inherited.vae_name
        parsed = replace(parsed, decode_vae=decode_vae)
        normalized["decode_vae"] = decode_vae
    inherited_values = {
        name: (
            "off"
            if not backend.supports("visual_relay") and name == "visual_relay_mode"
            else getattr(inherited, name)
        )
        for name in (
            "visual_relay_mode",
            "visual_relay_source_prefix",
            "visual_relay_target_prefix",
        )
        if getattr(parsed, name) is None
    }
    if inherited_values:
        parsed = replace(parsed, **inherited_values)
        normalized.update(inherited_values)
    if parsed.tonal_balance is None:
        parsed = replace(parsed, tonal_balance=False)
        normalized["tonal_balance"] = False
    if "vae_degrid" in backend.backend_params:
        if parsed.vae_degrid is None:
            parsed = replace(parsed, vae_degrid=True)
            normalized["vae_degrid"] = True
    else:
        parsed = replace(parsed, vae_degrid=None)
        normalized.pop("vae_degrid", None)
    if parsed.prompt_style is None:
        parsed = replace(parsed, prompt_style="off")
        normalized["prompt_style"] = "off"
    if parsed.prompt_prefix is None:
        parsed = replace(parsed, prompt_prefix="")
        normalized["prompt_prefix"] = ""
    if parsed.final_cleanup is None:
        parsed = replace(parsed, final_cleanup=False)
        normalized["final_cleanup"] = False
    if parsed.final_cleanup_strength is None:
        strength = WorkflowConfig().final_cleanup_strength
        parsed = replace(parsed, final_cleanup_strength=strength)
        normalized["final_cleanup_strength"] = strength
    if parsed.restoration_mode is None:
        parsed = replace(parsed, restoration_mode="off")
        normalized["restoration_mode"] = "off"
    if parsed.restoration_strength is None:
        strength = WorkflowConfig().restoration_strength
        parsed = replace(parsed, restoration_strength=strength)
        normalized["restoration_strength"] = strength
    if preserved_random:
        normalized["seed"] = "random"
        runtime = JobParameters.from_json({**normalized, "seed": "random"})
    else:
        runtime = parsed
    enhancement = None
    preserved_redraw_random_seed = False
    try:
        resolved_recipe_cfg = runtime.apply_recipe(
            inherited.without_identity_references(), ""
        )
    except InvalidJobRequest as exc:
        raise InvalidRecipeRequest(str(exc)) from exc
    if value.get("enhancement") is not None:
        try:
            # Recipes saved before these opt-in stages existed must not inherit
            # them from a subsequently selected service default.
            raw_enhancement = value["enhancement"]
            if (
                isinstance(raw_enhancement, dict)
                and raw_enhancement.get("preset", "custom") == "custom"
            ):
                raw_enhancement = {
                    "model_upscale": {"enabled": False},
                    "dlss5": {"enabled": False},
                    **raw_enhancement,
                }
            if isinstance(raw_enhancement, dict):
                raw_tiled = raw_enhancement.get("tiled_redraw")
                if (
                    isinstance(raw_tiled, dict)
                    and isinstance(raw_tiled.get("seed"), str)
                    and raw_tiled["seed"].strip().casefold() == "random"
                ):
                    preserved_redraw_random_seed = True
                raw_dlss5 = raw_enhancement.get("dlss5")
                if isinstance(raw_dlss5, dict):
                    if not (set(raw_dlss5) - {"enabled", "intensity"}):
                        raw_dlss5 = {**LEGACY_DLSS5_CONTROLS, **raw_dlss5}
                    raw_enhancement = {
                        **raw_enhancement,
                        "dlss5": {"position": "final", **raw_dlss5},
                    }
            enhancement = JobEnhancement.from_json(
                raw_enhancement,
                resolved_recipe_cfg,
            )
            enhancement.apply(
                resolved_recipe_cfg,
                validate_resources=False,
            )
            if validate_refiner and enhancement.blend.enabled and enhancement.blend.refiner_model:
                path = Path(resolve_model("upscale_models", enhancement.blend.refiner_model, inherited.model_root))
                if path.is_file():
                    try:
                        scale = upscale_model_scale(enhancement.blend.refiner_model, inherited.model_root)
                    except (OSError, ValueError) as exc:
                        raise InvalidRecipeRequest(str(exc)) from exc
                    if scale != 1:
                        raise InvalidRecipeRequest("blend refiner model must have a 1x scale")
        except InvalidJobRequest as exc:
            raise InvalidRecipeRequest(str(exc)) from exc
    settings = {
        "params": normalized,
        "output": _output(value.get("output")),
    }
    if enhancement is not None:
        enhancement_json = enhancement.as_json()
        if preserved_redraw_random_seed and isinstance(enhancement_json.get("tiled_redraw"), dict):
            enhancement_json["tiled_redraw"]["seed"] = "random"
        settings["enhancement"] = enhancement_json
    return settings, runtime, enhancement


@dataclass(frozen=True)
class Recipe:
    recipe_id: str
    name: str
    description: str
    settings: dict[str, Any]
    created_at: str
    updated_at: str
    workflow: str = "text-to-image"

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.recipe_id,
            "name": self.name,
            "description": self.description,
            "workflow": self.workflow,
            **self.settings,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class RecipeStore:
    """Thread-safe, atomically written recipe registry."""

    def __init__(
        self,
        state_dir: str | os.PathLike,
        *,
        filename: str = "recipes.json",
        default_recipe_id: str = "default",
        initial_config: WorkflowConfig | None = None,
    ):
        self.path = Path(state_dir).expanduser().resolve() / filename
        self._lock = threading.RLock()
        self._recipes: dict[str, Recipe] = {}
        self._loaded = False
        self._created_original = False
        self.original_recipe_id = self._validate_id(default_recipe_id)
        self.default_recipe_id = self.original_recipe_id
        self._initial_config = initial_config or WorkflowConfig()
        self._initial_seed: int | str = self._initial_config.seed

    @staticmethod
    def _validate_id(value: object) -> str:
        if (
            not isinstance(value, str)
            or not value
            or not value.isascii()
            or not all(char.isalnum() or char in "-_" for char in value)
        ):
            raise InvalidRecipeRequest("default recipe id is invalid")
        return value

    def initialize(
        self,
        config: WorkflowConfig,
        default_recipe_id: str | None = None,
        *,
        bootstrap_seed: int | str | None = None,
    ) -> bool:
        """Load the store, creating its immutable Original recipe if absent."""

        with self._lock:
            configured_id = self._validate_id(
                default_recipe_id or config.default_recipe_id
            )
            if self._loaded and configured_id != self.original_recipe_id:
                raise OSError(
                    "recipe store is already configured for "
                    f"original recipe {self.original_recipe_id!r}"
                )
            self.original_recipe_id = configured_id
            if not self._loaded:
                self.default_recipe_id = configured_id
            self._initial_config = config
            self._initial_seed = (
                config.seed if bootstrap_seed is None else bootstrap_seed
            )
            self._load_locked()
            return self._created_original

    def _original_from_config(
        self,
        config: WorkflowConfig,
    ) -> Recipe:
        normal = config.without_identity_references()
        validate_lora_trigger_policy(normal)
        model = Path(normal.dit_model_name).expanduser()
        if model.is_absolute():
            raise InvalidRecipeRequest(
                "params.model must be a model ID, not a path; "
                "cannot bootstrap Original from an absolute dit-model"
            )
        params = JobParameters.effective_json(normal)
        if (
            isinstance(self._initial_seed, str)
            and self._initial_seed.strip().lower() == "random"
        ):
            params["seed"] = "random"
        timestamp = _now()
        return self._normalize(
            {
                "id": self.original_recipe_id,
                "name": "Original",
                "description": "",
                "params": params,
                "enhancement": JobEnhancement.from_config(normal).as_json(),
                "output": {
                    "subdir": "",
                    "format": (
                        "jpg" if normal.extension == "jpeg"
                        else normal.extension
                    ),
                },
                "created_at": timestamp,
                "updated_at": timestamp,
            },
            existing=None,
            allow_server_fields=True,
            base_config=normal,
            allow_runtime_steps=True,
        )

    def _load_locked(self) -> None:
        if self._loaded:
            return
        if not self.path.is_file():
            original = self._original_from_config(self._initial_config)
            self._write_locked({original.recipe_id: original})
            self._recipes = {original.recipe_id: original}
            self._loaded = True
            self._created_original = True
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except OSError:
            raise
        except ValueError as exc:
            raise OSError(f"invalid recipe store {self.path}: {exc}") from exc
        if (
            not isinstance(payload, dict)
            or payload.get("version") != RECIPE_STORE_VERSION
        ):
            raise OSError(
                f"invalid recipe store {self.path}: unsupported version"
            )
        try:
            stored_original_id = self._validate_id(
                payload.get("original_recipe_id")
            )
            stored_default_id = self._validate_id(
                payload.get("default_recipe_id")
            )
        except InvalidRecipeRequest as exc:
            raise OSError(
                f"invalid recipe store {self.path}: {exc}"
            ) from exc
        if stored_original_id != self.original_recipe_id:
            raise OSError(
                f"invalid recipe store {self.path}: configured original "
                f"recipe {self.original_recipe_id!r} does not match "
                f"{stored_original_id!r}"
            )
        records = payload.get("recipes")
        if not isinstance(records, list):
            raise OSError(
                f"invalid recipe store {self.path}: recipes must be an array"
            )
        loaded: dict[str, Recipe] = {}
        migrated_decode_vae = False
        for record in records:
            try:
                recipe = self._normalize(
                    record,
                    existing=None,
                    allow_server_fields=True,
                    base_config=self._initial_config,
                    allow_runtime_steps=(
                        isinstance(record, dict)
                        and record.get("id") == self.original_recipe_id
                    ),
                )
            except InvalidRecipeRequest as exc:
                raise OSError(
                    f"invalid recipe store {self.path}: {exc}"
                ) from exc
            if (
                "decode_vae" not in record["params"]
                and "decode_vae" in recipe.settings["params"]
            ):
                migrated_decode_vae = True
            if recipe.recipe_id in loaded:
                raise OSError(
                    f"invalid recipe store {self.path}: duplicate id "
                    f"{recipe.recipe_id!r}"
                )
            if any(
                item.name.casefold() == recipe.name.casefold()
                for item in loaded.values()
            ):
                raise OSError(
                    f"invalid recipe store {self.path}: duplicate name "
                    f"{recipe.name!r}"
                )
            loaded[recipe.recipe_id] = recipe
        original = loaded.get(self.original_recipe_id)
        if original is None:
            raise OSError(
                f"invalid recipe store {self.path}: configured original "
                f"recipe {self.original_recipe_id!r} is missing"
            )
        if original.name not in {"Default", "Original"} or original.description:
            raise OSError(
                f"invalid recipe store {self.path}: protected Original "
                "recipe metadata is invalid"
            )
        if (
            "enhancement" not in original.settings
            or "format" not in original.settings["output"]
        ):
            raise OSError(
                f"invalid recipe store {self.path}: protected Original "
                "recipe is incomplete"
            )
        if any(
            "enhancement" not in recipe.settings
            or "format" not in recipe.settings["output"]
            for recipe in loaded.values()
        ):
            raise OSError(
                f"invalid recipe store {self.path}: recipe is incomplete"
            )
        if stored_default_id not in loaded:
            raise OSError(
                f"invalid recipe store {self.path}: selected default recipe "
                f"{stored_default_id!r} is missing"
            )
        if "format" not in loaded[stored_default_id].settings["output"]:
            raise OSError(
                f"invalid recipe store {self.path}: selected default recipe "
                "is incomplete"
            )
        self.default_recipe_id = stored_default_id
        self._recipes = loaded
        if migrated_decode_vae:
            self._write_locked(loaded)
        self._loaded = True

    @staticmethod
    def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
        atomic_write_text(
            path,
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        )

    def _write_locked(
        self,
        recipes: dict[str, Recipe],
    ) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": RECIPE_STORE_VERSION,
            "updated_at": _now(),
            "original_recipe_id": self.original_recipe_id,
            "default_recipe_id": self.default_recipe_id,
            "recipes": [
                recipe.as_json()
                for recipe in sorted(
                    recipes.values(),
                    key=lambda item: (item.name.casefold(), item.recipe_id),
                )
            ],
        }
        self._write_json_atomic(self.path, payload)

    def _normalize(
        self,
        value: object,
        *,
        existing: Recipe | None,
        allow_server_fields: bool = False,
        base_config: WorkflowConfig | None = None,
        allow_runtime_steps: bool = False,
    ) -> Recipe:
        if not isinstance(value, dict):
            raise InvalidRecipeRequest("request body must be a JSON object")
        allowed = {
            "id",
            "name",
            "description",
            "workflow",
            "params",
            "enhancement",
            "output",
            "created_at",
            "updated_at",
        }
        unknown = set(value) - allowed
        if unknown:
            raise InvalidRecipeRequest(
                f"unknown recipe field: {sorted(unknown)[0]}"
            )
        if not allow_server_fields:
            server_fields = set(value) & {"id", "created_at", "updated_at"}
            if server_fields:
                raise InvalidRecipeRequest(
                    f"{sorted(server_fields)[0]} is server-managed"
                )
        elif existing is None:
            missing_server_fields = {
                "id",
                "created_at",
                "updated_at",
            } - value.keys()
            if missing_server_fields:
                raise InvalidRecipeRequest(
                    f"stored recipe is missing "
                    f"{sorted(missing_server_fields)[0]}"
                )
        if not allow_server_fields:
            if value.get("enhancement") is None:
                raise InvalidRecipeRequest("enhancement is required")
            raw_output = value.get("output")
            if (
                not isinstance(raw_output, dict)
                or raw_output.get("format") is None
            ):
                raise InvalidRecipeRequest("output.format is required")
        name = _text(value.get("name"), "name", MAX_RECIPE_NAME)
        description = _text(
            value.get("description", ""),
            "description",
            MAX_RECIPE_DESCRIPTION,
            allow_empty=True,
        )
        settings, runtime, _enhancement = normalize_settings(
            {
                "params": value.get("params"),
                "enhancement": value.get("enhancement"),
                "output": value.get("output"),
            },
            base_config,
            allow_runtime_steps=allow_runtime_steps,
            validate_refiner=not allow_server_fields,
        )
        if runtime.loras is not None:
            try:
                assemble_effective_prompt(
                    "",
                    tuple(
                        LoraTriggerBucket(lora.name, lora.triggers)
                        for lora in runtime.loras
                    ),
                )
            except ValueError as exc:
                raise InvalidRecipeRequest(str(exc)) from exc
        timestamp = _now()
        recipe_id = existing.recipe_id if existing else uuid.uuid4().hex
        if allow_server_fields and existing is None:
            recipe_id = value.get("id", recipe_id)
        if (
            not isinstance(recipe_id, str)
            or not recipe_id
            or not recipe_id.isascii()
            or not all(char.isalnum() or char in "-_" for char in recipe_id)
        ):
            raise InvalidRecipeRequest("id is invalid")
        created_at = existing.created_at if existing else timestamp
        updated_at = timestamp
        if allow_server_fields and existing is None:
            created_at = _text(value["created_at"], "created_at", 64)
            updated_at = _text(value["updated_at"], "updated_at", 64)
        raw_workflow = value.get("workflow")
        if raw_workflow is not None and not isinstance(raw_workflow, str):
            raise InvalidRecipeRequest("workflow must be a string")
        from .workflows import infer_recipe_workflow
        try:
            workflow_id = infer_recipe_workflow(
                settings,
                raw_workflow.strip() if isinstance(raw_workflow, str) and raw_workflow.strip() else None,
            )
        except ValueError as exc:
            raise InvalidRecipeRequest(str(exc)) from exc
        return Recipe(
            recipe_id=recipe_id,
            name=name,
            description=description,
            settings=settings,
            created_at=created_at,
            updated_at=updated_at,
            workflow=workflow_id,
        )

    def get_default(self) -> Recipe:
        with self._lock:
            self._load_locked()
            try:
                return self._recipes[self.default_recipe_id]
            except KeyError as exc:  # Defensive: _load_locked enforces this.
                raise OSError(
                    f"configured default recipe {self.default_recipe_id!r} "
                    "is missing"
                ) from exc

    def get_original(self) -> Recipe:
        with self._lock:
            self._load_locked()
            try:
                return self._recipes[self.original_recipe_id]
            except KeyError as exc:  # Defensive: _load_locked enforces this.
                raise OSError(
                    f"configured original recipe {self.original_recipe_id!r} "
                    "is missing"
                ) from exc

    @staticmethod
    def _resolve_recipe(
        recipe: Recipe,
        base: WorkflowConfig,
        *,
        prompt: str | None = None,
        validate_resources: bool = False,
    ) -> WorkflowConfig:
        params = JobParameters.from_json(recipe.settings["params"])
        enhancement = JobEnhancement.from_json(
            recipe.settings.get("enhancement"),
            base,
        )
        resolved = params.apply_recipe(
            base,
            base.prompt if prompt is None else prompt,
            validate_model=validate_resources,
        )
        resolved = enhancement.apply(
            resolved,
            validate_resources=validate_resources,
        )
        output_format = recipe.settings.get("output", {}).get("format")
        if output_format is not None:
            resolved = replace(resolved, extension=output_format)
        validate_lora_trigger_policy(
            resolved,
            allow_missing_required={
                lora.name
                for lora in params.loras or ()
                if lora.trigger_disabled
            },
        )
        return resolved

    def resolve_default(
        self,
        base: WorkflowConfig,
        *,
        prompt: str | None = None,
        validate_resources: bool = False,
    ) -> WorkflowConfig:
        """Overlay the selected default recipe onto operational configuration."""

        recipe = self.get_default()
        resolved = self._resolve_recipe(
            recipe,
            base,
            prompt=prompt,
            validate_resources=validate_resources,
        )
        resolved._generation_recipe_revision = (
            f"{recipe.recipe_id}\0{recipe.updated_at}"
        )
        resolved._generation_recipe_uses_random_seed = (
            recipe.settings["params"]["seed"] == "random"
        )
        return resolved

    def default_output(self) -> dict[str, str]:
        output = self.get_default().settings["output"]
        return dict(output)

    def _validate_default_candidate(
        self,
        recipe: Recipe,
        base_config: WorkflowConfig,
    ) -> None:
        if "format" not in recipe.settings["output"]:
            raise InvalidRecipeRequest(
                "default recipe output.format is required"
            )
        try:
            self._resolve_recipe(
                recipe,
                base_config,
                validate_resources=True,
            )
        except InvalidJobRequest as exc:
            raise InvalidRecipeRequest(str(exc)) from exc

    def select_default(
        self,
        recipe_id: object,
        base_config: WorkflowConfig,
    ) -> Recipe:
        """Atomically select a saved recipe as the runtime default."""

        selected_id = self._validate_id(recipe_id)
        with self._lock:
            self._load_locked()
            recipe = self._recipes.get(selected_id)
            if recipe is None:
                raise RecipeNotFoundError(selected_id)
            self._validate_default_candidate(recipe, base_config)
            previous_id = self.default_recipe_id
            self.default_recipe_id = selected_id
            try:
                self._write_locked(self._recipes)
            except BaseException:
                self.default_recipe_id = previous_id
                raise
            return recipe

    def list(self) -> list[Recipe]:
        with self._lock:
            self._load_locked()
            return sorted(
                self._recipes.values(),
                key=lambda item: (item.name.casefold(), item.recipe_id),
            )

    def create(self, value: object) -> Recipe:
        with self._lock:
            self._load_locked()
            if len(self._recipes) >= MAX_RECIPES:
                raise InvalidRecipeRequest(
                    f"at most {MAX_RECIPES} recipes may be stored"
                )
            recipe = self._normalize(
                value,
                existing=None,
                base_config=self._initial_config,
            )
            if any(
                item.name.casefold() == recipe.name.casefold()
                for item in self._recipes.values()
            ):
                raise InvalidRecipeRequest(
                    f"a recipe named {recipe.name!r} already exists"
                )
            candidate = {**self._recipes, recipe.recipe_id: recipe}
            self._write_locked(candidate)
            self._recipes = candidate
            return recipe

    def update(
        self,
        recipe_id: str,
        value: object,
    ) -> Recipe:
        with self._lock:
            self._load_locked()
            existing = self._recipes.get(recipe_id)
            if existing is None:
                raise RecipeNotFoundError(recipe_id)
            if recipe_id == self.original_recipe_id:
                raise ProtectedRecipeError(
                    "the Original recipe cannot be updated"
                )
            recipe = self._normalize(
                value,
                existing=existing,
                base_config=self._initial_config,
            )
            if recipe_id == self.default_recipe_id:
                self._validate_default_candidate(
                    recipe,
                    self._initial_config,
                )
            if any(
                item.recipe_id != recipe_id
                and item.name.casefold() == recipe.name.casefold()
                for item in self._recipes.values()
            ):
                raise InvalidRecipeRequest(
                    f"a recipe named {recipe.name!r} already exists"
                )
            candidate = {**self._recipes, recipe_id: recipe}
            self._write_locked(candidate)
            self._recipes = candidate
            return recipe

    def delete(self, recipe_id: str) -> Recipe:
        with self._lock:
            self._load_locked()
            recipe = self._recipes.get(recipe_id)
            if recipe is None:
                raise RecipeNotFoundError(recipe_id)
            if recipe_id == self.original_recipe_id:
                raise ProtectedRecipeError(
                    "the Original recipe cannot be deleted"
                )
            if recipe_id == self.default_recipe_id:
                raise ProtectedRecipeError(
                    "the default recipe must be changed before it can be deleted"
                )
            candidate = {
                key: item
                for key, item in self._recipes.items()
                if key != recipe_id
            }
            self._write_locked(candidate)
            self._recipes = candidate
            return recipe

    def as_json(self) -> dict[str, Any]:
        recipes = self.list()
        return {
            "default_recipe_id": self.default_recipe_id,
            "original_recipe_id": self.original_recipe_id,
            "recipes": [recipe.as_json() for recipe in recipes],
            "total": len(recipes),
        }
