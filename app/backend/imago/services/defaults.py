"""Live generation defaults, recipes, and cached model-library options."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .. import composer_options
from ..backends.base import FEATURE_SETTINGS
from ..comparisons import comparison_options
from ..composer_options import _ModelLibraryCache, generation_defaults
from ..recipes import InvalidRecipeRequest, Recipe, RecipeStore

if TYPE_CHECKING:
    from ..workflow_config import WorkflowConfig

logger = logging.getLogger(__name__)

_ORIGINAL_BUILD_COMPOSER_OPTIONS = composer_options.build_composer_options
_ORIGINAL_BUILD_LORA_COLLECTIONS = composer_options.build_lora_collections

_LIVE_CONFIG_FIELDS: tuple[str, ...] = (
    "prompt",
    "seed",
    "acceleration_mode",
    "width",
    "height",
    "steps",
    "workflow",
    "dit_model_name",
    "decode_vae_name",
    "extension",
    "negative_prompt",
    "prompt_style",
    "prompt_prefix",
    "negative_guidance_strength",
    "negative_guidance_steps",
    "prompt_adherence_strength",
    "cfg",
    "sampler_name",
    "scheduler",
    "visual_relay_mode",
    "visual_relay_source_prefix",
    "visual_relay_target_prefix",
    "run_final_cleanup",
    "final_cleanup_strength",
    "restoration_mode",
    "restoration_strength",
    "run_tonal_balance",
    "vae_degrid",
    "magic_prompt",
    "snapback",
    "loras",
    "lora_trigger_buckets",
    "enhancement_preset",
    "enhancement_revision",
    "upscale_model_name",
    "tiled_redraw_upscale_by",
    "tiled_redraw_steps",
    "tiled_redraw_sampler_name",
    "tiled_redraw_scheduler",
    "tiled_redraw_denoise",
    "tiled_redraw_traversal",
    "tiled_redraw_seed",
    "tiled_redraw_model_name",
    "tiled_redraw_loras",
    "run_tiled_redraw",
    "run_color_match",
    "color_match_method",
    "color_match_strength",
    "run_seedvr2",
    "run_blend",
    "blend_upscale_model_name",
    "blend_refiner_model_name",
    "blend_factor",
    "blend_mode",
    "run_model_upscale",
    "model_upscale_name",
    "model_upscale_resolution",
    "run_dlss5",
    "dlss5_position",
    "dlss5_intensity",
    "dlss5_style",
    "dlss5_tone",
    "dlss5_structure",
    "dlss5_skin",
    "dlss5_auto_mask",
    "dlss5_seed",
    *dict.fromkeys(
        name
        for settings in FEATURE_SETTINGS.values()
        for name in settings.off
    ),
)


class DefaultsService:
    """Owns live generation defaults, recipe mutations, and option caches."""

    def __init__(
        self,
        *,
        recipes: RecipeStore,
        job_config: WorkflowConfig | None,
        config_path: str | os.PathLike[str] | None = None,
        config_valid: dict[str, str] | None = None,
    ) -> None:
        self.recipes = recipes
        self.job_config = job_config
        self.config_path = (
            Path(config_path).expanduser() if config_path is not None else None
        )
        self.config_valid = dict(config_valid or {})
        self.lock = threading.RLock()
        # Late-bound lambdas keep module-level builders patchable in tests.
        self._loras_cache = _ModelLibraryCache(
            lambda cfg: composer_options.build_lora_collections(cfg),
        )
        self._composer_cache = _ModelLibraryCache(self._build_composer_options)
        self._comparison_options_cache = _ModelLibraryCache(
            lambda cfg: comparison_options(cfg),
        )
        if self.job_config is not None:
            self.job_config._generation_defaults_lock = self.lock
            self.recipes.initialize(
                self.job_config,
                self.job_config.default_recipe_id,
            )
            resolved = self.recipes.resolve_default(
                self.job_config,
                prompt=self.job_config.prompt,
            )
            self.replace_live_config(resolved)

    def config_snapshot(self) -> WorkflowConfig:
        """Return a tear-free copy of the live generation configuration."""
        if self.job_config is None:
            raise InvalidRecipeRequest(
                "generation defaults require a configured service"
            )
        return self.job_config.snapshot()

    def _build_composer_options(self, cfg: WorkflowConfig) -> dict[str, Any]:
        builder = composer_options.build_composer_options
        if builder is _ORIGINAL_BUILD_COMPOSER_OPTIONS:
            return builder(
                cfg,
                lora_collections=self.loras(cfg)["lora_collections"],
            )
        return builder(cfg)

    def peek_loras(self, cfg: WorkflowConfig | None = None) -> dict[str, Any] | None:
        if composer_options.build_lora_collections is not _ORIGINAL_BUILD_LORA_COLLECTIONS:
            return None
        target = cfg if cfg is not None else self.config_snapshot()
        return self._loras_cache.peek(target)

    def loras(self, cfg: WorkflowConfig | None = None) -> dict[str, Any]:
        target = cfg if cfg is not None else self.config_snapshot()
        return self._loras_cache.get(target)

    def peek_composer_options(
        self, cfg: WorkflowConfig | None = None
    ) -> dict[str, Any] | None:
        if composer_options.build_composer_options is not _ORIGINAL_BUILD_COMPOSER_OPTIONS:
            return None
        target = cfg if cfg is not None else self.config_snapshot()
        return self._composer_cache.peek(target)

    def composer_options(self, cfg: WorkflowConfig | None = None) -> dict[str, Any]:
        target = cfg if cfg is not None else self.config_snapshot()
        return self._composer_cache.get(target)

    def peek_comparison_options(
        self, cfg: WorkflowConfig | None = None
    ) -> dict[str, Any] | None:
        target = cfg if cfg is not None else self.config_snapshot()
        return self._comparison_options_cache.peek(target)

    def comparison_options(self, cfg: WorkflowConfig | None = None) -> dict[str, Any]:
        target = cfg if cfg is not None else self.config_snapshot()
        return self._comparison_options_cache.get(target)

    def defaults_payload(self, *, include_options: bool = True) -> dict[str, Any]:
        if self.job_config is None:
            raise InvalidRecipeRequest(
                "generation defaults require a configured service"
            )
        payload = generation_defaults(self.job_config, self.recipes)
        if include_options:
            payload["options"] = self.composer_options(self.job_config)
        return payload

    def get_defaults(self) -> dict[str, Any]:
        """Build the complete ``GET /v1/defaults`` payload without holding locks during scans."""
        with self.lock:
            payload = self.defaults_payload(include_options=False)
            snapshot = self.config_snapshot()
        payload["options"] = self.composer_options(snapshot)
        return payload

    def select_default_recipe(self, value: object) -> dict[str, Any]:
        if self.job_config is None:
            raise InvalidRecipeRequest(
                "generation defaults require a configured service"
            )
        if not isinstance(value, dict):
            raise InvalidRecipeRequest("request body must be a JSON object")
        unknown = set(value) - {"recipe_id"}
        if unknown:
            raise InvalidRecipeRequest(
                f"unknown defaults field: {sorted(unknown)[0]}"
            )
        if "recipe_id" not in value:
            raise InvalidRecipeRequest("default selection is missing recipe_id")
        with self.lock:
            self.recipes.select_default(
                value["recipe_id"],
                self.job_config,
            )
            resolved = self.recipes.resolve_default(self.job_config)
            self.replace_live_config(resolved)
            payload = self.defaults_payload(include_options=False)
            snapshot = self.job_config.snapshot()
        payload["options"] = self.composer_options(snapshot)
        return payload

    def update_recipe(self, recipe_id: str, value: object) -> Recipe:
        if (
            recipe_id == self.recipes.default_recipe_id
            and self.job_config is None
        ):
            raise InvalidRecipeRequest(
                "generation defaults require a configured service"
            )
        with self.lock:
            recipe = self.recipes.update(recipe_id, value)
            if recipe_id == self.recipes.default_recipe_id:
                resolved = self.recipes.resolve_default(
                    self.job_config,
                    validate_resources=True,
                )
                self.replace_live_config(resolved)
            return recipe

    def replace_live_config(self, resolved: WorkflowConfig) -> None:
        if self.job_config is None:
            raise InvalidRecipeRequest(
                "generation defaults require a configured service"
            )
        for name in _LIVE_CONFIG_FIELDS:
            setattr(self.job_config, name, getattr(resolved, name))
        self.job_config.seedvr2 = resolved.seedvr2
        revision = getattr(resolved, "_generation_recipe_revision", None)
        if revision is not None:
            self.job_config._generation_recipe_revision = revision

    def warm_caches(self, *, include_comparisons: bool = False) -> None:
        """Warm Studio and comparison option caches off the startup path."""
        try:
            snapshot = self.config_snapshot()
            self.loras(snapshot)
            self.composer_options(snapshot)
            if include_comparisons:
                self.comparison_options(snapshot)
        except Exception:
            logger.warning("could not pre-build composer options", exc_info=True)
