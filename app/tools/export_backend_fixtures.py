"""Export the backend JSON the Studio receives, for frontend tests.

The Studio must not restate per-model presets (steps, samplers, schedulers,
workflows, canvas limits), the service's request bounds or its default
recipe, so its tests consume exactly what ``/v1/defaults`` publishes. Run
after changing descriptors, sampling profiles, declared bundles, request
bounds or the configuration defaults:

    cd app && .venv/bin/python tools/export_backend_fixtures.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
FIXTURES = APP / "frontend" / "tests" / "fixtures"
FIXTURE = FIXTURES / "model-backends.json"
LIMITS_FIXTURE = FIXTURES / "composer-limits.json"
DEFAULTS_FIXTURE = FIXTURES / "generation-defaults.json"
OPTIONS_FIXTURE = FIXTURES / "composer-options.json"
WORKFLOW_CATALOG_FIXTURE = FIXTURES / "workflow-catalog.json"
#: The owner workspace jobs write to; ``/v1/defaults`` reports its area.
OUTPUT_ROOT = "/data/imago/media/workspaces/owner"
#: File name of the undeclared checkpoint exported for each backend that
#: accepts local finetunes, after the family directory and checkpoint prefix.
LOCAL_FINETUNE = "local-finetune__bf16.safetensors"


def models() -> dict[str, tuple[str, str | None]]:
    """Checkpoint -> (backend, declared name): every declared bundle's model,
    plus one undeclared local finetune of each backend that accepts them."""
    sys.path.insert(0, str(APP / "backend"))
    from imago.backends.registry import registered_descriptors
    from imago.bundles import declared_bundles

    selected = {bundle.model: (bundle.backend, bundle.name) for bundle in declared_bundles()}
    for descriptor in registered_descriptors():
        if descriptor.local_finetunes:
            prefix = next(iter(descriptor.checkpoint_prefixes), "")
            selected[f"{descriptor.family}/{prefix}{LOCAL_FINETUNE}"] = (descriptor.backend_id, None)
    return selected


def _dump(payload: object) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"


def declared_vaes() -> list[str]:
    """File names of every declared VAE and decode VAE, as the service lists
    the installed ones."""
    sys.path.insert(0, str(APP / "backend"))
    from imago.bundles import declared_bundles

    return sorted({
        component.name
        for bundle in declared_bundles()
        for component in bundle.components
        if component.role in {"vae", "decode_vae"}
    })


def render() -> str:
    sys.path.insert(0, str(APP / "backend"))
    from imago.composer_options import model_backend_payload

    decode_vaes = declared_vaes()
    return _dump({
        model: model_backend_payload(
            model,
            backend_id,
            decode_vaes=decode_vaes,
            declared_name=declared_name,
        )
        for model, (backend_id, declared_name) in models().items()
    })


def render_limits() -> str:
    sys.path.insert(0, str(APP / "backend"))
    from imago.composer_options import composer_limits

    return _dump(composer_limits())


def render_options() -> str:
    """``/v1/defaults`` options, without their limits, for a deployment with
    no models installed: what the service publishes whatever its library."""
    sys.path.insert(0, str(APP / "backend"))
    from imago.composer_options import build_composer_options
    from imago.workflow_config import WorkflowConfig

    with tempfile.TemporaryDirectory() as model_root:
        options = build_composer_options(WorkflowConfig(model_root=model_root))
    options.pop("limits")
    return _dump(options)


def render_workflow_catalog() -> str:
    sys.path.insert(0, str(APP / "backend"))
    from imago.api.routes.workflows import catalog_vocabulary

    return _dump(catalog_vocabulary())


def render_defaults() -> str:
    """``/v1/defaults`` without its options, for a service on the default
    configuration whose seed is random."""
    sys.path.insert(0, str(APP / "backend"))
    from imago.backends.registry import descriptor_for
    from imago.bundles import default_bundle
    from imago.composer_options import generation_defaults
    from imago.recipes import RecipeStore
    from imago.workflow_config import WorkflowConfig

    config = WorkflowConfig(
        job_output_dir=OUTPUT_ROOT,
        prompt_adherence_strength=descriptor_for(default_bundle().backend).default_prompt_adherence_strength,
    )
    with tempfile.TemporaryDirectory() as state:
        recipes = RecipeStore(state, default_recipe_id=config.default_recipe_id, initial_config=config)
        recipes.initialize(config, config.default_recipe_id, bootstrap_seed="random")
        return _dump(generation_defaults(config, recipes))


if __name__ == "__main__":
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for path, text in (
        (FIXTURE, render()),
        (LIMITS_FIXTURE, render_limits()),
        (DEFAULTS_FIXTURE, render_defaults()),
        (WORKFLOW_CATALOG_FIXTURE, render_workflow_catalog()),
        (OPTIONS_FIXTURE, render_options()),
    ):
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path.relative_to(APP)}")
