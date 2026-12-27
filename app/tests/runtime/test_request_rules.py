"""Request, configuration and plan rules shared by every path: the CLI and
TOML configuration, HTTP jobs, recipes and restored job snapshots."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from imago import metadata
from imago.cli_options import config_from_args, parse_args
from imago.job_requests import (
    InvalidJobRequest,
    JobEnhancement,
    JobParameters,
    restore_config,
    snapshot_config,
)
from imago.planning import resolve_execution_plan
from imago.profiles import get_profile, resolve_profile
from imago.recipes import normalize_settings
from imago.workflow_config import WorkflowConfig

IDEOGRAM = "ideogram46/ideogram_4.6_bf16.safetensors"


def _write(tmp_path, text: str):
    file = tmp_path / "imago.toml"
    file.write_text(text, encoding="utf-8")
    return file


def test_a_toml_model_override_takes_that_models_refine_preset(tmp_path):
    file = _write(
        tmp_path,
        'config-schema = 6\npipeline-profile = "maximum-detail"\nprofile-revision = 3\n'
        f'[pipeline-overrides]\ndit-model = "{IDEOGRAM}"\n',
    )
    cfg = config_from_args(parse_args(["--config", str(file)]))
    assert cfg.run_tiled_redraw is True
    assert (cfg.tiled_redraw_steps, cfg.tiled_redraw_sampler_name, cfg.tiled_redraw_scheduler) == (
        4, "euler", "logit_normal",
    )
    assert cfg.tiled_redraw_denoise == 0.35


def test_a_bundle_profile_keeps_its_models_refine_preset():
    values = resolve_profile("ideogram-46-dev")
    assert values["dit-model"] == IDEOGRAM
    assert values["tiled-redraw-scheduler"] == "logit_normal"
    # The default model's own profile is unchanged.
    assert get_profile("balanced").values["tiled-redraw-scheduler"] == "simple"


def test_a_bare_configuration_matches_the_default_profile():
    assert WorkflowConfig().prompt_adherence_strength == resolve_profile("balanced")["prompt-adherence-strength"]


def test_refine_steps_are_bounded_like_base_steps():
    cfg = WorkflowConfig()
    enhancement = JobEnhancement.from_json({"tiled_redraw": {"steps": 5000, "enabled": True}}, cfg)
    with pytest.raises(InvalidJobRequest, match="tiled-redraw-steps must be between 1 and 100"):
        enhancement.apply(cfg, validate_resources=False)


def test_a_snapshot_restores_the_configuration_exactly():
    cfg = WorkflowConfig(
        loras=[("a.safetensors", 0.5)],
        tiled_redraw_loras=(("b.safetensors", 0.25),),
    )
    restored = restore_config(json.loads(json.dumps(snapshot_config(cfg))))
    assert restored == cfg
    assert restored.tiled_redraw_loras == (("b.safetensors", 0.25),)
    assert restore_config(json.loads(json.dumps(snapshot_config(WorkflowConfig())))) == WorkflowConfig()


def test_a_snapshot_leaves_out_service_storage_and_sign_in_settings():
    cfg = WorkflowConfig(
        database_url="postgresql://user:secret@db/imago",
        storage_config={"provider": "azure-blob", "connection-string": "secret"},
        auth_config={"enabled": True, "providers": {"github": {"client-secret": "secret"}}},
    )
    snapshot = snapshot_config(cfg)
    assert not {"database_url", "storage_config", "auth_config"} & set(snapshot)
    assert "secret" not in json.dumps(snapshot)
    restored = restore_config(json.loads(json.dumps(snapshot)))
    assert restored.database_url is None
    assert restored.storage_config == {} and restored.auth_config == {}


def test_job_loras_are_pairs_as_every_other_path_holds_them():
    rendered = JobParameters.from_json(
        {"loras": [{"name": "a.safetensors", "strength": 0.5, "triggers": []}]},
    ).apply_recipe(WorkflowConfig(), "x")
    assert rendered.loras == [("a.safetensors", 0.5)]
    assert all(isinstance(entry, tuple) for entry in rendered.loras)


@pytest.mark.parametrize(
    ("section", "value"),
    [("tiled_redraw", "123"), ("tiled_redraw", " Random "), ("seedvr2", "123"), ("seedvr2", "random")],
)
def test_request_seeds_read_strings_alike(section, value):
    enhancement = JobEnhancement.from_json({section: {"seed": value}}, WorkflowConfig())
    seed = getattr(enhancement, section).seed
    assert isinstance(seed, int)
    if value == "123":
        assert seed == 123
    assert JobParameters.from_json({"seed": "123"}).seed == 123


@pytest.mark.parametrize(
    ("section", "value", "message"),
    [
        ("seedvr2", 1 << 32, "enhancement.seedvr2.seed must be an unsigned 32-bit integer or 'random'"),
        ("dlss5", "random", "enhancement.dlss5.seed must be an unsigned 32-bit integer"),
        ("tiled_redraw", -1, "enhancement.tiled_redraw.seed must be an unsigned 64-bit integer or 'random'"),
    ],
)
def test_request_seeds_are_bounded_by_their_stage(section, value, message):
    with pytest.raises(InvalidJobRequest, match=message):
        JobEnhancement.from_json({section: {"seed": value}}, WorkflowConfig())


def test_a_manifest_records_only_the_toggles_the_model_honours():
    cfg = WorkflowConfig(prompt="x")
    manifest = metadata.build_generation_manifest(cfg, "x", 64, 64, execution_plan=resolve_execution_plan(cfg))
    # Krea 2 honours VAE degridding only; it never runs snapback.
    assert manifest["base"]["vae_degrid"] is True
    assert "snapback" not in manifest["base"]
    assert "magic_prompt" not in manifest["base"]


def test_a_manifest_records_the_seedvr2_dtype_that_runs():
    import torch

    cfg = replace(WorkflowConfig(prompt="x"), dtype=torch.float16)
    cfg = replace(cfg, seedvr2=replace(cfg.seedvr2, dtype="bfloat16"))
    manifest = metadata.build_generation_manifest(cfg, "x", 64, 64, execution_plan=resolve_execution_plan(cfg))
    # SeedVR2 runs at the run's dtype (WorkflowConfig.resolve_seedvr2).
    assert cfg.resolve_seedvr2().dtype == "float16"
    assert manifest["stages"]["seedvr2"]["dtype"] == "float16"


def _recipe_params(**changes):
    return {
        "seed": 1, "width": 1024, "height": 1024, "steps": 8,
        "model": WorkflowConfig().dit_model_name, "negative_prompt": "",
        "negative_guidance_strength": 0.0, "negative_guidance_steps": 5,
        "cfg": 1.0, "sampler": "er_sde", "scheduler": "simple", "loras": [], **changes,
    }


def test_a_recipe_pins_the_models_own_prompt_adherence():
    settings, _runtime, _enhancement = normalize_settings({"params": _recipe_params()}, WorkflowConfig(loras=[]))
    assert settings["params"]["prompt_adherence_strength"] == 0.4
    # A workflow without prompt adherence pins it off.
    settings, _runtime, _enhancement = normalize_settings(
        {"params": _recipe_params(workflow="fast", steps=4, sampler="euler")}, WorkflowConfig(loras=[]),
    )
    assert settings["params"]["prompt_adherence_strength"] == 0.0


def test_a_recipe_takes_steps_outside_the_composer_range():
    # The composer's per-model range guides the Studio; any step count
    # sampling accepts renders, as it does for a job.
    settings, _runtime, _enhancement = normalize_settings(
        {"params": _recipe_params(steps=20)}, WorkflowConfig(loras=[]),
    )
    assert settings["params"]["steps"] == 20


def test_a_recipe_keeps_a_random_seedvr2_seed():
    settings, _runtime, enhancement = normalize_settings(
        {
            "params": _recipe_params(),
            "enhancement": {"preset": "seedvr2", "seedvr2": {"seed": "random"}},
        },
        WorkflowConfig(loras=[]),
    )
    assert settings["enhancement"]["seedvr2"]["seed"] == "random"
    assert isinstance(enhancement.seedvr2.seed, int)


def test_an_enhancement_preset_matches_its_processing_type():
    cfg = WorkflowConfig()
    assert JobEnhancement.from_config(cfg).preset == "seedvr2-blend"
    assert JobEnhancement.from_config(replace(cfg, run_seedvr2=False, run_blend=False)).preset == "base-only"
    assert JobEnhancement.from_config(replace(cfg, run_blend=False)).preset == "seedvr2"


def test_a_plan_builds_its_stage_graphs_once():
    plan = resolve_execution_plan(WorkflowConfig())
    assert plan.program_graph is plan.program_graph
    assert plan.render_graph is plan.render_graph
    assert plan.as_json()["program_graph"] == plan.program_graph.as_json()
