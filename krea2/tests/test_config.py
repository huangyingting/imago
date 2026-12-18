"""TOML configuration and the intentionally small public CLI."""

from __future__ import annotations

import json
import os
import threading
import tomllib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import krea2pipe.cli as cli
from krea2pipe import config as config_module
from krea2pipe.cli import config_from_args, main, parse_args
from krea2pipe.profiles import PROFILE_MANAGED_KEYS
from krea2pipe.recipes import RecipeStore


_PROFILE_METADATA = {
    "config-schema",
    "pipeline-profile",
    "profile-revision",
    "identity-edit",
}


def _write_config(file: Path, text: str) -> None:
    """Write concise test input as a complete schema-3 configuration."""
    raw = tomllib.loads(text)
    keys = set(raw)
    if keys & _PROFILE_METADATA:
        Path.write_text(file, text)
        return

    overrides = {
        key: value
        for key, value in raw.items()
        if key in PROFILE_MANAGED_KEYS
    }
    operational = {
        key: value
        for key, value in raw.items()
        if key not in overrides
    }
    identity_edit = bool(
        keys
        & {
            "edit-subject-image",
            "edit-scene-image",
        }
    )
    values = {
        "config-schema": 3,
        "pipeline-profile": "balanced",
        "profile-revision": 1,
        "identity-edit": identity_edit,
        **operational,
    }
    Path.write_text(
        file,
        config_module._render_mapping(values, overrides or None),
    )


def test_toml_config_supplies_service_options(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'prompt-mode = "source"\n'
        'sources = ["/data/prompts"]\n'
        'media-dir = "/data/media"\n'
        "reconcile-interval = 30\n"
        "steps = 6\n"
    )
    args = parse_args(["--config", str(file)])
    assert args.sources == ["/data/prompts"]
    assert args.output_dir == "/data/media/source"
    assert args.job_output_dir == "/data/media/jobs"
    assert args.reconcile_interval == 30
    assert args.steps == 6


def test_dlss_service_profile_and_toml_overrides(tmp_path):
    file = tmp_path / "dlss.toml"
    file.write_text(
        'config-schema = 3\n'
        'pipeline-profile = "model-upscale-dlss5"\n'
        'profile-revision = 1\n'
        'identity-edit = false\n'
        '[pipeline-overrides]\n'
        'dlss5-position = "before-upscale"\n'
        'dlss5-intensity = 0.6\n'
        'dlss5-style = 2\n'
        'dlss5-tone = 1.4\n'
        'dlss5-structure = 0.8\n'
        'dlss5-skin = 0.2\n'
        'dlss5-auto-mask = false\n'
        'dlss5-seed = 123\n'
        'model-upscale-resolution = 2048\n'
    )
    cfg = config_from_args(parse_args(["--config", str(file)]))
    assert cfg.run_dlss5 and cfg.run_model_upscale
    assert cfg.dlss5_position == "before-upscale"
    assert cfg.dlss5_intensity == 0.6
    assert cfg.dlss5_style == 2
    assert cfg.dlss5_tone == 1.4
    assert cfg.dlss5_structure == 0.8
    assert cfg.dlss5_skin == 0.2
    assert cfg.dlss5_auto_mask is False
    assert cfg.dlss5_seed == 123
    assert cfg.model_upscale_resolution == 2048
    assert not cfg.run_seedvr2 and not cfg.run_blend and not cfg.run_tiled_redraw


def test_recipe_bootstrap_prunes_generation_keys_but_keeps_operations(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'prompt-mode = "source"\n'
        'sources = ["/data/prompts"]\n'
        'state-dir = "/data/state"\n'
        'media-dir = "/data/media"\n'
        'subdir = "source/%hostname"\n'
        'extension = "png"\n'
        "seed = 42\n"
        "width = 1024\n"
        "height = 1536\n"
        "steps = 10\n"
        'sampler = "euler"\n'
        "run-tiled-redraw = false\n"
        "tiled-redraw-seed = 43\n"
        "seedvr2-seed = 44\n"
    )
    parser = cli.build_config_parser()
    original = file.read_text()

    removed = config_module.prune_recipe_generation_settings(
        file,
        config_module.config_options(parser),
        "stable-default",
    )
    parsed = tomllib.loads(file.read_text())

    assert {
        "seed",
        "width",
        "height",
        "steps",
        "sampler",
        "tiled-redraw-seed",
        "seedvr2-seed",
    } <= set(removed)
    assert parsed["default-recipe-id"] == "stable-default"
    assert parsed["prompt-mode"] == "source"
    assert parsed["sources"] == ["/data/prompts"]
    assert parsed["state-dir"] == "/data/state"
    assert parsed["media-dir"] == "/data/media"
    assert parsed["subdir"] == "source/%hostname"
    assert parsed["extension"] == "png"
    assert "seed" not in parsed
    assert "pipeline-overrides" not in parsed
    backups = list(tmp_path.glob("krea2pipe.toml.bak.*"))
    assert len(backups) == 1
    assert backups[0].read_text() == original
    assert config_from_args(
        parse_args(["--config", str(file)])
    ).default_recipe_id == "stable-default"


def test_toml_rejects_an_invalid_default_recipe_id(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(file, 'default-recipe-id = "../default"\n')

    with pytest.raises(SystemExit, match="default-recipe-id is invalid"):
        config_from_args(parse_args(["--config", str(file)]))


def test_one_shot_prompt_keeps_toml_generation_settings(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'prompt-mode = "source"\n'
        'sources = ["/config/prompts"]\n'
        "reconcile-interval = 30\n"
        "steps = 6\n"
    )
    args = parse_args(["--config", str(file), "--prompt", "a fox"])
    assert args.sources == ["/config/prompts"]
    assert args.reconcile_interval == 30
    assert args.steps == 6
    assert args.prompt == "a fox"


def test_negative_prompt_supports_toml_and_cli_override(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'negative-prompt = "extra fingers, watermark"\n',
    )

    configured = parse_args(["--config", str(file)])
    overridden = parse_args([
        "--config",
        str(file),
        "--prompt",
        "a portrait",
        "--negative-prompt",
        "blurry face",
    ])

    assert configured.negative_prompt == "extra fingers, watermark"
    assert overridden.negative_prompt == "blurry face"


def test_negative_prompt_defaults_to_disabled_when_omitted_or_empty(tmp_path):
    omitted = tmp_path / "omitted.toml"
    empty = tmp_path / "empty.toml"
    _write_config(omitted, "")
    _write_config(empty, 'negative-prompt = ""\n')

    assert parse_args(["--config", str(omitted)]).negative_prompt == ""
    assert parse_args(["--config", str(empty)]).negative_prompt == ""


def test_config_rejects_unknown_options(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(file, "stpes = 8\n")
    with pytest.raises(SystemExit, match="unknown option 'stpes'"):
        parse_args(["--config", str(file)])


def test_config_rejects_non_toml_files(tmp_path):
    file = tmp_path / "krea2pipe.yaml"
    Path.write_text(file, "source: /data/prompts\n")
    with pytest.raises(SystemExit, match=r"configuration must be a \.toml file"):
        parse_args(["--config", str(file)])


def test_config_rejects_implicit_schema_v1(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    Path.write_text(file, 'media-dir = "media"\n')

    with pytest.raises(
        SystemExit,
        match="schema-3 configuration requires",
    ):
        parse_args(["--config", str(file)])


@pytest.mark.parametrize("option", [
    ["/data/prompts"],
    ["--theme", "forest"],
    ["--watch", "5"],
    ["--reconcile-interval", "5"],
    ["--batch-size", "2"],
    ["--device", "cpu"],
])
def test_public_cli_rejects_configuration_switches(option):
    with pytest.raises(SystemExit):
        parse_args(option)


def test_generate_config_writes_profile_selector_and_round_trips(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    assert main(["--generate-config", str(file)]) == 0

    with file.open("rb") as fh:
        generated = tomllib.load(fh)
    assert generated["config-schema"] == 3
    assert generated["pipeline-profile"] == "balanced"
    assert generated["profile-revision"] == 1
    assert generated["identity-edit"] is False
    assert generated["default-recipe-id"] == "default"
    assert generated["batch-size"] == 1
    for managed in (
        "aspect-ratio",
        "megapixels",
        "steps",
        "sampler",
        "scheduler",
        "seed-variance-strength",
        "prompt-adherence-strength",
        "dit-model",
        "text-encoder-model",
        "loras",
        "run-tiled-redraw",
        "run-seedvr2",
        "run-blend",
    ):
        assert managed not in generated
    assert generated["log-level"] == "INFO"
    assert "log-file = " in file.read_text()
    assert "seed" not in generated
    assert "tiled-redraw-seed" not in generated
    assert "seedvr2-seed" not in generated
    assert generated["prompt-mode"] == "source"
    from krea2pipe.prompting import EXPANSION_SYSTEM_PROMPT

    assert generated["theme-system-prompt"] == EXPANSION_SYSTEM_PROMPT
    assert "prompt-count" not in generated
    assert "reconcile-interval" not in generated
    assert "# prompt-count = 0" in file.read_text()
    assert "# reconcile-interval = 300" in file.read_text()
    assert "# theme = " in file.read_text()
    assert "# sources = " in file.read_text()
    assert "source-ignore" not in file.read_text()
    assert "source-file-regex" not in file.read_text()
    assert "source-modified-after" not in file.read_text()
    assert "\nprompt = " not in file.read_text()
    assert 'prompt-mode = "source"\n\n# SOURCE MODE' in file.read_text()
    assert "\n\n# THEME MODE" in file.read_text()
    documented = file.read_text().replace("\n# ", " ")
    assert "SOURCE MODE: Git-style glob list where normal entries include" in documented
    assert "relative entries resolve from the process working directory" in documented
    assert "Both listeners deliberately accept only numeric loopback" in documented
    assert "mcp-public-base-url" not in file.read_text()
    assert "Source service mode requires a positive reconcile-interval" in documented
    assert "# increase VRAM usage" in file.read_text()
    from krea2pipe.workflow import WorkflowConfig

    assert generated["model-root"] == WorkflowConfig().model_root
    assert generated["state-dir"] == "state"
    assert generated["media-dir"] == "media"
    assert "output-dir" not in generated
    assert "job-output-dir" not in generated
    assert generated["subdir"] == "%hostname"
    assert generated["service-mode"] is False
    assert generated["api-host"] == "127.0.0.1"
    assert generated["api-port"] == 8787
    assert generated["idle-generation"] is False
    assert generated["idle-prompt-seed"] == "random"
    assert "idle-output-dir" not in generated

    args = parse_args(["--config", str(file)])
    assert args.config_schema == 3
    assert args.pipeline_profile == "balanced"
    assert args.profile_revision == 1
    assert args.identity_edit is False
    assert args.batch_size == 1
    assert args.steps == 8
    assert args.sampler_name == "er_sde"
    assert args.seed_variance_strength == 0.0
    assert args.prompt_adherence_strength == 0.0
    assert args.run_seedvr2 is True
    assert args.state_dir == "state"
    assert args.output_dir == "media/source"
    assert args.job_output_dir == "media/jobs"
    assert args.idle_output_dir == "media/idle"
    assert args.probe_output_dir == "media/evaluations"
    assert args.service_mode is False
    cfg = config_from_args(args)
    assert cfg.config_schema == 3
    assert cfg.pipeline_profile == "balanced"
    assert cfg.profile_revision == 1
    assert 0 <= cfg.seed <= cli.MAX_SEED
    assert 0 <= cfg.tiled_redraw_seed <= cli.MAX_SEED
    assert 0 <= cfg.seedvr2.seed <= cli.MAX_SEEDVR2


def test_profile_overrides_take_precedence_and_stay_scoped(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        "config-schema = 3\n"
        'pipeline-profile = "balanced"\n'
        "profile-revision = 1\n"
        "identity-edit = false\n"
        'media-dir = "custom-media"\n\n'
        "[pipeline-overrides]\n"
        "steps = 6\n"
        'sampler = "euler"\n'
    )

    args = parse_args(["--config", str(file)])

    assert args.steps == 6
    assert args.sampler_name == "euler"
    assert args.run_tiled_redraw is False
    assert args.run_seedvr2 is True
    assert args.output_dir == "custom-media/source"


def test_profile_rejects_managed_setting_at_top_level(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        "config-schema = 3\n"
        'pipeline-profile = "balanced"\n'
        "profile-revision = 1\n"
        "identity-edit = false\n"
        "steps = 6\n"
    )

    with pytest.raises(SystemExit, match="must be moved to"):
        parse_args(["--config", str(file)])


@pytest.mark.parametrize(
    "metadata",
    [
        "config-schema = 3\n",
        "profile-revision = 1\n",
        "identity-edit = false\n",
    ],
)
def test_profile_metadata_requires_complete_schema_3_header(tmp_path, metadata):
    file = tmp_path / "krea2pipe.toml"
    _write_config(file, metadata)

    with pytest.raises(SystemExit, match="schema-3 configuration requires"):
        parse_args(["--config", str(file)])


def test_profile_metadata_rejects_underscore_spellings(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        "config_schema = 3\n"
        'pipeline_profile = "balanced"\n'
        "profile_revision = 1\n"
        "identity_edit = false\n"
    )

    with pytest.raises(SystemExit, match="unknown option 'config_schema'"):
        parse_args(["--config", str(file)])


def test_apply_profile_replaces_pipeline_overrides_and_preserves_operations(
    tmp_path,
):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'media-dir = "kept-media"\n'
        'log-level = "DEBUG"\n'
        'dit-model = "custom-dit.safetensors"\n'
        'text-encoder-model = "custom-text.safetensors"\n'
        "steps = 3\n"
        "run-tiled-redraw = true\n"
    )

    assert main([
        "--config",
        str(file),
        "--apply-profile",
        "balanced",
    ]) == 0

    migrated = tomllib.loads(file.read_text())
    assert migrated["config-schema"] == 3
    assert migrated["pipeline-profile"] == "balanced"
    assert migrated["profile-revision"] == 1
    assert migrated["media-dir"] == "kept-media"
    assert migrated["log-level"] == "DEBUG"
    assert "dit-model" not in migrated
    assert "text-encoder-model" not in migrated
    assert "steps" not in migrated
    assert "run-tiled-redraw" not in migrated
    assert len(list(tmp_path.glob("krea2pipe.toml.bak.*"))) == 1
    assert parse_args(["--config", str(file)]).run_tiled_redraw is False


def test_apply_profile_replaces_unresolvable_profile_metadata(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        "config-schema = 3\n"
        'pipeline-profile = "removed-profile"\n'
        "profile-revision = 1\n"
        "identity-edit = false\n"
        'media-dir = "kept-media"\n',
    )

    assert main([
        "--config",
        str(file),
        "--apply-profile",
        "balanced",
    ]) == 0

    stored = tomllib.loads(file.read_text())
    assert stored["pipeline-profile"] == "balanced"
    assert stored["media-dir"] == "kept-media"


def test_apply_profile_rejects_implicit_schema_v1(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    Path.write_text(file, 'media-dir = "media"\n')

    with pytest.raises(
        SystemExit,
        match="schema-3 configuration requires",
    ):
        main([
            "--config",
            str(file),
            "--apply-profile",
            "balanced",
        ])


def test_apply_profile_can_enable_identity_edit_with_reference(tmp_path):
    reference = tmp_path / "reference.jpg"
    reference.write_bytes(b"reference")
    file = tmp_path / "krea2pipe.toml"
    _write_config(file, 'media-dir = "media"\n')

    assert main([
        "--config",
        str(file),
        "--apply-profile",
        "balanced",
        "--identity-reference",
        str(reference),
    ]) == 0

    args = parse_args(["--config", str(file)])
    cfg = config_from_args(args)
    assert args.pipeline_profile == "balanced"
    assert args.identity_edit is True
    assert cfg.edit_subject_image == str(reference)
    assert cfg.sampler_name == "er_sde"
    identity_cfg = cfg.with_identity_references(reference)
    assert identity_cfg.sampler_name == "euler"
    assert identity_cfg.loras == []
    assert cfg.edit_grounding_px == 512


def test_service_profiles_are_canonical_and_composed(capsys):
    assert main(["--list-profiles"]) == 0
    listed = capsys.readouterr().out
    assert "fast@1" in listed
    assert "balanced@1" in listed
    assert "maximum-detail@3" in listed
    assert "visual-relay@1" in listed
    assert "visual-relay-4k@1" in listed
    assert "balanced@1 (default)" in listed

    assert main(["--show-profile", "balanced"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert "identity_edit" not in shown
    assert shown["settings"]["run-tiled-redraw"] is False
    assert shown["settings"]["sampler"] == "er_sde"
    assert shown["settings"]["scheduler"] == "simple"
    assert shown["settings"]["loras"] == [
        {
            "name": (
                "styles/"
                "krea2-atmospheric-photography__v1.0.0.safetensors"
            ),
            "strength": 0.5,
        }
    ]
    assert shown["identity_edit_layer"]["edit-lora"] == (
        "_internal/conradlocke-identity-edit__v1.2.0.safetensors"
    )
    assert shown["identity_edit_layer"]["edit-subject-boost"] == 1.0
    assert shown["identity_edit_layer"]["edit-scene-boost"] == 1.0

    assert main(["--show-profile", "visual-relay"]) == 0
    relay = json.loads(capsys.readouterr().out)
    assert relay["settings"]["visual-relay-mode"] == "fast"
    assert relay["settings"]["dit-model"] == (
        "moodyKrea2Mix_v70BF16.safetensors"
    )
    assert relay["settings"]["sampler"] == "er_sde"
    assert relay["settings"]["scheduler"] == "simple"
    assert relay["settings"]["loras"] == []

    assert main(["--show-profile", "visual-relay-4k"]) == 0
    relay_4k = json.loads(capsys.readouterr().out)
    assert relay_4k["settings"]["visual-relay-mode"] == "fast"
    assert relay_4k["settings"]["run-seedvr2"] is True
    assert relay_4k["settings"]["run-blend"] is True

    assert main(["--show-profile", "maximum-detail"]) == 0
    maximum = json.loads(capsys.readouterr().out)
    assert maximum["settings"]["megapixels"] == 1.5
    assert maximum["settings"]["sampler"] == "er_sde"
    assert maximum["settings"]["scheduler"] == "simple"
    assert maximum["settings"]["run-tiled-redraw"] is True
    assert maximum["settings"]["run-color-match"] is True
    assert maximum["settings"]["run-seedvr2"] is True
    assert maximum["settings"]["run-blend"] is True
    assert maximum["settings"]["blend-factor"] == 0.4
    assert maximum["settings"]["blend-refiner-model"] == ""

def test_identity_edit_is_an_overlay_on_composable_service_bundle(tmp_path):
    reference = tmp_path / "reference.jpg"
    reference.write_bytes(b"reference")
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        "config-schema = 3\n"
        'pipeline-profile = "balanced"\n'
        "profile-revision = 1\n"
        "identity-edit = true\n"
        f'edit-subject-image = "{reference}"\n'
    )

    cfg = config_from_args(parse_args(["--config", str(file)]))

    assert cfg.pipeline_profile == "balanced"
    assert cfg.enhancement_preset == "seedvr2-blend"
    assert cfg.edit_subject_image == str(reference)
    assert cfg.sampler_name == "er_sde"
    assert cfg.with_identity_references(reference).sampler_name == "euler"
    assert cfg.run_seedvr2 is True
    assert cfg.run_blend is True


def test_enable_identity_edit_requires_reference(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(file, 'media-dir = "media"\n')

    with pytest.raises(SystemExit, match="requires edit-subject-image"):
        main([
            "--config",
            str(file),
            "--apply-profile",
            "balanced",
            "--enable-identity-edit",
        ])


def test_enable_identity_edit_keeps_role_based_references(tmp_path):
    scene = tmp_path / "scene.jpg"
    subject = tmp_path / "subject.jpg"
    scene.write_bytes(b"scene")
    subject.write_bytes(b"subject")
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        f'edit-scene-image = "{scene}"\n'
        f'edit-subject-image = "{subject}"\n'
        'media-dir = "media"\n'
    )

    assert main([
        "--config",
        str(file),
        "--apply-profile",
        "balanced",
        "--enable-identity-edit",
    ]) == 0

    stored = tomllib.loads(file.read_text())
    assert stored["pipeline-profile"] == "balanced"
    assert stored["identity-edit"] is True
    assert stored["edit-subject-image"] == str(subject)
    assert stored["edit-scene-image"] == str(scene)
    assert config_from_args(
        parse_args(["--config", str(file)])
    ).edit_subject_image == str(subject)


def test_disabling_identity_edit_keeps_profile_and_reference(tmp_path):
    reference = tmp_path / "reference.jpg"
    reference.write_bytes(b"reference")
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        "config-schema = 3\n"
        'pipeline-profile = "balanced"\n'
        "profile-revision = 1\n"
        "identity-edit = true\n"
        f'edit-subject-image = "{reference}"\n'
    )

    assert main([
        "--config",
        str(file),
        "--disable-identity-edit",
    ]) == 0

    stored = tomllib.loads(file.read_text())
    assert stored["pipeline-profile"] == "balanced"
    assert stored["identity-edit"] is False
    assert stored["edit-subject-image"] == str(reference)
    assert (
        config_from_args(
            parse_args(["--config", str(file)])
        ).edit_subject_image
        is None
    )


def test_applying_base_profile_disables_identity_and_keeps_reference(tmp_path):
    reference = tmp_path / "reference.jpg"
    reference.write_bytes(b"reference")
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        "config-schema = 3\n"
        'pipeline-profile = "balanced"\n'
        "profile-revision = 1\n"
        "identity-edit = true\n"
        f'edit-subject-image = "{reference}"\n'
    )

    assert main([
        "--config",
        str(file),
        "--apply-profile",
        "balanced",
    ]) == 0

    stored = tomllib.loads(file.read_text())
    assert stored["pipeline-profile"] == "balanced"
    assert stored["identity-edit"] is False
    assert stored["edit-subject-image"] == str(reference)


def test_tiled_redraw_profile_rejects_identity_reference(tmp_path):
    reference = tmp_path / "reference.jpg"
    reference.write_bytes(b"reference")
    file = tmp_path / "krea2pipe.toml"
    _write_config(file, 'media-dir = "media"\n')

    with pytest.raises(SystemExit, match="does not support Identity Edit"):
        main([
            "--config",
            str(file),
            "--apply-profile",
            "maximum-detail",
            "--identity-reference",
            str(reference),
        ])


def test_upgrade_current_profile_is_a_noop(tmp_path, capsys):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        "config-schema = 3\n"
        'pipeline-profile = "balanced"\n'
        "profile-revision = 1\n"
        "identity-edit = false\n"
        'media-dir = "media"\n'
    )
    before = file.read_bytes()

    assert main(["--config", str(file), "--upgrade-profile"]) == 0

    assert file.read_bytes() == before
    assert not list(tmp_path.glob("krea2pipe.toml.bak.*"))
    assert "already the latest revision" in capsys.readouterr().out


def test_identity_edit_requires_reference(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        "config-schema = 3\n"
        'pipeline-profile = "balanced"\n'
        "profile-revision = 1\n"
        "identity-edit = true\n"
    )

    with pytest.raises(SystemExit, match="requires edit-subject-image"):
        config_from_args(parse_args(["--config", str(file)]))


def test_toml_configures_conditioning_enhancers(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        "seed-variance-strength = 1.25\n"
        "seed-variance-percent = 60\n"
        'seed-variance-distribution = "gaussian"\n'
        'seed-variance-granularity = "tokens"\n'
        "seed-variance-mask-percent = 10\n"
        'seed-variance-mask-starts-at = "end"\n'
        "prompt-adherence-strength = 0.5\n"
        "prompt-adherence-text-scale = 1.25\n"
    )

    cfg = config_from_args(parse_args(["--config", str(file)]))

    assert cfg.seed_variance_strength == 1.25
    assert cfg.seed_variance_percent == 60
    assert cfg.seed_variance_distribution == "gaussian"
    assert cfg.seed_variance_granularity == "tokens"
    assert cfg.seed_variance_mask_percent == 10
    assert cfg.seed_variance_mask_starts_at == "end"
    assert cfg.prompt_adherence_strength == 0.5
    assert cfg.prompt_adherence_text_scale == 1.25


def test_toml_configures_neutral_tonal_balancing(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        "tonal-balance = true\n"
        "tonal-balance-black-percentile = 0.25\n"
        "tonal-balance-white-percentile = 99.75\n"
        "tonal-balance-neutral-strength = 0.8\n",
    )

    cfg = config_from_args(parse_args(["--config", str(file)]))

    assert cfg.run_tonal_balance is True
    assert cfg.tonal_balance_black_percentile == 0.25
    assert cfg.tonal_balance_white_percentile == 99.75
    assert cfg.tonal_balance_neutral_strength == 0.8


def test_toml_configures_edge_aware_final_cleanup(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        "final-cleanup = true\n"
        "final-cleanup-strength = 0.55\n",
    )

    cfg = config_from_args(parse_args(["--config", str(file)]))

    assert cfg.run_final_cleanup is True
    assert cfg.final_cleanup_strength == 0.55


def test_toml_configures_same_resolution_restoration(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'restoration-mode = "scunet-real-gan"\n'
        "restoration-strength = 0.7\n",
    )

    cfg = config_from_args(parse_args(["--config", str(file)]))

    assert cfg.restoration_mode == "scunet-real-gan"
    assert cfg.restoration_strength == 0.7


def test_toml_configures_loopback_http_service(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        "service-mode = true\n"
        'api-host = "127.0.0.2"\n'
        "api-port = 9876\n"
    )

    cfg = config_from_args(parse_args(["--config", str(file)]))

    assert cfg.service_mode is True
    assert cfg.api_host == "127.0.0.2"
    assert cfg.api_port == 9876


def test_toml_accepts_legacy_unused_mcp_public_base_url(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        "service-mode = true\n"
        'mcp-host = "127.0.0.2"\n'
        "mcp-port = 9877\n"
        'mcp-public-base-url = "http://legacy.example.com"\n',
    )

    cfg = config_from_args(parse_args(["--config", str(file)]))

    assert cfg.mcp_enabled is True
    assert cfg.mcp_host == "127.0.0.2"
    assert cfg.mcp_port == 9877
    assert not hasattr(cfg, "mcp_public_base_url")


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (
            'mcp-host = "0.0.0.0"\n',
            "mcp-host must be a loopback IP address",
        ),
        (
            "service-mode = true\napi-port = 8787\nmcp-port = 8787\n",
            "mcp-port must differ from api-port",
        ),
    ],
)
def test_mcp_service_rejects_unsafe_network_settings(
    tmp_path,
    settings,
    message,
):
    file = tmp_path / "krea2pipe.toml"
    _write_config(file, settings)

    with pytest.raises(SystemExit, match=message):
        config_from_args(parse_args(["--config", str(file)]))


def test_toml_configures_idle_generation(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        "service-mode = true\n"
        "idle-generation = true\n"
        "idle-prompt-seed = 42\n",
    )

    args = parse_args(["--config", str(file)])

    assert args.idle_generation is True
    assert args.idle_prompt_seed == 42
    assert args.idle_output_dir == "media/idle"


@pytest.mark.parametrize("old_key", ["output-dir", "job-output-dir", "idle-output-dir"])
def test_config_rejects_retired_output_roots(tmp_path, old_key):
    file = tmp_path / "krea2pipe.toml"
    _write_config(file, f'{old_key} = "old-directory"\n')
    with pytest.raises(SystemExit, match=f"unknown option '{old_key}'"):
        parse_args(["--config", str(file)])


@pytest.mark.parametrize("value", ['""', "123", '"/"'])
def test_config_rejects_invalid_media_roots(tmp_path, value):
    file = tmp_path / "krea2pipe.toml"
    _write_config(file, f"media-dir = {value}\n")
    with pytest.raises(SystemExit, match="media-dir"):
        parse_args(["--config", str(file)])


def test_config_rejects_overlapping_media_and_state_roots(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        f'media-dir = "{tmp_path / "media"}"\n'
        f'state-dir = "{tmp_path / "media" / "state"}"\n',
    )
    with pytest.raises(SystemExit, match="media-dir and state-dir must not overlap"):
        parse_args(["--config", str(file)])


def test_idle_generation_requires_service_mode(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        "idle-generation = true\n"
        'sources = ["/data/prompts"]\n',
    )
    args = parse_args(["--config", str(file)])
    mode = cli._resolve_input_mode(args)

    with pytest.raises(SystemExit, match="requires service-mode"):
        cli._idle_scheduler_from_args(args, mode)


def test_idle_generation_rejects_an_unbounded_theme(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        "service-mode = true\n"
        "idle-generation = true\n"
        'prompt-mode = "theme"\n'
        'theme = "forest"\n'
        "prompt-count = 0\n",
    )
    args = parse_args(["--config", str(file)])
    mode = cli._resolve_input_mode(args)

    with pytest.raises(SystemExit, match="positive prompt-count"):
        cli._idle_scheduler_from_args(args, mode)


def test_one_shot_prompt_ignores_configured_idle_generation(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        "service-mode = true\n"
        "idle-generation = true\n"
        'sources = ["/data/prompts"]\n',
    )
    args = parse_args(
        ["--config", str(file), "--prompt", "one-shot portrait"]
    )
    mode = cli._resolve_input_mode(args)

    assert mode == "prompt"
    assert cli._idle_scheduler_from_args(args, mode) is None


def test_show_effective_config_rejects_invalid_idle_mode(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        "service-mode = true\n"
        "idle-generation = true\n"
        'prompt-mode = "theme"\n'
        'theme = "forest"\n'
        "prompt-count = 0\n",
    )

    with pytest.raises(SystemExit, match="positive prompt-count"):
        main(["--config", str(file), "--show-effective-config"])


def test_show_effective_config_rejects_invalid_theme_count(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        "service-mode = true\n"
        "idle-generation = true\n"
        'prompt-mode = "theme"\n'
        'theme = "forest"\n'
        "prompt-count = -1\n",
    )

    with pytest.raises(SystemExit, match="zero or greater"):
        main(["--config", str(file), "--show-effective-config"])


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ('api-host = "0.0.0.0"\n', "loopback"),
        ('api-host = "localhost"\n', "loopback"),
        ("api-port = 0\n", "between 1 and 65535"),
        ("api-port = 65536\n", "between 1 and 65535"),
    ],
)
def test_http_service_rejects_unsafe_settings(tmp_path, setting, message):
    file = tmp_path / "krea2pipe.toml"
    _write_config(file, setting)

    with pytest.raises(SystemExit, match=message):
        config_from_args(parse_args(["--config", str(file)]))


def test_service_mode_requires_persistent_source_watching(tmp_path):
    source = tmp_path / "prompts"
    source.mkdir()
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        "service-mode = true\n"
        'prompt-mode = "source"\n'
        f'sources = ["{source}"]\n'
        "reconcile-interval = 0\n"
        f'state-dir = "{tmp_path / "state"}"\n'
        f'media-dir = "{tmp_path / "media"}"\n'
    )

    with pytest.raises(SystemExit, match="reconcile-interval greater than zero"):
        main(["--config", str(file)])


def test_generate_config_refuses_to_overwrite(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(file, "steps = 4\n")
    before = file.read_text()
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        main(["--generate-config", str(file)])
    assert file.read_text() == before


def test_generate_config_requires_toml_filename(tmp_path):
    file = tmp_path / "krea2pipe.yaml"
    with pytest.raises(SystemExit, match=r"must use a \.toml filename"):
        main(["--generate-config", str(file)])
    assert not file.exists()


def test_generate_config_rejects_input_config(tmp_path):
    with pytest.raises(SystemExit, match="cannot be combined"):
        main([
            "--config",
            str(tmp_path / "input.toml"),
            "--generate-config",
            str(tmp_path / "output.toml"),
        ])


def test_generate_config_uses_default_filename():
    args = parse_args(["--generate-config"])
    assert args.generate_config == "krea2pipe.toml"


@pytest.mark.parametrize("removed_option", ["unet", "clip"])
def test_toml_rejects_removed_model_options(tmp_path, removed_option):
    file = tmp_path / "krea2pipe.toml"
    _write_config(file, f'{removed_option} = "removed.safetensors"\n')

    with pytest.raises(SystemExit, match=f"unknown option '{removed_option}'"):
        parse_args(["--config", str(file)])


def test_toml_accepts_semantic_model_names(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'dit-model = "dit.safetensors"\n'
        'text-encoder-model = "qwen.safetensors"\n'
    )

    args = parse_args(["--config", str(file)])

    assert args.dit_model_name == "dit.safetensors"
    assert args.text_encoder_model_name == "qwen.safetensors"


def test_effective_config_uses_semantic_model_names(tmp_path, capsys):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'dit-model = "dit.safetensors"\n'
        'text-encoder-model = "qwen.safetensors"\n'
        'model-root = "/models"\n'
        'sources = ["/data/prompts"]\n'
    )

    assert main(["--config", str(file), "--show-effective-config"]) == 0

    rendered = capsys.readouterr().out
    assert 'dit-model = "dit.safetensors"' in rendered
    assert 'text-encoder-model = "qwen.safetensors"' in rendered
    assert "\nunet = " not in rendered
    assert "\nclip = " not in rendered


def test_toml_accepts_unified_source_patterns(tmp_path):
    first = tmp_path / "first"
    first.mkdir()
    second = tmp_path / "second.txt"
    second.write_text("prompt\n")
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'prompt-mode = "source"\n'
        f'sources = ["{first}/**/*.txt", "{second}", "!{first}/archive/**"]\n'
    )
    args = parse_args(["--config", str(file)])

    assert cli._resolve_input_mode(args) == "source"
    source_spec = cli._source_spec(args)
    assert source_spec.entries == (
        f"{first}/**/*.txt",
        str(second),
        f"!{first}/archive/**",
    )


@pytest.mark.parametrize(
    ("removed_option", "value"),
    [("source", '"/data/prompts"'), ("watch", "45")],
)
def test_toml_rejects_removed_source_options(
    tmp_path,
    removed_option,
    value,
):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'prompt-mode = "source"\n'
        f"{removed_option} = {value}\n"
    )

    with pytest.raises(SystemExit, match=f"unknown option '{removed_option}'"):
        parse_args(["--config", str(file)])


def test_source_mode_rejects_source_list_without_an_include(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'prompt-mode = "source"\n'
        f'sources = ["!{tmp_path}/archive/**"]\n'
    )
    args = parse_args(["--config", str(file)])
    cli._resolve_input_mode(args)

    with pytest.raises(SystemExit, match="at least one positive"):
        cli._source_spec(args)


def test_toml_supports_random_seeds(tmp_path, monkeypatch):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'seed = "random"\ntiled-redraw-seed = "random"\nseedvr2-seed = "random"\n'
    )
    values = iter([123, 456, 789])
    bits = []

    def random_bits(count):
        bits.append(count)
        return next(values)

    monkeypatch.setattr(cli.secrets, "randbits", random_bits)

    cfg = config_from_args(parse_args(["--config", str(file)]))

    assert cfg.seed == 456
    assert cfg.tiled_redraw_seed == 789
    assert cfg.seedvr2.seed == 123
    assert bits == [32, 64, 64]


def test_seedvr2_rejects_a_seed_above_the_numpy_limit(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(file, f"seedvr2-seed = {1 << 32}\n")
    with pytest.raises(SystemExit, match=r"seedvr2-seed: must be between 0 and 4294967295"):
        config_from_args(parse_args(["--config", str(file)]))


def test_batch_prompt_offsets_keep_seedvr2_seed_in_32_bit_range(tmp_path, monkeypatch):
    from krea2pipe import batch
    from krea2pipe.seedvr2 import SeedVR2Config
    from krea2pipe.workflow import WorkflowConfig

    source = tmp_path / "prompts.txt"
    source.write_text("one prompt\n")
    rendered = []
    monkeypatch.setattr(
        cli,
        "_render",
        lambda cfg: rendered.append(cfg) or SimpleNamespace(paths=["image.jpg"]),
    )
    cfg = WorkflowConfig(
        output_dir=str(tmp_path / "output"),
        seedvr2=SeedVR2Config(seed=cli.MAX_SEEDVR2),
    )

    with batch.SourceQueue(source, cfg.output_dir) as queue:
        queue.reconcile()
        prompt = queue.next_pending()
        monkeypatch.setattr(
            queue,
            "counts",
            lambda: pytest.fail("queue-wide count ran in the per-prompt path"),
        )
        assert cli._render_pending(cfg, queue) == 1
    assert rendered[0].seedvr2.seed == (
        cfg.seedvr2.seed + prompt.seed_offset
    ) & cli.MAX_SEEDVR2


def test_source_worker_rejects_oversized_prompt_and_continues(
    tmp_path,
    monkeypatch,
    caplog,
):
    from krea2pipe import batch
    from krea2pipe.workflow import MAX_PROMPT_LENGTH, WorkflowConfig

    source = tmp_path / "prompts.txt"
    source.write_text(f"{'x' * (MAX_PROMPT_LENGTH + 1)}\nvalid prompt\n")
    rendered = []
    monkeypatch.setattr(
        cli,
        "_render",
        lambda cfg: rendered.append(cfg.prompt)
        or SimpleNamespace(paths=["image.jpg"]),
    )
    cfg = WorkflowConfig(output_dir=str(tmp_path / "output"))

    with batch.SourceQueue(source, tmp_path / "state") as queue:
        queue.reconcile()
        assert cli._render_pending(cfg, queue) == 1
        assert queue.failure_count() == 1
        assert queue.counts() == (2, 1, 0)

    assert rendered == ["valid prompt"]
    assert "source prompt" in caplog.text
    assert "rejected: effective prompt must be at most" in caplog.text


@pytest.mark.parametrize("rejection", ["oom", "anatomy"])
@pytest.mark.parametrize("max_prompts", [None, 1])
def test_source_worker_persists_rejection_and_continues(
    tmp_path,
    monkeypatch,
    caplog,
    capsys,
    rejection,
    max_prompts,
):
    from krea2pipe import batch
    from krea2pipe.anatomy_review import AnatomyReviewRejected, AnatomyVerdict
    from krea2pipe.workflow import PipelineOutOfMemoryError, WorkflowConfig

    caplog.set_level("INFO")
    source = tmp_path / "prompts.txt"
    source.write_text("rejected render\nvalid prompt\n")
    rendered = []
    error = (
        AnatomyReviewRejected([
            AnatomyVerdict(1, 0, True, "RESULT: FLAG\nSevere anatomy defect"),
        ])
        if rejection == "anatomy"
        else PipelineOutOfMemoryError("CUDA out of memory during dlss5")
    )
    runtime = Mock(spec=cli.RuntimeStatus)

    def render(cfg, _runtime):
        rendered.append(cfg.prompt)
        if cfg.prompt == "rejected render":
            raise error
        return SimpleNamespace(paths=["image.jpg"])

    monkeypatch.setattr(cli, "_render", render)
    cfg = WorkflowConfig(output_dir=str(tmp_path / "output"), anatomy_review=True)

    with batch.SourceQueue(source, tmp_path / "state") as queue:
        queue.reconcile()
        assert cli._render_pending(
            cfg, queue, max_prompts=max_prompts, runtime=runtime,
            announce_empty=True,
        ) == (1 if max_prompts else 2)
        assert queue.failure_count() == (1 if rejection == "anatomy" else 0)
        assert queue.counts() == (
            (2, 0, 2) if rejection == "oom" and max_prompts
            else (2, 1, 1) if rejection == "oom"
            else (2, 0, 1) if max_prompts else (2, 1, 0)
        )

    with batch.SourceQueue(source, tmp_path / "state") as queue:
        queue.reconcile()
        assert queue.failure_count() == (1 if rejection == "anatomy" else 0)
        assert cli._render_pending(
            cfg, queue, max_prompts=max_prompts, runtime=runtime,
            announce_empty=True,
        ) == (1 if max_prompts else 0)
        assert queue.counts() == ((2, 1, 1) if rejection == "oom" else (2, 1, 0))

    assert rendered == ["rejected render", "valid prompt"]
    runtime.job_failed.assert_called_once_with(error)
    runtime.fail.assert_not_called()
    runtime.complete.assert_called_once_with(["image.jpg"])
    if rejection == "anatomy":
        runtime.set_queue.assert_any_call(total=2, completed=0, pending=1, failed=1)
    output = capsys.readouterr().out
    assert "=== [2 pending]" in output
    if rejection == "anatomy" or not max_prompts:
        assert "=== [1 pending]" in output
    assert str(error) in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


def test_source_worker_finishes_current_prompt_before_shutdown(
    tmp_path,
    monkeypatch,
):
    from krea2pipe import batch
    from krea2pipe.workflow import WorkflowConfig

    source = tmp_path / "prompts.txt"
    source.write_text("first prompt\nsecond prompt\n")
    stop_event = threading.Event()
    rendered: list[str] = []

    def render(cfg):
        rendered.append(cfg.prompt)
        stop_event.set()
        return SimpleNamespace(paths=["image.jpg"])

    monkeypatch.setattr(cli, "_render", render)
    cfg = WorkflowConfig(output_dir=str(tmp_path / "output"))

    with batch.SourceQueue(source, tmp_path / "state") as queue:
        queue.reconcile()
        assert cli._render_pending(cfg, queue, stop_event=stop_event) == 1
        assert queue.counts() == (2, 1, 1)

    assert rendered == ["first prompt"]


def test_deployment_marker_drains_only_the_old_worker(tmp_path, monkeypatch):
    marker = tmp_path / "deploying"
    monkeypatch.setenv(cli.DEPLOYMENT_MARKER_ENV, str(marker))

    marker.write_text(f"drain {os.getpid()}")
    assert cli._shutdown_requested(None)

    marker.write_text(f"starting {os.getpid()}")
    assert not cli._shutdown_requested(None)

    marker.write_text("drain 999999999")
    assert not cli._shutdown_requested(None)

    marker.write_text("starting 999999999")
    assert not cli._shutdown_requested(None)

    marker.write_text(str(os.getpid()))
    assert not cli._shutdown_requested(None)

    marker.write_text("malformed marker contents")
    assert cli._shutdown_requested(None)

    marker.write_text(f"drain {2**63}")
    assert cli._shutdown_requested(None)


def test_worker_waits_for_the_starting_deployment_phase(tmp_path, monkeypatch):
    marker = tmp_path / "deploying"
    marker.write_text(f"starting {os.getpid()}")
    monkeypatch.setenv(cli.DEPLOYMENT_MARKER_ENV, str(marker))
    waits = 0

    class StopEvent:
        def wait(self, _timeout):
            nonlocal waits
            waits += 1
            if waits == 2:
                marker.unlink()
            return False

    cli._wait_for_deployment_start(StopEvent())

    assert waits == 2


def test_worker_waits_for_deployment_transaction_resolution(
    tmp_path,
    monkeypatch,
):
    journal = tmp_path / "transaction"
    journal.write_text(f"transaction-active {os.getpid()}")
    monkeypatch.setenv(cli.DEPLOYMENT_JOURNAL_ENV, str(journal))
    waits = 0

    class StopEvent:
        def wait(self, _timeout):
            nonlocal waits
            waits += 1
            journal.unlink()
            return False

    cli._wait_for_deployment_start(StopEvent())

    assert waits == 1


def test_worker_rejects_an_abandoned_deployment_transaction(
    tmp_path,
    monkeypatch,
):
    journal = tmp_path / "transaction"
    journal.write_text("transaction-active 999999999")
    monkeypatch.setenv(cli.DEPLOYMENT_JOURNAL_ENV, str(journal))

    with pytest.raises(OSError, match="requires recovery"):
        cli._wait_for_deployment_start(threading.Event())


def test_service_reconciles_source_before_reporting_ready(
    tmp_path,
    monkeypatch,
):
    source = tmp_path / "prompts"
    source.mkdir()
    (source / "prompts.txt").write_text("one\n")
    config = tmp_path / "krea2pipe.toml"
    _write_config(
        config,
        "service-mode = true\n"
        'prompt-mode = "source"\n'
        f'sources = ["{source}"]\n'
        "reconcile-interval = 1\n"
        f'state-dir = "{tmp_path / "state"}"\n'
        f'media-dir = "{tmp_path / "media"}"\n',
    )
    events: list[str] = []
    prepared = None

    class SourceQueue:
        def __init__(self, *_args):
            nonlocal prepared
            prepared = self
            events.append("source-init")

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            events.append("source-close")

        def reconcile(self, _should_stop=None):
            events.append("source-reconcile")
            return 0

        def counts(self):
            return 0, 0, 0

    class SubmittedQueue:
        def __init__(self, *_args):
            events.append("submitted-init")

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            pass

        def recover_running(self):
            return 0

        def queued_with_output_subdir(self, _subdir):
            return ()

    class ApiServer:
        def __init__(self, *_args, **_kwargs):
            events.append("api-init")

        def __enter__(self):
            events.append("api-enter")
            return self

        def __exit__(self, *_exc):
            events.append("api-close")

    class McpServer:
        def __init__(self, *_args, **_kwargs):
            events.append("mcp-init")

        def __enter__(self):
            events.append("mcp-enter")
            return self

        def __exit__(self, *_exc):
            events.append("mcp-close")

    original_ready = cli.RuntimeStatus.ready

    def ready(runtime):
        events.append("ready")
        original_ready(runtime)

    def wait(runtime_stop):
        events.append("deployment-wait")
        assert not runtime_stop.is_set()

    def run_source(
        _cfg,
        _source_spec,
        _interval,
        _runtime,
        _submitted,
        stop_event,
        prepared_queue,
        _idle_scheduler,
        _idle_queue,
    ):
        events.append("dispatch")
        assert prepared_queue is prepared
        stop_event.set()
        return 0

    monkeypatch.setattr(cli.batch, "SourceQueue", SourceQueue)
    monkeypatch.setattr(cli.jobs, "SubmittedJobQueue", SubmittedQueue)
    monkeypatch.setattr(cli, "HttpApiServer", ApiServer)
    monkeypatch.setattr(cli, "McpHttpServer", McpServer)
    monkeypatch.setattr(cli, "ImageCatalog", lambda *_args: object())
    monkeypatch.setattr(cli, "LabelStore", lambda *_args: object())
    monkeypatch.setattr(cli.RuntimeStatus, "ready", ready)
    monkeypatch.setattr(cli, "_wait_for_deployment_start", wait)
    monkeypatch.setattr(cli, "preflight", lambda _cfg: events.append("preflight"))
    monkeypatch.setattr(cli, "_run_source_queue", run_source)

    assert main(["--config", str(config)]) == 0
    assert events.index("source-reconcile") < events.index("api-enter")
    assert events.index("api-enter") < events.index("mcp-enter")
    assert events.index("mcp-enter") < events.index("ready")
    assert events.index("source-reconcile") < events.index("ready")
    assert events.index("api-enter") < events.index("preflight") < events.index("ready")
    assert events.index("ready") < events.index("deployment-wait")
    assert events.index("deployment-wait") < events.index("dispatch")


def test_service_waits_for_render_prerequisites_and_recovers(monkeypatch):
    runtime = cli.RuntimeStatus("source")
    stop = threading.Event()
    attempts = []

    def preflight(_cfg):
        attempts.append(1)
        assert not runtime.snapshot()["ready"]
        if len(attempts) == 1:
            raise FileNotFoundError("missing checkpoint")

    monkeypatch.setattr(cli, "preflight", preflight)
    monkeypatch.setattr(cli, "SERVICE_READINESS_RETRY_SECONDS", 0.01)
    assert cli._await_render_readiness(cli.WorkflowConfig(), runtime, stop)
    assert len(attempts) == 2
    assert runtime.snapshot()["ready"] is True
    assert runtime.snapshot()["readiness_error"] is None


def test_service_validates_idle_output_as_a_readiness_prerequisite(tmp_path, monkeypatch):
    runtime = cli.RuntimeStatus("source")
    stop = threading.Event()
    idle = tmp_path / "idle"
    idle.write_text("not a directory")
    monkeypatch.setattr(cli, "preflight", lambda _cfg: None)
    monkeypatch.setattr(cli, "SERVICE_READINESS_RETRY_SECONDS", 0.01)
    attempts = []

    def wait(_seconds):
        attempts.append(1)
        assert runtime.snapshot()["ready"] is False
        assert "idle-output-dir" in runtime.snapshot()["readiness_error"]
        idle.unlink()
        return False

    monkeypatch.setattr(stop, "wait", wait)
    assert cli._await_render_readiness(cli.WorkflowConfig(), runtime, stop, str(idle))
    assert len(attempts) == 1 and idle.is_dir()


def test_worker_drains_only_an_abandoned_deployment_transaction(
    tmp_path,
    monkeypatch,
):
    journal = tmp_path / "transaction"
    monkeypatch.setenv(cli.DEPLOYMENT_JOURNAL_ENV, str(journal))

    journal.write_text(f"transaction-active {os.getpid()}")
    assert not cli._shutdown_requested(None)

    journal.write_text("transaction-active 999999999")
    assert cli._shutdown_requested(None)


def test_source_prompt_replaces_default_recipe_prompt_and_keeps_operations(
    tmp_path,
    monkeypatch,
):
    from krea2pipe import batch
    from krea2pipe.workflow import WorkflowConfig

    source = tmp_path / "prompts.txt"
    source.write_text("source-owned prompt\n")
    bootstrap = WorkflowConfig(
        prompt="saved default prompt",
        state_dir=str(tmp_path / "state"),
        output_dir=str(tmp_path / "source-output"),
        job_output_dir=str(tmp_path / "job-output"),
        subdir="source-layout",
        extension="png",
        seed=42,
        steps=10,
        sampler_name="euler",
        loras=[("portrait.safetensors", 0.7)],
    )
    store = RecipeStore(
        bootstrap.state_dir,
        initial_config=bootstrap,
    )
    store.initialize(bootstrap)
    operational = replace(bootstrap, prompt=None, seed=999, steps=6)
    resolved = store.resolve_default(operational)
    assert resolved.seed == 42
    rendered = []
    monkeypatch.setattr(
        cli,
        "_render",
        lambda cfg: rendered.append(cfg) or SimpleNamespace(paths=["image.png"]),
    )

    with batch.SourceQueue(source, resolved.state_dir) as queue:
        queue.reconcile()
        assert cli._render_pending(resolved, queue) == 1

    assert rendered[0].prompt == "source-owned prompt"
    assert rendered[0].seed != 999
    assert rendered[0].steps == 10
    assert rendered[0].sampler_name == "euler"
    assert rendered[0].resolve_lora_entries() == [
        ("portrait.safetensors", 0.7, ()),
    ]
    assert rendered[0].output_dir == str(tmp_path / "source-output")
    assert rendered[0].subdir == "source-layout"
    assert rendered[0].extension == "png"


def test_source_file_profile_replaces_recipe_pipeline_and_keeps_operations(
    tmp_path,
    monkeypatch,
):
    from krea2pipe import batch
    from krea2pipe.seedvr2 import SeedVR2Config
    from krea2pipe.workflow import WorkflowConfig

    source = tmp_path / "prompts.txt"
    source.write_text(
        "# krea2-profile: visual-relay-4k@1\n"
        "relay this scene\n"
    )
    rendered = []
    monkeypatch.setattr(
        cli,
        "_render",
        lambda cfg: rendered.append(cfg) or SimpleNamespace(paths=["image.png"]),
    )
    cfg = WorkflowConfig(
        pipeline_profile="balanced",
        profile_revision=1,
        prompt="recipe prompt",
        state_dir=str(tmp_path / "state"),
        output_dir=str(tmp_path / "source-output"),
        job_output_dir=str(tmp_path / "job-output"),
        subdir="source-layout",
        extension="png",
        seed=42,
        steps=99,
        sampler_name="euler",
        loras=[("recipe.safetensors", 0.7)],
        width=512,
        height=768,
        edit_subject_image="/recipe/subject.png",
        run_final_cleanup=True,
        final_cleanup_strength=0.25,
        seedvr2=SeedVR2Config(
            dit_model="recipe-seedvr.safetensors",
            resolution=2048,
            max_resolution=2048,
        ),
    )

    with batch.SourceQueue(source, cfg.state_dir) as queue:
        queue.reconcile()
        prompt = queue.next_pending()
        assert cli._render_pending(cfg, queue) == 1

    result = rendered[0]
    assert result.prompt == "relay this scene"
    assert result.pipeline_profile == "visual-relay-4k"
    assert result.profile_revision == 1
    assert result.visual_relay_mode == "fast"
    assert result.dit_model_name == "moodyKrea2Mix_v70BF16.safetensors"
    assert result.steps == 8
    assert result.sampler_name == "er_sde"
    assert result.resolve_lora_entries() == []
    assert result.width is None and result.height is None
    assert result.run_seedvr2 and result.run_blend
    assert result.seedvr2.resolution == 4096
    assert result.seedvr2.max_resolution == 4096
    assert result.edit_subject_image is None
    assert result.seed == (cfg.seed + prompt.seed_offset) & cli.MAX_SEED
    assert result.output_dir == cfg.output_dir
    assert result.job_output_dir == cfg.job_output_dir
    assert result.subdir == "source-layout"
    assert result.extension == "png"
    assert result.run_final_cleanup
    assert result.final_cleanup_strength == 0.25


def test_source_files_route_to_independent_service_profiles(tmp_path, monkeypatch):
    from krea2pipe import batch
    from krea2pipe.workflow import WorkflowConfig

    source = tmp_path / "prompts"
    source.mkdir()
    (source / "a-fast.txt").write_text(
        "# krea2-profile: fast@1\nfast prompt\n"
    )
    (source / "b-relay.txt").write_text(
        "# krea2-profile: visual-relay@1\nrelay prompt\n"
    )
    rendered = []
    monkeypatch.setattr(
        cli,
        "_render",
        lambda cfg: rendered.append(cfg) or SimpleNamespace(paths=["image.png"]),
    )
    cfg = WorkflowConfig(
        state_dir=str(tmp_path / "state"),
        output_dir=str(tmp_path / "output"),
        steps=23,
    )

    with batch.SourceQueue(source, cfg.state_dir) as queue:
        queue.reconcile()
        assert cli._render_pending(cfg, queue) == 2

    assert [
        (item.prompt, item.pipeline_profile, item.visual_relay_mode)
        for item in rendered
    ] == [
        ("fast prompt", "fast", "off"),
        ("relay prompt", "visual-relay", "fast"),
    ]
    assert {item.steps for item in rendered} == {8}


def test_source_render_updates_http_runtime_status(tmp_path, monkeypatch):
    from krea2pipe import batch
    from krea2pipe.http_api import RuntimeStatus
    from krea2pipe.workflow import WorkflowConfig

    source = tmp_path / "prompts.txt"
    source.write_text("one prompt\n")
    output = tmp_path / "output"
    output.mkdir()
    image = output / "image.jpg"
    image.write_bytes(b"image")
    runtime = RuntimeStatus("source")
    runtime.ready()
    active = []

    def render(_cfg, status):
        active.append(status.snapshot())
        status.progress("[2/6] sampling")
        return SimpleNamespace(paths=[str(image)])

    monkeypatch.setattr(cli, "_render", render)
    cfg = WorkflowConfig(
        state_dir=str(tmp_path / "state"),
        output_dir=str(output),
    )

    with batch.SourceQueue(source, cfg.state_dir) as queue:
        queue.reconcile()
        assert cli._render_pending(
            cfg,
            queue,
            announce_empty=True,
            runtime=runtime,
        ) == 1

    assert active[0]["state"] == "running"
    assert active[0]["current"]["file"] == str(source.resolve())
    assert active[0]["current"]["prompt"] == "one prompt"
    final = runtime.snapshot()
    assert final["state"] == "idle"
    assert final["queue"] == {"total": 1, "completed": 1, "pending": 0}
    assert final["last_outputs"] == [str(image)]


def test_theme_mode_resumes_with_saved_seeds(tmp_path, monkeypatch):
    from krea2pipe.seedvr2 import SeedVR2Config
    from krea2pipe.workflow import WorkflowConfig

    expanded = []
    rendered = []
    monkeypatch.setattr(
        cli,
        "expand_theme",
        lambda cfg, theme, seed: expanded.append(
            (theme, seed, cfg.theme_system_prompt)
        ) or f"prompt {seed}",
    )
    monkeypatch.setattr(
        cli,
        "_render",
        lambda cfg: rendered.append(cfg) or SimpleNamespace(paths=["image.jpg"]),
    )
    cfg = WorkflowConfig(
        state_dir=str(tmp_path / "state"),
        output_dir=str(tmp_path / "output"),
        seed=100,
        tiled_redraw_seed=200,
        seedvr2=SeedVR2Config(seed=300),
        theme_system_prompt="Use concise prompts.",
    )

    assert cli._render_theme(cfg, "quiet forest", 2) == 2
    assert [item[1] for item in expanded] == [100, 101]
    assert {item[2] for item in expanded} == {"Use concise prompts."}
    assert [item.prompt_index for item in rendered] == [0, 1]
    assert rendered[1].prompt_theme == "quiet forest"
    assert rendered[1].prompt_seed == 101
    assert rendered[1].seed == 101
    assert rendered[1].tiled_redraw_seed == 201
    assert rendered[1].seedvr2.seed == 301

    resumed = WorkflowConfig(
        state_dir=str(tmp_path / "state"),
        output_dir=str(tmp_path / "output"),
        seed=999,
        tiled_redraw_seed=999,
        seedvr2=SeedVR2Config(seed=999),
        theme_system_prompt="Use concise prompts.",
    )
    assert cli._render_theme(resumed, "quiet forest", 3) == 1
    assert rendered[-1].prompt_index == 2
    assert rendered[-1].seed == 102
    assert rendered[-1].tiled_redraw_seed == 202
    assert rendered[-1].seedvr2.seed == 302


def test_theme_prompt_replaces_default_recipe_prompt(tmp_path, monkeypatch):
    from krea2pipe.workflow import WorkflowConfig

    bootstrap = WorkflowConfig(
        prompt="saved default prompt",
        state_dir=str(tmp_path / "state"),
        output_dir=str(tmp_path / "source-output"),
        seed=77,
        steps=10,
        sampler_name="euler",
    )
    store = RecipeStore(
        bootstrap.state_dir,
        initial_config=bootstrap,
    )
    store.initialize(bootstrap)
    resolved = store.resolve_default(
        replace(bootstrap, prompt=None, seed=999, steps=6)
    )
    selected = store.get_default()
    assert resolved._generation_recipe_revision == (
        f"{selected.recipe_id}\0{selected.updated_at}"
    )
    assert resolved._generation_recipe_uses_random_seed is False
    rendered = []
    monkeypatch.setattr(
        cli,
        "expand_theme",
        lambda cfg, _theme, _seed: (
            "expanded theme prompt"
            if cfg.seed == 77 and cfg.steps == 10
            else pytest.fail("theme expansion did not use the selected default recipe")
        ),
    )
    monkeypatch.setattr(
        cli,
        "_render",
        lambda cfg: rendered.append(cfg) or SimpleNamespace(paths=["image.png"]),
    )

    assert cli._render_theme(resolved, "quiet forest", 1) == 1
    assert rendered[0].prompt == "expanded theme prompt"
    assert rendered[0].seed == 77
    assert rendered[0].steps == 10
    assert rendered[0].sampler_name == "euler"
    assert rendered[0].output_dir == str(tmp_path / "source-output")


def test_prompt_mode_selects_source_and_ignores_theme_settings(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'prompt-mode = "source"\n'
        'sources = ["/data/prompts"]\n'
        "reconcile-interval = 0\n"
        'theme = "forest"\n'
        "prompt-count = -1\n"
        "theme-system-prompt = 123\n"
    )
    args = parse_args(["--config", str(file)])

    assert cli._resolve_input_mode(args) == "source"
    assert args.sources == ["/data/prompts"]
    assert args.reconcile_interval == 0


def test_toml_rejects_cli_only_prompt(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(file, 'prompt = "fox"\n')
    with pytest.raises(SystemExit, match="'prompt' is CLI-only"):
        parse_args(["--config", str(file)])


def test_one_shot_prompt_ignores_configured_source(tmp_path, monkeypatch):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'prompt-mode = "source"\n'
        'sources = ["/does/not/exist"]\n'
        f'state-dir = "{tmp_path / "state"}"\n'
        f'media-dir = "{tmp_path / "media"}"\n'
    )
    rendered = []
    monkeypatch.setattr(
        cli,
        "_render",
        lambda cfg: rendered.append(cfg) or SimpleNamespace(paths=["image.jpg"]),
    )
    monkeypatch.setattr(
        cli,
        "_render_pending",
        lambda *_args, **_kwargs: pytest.fail("configured source was not ignored"),
    )

    assert main(["--config", str(file), "--prompt", "  a fox  "]) == 0
    assert [cfg.prompt for cfg in rendered] == ["a fox"]


def test_direct_generation_reuses_bootstrapped_default_recipe(tmp_path, monkeypatch):
    file = tmp_path / "krea2pipe.toml"
    state = tmp_path / "state"
    _write_config(
        file,
        f'state-dir = "{state}"\n'
        f'media-dir = "{tmp_path / "media"}"\n'
        "seed = 42\n"
        "width = 1024\n"
        "height = 1536\n"
        "steps = 10\n"
    )
    rendered = []
    monkeypatch.setattr(
        cli,
        "_render",
        lambda cfg: rendered.append(cfg) or SimpleNamespace(paths=["image.jpg"]),
    )

    assert main(["--config", str(file), "--prompt", "first prompt"]) == 0
    first_toml = tomllib.loads(file.read_text())
    assert first_toml["default-recipe-id"] == "default"
    assert "seed" not in first_toml
    assert "pipeline-overrides" not in first_toml

    assert main(["--config", str(file), "--apply-profile", "fast"]) == 0
    assert main(["--config", str(file), "--prompt", "second prompt"]) == 0

    assert [(cfg.prompt, cfg.seed, cfg.steps, cfg.width, cfg.height) for cfg in rendered] == [
        ("first prompt", 42, 10, 1024, 1536),
        ("second prompt", 42, 10, 1024, 1536),
    ]
    default_recipe = RecipeStore(state).get_default()
    assert (
        default_recipe.settings["params"]["seed"],
        default_recipe.settings["params"]["steps"],
        default_recipe.settings["params"]["width"],
        default_recipe.settings["params"]["height"],
    ) == (42, 10, 1024, 1536)
    stored = json.loads((state / "recipes.json").read_text())
    assert all("prompt" not in recipe for recipe in stored["recipes"])


def test_default_recipe_bootstrap_preserves_random_seed_token(tmp_path, monkeypatch):
    file = tmp_path / "krea2pipe.toml"
    state = tmp_path / "state"
    _write_config(
        file,
        f'state-dir = "{state}"\n'
        f'media-dir = "{tmp_path / "media"}"\n'
        'seed = "random"\n',
    )
    rendered = []
    monkeypatch.setattr(
        cli,
        "_render",
        lambda cfg: rendered.append(cfg) or SimpleNamespace(paths=["image.jpg"]),
    )

    assert main(["--config", str(file), "--prompt", "random prompt"]) == 0

    assert len(rendered) == 1
    assert isinstance(rendered[0].seed, int)
    assert (
        RecipeStore(state).get_default().settings["params"]["seed"]
        == "random"
    )
    assert "seed" not in tomllib.loads(file.read_text())


def test_original_recipe_bootstrap_rejects_absolute_model_without_pruning(
    tmp_path,
    monkeypatch,
):
    file = tmp_path / "krea2pipe.toml"
    state = tmp_path / "state"
    _write_config(
        file,
        f'state-dir = "{state}"\n'
        f'media-dir = "{tmp_path / "media"}"\n'
        'dit-model = "/models/custom/model.safetensors"\n',
    )
    original = file.read_bytes()
    monkeypatch.setattr(
        cli,
        "_render",
        lambda _cfg: pytest.fail("unsafe model migration reached rendering"),
    )

    with pytest.raises(
        SystemExit,
        match="cannot bootstrap Original from an absolute dit-model",
    ):
        main(["--config", str(file), "--prompt", "absolute model"])

    assert file.read_bytes() == original
    assert not (state / "recipes.json").exists()


def test_one_shot_prompt_ignores_queue_only_settings(tmp_path, monkeypatch):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'prompt-mode = "invalid-but-ignored"\n'
        'theme = "forest"\n'
        "prompt-count = -1\n"
        "reconcile-interval = -1\n"
        f'state-dir = "{tmp_path / "state"}"\n'
        f'media-dir = "{tmp_path / "media"}"\n'
    )
    monkeypatch.setattr(
        cli,
        "_render",
        lambda _cfg: SimpleNamespace(paths=["image.jpg"]),
    )

    assert main(["--config", str(file), "--prompt", "a fox"]) == 0


@pytest.mark.parametrize(
    ("mode_config", "expected_mode", "expected_value"),
    [
        (
            'prompt-mode = "source"\n'
            'sources = ["/data/prompts"]\n'
            "reconcile-interval = 0\n"
            'theme = "ignored theme"\n'
            "prompt-count = -1\n",
            "source",
            ["/data/prompts"],
        ),
        (
            'prompt-mode = "theme"\n'
            'theme = "quiet forest"\n'
            "prompt-count = 1\n"
            "sources = 123\n"
            'reconcile-interval = "ignored"\n'
            "",
            "theme",
            "quiet forest",
        ),
    ],
)
def test_main_routes_configured_input_mode(
    tmp_path, monkeypatch, mode_config, expected_mode, expected_value
):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        mode_config
        + f'state-dir = "{tmp_path / "state"}"\n'
        + f'media-dir = "{tmp_path / "media"}"\n'
    )
    calls = []
    monkeypatch.setattr(
        cli,
        "_run_source_queue",
        lambda _cfg, source, interval: calls.append(
            ("source", source, interval)
        ) or 0,
    )
    monkeypatch.setattr(cli, "_source_spec", lambda args: args.sources)
    monkeypatch.setattr(
        cli,
        "_render_theme",
        lambda _cfg, theme, prompt_count: calls.append(
            ("theme", theme, prompt_count)
        ),
    )

    assert main(["--config", str(file)]) == 0
    assert calls[0][:2] == (expected_mode, expected_value)


def test_source_mode_reconciles_periodically_by_default(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'prompt-mode = "source"\nsources = ["/data/prompts"]\n',
    )
    args = parse_args(["--config", str(file)])

    assert cli._resolve_input_mode(args) == "source"
    assert (
        args.reconcile_interval
        == cli.DEFAULT_SOURCE_RECONCILE_INTERVAL
    )
    assert args.prompt_count is None


def test_source_fallback_reconciles_while_backlog_remains(monkeypatch):
    class StopFallback(Exception):
        pass

    class Queue:
        reconciliations = 0

        def reconcile(self):
            self.reconciliations += 1

    queue = Queue()
    clock = [0.0]
    render_calls = []

    def render_pending(_cfg, _queue, *, announce_empty, max_prompts):
        render_calls.append((announce_empty, max_prompts))
        if len(render_calls) == 3:
            raise StopFallback
        clock[0] += 6
        return 1

    monkeypatch.setattr(cli, "_render_pending", render_pending)
    monkeypatch.setattr(cli.time, "monotonic", lambda: clock[0])

    with pytest.raises(StopFallback):
        cli._run_reconciliation_fallback(SimpleNamespace(), queue, 10)

    assert queue.reconciliations == 2
    assert render_calls == [(True, 1), (False, 1), (False, 1)]


def test_theme_mode_runs_continuously_by_default(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(file, 'prompt-mode = "theme"\ntheme = "forest"\n')
    args = parse_args(["--config", str(file)])

    assert cli._resolve_input_mode(args) == "theme"
    assert args.prompt_count == 0
    assert args.reconcile_interval is None


def test_generation_requires_a_config_file():
    with pytest.raises(SystemExit, match="generation requires --config"):
        main([])


def test_one_shot_prompt_requires_a_config_file():
    with pytest.raises(SystemExit, match="generation requires --config"):
        main(["--prompt", "a fox"])


def test_config_requires_a_mode_without_one_shot_prompt(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(file, "steps = 6\n")
    with pytest.raises(SystemExit, match="prompt-mode is 'source'"):
        main(["--config", str(file)])


def test_prompt_mode_rejects_unknown_value(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'prompt-mode = "other"\nsources = ["/data/prompts"]\n',
    )
    with pytest.raises(SystemExit, match="prompt-mode: unsupported value"):
        main(["--config", str(file)])


def test_theme_mode_ignores_source_settings(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'prompt-mode = "theme"\n'
        'theme = "forest"\n'
        "prompt-count = 1\n"
        "sources = 123\n"
        'reconcile-interval = "not-a-number"\n'
    )
    args = parse_args(["--config", str(file)])

    assert cli._resolve_input_mode(args) == "theme"
    assert args.theme == "forest"
    assert args.prompt_count == 1


def test_theme_system_prompt_is_configurable(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'prompt-mode = "theme"\n'
        'theme = "forest"\n'
        'theme-system-prompt = "Write a concise Chinese image prompt."\n'
    )
    args = parse_args(["--config", str(file)])

    assert cli._resolve_input_mode(args) == "theme"
    assert args.theme_system_prompt == "Write a concise Chinese image prompt."


def test_reset_status_cli_clears_source_completion(tmp_path):
    from krea2pipe import batch

    source = tmp_path / "prompts.txt"
    source.write_text("one\ntwo\n")
    output = tmp_path / "output"
    state = tmp_path / "state"
    with batch.SourceQueue(source, state) as queue:
        queue.reconcile()
        queue.mark(queue.next_pending())

    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'prompt-mode = "source"\n'
        f'sources = ["{source}"]\n'
        f'state-dir = "{state}"\n'
        f'media-dir = "{tmp_path / "media"}"\n'
    )

    assert main(["--config", str(file), "--reset-status"]) == 0
    with batch.SourceQueue(source, state) as queue:
        queue.reconcile()
        assert queue.counts() == (2, 0, 2)


def test_reset_status_cli_clears_theme_completion(tmp_path):
    from krea2pipe import batch
    from krea2pipe.prompting import EXPANSION_SYSTEM_PROMPT

    output = tmp_path / "output"
    state = tmp_path / "state"
    seeds = {"base": 1, "tiled_redraw": 2, "seedvr2": 3}
    progress = batch.ThemeProgress(
        state,
        "quiet forest",
        seeds,
        EXPANSION_SYSTEM_PROMPT,
        generation_revision="recipe-a\0revision-1",
    )
    progress.mark_completed(0)
    other = batch.ThemeProgress(
        state,
        "quiet forest",
        {"base": 4, "tiled_redraw": 5, "seedvr2": 6},
        EXPANSION_SYSTEM_PROMPT,
        generation_revision="recipe-b\0revision-1",
    )
    other.mark_completed(0)
    other.mark_completed(1)
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'prompt-mode = "theme"\n'
        'theme = "quiet forest"\n'
        f'state-dir = "{state}"\n'
        f'media-dir = "{tmp_path / "media"}"\n'
    )

    assert main(["--config", str(file), "--reset-status"]) == 0
    restarted = batch.ThemeProgress(
        state,
        "quiet forest",
        seeds,
        EXPANSION_SYSTEM_PROMPT,
        generation_revision="recipe-a\0revision-1",
    )
    assert restarted.next_index == 0
    assert batch.ThemeProgress(
        state,
        "quiet forest",
        {"base": 4, "tiled_redraw": 5, "seedvr2": 6},
        EXPANSION_SYSTEM_PROMPT,
        generation_revision="recipe-b\0revision-1",
    ).next_index == 0


def test_toml_supports_multiple_loras_and_tiled_redraw_sampling(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'loras = [\n'
        '  { name = "first.safetensors", strength = 0.4, '
        'triggers = ["alpha", "shared"] },\n'
        '  { name = "second.safetensors", strength = 0.75 },\n'
        ']\n'
        'tiled-redraw-sampler = "euler_ancestral"\n'
        'tiled-redraw-scheduler = "sgm_uniform"\n'
    )

    cfg = config_from_args(parse_args(["--config", str(file)]))

    assert cfg.resolve_loras() == [
        ("first.safetensors", 0.4),
        ("second.safetensors", 0.75),
    ]
    assert cfg.resolve_lora_entries() == [
        ("first.safetensors", 0.4, ("alpha", "shared")),
        ("second.safetensors", 0.75, ()),
    ]
    assert cfg.tiled_redraw_sampler_name == "euler_ancestral"
    assert cfg.tiled_redraw_scheduler == "sgm_uniform"


def test_toml_enables_edit_mode_and_adds_identity_adapter(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'edit-subject-image = "/data/reference.jpg"\n'
        'edit-lora = "identity.safetensors"\n'
        "edit-subject-boost = 4\n"
        'edit-prompt-prefix = "Use this identity for the lead."\n'
        "loras = []\n"
    )

    cfg = config_from_args(parse_args(["--config", str(file)]))

    assert cfg.edit_enabled
    assert cfg.edit_subject_image == "/data/reference.jpg"
    assert cfg.edit_subject_boost == 4
    assert cfg.edit_prompt_prefix == "Use this identity for the lead."
    assert cfg.resolve_loras() == [("identity.safetensors", 1.0)]


def test_toml_uses_canonical_subject_and_scene_controls(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        'edit-subject-image = "/data/subject.jpg"\n'
        'edit-scene-image = "/data/scene.jpg"\n'
        "edit-subject-boost = 4\n"
        "edit-scene-boost = 2\n"
        'edit-subject-boost-mask = "/data/subject-mask.png"\n'
    )

    cfg = config_from_args(parse_args(["--config", str(file)]))

    assert cfg.edit_subject_image == "/data/subject.jpg"
    assert cfg.edit_scene_image == "/data/scene.jpg"
    assert cfg.edit_subject_boost == 4
    assert cfg.edit_scene_boost == 2
    assert cfg.edit_subject_boost_mask == "/data/subject-mask.png"


@pytest.mark.parametrize(
    "removed_option",
    [
        "edit-image",
        "edit-image-b",
        "edit-ref-boost",
        "edit-ref-boost-a",
        "edit-ref-boost-mask",
    ],
)
def test_toml_rejects_removed_edit_options(tmp_path, removed_option):
    file = tmp_path / "krea2pipe.toml"
    _write_config(file, f'{removed_option} = "removed"\n')

    with pytest.raises(SystemExit, match=f"unknown option '{removed_option}'"):
        parse_args(["--config", str(file)])


def test_public_cli_rejects_lora_overrides():
    with pytest.raises(SystemExit):
        parse_args(["--add-lora", "first.safetensors", "0.4"])


def test_toml_rejects_malformed_lora(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(file, 'loras = [{ name = "missing-strength.safetensors" }]\n')
    with pytest.raises(SystemExit, match="expected 'name', 'strength'"):
        config_from_args(parse_args(["--config", str(file)]))


def test_toml_rejects_unsupported_tiled_redraw_sampler(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(file, 'tiled-redraw-sampler = "not-a-sampler"\n')
    with pytest.raises(SystemExit, match="tiled-redraw-sampler: unsupported value"):
        config_from_args(parse_args(["--config", str(file)]))


def test_toml_controls_color_match_and_blend_modules(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(
        file,
        "run-color-match = false\n"
        'color-match-method = "reinhard"\n'
        "color-match-strength = 0.5\n"
        "run-blend = false\n"
        'blend-upscale-model = "other-upscaler.pth"\n'
        'blend-refiner-model = ""\n'
        'blend-mode = "screen"\n'
        "blend-factor = 0.25\n"
    )
    cfg = config_from_args(parse_args(["--config", str(file)]))
    assert not cfg.run_color_match
    assert cfg.color_match_method == "reinhard"
    assert cfg.color_match_strength == 0.5
    assert not cfg.run_blend
    assert cfg.blend_upscale_model_name == "other-upscaler.pth"
    assert cfg.blend_refiner_model_name is None
    assert cfg.blend_mode == "screen"
    assert cfg.blend_factor == 0.25


def test_canonical_config_exposes_every_optional_stage():
    canonical = Path(__file__).parents[1] / "krea2pipe.toml"
    cfg = config_from_args(parse_args(["--config", str(canonical)]))
    assert not cfg.run_tiled_redraw
    assert not cfg.run_color_match
    assert cfg.run_seedvr2
    assert cfg.run_blend
    assert not cfg.run_final_cleanup
    assert cfg.final_cleanup_strength == 0.4
    assert not cfg.run_tonal_balance
    assert cfg.tonal_balance_black_percentile == 0.5
    assert cfg.tonal_balance_white_percentile == 99.5
    assert cfg.tonal_balance_neutral_strength == 1.0
    assert cfg.model_root == "/data/ComfyUI/models"
    assert cfg.seedvr2.model_dir == "/data/ComfyUI/models/SEEDVR2"
    assert cfg.seedvr2.fp8_backend == "auto"
    assert cfg.fp8_backend == "auto"
    assert cfg.color_match_method == "hm-mkl-hm"
    assert cfg.blend_upscale_model_name == "4xNomosWebPhoto_RealPLKSR.pth"
    assert (
        cfg.blend_refiner_model_name
        == "1xSkinContrast-SuperUltraCompact.pth"
    )
    assert cfg.state_dir == "state"
    assert cfg.subdir == "%hostname"
    assert cfg.service_mode
    assert cfg.api_host == "127.0.0.1"
    assert cfg.api_port == 8787
    assert cfg.mcp_enabled
    assert cfg.mcp_host == "127.0.0.1"
    assert cfg.mcp_port == 8790


def test_documentation_uses_current_queue_and_service_terms():
    root = Path(__file__).parents[1]
    readme = (root / "README.md").read_text()
    canonical = (root / "krea2pipe.toml").read_text()

    assert "generation, inspection, and profile-management forms" in readme
    assert "real-model GPU tests" in readme
    assert "KREA2_SEEDVR2_REFERENCE=1" in readme
    assert "exclusive lock under `state-dir`" in readme
    assert "commits the prompt ID transactionally to SQLite" in readme
    assert "stable path/line/content offsets" not in canonical
    assert "Process lock: STATE_DIR/.krea2pipe.lock." in canonical
    assert "Thumbnail cache: STATE_DIR/thumbnails/." in canonical


def test_config_rejects_relative_model_root(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(file, 'model-root = "relative/models"\n')
    with pytest.raises(SystemExit, match="model-root must be an absolute path"):
        config_from_args(parse_args(["--config", str(file)]))


def test_config_rejects_wrong_scalar_types(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(file, 'batch-size = "four"\n')
    with pytest.raises(SystemExit) as exc:
        config_from_args(parse_args(["--config", str(file)]))
    assert exc.value.code == 2


def test_config_rejects_invalid_log_level(tmp_path):
    file = tmp_path / "krea2pipe.toml"
    _write_config(file, 'log-level = "TRACE"\n')
    with pytest.raises(SystemExit, match="log-level must be"):
        main(["--config", str(file)])
