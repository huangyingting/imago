import dataclasses

from imago import profiles
from imago.cli_options import build_config_parser
from imago.config import config_options
from imago.defaults import PIPELINE_DEFAULTS
from imago.profiles import (
    DEFAULT_ENHANCEMENT_PRESET,
    grounded_edit_values,
    resolve_enhancement_preset,
    resolve_profile,
)
from imago.seedvr2 import SeedVR2Config
from imago.workflow_config import WorkflowConfig


def _default_profile_values():
    # The default base profile without enhancement, plus grounded edit.
    return {**resolve_profile("fast"), **grounded_edit_values()}


def test_workflow_config_fields_default_to_the_generic_defaults():
    fields = {field.name: field for field in dataclasses.fields(WorkflowConfig)}

    assert set(PIPELINE_DEFAULTS) <= set(fields)
    for name, value in PIPELINE_DEFAULTS.items():
        assert fields[name].default == value, name
        assert type(fields[name].default) is type(value), name


def test_profiles_set_every_generic_default_under_its_config_key():
    options = config_options(build_config_parser())
    values = _default_profile_values()
    covered = set()
    for key, value in values.items():
        field = options[key]
        if field not in PIPELINE_DEFAULTS:
            continue
        # The profiles' key-to-field rule agrees with the CLI option table.
        assert profiles.profile_field(key) == field, key
        assert value == PIPELINE_DEFAULTS[field], key
        assert type(value) is type(PIPELINE_DEFAULTS[field]), key
        covered.add(field)

    assert covered == set(PIPELINE_DEFAULTS)


def test_profiles_take_seedvr2_defaults_from_its_config():
    values = _default_profile_values()
    seedvr2 = SeedVR2Config()

    assert values["seedvr2-model"] == seedvr2.dit_model
    assert values["seedvr2-resolution"] == seedvr2.resolution
    assert values["seedvr2-max-resolution"] == seedvr2.max_resolution
    assert values["seedvr2-fp8-backend"] == seedvr2.fp8_backend
    assert values["seedvr2-color-correction"] == seedvr2.color_correction
    assert dataclasses.asdict(WorkflowConfig().seedvr2) == dataclasses.asdict(seedvr2)


def test_workflow_config_runs_the_default_enhancement_presets_stages():
    # The shared enhancement values leave SeedVR2 and blend off for each preset
    # to enable; WorkflowConfig runs its default preset's stages.
    cfg = WorkflowConfig()
    preset = resolve_enhancement_preset(DEFAULT_ENHANCEMENT_PRESET)

    assert cfg.enhancement_preset == DEFAULT_ENHANCEMENT_PRESET
    for key in ("run-tiled-redraw", "run-color-match", "run-seedvr2", "run-blend", "run-model-upscale", "run-dlss5"):
        assert getattr(cfg, key.replace("-", "_")) == preset[key], key
    assert resolve_enhancement_preset("base-only")["run-seedvr2"] is False
    assert resolve_enhancement_preset("base-only")["run-blend"] is False
