"""Visual-relay geometry and workflow integration tests."""

from __future__ import annotations

from pathlib import Path

import torch

from krea2pipe import metadata, visual_relay, workflow
from krea2pipe.workflow import WorkflowConfig


def test_source_dimensions_preserve_aspect_ratio_and_model_alignment():
    assert visual_relay.source_dimensions(2048, 2048) == (1024, 1024)
    assert visual_relay.source_dimensions(2048, 1024) == (1024, 512)
    assert visual_relay.source_dimensions(768, 1024) == (768, 1024)


def test_relay_presets_match_exact_prefixes_and_detect_custom_values():
    assert (
        visual_relay.matching_preset_id(
            visual_relay.DEFAULT_SOURCE_PREFIX,
            visual_relay.SOURCE_PRESETS,
        )
        == "editorial-caricature"
    )
    assert (
        visual_relay.matching_preset_id(
            "A custom intermediate.",
            visual_relay.SOURCE_PRESETS,
        )
        == "custom"
    )


def test_validate_depth_model_requires_the_complete_snapshot(tmp_path):
    model = tmp_path / "depth_anything" / "depth"
    model.mkdir(parents=True)
    for name in visual_relay.DEPTH_MODEL_FILES:
        (model / name).touch()

    assert visual_relay.validate_depth_model(str(tmp_path), "depth") == model

    (model / "model.safetensors").unlink()
    try:
        visual_relay.validate_depth_model(str(tmp_path), "depth")
    except FileNotFoundError as exc:
        assert "model.safetensors" in str(exc)
    else:
        raise AssertionError("incomplete depth model was accepted")


def test_workflow_routes_visual_relay_through_normal_finish(monkeypatch):
    image = torch.full((1, 64, 64, 3), 0.75)
    source = torch.full((1, 32, 32, 3), 0.25)
    depth = torch.full((1, 32, 32, 3), 0.5)
    observed = {}

    def fake_run(_pipe, **kwargs):
        observed.update(kwargs)
        return visual_relay.RelayResult(
            image=image,
            source=source,
            depth=depth,
            source_prompt="source prefix, one prompt",
            target_prompt="target prefix, one prompt",
            source_width=32,
            source_height=32,
        )

    monkeypatch.setattr(visual_relay, "run", fake_run)
    monkeypatch.setattr(
        visual_relay,
        "validate_depth_model",
        lambda *_args: Path("/models/depth"),
    )
    monkeypatch.setattr(
        workflow.loaders,
        "require_model",
        lambda *_args: "/models/control.safetensors",
    )

    cfg = WorkflowConfig(
        prompt="one prompt",
        width=64,
        height=64,
        visual_relay_mode="fast",
        loras=[],
        run_seedvr2=False,
        run_blend=False,
        save=False,
        device="cpu",
    )
    output = workflow._run_workflow(
        cfg,
        inputs=(None, None, None),
    )

    assert observed["prompt"] == "one prompt"
    assert observed["mode"] == "fast"
    assert observed["identity_lora"] is None
    assert output.rendered_prompt == "target prefix, one prompt"
    assert output.result.stages["relay_source"] is source
    assert output.result.stages["relay_depth"] is depth
    assert torch.equal(output.result.image, image)


def test_manifest_records_both_relay_prompts_and_atomic_fidelity():
    cfg = WorkflowConfig(
        prompt="one unchanged prompt",
        visual_relay_mode="fidelity",
        loras=[("character.safetensors", 0.75)],
    )

    manifest = metadata.build_generation_manifest(
        cfg,
        cfg.resolve_effective_prompt(),
        2048,
        2048,
        rendered_prompt=(
            f"{cfg.visual_relay_target_prefix} {cfg.resolve_effective_prompt()}"
        ),
    )
    relay = manifest["base"]["visual_relay"]

    assert relay["mode"] == "fidelity"
    assert relay["identity_edit"] is True
    assert relay["identity_adapter"] == {
        "name": "_internal/conradlocke-identity-edit__v1.2.0.safetensors",
        "strength": 1.0,
    }
    assert relay["clean_latent"] is True
    assert relay["source_preset"] == "editorial-caricature"
    assert relay["source_prefix"] == visual_relay.DEFAULT_SOURCE_PREFIX
    assert relay["target_preset"] == "cinematic-photo"
    assert relay["target_prefix"] == visual_relay.DEFAULT_TARGET_PREFIX
    assert relay["source_prompt"].endswith("one unchanged prompt")
    assert relay["target_prompt"].endswith("one unchanged prompt")
    assert manifest["models"]["loras"] == [
        {
            "name": "character.safetensors",
            "strength": 0.75,
            "triggers": [],
        }
    ]
