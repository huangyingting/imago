from dataclasses import replace

import pytest

from imago.loaders import LoraCatalogEntry
from imago.backends.krea2_contract import bundled_asset

DISTILL_ADAPTER = bundled_asset("distillation")
SDA_ADAPTER = bundled_asset("diversity")
STYLE_REFERENCE_ADAPTER = bundled_asset("style_reference")
from imago.planning import (
    PLAN_SCHEMA,
    resolve_execution_plan,
    validate_execution_plan,
)
from imago.backends.render_planning import DenoisePhase
from imago.bundles import default_bundle
from imago.workflow_config import WorkflowConfig


def test_default_plan_preserves_configured_generation_and_finish_order():
    cfg = WorkflowConfig(loras=list(default_bundle().loras))

    plan = resolve_execution_plan(cfg)

    assert plan.intent.workflow == "standard"
    assert plan.render.strategy == "single-pass"
    assert plan.render.conditioning.protocol == "text"
    assert plan.render.denoise.program_id == "configured"
    assert plan.render.denoise.sampler == cfg.sampler_name
    assert plan.render.denoise.scheduler == cfg.scheduler
    assert plan.render.denoise.steps == cfg.steps
    assert [stage.stage_id for stage in plan.finish] == ["seedvr2", "blend"]
    assert [
        adapter.model for adapter in plan.render.foundation.static_adapters
    ] == [cfg.loras[0][0]]
    assert plan.fingerprint == resolve_execution_plan(cfg).fingerprint


def test_fast_plan_is_a_complete_four_step_kernel():
    plan = resolve_execution_plan(
        WorkflowConfig(prompt_adherence_strength=0.0, 
            workflow="fast",
            loras=[],
            run_seedvr2=False,
            run_blend=False,
        )
    )

    assert plan.render.denoise.program_id == "fast-4"
    assert plan.render.denoise.sampler == "euler"
    assert plan.render.denoise.scheduler == "simple"
    assert plan.render.denoise.steps == 4
    assert plan.render.denoise.phases == (DenoisePhase(0, 4),)
    assert [
        adapter.model for adapter in plan.render.foundation.static_adapters
    ] == [DISTILL_ADAPTER]
    assert plan.render.foundation.runtime_adapters == ()


def test_explore_plan_uses_one_schedule_and_a_two_step_runtime_adapter():
    plan = resolve_execution_plan(
        WorkflowConfig(prompt_adherence_strength=0.0, 
            workflow="explore",
            loras=[],
            run_seedvr2=False,
            run_blend=False,
        )
    )

    assert plan.render.denoise.program_id == "explore-8"
    assert plan.render.denoise.sampler == "euler"
    assert plan.render.denoise.scheduler == "simple"
    assert plan.render.denoise.steps == 8
    assert plan.render.denoise.phases == (
        DenoisePhase(0, 2, ("diversity.sda",)),
        DenoisePhase(2, 8),
    )
    assert [
        adapter.model for adapter in plan.render.foundation.runtime_adapters
    ] == [SDA_ADAPTER]
    assert plan.render.foundation.static_adapters == ()


def test_style_reference_plan_preserves_model_and_sampling_kernel():
    cfg = WorkflowConfig(
        dit_model_name="krea2/moodyKrea2Mix_v50BF16.safetensors",
        sampler_name="er_sde",
        scheduler="beta",
        loras=[],
        run_seedvr2=False,
        run_blend=False,
    ).with_references("style", (("style", "style-one.png", ""), ("style", "style-two.png", "")))

    plan = resolve_execution_plan(cfg)

    assert plan.intent.reference_roles == ("style-1", "style-2")
    assert plan.render.strategy == "single-pass"
    assert plan.render.conditioning.protocol == "style-reference"
    assert plan.render.foundation.model == cfg.dit_model_name
    assert [
        adapter.model for adapter in plan.render.foundation.static_adapters
    ] == [STYLE_REFERENCE_ADAPTER]
    assert plan.render.foundation.runtime_adapters == ()
    assert plan.render.denoise.program_id == "style-reference-8"
    assert plan.render.denoise.sampler == "er_sde"
    assert plan.render.denoise.scheduler == "beta"
    assert plan.render.denoise.steps == 8
    assert plan.render.denoise.cfg == 1.0
    assert plan.capability_ids[:2] == (
        "conditioning.style-reference",
        "denoise.style-reference-8",
    )


def test_style_reference_plan_merges_one_catalogued_character_first(
    monkeypatch,
):
    character = "characters/portrait__v1.0.0.safetensors"
    monkeypatch.setattr(
        WorkflowConfig,
        "resolve_lora_catalog",
        lambda _cfg: {
            character: LoraCatalogEntry("character", False),
        },
    )
    cfg = WorkflowConfig(
        loras=[(character, 0.8)],
        run_seedvr2=False,
        run_blend=False,
    ).with_references("style", (("style", "style.png", ""),))

    plan = resolve_execution_plan(cfg)

    assert [
        (adapter.model, adapter.role, adapter.strength)
        for adapter in plan.render.foundation.static_adapters
    ] == [
        (character, "character", 0.8),
        (STYLE_REFERENCE_ADAPTER, "protocol", 1.0),
    ]


def test_style_reference_plan_merges_explicitly_compatible_loras(
    monkeypatch,
):
    control = "human-controls/loraholic-hair__v1.0.0.safetensors"
    style = "styles/loraholic-candid__v0.1.0.safetensors"
    monkeypatch.setattr(
        WorkflowConfig,
        "resolve_lora_catalog",
        lambda _cfg: {
            control: LoraCatalogEntry("control", True),
            style: LoraCatalogEntry("style", True),
        },
    )
    cfg = WorkflowConfig(
        loras=[(control, 1.5), (style, 3.0)],
        run_seedvr2=False,
        run_blend=False,
    ).with_references("style", (("style", "style.png", ""),))

    plan = resolve_execution_plan(cfg)

    assert [
        (adapter.model, adapter.role)
        for adapter in plan.render.foundation.static_adapters
    ] == [
        (control, "control"),
        (style, "style"),
        (STYLE_REFERENCE_ADAPTER, "protocol"),
    ]


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        (
            {"workflow": "explore"},
            "cannot be combined with creative",
        ),
        (
            {
                "workflow": "fast",
                "visual_relay_mode": "fast",
                "loras": [],
            },
            "direct single-pass generation only",
        ),
        (
            {
                "workflow": "explore",
                "visual_relay_mode": "fast",
                "loras": [],
            },
            "direct single-pass generation only",
        ),
        (
            {
                "workflow": "fast",
                "run_tiled_redraw": True,
                "loras": [],
            },
            "does not support tiled redraw",
        ),
        (
            {
                "workflow": "explore",
                "run_tiled_redraw": True,
                "loras": [],
            },
            "does not support tiled redraw",
        ),
    ],
)
def test_incompatible_semantic_intents_fail_before_execution(updates, message):
    with pytest.raises(ValueError, match=message):
        resolve_execution_plan(WorkflowConfig(prompt_adherence_strength=0.0, **{"loras": list(default_bundle().loras), **updates}))


def test_fixed_workflows_take_text_conditioning_only():
    cfg = replace(
        WorkflowConfig(prompt_adherence_strength=0.0, width=1024, height=1024, loras=[]).with_references(
            "identity", (("subject", "/tmp/subject.png", ""),),
        ),
        workflow="fast",
    )
    with pytest.raises(ValueError, match="supports text conditioning only"):
        resolve_execution_plan(cfg)


def test_visual_relay_is_an_explicit_multi_pass_render_strategy():
    plan = resolve_execution_plan(
        WorkflowConfig(prompt_adherence_strength=0.0, 
            visual_relay_mode="fast",
            loras=[],
            run_seedvr2=False,
            run_blend=False,
        )
    )

    assert plan.render.strategy == "visual-relay"
    assert plan.render.conditioning.protocol == "relay"
    assert plan.capability_ids[:2] == (
        "render.visual-relay",
        "denoise.standard",
    )


def test_plan_validator_rejects_a_schedule_gap():
    plan = resolve_execution_plan(
        WorkflowConfig(loras=[], run_seedvr2=False, run_blend=False)
    )
    broken = replace(
        plan,
        render=replace(
            plan.render,
            denoise=replace(
                plan.render.denoise,
                phases=(DenoisePhase(1, plan.render.denoise.steps),),
            ),
        ),
    )

    with pytest.raises(ValueError, match="contiguous"):
        validate_execution_plan(broken)


def test_plan_json_contains_versioned_capabilities_and_fingerprint():
    plan = resolve_execution_plan(
        WorkflowConfig(loras=[], run_seedvr2=False, run_blend=False)
    )

    payload = plan.as_json()

    assert payload["schema"] == PLAN_SCHEMA
    assert payload["fingerprint"] == plan.fingerprint
    assert payload["capabilities"] == [
        {"id": "conditioning.text", "revision": 1},
        {"id": "denoise.standard", "revision": 1},
        {"id": "guidance.none", "revision": 1},
    ]
