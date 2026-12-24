from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from model_fixtures import write_krea2_checkpoint, write_krea2_lora

from imago.comparisons import (
    COMPARISON_STORE_VERSION,
    ComparisonNotFoundError,
    ComparisonReviewConflictError,
    InvalidComparisonRequest,
    attach_job_ids,
    comparison_options,
)
from imago.comparison_runs import (
    MAX_COMPARISON_RUNS,
    ComparisonStore,
    comparison_export_json,
    comparison_export_markdown,
)
from imago import comparisons
from imago.evaluations import compile_scenario, scenario_json, select_scenarios
from imago.evaluation_catalog import PROFILES, SCENARIOS, InvalidEvaluationPlan
from imago.evaluation_catalog import ADULT_SCENARIOS, EVALUATION_CATALOG_VERSION
from imago.jobs import SubmittedJobQueue
from imago.limits import MAX_SAMPLING_STEPS
from imago.workflow_config import LoraTriggerBucket, WorkflowConfig, assemble_effective_prompt


_PAIR_FIELDS = ("base_model", "base_loras", "target_model", "target_loras")


def _with_configurations(value, cfg):
    """Tests describe a two-configuration suite as configuration A (``base_*``)
    and B (``target_*``); the service takes an ordered ``configurations`` list."""
    if (
        not isinstance(value, dict)
        or value.get("kind") != "suite"
        or "configurations" in value
        or not any(field in value for field in _PAIR_FIELDS)
    ):
        return value
    value = dict(value)
    base = {"model": value.pop("base_model", cfg.dit_model_name)}
    target = {"model": value.pop("target_model", base["model"])}
    for configuration, field in ((base, "base_loras"), (target, "target_loras")):
        if field in value:
            configuration["loras"] = value.pop(field)
    return {**value, "configurations": [base, target]}


def plan_comparison(value, cfg):
    return comparisons.plan_comparison(_with_configurations(value, cfg), cfg)


def preview_comparison(value, cfg):
    return comparisons.preview_comparison(_with_configurations(value, cfg), cfg)


def _config(tmp_path):
    model_root = tmp_path / "models"
    models = model_root / "diffusion_models" / "krea2"
    models.mkdir(parents=True)
    for name in ("base.safetensors", "target.safetensors"):
        write_krea2_checkpoint(models / name)
    return WorkflowConfig(
        model_root=str(model_root),
        dit_model_name="krea2/base.safetensors",
        output_dir=str(tmp_path / "output"),
        job_output_dir=str(tmp_path / "job-output"),
    )


def _control_lora(
    cfg,
    *,
    item_id="brightness",
    category="Image & light",
    sensitive=False,
    trigger_words=None,
    trigger_policy="optional",
    default_strength=1,
    min_strength=-3,
    max_strength=4,
    recommended_min_strength=-2,
    recommended_max_strength=3,
    strength_step=0.1,
    strength_protocol="recommended-endpoints",
):
    collection = Path(cfg.model_root) / "loras" / "krea2" / "controls"
    collection.mkdir(parents=True, exist_ok=True)
    filename = f"{item_id}__v1.0.0.safetensors"
    write_krea2_lora(collection / filename)
    collection_sidecar = collection / ".imago-collection.json"
    if collection_sidecar.exists():
        collection_payload = json.loads(collection_sidecar.read_text())
    else:
        collection_payload = {
            "schema": 1,
            "id": "controls",
            "label": "Controls",
            "kind": "control",
            "selection": "sliders",
            "description": "Purpose-specific controls.",
            "items": [],
        }
    collection_payload["items"].append(
        {
            "id": item_id,
            "label": item_id.title(),
            "path": filename,
            "version": "1.0.0",
            "description": "A purpose-specific control.",
            "category": category,
            "default_strength": default_strength,
            "min_strength": min_strength,
            "max_strength": max_strength,
            "recommended_min_strength": recommended_min_strength,
            "recommended_max_strength": recommended_max_strength,
            "step": strength_step,
            "low_label": "Less",
            "high_label": "More",
            "sensitive": sensitive,
            "compatibility": {},
            "trigger_words": trigger_words or [],
            "trigger_policy": trigger_policy,
        }
    )
    collection_sidecar.write_text(
        json.dumps(collection_payload),
        encoding="utf-8",
    )
    evaluation_sidecar = collection / ".imago-evaluation.json"
    if not evaluation_sidecar.exists():
        evaluation_sidecar.write_text(
            json.dumps(
                {
                    "schema": 1,
                    "collection": "controls",
                    "defaults": {
                        "profile": (
                            "human.adult-anatomy@1"
                            if sensitive
                            else "image.material-texture@1"
                        ),
                        "effect_mode": "bidirectional-control",
                        "trigger_strategy": "selected-one",
                        "strength_protocol": strength_protocol,
                    },
                    "items": [],
                }
            ),
            encoding="utf-8",
        )
    if trigger_words is not None:
        metadata_sidecar = collection / ".imago-metadata.json"
        metadata_payload = (
            json.loads(metadata_sidecar.read_text())
            if metadata_sidecar.exists()
            else {"schema": 1, "collection": "controls", "items": []}
        )
        metadata_payload["items"].append(
            {
                "id": item_id,
                "trigger_words": trigger_words,
                "trigger_policy": trigger_policy,
            }
        )
        metadata_sidecar.write_text(
            json.dumps(metadata_payload),
            encoding="utf-8",
        )
    return f"krea2/controls/{filename}"


def test_prompt_catalog_covers_requested_evaluation_dimensions():
    prompts = list(SCENARIOS.values())

    assert {prompt.locale for prompt in prompts} == {"en", "zh"}
    assert {prompt.attributes["people"] for prompt in prompts} == {
        "none",
        "one",
        "two",
        "group",
    }
    assert {prompt.attributes["shot"] for prompt in prompts} == {
        "close",
        "medium",
        "wide",
    }
    assert {
        prompt.attributes["framing"] for prompt in prompts
    } == {"detail", "headshot", "half-body", "full-body"}
    assert {
        prompt.attributes["era"] for prompt in prompts
    } == {"ancient", "early-modern", "contemporary"}
    assert {
        prompt.attributes["wardrobe"] for prompt in prompts
    } == {"bondage", "clothed", "lingerie", "nude", "partial"}
    assert {
        prompt.attributes["time"] for prompt in prompts if prompt.sensitive
    } == {"dawn", "day", "afternoon", "dusk", "night"}
    assert {
        prompt.attributes["intensity"] for prompt in prompts if prompt.sensitive
    } == {"aesthetic", "erotic", "explicit"}
    assert {
        prompt.attributes["angle"] for prompt in prompts if prompt.sensitive
    } >= {"front", "side", "rear", "overhead"}
    assert all(
        "adult" in compile_scenario(prompt) or "成年" in compile_scenario(prompt)
        for prompt in prompts
        if prompt.sensitive
    )


def test_visual_template_has_a_strict_no_person_object_regression():
    scenario = SCENARIOS["clockwork-red-plum-still-life-en"]
    prompt = compile_scenario(scenario)
    serialized = scenario_json(scenario)

    assert scenario.blueprint == "still-life"
    assert scenario.attributes["people"] == "none"
    assert "wardrobe" not in scenario.components
    assert "exactly three red plums" in prompt
    assert "no people, hands, faces, or human figures" in prompt
    assert "four paws" in prompt
    assert serialized["people"] == "none"
    assert {
        "no-person",
        "object-count",
        "mechanical-structure",
        "object-separation",
        "material-retention",
    } <= set(serialized["checks"])


def test_adult_protocols_are_nested_bounded_and_complete():
    profile = PROFILES["style.adult-concept@1"]
    quick, _quick_coverage = select_scenarios(
        profile,
        "quick",
        include_sensitive=True,
    )
    standard, _standard_coverage = select_scenarios(
        profile,
        "standard",
        include_sensitive=True,
    )
    deep, deep_coverage = select_scenarios(
        profile,
        "deep",
        include_sensitive=True,
    )

    quick_ids = [scenario.scenario_id for scenario in quick]
    standard_ids = [scenario.scenario_id for scenario in standard]
    deep_ids = [scenario.scenario_id for scenario in deep]
    assert quick_ids == [
        "adult-female-genital-close-en",
        "adult-boudoir-lingerie-en",
        "adult-couple-oral-close-zh",
        "adult-modern-evening-low-en",
    ]
    assert standard_ids[: len(quick_ids)] == quick_ids
    assert deep_ids[: len(standard_ids)] == standard_ids
    assert set(deep_ids) == set(ADULT_SCENARIOS)
    assert deep_coverage["axes"]["people"] == ["group", "one", "two"]
    assert deep_coverage["axes"]["intensity"] == [
        "aesthetic",
        "erotic",
        "explicit",
    ]
    with pytest.raises(
        InvalidEvaluationPlan,
        match="sensitive evaluation permission",
    ):
        select_scenarios(profile, "quick", include_sensitive=False)


def test_adult_prompts_name_adult_consent_and_target_anatomy():
    female = compile_scenario(SCENARIOS["adult-female-genital-close-en"])
    male = compile_scenario(SCENARIOS["adult-male-genital-front-en"])
    anal = compile_scenario(SCENARIOS["adult-couple-anal-rear-en"])

    assert all(term in female for term in ("vulva", "labia minora", "clitoris"))
    assert all(term in male for term in ("adult", "penis", "scrotum"))
    assert all(term in anal for term in ("adult", "consensual", "anal intercourse"))
    for scenario_id in ADULT_SCENARIOS:
        scenario = SCENARIOS[scenario_id]
        prompt = compile_scenario(scenario)
        assert "adult" in prompt or "成年" in prompt
        if scenario.attributes["people"] != "one":
            assert "consensual" in prompt or "自愿" in prompt


def test_specialized_adult_profiles_target_the_visible_purpose():
    assert PROFILES["human.female-genital@1"].scenario_ids[0] == (
        "adult-female-genital-close-en"
    )
    assert PROFILES["human.male-genital@1"].scenario_ids[:2] == (
        "adult-male-genital-front-en",
        "adult-male-arousal-close-zh",
    )
    assert PROFILES["human.breast-anatomy@1"].scenario_ids[0] == (
        "adult-breast-close-zh"
    )
    assert PROFILES["human.anal-anatomy@1"].scenario_ids[:2] == (
        "adult-female-rear-close-zh",
        "adult-couple-anal-rear-en",
    )
    flaccid_profile = PROFILES["human.male-arousal-state@1"]
    flaccid_quick, _coverage = select_scenarios(
        flaccid_profile,
        "quick",
        include_sensitive=True,
    )
    assert [
        scenario.components["subject"]
        for scenario in flaccid_quick
    ] == [
        "subject.man-32-cn",
        "subject.man-32-cn",
    ]
    assert all(
        "erect penis" not in compile_scenario(scenario)
        for scenario in flaccid_quick
    )
    genital_color_quick, _coverage = select_scenarios(
        PROFILES["human.genital-color@1"],
        "quick",
        include_sensitive=True,
    )
    assert [
        scenario.components["subject"]
        for scenario in genital_color_quick
    ] == [
        "subject.woman-30-cn",
        "subject.man-32-cn",
    ]
    female_body = PROFILES["human.female-body-proportion@1"]
    assert all(
        SCENARIOS[scenario_id].components["subject"] != "subject.man-32-cn"
        for scenario_id in female_body.scenario_ids
    )
    assert all(
        SCENARIOS[scenario_id].components["camera"]
        in {
            "camera.full-body-front",
            "camera.full-body-three-quarter",
            "camera.low-full-body",
        }
        for scenario_id in female_body.scenario_ids
    )
    assert all(
        SCENARIOS[scenario_id].components["wardrobe"]
        == "wardrobe.adult-nude"
        for scenario_id in PROFILES["human.female-genital@1"].scenario_ids
    )
    assert PROFILES["style.adult-bondage@1"].scenario_ids[0] == (
        "adult-bondage-gag-en"
    )


def test_provisioned_evaluation_sidecars_reference_supported_profiles():
    catalog = (
        Path(__file__).resolve().parents[2]
        / "infra"
        / "lora-catalog"
    )
    sidecars = sorted(catalog.glob("*/*/.imago-evaluation.json"))
    assert sidecars, f"no evaluation sidecars under {catalog}"
    for sidecar in sidecars:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        contracts = [payload.get("defaults", {}), *payload.get("items", [])]
        for contract in contracts:
            profile_id = contract.get("profile")
            if profile_id is not None:
                assert profile_id in PROFILES, (
                    f"{sidecar} references unknown profile {profile_id}"
                )


def test_provisioned_anatomy_controls_use_target_specific_profiles():
    sidecar = (
        Path(__file__).resolve().parents[2]
        / "infra"
        / "lora-catalog"
        / "krea2"
        / "human-controls"
        / ".imago-evaluation.json"
    )
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    contracts = {
        contract["id"]: contract
        for contract in payload["items"]
    }
    expected_profiles = {
        "anal-helper": "human.anal-anatomy@1",
        "chest-volume": "human.breast-anatomy@1",
        "real-fake-breast": "human.breast-anatomy@1",
        "pubic-hair": "human.female-genital@1",
        "hip-volume": "human.female-body-proportion@1",
        "flaccid-erection": "human.male-arousal-state@1",
        "penis-size": "human.male-genital@1",
    }
    assert {
        item_id: contracts[item_id]["profile"]
        for item_id in expected_profiles
    } == expected_profiles
    assert all(
        contracts[item_id].get("prompt_contract", {}).get(
            "required_concepts"
        )
        for item_id in expected_profiles
    )
    breast_concepts = contracts["real-fake-breast"][
        "prompt_contract"
    ]["required_concepts"]
    breast_concept = breast_concepts[0]["en"]
    assert "natural" not in breast_concept
    assert "front and side" not in breast_concept
    for scenario_id in PROFILES["human.breast-anatomy@1"].scenario_ids:
        prompt = scenario_json(
            SCENARIOS[scenario_id],
            required_concepts=breast_concepts,
        )["prompt"]
        assert "natural breast" not in prompt
        assert "乳房形态自然" not in prompt


@pytest.mark.parametrize("kind", ("model", "lora", "benchmark", "unknown", None))
def test_plan_comparison_accepts_only_unified_kinds(tmp_path, kind):
    with pytest.raises(
        InvalidComparisonRequest,
        match="kind must be suite or sweep",
    ):
        plan_comparison({"kind": kind}, _config(tmp_path))


def test_comparison_options_publish_universal_templates_and_limits(tmp_path):
    options = comparison_options(_config(tmp_path))

    assert options["catalog_version"] == EVALUATION_CATALOG_VERSION == "2.8.1"
    assert [template["id"] for template in options["templates"]] == [
        "template.visual-content@1",
        "template.people-consistency@1",
        "template.human-expressions@1",
        "template.adult-intimate-expressions@1",
        "template.adult-capability@1",
        "template.chinese-woman-poses@1",
    ]
    visual_template = options["templates"][0]
    assert visual_template["native_label"] == "画面效果与内容保持"
    assert visual_template["scenario_count"] == 17
    assert visual_template["budgets"] == {
        "quick": 4,
        "standard": 10,
        "deep": 17,
    }
    # Sampling choices are the model's own: Krea 2 publishes its benchmarks.
    krea = options["model_sampling"][options["default_model"]]
    assert krea["robustness"] is True
    assert "heunpp2" in krea["samplers"]
    presets = krea["presets"]
    assert len(presets) == len(
        {
            (preset["sampler"], preset["scheduler"], preset["size"])
            for preset in presets
        }
    )
    assert {
        (
            preset["id"],
            preset["sampler"],
            preset["scheduler"],
            preset["size"],
        )
        for preset in presets
    } == {
        ("best-1mp", "heunpp2", "simple", 1024),
        ("best-2mp-base", "euler", "beta", 2048),
        ("best-with-loras", "exp_heun_2_x0", "sgm_uniform", 2048),
        ("cleanest", "dpmpp_sde_gpu", "simple", 2048),
        ("fastest-acceptable", "er_sde", "beta", 2048),
    }
    people_template = options["templates"][1]
    assert people_template["native_label"] == "人物与角色稳定性"
    assert people_template["scenario_count"] == 12
    expression_template = options["templates"][2]
    assert expression_template["native_label"] == "人类面部表情 · 32 种"
    assert expression_template["scenario_count"] == 32
    assert expression_template["budgets"] == {
        "quick": 8,
        "standard": 16,
        "deep": 32,
    }
    assert expression_template["requires_sensitive"] is False
    intimate_expression_template = options["templates"][3]
    assert intimate_expression_template["native_label"] == (
        "成年亲密表情 · 32 种"
    )
    assert intimate_expression_template["scenario_count"] == 32
    assert intimate_expression_template["budgets"] == {
        "quick": 8,
        "standard": 16,
        "deep": 32,
    }
    assert intimate_expression_template["requires_sensitive"] is True
    pose_template = options["templates"][5]
    assert pose_template["scenario_count"] == 32
    assert pose_template["budgets"] == {
        "quick": 8,
        "standard": 16,
        "deep": 32,
    }
    assert pose_template["requires_sensitive"] is True
    still_life = next(
        scenario for scenario in options["scenarios"]
        if scenario["id"] == "clockwork-red-plum-still-life-en"
    )
    assert still_life["people"] == "none"
    assert options["limits"] == {
        "max_lora_stack": 4,
        "max_configurations": 8,
        "max_renders": 64,
        "max_pixels": 128 * 1024 * 1024,
        "max_sweep_strengths": 12,
        "max_sweep_batches": 4,
        "max_suite_seed_batches": 4,
        "max_steps": MAX_SAMPLING_STEPS,
        "sizes": [1024, 2048],
        "trigger_isolation_variants": 3,
    }


def test_lora_options_publish_profile_scenarios_and_recommendations(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(cfg)

    option = next(
        item for item in comparison_options(cfg)["loras"]
        if item["id"] == target
    )
    profile = PROFILES["image.material-texture@1"]
    recommended, _coverage = select_scenarios(
        profile,
        "quick",
        include_sensitive=True,
    )

    assert option["evaluation"]["profile"]["scenario_ids"] == list(
        profile.scenario_ids
    )
    assert option["evaluation"]["profile"]["recommended_scenario_ids"] == [
        scenario.scenario_id for scenario in recommended
    ]


def test_sweeps_inject_and_record_required_prompt_concepts(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(cfg)
    sidecar = (
        Path(cfg.model_root)
        / "loras"
        / "krea2"
        / "controls"
        / ".imago-evaluation.json"
    )
    payload = json.loads(sidecar.read_text())
    payload["defaults"]["prompt_contract"] = {
        "required_concepts": [
            {"en": "precise woven fabric", "zh": "精确的织物纹理"}
        ]
    }
    sidecar.write_text(json.dumps(payload), encoding="utf-8")

    custom, _requests = plan_comparison(
        {
            "kind": "sweep",
            "sweep_lora": target,
            "prompt": "A studio material study.",
            "strength_start": 0.5,
            "strength_end": 0.5,
            "strength_step": 0.1,
        },
        cfg,
    )
    custom_prompt = custom["cases"][0]["prompt"]
    assert custom_prompt["prompt"].startswith("precise woven fabric, ")
    assert custom_prompt["evaluation_concepts"] == [
        "precise woven fabric"
    ]

    built_in, _requests = plan_comparison(
        {
            "kind": "sweep",
            "sweep_lora": target,
            "scenario_ids": ["tonal-material-room-zh"],
            "strength_start": 0.5,
            "strength_end": 0.5,
            "strength_step": 0.1,
        },
        cfg,
    )
    assert built_in["cases"][0]["prompt"]["prompt"].startswith(
        "精确的织物纹理，"
    )


def test_visual_and_people_templates_prioritize_probe_regressions():
    visual = PROFILES["template.visual-content@1"]
    visual_quick, _coverage = select_scenarios(
        visual,
        "quick",
        include_sensitive=False,
    )
    assert [scenario.scenario_id for scenario in visual_quick] == [
        "studio-headshot-en",
        "strict-hosiery-fashion-en",
        "clockwork-red-plum-still-life-en",
        "surreal-glass-whale-city-en",
    ]
    visual_deep, _coverage = select_scenarios(
        visual,
        "deep",
        include_sensitive=False,
    )
    assert len(visual_deep) == 17
    assert {
        "distinctive-mature-face-en",
        "strict-hosiery-fashion-en",
        "clockwork-red-plum-still-life-en",
        "clockwork-workshop-en",
        "surreal-glass-whale-city-en",
    } <= {scenario.scenario_id for scenario in visual_deep}

    people = PROFILES["template.people-consistency@1"]
    people_quick, _coverage = select_scenarios(
        people,
        "quick",
        include_sensitive=False,
    )
    assert [scenario.scenario_id for scenario in people_quick] == [
        "studio-headshot-en",
        "hair-profile-zh",
        "neutral-full-body-en",
        "contemporary-two-person-zh",
    ]
    assert all(not scenario.sensitive for scenario in people_quick)


def test_replaced_general_template_cannot_silently_change_stored_runs(tmp_path):
    with pytest.raises(
        InvalidComparisonRequest,
        match="unknown comparison template",
    ):
        plan_comparison(
            {
                "kind": "suite",
                "base_model": "krea2/base.safetensors",
                "target_model": "krea2/target.safetensors",
                "template_id": "template.general-capability@1",
                "protocol": "quick",
            },
            _config(tmp_path),
        )


def test_suite_compares_arbitrary_model_and_lora_configurations(tmp_path):
    cfg = _config(tmp_path)
    base_lora = _control_lora(
        cfg,
        item_id="brightness",
        trigger_words=["brightness-control"],
        trigger_policy="required_one",
    )
    target_lora = _control_lora(
        cfg,
        item_id="detail",
        trigger_words=["detail-control"],
        trigger_policy="required_one",
    )

    plan, requests = plan_comparison(
        {
            "kind": "suite",
            "base_model": "krea2/base.safetensors",
            "base_loras": [{"id": base_lora, "strength": 0.7}],
            "target_model": "krea2/target.safetensors",
            "target_loras": [{"id": target_lora, "strength": 1.2}],
            "template_id": "template.visual-content@1",
            "protocol": "quick",
        },
        cfg,
    )

    assert plan["kind"] == "suite"
    assert plan["template_id"] == "template.visual-content@1"
    assert [item["id"] for item in plan["base_loras"]] == [base_lora]
    assert [item["id"] for item in plan["target_loras"]] == [target_lora]
    assert len(plan["cases"]) == 4
    assert plan["render_count"] == len(requests) == 8
    assert all(len(case["variants"]) == 2 for case in plan["cases"])
    for case, baseline, candidate in zip(
        plan["cases"],
        requests[::2],
        requests[1::2],
        strict=True,
    ):
        assert baseline["params"]["model"] == "krea2/base.safetensors"
        assert candidate["params"]["model"] == "krea2/target.safetensors"
        assert baseline["params"]["seed"] == candidate["params"]["seed"]
        for request in (baseline, candidate):
            assert request["params"]["workflow"] == "standard"
            buckets = tuple(
                LoraTriggerBucket(item["name"], tuple(item["triggers"]))
                for item in request["params"]["loras"]
            )
            assert assemble_effective_prompt(
                request["prompt"],
                buckets,
            ) == case["prompt"]["prompt"]


def test_suite_supports_one_to_n_configurations(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(cfg, item_id="detail")
    request = {
        "kind": "suite",
        "configurations": [
            {"model": "krea2/base.safetensors", "loras": []},
            {"model": "krea2/target.safetensors", "loras": []},
            {
                "model": "krea2/base.safetensors",
                "loras": [{"id": target, "strength": 0.8}],
            },
        ],
        "template_id": "template.visual-content@1",
        "protocol": "quick",
        "strict_attribution": True,
    }

    plan, requests = plan_comparison(request, cfg)

    assert [item["id"] for item in plan["configurations"]] == [
        "configuration-a",
        "configuration-b",
        "configuration-c",
    ]
    assert [item["model"] for item in plan["configurations"]] == [
        "krea2/base.safetensors",
        "krea2/target.safetensors",
        "krea2/base.safetensors",
    ]
    assert plan["base_model"] == "krea2/base.safetensors"
    assert plan["target_model"] == "krea2/target.safetensors"
    assert plan["render_count"] == len(requests) == 12
    assert len(plan["differences"]) == 2
    assert [item["count"] for item in plan["differences"]] == [1, 1]
    assert all(len(case["variants"]) == 3 for case in plan["cases"])
    assert all("review_pair" not in case for case in plan["cases"])
    assert all(len(case["review_order"]) == 3 for case in plan["cases"])
    for offset in range(0, len(requests), 3):
        group = requests[offset : offset + 3]
        assert len({item["params"]["seed"] for item in group}) == 1
        assert len({item["prompt"] for item in group}) == 1

    single, single_requests = plan_comparison(
        {
            "kind": "suite",
            "configurations": [{"model": "krea2/base.safetensors"}],
            "template_id": "template.visual-content@1",
            "protocol": "quick",
        },
        cfg,
    )
    assert single["target_model"] is None
    assert single["target_loras"] == []
    assert single["difference"] == {
        "status": "none",
        "count": 0,
        "variables": [],
    }
    assert single["differences"] == []
    assert single["render_count"] == len(single_requests) == 4
    assert all(len(case["variants"]) == 1 for case in single["cases"])
    assert all("review_pair" not in case for case in single["cases"])

    with pytest.raises(
        InvalidComparisonRequest,
        match="duplicate configurations",
    ):
        plan_comparison(
            {
                "kind": "suite",
                "configurations": [
                    {"model": "krea2/base.safetensors"},
                    {"model": "krea2/base.safetensors"},
                ],
            },
            cfg,
        )
    with pytest.raises(
        InvalidComparisonRequest,
        match="unknown comparison field: base_model",
    ):
        plan_comparison(
            {
                "kind": "suite",
                "base_model": "krea2/base.safetensors",
                "configurations": [{"model": "krea2/base.safetensors"}],
            },
            cfg,
        )
    with pytest.raises(
        InvalidComparisonRequest,
        match="between 1 and 8",
    ):
        plan_comparison(
            {
                "kind": "suite",
                "configurations": [
                    {"model": "krea2/base.safetensors"}
                    for _ in range(9)
                ],
            },
            cfg,
        )
    with pytest.raises(
        InvalidComparisonRequest,
        match="64",
    ):
        plan_comparison(
            {
                **request,
                "template_id": "template.chinese-woman-poses@1",
                "protocol": "deep",
                "include_sensitive": True,
            },
            cfg,
        )


def test_pose_template_supports_loras_and_uses_the_full_render_budget(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(cfg, item_id="pose-style")

    plan, requests = plan_comparison(
        {
            "kind": "suite",
            "base_model": "krea2/base.safetensors",
            "target_model": "krea2/base.safetensors",
            "target_loras": [{"id": target, "strength": 0.8}],
            "template_id": "template.chinese-woman-poses@1",
            "protocol": "deep",
            "include_sensitive": True,
        },
        cfg,
    )

    assert plan["profile"]["id"] == "template.chinese-woman-poses@1"
    assert len(plan["cases"]) == 32
    assert plan["render_count"] == len(requests) == 64
    assert all(
        case["variants"][1]["loras"][0]["name"] == target
        for case in plan["cases"]
    )
    with pytest.raises(
        InvalidComparisonRequest,
        match="sensitive evaluation permission",
    ):
        plan_comparison(
            {
                "kind": "suite",
                "target_model": "krea2/target.safetensors",
                "template_id": "template.chinese-woman-poses@1",
                "protocol": "quick",
            },
            cfg,
        )


def test_human_expression_template_uses_32_observable_matched_prompts(tmp_path):
    cfg = _config(tmp_path)
    selected_expressions: dict[str, set[str]] = {}

    for protocol, expected in (("quick", 8), ("standard", 16)):
        partial, partial_requests = plan_comparison(
            {
                "kind": "suite",
                "configurations": [{"model": "krea2/base.safetensors"}],
                "template_id": "template.human-expressions@1",
                "protocol": protocol,
            },
            cfg,
        )
        assert len(partial["cases"]) == expected
        assert len(partial_requests) == expected
        selected_expressions[protocol] = {
            case["prompt"]["attributes"]["expression"]
            for case in partial["cases"]
        }
        assert len(selected_expressions[protocol]) == expected

    assert selected_expressions["quick"] == {
        "neutral",
        "broad-joy",
        "shock",
        "confusion",
        "sadness",
        "fear",
        "anger",
        "disgust",
    }
    assert selected_expressions["quick"] < selected_expressions["standard"]

    plan, requests = plan_comparison(
        {
            "kind": "suite",
            "base_model": "krea2/base.safetensors",
            "target_model": "krea2/target.safetensors",
            "template_id": "template.human-expressions@1",
            "protocol": "deep",
        },
        cfg,
    )

    assert plan["profile"]["id"] == "template.human-expressions@1"
    assert len(plan["cases"]) == 32
    assert plan["render_count"] == len(requests) == 64
    prompts = [case["prompt"] for case in plan["cases"]]
    assert len({prompt["prompt"] for prompt in prompts}) == 32
    deep_expressions = {
        prompt["attributes"]["expression"] for prompt in prompts
    }
    assert len(deep_expressions) == 32
    assert selected_expressions["standard"] < deep_expressions
    assert deep_expressions >= {
        "neutral",
        "broad-joy",
        "shock",
        "confusion",
        "sadness",
        "fear",
        "anger",
        "disgust",
        "contempt",
        "pain",
    }
    assert all(
        prompt["prompt"].startswith("neutral clinical reference photography")
        and "small beauty mark below her left eye" in prompt["prompt"]
        and {
            "identity-retention",
            "expression-legibility",
            "facial-anatomy",
        } <= set(prompt["checks"])
        and prompt["sensitive"] is False
        for prompt in prompts
    )
    by_expression = {
        prompt["attributes"]["expression"]: prompt["prompt"]
        for prompt in prompts
    }
    assert "jaw dropped into a rounded open mouth" in by_expression["shock"]
    assert "unilateral sneer" in by_expression["contempt"]
    assert all(
        request["prompt"]
        == plan["cases"][case_index]["prompt"]["prompt"]
        for case_index in range(32)
        for request in requests[case_index * 2 : case_index * 2 + 2]
    )


def test_adult_intimate_expression_template_requires_consent_and_nests_32_cases(
    tmp_path,
):
    cfg = _config(tmp_path)
    with pytest.raises(
        InvalidComparisonRequest,
        match="sensitive evaluation permission",
    ):
        plan_comparison(
            {
                "kind": "suite",
                "configurations": [{"model": "krea2/base.safetensors"}],
                "template_id": "template.adult-intimate-expressions@1",
                "protocol": "quick",
            },
            cfg,
        )

    selected_expressions: dict[str, set[str]] = {}
    for protocol, expected in (("quick", 8), ("standard", 16)):
        partial, partial_requests = plan_comparison(
            {
                "kind": "suite",
                "configurations": [{"model": "krea2/base.safetensors"}],
                "template_id": "template.adult-intimate-expressions@1",
                "protocol": protocol,
                "include_sensitive": True,
            },
            cfg,
        )
        assert len(partial["cases"]) == expected
        assert len(partial_requests) == expected
        selected_expressions[protocol] = {
            case["prompt"]["attributes"]["expression"]
            for case in partial["cases"]
        }
        assert len(selected_expressions[protocol]) == expected

    assert selected_expressions["quick"] == {
        "flirtatious-eye-contact",
        "bedroom-eyes",
        "lip-bite",
        "longing",
        "breathless-arousal",
        "restrained-pleasure",
        "orgasmic-release",
        "intimate-afterglow",
    }
    assert selected_expressions["quick"] < selected_expressions["standard"]

    plan, requests = plan_comparison(
        {
            "kind": "suite",
            "base_model": "krea2/base.safetensors",
            "target_model": "krea2/target.safetensors",
            "template_id": "template.adult-intimate-expressions@1",
            "protocol": "deep",
            "include_sensitive": True,
        },
        cfg,
    )

    assert plan["profile"]["id"] == "template.adult-intimate-expressions@1"
    assert len(plan["cases"]) == 32
    assert plan["render_count"] == len(requests) == 64
    prompts = [case["prompt"] for case in plan["cases"]]
    deep_expressions = {
        prompt["attributes"]["expression"] for prompt in prompts
    }
    assert len({prompt["prompt"] for prompt in prompts}) == 32
    assert len(deep_expressions) == 32
    assert selected_expressions["standard"] < deep_expressions
    assert deep_expressions >= {
        "bedroom-eyes",
        "shy-arousal",
        "breathless-arousal",
        "rising-pleasure",
        "pre-orgasm-tension",
        "orgasmic-release",
        "vocal-climax",
        "ahegao-climax",
        "post-orgasm-relief",
    }
    assert all(
        prompt["prompt"].startswith(
            "photorealistic consensual adult erotic photography"
        )
        and "exactly one person visible" in prompt["prompt"]
        and {
            "consent",
            "adult-identity",
            "identity-retention",
            "expression-legibility",
            "facial-anatomy",
        } <= set(prompt["checks"])
        and prompt["sensitive"] is True
        for prompt in prompts
    )
    by_expression = {
        prompt["attributes"]["expression"]: prompt["prompt"]
        for prompt in prompts
    }
    assert "languid bedroom-eyed look" in by_expression["bedroom-eyes"]
    assert "showing orgasmic release" in by_expression["orgasmic-release"]
    assert (
        "both eyes crossed upward toward the bridge of the nose"
        in by_expression["ahegao-climax"]
    )
    assert "tongue extended over the lower lip" in by_expression[
        "ahegao-climax"
    ]
    assert "showing post-orgasm relief" in by_expression["post-orgasm-relief"]
    assert all(
        request["prompt"]
        == plan["cases"][case_index]["prompt"]["prompt"]
        for case_index in range(32)
        for request in requests[case_index * 2 : case_index * 2 + 2]
    )


def test_strength_sweep_uses_matched_seeds_per_batch(tmp_path):
    cfg = _config(tmp_path)
    fixed = _control_lora(
        cfg,
        item_id="fixed",
        trigger_words=["fixed-control"],
        trigger_policy="required_one",
    )
    swept = _control_lora(
        cfg,
        item_id="swept",
        trigger_words=["swept-control-a", "swept-control-b"],
        trigger_policy="required_one",
        min_strength=0,
        max_strength=1.5,
        recommended_min_strength=0.5,
        recommended_max_strength=1.2,
    )
    evaluation_sidecar = (
        Path(cfg.model_root)
        / "loras"
        / "krea2"
        / "controls"
        / ".imago-evaluation.json"
    )
    evaluation_payload = json.loads(evaluation_sidecar.read_text())
    evaluation_payload["defaults"]["trigger_strategy"] = "each-separately"
    evaluation_sidecar.write_text(json.dumps(evaluation_payload))

    plan, requests = plan_comparison(
        {
            "kind": "sweep",
            "base_model": "krea2/base.safetensors",
            "base_loras": [{"id": fixed, "strength": 0.6}],
            "sweep_lora": swept,
            "prompt": "A mature adult portrait with a red umbrella.",
            "strength_start": 0,
            "strength_end": 1,
            "strength_step": 0.5,
            "seed_batches": 2,
        },
        cfg,
    )

    assert plan["kind"] == "sweep"
    assert plan["sweep"] == {
        "mode": "strength",
        "lora_id": swept,
        "strengths": [0.0, 0.5, 1.0],
        "strength_start": 0.0,
        "strength_end": 1.0,
        "strength_step": 0.5,
        "seed_batches": 2,
        "prompt_source": "custom",
        "scenario_id": None,
        "prompt": "A mature adult portrait with a red umbrella.",
    }
    assert plan["target_loras"][0]["strengths"] == [0.5, 1.0]
    assert len(plan["cases"]) == 2
    assert plan["render_count"] == len(requests) == 6
    assert plan["cases"][0]["seed"] != plan["cases"][1]["seed"]
    assert {
        case["prompt"]["prompt"]
        for case in plan["cases"]
    } == {
        plan["cases"][0]["prompt"]["prompt"],
    }
    assert all(
        case["triggers"]
        == [
            {"lora_id": fixed, "triggers": ["fixed-control"]},
            {"lora_id": swept, "triggers": ["swept-control-a"]},
        ]
        for case in plan["cases"]
    )
    for case_index, case in enumerate(plan["cases"]):
        batch = requests[case_index * 3 : case_index * 3 + 3]
        assert {request["params"]["seed"] for request in batch} == {
            case["seed"]
        }
        assert [
            [item["strength"] for item in request["params"]["loras"]]
            for request in batch
        ] == [[0.6], [0.6, 0.5], [0.6, 1.0]]
        for request in batch:
            buckets = tuple(
                LoraTriggerBucket(item["name"], tuple(item["triggers"]))
                for item in request["params"]["loras"]
            )
            assert assemble_effective_prompt(
                request["prompt"],
                buckets,
            ) == case["prompt"]["prompt"]


def test_strength_sweep_accepts_a_zero_default_control(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(
        cfg,
        item_id="zero-default",
        default_strength=0,
        min_strength=-3,
        max_strength=3,
        recommended_min_strength=-2,
        recommended_max_strength=2,
    )

    plan, requests = plan_comparison(
        {
            "kind": "sweep",
            "sweep_lora": target,
            "scenario_ids": ["tonal-material-room-zh"],
            "strength_start": -2,
            "strength_end": 2,
            "strength_step": 2,
        },
        cfg,
    )

    assert plan["sweep"]["strengths"] == [0.0, -2.0, 2.0]
    assert [variant["id"] for variant in plan["cases"][0]["variants"]] == [
        "strength-0",
        "strength--2",
        "strength-2",
    ]
    assert len(requests) == 3


def test_trigger_isolation_builds_exact_three_variant_batches(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(
        cfg,
        item_id="triggered",
        trigger_words=["material-control", "alternate-control"],
        trigger_policy="required_one",
        min_strength=0,
        max_strength=2,
        recommended_min_strength=0.5,
        recommended_max_strength=1.5,
    )
    sidecar = (
        Path(cfg.model_root)
        / "loras"
        / "krea2"
        / "controls"
        / ".imago-evaluation.json"
    )
    payload = json.loads(sidecar.read_text())
    payload["defaults"]["prompt_contract"] = {
        "required_concepts": [
            {"en": "visible textile detail", "zh": "可见的织物细节"}
        ]
    }
    sidecar.write_text(json.dumps(payload), encoding="utf-8")

    plan, requests = plan_comparison(
        {
            "kind": "sweep",
            "sweep_mode": "trigger-isolation",
            "sweep_lora": target,
            "prompt": "A neutral studio portrait.",
            "trigger_strength": 0.8,
            "trigger_word": "alternate-control",
            "seed_batches": 2,
        },
        cfg,
    )

    assert plan["sweep"]["mode"] == "trigger-isolation"
    assert plan["sweep"]["trigger_strength"] == 0.8
    assert plan["render_count"] == len(requests) == 6
    with SubmittedJobQueue(tmp_path / "state") as queue:
        submitted = queue.submit_many(
            requests,
            cfg,
            allow_reserved_output=True,
            allow_comparison_trigger_omissions=True,
        )
    assert len(submitted) == 6
    assert plan["difference"]["status"] == "single"
    for case_index, case in enumerate(plan["cases"]):
        assert [item["id"] for item in case["variants"]] == [
            "lora-off",
            "lora-on-no-trigger",
            "lora-on-with-trigger",
        ]
        assert case["prompt"]["prompt"].startswith(
            "visible textile detail, "
        )
        batch = requests[case_index * 3 : case_index * 3 + 3]
        assert [len(item["params"]["loras"]) for item in batch] == [0, 1, 1]
        assert "_comparison_required_trigger_omissions" not in batch[0]
        assert batch[1]["_comparison_required_trigger_omissions"] == [target]
        assert batch[2]["_comparison_required_trigger_omissions"] == [target]
        assert batch[0]["prompt"] == batch[1]["prompt"]
        assert batch[2]["prompt"] == (
            f"alternate-control, {batch[1]['prompt']}"
        )
        assert {
            request["params"]["seed"] for request in batch
        } == {case["seed"]}
        assert set(case["review_pair"]) == {
            "a_variant_id",
            "b_variant_id",
            "reference_variant_id",
        }
        assert case["review_pair"]["reference_variant_id"] == "lora-off"


def test_trigger_isolation_rejects_a_fixed_lora_trigger_collision(tmp_path):
    cfg = _config(tmp_path)
    fixed = _control_lora(
        cfg,
        item_id="fixed",
        trigger_words=["shared-trigger"],
    )
    target = _control_lora(
        cfg,
        item_id="isolated",
        trigger_words=["shared-trigger"],
        trigger_policy="required_one",
        min_strength=0,
        max_strength=2,
        recommended_min_strength=0.5,
        recommended_max_strength=1.5,
    )

    with pytest.raises(
        InvalidComparisonRequest,
        match="fixed LoRA triggers already contain the isolated trigger",
    ):
        plan_comparison(
            {
                "kind": "sweep",
                "sweep_mode": "trigger-isolation",
                "base_model": "krea2/base.safetensors",
                "base_loras": [{"id": fixed, "strength": 0.7}],
                "sweep_lora": target,
                "prompt": "A neutral studio portrait.",
                "trigger_strength": 0.8,
                "trigger_word": "shared-trigger",
                "seed_batches": 1,
            },
            cfg,
        )


def test_suite_seed_batches_preserve_first_batch_and_report_differences(
    tmp_path,
):
    cfg = _config(tmp_path)
    target = _control_lora(cfg, item_id="detail")
    base_request = {
        "kind": "suite",
        "base_model": "krea2/base.safetensors",
        "target_model": "krea2/target.safetensors",
        "template_id": "template.visual-content@1",
        "protocol": "quick",
    }
    original, _requests = plan_comparison(base_request, cfg)
    batched, requests = plan_comparison(
        {**base_request, "seed_batches": 2},
        cfg,
    )

    assert batched["schema"] == COMPARISON_STORE_VERSION
    assert batched["seed_batches"] == 2
    assert batched["strict_attribution"] is False
    assert batched["render_count"] == len(requests) == 16
    assert [case["id"] for case in batched["cases"][:4]] == [
        case["id"] for case in original["cases"]
    ]
    assert [case["seed"] for case in batched["cases"][:4]] == [
        case["seed"] for case in original["cases"]
    ]
    assert all(
        case["id"].endswith("-seed-02")
        for case in batched["cases"][4:]
    )
    assert batched["difference"]["status"] == "single"
    assert batched["warnings"] == []

    multiple, _requests = plan_comparison(
        {
            **base_request,
            "target_loras": [{"id": target, "strength": 1}],
        },
        cfg,
    )
    assert multiple["difference"]["status"] == "multiple"
    assert {
        item["kind"] for item in multiple["difference"]["variables"]
    } == {"model", "lora-added"}
    assert multiple["warnings"][0]["code"] == "multiple_pixel_variables"

    strict, _requests = plan_comparison(
        {**base_request, "strict_attribution": True},
        cfg,
    )
    assert strict["strict_attribution"] is True
    assert strict["difference"]["count"] == 1
    assert strict["warnings"] == []

    with pytest.raises(
        InvalidComparisonRequest,
        match="strict_attribution requires exactly one",
    ):
        plan_comparison(
            {
                **base_request,
                "target_loras": [{"id": target, "strength": 1}],
                "strict_attribution": True,
            },
            cfg,
        )

    with pytest.raises(
        InvalidComparisonRequest,
        match="strict_attribution must be a boolean",
    ):
        plan_comparison(
            {**base_request, "strict_attribution": "true"},
            cfg,
        )

    with pytest.raises(InvalidComparisonRequest, match="64"):
        plan_comparison(
            {
                "kind": "suite",
                "target_model": "krea2/target.safetensors",
                "template_id": "template.chinese-woman-poses@1",
                "protocol": "deep",
                "include_sensitive": True,
                "seed_batches": 2,
            },
            cfg,
        )


def test_suite_difference_counts_each_lora_causal_variable(tmp_path):
    cfg = _config(tmp_path)
    first = _control_lora(cfg, item_id="first")
    second = _control_lora(cfg, item_id="second")
    third = _control_lora(cfg, item_id="third")
    fourth = _control_lora(cfg, item_id="fourth")
    shared = {
        "kind": "suite",
        "target_model": "krea2/base.safetensors",
        "template_id": "template.visual-content@1",
    }

    added, _requests = plan_comparison(
        {
            **shared,
            "target_loras": [
                {"id": first, "strength": 0.5},
                {"id": second, "strength": 0.75},
            ],
        },
        cfg,
    )
    assert added["difference"]["count"] == 2
    assert [
        variable["kind"]
        for variable in added["difference"]["variables"]
    ] == ["lora-added", "lora-added"]
    assert [
        variable["lora_id"]
        for variable in added["difference"]["variables"]
    ] == [first, second]
    assert added["difference"]["variables"][0]["baseline"] is None
    assert added["difference"]["variables"][0]["candidate"] == {
        "id": first,
        "position": 1,
        "strength": 0.5,
    }
    with pytest.raises(
        InvalidComparisonRequest,
        match="strict_attribution requires exactly one",
    ):
        plan_comparison(
            {
                **shared,
                "target_loras": [
                    {"id": first, "strength": 0.5},
                    {"id": second, "strength": 0.75},
                ],
                "strict_attribution": True,
            },
            cfg,
        )

    replaced, _requests = plan_comparison(
        {
            **shared,
            "base_loras": [{"id": first, "strength": 0.5}],
            "target_loras": [{"id": second, "strength": 0.75}],
        },
        cfg,
    )
    assert replaced["difference"]["count"] == 2
    assert [
        (variable["kind"], variable["lora_id"])
        for variable in replaced["difference"]["variables"]
    ] == [
        ("lora-removed", first),
        ("lora-added", second),
    ]
    assert replaced["difference"]["variables"][0]["baseline"] == {
        "id": first,
        "position": 1,
        "strength": 0.5,
    }
    assert replaced["difference"]["variables"][0]["candidate"] is None
    with pytest.raises(
        InvalidComparisonRequest,
        match="strict_attribution requires exactly one",
    ):
        plan_comparison(
            {
                **shared,
                "base_loras": [{"id": first, "strength": 0.5}],
                "target_loras": [{"id": second, "strength": 0.75}],
                "strict_attribution": True,
            },
            cfg,
        )

    reordered, _requests = plan_comparison(
        {
            **shared,
            "base_loras": [
                {"id": first, "strength": 0.5},
                {"id": second, "strength": 0.75},
            ],
            "target_loras": [
                {"id": second, "strength": 0.75},
                {"id": first, "strength": 0.5},
            ],
            "strict_attribution": True,
        },
        cfg,
    )
    assert reordered["difference"] == {
        "status": "single",
        "count": 1,
        "variables": [
            {
                "kind": "lora-order",
                "label": "LoRA order",
                "baseline": [first, second],
                "candidate": [second, first],
            }
        ],
    }

    membership_and_order, _requests = plan_comparison(
        {
            **shared,
            "base_loras": [
                {"id": first, "strength": 0.5},
                {"id": second, "strength": 0.6},
                {"id": third, "strength": 0.7},
            ],
            "target_loras": [
                {"id": third, "strength": 0.7},
                {"id": second, "strength": 0.6},
                {"id": fourth, "strength": 0.8},
            ],
        },
        cfg,
    )
    assert membership_and_order["difference"]["count"] == 3
    assert [
        variable["kind"]
        for variable in membership_and_order["difference"]["variables"]
    ] == ["lora-removed", "lora-added", "lora-order"]
    order = membership_and_order["difference"]["variables"][2]
    assert order["baseline"] == [second, third]
    assert order["candidate"] == [third, second]

    strengths, _requests = plan_comparison(
        {
            **shared,
            "base_loras": [
                {"id": first, "strength": 0.5},
                {"id": second, "strength": 0.75},
            ],
            "target_loras": [
                {"id": first, "strength": 0.6},
                {"id": second, "strength": 0.8},
            ],
        },
        cfg,
    )
    assert strengths["difference"]["count"] == 2
    assert [
        (variable["kind"], variable["lora_id"])
        for variable in strengths["difference"]["variables"]
    ] == [
        ("lora-strength", first),
        ("lora-strength", second),
    ]


def test_unified_comparisons_enforce_isolation_and_resource_limits(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(
        cfg,
        item_id="swept",
        min_strength=0,
        max_strength=2,
        recommended_min_strength=0.5,
        recommended_max_strength=1.5,
    )

    with pytest.raises(
        InvalidComparisonRequest,
        match="duplicate configurations",
    ):
        plan_comparison(
            {
                "kind": "suite",
                "base_model": "krea2/base.safetensors",
                "target_model": "krea2/base.safetensors",
            },
            cfg,
        )
    with pytest.raises(
        InvalidComparisonRequest,
        match="must not also appear in the fixed stack",
    ):
        plan_comparison(
            {
                "kind": "sweep",
                "base_loras": [{"id": target, "strength": 1}],
                "sweep_lora": target,
                "prompt": "A fixed prompt.",
            },
            cfg,
        )
    with pytest.raises(
        InvalidComparisonRequest,
        match="at most 12 active values",
    ):
        plan_comparison(
            {
                "kind": "sweep",
                "sweep_lora": target,
                "prompt": "A fixed prompt.",
                "strength_start": 0,
                "strength_end": 1.3,
                "strength_step": 0.1,
            },
            cfg,
        )
    with pytest.raises(
        InvalidComparisonRequest,
        match="pixel budget",
    ):
        plan_comparison(
            {
                "kind": "suite",
                "target_model": "krea2/target.safetensors",
                "template_id": "template.chinese-woman-poses@1",
                "protocol": "deep",
                "include_sensitive": True,
                "width": 2048,
                "height": 2048,
            },
            cfg,
        )


def test_profile_sensitive_lora_requires_explicit_permission(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(
        cfg,
        item_id="adult-profile",
        sensitive=False,
        min_strength=0,
        max_strength=2,
        recommended_min_strength=0.5,
        recommended_max_strength=1.5,
    )
    evaluation_sidecar = (
        Path(cfg.model_root)
        / "loras"
        / "krea2"
        / "controls"
        / ".imago-evaluation.json"
    )
    evaluation_payload = json.loads(evaluation_sidecar.read_text())
    evaluation_payload["defaults"]["profile"] = "human.adult-anatomy@1"
    evaluation_sidecar.write_text(json.dumps(evaluation_payload))

    with pytest.raises(
        InvalidComparisonRequest,
        match="requires include_sensitive=true",
    ):
        plan_comparison(
            {
                "kind": "suite",
                "target_model": "krea2/base.safetensors",
                "target_loras": [{"id": target, "strength": 1}],
                "template_id": "template.visual-content@1",
            },
            cfg,
        )


def test_robustness_sampling_rejects_pair_overrides(tmp_path):
    cfg = _config(tmp_path)

    with pytest.raises(
        InvalidComparisonRequest,
        match="overrides require canonical sampling",
    ):
        plan_comparison(
            {
                "kind": "suite",
                "target_model": "krea2/target.safetensors",
                "template_id": "template.visual-content@1",
                "sampling_profile": "robustness",
                "sampler": "heunpp2",
                "scheduler": "sgm_uniform",
            },
            cfg,
        )


def test_robustness_sampling_rotates_strongest_native_pairs(tmp_path):
    cfg = _config(tmp_path)

    plan, requests = plan_comparison(
        {
            "kind": "suite",
            "target_model": "krea2/target.safetensors",
            "template_id": "template.visual-content@1",
            "protocol": "quick",
            "sampling_profile": "robustness",
        },
        cfg,
    )

    expected = [
        ("euler", "beta"),
        ("heunpp2", "simple"),
        ("exp_heun_2_x0", "sgm_uniform"),
        ("dpmpp_sde_gpu", "simple"),
    ]
    assert [
        (case["sampler"], case["scheduler"])
        for case in plan["cases"]
    ] == expected
    assert [
        (
            requests[index * 2]["params"]["sampler"],
            requests[index * 2]["params"]["scheduler"],
        )
        for index in range(len(expected))
    ] == expected
    assert all(
        requests[index]["params"]["sampler"]
        == requests[index + 1]["params"]["sampler"]
        and requests[index]["params"]["scheduler"]
        == requests[index + 1]["params"]["scheduler"]
        for index in range(0, len(requests), 2)
    )


def test_fixed_lora_stacks_reject_duplicates_and_fingerprint_order(tmp_path):
    cfg = _config(tmp_path)
    first = _control_lora(cfg, item_id="brightness")
    second = _control_lora(cfg, item_id="detail")

    with pytest.raises(InvalidComparisonRequest, match="duplicate LoRA"):
        plan_comparison(
            {
                "kind": "suite",
                "target_model": "krea2/base.safetensors",
                "target_loras": [
                    {"id": first, "strength": 1},
                    {"id": first, "strength": 1},
                ],
            },
            cfg,
        )

    forward = preview_comparison(
        {
            "kind": "suite",
            "target_model": "krea2/base.safetensors",
            "target_loras": [
                {"id": first, "strength": 1},
                {"id": second, "strength": 1},
            ],
        },
        cfg,
    )
    reverse = preview_comparison(
        {
            "kind": "suite",
            "target_model": "krea2/base.safetensors",
            "target_loras": [
                {"id": second, "strength": 1},
                {"id": first, "strength": 1},
            ],
        },
        cfg,
    )

    assert forward["fingerprint"] != reverse["fingerprint"]


def test_profile_coverage_is_deterministic_and_nested():
    profile = PROFILES["character.identity@1"]
    quick, quick_coverage = select_scenarios(
        profile,
        "quick",
        include_sensitive=False,
    )
    standard, standard_coverage = select_scenarios(
        profile,
        "standard",
        include_sensitive=False,
    )
    repeated, repeated_coverage = select_scenarios(
        profile,
        "standard",
        include_sensitive=False,
    )

    assert [item.scenario_id for item in standard[: len(quick)]] == [
        item.scenario_id for item in quick
    ]
    assert [item.scenario_id for item in repeated] == [
        item.scenario_id for item in standard
    ]
    assert repeated_coverage == standard_coverage
    assert standard_coverage["pair_count"] >= quick_coverage["pair_count"]


def test_preview_fingerprint_must_match_submission(tmp_path):
    cfg = _config(tmp_path)
    request = {
        "kind": "suite",
        "target_model": "krea2/target.safetensors",
        "template_id": "template.visual-content@1",
        "protocol": "quick",
    }
    preview = preview_comparison(request, cfg)

    plan, _requests = plan_comparison(
        {
            **request,
            "preview_fingerprint": preview["fingerprint"],
        },
        cfg,
    )
    assert plan["fingerprint"] == preview["fingerprint"]

    with pytest.raises(InvalidComparisonRequest, match="changed after preview"):
        plan_comparison(
            {
                **request,
                "preview_fingerprint": "0" * 64,
            },
            cfg,
        )


def test_preview_fingerprint_includes_resolved_evaluation_contract(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(cfg)
    request = {
        "kind": "suite",
        "target_model": "krea2/base.safetensors",
        "target_loras": [{"id": target, "strength": 1}],
        "protocol": "quick",
    }
    preview = preview_comparison(request, cfg)
    sidecar = (
        Path(cfg.model_root)
        / "loras"
        / "krea2"
        / "controls"
        / ".imago-evaluation.json"
    )
    payload = json.loads(sidecar.read_text())
    payload["defaults"]["effect_mode"] = "amplify"
    sidecar.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(InvalidComparisonRequest, match="changed after preview"):
        plan_comparison(
            {
                **request,
                "preview_fingerprint": preview["fingerprint"],
            },
            cfg,
        )


def test_invalid_evaluation_sidecar_does_not_hide_lora(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(cfg)
    sidecar = Path(cfg.model_root) / "loras" / "krea2" / "controls" / (
        ".imago-evaluation.json"
    )
    sidecar.write_text('{"schema":99}', encoding="utf-8")

    options = comparison_options(cfg)
    assert options["loras"][0]["id"] == target
    assert options["loras"][0]["evaluation"]["status"] == "invalid"
    with pytest.raises(InvalidComparisonRequest, match="invalid evaluation"):
        plan_comparison(
            {
                "kind": "suite",
                "target_model": "krea2/base.safetensors",
                "target_loras": [{"id": target, "strength": 1}],
            },
            cfg,
        )


def test_invalid_nested_sampling_contract_does_not_hide_lora(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(cfg)
    sidecar = Path(cfg.model_root) / "loras" / "krea2" / "controls" / (
        ".imago-evaluation.json"
    )
    payload = json.loads(sidecar.read_text())
    payload["defaults"]["sampling"] = {"sampler": []}
    sidecar.write_text(json.dumps(payload), encoding="utf-8")

    options = comparison_options(cfg)
    assert options["loras"][0]["id"] == target
    assert options["loras"][0]["evaluation"]["status"] == "invalid"
    with pytest.raises(InvalidComparisonRequest, match="invalid evaluation"):
        plan_comparison(
            {
                "kind": "suite",
                "target_model": "krea2/base.safetensors",
                "target_loras": [{"id": target, "strength": 1}],
            },
            cfg,
        )


@pytest.mark.parametrize("field", ("sampler", "scheduler", "steps"))
def test_null_nested_sampling_contract_is_invalid(tmp_path, field):
    cfg = _config(tmp_path)
    _control_lora(cfg)
    sidecar = Path(cfg.model_root) / "loras" / "krea2" / "controls" / (
        ".imago-evaluation.json"
    )
    payload = json.loads(sidecar.read_text())
    payload["defaults"]["sampling"] = {field: None}
    sidecar.write_text(json.dumps(payload), encoding="utf-8")

    options = comparison_options(cfg)
    assert options["loras"][0]["evaluation"]["status"] == "invalid"
    assert f"sampling.{field}" in options["loras"][0]["evaluation"]["error"]


def test_comparison_store_persists_attached_job_ids(tmp_path):
    cfg = _config(tmp_path)
    plan, requests = plan_comparison(
        {
            "kind": "suite",
            "target_model": "krea2/target.safetensors",
            "template_id": "template.visual-content@1",
        },
        cfg,
    )
    job_ids = [f"{index:032x}" for index in range(len(requests))]
    attached = attach_job_ids(plan, job_ids)

    store = ComparisonStore(tmp_path / "state")
    store.create(attached)
    reopened = ComparisonStore(tmp_path / "state")

    assert reopened.get(plan["id"]) == attached
    assert reopened.list_recent()[0]["id"] == plan["id"]


def test_comparison_store_renames_and_deletes_runs(tmp_path):
    store = ComparisonStore(tmp_path / "state")
    run = {
        "schema": COMPARISON_STORE_VERSION,
        "id": "a" * 32,
        "name": "Original name",
        "created_at": "2026-01-01T00:00:00Z",
        "cases": [],
    }
    store.create(run)

    renamed = store.rename(run["id"], "  Reference set  ")

    assert renamed["name"] == "Reference set"
    assert store.get(run["id"])["name"] == "Reference set"
    assert store.delete(run["id"])["name"] == "Reference set"
    with pytest.raises(ComparisonNotFoundError):
        store.get(run["id"])


def test_comparison_store_preserves_active_runs_during_retention(tmp_path):
    store = ComparisonStore(tmp_path / "state")
    for index in range(MAX_COMPARISON_RUNS + 1):
        store.create(
            {
                "schema": COMPARISON_STORE_VERSION,
                "id": f"{index:032x}",
                "created_at": f"2026-01-01T00:00:{index:03d}Z",
                "cases": (
                    [
                        {
                            "variants": [
                                {"job_id": "active-job"}
                            ]
                        }
                    ]
                    if index == 0
                    else []
                ),
            }
        )

    candidates = store.retention_candidates({"active-job"})

    assert candidates == [f"{1:032x}"]
    store.delete(candidates[0])
    assert store.get(f"{0:032x}")["id"] == f"{0:032x}"
    with pytest.raises(ComparisonNotFoundError):
        store.get(f"{1:032x}")
    assert store.get(f"{MAX_COMPARISON_RUNS:032x}")["id"] == (
        f"{MAX_COMPARISON_RUNS:032x}"
    )


def test_comparison_reviews_are_revisioned_validated_and_deleted(tmp_path):
    cfg = _config(tmp_path)
    plan, _requests = plan_comparison(
        {
            "kind": "suite",
            "target_model": "krea2/target.safetensors",
            "template_id": "template.visual-content@1",
        },
        cfg,
    )
    store = ComparisonStore(tmp_path / "state")
    store.create(plan)
    case = plan["cases"][0]
    second_case = plan["cases"][1]
    third_case = plan["cases"][2]
    review = store.save_review(
        plan["id"],
        {
            "expected_revision": 0,
            "blind": True,
            "cases": {
                case["id"]: {
                    "decision": "a",
                    "defects": {
                        "configuration-b": ["anatomy", "texture"],
                    },
                    "notes": "Candidate has a visible hand defect.",
                },
                second_case["id"]: {
                    "decision": "b",
                    "defects": {
                        "configuration-a": ["content-loss"],
                    },
                },
                third_case["id"]: {
                    "decision": "same",
                    "defects": {
                        "configuration-b": ["style"],
                    },
                },
            },
            "overall": "hold",
            "notes": "Needs another seed.",
        },
    )

    assert review["revision"] == 1
    assert store.get_review_for_run(store.get(plan["id"])) == review
    reopened = ComparisonStore(tmp_path / "state")
    assert reopened.get_review_for_run(reopened.get(plan["id"])) == review
    with pytest.raises(ComparisonReviewConflictError):
        store.save_review(
            plan["id"],
            {"expected_revision": 0, "cases": {}},
        )
    with pytest.raises(
        InvalidComparisonRequest,
        match="preferred_variant_id must be null for a paired review",
    ):
        store.save_review(
            plan["id"],
            {
                "expected_revision": 1,
                "cases": {
                    case["id"]: {
                        "decision": "a",
                        "preferred_variant_id": "configuration-b",
                    }
                },
            },
        )
    with pytest.raises(InvalidComparisonRequest, match="is invalid"):
        store.save_review(
            plan["id"],
            {
                "expected_revision": 1,
                "cases": {
                    case["id"]: {
                        "defects": {"configuration-b": ["unknown-defect"]}
                    }
                },
            },
        )

    exported = comparison_export_json(plan, review)
    assert exported["outcomes"][case["id"]]["decision"] == "a"
    assert exported["outcomes"][case["id"]]["resolved_variant_id"] in {
        "configuration-a",
        "configuration-b",
    }
    assert exported["review"] == review
    assert exported["review_summary"] == {
        "reviewed_cases": 3,
        "unreviewed_cases": 1,
        "completed_cases": 3,
        "remaining_cases": 1,
        "total_cases": 4,
        "decision_counts": {"a": 1, "b": 1, "same": 1},
        "defect_count": 4,
        "defect_case_count": 3,
        "defect_counts": {
            "anatomy": 1,
            "content-loss": 1,
            "style": 1,
            "texture": 1,
        },
        "hard_failure_count": 2,
        "hard_failure_case_count": 2,
        "hard_failure_defect_tags": [
            "anatomy",
            "artifacts",
            "content-loss",
            "identity",
            "prompt-adherence",
            "trigger-leakage",
        ],
        "overall": "hold",
        "updated_at": review["updated_at"],
        "revision": 1,
    }
    markdown = comparison_export_markdown(plan, review)
    assert "# " + plan["name"] in markdown
    assert "## Review summary" in markdown
    assert "- Completed cases: 3/4" in markdown
    assert "- Decisions: A 1, B 1, Same 1" in markdown
    assert "- Hard failures: 2 across 2 cases" in markdown
    assert "## Stored review" in markdown
    assert "Needs another seed." in markdown
    assert "Candidate has a visible hand defect." in markdown

    store.delete(plan["id"])
    with sqlite3.connect(store.path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM comparison_reviews WHERE run_id = ?",
            (plan["id"],),
        ).fetchone()[0] == 0


def test_review_lookup_accepts_a_retained_run_snapshot_after_deletion(tmp_path):
    cfg = _config(tmp_path)
    plan, _requests = plan_comparison(
        {
            "kind": "suite",
            "target_model": "krea2/target.safetensors",
            "template_id": "template.visual-content@1",
        },
        cfg,
    )
    store = ComparisonStore(tmp_path / "state")
    store.create(plan)
    snapshot = store.get(plan["id"])

    store.delete(plan["id"])

    review = store.get_review_for_run(snapshot)
    assert review["run_id"] == plan["id"]
    assert review["revision"] == 0
    assert review["cases"] == {}


def test_comparison_enum_fields_reject_non_string_values(tmp_path):
    cfg = _config(tmp_path)
    with pytest.raises(
        InvalidComparisonRequest,
        match="sweep_mode must be strength or trigger-isolation",
    ):
        plan_comparison(
            {
                "kind": "sweep",
                "sweep_mode": [],
                "sweep_lora": "missing.safetensors",
                "prompt": "A neutral studio object.",
            },
            cfg,
        )

    plan, _requests = plan_comparison(
        {
            "kind": "suite",
            "target_model": "krea2/target.safetensors",
            "template_id": "template.visual-content@1",
        },
        cfg,
    )
    store = ComparisonStore(tmp_path / "state")
    store.create(plan)
    case_id = plan["cases"][0]["id"]
    for review, message in (
        ({"expected_revision": 0, "overall": []}, "overall must be"),
        (
            {
                "expected_revision": 0,
                "cases": {case_id: {"decision": []}},
            },
            f"cases.{case_id}.decision must be",
        ),
    ):
        with pytest.raises(InvalidComparisonRequest, match=message):
            store.save_review(plan["id"], review)


def test_unpaired_review_rejects_decisions_and_accepts_preferred_variant(
    tmp_path,
):
    cfg = _config(tmp_path)
    target = _control_lora(cfg, item_id="review-sweep")
    plan, _requests = plan_comparison(
        {
            "kind": "sweep",
            "sweep_lora": target,
            "prompt": "A neutral studio object.",
            "strength_start": 0,
            "strength_end": 1,
            "strength_step": 1,
        },
        cfg,
    )
    case = plan["cases"][0]
    assert "review_pair" not in case
    store = ComparisonStore(tmp_path / "state")
    store.create(plan)

    with pytest.raises(
        InvalidComparisonRequest,
        match="preferred_variant_id must be a string or null",
    ):
        store.save_review(
            plan["id"],
            {
                "expected_revision": 0,
                "cases": {
                    case["id"]: {
                        "preferred_variant_id": [],
                    }
                },
            },
        )

    with pytest.raises(
        InvalidComparisonRequest,
        match="decision must be null without a review pair",
    ):
        store.save_review(
            plan["id"],
            {
                "expected_revision": 0,
                "cases": {
                    case["id"]: {
                        "decision": "a",
                        "preferred_variant_id": case["variants"][0]["id"],
                    }
                },
            },
        )

    review = store.save_review(
        plan["id"],
        {
            "expected_revision": 0,
            "cases": {
                case["id"]: {
                    "preferred_variant_id": case["variants"][1]["id"],
                }
            },
        },
    )
    assert review["cases"][case["id"]]["decision"] is None
    assert review["cases"][case["id"]]["preferred_variant_id"] == (
        case["variants"][1]["id"]
    )


def test_suite_configurations_on_other_backends_render_their_own_presets(tmp_path, monkeypatch):
    from imago import bundles
    from imago.backends.registry import descriptor_for

    cfg = _config(tmp_path)
    installed = comparisons.available_generation_models(cfg.model_root)
    monkeypatch.setattr(
        comparisons, "available_generation_models",
        lambda root: [*installed, "moss_image_sft", "ideogram46/ideogram_4.6_bf16.safetensors"],
    )
    backend_for_model = bundles.backend_for_model
    monkeypatch.setattr(
        bundles, "backend_for_model",
        lambda root, model: {"moss_image_sft": "moss_image", "ideogram46/ideogram_4.6_bf16.safetensors": "ideogram46"}.get(model)
        or backend_for_model(root, model),
    )

    plan, requests = plan_comparison(
        {
            "kind": "suite",
            "configurations": [
                {"model": "krea2/base.safetensors"},
                {"model": "moss_image_sft"},
                {"model": "ideogram46/ideogram_4.6_bf16.safetensors"},
            ],
            "template_id": "template.visual-content@1",
            "protocol": "quick",
            "sampler": "euler",
            "scheduler": "beta",
        },
        cfg,
    )

    krea, moss, ideogram = requests[:3]
    # The comparison's sampling where a backend takes it, with the model's own CFG.
    assert {key: krea["params"][key] for key in ("sampler", "scheduler", "cfg")} == {
        "sampler": "euler", "scheduler": "beta", "cfg": descriptor_for("krea2").sampling_preset()["cfg"],
    }
    moss_preset = descriptor_for("moss_image").sampling_preset()
    # Unfixed steps follow each model's own preset.
    assert (moss["params"]["sampler"], moss["params"]["scheduler"], moss["params"]["cfg"], moss["params"]["steps"]) == (
        "euler", "beta", moss_preset["cfg"], moss_preset["steps"],
    )
    assert krea["params"]["steps"] == descriptor_for("krea2").sampling_preset()["steps"]
    # Ideogram takes neither, so it renders its whole published preset.
    ideogram_preset = descriptor_for("ideogram46").sampling_preset()
    assert {key: ideogram["params"][key] for key in ideogram_preset} == ideogram_preset

    _plan, fixed = plan_comparison(
        {
            "kind": "suite",
            "configurations": [{"model": "krea2/base.safetensors"}, {"model": "moss_image_sft"}],
            "template_id": "template.visual-content@1",
            "protocol": "quick",
            "sampler": "euler",
            "scheduler": "beta",
            "steps": 14,
        },
        cfg,
    )
    # Requested steps apply to every model that takes the sampling.
    assert [request["params"]["steps"] for request in fixed[:2]] == [14, 14]


def test_comparison_sampling_takes_a_model_specific_scheduler(tmp_path, monkeypatch):
    from imago import bundles
    from imago.backends.registry import descriptor_for

    cfg = _config(tmp_path)
    installed = comparisons.available_generation_models(cfg.model_root)
    ideogram_model = "ideogram46/ideogram_4.6_bf16.safetensors"
    monkeypatch.setattr(comparisons, "available_generation_models", lambda root: [*installed, ideogram_model])
    backend_for_model = bundles.backend_for_model
    monkeypatch.setattr(
        bundles, "backend_for_model",
        lambda root, model: "ideogram46" if model == ideogram_model else backend_for_model(root, model),
    )
    ideogram = descriptor_for("ideogram46")
    sampler = next(name for name in ideogram.samplers if name != ideogram.sampling_preset()["sampler"])

    _plan, requests = plan_comparison(
        {
            "kind": "suite",
            "configurations": [{"model": "krea2/base.safetensors"}, {"model": ideogram_model}],
            "template_id": "template.visual-content@1",
            "protocol": "quick",
            "sampler": sampler,
            "scheduler": "logit_normal",
        },
        cfg,
    )

    krea, ideogram_request = requests[:2]
    # Only the model that takes the scheduler renders with the override.
    assert (ideogram_request["params"]["sampler"], ideogram_request["params"]["scheduler"]) == (sampler, "logit_normal")
    krea_preset = descriptor_for("krea2").sampling_preset()
    assert (krea["params"]["sampler"], krea["params"]["scheduler"]) == (krea_preset["sampler"], krea_preset["scheduler"])

    with pytest.raises(InvalidComparisonRequest, match="unsupported scheduler"):
        plan_comparison(
            {
                "kind": "suite",
                "target_model": "krea2/target.safetensors",
                "template_id": "template.visual-content@1",
                "sampler": "euler",
                "scheduler": "no-such-scheduler",
            },
            cfg,
        )


def test_evaluation_sampling_contract_takes_a_model_specific_scheduler(tmp_path):
    cfg = _config(tmp_path)
    _control_lora(cfg)
    sidecar = Path(cfg.model_root) / "loras" / "krea2" / "controls" / (
        ".imago-evaluation.json"
    )
    payload = json.loads(sidecar.read_text())
    payload["defaults"]["sampling"] = {"sampler": "euler", "scheduler": "moss"}
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    assert comparison_options(cfg)["loras"][0]["evaluation"]["status"] != "invalid"

    payload["defaults"]["sampling"] = {"sampler": "euler", "scheduler": "no-such-scheduler"}
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    evaluation = comparison_options(cfg)["loras"][0]["evaluation"]
    assert evaluation["status"] == "invalid"
    assert "sampling.scheduler" in evaluation["error"]


def test_robustness_requires_the_base_models_declared_pairs(tmp_path, monkeypatch):
    from imago import bundles

    monkeypatch.setattr(bundles, "backend_for_model", lambda *_args: "z_image")
    with pytest.raises(InvalidComparisonRequest, match="declares no sampling robustness pairs"):
        comparisons._robustness_pairs(str(tmp_path), "z_image/z-image-turbo__bf16.safetensors")


def test_canonical_sampling_renders_each_model_at_its_own_preset(tmp_path):
    from imago.backends.registry import descriptor_for

    cfg = _config(tmp_path)
    plan, requests = plan_comparison(
        {
            "kind": "suite",
            "target_model": "krea2/target.safetensors",
            "template_id": "template.visual-content@1",
            "protocol": "quick",
        },
        cfg,
    )
    preset = descriptor_for("krea2").sampling_preset()
    assert {(case["sampler"], case["scheduler"]) for case in plan["cases"]} == {
        (preset["sampler"], preset["scheduler"]),
    }
    assert plan["steps"] == preset["steps"]
    assert all(
        (request["params"]["sampler"], request["params"]["scheduler"], request["params"]["steps"])
        == (preset["sampler"], preset["scheduler"], preset["steps"])
        for request in requests
    )


def test_comparison_sampling_keeps_fixed_steps_for_a_model_that_declines_the_override():
    from imago.backends.registry import descriptor_for
    from imago.comparisons import _model_sampling

    krea = descriptor_for("krea2")
    assert not krea.accepts_sampling("euler", "logit_normal")
    sampling = _model_sampling(krea, "euler", "logit_normal", 12)
    assert sampling["steps"] == 12
    assert (sampling["sampler"], sampling["scheduler"]) == (krea.default_sampler, krea.default_scheduler)


def test_plan_seeds_never_repeat_past_the_stable_seed_list():
    from imago.evaluation_catalog import STABLE_SEEDS
    from imago.evaluations import stable_seed

    seeds = [stable_seed(index) for index in range(4 * len(STABLE_SEEDS))]
    assert seeds[: len(STABLE_SEEDS)] == list(STABLE_SEEDS)
    assert len(set(seeds)) == len(seeds)
    assert all(0 <= seed < 1 << 64 for seed in seeds)


def test_a_chinese_custom_prompt_takes_chinese_concepts():
    from imago.comparisons import _custom_prompt_json

    assert _custom_prompt_json("一位女士在雨中撑伞")["language"] == "zh"
    assert _custom_prompt_json("a woman under an umbrella")["language"] == "en"
