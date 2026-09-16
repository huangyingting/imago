from __future__ import annotations

import json
from pathlib import Path

import pytest

from krea2pipe.comparisons import (
    MAX_COMPARISON_RUNS,
    ComparisonNotFoundError,
    ComparisonStore,
    InvalidComparisonRequest,
    attach_job_ids,
    comparison_options,
    plan_comparison,
    preview_comparison,
)
from krea2pipe.evaluations import (
    ADULT_SCENARIOS,
    EVALUATION_CATALOG_VERSION,
    PROFILES,
    SCENARIOS,
    InvalidEvaluationPlan,
    compile_scenario,
    load_evaluation_contracts,
    scenario_json,
    select_scenarios,
)
from krea2pipe.workflow import (
    LoraTriggerBucket,
    WorkflowConfig,
    assemble_effective_prompt,
)


def _config(tmp_path):
    model_root = tmp_path / "models"
    models = model_root / "diffusion_models"
    models.mkdir(parents=True)
    for name in ("base.safetensors", "target.safetensors"):
        (models / name).touch()
    return WorkflowConfig(
        model_root=str(model_root),
        dit_model_name="base.safetensors",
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
    collection = Path(cfg.model_root) / "loras" / "controls"
    collection.mkdir(parents=True, exist_ok=True)
    filename = f"{item_id}__v1.0.0.safetensors"
    (collection / filename).touch()
    collection_sidecar = collection / ".krea2-collection.json"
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
    evaluation_sidecar = collection / ".krea2-evaluation.json"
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
        metadata_sidecar = collection / ".krea2-metadata.json"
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
    return f"controls/{filename}"


def test_prompt_catalog_covers_requested_evaluation_dimensions():
    prompts = list(SCENARIOS.values())

    assert {prompt.locale for prompt in prompts} == {"en", "zh"}
    assert {prompt.attributes["people"] for prompt in prompts} == {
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
        / "worker-provisioning"
        / "lora-catalog"
    )
    for sidecar in catalog.glob("*/.krea2-evaluation.json"):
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
        / "worker-provisioning"
        / "lora-catalog"
        / "human-controls"
        / ".krea2-evaluation.json"
    )
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    contracts = {
        contract["id"]: contract
        for contract in payload["items"]
    }
    expected_profiles = {
        "anal-helper": "human.anal-anatomy@1",
        "gaping-anus": "human.anal-anatomy@1",
        "areola-size": "human.breast-anatomy@1",
        "chest-volume": "human.breast-anatomy@1",
        "protruding-nipples": "human.breast-anatomy@1",
        "real-fake-breast": "human.breast-anatomy@1",
        "genital-color": "human.genital-color@1",
        "labia-minora": "human.female-genital@1",
        "mons-pubis": "human.female-genital@1",
        "pubic-hair": "human.female-genital@1",
        "hip-volume": "human.female-body-proportion@1",
        "thigh-gap": "human.female-body-proportion@1",
        "flaccid-erection": "human.male-arousal-state@1",
        "penis-girth": "human.male-genital@1",
        "penis-length": "human.male-genital@1",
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

    assert [template["id"] for template in options["templates"]] == [
        "template.visual-content@1",
        "template.people-consistency@1",
        "template.adult-capability@1",
        "template.chinese-woman-poses@1",
    ]
    visual_template = options["templates"][0]
    assert visual_template["native_label"] == "画面效果与内容保持"
    assert visual_template["scenario_count"] == 16
    assert visual_template["budgets"] == {
        "quick": 4,
        "standard": 10,
        "deep": 16,
    }
    people_template = options["templates"][1]
    assert people_template["native_label"] == "人物与角色稳定性"
    assert people_template["scenario_count"] == 12
    pose_template = options["templates"][3]
    assert pose_template["scenario_count"] == 32
    assert pose_template["budgets"] == {
        "quick": 8,
        "standard": 16,
        "deep": 32,
    }
    assert pose_template["requires_sensitive"] is True
    assert options["limits"] == {
        "max_lora_stack": 4,
        "max_renders": 64,
        "max_pixels": 128 * 1024 * 1024,
        "max_sweep_strengths": 12,
        "max_sweep_batches": 4,
    }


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
        "clockwork-workshop-en",
        "surreal-glass-whale-city-en",
    ]
    visual_deep, _coverage = select_scenarios(
        visual,
        "deep",
        include_sensitive=False,
    )
    assert len(visual_deep) == 16
    assert {
        "distinctive-mature-face-en",
        "strict-hosiery-fashion-en",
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
                "base_model": "base.safetensors",
                "target_model": "target.safetensors",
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
            "base_model": "base.safetensors",
            "base_loras": [{"id": base_lora, "strength": 0.7}],
            "target_model": "target.safetensors",
            "target_loras": [{"id": target_lora, "strength": 1.2}],
            "template_id": "template.visual-content@1",
            "protocol": "quick",
        },
        cfg,
    )

    assert plan["kind"] == "suite"
    assert plan["category"] == "suite"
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
        assert baseline["params"]["model"] == "base.safetensors"
        assert candidate["params"]["model"] == "target.safetensors"
        assert baseline["params"]["seed"] == candidate["params"]["seed"]
        for request in (baseline, candidate):
            buckets = tuple(
                LoraTriggerBucket(item["name"], tuple(item["triggers"]))
                for item in request["params"]["loras"]
            )
            assert assemble_effective_prompt(
                request["prompt"],
                buckets,
            ) == case["prompt"]["prompt"]


def test_pose_template_supports_loras_and_uses_the_full_render_budget(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(cfg, item_id="pose-style")

    plan, requests = plan_comparison(
        {
            "kind": "suite",
            "base_model": "base.safetensors",
            "target_model": "base.safetensors",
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
                "target_model": "target.safetensors",
                "template_id": "template.chinese-woman-poses@1",
                "protocol": "quick",
            },
            cfg,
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
        / "controls"
        / ".krea2-evaluation.json"
    )
    evaluation_payload = json.loads(evaluation_sidecar.read_text())
    evaluation_payload["defaults"]["trigger_strategy"] = "each-separately"
    evaluation_sidecar.write_text(json.dumps(evaluation_payload))

    plan, requests = plan_comparison(
        {
            "kind": "sweep",
            "base_model": "base.safetensors",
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
        match="configurations must differ",
    ):
        plan_comparison(
            {
                "kind": "suite",
                "base_model": "base.safetensors",
                "target_model": "base.safetensors",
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
                "target_model": "target.safetensors",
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
        / "controls"
        / ".krea2-evaluation.json"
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
                "target_model": "base.safetensors",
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
                "target_model": "target.safetensors",
                "template_id": "template.visual-content@1",
                "sampling_profile": "robustness",
                "sampler": "heunpp2",
                "scheduler": "sgm_uniform",
            },
            cfg,
        )


def test_fixed_lora_stacks_reject_duplicates_and_fingerprint_order(tmp_path):
    cfg = _config(tmp_path)
    first = _control_lora(cfg, item_id="brightness")
    second = _control_lora(cfg, item_id="detail")

    with pytest.raises(InvalidComparisonRequest, match="duplicate LoRA"):
        plan_comparison(
            {
                "kind": "suite",
                "target_model": "base.safetensors",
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
            "target_model": "base.safetensors",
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
            "target_model": "base.safetensors",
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
        "target_model": "target.safetensors",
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
        "target_model": "base.safetensors",
        "target_loras": [{"id": target, "strength": 1}],
        "protocol": "quick",
    }
    preview = preview_comparison(request, cfg)
    sidecar = (
        Path(cfg.model_root)
        / "loras"
        / "controls"
        / ".krea2-evaluation.json"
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
    sidecar = Path(cfg.model_root) / "loras" / "controls" / (
        ".krea2-evaluation.json"
    )
    sidecar.write_text('{"schema":99}', encoding="utf-8")

    options = comparison_options(cfg)
    assert options["loras"][0]["id"] == target
    assert options["loras"][0]["evaluation"]["status"] == "invalid"
    with pytest.raises(InvalidComparisonRequest, match="invalid evaluation"):
        plan_comparison(
            {
                "kind": "suite",
                "target_model": "base.safetensors",
                "target_loras": [{"id": target, "strength": 1}],
            },
            cfg,
        )


def test_invalid_nested_sampling_contract_does_not_hide_lora(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(cfg)
    sidecar = Path(cfg.model_root) / "loras" / "controls" / (
        ".krea2-evaluation.json"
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
                "target_model": "base.safetensors",
                "target_loras": [{"id": target, "strength": 1}],
            },
            cfg,
        )


@pytest.mark.parametrize("field", ("sampler", "scheduler", "steps"))
def test_null_nested_sampling_contract_is_invalid(tmp_path, field):
    cfg = _config(tmp_path)
    _control_lora(cfg)
    sidecar = Path(cfg.model_root) / "loras" / "controls" / (
        ".krea2-evaluation.json"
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
            "target_model": "target.safetensors",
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
        "schema": 1,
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
                "schema": 1,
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
