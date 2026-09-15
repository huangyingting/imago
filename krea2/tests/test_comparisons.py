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
    CHINESE_WOMAN_POSE_BENCHMARK_SCENARIOS,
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


def test_model_plan_pairs_every_generation_variable(tmp_path):
    cfg = _config(tmp_path)

    plan, requests = plan_comparison(
        {
            "kind": "model",
            "target_model": "target.safetensors",
            "protocol": "quick",
            "sampling_profile": "robustness",
        },
        cfg,
    )

    assert plan["category"] == "model"
    assert plan["catalog_version"] == EVALUATION_CATALOG_VERSION
    assert plan["profile"]["id"] == "model.general@1"
    assert len(plan["fingerprint"]) == 64
    assert len(plan["cases"]) == 4
    assert len(requests) == 8
    for case, baseline, target in zip(
        plan["cases"],
        requests[::2],
        requests[1::2],
        strict=True,
    ):
        assert baseline["prompt"] == target["prompt"]
        assert baseline["params"]["seed"] == target["params"]["seed"]
        assert baseline["params"]["seed"] == case["seed"]
        assert case["seed"] <= (1 << 53) - 1
        assert {
            key: value
            for key, value in baseline["params"].items()
            if key != "model"
        } == {
            key: value
            for key, value in target["params"].items()
            if key != "model"
        }
        assert baseline["params"]["loras"] == target["params"]["loras"] == []
        assert baseline["enhancement"] == target["enhancement"] == {
            "preset": "base-only",
            "revision": 1,
        }
        assert baseline["output"]["format"] == target["output"]["format"] == "webp"
        assert baseline["output"]["subdir"].startswith(
            f"comparisons/{plan['id']}/"
        )


def test_chinese_woman_pose_benchmark_is_fixed_base_only_suite(tmp_path):
    cfg = _config(tmp_path)

    plan, requests = plan_comparison(
        {
            "kind": "benchmark",
            "include_sensitive": True,
        },
        cfg,
    )

    assert plan["name"] == "Chinese woman · 32 poses"
    assert plan["kind"] == "benchmark"
    assert plan["category"] == "benchmark"
    assert plan["profile"]["id"] == "benchmark.chinese-woman-poses@1"
    assert plan["protocol"] == "deep"
    assert plan["target_model"] is None
    assert plan["target_loras"] == []
    assert plan["include_sensitive"] is True
    assert plan["render_count"] == 32
    assert len(plan["cases"]) == len(requests) == 32
    assert {
        case["prompt"]["id"] for case in plan["cases"]
    } == set(CHINESE_WOMAN_POSE_BENCHMARK_SCENARIOS)
    assert len({case["seed"] for case in plan["cases"]}) == 32
    assert len({
        case["prompt"]["prompt"] for case in plan["cases"]
    }) == 32

    trigger_tokens = {
        "ntrsex",
        "krea2cum",
        "krea2facecum",
        "krea2mlegs",
        "krea2fing",
        "krea2spread",
        "krea2grab",
        "krea2nelson",
        "krea2dicklick",
        "krea2lickpussy",
        "krea2gang",
        "standing on one leg",
        "krea2deep",
        "krea2mp",
        "krea2ball",
        "krea2dic",
        "krea2man",
        "krea2fotjob",
        "kreareversecowgirl",
        "krea2anal",
        "zitstanding",
        "stand_and_carry",
        "zitmast",
        "kreadildoinpussy",
        "kreatitsjob",
        "kreamissionary",
        "zitsp",
        "spooning_position",
        "kreablowjob",
        "kreadoggy",
        "kreacowgirl",
    }
    for case, request in zip(plan["cases"], requests, strict=True):
        prompt = case["prompt"]["prompt"]
        assert "35-year-old adult Chinese woman" in prompt
        assert case["prompt"]["sensitive"] is True
        assert not any(token in prompt.casefold() for token in trigger_tokens)
        assert len(case["variants"]) == 1
        assert case["variants"][0]["loras"] == []
        assert request["prompt"] == prompt
        assert request["params"]["model"] == "base.safetensors"
        assert request["params"]["loras"] == []
        assert request["params"]["seed"] == case["seed"]
        assert request["enhancement"] == {
            "preset": "base-only",
            "revision": 1,
        }


@pytest.mark.parametrize(
    ("payload", "message"),
    (
        ({"kind": "benchmark"}, "include_sensitive=true"),
        (
            {
                "kind": "benchmark",
                "include_sensitive": True,
                "target_model": "target.safetensors",
            },
            "target_model is not valid",
        ),
        (
            {
                "kind": "benchmark",
                "include_sensitive": True,
                "target_loras": [],
            },
            "target_loras is not valid",
        ),
        (
            {
                "kind": "benchmark",
                "include_sensitive": True,
                "scenario_ids": ["pose-benchmark-01-observed-roleplay-en"],
            },
            "fixed scenario catalog",
        ),
        (
            {
                "kind": "benchmark",
                "include_sensitive": True,
                "sampling_profile": "robustness",
            },
            "requires canonical sampling",
        ),
        (
            {
                "kind": "benchmark",
                "include_sensitive": True,
                "sampler": "euler",
            },
            "uses fixed sampling settings",
        ),
        (
            {
                "kind": "benchmark",
                "include_sensitive": True,
                "scheduler": "beta",
            },
            "uses fixed sampling settings",
        ),
        (
            {
                "kind": "benchmark",
                "include_sensitive": True,
                "steps": 12,
            },
            "uses fixed sampling settings",
        ),
    ),
)
def test_pose_benchmark_rejects_unsafe_or_mutated_requests(
    tmp_path,
    payload,
    message,
):
    with pytest.raises(InvalidComparisonRequest, match=message):
        plan_comparison(payload, _config(tmp_path))


def test_model_and_lora_targets_must_be_evaluated_separately(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(cfg)

    with pytest.raises(
        InvalidComparisonRequest,
        match="target_model is only valid for model comparisons",
    ):
        plan_comparison(
            {
                "kind": "lora",
                "target_model": "target.safetensors",
                "target_loras": [{"id": target, "strength": 1}],
                "protocol": "quick",
            },
            cfg,
        )
    with pytest.raises(
        InvalidComparisonRequest,
        match="target_loras is only valid for LoRA comparisons",
    ):
        plan_comparison(
            {
                "kind": "model",
                "target_model": "target.safetensors",
                "target_loras": [{"id": target, "strength": 1}],
                "protocol": "quick",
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
                "kind": "model",
                "target_model": "target.safetensors",
                "sampling_profile": "robustness",
                "sampler": "heunpp2",
                "scheduler": "sgm_uniform",
            },
            cfg,
        )


def test_control_plan_uses_published_low_and_high_strengths(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(cfg)

    options = comparison_options(cfg)
    assert options["loras"][0]["category"] == "image-control"
    assert options["loras"][0]["strength_step"] == 0.1
    plan, requests = plan_comparison(
        {
            "kind": "lora",
            "target_loras": [{"id": target}],
            "protocol": "quick",
        },
        cfg,
    )

    assert plan["category"] == "image-control"
    assert plan["profile"]["id"] == "image.material-texture@1"
    assert len(plan["cases"]) == 4
    assert len(requests) == 12
    for baseline, low, high in zip(
        requests[::3],
        requests[1::3],
        requests[2::3],
        strict=True,
    ):
        assert baseline["params"]["loras"] == []
        assert low["params"]["loras"][0]["strength"] == -2
        assert high["params"]["loras"][0]["strength"] == 3
        for key in ("prompt", "enhancement"):
            assert baseline[key] == low[key] == high[key]
        for key in ("seed", "width", "height", "steps", "sampler", "scheduler"):
            assert (
                baseline["params"][key]
                == low["params"][key]
                == high["params"][key]
            )


@pytest.mark.parametrize(
    ("protocol", "expected"),
    (
        ("quick", [0.8, 1.2]),
        ("standard", [0.8, 1.2, 1.5]),
        ("deep", [0.8, 1.0, 1.2, 1.5]),
    ),
)
def test_strength_ladder_prioritizes_recommendations_and_covers_extreme(
    tmp_path,
    protocol,
    expected,
):
    cfg = _config(tmp_path)
    target = _control_lora(
        cfg,
        item_id=f"positive-{protocol}",
        min_strength=0,
        max_strength=1.5,
        recommended_min_strength=0.8,
        recommended_max_strength=1.2,
    )

    plan, _requests = plan_comparison(
        {
            "kind": "lora",
            "target_loras": [{"id": target}],
            "protocol": protocol,
        },
        cfg,
    )

    assert plan["target_loras"][0]["strengths"] == expected


def test_deep_strength_ladder_covers_both_published_extremes(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(cfg)

    plan, _requests = plan_comparison(
        {
            "kind": "lora",
            "target_loras": [{"id": target}],
            "protocol": "deep",
        },
        cfg,
    )

    assert plan["target_loras"][0]["strengths"] == [-3, -2, 3, 4]


def test_strength_ladder_preserves_non_aligned_published_bounds(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(
        cfg,
        item_id="non-aligned",
        min_strength=0.05,
        max_strength=1.25,
        recommended_min_strength=0.83,
        recommended_max_strength=1.17,
        strength_step=0.1,
    )

    plan, _requests = plan_comparison(
        {
            "kind": "lora",
            "target_loras": [{"id": target}],
            "protocol": "quick",
        },
        cfg,
    )

    assert plan["target_loras"][0]["strengths"] == [0.83, 1.17]


def test_strength_ladder_replaces_zero_and_rounds_to_published_step(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(
        cfg,
        item_id="rounded-bidirectional",
        default_strength=0,
        min_strength=-1,
        max_strength=1,
        recommended_min_strength=-1,
        recommended_max_strength=1,
        strength_step=0.1,
        strength_protocol="bidirectional-endpoints",
    )

    plan, _requests = plan_comparison(
        {
            "kind": "lora",
            "target_loras": [{"id": target}],
            "protocol": "deep",
        },
        cfg,
    )

    assert plan["target_loras"][0]["strengths"] == [-1, -0.3, 0.3, 1]
    assert 0 not in plan["target_loras"][0]["strengths"]


def test_single_point_recommendation_fills_from_full_range(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(
        cfg,
        item_id="single-recommendation",
        default_strength=0.8,
        min_strength=0,
        max_strength=1.5,
        recommended_min_strength=0.8,
        recommended_max_strength=0.8,
    )

    plan, _requests = plan_comparison(
        {
            "kind": "lora",
            "target_loras": [{"id": target}],
            "protocol": "deep",
        },
        cfg,
    )

    assert plan["target_loras"][0]["strengths"] == [0.5, 0.8, 1.0, 1.5]


@pytest.mark.parametrize(
    ("recommended_min", "recommended_max", "expected"),
    (
        (0, 1.5, 1.5),
        (-1, 2, 2),
        (-1, 0, -1),
    ),
)
def test_off_default_plan_activates_zero_default_lora(
    tmp_path,
    recommended_min,
    recommended_max,
    expected,
):
    cfg = _config(tmp_path)
    target = _control_lora(
        cfg,
        item_id="zero-default",
        default_strength=0,
        recommended_min_strength=recommended_min,
        recommended_max_strength=recommended_max,
        strength_protocol="off-default",
    )

    plan, requests = plan_comparison(
        {
            "kind": "lora",
            "target_loras": [{"id": target}],
            "protocol": "quick",
        },
        cfg,
    )

    assert plan["target_loras"][0]["strengths"] == [expected]
    assert all(
        request["params"]["loras"][0]["strength"] == expected
        for request in requests[1::2]
    )


def test_off_default_quick_plan_preserves_tiny_non_zero_default(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(
        cfg,
        item_id="tiny-negative-default",
        default_strength=-0.05,
        min_strength=-1,
        max_strength=1,
        recommended_min_strength=-0.06,
        recommended_max_strength=0,
        strength_step=0.25,
        strength_protocol="off-default",
    )

    plan, requests = plan_comparison(
        {
            "kind": "lora",
            "target_loras": [{"id": target}],
            "protocol": "quick",
        },
        cfg,
    )

    assert plan["target_loras"][0]["strengths"] == [-0.05]
    assert all(
        request["params"]["loras"][0]["strength"] == -0.05
        for request in requests[1::2]
    )


def test_off_default_plan_rejects_explicit_zero_strength(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(
        cfg,
        item_id="zero-default",
        default_strength=0,
        recommended_min_strength=0,
        recommended_max_strength=1.5,
        strength_protocol="off-default",
    )

    with pytest.raises(
        InvalidComparisonRequest,
        match="at least one non-zero LoRA strength is required",
    ):
        plan_comparison(
            {
                "kind": "lora",
                "target_loras": [{"id": target, "strength": 0}],
            },
            cfg,
        )


def test_custom_strengths_reject_non_finite_numbers(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(cfg)

    with pytest.raises(InvalidComparisonRequest, match="must be finite"):
        plan_comparison(
            {
                "kind": "lora",
                "target_loras": [
                    {"id": target, "strength": float("nan")}
                ],
            },
            cfg,
        )


def test_sensitive_targets_and_prompts_require_explicit_opt_in(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(
        cfg,
        item_id="adult-detail",
        category="Adult anatomy",
        sensitive=True,
    )

    with pytest.raises(InvalidComparisonRequest, match="include_sensitive"):
        plan_comparison(
            {"kind": "lora", "target_loras": [{"id": target}]},
            cfg,
        )

    plan, _requests = plan_comparison(
        {
            "kind": "lora",
            "target_loras": [{"id": target}],
            "include_sensitive": True,
        },
        cfg,
    )
    assert plan["include_sensitive"] is True
    assert any(case["prompt"]["sensitive"] for case in plan["cases"])


def test_sensitive_scenarios_are_added_and_explicit_requests_are_rejected(
    tmp_path,
):
    cfg = _config(tmp_path)
    ordinary, _requests = plan_comparison(
        {
            "kind": "model",
            "target_model": "target.safetensors",
            "protocol": "quick",
        },
        cfg,
    )
    opted_in, _requests = plan_comparison(
        {
            "kind": "model",
            "target_model": "target.safetensors",
            "protocol": "deep",
            "include_sensitive": True,
        },
        cfg,
    )

    assert not any(case["prompt"]["sensitive"] for case in ordinary["cases"])
    assert len(opted_in["cases"]) == PROFILES["model.general@1"].budgets["deep"]
    assert any(case["prompt"]["sensitive"] for case in opted_in["cases"])
    with pytest.raises(
        InvalidComparisonRequest,
        match="requires include_sensitive=true",
    ):
        plan_comparison(
            {
                "kind": "model",
                "target_model": "target.safetensors",
                "scenario_ids": [
                    "studio-headshot-en",
                    "adult-art-nude-side-zh",
                ],
            },
            cfg,
        )


def test_required_lora_trigger_keeps_effective_prompts_paired(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(
        cfg,
        trigger_words=["brightness-control"],
        trigger_policy="required_one",
    )

    plan, requests = plan_comparison(
        {"kind": "lora", "target_loras": [{"id": target}]},
        cfg,
    )
    baseline, target_request = requests[:2]
    target_lora = target_request["params"]["loras"][0]
    target_effective = assemble_effective_prompt(
        target_request["prompt"],
        (
            LoraTriggerBucket(
                target_lora["name"],
                tuple(target_lora["triggers"]),
            ),
        ),
    )

    assert baseline["prompt"] == target_effective
    assert plan["cases"][0]["prompt"]["prompt"] == target_effective


def test_ordered_lora_stack_builds_paired_cumulative_variants(tmp_path):
    cfg = _config(tmp_path)
    first = _control_lora(
        cfg,
        item_id="brightness",
        trigger_words=["brightness-control"],
        trigger_policy="required_one",
    )
    second = _control_lora(
        cfg,
        item_id="detail",
        trigger_words=["detail-control"],
        trigger_policy="required_one",
    )

    plan, requests = plan_comparison(
        {
            "kind": "lora",
            "target_loras": [
                {"id": first, "strength": 0.7},
                {"id": second, "strength": 1.2},
            ],
            "protocol": "quick",
        },
        cfg,
    )

    assert plan["category"] == "stack"
    assert plan["profile"]["id"] == "stack.composite@1"
    assert plan["effect_mode"] == "stack-interaction"
    assert [item["id"] for item in plan["target_loras"]] == [first, second]
    assert [item["strengths"] for item in plan["target_loras"]] == [
        [0.7],
        [1.2],
    ]
    assert [variant["active_lora_count"] for variant in plan["cases"][0]["variants"]] == [
        0,
        1,
        2,
    ]
    baseline, first_step, full_stack = requests[:3]
    assert first_step["params"]["loras"] == [
        {
            "name": first,
            "strength": 0.7,
            "triggers": ["brightness-control"],
        }
    ]
    assert [item["name"] for item in full_stack["params"]["loras"]] == [
        first,
        second,
    ]
    for request in (first_step, full_stack):
        buckets = tuple(
            LoraTriggerBucket(item["name"], tuple(item["triggers"]))
            for item in request["params"]["loras"]
        )
        assert baseline["prompt"] == assemble_effective_prompt(
            request["prompt"],
            buckets,
        )


def test_ordered_lora_stack_deduplicates_shared_triggers(tmp_path):
    cfg = _config(tmp_path)
    first = _control_lora(
        cfg,
        item_id="brightness",
        trigger_words=["shared-control"],
        trigger_policy="required_one",
    )
    second = _control_lora(
        cfg,
        item_id="detail",
        trigger_words=["shared-control"],
        trigger_policy="required_one",
    )

    _plan, requests = plan_comparison(
        {
            "kind": "lora",
            "target_loras": [
                {"id": first, "strength": 0.7},
                {"id": second, "strength": 1.2},
            ],
            "protocol": "quick",
        },
        cfg,
    )

    baseline, first_step, full_stack = requests[:3]
    assert baseline["prompt"].count("shared-control") == 1
    for request in (first_step, full_stack):
        buckets = tuple(
            LoraTriggerBucket(item["name"], tuple(item["triggers"]))
            for item in request["params"]["loras"]
        )
        assert assemble_effective_prompt(
            request["prompt"],
            buckets,
        ) == baseline["prompt"]


def test_lora_stack_rejects_duplicates_and_fingerprints_order(tmp_path):
    cfg = _config(tmp_path)
    first = _control_lora(cfg, item_id="brightness")
    second = _control_lora(cfg, item_id="detail")

    with pytest.raises(InvalidComparisonRequest, match="duplicate LoRA"):
        plan_comparison(
            {
                "kind": "lora",
                "target_loras": [
                    {"id": first, "strength": 1},
                    {"id": first, "strength": 1},
                ],
            },
            cfg,
        )

    forward = preview_comparison(
        {
            "kind": "lora",
            "target_loras": [
                {"id": first, "strength": 1},
                {"id": second, "strength": 1},
            ],
        },
        cfg,
    )
    reverse = preview_comparison(
        {
            "kind": "lora",
            "target_loras": [
                {"id": second, "strength": 1},
                {"id": first, "strength": 1},
            ],
        },
        cfg,
    )

    assert forward["fingerprint"] != reverse["fingerprint"]


def test_each_separately_triggers_expand_nested_controlled_cases(tmp_path):
    cfg = _config(tmp_path)
    triggers = ["first concept", "second concept", "third concept", "fourth concept"]
    target = _control_lora(
        cfg,
        trigger_words=triggers,
        trigger_policy="required_one",
    )
    sidecar = (
        Path(cfg.model_root)
        / "loras"
        / "controls"
        / ".krea2-evaluation.json"
    )
    payload = json.loads(sidecar.read_text())
    payload["defaults"]["trigger_strategy"] = "each-separately"
    sidecar.write_text(json.dumps(payload), encoding="utf-8")

    quick, quick_requests = plan_comparison(
        {
            "kind": "lora",
            "target_loras": [{"id": target}],
            "protocol": "quick",
        },
        cfg,
    )
    standard, _standard_requests = plan_comparison(
        {
            "kind": "lora",
            "target_loras": [{"id": target}],
            "protocol": "standard",
        },
        cfg,
    )
    deep, deep_requests = plan_comparison(
        {
            "kind": "lora",
            "target_loras": [{"id": target}],
            "protocol": "deep",
        },
        cfg,
    )

    assert quick["target_loras"][0]["evaluation"]["trigger_strategy"] == (
        "each-separately"
    )
    assert len(quick["coverage"]["triggers"]) == 1
    assert len(standard["coverage"]["triggers"]) == 3
    assert deep["coverage"]["triggers"] == triggers
    assert [case["id"].split("-", 1)[1] for case in standard["cases"][:4]] == [
        case["id"].split("-", 1)[1] for case in quick["cases"]
    ]
    assert [
        case["id"].split("-", 1)[1]
        for case in deep["cases"][: len(standard["cases"])]
    ] == [
        case["id"].split("-", 1)[1]
        for case in standard["cases"]
    ]
    variants_per_case = len(deep["cases"][0]["variants"])
    for case, baseline, target_request in zip(
        deep["cases"],
        deep_requests[::variants_per_case],
        deep_requests[1::variants_per_case],
        strict=True,
    ):
        assert case["trigger"] in triggers
        target_lora = target_request["params"]["loras"][0]
        assert target_lora["triggers"] == [case["trigger"]]
        assert baseline["prompt"] == assemble_effective_prompt(
            target_request["prompt"],
            (
                LoraTriggerBucket(
                    target_lora["name"],
                    tuple(target_lora["triggers"]),
                ),
            ),
        )
    assert len(quick_requests) == len(quick["cases"]) * 3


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
        "kind": "model",
        "target_model": "target.safetensors",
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
        "kind": "lora",
        "target_loras": [{"id": target}],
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
            {"kind": "lora", "target_loras": [{"id": target}]},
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
            {"kind": "lora", "target_loras": [{"id": target}]},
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
        {"kind": "model", "target_model": "target.safetensors"},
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
