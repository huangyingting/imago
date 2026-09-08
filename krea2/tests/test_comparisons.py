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
    EVALUATION_CATALOG_VERSION,
    PROFILES,
    SCENARIOS,
    compile_scenario,
    load_evaluation_contracts,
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
):
    collection = Path(cfg.model_root) / "loras" / "controls"
    collection.mkdir(parents=True)
    filename = f"{item_id}__v1.0.0.safetensors"
    (collection / filename).touch()
    (collection / ".krea2-collection.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "id": "controls",
                "label": "Controls",
                "kind": "control",
                "selection": "sliders",
                "description": "Purpose-specific controls.",
                "items": [
                    {
                        "id": item_id,
                        "label": item_id.title(),
                        "path": filename,
                        "version": "1.0.0",
                        "description": "A purpose-specific control.",
                        "category": category,
                        "default_strength": 1,
                        "min_strength": -3,
                        "max_strength": 4,
                        "recommended_min_strength": -2,
                        "recommended_max_strength": 3,
                        "step": 0.1,
                        "low_label": "Less",
                        "high_label": "More",
                        "sensitive": sensitive,
                        "compatibility": {},
                        "trigger_words": trigger_words or [],
                        "trigger_policy": trigger_policy,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (collection / ".krea2-evaluation.json").write_text(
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
                    "strength_protocol": "recommended-endpoints",
                },
                "items": [],
            }
        ),
        encoding="utf-8",
    )
    if trigger_words is not None:
        (collection / ".krea2-metadata.json").write_text(
            json.dumps(
                {
                    "schema": 1,
                    "collection": "controls",
                    "items": [
                        {
                            "id": item_id,
                            "trigger_words": trigger_words,
                            "trigger_policy": trigger_policy,
                        }
                    ],
                }
            ),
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
    } == {"headshot", "half-body", "full-body"}
    assert {
        prompt.attributes["era"] for prompt in prompts
    } == {"ancient", "early-modern", "contemporary"}
    assert {
        prompt.attributes["wardrobe"] for prompt in prompts
    } == {"clothed", "nude"}
    assert all(
        "adult" in compile_scenario(prompt) or "成年" in compile_scenario(prompt)
        for prompt in prompts
        if prompt.sensitive
    )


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
    plan, requests = plan_comparison(
        {
            "kind": "lora",
            "target_lora": target,
            "suite": "quick",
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


def test_custom_strengths_reject_non_finite_numbers(tmp_path):
    cfg = _config(tmp_path)
    target = _control_lora(cfg)

    with pytest.raises(InvalidComparisonRequest, match="must be finite"):
        plan_comparison(
            {
                "kind": "lora",
                "target_lora": target,
                "strengths": [float("nan")],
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
            {"kind": "lora", "target_lora": target},
            cfg,
        )

    plan, _requests = plan_comparison(
        {
            "kind": "lora",
            "target_lora": target,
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
            "protocol": "quick",
            "include_sensitive": True,
        },
        cfg,
    )

    assert not any(case["prompt"]["sensitive"] for case in ordinary["cases"])
    assert [case["prompt"]["id"] for case in opted_in["cases"][:4]] == [
        case["prompt"]["id"] for case in ordinary["cases"]
    ]
    assert {
        case["prompt"]["id"]
        for case in opted_in["cases"]
        if case["prompt"]["sensitive"]
    } == {"clinical-full-body-en", "clinical-two-person-zh"}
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
                    "clinical-full-body-en",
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
        {"kind": "lora", "target_lora": target},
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
            "target_lora": target,
            "protocol": "quick",
        },
        cfg,
    )
    standard, _standard_requests = plan_comparison(
        {
            "kind": "lora",
            "target_lora": target,
            "protocol": "standard",
        },
        cfg,
    )
    deep, deep_requests = plan_comparison(
        {
            "kind": "lora",
            "target_lora": target,
            "protocol": "deep",
        },
        cfg,
    )

    assert quick["target_lora"]["evaluation"]["trigger_strategy"] == (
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
        "target_lora": target,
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
            {"kind": "lora", "target_lora": target},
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
            {"kind": "lora", "target_lora": target},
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


def test_comparison_store_prunes_oldest_runs_at_retention_limit(tmp_path):
    store = ComparisonStore(tmp_path / "state")
    for index in range(MAX_COMPARISON_RUNS + 1):
        store.create(
            {
                "schema": 1,
                "id": f"{index:032x}",
                "created_at": f"2026-01-01T00:00:{index:03d}Z",
                "cases": [],
            }
        )

    with pytest.raises(ComparisonNotFoundError):
        store.get(f"{0:032x}")
    assert store.get(f"{MAX_COMPARISON_RUNS:032x}")["id"] == (
        f"{MAX_COMPARISON_RUNS:032x}"
    )
