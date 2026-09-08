from __future__ import annotations

import json
from pathlib import Path

import pytest

from krea2pipe.comparisons import (
    MAX_COMPARISON_RUNS,
    ComparisonNotFoundError,
    ComparisonStore,
    InvalidComparisonRequest,
    PROMPT_BY_ID,
    attach_job_ids,
    comparison_options,
    plan_comparison,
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
    return f"controls/{filename}"


def test_prompt_catalog_covers_requested_evaluation_dimensions():
    prompts = list(PROMPT_BY_ID.values())

    assert {prompt.language for prompt in prompts} == {"en", "zh"}
    assert {prompt.people for prompt in prompts} == {"one", "two", "group"}
    assert {prompt.shot for prompt in prompts} == {"close", "medium", "wide"}
    assert {
        prompt.framing for prompt in prompts
    } == {"headshot", "half-body", "full-body"}
    assert {
        prompt.era for prompt in prompts
    } == {"ancient", "early-modern", "contemporary"}
    assert {prompt.wardrobe for prompt in prompts} == {"clothed", "nude"}
    assert all(
        "adult" in prompt.prompt or "成年" in prompt.prompt
        for prompt in prompts
        if prompt.sensitive
    )


def test_model_plan_pairs_every_generation_variable(tmp_path):
    cfg = _config(tmp_path)

    plan, requests = plan_comparison(
        {
            "kind": "model",
            "target_model": "target.safetensors",
            "suite": "quick",
            "sampling_profile": "varied",
        },
        cfg,
    )

    assert plan["category"] == "model"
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
