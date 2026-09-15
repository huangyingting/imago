"""Persistent template-matrix and LoRA strength-sweep plans."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import sampling
from .evaluations import (
    COMPARISON_TEMPLATE_PROFILE_IDS,
    EVALUATION_CATALOG_VERSION,
    PROFILES,
    SCENARIOS,
    InvalidEvaluationPlan,
    ScenarioSpec,
    evaluation_json,
    load_evaluation_contracts,
    plan_fingerprint,
    scenario_json,
    select_scenarios,
    stable_seed,
)
from .jobs import (
    MAX_PROMPT_CHARS,
    SUBMITTED_JOB_QUEUE_DATABASE_NAME,
    InvalidJobRequest,
    JobParameters,
)
from .loaders import available_lora_collections, available_models
from .output_paths import COMPARISON_OUTPUT_DIRECTORY

if TYPE_CHECKING:
    from .workflow import WorkflowConfig

COMPARISON_STORE_VERSION = 1
MAX_COMPARISON_RUNS = 200
MAX_COMPARISON_NAME = 80
MAX_CUSTOM_PROMPTS = 32
MAX_LORA_STACK = 4
MAX_COMPARISON_RENDERS = 64
MAX_COMPARISON_PIXELS = 128 * 1024 * 1024
MAX_SWEEP_STRENGTHS = 12
MAX_SWEEP_BATCHES = 4
SAMPLING_PROFILES = {
    "canonical": (),
    "robustness": (
        ("euler", "beta"),
        ("er_sde", "simple"),
        ("euler_ancestral", "normal"),
        ("heunpp2", "sgm_uniform"),
    ),
}


class InvalidComparisonRequest(ValueError):
    """A comparison request cannot produce a valid paired evaluation."""


class ComparisonNotFoundError(KeyError):
    """A requested comparison run does not exist."""


IMAGE_CONTROL_TOKENS = {
    "image",
    "light",
    "brightness",
    "color",
    "colour",
    "temperature",
    "detail",
    "visual",
    "realistic",
    "wetness",
    "candid",
}
HUMAN_CONTROL_TOKENS = {
    "human",
    "body",
    "face",
    "skin",
    "hair",
    "age",
    "ethnicity",
    "monolid",
    "eyebrow",
    "weight",
    "height",
    "hip",
    "chest",
    "thigh",
    "breast",
    "anatomy",
    "proportion",
    "composition",
    "zoom",
    "size",
    "head",
}


def _now() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def _text(
    value: object,
    field: str,
    maximum: int,
    *,
    allow_empty: bool = False,
) -> str:
    if not isinstance(value, str):
        raise InvalidComparisonRequest(f"{field} must be a string")
    normalized = value.strip()
    if not normalized and not allow_empty:
        raise InvalidComparisonRequest(f"{field} must not be empty")
    if len(normalized) > maximum:
        raise InvalidComparisonRequest(
            f"{field} must be at most {maximum} characters"
        )
    return normalized


def _classify_control(collection: dict[str, Any], item: dict[str, Any]) -> str:
    if item.get("sensitive"):
        return "human-control"
    fields = (
        collection.get("id"),
        collection.get("label"),
        collection.get("category"),
        item.get("id"),
        item.get("label"),
        item.get("category"),
    )
    words = {
        token
        for value in fields
        if isinstance(value, str)
        for token in value.casefold().replace("&", " ").replace("-", " ").split()
    }
    image_score = len(words & IMAGE_CONTROL_TOKENS)
    human_score = len(words & HUMAN_CONTROL_TOKENS)
    if image_score > human_score:
        return "image-control"
    if human_score:
        return "human-control"
    return "other"


def _lora_targets(cfg: WorkflowConfig) -> list[dict[str, Any]]:
    targets: list[dict[str, Any]] = []
    collections = available_lora_collections(cfg.model_root)
    contracts = load_evaluation_contracts(cfg.model_root, collections)
    for collection in collections:
        kind = collection["kind"]
        for item in collection["items"]:
            contract = contracts[(collection["id"], item["id"])]
            category = (
                kind
                if kind in {"style", "character"}
                else _classify_control(collection, item)
            )
            targets.append(
                {
                    "id": item["path"],
                    "item_id": item["id"],
                    "label": item["label"],
                    "native_label": item.get("native_label"),
                    "collection_id": collection["id"],
                    "collection_label": collection["label"],
                    "category": category,
                    "description": item["description"],
                    "default_strength": item["default_strength"],
                    "min_strength": item["min_strength"],
                    "max_strength": item["max_strength"],
                    "recommended_min_strength": item.get(
                        "recommended_min_strength",
                        item["min_strength"],
                    ),
                    "recommended_max_strength": item.get(
                        "recommended_max_strength",
                        item["max_strength"],
                    ),
                    "strength_step": item.get("step", 0.05),
                    "trigger_words": item.get("trigger_words", []),
                    "trigger_policy": item.get("trigger_policy", "optional"),
                    "sensitive": bool(item.get("sensitive")),
                    "translations": item.get("translations", {}),
                    "source_sha256": item.get("source", {}).get("sha256"),
                    "evaluation": evaluation_json(contract),
                    "_evaluation_contract": contract,
                }
            )
    return sorted(
        targets,
        key=lambda target: (
            target["category"],
            target["collection_label"].casefold(),
            target["label"].casefold(),
        ),
    )


def comparison_options(cfg: WorkflowConfig) -> dict[str, Any]:
    """Installed targets and versioned evaluation protocols."""

    targets = _lora_targets(cfg)
    return {
        "models": available_models("diffusion_models", cfg.model_root),
        "default_model": cfg.dit_model_name,
        "loras": [
            {
                key: value
                for key, value in target.items()
                if key != "_evaluation_contract"
            }
            for target in targets
        ],
        "catalog_version": EVALUATION_CATALOG_VERSION,
        "scenarios": [
            scenario_json(scenario)
            for scenario in SCENARIOS.values()
        ],
        "profiles": [
            profile.as_json()
            for profile in PROFILES.values()
        ],
        "templates": [
            {
                **PROFILES[profile_id].as_json(),
                "scenario_count": len(PROFILES[profile_id].scenario_ids),
                "budgets": dict(PROFILES[profile_id].budgets),
            }
            for profile_id in COMPARISON_TEMPLATE_PROFILE_IDS
        ],
        "limits": {
            "max_lora_stack": MAX_LORA_STACK,
            "max_renders": MAX_COMPARISON_RENDERS,
            "max_pixels": MAX_COMPARISON_PIXELS,
            "max_sweep_strengths": MAX_SWEEP_STRENGTHS,
            "max_sweep_batches": MAX_SWEEP_BATCHES,
        },
        "protocols": [
            {
                "id": "quick",
                "label": "Quick",
                "description": "A small nested diagnostic coverage set.",
            },
            {
                "id": "standard",
                "label": "Standard",
                "description": (
                    "Broader profile coverage with stable benchmark seeds."
                ),
            },
            {
                "id": "deep",
                "label": "Deep",
                "description": (
                    "Maximum profile coverage and strength characterization."
                ),
            },
        ],
        "sampling_profiles": [
            {
                "id": "canonical",
                "label": "Canonical",
                "description": "Use the profile or publisher sampling contract.",
            },
            {
                "id": "robustness",
                "label": "Sampling robustness",
                "description": (
                    "Rotate four pairs on the selected semantic scenarios."
                ),
            },
        ],
    }


def _variant_slug(label: str) -> str:
    slug = "".join(
        char.lower() if char.isascii() and char.isalnum() else "-"
        for char in label
    )
    return "-".join(part for part in slug.split("-") if part)[:48] or "target"


def _fixed_lora_stack(
    value: object,
    field: str,
    published: dict[str, dict[str, Any]],
    *,
    include_sensitive: bool,
) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > MAX_LORA_STACK:
        raise InvalidComparisonRequest(
            f"{field} must contain at most {MAX_LORA_STACK} LoRAs"
        )
    resolved: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, selection in enumerate(value):
        if not isinstance(selection, dict):
            raise InvalidComparisonRequest(f"{field}[{index}] must be an object")
        unknown = set(selection) - {"id", "strength"}
        if unknown:
            raise InvalidComparisonRequest(
                f"unknown {field}[{index}] field: {sorted(unknown)[0]}"
            )
        target_id = _text(selection.get("id"), f"{field}[{index}].id", 255)
        if target_id in seen:
            raise InvalidComparisonRequest(
                f"{field} contains duplicate LoRA {target_id!r}"
            )
        seen.add(target_id)
        source = published.get(target_id)
        if source is None:
            raise InvalidComparisonRequest(
                f"{field} LoRA {target_id!r} is not published"
            )
        target = dict(source)
        contract = target["_evaluation_contract"]
        if contract["status"] == "invalid":
            raise InvalidComparisonRequest(
                f"{target['label']} has an invalid evaluation contract: "
                f"{contract['error']}"
            )
        if _target_requires_sensitive(target) and not include_sensitive:
            raise InvalidComparisonRequest(
                f"{target['label']} requires include_sensitive=true"
            )
        raw_strength = selection.get("strength", target["default_strength"])
        if (
            isinstance(raw_strength, bool)
            or not isinstance(raw_strength, (int, float))
            or not math.isfinite(raw_strength)
        ):
            raise InvalidComparisonRequest(
                f"{field}[{index}].strength must be a finite number"
            )
        strength = float(raw_strength)
        if (
            strength == 0
            or strength < float(target["min_strength"])
            or strength > float(target["max_strength"])
        ):
            raise InvalidComparisonRequest(
                f"{field}[{index}].strength is outside the published "
                f"non-zero range for {target['label']}"
            )
        strategy = contract["trigger_strategy"]
        if (
            strategy in {"selected-one", "each-separately"}
            and target["trigger_policy"] == "required_one"
            and not target["trigger_words"]
        ):
            raise InvalidComparisonRequest(
                f"{target['label']} requires a published trigger"
            )
        target["_fixed_strength"] = strength
        resolved.append(target)
    return resolved


def _target_requires_sensitive(target: dict[str, Any]) -> bool:
    if target["sensitive"]:
        return True
    profile_id = target["_evaluation_contract"].get("profile")
    profile = PROFILES.get(profile_id)
    return bool(
        profile
        and all(
            SCENARIOS[scenario_id].sensitive
            for scenario_id in profile.scenario_ids
        )
    )


def _target_triggers(target: dict[str, Any], case_index: int) -> list[str]:
    contract = target["_evaluation_contract"]
    available = target["trigger_words"]
    strategy = contract["trigger_strategy"]
    if not available or strategy == "none":
        return []
    if strategy == "selected-one":
        return [available[0]]
    return [available[case_index % len(available)]]


def _enforce_resource_limits(
    render_count: int,
    width: int,
    height: int,
) -> int:
    if render_count > MAX_COMPARISON_RENDERS:
        raise InvalidComparisonRequest(
            f"comparison requires {render_count} renders; the limit is "
            f"{MAX_COMPARISON_RENDERS}"
        )
    pixel_count = render_count * width * height
    if pixel_count > MAX_COMPARISON_PIXELS:
        raise InvalidComparisonRequest(
            "comparison pixel budget exceeds the configured limit; "
            "reduce image size, template depth, strengths, or seed batches"
        )
    return pixel_count


def _stack_request_loras(
    stack: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "name": target["id"],
            "strength": target["_fixed_strength"],
            "triggers": [],
        }
        for target in stack
    ]


def _target_payload(
    target: dict[str, Any],
    strengths: list[float],
) -> dict[str, Any]:
    payload = {
        key: item
        for key, item in target.items()
        if not key.startswith("_")
    }
    payload["strengths"] = strengths
    return payload


def _configuration_label(
    model: str,
    stack: list[dict[str, Any]],
) -> str:
    label = Path(model).name
    if not stack:
        return label
    first = stack[0]["label"]
    return f"{label} + {first}" if len(stack) == 1 else (
        f"{label} + {first} + {len(stack) - 1}"
    )


def _sweep_strength_schedule(
    value: dict[str, Any],
    target: dict[str, Any],
) -> list[float]:
    raw_start = value.get(
        "strength_start",
        target["recommended_min_strength"],
    )
    raw_end = value.get("strength_end", target["recommended_max_strength"])
    raw_step = value.get("strength_step", target["strength_step"])
    for field, raw in (
        ("strength_start", raw_start),
        ("strength_end", raw_end),
        ("strength_step", raw_step),
    ):
        if (
            isinstance(raw, bool)
            or not isinstance(raw, (int, float))
            or not math.isfinite(raw)
        ):
            raise InvalidComparisonRequest(f"{field} must be a finite number")
    start = Decimal(str(raw_start))
    end = Decimal(str(raw_end))
    increment = Decimal(str(raw_step))
    if increment <= 0:
        raise InvalidComparisonRequest("strength_step must be greater than zero")
    if start > end:
        raise InvalidComparisonRequest(
            "strength_start must not exceed strength_end"
        )
    minimum = Decimal(str(target["min_strength"]))
    maximum = Decimal(str(target["max_strength"]))
    active: list[float] = []
    current = start
    while current <= end:
        strength = float(current)
        if strength != 0:
            if current < minimum or current > maximum:
                raise InvalidComparisonRequest(
                    f"strength {strength:g} is outside the published range "
                    f"for {target['label']}"
                )
            active.append(strength)
            if len(active) > MAX_SWEEP_STRENGTHS:
                raise InvalidComparisonRequest(
                    f"a strength sweep supports at most "
                    f"{MAX_SWEEP_STRENGTHS} active values"
                )
        current += increment
    if not active:
        raise InvalidComparisonRequest(
            "the strength sweep must contain at least one non-zero value"
        )
    return [0.0, *active]


def _custom_prompt_json(prompt: str) -> dict[str, Any]:
    return {
        "id": "custom-prompt",
        "label": "Custom prompt",
        "native_label": "自定义提示词",
        "prompt": prompt,
        "language": "en",
        "people": "one",
        "shot": "medium",
        "framing": "full-body",
        "era": "contemporary",
        "wardrobe": "clothed",
        "time": "day",
        "scene": "custom",
        "occasion": "custom",
        "viewpoint": "custom",
        "intensity": "neutral",
        "sensitive": False,
        "blueprint": "custom",
        "components": {},
        "attributes": {},
        "purpose": "Observe the LoRA response across a fixed prompt.",
        "purpose_zh": "观察固定提示词下的 LoRA 强度响应。",
        "checks": ["strength-response", "content-retention", "artifacts"],
    }


def _plan_unified_comparison(
    value: dict[str, Any],
    cfg: WorkflowConfig,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    kind = _text(value.get("kind"), "kind", 20)
    shared_fields = {
        "name",
        "kind",
        "base_model",
        "base_loras",
        "include_sensitive",
        "sampling_profile",
        "sampler",
        "scheduler",
        "width",
        "height",
        "steps",
        "preview_fingerprint",
    }
    kind_fields = (
        {"target_model", "target_loras", "template_id", "protocol", "scenario_ids"}
        if kind == "suite"
        else {
            "sweep_lora",
            "prompt",
            "scenario_ids",
            "strength_start",
            "strength_end",
            "strength_step",
            "seed_batches",
        }
    )
    unknown = set(value) - shared_fields - kind_fields
    if unknown:
        raise InvalidComparisonRequest(
            f"unknown comparison field: {sorted(unknown)[0]}"
        )
    include_sensitive = value.get("include_sensitive", False)
    if not isinstance(include_sensitive, bool):
        raise InvalidComparisonRequest("include_sensitive must be a boolean")

    models = available_models("diffusion_models", cfg.model_root)
    base_model = value.get("base_model", cfg.dit_model_name)
    if base_model not in models:
        raise InvalidComparisonRequest(
            f"base model {base_model!r} is not installed"
        )
    published = {target["id"]: target for target in _lora_targets(cfg)}
    base_stack = _fixed_lora_stack(
        value.get("base_loras"),
        "base_loras",
        published,
        include_sensitive=include_sensitive,
    )

    selected_scenarios: list[ScenarioSpec] = []
    prompt_payload: dict[str, Any] | None = None
    sweep_target: dict[str, Any] | None = None
    sweep_strengths: list[float] = []
    seed_batches = 1
    target_model: str | None = None
    target_stack: list[dict[str, Any]] = []
    scenario_ids: list[str] | None = None
    if kind == "suite":
        template_id = value.get(
            "template_id",
            COMPARISON_TEMPLATE_PROFILE_IDS[0],
        )
        if template_id not in COMPARISON_TEMPLATE_PROFILE_IDS:
            raise InvalidComparisonRequest(
                f"unknown comparison template {template_id!r}"
            )
        profile = PROFILES[template_id]
        protocol = value.get("protocol", "quick")
        if protocol not in profile.budgets:
            raise InvalidComparisonRequest(
                "protocol is not available for the selected template"
            )
        target_model = value.get("target_model", base_model)
        if target_model not in models:
            raise InvalidComparisonRequest(
                f"target model {target_model!r} is not installed"
            )
        target_stack = _fixed_lora_stack(
            value.get("target_loras"),
            "target_loras",
            published,
            include_sensitive=include_sensitive,
        )
        baseline_signature = (
            base_model,
            tuple(
                (target["id"], target["_fixed_strength"])
                for target in base_stack
            ),
        )
        candidate_signature = (
            target_model,
            tuple(
                (target["id"], target["_fixed_strength"])
                for target in target_stack
            ),
        )
        if baseline_signature == candidate_signature:
            raise InvalidComparisonRequest(
                "baseline and candidate configurations must differ"
            )
        raw_scenario_ids = value.get("scenario_ids")
        if raw_scenario_ids is not None:
            if (
                not isinstance(raw_scenario_ids, list)
                or not raw_scenario_ids
                or len(raw_scenario_ids) > MAX_CUSTOM_PROMPTS
                or any(not isinstance(item, str) for item in raw_scenario_ids)
            ):
                raise InvalidComparisonRequest(
                    f"scenario_ids must contain between 1 and "
                    f"{MAX_CUSTOM_PROMPTS} strings"
                )
            scenario_ids = raw_scenario_ids
        try:
            selected_scenarios, coverage = select_scenarios(
                profile,
                protocol,
                include_sensitive=include_sensitive,
                scenario_ids=scenario_ids,
            )
        except InvalidEvaluationPlan as exc:
            raise InvalidComparisonRequest(str(exc)) from exc
        name_default = (
            f"{_configuration_label(base_model, base_stack)} vs "
            f"{_configuration_label(target_model, target_stack)}"
        )
    else:
        profile = PROFILES["sweep.lora-strength@1"]
        protocol = "quick"
        sweep_lora_id = _text(
            value.get("sweep_lora"),
            "sweep_lora",
            255,
        )
        sweep_target_source = published.get(sweep_lora_id)
        if sweep_target_source is None:
            raise InvalidComparisonRequest(
                f"sweep LoRA {sweep_lora_id!r} is not published"
            )
        sweep_target = _fixed_lora_stack(
            [{"id": sweep_lora_id}],
            "sweep_lora",
            published,
            include_sensitive=include_sensitive,
        )[0]
        if any(target["id"] == sweep_lora_id for target in base_stack):
            raise InvalidComparisonRequest(
                "the swept LoRA must not also appear in the fixed stack"
            )
        sweep_strengths = _sweep_strength_schedule(value, sweep_target)
        raw_batches = value.get("seed_batches", 1)
        if (
            isinstance(raw_batches, bool)
            or not isinstance(raw_batches, int)
            or not 1 <= raw_batches <= MAX_SWEEP_BATCHES
        ):
            raise InvalidComparisonRequest(
                f"seed_batches must be between 1 and {MAX_SWEEP_BATCHES}"
            )
        seed_batches = raw_batches
        raw_scenario_ids = value.get("scenario_ids")
        raw_prompt = value.get("prompt")
        if raw_scenario_ids is not None and raw_prompt is not None:
            raise InvalidComparisonRequest(
                "prompt and scenario_ids cannot be used together"
            )
        if raw_scenario_ids is not None:
            if (
                not isinstance(raw_scenario_ids, list)
                or len(raw_scenario_ids) != 1
                or not isinstance(raw_scenario_ids[0], str)
            ):
                raise InvalidComparisonRequest(
                    "strength sweeps require exactly one scenario id"
                )
            scenario = SCENARIOS.get(raw_scenario_ids[0])
            if scenario is None:
                raise InvalidComparisonRequest(
                    f"unknown scenario {raw_scenario_ids[0]!r}"
                )
            if scenario.sensitive and not include_sensitive:
                raise InvalidComparisonRequest(
                    f"scenario {scenario.scenario_id!r} requires "
                    "include_sensitive=true"
                )
            prompt_payload = scenario_json(scenario)
            scenario_ids = [scenario.scenario_id]
        else:
            prompt_payload = _custom_prompt_json(
                _text(raw_prompt, "prompt", MAX_PROMPT_CHARS)
            )
        coverage = {
            "axes": {
                "strength": [
                    f"{strength:g}" for strength in sweep_strengths
                ],
                "seed_batch": [
                    str(index + 1) for index in range(seed_batches)
                ],
            },
            "pair_count": 0,
            "reasons": {},
        }
        name_default = f"{sweep_target['label']} · strength sweep"

    all_targets: list[dict[str, Any]] = []
    for target in [*base_stack, *target_stack]:
        if all(item["id"] != target["id"] for item in all_targets):
            all_targets.append(target)
    if sweep_target is not None:
        all_targets.append(sweep_target)
    if (
        any(_target_requires_sensitive(target) for target in all_targets)
        and not include_sensitive
    ):
        raise InvalidComparisonRequest(
            "the selected LoRA configuration requires include_sensitive=true"
        )

    sampling_profile = value.get("sampling_profile", "canonical")
    if sampling_profile not in SAMPLING_PROFILES:
        raise InvalidComparisonRequest(
            "sampling_profile must be canonical or robustness"
        )
    if kind == "sweep" and sampling_profile != "canonical":
        raise InvalidComparisonRequest(
            "strength sweeps require canonical sampling"
        )
    if sampling_profile == "robustness" and (
        "sampler" in value or "scheduler" in value
    ):
        raise InvalidComparisonRequest(
            "sampler and scheduler overrides require canonical sampling"
        )
    sampling_contract = (
        sweep_target["_evaluation_contract"].get("sampling", {})
        if sweep_target is not None
        else {}
    )
    sampler = value.get(
        "sampler",
        sampling_contract.get("sampler", profile.sampler),
    )
    scheduler = value.get(
        "scheduler",
        sampling_contract.get("scheduler", profile.scheduler),
    )
    if sampler not in sampling.SAMPLERS:
        raise InvalidComparisonRequest(f"unsupported sampler {sampler!r}")
    if scheduler not in sampling.SCHEDULERS:
        raise InvalidComparisonRequest(f"unsupported scheduler {scheduler!r}")
    width = value.get("width", 1024)
    height = value.get("height", 1024)
    steps = value.get(
        "steps",
        sampling_contract.get("steps", profile.steps),
    )
    common_params = {
        "width": width,
        "height": height,
        "steps": steps,
        "negative_prompt": "",
        "negative_guidance_strength": 0,
        "negative_guidance_steps": 5,
        "cfg": 1,
        "anatomy_review": False,
    }
    try:
        JobParameters.from_json(
            {
                **common_params,
                "seed": 0,
                "model": base_model,
                "sampler": sampler,
                "scheduler": scheduler,
                "loras": [],
            }
        )
    except InvalidJobRequest as exc:
        raise InvalidComparisonRequest(str(exc)) from exc

    name = (
        name_default
        if value.get("name") is None
        else _text(value["name"], "name", MAX_COMPARISON_NAME)
    )
    run_id = uuid.uuid4().hex
    created_at = _now()
    pairs = (
        ((sampler, scheduler),)
        if sampling_profile == "canonical"
        else SAMPLING_PROFILES["robustness"]
    )
    cases: list[dict[str, Any]] = []
    requests: list[dict[str, Any]] = []
    case_sources: list[tuple[dict[str, Any], int]]
    if kind == "suite":
        case_sources = [
            (scenario_json(scenario), index)
            for index, scenario in enumerate(selected_scenarios)
        ]
    else:
        assert prompt_payload is not None
        case_sources = [
            (dict(prompt_payload), index)
            for index in range(seed_batches)
        ]

    for case_index, (prompt, seed_index) in enumerate(case_sources):
        trigger_index = case_index if kind == "suite" else 0
        triggers_by_target = {
            target["id"]: _target_triggers(target, trigger_index)
            for target in all_targets
        }
        required_concepts: list[dict[str, str]] = []
        if kind == "suite":
            scenario = selected_scenarios[case_index]
            seen_concepts: set[tuple[str | None, str | None]] = set()
            for target in all_targets:
                contract = target["_evaluation_contract"]
                profile_id = contract.get("profile")
                member_profile = PROFILES.get(profile_id)
                if (
                    member_profile is None
                    or scenario.scenario_id not in member_profile.scenario_ids
                ):
                    continue
                for concept in contract.get("prompt_contract", {}).get(
                    "required_concepts",
                    [],
                ):
                    key = (concept.get("en"), concept.get("zh"))
                    if key not in seen_concepts:
                        seen_concepts.add(key)
                        required_concepts.append(concept)
            if required_concepts:
                prompt = scenario_json(
                    scenario,
                    required_concepts=required_concepts,
                )
        base_prompt = prompt["prompt"]
        flat_triggers = list(
            dict.fromkeys(
                trigger
                for target in all_targets
                for trigger in triggers_by_target[target["id"]]
            )
        )
        prompt["prompt"] = ", ".join([*flat_triggers, base_prompt])
        prompt["evaluation_triggers"] = [
            {
                "lora_id": target["id"],
                "triggers": triggers_by_target[target["id"]],
            }
            for target in all_targets
            if triggers_by_target[target["id"]]
        ]
        seed = stable_seed(seed_index)
        case_sampler, case_scheduler = pairs[seed_index % len(pairs)]
        if kind == "suite":
            assert target_model is not None
            specs = [
                {
                    "id": "baseline",
                    "label": _configuration_label(base_model, base_stack),
                    "model": base_model,
                    "stack": base_stack,
                },
                {
                    "id": "candidate",
                    "label": _configuration_label(target_model, target_stack),
                    "model": target_model,
                    "stack": target_stack,
                },
            ]
            case_id = (
                f"{case_index + 1:02d}-"
                f"{selected_scenarios[case_index].scenario_id}"
            )
        else:
            assert sweep_target is not None
            specs = []
            for strength in sweep_strengths:
                sweep_member = dict(sweep_target)
                sweep_member["_fixed_strength"] = strength
                specs.append(
                    {
                        "id": (
                            "strength-0"
                            if strength == 0
                            else f"strength-{strength:g}"
                        ),
                        "label": (
                            "LoRA off"
                            if strength == 0
                            else f"{sweep_target['label']} · {strength:g}"
                        ),
                        "model": base_model,
                        "stack": (
                            list(base_stack)
                            if strength == 0
                            else [*base_stack, sweep_member]
                        ),
                    }
                )
            case_id = f"batch-{case_index + 1:02d}"

        variants: list[dict[str, Any]] = []
        for variant_index, spec in enumerate(specs):
            request_loras = _stack_request_loras(
                spec["stack"],
            )
            request_prompt = prompt["prompt"]
            subdir = (
                f"{COMPARISON_OUTPUT_DIRECTORY}/{run_id}/{case_id}/"
                f"{variant_index + 1:02d}-{_variant_slug(spec['label'])}"
            )
            requests.append(
                {
                    "prompt": request_prompt,
                    "params": {
                        **common_params,
                        "seed": seed,
                        "model": spec["model"],
                        "sampler": case_sampler,
                        "scheduler": case_scheduler,
                        "loras": request_loras,
                    },
                    "enhancement": {"preset": "base-only", "revision": 1},
                    "output": {"subdir": subdir, "format": "webp"},
                }
            )
            variants.append(
                {
                    "id": spec["id"],
                    "label": spec["label"],
                    "model": spec["model"],
                    "loras": request_loras,
                    "active_lora_count": len(request_loras),
                    "job_id": None,
                }
            )
        cases.append(
            {
                "id": case_id,
                "prompt": prompt,
                "purpose": prompt["purpose"],
                "purpose_zh": prompt["purpose_zh"],
                "checks": prompt["checks"],
                "coverage_reason": coverage["reasons"].get(
                    prompt["id"],
                    [],
                ),
                "trigger": (
                    flat_triggers[0] if len(flat_triggers) == 1 else None
                ),
                "triggers": prompt["evaluation_triggers"],
                "seed": seed,
                "sampler": case_sampler,
                "scheduler": case_scheduler,
                "variants": variants,
            }
        )

    render_count = sum(len(case["variants"]) for case in cases)
    pixel_count = _enforce_resource_limits(
        render_count,
        int(width),
        int(height),
    )
    base_payloads = [
        _target_payload(target, [target["_fixed_strength"]])
        for target in base_stack
    ]
    target_payloads = (
        [
            _target_payload(target, [target["_fixed_strength"]])
            for target in target_stack
        ]
        if kind == "suite"
        else [_target_payload(sweep_target, sweep_strengths[1:])]
    )
    fingerprint_payload = {
        "catalog_version": EVALUATION_CATALOG_VERSION,
        "kind": kind,
        "profile": profile.as_json(),
        "protocol": protocol,
        "evaluation_contracts": [
            target["_evaluation_contract"]
            for target in all_targets
        ],
        "base_model": base_model,
        "target_model": target_model,
        "base_loras": [
            {
                "id": target["id"],
                "source_sha256": target.get("source_sha256"),
                "strength": target["_fixed_strength"],
            }
            for target in base_stack
        ],
        "target_loras": [
            {
                "id": target["id"],
                "source_sha256": target.get("source_sha256"),
                "strengths": target_payload["strengths"],
            }
            for target, target_payload in zip(
                (
                    target_stack
                    if kind == "suite"
                    else [sweep_target]
                ),
                target_payloads,
                strict=True,
            )
        ],
        "sampling_profile": sampling_profile,
        "width": width,
        "height": height,
        "steps": steps,
        "cases": [
            {
                "id": case["id"],
                "prompt": case["prompt"]["prompt"],
                "seed": case["seed"],
                "sampler": case["sampler"],
                "scheduler": case["scheduler"],
                "variants": [
                    {
                        "model": variant["model"],
                        "loras": variant["loras"],
                    }
                    for variant in case["variants"]
                ],
            }
            for case in cases
        ],
    }
    fingerprint = plan_fingerprint(fingerprint_payload)
    expected_fingerprint = value.get("preview_fingerprint")
    if (
        expected_fingerprint is not None
        and expected_fingerprint != fingerprint
    ):
        raise InvalidComparisonRequest(
            "the evaluation catalog changed after preview; preview it again"
        )
    plan = {
        "schema": COMPARISON_STORE_VERSION,
        "id": run_id,
        "name": name,
        "kind": kind,
        "category": kind,
        "suite": protocol,
        "protocol": protocol,
        "catalog_version": EVALUATION_CATALOG_VERSION,
        "profile": profile.as_json(),
        "effect_mode": profile.effect_mode,
        "coverage": coverage,
        "fingerprint": fingerprint,
        "base_model": base_model,
        "base_loras": base_payloads,
        "target_model": target_model,
        "target_loras": target_payloads,
        "include_sensitive": include_sensitive,
        "sampling_profile": sampling_profile,
        "width": width,
        "height": height,
        "steps": steps,
        "render_count": render_count,
        "pixel_count": pixel_count,
        "created_at": created_at,
        "cases": cases,
    }
    if kind == "suite":
        plan["template_id"] = profile.profile_id
    else:
        plan["sweep"] = {
            "lora_id": sweep_target["id"],
            "strengths": sweep_strengths,
            "strength_start": float(
                value.get(
                    "strength_start",
                    sweep_target["recommended_min_strength"],
                )
            ),
            "strength_end": float(
                value.get(
                    "strength_end",
                    sweep_target["recommended_max_strength"],
                )
            ),
            "strength_step": float(
                value.get("strength_step", sweep_target["strength_step"])
            ),
            "seed_batches": seed_batches,
            "prompt_source": (
                "scenario" if scenario_ids is not None else "custom"
            ),
            "scenario_id": scenario_ids[0] if scenario_ids else None,
            "prompt": (
                None
                if scenario_ids is not None
                else prompt_payload["prompt"]
            ),
        }
    return plan, requests


def plan_comparison(
    value: object,
    cfg: WorkflowConfig,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate one request and return a durable plan plus queue submissions."""

    if not isinstance(value, dict):
        raise InvalidComparisonRequest("request body must be a JSON object")
    kind = value.get("kind")
    if not isinstance(kind, str) or kind not in {"suite", "sweep"}:
        raise InvalidComparisonRequest("kind must be suite or sweep")
    return _plan_unified_comparison(value, cfg)


def preview_comparison(
    value: object,
    cfg: WorkflowConfig,
) -> dict[str, Any]:
    """Return the resolved immutable plan without queue submission."""

    plan, _requests = plan_comparison(value, cfg)
    return plan


def attach_job_ids(
    plan: dict[str, Any],
    job_ids: list[str],
) -> dict[str, Any]:
    """Return the plan with queue IDs attached in case/variant order."""

    expected = sum(len(case["variants"]) for case in plan["cases"])
    if len(job_ids) != expected:
        raise ValueError(
            f"comparison plan expected {expected} jobs, received {len(job_ids)}"
        )
    attached = json.loads(json.dumps(plan))
    cursor = 0
    for case in attached["cases"]:
        for variant in case["variants"]:
            variant["job_id"] = job_ids[cursor]
            cursor += 1
    return attached


class ComparisonStore:
    """Comparison plans stored transactionally beside submitted jobs."""

    def __init__(
        self,
        state_dir: str | os.PathLike,
        *,
        database_path: str | os.PathLike | None = None,
    ):
        state = Path(state_dir).expanduser().resolve()
        state.mkdir(parents=True, exist_ok=True)
        self.path = (
            Path(database_path).expanduser().resolve()
            if database_path is not None
            else state / SUBMITTED_JOB_QUEUE_DATABASE_NAME
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS comparison_runs (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    run_json TEXT NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.execute("PRAGMA busy_timeout=30000")
        return connection

    @staticmethod
    def _copy(run: dict[str, Any]) -> dict[str, Any]:
        return json.loads(json.dumps(run))

    @staticmethod
    def _decode(payload: str) -> dict[str, Any]:
        try:
            run = json.loads(payload)
        except (TypeError, ValueError) as exc:
            raise OSError("invalid comparison run") from exc
        if (
            not isinstance(run, dict)
            or run.get("schema") != COMPARISON_STORE_VERSION
            or not isinstance(run.get("id"), str)
        ):
            raise OSError("invalid comparison run")
        return run

    def create(
        self,
        plan: dict[str, Any],
        *,
        connection: sqlite3.Connection | None = None,
    ) -> dict[str, Any]:
        if (
            not isinstance(plan, dict)
            or plan.get("schema") != COMPARISON_STORE_VERSION
            or not isinstance(plan.get("id"), str)
            or not isinstance(plan.get("created_at"), str)
        ):
            raise InvalidComparisonRequest("invalid comparison plan")
        run = self._copy(plan)
        run_json = json.dumps(
            run,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        owns_connection = connection is None
        target = connection or self._connect()
        if not owns_connection:
            database = target.execute("PRAGMA database_list").fetchone()[2]
            if Path(database).resolve() != self.path:
                raise ValueError(
                    "comparison plan and submitted jobs must share a database"
                )
        try:
            target.execute(
                """
                INSERT INTO comparison_runs(run_id, created_at, run_json)
                VALUES (?, ?, ?)
                """,
                (run["id"], run["created_at"], run_json),
            )
            if owns_connection:
                target.commit()
        except sqlite3.IntegrityError as exc:
            if owns_connection:
                target.rollback()
            raise InvalidComparisonRequest(
                "comparison run already exists"
            ) from exc
        except BaseException:
            if owns_connection:
                target.rollback()
            raise
        finally:
            if owns_connection:
                target.close()
        return self._copy(run)

    def get(self, run_id: str) -> dict[str, Any]:
        if (
            not isinstance(run_id, str)
            or len(run_id) != 32
            or any(char not in "0123456789abcdef" for char in run_id)
        ):
            raise ComparisonNotFoundError("comparison run not found")
        with self._connect() as connection:
            row = connection.execute(
                "SELECT run_json FROM comparison_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            raise ComparisonNotFoundError("comparison run not found")
        return self._decode(row[0])

    def rename(self, run_id: str, name: object) -> dict[str, Any]:
        """Change only the mutable display name of an immutable run."""

        normalized_name = _text(name, "name", MAX_COMPARISON_NAME)
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT run_json FROM comparison_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                raise ComparisonNotFoundError("comparison run not found")
            run = self._decode(row[0])
            run["name"] = normalized_name
            connection.execute(
                """
                UPDATE comparison_runs
                SET run_json = ?
                WHERE run_id = ?
                """,
                (
                    json.dumps(
                        run,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    run_id,
                ),
            )
        return self._copy(run)

    def delete(self, run_id: str) -> dict[str, Any]:
        """Delete one retained run definition and return its snapshot."""

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT run_json FROM comparison_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                raise ComparisonNotFoundError("comparison run not found")
            run = self._decode(row[0])
            connection.execute(
                "DELETE FROM comparison_runs WHERE run_id = ?",
                (run_id,),
            )
        return self._copy(run)

    def retention_candidates(
        self,
        active_job_ids: set[str],
        *,
        limit: int = MAX_COMPARISON_RUNS,
    ) -> list[str]:
        """Return oldest terminal runs that exceed the history limit."""

        if limit < 1:
            raise ValueError("comparison retention limit must be positive")
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT run_json
                FROM comparison_runs
                ORDER BY sequence DESC
                """
            ).fetchall()
        excess = max(0, len(rows) - limit)
        candidates: list[str] = []
        for row in reversed(rows):
            if len(candidates) >= excess:
                break
            run = self._decode(row[0])
            run_job_ids = {
                variant["job_id"]
                for case in run.get("cases", [])
                if isinstance(case, dict)
                for variant in case.get("variants", [])
                if isinstance(variant, dict)
                and isinstance(variant.get("job_id"), str)
            }
            if run_job_ids & active_job_ids:
                continue
            candidates.append(run["id"])
        return candidates

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        if not 1 <= limit <= 100:
            raise InvalidComparisonRequest("limit must be between 1 and 100")
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT run_json
                FROM comparison_runs
                ORDER BY sequence DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._decode(row[0]) for row in rows]


def comparison_summary(run: dict[str, Any]) -> dict[str, Any]:
    summary = {
        key: run[key]
        for key in (
            "id",
            "name",
            "kind",
            "category",
            "suite",
            "base_model",
            "base_loras",
            "target_model",
            "target_loras",
            "include_sensitive",
            "sampling_profile",
            "width",
            "height",
            "steps",
            "created_at",
        )
    }
    summary.update(
        {
            key: run[key]
            for key in (
                "protocol",
                "catalog_version",
                "profile",
                "effect_mode",
                "coverage",
                "fingerprint",
                "render_count",
                "pixel_count",
                "template_id",
                "sweep",
            )
            if key in run
        }
    )
    return summary | {
        "case_count": len(run["cases"]),
        "job_count": sum(
            len(case["variants"]) for case in run["cases"]
        ),
    }
