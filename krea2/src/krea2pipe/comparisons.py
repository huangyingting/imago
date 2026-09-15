"""Persistent, paired model and LoRA evaluation plans."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import sampling
from .evaluations import (
    EVALUATION_CATALOG_VERSION,
    PROFILES,
    SCENARIOS,
    EvaluationProfile,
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
MAX_STRENGTHS = 4
MAX_LORA_STACK = 4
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


def _canonical_strength(value: float, step: float) -> float:
    step_decimal = Decimal(str(step))
    units = (Decimal(str(value)) / step_decimal).quantize(
        Decimal("1"),
        rounding=ROUND_HALF_UP,
    )
    result = units * step_decimal
    if result == 0:
        return 0.0
    return float(result)


def _bounded_strength(
    value: float,
    low: float,
    high: float,
    step: float,
) -> float:
    return min(high, max(low, _canonical_strength(value, step)))


def _range_strengths(
    low: float,
    high: float,
    count: int,
    step: float,
    default: float,
) -> list[float]:
    if count <= 0:
        return []

    candidates: list[float] = []
    if count == 1:
        candidates.extend((default, (low + high) / 2, high, low))
    else:
        candidates.extend(
            low + (high - low) * index / (count - 1)
            for index in range(count)
        )
        candidates.append(default)

    if low < 0 < high:
        near_zero = (
            (step, -step)
            if high >= abs(low)
            else (-step, step)
        )
        candidates.extend(near_zero)
    elif low == 0 < high:
        candidates.append(step)
    elif low < 0 == high:
        candidates.append(-step)

    candidates.extend(
        low + (high - low) * fraction
        for fraction in (0.25, 0.75, 0.125, 0.375, 0.625, 0.875)
    )
    strengths: list[float] = []
    for candidate in candidates:
        strength = _bounded_strength(candidate, low, high, step)
        if strength == 0 or strength < low or strength > high:
            continue
        if strength not in strengths:
            strengths.append(strength)
        if len(strengths) == count:
            break
    return strengths


def _automatic_strengths(
    target: dict[str, Any],
    contract: dict[str, Any],
    protocol: str,
) -> list[float]:
    minimum = float(target["min_strength"])
    maximum = float(target["max_strength"])
    recommended_minimum = float(target["recommended_min_strength"])
    recommended_maximum = float(target["recommended_max_strength"])
    default = float(target["default_strength"])
    step = float(target.get("strength_step", 0.05))
    strength_protocol = contract["strength_protocol"]

    if strength_protocol == "off-default" and protocol == "quick":
        preferred = (default, recommended_maximum, recommended_minimum)
        for candidate in preferred:
            active = _bounded_strength(candidate, minimum, maximum, step)
            if active != 0:
                return [active]
        for candidate in preferred:
            if candidate != 0:
                return [candidate]

    limit = {"quick": 2, "standard": 3, "deep": MAX_STRENGTHS}[protocol]
    outside: list[tuple[float, float]] = []
    if minimum < recommended_minimum:
        outside.append((recommended_minimum - minimum, minimum))
    if maximum > recommended_maximum:
        outside.append((maximum - recommended_maximum, maximum))
    outside = [
        (
            distance,
            _bounded_strength(strength, minimum, maximum, step),
        )
        for distance, strength in outside
        if _bounded_strength(strength, minimum, maximum, step) != 0
    ]
    outside.sort(
        key=lambda item: (item[0], abs(item[1]), item[1]),
        reverse=True,
    )
    extreme_limit = 0 if protocol == "quick" else 1
    if protocol == "deep":
        extreme_limit = 2
    extremes = [strength for _distance, strength in outside[:extreme_limit]]

    recommended_slots = max(1, limit - len(extremes))
    strengths = _range_strengths(
        recommended_minimum,
        recommended_maximum,
        recommended_slots,
        step,
        default,
    )
    for strength in extremes:
        if strength not in strengths:
            strengths.append(strength)
    if len(strengths) < limit:
        for strength in _range_strengths(
            minimum,
            maximum,
            limit,
            step,
            default,
        ):
            if strength not in strengths:
                strengths.append(strength)
            if len(strengths) == limit:
                break
    return sorted(strengths[:limit])


def _strengths(
    value: object,
    target: dict[str, Any],
    contract: dict[str, Any],
    protocol: str,
) -> list[float]:
    automatic = value is None
    if automatic:
        candidates = _automatic_strengths(target, contract, protocol)
    else:
        if not isinstance(value, list) or not 1 <= len(value) <= MAX_STRENGTHS:
            raise InvalidComparisonRequest(
                f"strengths must contain between 1 and {MAX_STRENGTHS} values"
            )
        candidates = []
        for index, raw in enumerate(value):
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise InvalidComparisonRequest(
                    f"strengths[{index}] must be a number"
                )
            if not math.isfinite(raw):
                raise InvalidComparisonRequest(
                    f"strengths[{index}] must be finite"
                )
            candidates.append(float(raw))
    strengths: list[float] = []
    for strength in candidates:
        if (
            strength < float(target["min_strength"])
            or strength > float(target["max_strength"])
        ):
            raise InvalidComparisonRequest(
                f"strength {strength:g} is outside the published range for "
                f"{target['label']}"
            )
        if strength == 0:
            continue
        if strength not in strengths:
            strengths.append(strength)
    if not strengths:
        raise InvalidComparisonRequest(
            "at least one non-zero LoRA strength is required"
        )
    return strengths


def _ordered_unique(values: list[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def _stack_profile(
    targets: list[dict[str, Any]],
) -> tuple[EvaluationProfile, list[EvaluationProfile]]:
    profiles = [
        PROFILES[target["_evaluation_contract"]["profile"]]
        for target in targets
    ]
    if len(profiles) == 1:
        return profiles[0], profiles

    scenario_ids: list[str] = []
    for position in range(max(len(profile.scenario_ids) for profile in profiles)):
        for profile in profiles:
            if position < len(profile.scenario_ids):
                scenario_ids.append(profile.scenario_ids[position])
    unique_scenarios = _ordered_unique(scenario_ids)
    protocols = [
        protocol
        for protocol in ("quick", "standard", "deep")
        if all(protocol in profile.budgets for profile in profiles)
    ]
    budgets: dict[str, int] = {}
    for protocol in protocols:
        if protocol == "quick":
            limit = max(4, len(profiles) * 2)
        elif protocol == "standard":
            limit = max(8, len(profiles) * 4)
        else:
            limit = len(unique_scenarios)
        budgets[protocol] = min(len(unique_scenarios), limit)
    return (
        EvaluationProfile(
            profile_id="stack.composite@1",
            label="LoRA stack interaction",
            native_label="LoRA 叠加交互",
            category="stack",
            effect_mode="stack-interaction",
            scenario_ids=unique_scenarios,
            budgets=budgets,
            coverage_axes=_ordered_unique(
                [
                    axis
                    for profile in profiles
                    for axis in profile.coverage_axes
                ]
            ),
            coverage_pairs=tuple(
                dict.fromkeys(
                    pair
                    for profile in profiles
                    for pair in profile.coverage_pairs
                )
            ),
            target_metrics=_ordered_unique(
                [
                    metric
                    for profile in profiles
                    for metric in profile.target_metrics
                ]
            ),
            invariants=_ordered_unique(
                [
                    invariant
                    for profile in profiles
                    for invariant in profile.invariants
                ]
            ),
            artifact_checks=_ordered_unique(
                [
                    artifact
                    for profile in profiles
                    for artifact in profile.artifact_checks
                ]
            ),
            sampler=profiles[0].sampler,
            scheduler=profiles[0].scheduler,
            steps=max(profile.steps for profile in profiles),
        ),
        profiles,
    )


def _select_stack_scenarios(
    profile: EvaluationProfile,
    member_profiles: list[EvaluationProfile],
    protocol: str,
    *,
    include_sensitive: bool,
    scenario_ids: list[str] | None,
) -> tuple[list[ScenarioSpec], dict[str, Any]]:
    if len(member_profiles) == 1 or scenario_ids is not None:
        selected, coverage = select_scenarios(
            profile,
            protocol,
            include_sensitive=include_sensitive,
            scenario_ids=scenario_ids,
        )
    else:
        member_selections = [
            select_scenarios(
                member,
                protocol,
                include_sensitive=include_sensitive,
            )[0]
            for member in member_profiles
        ]
        ordered: list[ScenarioSpec] = []
        for position in range(max(map(len, member_selections))):
            for selection in member_selections:
                if position >= len(selection):
                    continue
                scenario = selection[position]
                if scenario not in ordered:
                    ordered.append(scenario)
        limit = profile.budgets[protocol]
        selected, coverage = select_scenarios(
            profile,
            protocol,
            include_sensitive=include_sensitive,
            scenario_ids=[
                scenario.scenario_id
                for scenario in ordered[:limit]
            ],
        )
    coverage["member_profiles"] = [
        {
            "id": member.profile_id,
            "scenarios": [
                scenario.scenario_id
                for scenario in selected
                if scenario.scenario_id in member.scenario_ids
            ],
        }
        for member in member_profiles
    ]
    return selected, coverage


def _stack_case_triggers(
    targets: list[dict[str, Any]],
    protocol: str,
    case_index: int,
) -> list[list[str]]:
    limits = {"quick": 1, "standard": 3}
    selections: list[list[str]] = []
    for target in targets:
        contract = target["_evaluation_contract"]
        available = target["trigger_words"]
        strategy = contract["trigger_strategy"]
        if not available or strategy == "none":
            selections.append([])
        elif strategy == "selected-one":
            selections.append([available[0]])
        else:
            limit = min(limits.get(protocol, len(available)), len(available))
            selections.append([available[case_index % limit]])
    return selections


def _variant_slug(label: str) -> str:
    slug = "".join(
        char.lower() if char.isascii() and char.isalnum() else "-"
        for char in label
    )
    return "-".join(part for part in slug.split("-") if part)[:48] or "target"


def _evaluation_cases(
    profile: EvaluationProfile,
    protocol: str,
    selected_scenarios: list[ScenarioSpec],
    *,
    include_sensitive: bool,
    scenario_ids: list[str] | None,
    trigger_strategy: str,
    available_triggers: list[str],
) -> list[tuple[ScenarioSpec, list[str]]]:
    if trigger_strategy != "each-separately" or not available_triggers:
        triggers = (
            [available_triggers[0]]
            if trigger_strategy == "selected-one" and available_triggers
            else []
        )
        return [(scenario, triggers) for scenario in selected_scenarios]

    if scenario_ids is not None:
        return [
            (scenario, [trigger])
            for trigger in available_triggers
            for scenario in selected_scenarios
        ]

    protocol_order = ("quick", "standard", "deep")
    trigger_limits = {
        "quick": 1,
        "standard": min(3, len(available_triggers)),
        "deep": len(available_triggers),
    }
    cases: list[tuple[ScenarioSpec, list[str]]] = []
    seen: set[tuple[str, str]] = set()
    requested_index = protocol_order.index(protocol)
    for level in protocol_order[: requested_index + 1]:
        if level not in profile.budgets:
            continue
        level_scenarios, _coverage = select_scenarios(
            profile,
            level,
            include_sensitive=include_sensitive,
        )
        for trigger in available_triggers[: trigger_limits[level]]:
            for scenario in level_scenarios:
                key = (scenario.scenario_id, trigger)
                if key in seen:
                    continue
                seen.add(key)
                cases.append((scenario, [trigger]))
    return cases


def plan_comparison(
    value: object,
    cfg: WorkflowConfig,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate one request and return a durable plan plus queue submissions."""

    if not isinstance(value, dict):
        raise InvalidComparisonRequest("request body must be a JSON object")
    unknown = set(value) - {
        "name",
        "kind",
        "base_model",
        "target_model",
        "target_loras",
        "protocol",
        "scenario_ids",
        "include_sensitive",
        "sampling_profile",
        "sampler",
        "scheduler",
        "width",
        "height",
        "steps",
        "preview_fingerprint",
    }
    if unknown:
        raise InvalidComparisonRequest(
            f"unknown comparison field: {sorted(unknown)[0]}"
        )
    kind = _text(value.get("kind"), "kind", 20)
    if kind not in {"model", "lora", "benchmark"}:
        raise InvalidComparisonRequest(
            "kind must be model, lora, or benchmark"
        )
    protocol = value.get(
        "protocol",
        "deep" if kind == "benchmark" else "quick",
    )
    if protocol not in {"quick", "standard", "deep"}:
        raise InvalidComparisonRequest(
            "protocol must be quick, standard, or deep"
        )
    include_sensitive = value.get("include_sensitive", False)
    if not isinstance(include_sensitive, bool):
        raise InvalidComparisonRequest("include_sensitive must be a boolean")
    if kind == "benchmark" and not include_sensitive:
        raise InvalidComparisonRequest(
            "the 32-pose benchmark requires include_sensitive=true"
        )
    sampling_profile = value.get("sampling_profile", "canonical")
    if sampling_profile not in SAMPLING_PROFILES:
        raise InvalidComparisonRequest(
            "sampling_profile must be canonical or robustness"
        )
    if kind == "benchmark" and sampling_profile != "canonical":
        raise InvalidComparisonRequest(
            "the 32-pose benchmark requires canonical sampling"
        )
    if kind == "benchmark" and any(
        field in value for field in ("sampler", "scheduler", "steps")
    ):
        raise InvalidComparisonRequest(
            "the 32-pose benchmark uses fixed sampling settings"
        )
    if sampling_profile == "robustness" and (
        "sampler" in value or "scheduler" in value
    ):
        raise InvalidComparisonRequest(
            "sampler and scheduler overrides require canonical sampling"
        )
    models = available_models("diffusion_models", cfg.model_root)
    base_model = value.get("base_model", cfg.dit_model_name)
    if base_model not in models:
        raise InvalidComparisonRequest(
            f"base model {base_model!r} is not installed"
        )

    targets: list[dict[str, Any]] = []
    target_model: str | None = None
    member_profiles: list[EvaluationProfile] = []
    if kind == "model":
        if "target_loras" in value:
            raise InvalidComparisonRequest(
                "target_loras is only valid for LoRA comparisons"
            )
        target_model = _text(value.get("target_model"), "target_model", 255)
        if target_model not in models:
            raise InvalidComparisonRequest(
                f"target model {target_model!r} is not installed"
            )
        if target_model == base_model:
            raise InvalidComparisonRequest(
                "target model must differ from the base model"
            )
        category = "model"
        target_label = target_model
        profile = PROFILES["model.general@1"]
    elif kind == "benchmark":
        if "target_model" in value:
            raise InvalidComparisonRequest(
                "target_model is not valid for benchmark runs"
            )
        if "target_loras" in value:
            raise InvalidComparisonRequest(
                "target_loras is not valid for benchmark runs"
            )
        category = "benchmark"
        target_label = "Chinese woman · 32 poses"
        profile = PROFILES["benchmark.chinese-woman-poses@1"]
    else:
        if "target_model" in value:
            raise InvalidComparisonRequest(
                "target_model is only valid for model comparisons"
            )
        selections = value.get("target_loras")
        if (
            not isinstance(selections, list)
            or not 1 <= len(selections) <= MAX_LORA_STACK
        ):
            raise InvalidComparisonRequest(
                f"target_loras must contain between 1 and "
                f"{MAX_LORA_STACK} LoRAs"
            )
        published = {
            target["id"]: target
            for target in _lora_targets(cfg)
        }
        seen_targets: set[str] = set()
        for index, selection in enumerate(selections):
            if not isinstance(selection, dict):
                raise InvalidComparisonRequest(
                    f"target_loras[{index}] must be an object"
                )
            unknown_selection = set(selection) - {"id", "strength"}
            if unknown_selection:
                raise InvalidComparisonRequest(
                    f"unknown target_loras[{index}] field: "
                    f"{sorted(unknown_selection)[0]}"
                )
            target_id = _text(
                selection.get("id"),
                f"target_loras[{index}].id",
                255,
            )
            if target_id in seen_targets:
                raise InvalidComparisonRequest(
                    f"target_loras contains duplicate LoRA {target_id!r}"
                )
            seen_targets.add(target_id)
            published_target = published.get(target_id)
            if published_target is None:
                raise InvalidComparisonRequest(
                    f"target LoRA {target_id!r} is not published"
                )
            target = dict(published_target)
            if target["sensitive"] and not include_sensitive:
                raise InvalidComparisonRequest(
                    f"{target['label']} requires include_sensitive=true"
                )
            contract = target["_evaluation_contract"]
            if contract["status"] == "invalid":
                raise InvalidComparisonRequest(
                    f"{target['label']} has an invalid evaluation contract: "
                    f"{contract['error']}"
                )
            if contract["status"] == "unprofiled" and protocol != "quick":
                raise InvalidComparisonRequest(
                    "unprofiled LoRAs only support the quick loadability check"
                )
            raw_strength = selection.get("strength")
            if len(selections) > 1 and raw_strength is None:
                raw_strength = target["default_strength"]
            target["_strengths"] = _strengths(
                None if raw_strength is None else [raw_strength],
                target,
                contract,
                protocol,
            )
            targets.append(target)
        profile, member_profiles = _stack_profile(targets)
        if protocol not in profile.budgets:
            raise InvalidComparisonRequest(
                "the selected LoRAs do not share this evaluation protocol"
            )
        category = "stack" if len(targets) > 1 else targets[0]["category"]
        target_label = (
            targets[0]["label"]
            if len(targets) == 1
            else f"{targets[0]['label']} + {len(targets) - 1}"
        )

    raw_scenario_ids = value.get("scenario_ids")
    if kind == "benchmark" and raw_scenario_ids is not None:
        raise InvalidComparisonRequest(
            "the 32-pose benchmark uses its fixed scenario catalog"
        )
    if raw_scenario_ids is None:
        scenario_ids = None
    elif (
        not isinstance(raw_scenario_ids, list)
        or not raw_scenario_ids
        or len(raw_scenario_ids) > MAX_CUSTOM_PROMPTS
        or any(not isinstance(item, str) for item in raw_scenario_ids)
    ):
        raise InvalidComparisonRequest(
            f"scenario_ids must contain between 1 and "
            f"{MAX_CUSTOM_PROMPTS} strings"
        )
    else:
        scenario_ids = raw_scenario_ids
    try:
        if kind == "lora":
            selected_scenarios, coverage = _select_stack_scenarios(
                profile,
                member_profiles,
                protocol,
                include_sensitive=include_sensitive,
                scenario_ids=scenario_ids,
            )
        else:
            selected_scenarios, coverage = select_scenarios(
                profile,
                protocol,
                include_sensitive=include_sensitive,
                scenario_ids=scenario_ids,
            )
    except InvalidEvaluationPlan as exc:
        raise InvalidComparisonRequest(str(exc)) from exc

    primary_contract = (
        targets[0]["_evaluation_contract"]
        if targets
        else None
    )
    sampling_contract = (
        primary_contract.get("sampling", {})
        if primary_contract is not None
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

    name = value.get("name")
    if name is None:
        name = (
            target_label
            if kind == "benchmark"
            else f"{target_label} · {protocol.title()}"
        )
    else:
        name = _text(name, "name", MAX_COMPARISON_NAME)
    run_id = uuid.uuid4().hex
    created_at = _now()
    pairs = (
        ((sampler, scheduler),)
        if sampling_profile == "canonical"
        else SAMPLING_PROFILES["robustness"]
    )
    cases: list[dict[str, Any]] = []
    requests: list[dict[str, Any]] = []
    for target in targets:
        contract = target["_evaluation_contract"]
        if (
            contract["trigger_strategy"]
            in {"selected-one", "each-separately"}
            and target["trigger_policy"] == "required_one"
            and not target["trigger_words"]
        ):
            raise InvalidComparisonRequest(
                f"{target['label']} requires a published trigger"
            )
    required_concepts_by_target: list[list[dict[str, str]]] = []
    for target in targets:
        required_concepts_by_target.append(
            target["_evaluation_contract"].get(
            "prompt_contract",
            {},
            ).get("required_concepts", [])
        )
    if kind != "lora":
        evaluation_cases = [
            (scenario, [])
            for scenario in selected_scenarios
        ]
    elif len(targets) == 1:
        target = targets[0]
        evaluation_cases = [
            (scenario, [triggers])
            for scenario, triggers in _evaluation_cases(
                profile,
                protocol,
                selected_scenarios,
                include_sensitive=include_sensitive,
                scenario_ids=scenario_ids,
                trigger_strategy=target["_evaluation_contract"][
                    "trigger_strategy"
                ],
                available_triggers=target["trigger_words"],
            )
        ]
    else:
        evaluation_cases = [
            (
                scenario,
                _stack_case_triggers(targets, protocol, case_index),
            )
            for case_index, scenario in enumerate(selected_scenarios)
        ]
    scenario_positions = {
        scenario.scenario_id: index
        for index, scenario in enumerate(selected_scenarios)
    }
    covered_triggers: dict[str, list[str]] = {
        target["id"]: []
        for target in targets
    }
    for case_index, (scenario, trigger_groups) in enumerate(evaluation_cases):
        required_concepts: list[dict[str, str]] = []
        seen_concepts: set[tuple[str | None, str | None]] = set()
        for member_profile, concepts in zip(
            member_profiles,
            required_concepts_by_target,
            strict=True,
        ):
            if scenario.scenario_id not in member_profile.scenario_ids:
                continue
            for concept in concepts:
                key = (concept.get("en"), concept.get("zh"))
                if key not in seen_concepts:
                    seen_concepts.add(key)
                    required_concepts.append(concept)
        prompt = scenario_json(
            scenario,
            required_concepts=required_concepts,
        )
        base_prompt = prompt["prompt"]
        flat_triggers = list(
            dict.fromkeys(
                trigger
                for group in trigger_groups
                for trigger in group
            )
        )
        trigger_payload = [
            {
                "lora_id": target["id"],
                "triggers": triggers,
            }
            for target, triggers in zip(
                targets,
                trigger_groups,
                strict=True,
            )
        ]
        if flat_triggers:
            prompt["evaluation_trigger"] = flat_triggers[0]
            prompt["evaluation_triggers"] = trigger_payload
            for target, triggers in zip(
                targets,
                trigger_groups,
                strict=True,
            ):
                for trigger in triggers:
                    if trigger not in covered_triggers[target["id"]]:
                        covered_triggers[target["id"]].append(trigger)
        effective_prompt = ", ".join([*flat_triggers, base_prompt])
        prompt["prompt"] = effective_prompt
        scenario_index = scenario_positions[scenario.scenario_id]
        seed = stable_seed(scenario_index)
        case_sampler, case_scheduler = pairs[scenario_index % len(pairs)]
        variants: list[dict[str, Any]] = []
        specs: list[dict[str, Any]] = [
            {
                "id": "baseline",
                "label": "Baseline",
                "model": base_model,
                "loras": [],
                "active_count": 0,
            },
        ]
        if kind == "model":
            specs.append(
                {
                    "id": "target",
                    "label": target_label,
                    "model": target_model or "",
                    "loras": [],
                    "active_count": 0,
                }
            )
        if kind == "lora" and len(targets) == 1:
            target = targets[0]
            specs.extend(
                {
                    "id": f"strength-{strength:g}",
                    "label": f"{target_label} · {strength:g}",
                    "model": base_model,
                    "loras": [
                        {
                            "name": target["id"],
                            "strength": strength,
                            "triggers": trigger_groups[0],
                        }
                    ],
                    "active_count": 1,
                }
                for strength in target["_strengths"]
            )
        elif kind == "lora":
            for target_index, target in enumerate(targets):
                active_count = target_index + 1
                specs.append(
                    {
                        "id": f"stack-{active_count}",
                        "label": (
                            f"Full stack · {len(targets)} LoRAs"
                            if active_count == len(targets)
                            else f"+ {target['label']}"
                        ),
                        "model": base_model,
                        "loras": [
                            {
                                "name": member["id"],
                                "strength": member["_strengths"][0],
                                "triggers": trigger_groups[member_index],
                            }
                            for member_index, member in enumerate(
                                targets[:active_count]
                            )
                        ],
                        "active_count": active_count,
                    }
                )
        trigger_suffix = (
            f"-{_variant_slug(flat_triggers[0])}"
            if len(targets) <= 1 and flat_triggers
            else ""
        )
        case_id = (
            f"{case_index + 1:02d}-{scenario.scenario_id}{trigger_suffix}"
        )
        for variant_index, spec in enumerate(specs):
            subdir = (
                f"{COMPARISON_OUTPUT_DIRECTORY}/{run_id}/{case_id}/"
                f"{variant_index + 1:02d}-{_variant_slug(spec['label'])}"
            )
            active_count = spec["active_count"]
            active_triggers = {
                trigger
                for group in trigger_groups[:active_count]
                for trigger in group
            }
            inactive_triggers = [
                trigger
                for trigger in flat_triggers
                if trigger not in active_triggers
            ]
            request = {
                "prompt": (
                    ", ".join([*inactive_triggers, base_prompt])
                    if spec["loras"]
                    else effective_prompt
                ),
                "params": {
                    **common_params,
                    "seed": seed,
                    "model": spec["model"],
                    "sampler": case_sampler,
                    "scheduler": case_scheduler,
                    "loras": spec["loras"],
                },
                "enhancement": {"preset": "base-only", "revision": 1},
                "output": {"subdir": subdir, "format": "webp"},
            }
            requests.append(request)
            variants.append(
                {
                    "id": spec["id"],
                    "label": spec["label"],
                    "model": spec["model"],
                    "loras": spec["loras"],
                    "active_lora_count": active_count,
                    "job_id": None,
                }
            )
        trigger_reasons = [
            f"trigger:{target['id']}={trigger}"
            for target, triggers in zip(
                targets,
                trigger_groups,
                strict=True,
            )
            for trigger in triggers
        ]
        cases.append(
            {
                "id": case_id,
                "prompt": prompt,
                "purpose": prompt["purpose"],
                "purpose_zh": prompt["purpose_zh"],
                "checks": prompt["checks"],
                "coverage_reason": coverage["reasons"].get(
                    scenario.scenario_id,
                    [],
                ) + trigger_reasons,
                "trigger": flat_triggers[0] if len(flat_triggers) == 1 else None,
                "triggers": trigger_payload,
                "seed": seed,
                "sampler": case_sampler,
                "scheduler": case_scheduler,
                "variants": variants,
            }
        )
    target_payloads = []
    for target in targets:
        payload = {
            key: item
            for key, item in target.items()
            if key not in {"_evaluation_contract", "_strengths"}
        }
        payload["strengths"] = list(target["_strengths"])
        target_payloads.append(payload)
    trigger_coverage = [
        {
            "lora_id": target["id"],
            "triggers": covered_triggers[target["id"]],
        }
        for target in targets
        if covered_triggers[target["id"]]
    ]
    if trigger_coverage:
        coverage["lora_triggers"] = trigger_coverage
        coverage["trigger_count"] = sum(
            len(item["triggers"])
            for item in trigger_coverage
        )
        if len(targets) == 1:
            coverage["triggers"] = trigger_coverage[0]["triggers"]
    fingerprint = plan_fingerprint(
        {
            "catalog_version": EVALUATION_CATALOG_VERSION,
            "profile": profile.as_json(),
            "evaluation_contracts": [
                target["_evaluation_contract"]
                for target in targets
            ],
            "protocol": protocol,
            "base_model": base_model,
            "target_model": target_model,
            "target_loras": [
                {
                    "id": target["id"],
                    "source_sha256": target.get("source_sha256"),
                    "strengths": target["_strengths"],
                }
                for target in targets
            ],
            "sampling_profile": sampling_profile,
            "width": width,
            "height": height,
            "steps": steps,
            "cases": [
                {
                    "scenario": case["prompt"]["id"],
                    "components": case["prompt"]["components"],
                    "effective_prompt": case["prompt"]["prompt"],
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
    )
    expected_fingerprint = value.get("preview_fingerprint")
    if (
        expected_fingerprint is not None
        and expected_fingerprint != fingerprint
    ):
        raise InvalidComparisonRequest(
            "the evaluation catalog changed after preview; preview it again"
        )
    render_count = sum(len(case["variants"]) for case in cases)
    return (
        {
            "schema": COMPARISON_STORE_VERSION,
            "id": run_id,
            "name": name,
            "kind": kind,
            "category": category,
            "suite": protocol,
            "protocol": protocol,
            "catalog_version": EVALUATION_CATALOG_VERSION,
            "profile": profile.as_json(),
            "effect_mode": (
                "stack-interaction"
                if len(targets) > 1
                else primary_contract["effect_mode"]
                if primary_contract is not None
                else profile.effect_mode
            ),
            "coverage": coverage,
            "fingerprint": fingerprint,
            "base_model": base_model,
            "target_model": target_model,
            "target_loras": target_payloads,
            "include_sensitive": include_sensitive,
            "sampling_profile": sampling_profile,
            "width": width,
            "height": height,
            "steps": steps,
            "render_count": render_count,
            "pixel_count": render_count * width * height,
            "created_at": created_at,
            "cases": cases,
        },
        requests,
    )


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
    target_loras = run.get("target_loras")
    if not isinstance(target_loras, list):
        legacy_target = run.get("target_lora")
        target_loras = [legacy_target] if isinstance(legacy_target, dict) else []
    summary = {
        key: run[key]
        for key in (
            "id",
            "name",
            "kind",
            "category",
            "suite",
            "base_model",
            "target_model",
            "include_sensitive",
            "sampling_profile",
            "width",
            "height",
            "steps",
            "created_at",
        )
    }
    summary["target_loras"] = target_loras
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
