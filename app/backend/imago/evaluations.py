"""Versioned, profile-driven scenarios for controlled comparisons."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .backends.registry import known_samplers, known_schedulers
from .limits import MAX_SAMPLING_STEPS
from .evaluation_catalog import (
    BLUEPRINTS,
    COMPONENTS,
    EFFECT_MODES,
    EVALUATION_PROTOCOLS,
    EVALUATION_SIDECAR,
    EVALUATION_SIDECAR_SCHEMA,
    EvaluationProfile,
    InvalidEvaluationContract,
    InvalidEvaluationPlan,
    PROFILES,
    SCENARIOS,
    STABLE_SEEDS,
    STRENGTH_PROTOCOLS,
    ScenarioSpec,
    TRIGGER_STRATEGIES,
)


def profile_json(profile: EvaluationProfile) -> dict[str, Any]:
    """A profile as the Studio and comparison plans publish it, with the
    scenarios a quick run recommends."""
    recommended, _coverage = select_scenarios(
        profile,
        "quick",
        include_sensitive=True,
    )
    return {
        "id": profile.profile_id,
        "label": profile.label,
        "native_label": profile.native_label,
        "description": profile.description,
        "native_description": profile.native_description,
        "category": profile.category,
        "effect_mode": profile.effect_mode,
        "protocols": list(profile.budgets),
        "supports_sensitive": any(
            SCENARIOS[scenario_id].sensitive
            for scenario_id in profile.scenario_ids
        ),
        "requires_sensitive": all(
            SCENARIOS[scenario_id].sensitive
            for scenario_id in profile.scenario_ids
        ),
        "target_metrics": list(profile.target_metrics),
        "invariants": list(profile.invariants),
        "artifact_checks": list(profile.artifact_checks),
        "scenario_ids": list(profile.scenario_ids),
        "recommended_scenario_ids": [
            scenario.scenario_id for scenario in recommended
        ],
        "protocol_anchors": {
            protocol: list(scenarios)
            for protocol, scenarios in profile.protocol_anchors.items()
        },
    }


def compile_scenario(scenario: ScenarioSpec) -> str:
    """Compile one typed scenario into deterministic natural prompt clauses."""

    blueprint = BLUEPRINTS.get(scenario.blueprint)
    if blueprint is None:
        raise InvalidEvaluationPlan(
            f"unknown scenario blueprint {scenario.blueprint!r}"
        )
    unknown_slots = set(scenario.components) - set(blueprint.slots)
    missing_slots = set(blueprint.required_slots) - set(scenario.components)
    if unknown_slots or missing_slots:
        raise InvalidEvaluationPlan(
            f"scenario {scenario.scenario_id!r} does not satisfy "
            f"blueprint {scenario.blueprint!r}"
        )
    clauses: list[str] = []
    for slot in blueprint.slots:
        component_id = scenario.components.get(slot)
        if component_id is None:
            continue
        component = COMPONENTS.get(component_id)
        if component is None or component.slot != slot:
            raise InvalidEvaluationPlan(
                f"invalid {slot} component {component_id!r}"
            )
        clauses.append(component.text(scenario.locale))
    separator = "，" if scenario.locale == "zh" else ", "
    prompt = separator.join(clauses)
    return f"{prompt}。" if scenario.locale == "zh" else prompt


def scenario_json(
    scenario: ScenarioSpec,
    *,
    required_concepts: Iterable[dict[str, str]] = (),
) -> dict[str, Any]:
    prompt = compile_scenario(scenario)
    concepts: list[str] = []
    for concept in required_concepts:
        text = concept.get(scenario.locale)
        if text:
            concepts.append(text.strip())
    if concepts:
        separator = "，" if scenario.locale == "zh" else ", "
        prompt = separator.join([*concepts, prompt])
    return {
        "id": scenario.scenario_id,
        "label": scenario.label,
        "native_label": scenario.native_label,
        "prompt": prompt,
        "language": scenario.locale,
        "people": scenario.attributes["people"],
        "shot": scenario.attributes["shot"],
        "framing": scenario.attributes["framing"],
        "era": scenario.attributes["era"],
        "wardrobe": scenario.attributes["wardrobe"],
        "time": scenario.attributes["time"],
        "scene": scenario.attributes["scene"],
        "occasion": scenario.attributes["occasion"],
        "viewpoint": scenario.attributes["viewpoint"],
        "intensity": scenario.attributes["intensity"],
        "sensitive": scenario.sensitive,
        "blueprint": scenario.blueprint,
        "components": dict(scenario.components),
        "attributes": dict(scenario.attributes),
        "purpose": scenario.purpose,
        "purpose_zh": scenario.purpose_zh,
        "checks": list(scenario.checks),
    }


def _feature_pairs(
    scenario: ScenarioSpec,
    pairs: Iterable[tuple[str, str]],
) -> set[tuple[str, str, str, str]]:
    return {
        (first, scenario.attributes[first], second, scenario.attributes[second])
        for first, second in pairs
        if first in scenario.attributes and second in scenario.attributes
    }


def select_scenarios(
    profile: EvaluationProfile,
    protocol: str,
    *,
    include_sensitive: bool,
    scenario_ids: Iterable[str] | None = None,
) -> tuple[list[ScenarioSpec], dict[str, Any]]:
    """Select a deterministic nested set maximizing declared coverage."""

    if protocol not in profile.budgets:
        raise InvalidEvaluationPlan(
            f"{profile.label} does not support the {protocol} protocol"
        )
    explicit = scenario_ids is not None
    if explicit:
        candidate_ids = tuple(scenario_ids)
        if not candidate_ids:
            raise InvalidEvaluationPlan("at least one scenario is required")
        if len(set(candidate_ids)) != len(candidate_ids):
            raise InvalidEvaluationPlan(
                "scenario ids must not contain duplicates"
            )
        unknown = set(candidate_ids) - set(profile.scenario_ids)
        if unknown:
            raise InvalidEvaluationPlan(
                f"scenario {sorted(unknown)[0]!r} is not valid for "
                f"{profile.label}"
            )
    else:
        candidate_ids = profile.scenario_ids
    candidates: list[ScenarioSpec] = []
    for scenario_id in candidate_ids:
        scenario = SCENARIOS.get(scenario_id)
        if scenario is None:
            raise InvalidEvaluationPlan(f"unknown scenario {scenario_id!r}")
        if scenario.sensitive and not include_sensitive:
            if explicit:
                raise InvalidEvaluationPlan(
                    f"scenario {scenario_id!r} requires "
                    "include_sensitive=true"
                )
            continue
        candidates.append(scenario)
    if not candidates:
        raise InvalidEvaluationPlan(
            "this profile requires sensitive evaluation permission"
        )

    def choose(limit: int, level: str) -> list[ScenarioSpec]:
        level_index = EVALUATION_PROTOCOLS.index(level)
        anchor_ids = {
            scenario_id
            for anchor_level in EVALUATION_PROTOCOLS[: level_index + 1]
            for scenario_id in profile.protocol_anchors.get(anchor_level, ())
        }
        chosen = [
            scenario
            for scenario in candidates
            if scenario.scenario_id in anchor_ids
        ]
        if len(chosen) > limit:
            raise InvalidEvaluationPlan(
                f"{profile.label} declares more anchors than its {level} budget"
            )
        seen_values: set[tuple[str, str]] = set()
        seen_pairs: set[tuple[str, str, str, str]] = set()
        for scenario in chosen:
            seen_values.update(
                (axis, scenario.attributes[axis])
                for axis in profile.coverage_axes
                if axis in scenario.attributes
            )
            seen_pairs.update(
                _feature_pairs(scenario, profile.coverage_pairs)
            )
        remaining = [
            scenario for scenario in candidates if scenario not in chosen
        ]
        while remaining and len(chosen) < limit:
            ranked: list[tuple[int, int, ScenarioSpec]] = []
            for index, scenario in enumerate(remaining):
                values = {
                    (axis, scenario.attributes[axis])
                    for axis in profile.coverage_axes
                    if axis in scenario.attributes
                }
                pairs = _feature_pairs(scenario, profile.coverage_pairs)
                score = (
                    len(values - seen_values) * 10
                    + len(pairs - seen_pairs) * 4
                )
                ranked.append((score, -index, scenario))
            _score, _priority, winner = max(
                ranked,
                key=lambda item: (item[0], item[1]),
            )
            chosen.append(winner)
            remaining.remove(winner)
            seen_values.update(
                (axis, winner.attributes[axis])
                for axis in profile.coverage_axes
                if axis in winner.attributes
            )
            seen_pairs.update(
                _feature_pairs(winner, profile.coverage_pairs)
            )
        return chosen

    if explicit:
        selected = list(candidates)
    else:
        selected = []
        protocol_order = ("quick", "standard", "deep")
        requested_index = protocol_order.index(protocol)
        for level in protocol_order[: requested_index + 1]:
            budget = profile.budgets.get(level)
            if budget is None:
                continue
            level_selection = choose(budget, level)
            selected.extend(
                scenario
                for scenario in level_selection
                if scenario not in selected
            )

    seen_values: set[tuple[str, str]] = set()
    seen_pairs: set[tuple[str, str, str, str]] = set()
    reasons: dict[str, list[str]] = {}
    for scenario in selected:
        values = {
            (axis, scenario.attributes[axis])
            for axis in profile.coverage_axes
            if axis in scenario.attributes
        }
        pairs = _feature_pairs(scenario, profile.coverage_pairs)
        new_values = values - seen_values
        new_pairs = pairs - seen_pairs
        reasons[scenario.scenario_id] = [
            *(f"{axis}={value}" for axis, value in sorted(new_values)),
            *(
                f"{first}={first_value} × {second}={second_value}"
                for first, first_value, second, second_value in sorted(new_pairs)
            ),
        ]
        seen_values.update(values)
        seen_pairs.update(pairs)

    coverage = {
        "axes": {
            axis: sorted(
                {
                    scenario.attributes[axis]
                    for scenario in selected
                    if axis in scenario.attributes
                }
            )
            for axis in profile.coverage_axes
        },
        "pair_count": len(seen_pairs),
        "reasons": reasons,
    }
    return selected, coverage


def stable_seed(index: int) -> int:
    return STABLE_SEEDS[index % len(STABLE_SEEDS)]


def plan_fingerprint(payload: dict[str, Any]) -> str:
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


_CONTRACT_FIELDS = {
    "profile",
    "effect_mode",
    "trigger_strategy",
    "strength_protocol",
    "target_axis",
    "polarity",
    "prompt_contract",
    "applicability",
    "sampling",
}


def _object(value: object, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise InvalidEvaluationContract(f"{field} must be an object")
    return value


def _contract(
    value: dict[str, Any],
    field: str,
) -> dict[str, Any]:
    unknown = set(value) - _CONTRACT_FIELDS
    if unknown:
        raise InvalidEvaluationContract(
            f"{field} contains unsupported field {sorted(unknown)[0]!r}"
        )
    profile_id = value.get("profile")
    if not isinstance(profile_id, str) or profile_id not in PROFILES:
        raise InvalidEvaluationContract(
            f"{field}.profile must reference a supported profile"
        )
    profile = PROFILES[profile_id]
    effect_mode = value.get("effect_mode", profile.effect_mode)
    if effect_mode not in EFFECT_MODES:
        raise InvalidEvaluationContract(
            f"{field}.effect_mode is not supported"
        )
    trigger_strategy = value.get("trigger_strategy", "selected-one")
    if trigger_strategy not in TRIGGER_STRATEGIES:
        raise InvalidEvaluationContract(
            f"{field}.trigger_strategy is not supported"
        )
    strength_protocol = value.get(
        "strength_protocol",
        (
            "recommended-endpoints"
            if effect_mode == "bidirectional-control"
            else "off-default"
        ),
    )
    if strength_protocol not in STRENGTH_PROTOCOLS:
        raise InvalidEvaluationContract(
            f"{field}.strength_protocol is not supported"
        )
    prompt_contract = value.get("prompt_contract", {})
    if not isinstance(prompt_contract, dict):
        raise InvalidEvaluationContract(
            f"{field}.prompt_contract must be an object"
        )
    required_concepts = prompt_contract.get("required_concepts", [])
    if (
        not isinstance(required_concepts, list)
        or any(
            not isinstance(item, dict)
            or not item
            or set(item) - {"en", "zh"}
            or any(
                not isinstance(text, str) or not text.strip()
                for text in item.values()
            )
            for item in required_concepts
        )
    ):
        raise InvalidEvaluationContract(
            f"{field}.prompt_contract.required_concepts is invalid"
        )
    contract_sampling = value.get("sampling", {})
    if not isinstance(contract_sampling, dict):
        raise InvalidEvaluationContract(f"{field}.sampling must be an object")
    unknown_sampling = set(contract_sampling) - {
        "sampler",
        "scheduler",
        "steps",
    }
    if unknown_sampling:
        raise InvalidEvaluationContract(
            f"{field}.sampling contains unsupported field "
            f"{sorted(unknown_sampling)[0]!r}"
        )
    sampler = contract_sampling.get("sampler")
    if "sampler" in contract_sampling and (
        not isinstance(sampler, str)
        or sampler not in known_samplers()
    ):
        raise InvalidEvaluationContract(
            f"{field}.sampling.sampler is not supported"
        )
    scheduler = contract_sampling.get("scheduler")
    if "scheduler" in contract_sampling and (
        not isinstance(scheduler, str)
        or scheduler not in known_schedulers()
    ):
        raise InvalidEvaluationContract(
            f"{field}.sampling.scheduler is not supported"
        )
    steps = contract_sampling.get("steps")
    if "steps" in contract_sampling and (
        isinstance(steps, bool)
        or not isinstance(steps, int)
        or not 1 <= steps <= MAX_SAMPLING_STEPS
    ):
        raise InvalidEvaluationContract(
            f"{field}.sampling.steps must be between 1 and {MAX_SAMPLING_STEPS}"
        )
    return {
        **value,
        "profile": profile_id,
        "effect_mode": effect_mode,
        "trigger_strategy": trigger_strategy,
        "strength_protocol": strength_protocol,
        "prompt_contract": {
            **prompt_contract,
            "required_concepts": required_concepts,
        },
        "sampling": contract_sampling,
    }


def _collection_directories(
    model_root: str | Path,
) -> dict[str, Path]:
    lora_root = Path(model_root).expanduser() / "loras"
    directories: dict[str, Path] = {}
    if not lora_root.is_dir():
        return directories
    for family_dir in sorted(lora_root.iterdir()):
        if not family_dir.is_dir() or family_dir.name.startswith((".", "_")):
            continue
        for directory in sorted(family_dir.iterdir()):
            manifest = directory / ".imago-collection.json"
            if not directory.is_dir() or directory.name.startswith((".", "_")) or not manifest.is_file():
                continue
            try:
                value = json.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            collection_id = value.get("id") if isinstance(value, dict) else None
            if isinstance(collection_id, str):
                directories[collection_id] = directory
    return directories


def load_evaluation_contracts(
    model_root: str | Path,
    collections: Iterable[dict[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Load evaluation sidecars without affecting normal LoRA discovery."""

    directories = _collection_directories(model_root)
    resolved: dict[tuple[str, str], dict[str, Any]] = {}
    for collection in collections:
        collection_id = collection["id"]
        item_ids = {item["id"] for item in collection["items"]}
        directory = directories.get(collection_id)
        sidecar = (
            directory / EVALUATION_SIDECAR
            if directory is not None
            else None
        )
        if sidecar is None or not sidecar.is_file():
            for item_id in item_ids:
                resolved[(collection_id, item_id)] = {
                    "status": "unprofiled",
                    "profile": "generic.loadability@1",
                    "effect_mode": "induce",
                    "trigger_strategy": "selected-one",
                    "strength_protocol": "off-default",
                    "prompt_contract": {"required_concepts": []},
                    "sampling": {},
                }
            continue
        try:
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            root = _object(data, str(sidecar))
            if set(root) - {"schema", "collection", "defaults", "items"}:
                raise InvalidEvaluationContract(
                    f"{sidecar} contains unsupported fields"
                )
            if root.get("schema") != EVALUATION_SIDECAR_SCHEMA:
                raise InvalidEvaluationContract(
                    f"{sidecar}.schema must be {EVALUATION_SIDECAR_SCHEMA}"
                )
            if root.get("collection") != collection_id:
                raise InvalidEvaluationContract(
                    f"{sidecar}.collection must match {collection_id!r}"
                )
            defaults = _object(root.get("defaults", {}), f"{sidecar}.defaults")
            rows = root.get("items", [])
            if not isinstance(rows, list):
                raise InvalidEvaluationContract(
                    f"{sidecar}.items must be an array"
                )
            overrides: dict[str, dict[str, Any]] = {}
            for index, raw in enumerate(rows):
                row = _object(raw, f"{sidecar}.items[{index}]")
                item_id = row.get("id")
                if not isinstance(item_id, str) or item_id not in item_ids:
                    raise InvalidEvaluationContract(
                        f"{sidecar}.items[{index}].id is not published"
                    )
                if item_id in overrides:
                    raise InvalidEvaluationContract(
                        f"{sidecar}.items[{index}].id is duplicated"
                    )
                overrides[item_id] = {
                    key: value for key, value in row.items() if key != "id"
                }
            for item_id in item_ids:
                merged = {**defaults, **overrides.get(item_id, {})}
                if not merged:
                    resolved[(collection_id, item_id)] = {
                        "status": "unprofiled",
                        "profile": "generic.loadability@1",
                        "effect_mode": "induce",
                        "trigger_strategy": "selected-one",
                        "strength_protocol": "off-default",
                        "prompt_contract": {"required_concepts": []},
                        "sampling": {},
                    }
                    continue
                resolved[(collection_id, item_id)] = {
                    "status": "profiled",
                    **_contract(
                        merged,
                        f"{sidecar}:{item_id}",
                    ),
                }
        except (OSError, ValueError) as exc:
            message = str(exc)
            for item_id in item_ids:
                resolved[(collection_id, item_id)] = {
                    "status": "invalid",
                    "error": message,
                }
    return resolved


def evaluation_json(contract: dict[str, Any]) -> dict[str, Any]:
    if contract["status"] == "invalid":
        return dict(contract)
    profile = PROFILES[contract["profile"]]
    return {
        "status": contract["status"],
        "profile": profile_json(profile),
        "effect_mode": contract["effect_mode"],
        "trigger_strategy": contract["trigger_strategy"],
        "strength_protocol": contract["strength_protocol"],
        "target_axis": contract.get("target_axis"),
        "polarity": contract.get("polarity", {}),
        "prompt_contract": contract.get("prompt_contract", {}),
        "applicability": contract.get("applicability", {}),
        "sampling": contract.get("sampling", {}),
    }
