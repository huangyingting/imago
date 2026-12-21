"""Persistent template-matrix and LoRA strength-sweep plans."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import uuid
from dataclasses import dataclass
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
from .loaders import available_krea2_lora_collections, available_krea2_models
from .output_paths import COMPARISON_OUTPUT_DIRECTORY

if TYPE_CHECKING:
    from .workflow import WorkflowConfig

COMPARISON_STORE_VERSION = 2
READABLE_COMPARISON_STORE_VERSIONS = frozenset({1, 2})
COMPARISON_REVIEW_VERSION = 1
MAX_COMPARISON_RUNS = 200
MAX_COMPARISON_NAME = 80
MAX_CUSTOM_PROMPTS = 32
MAX_LORA_STACK = 4
MAX_COMPARISON_CONFIGURATIONS = 8
MAX_COMPARISON_RENDERS = 64
MAX_COMPARISON_PIXELS = 128 * 1024 * 1024
MAX_SWEEP_STRENGTHS = 12
MAX_SWEEP_BATCHES = 4
MAX_SUITE_SEED_BATCHES = 4
MAX_REVIEW_CASE_NOTE = 2_000
MAX_REVIEW_NOTE = 4_000
COMPARISON_DEFECT_TAGS = frozenset(
    {
        "anatomy",
        "artifacts",
        "composition",
        "content-loss",
        "identity",
        "lighting",
        "prompt-adherence",
        "style",
        "texture",
        "trigger-leakage",
        "wardrobe",
        "other",
    }
)
COMPARISON_HARD_FAILURE_DEFECT_TAGS = frozenset(
    {
        "anatomy",
        "artifacts",
        "content-loss",
        "identity",
        "prompt-adherence",
        "trigger-leakage",
    }
)
SAMPLING_PROFILES = {
    "canonical": (),
    "robustness": (
        ("euler", "beta"),
        ("heunpp2", "simple"),
        ("exp_heun_2_x0", "sgm_uniform"),
        ("dpmpp_sde_gpu", "simple"),
    ),
}
SAMPLING_PRESETS = (
    {
        "id": "best-1mp",
        "label": "Best at 1 MP",
        "native_label": "1 MP 最佳",
        "description": (
            "Natural skin, a solid face, stable geometry, and balanced light."
        ),
        "native_description": "皮肤自然、面部稳定、结构可靠，光线均衡。",
        "sampler": "heunpp2",
        "scheduler": "simple",
        "size": 1024,
    },
    {
        "id": "best-2mp-base",
        "label": "Best 2 MP base / quality-speed balance",
        "native_label": "2 MP 基础最佳 / 质量速度最均衡",
        "description": (
            "Clean anatomy, realistic skin, coherent geometry, and controlled "
            "reflections, with near-leading quality at substantially lower "
            "LoRA render time."
        ),
        "native_description": (
            "人体结构干净、皮肤真实、几何稳定、反射受控，叠加 LoRA 时兼顾高画质和速度。"
        ),
        "sampler": "euler",
        "scheduler": "beta",
        "size": 2048,
    },
    {
        "id": "best-with-loras",
        "label": "Best with LoRAs",
        "native_label": "叠加 LoRA 最佳",
        "description": (
            "Strong natural detail in hair, skin, hands, eyes, clothing, and "
            "hard surfaces."
        ),
        "native_description": "头发、皮肤、手、眼睛、服装和硬质表面的细节最自然。",
        "sampler": "exp_heun_2_x0",
        "scheduler": "sgm_uniform",
        "size": 2048,
    },
    {
        "id": "cleanest",
        "label": "Cleanest result",
        "native_label": "画面最干净",
        "description": (
            "A polished result with very few artifacts and strong fine detail."
        ),
        "native_description": "伪影很少，画面干净精致，同时保留良好细节。",
        "sampler": "dpmpp_sde_gpu",
        "scheduler": "simple",
        "size": 2048,
    },
    {
        "id": "fastest-acceptable",
        "label": "Fastest acceptable option",
        "native_label": "最快实用组合",
        "description": (
            "A softer but clean and stable result when generation time matters."
        ),
        "native_description": "细节稍柔和，但速度优先时仍能保持干净、稳定。",
        "sampler": "er_sde",
        "scheduler": "beta",
        "size": 2048,
    },
)


class InvalidComparisonRequest(ValueError):
    """A comparison request cannot produce a valid paired evaluation."""


class ComparisonNotFoundError(KeyError):
    """A requested comparison run does not exist."""


class ComparisonReviewConflictError(RuntimeError):
    """A comparison review was updated by another writer."""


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
    collections = available_krea2_lora_collections(cfg.model_root)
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
        "models": available_krea2_models(cfg.model_root),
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
            "max_configurations": MAX_COMPARISON_CONFIGURATIONS,
            "max_renders": MAX_COMPARISON_RENDERS,
            "max_pixels": MAX_COMPARISON_PIXELS,
            "max_sweep_strengths": MAX_SWEEP_STRENGTHS,
            "max_sweep_batches": MAX_SWEEP_BATCHES,
            "max_suite_seed_batches": MAX_SUITE_SEED_BATCHES,
        },
        "review": {
            "schema": COMPARISON_REVIEW_VERSION,
            "decisions": ["a", "b", "same"],
            "overall": ["candidate", "hold", "reject"],
            "defect_tags": sorted(COMPARISON_DEFECT_TAGS),
            "hard_failure_defect_tags": sorted(
                COMPARISON_HARD_FAILURE_DEFECT_TAGS
            ),
            "max_case_note": MAX_REVIEW_CASE_NOTE,
            "max_note": MAX_REVIEW_NOTE,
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
        "sampling_presets": [
            dict(preset)
            for preset in SAMPLING_PRESETS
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


def _sweep_activation_strength(target: dict[str, Any]) -> float:
    minimum = float(target["min_strength"])
    maximum = float(target["max_strength"])
    for field in (
        "default_strength",
        "recommended_min_strength",
        "recommended_max_strength",
        "min_strength",
        "max_strength",
    ):
        strength = float(target[field])
        if strength != 0 and minimum <= strength <= maximum:
            return strength
    raise InvalidComparisonRequest(
        f"{target['label']} has no published non-zero strength to sweep"
    )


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


def _seed_batches(
    value: object,
    *,
    maximum: int,
) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 1 <= value <= maximum
    ):
        raise InvalidComparisonRequest(
            f"seed_batches must be between 1 and {maximum}"
        )
    return value


def _prompt_with_required_concepts(
    prompt: dict[str, Any],
    targets: list[dict[str, Any]],
    *,
    scenario: ScenarioSpec | None,
) -> dict[str, Any]:
    concepts: dict[
        tuple[str | None, str | None],
        dict[str, Any],
    ] = {}
    for target in targets:
        contract = target["_evaluation_contract"]
        member_profile = PROFILES.get(contract.get("profile"))
        if (
            scenario is not None
            and (
                member_profile is None
                or scenario.scenario_id not in member_profile.scenario_ids
            )
        ):
            continue
        for concept in contract.get("prompt_contract", {}).get(
            "required_concepts",
            [],
        ):
            key = (concept.get("en"), concept.get("zh"))
            entry = concepts.setdefault(
                key,
                {
                    **concept,
                    "lora_ids": [],
                },
            )
            entry["lora_ids"].append(target["id"])

    if not concepts:
        resolved = dict(prompt)
        resolved["evaluation_concepts"] = []
        return resolved

    required = [
        {
            key: value
            for key, value in concept.items()
            if key in {"en", "zh"}
        }
        for concept in concepts.values()
    ]
    if scenario is not None:
        resolved = scenario_json(
            scenario,
            required_concepts=required,
        )
    else:
        resolved = dict(prompt)
        localized = [
            concept.get(resolved["language"])
            for concept in required
            if concept.get(resolved["language"])
        ]
        separator = "，" if resolved["language"] == "zh" else ", "
        resolved["prompt"] = separator.join(
            [*localized, resolved["prompt"]]
        )
    resolved["evaluation_concepts"] = [
        text
        for concept in required
        if (text := concept.get(resolved["language"]))
    ]
    return resolved


def _prepend_triggers(prompt: str, triggers: list[str]) -> str:
    resolved = ", ".join([*triggers, prompt])
    if len(resolved) > MAX_PROMPT_CHARS:
        raise InvalidComparisonRequest(
            f"effective prompt must be at most {MAX_PROMPT_CHARS} characters"
        )
    return resolved


def _configuration_difference(
    base_model: str,
    base_stack: list[dict[str, Any]],
    target_model: str,
    target_stack: list[dict[str, Any]],
) -> dict[str, Any]:
    variables: list[dict[str, Any]] = []
    if base_model != target_model:
        variables.append(
            {
                "kind": "model",
                "label": "Checkpoint",
                "baseline": base_model,
                "candidate": target_model,
            }
        )
    base_ids = [target["id"] for target in base_stack]
    target_ids = [target["id"] for target in target_stack]
    base_by_id = {target["id"]: target for target in base_stack}
    target_by_id = {target["id"]: target for target in target_stack}
    base_membership = set(base_ids)
    target_membership = set(target_ids)
    for target_id in base_ids:
        if target_id in target_membership:
            continue
        variables.append(
            {
                "kind": "lora-removed",
                "label": f"Remove {target_id}",
                "lora_id": target_id,
                "baseline": {
                    "id": target_id,
                    "position": base_ids.index(target_id) + 1,
                    "strength": base_by_id[target_id]["_fixed_strength"],
                },
                "candidate": None,
            }
        )
    for target_id in target_ids:
        if target_id in base_membership:
            continue
        variables.append(
            {
                "kind": "lora-added",
                "label": f"Add {target_id}",
                "lora_id": target_id,
                "baseline": None,
                "candidate": {
                    "id": target_id,
                    "position": target_ids.index(target_id) + 1,
                    "strength": target_by_id[target_id]["_fixed_strength"],
                },
            }
        )
    shared_membership = base_membership & target_membership
    base_shared_order = [
        target_id for target_id in base_ids
        if target_id in shared_membership
    ]
    target_shared_order = [
        target_id for target_id in target_ids
        if target_id in shared_membership
    ]
    if base_shared_order != target_shared_order:
        variables.append(
            {
                "kind": "lora-order",
                "label": "LoRA order",
                "baseline": base_shared_order,
                "candidate": target_shared_order,
            }
        )
    base_strengths = {
        target["id"]: target["_fixed_strength"]
        for target in base_stack
    }
    target_strengths = {
        target["id"]: target["_fixed_strength"]
        for target in target_stack
    }
    for target_id in sorted(shared_membership):
        if base_strengths[target_id] != target_strengths[target_id]:
            variables.append(
                {
                    "kind": "lora-strength",
                    "label": f"{target_id} strength",
                    "lora_id": target_id,
                    "baseline": base_strengths[target_id],
                    "candidate": target_strengths[target_id],
                }
            )
    count = len(variables)
    return {
        "status": (
            "none"
            if count == 0
            else "single"
            if count == 1
            else "multiple"
        ),
        "count": count,
        "variables": variables,
    }


def _assign_review_pairs(
    cases: list[dict[str, Any]],
    *,
    kind: str,
    sweep_mode: str,
    fingerprint: str,
) -> None:
    if kind == "suite":
        for case in cases:
            variant_ids = [
                variant["id"]
                for variant in case.get("variants", [])
                if isinstance(variant, dict)
                and isinstance(variant.get("id"), str)
            ]
            order = sorted(
                variant_ids,
                key=lambda variant_id: hashlib.sha256(
                    f"{fingerprint}:{case['id']}:{variant_id}".encode()
                ).digest(),
            )
            case["review_order"] = order
            if len(order) == 2:
                case["review_pair"] = {
                    "a_variant_id": order[0],
                    "b_variant_id": order[1],
                }
        return
    elif sweep_mode == "trigger-isolation":
        pair = ("lora-on-no-trigger", "lora-on-with-trigger")
        reference = "lora-off"
    else:
        return
    for case in cases:
        order = pair
        digest = hashlib.sha256(
            f"{fingerprint}:{case['id']}".encode()
        ).digest()
        if digest[0] & 1:
            order = (pair[1], pair[0])
        case["review_pair"] = {
            "a_variant_id": order[0],
            "b_variant_id": order[1],
            **(
                {"reference_variant_id": reference}
                if reference is not None
                else {}
            ),
        }


def _resolve_comparison_sampling(kind: Any, profile: Any, sweep_target: Any, value: Any) -> tuple[str, str, str, Any, Any, Any, dict[str, Any]]:
    """Sampling profile, sampler/scheduler, canvas, steps, and the shared job params."""
    sampling_profile = value.get("sampling_profile", "canonical")
    if sampling_profile not in SAMPLING_PROFILES:
        raise InvalidComparisonRequest(
            "sampling_profile must be canonical or robustness"
        )
    if kind == "sweep" and sampling_profile != "canonical":
        raise InvalidComparisonRequest(
            "sweeps require canonical sampling"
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
        "performance_mode": "standard",
        "variation_mode": "stable",
        "steps": steps,
        "negative_prompt": "",
        "negative_guidance_strength": 0,
        "negative_guidance_steps": 5,
        "cfg": 1,
        "anatomy_review": False,
    }
    return sampling_profile, sampler, scheduler, width, height, steps, common_params


@dataclass(frozen=True)
class _ComparisonSelection:
    """What a comparison request selects, before cases are planned."""

    kind: str
    include_sensitive: bool
    suite_configurations: list[dict[str, Any]]
    base_model: str
    base_stack: list[dict[str, Any]]
    selected_scenarios: list[ScenarioSpec]
    prompt_payload: dict[str, Any] | None
    sweep_target: dict[str, Any] | None
    sweep_strengths: list[float]
    sweep_mode: str
    trigger_strength: float | None
    trigger_word: str | None
    seed_batches: int
    strict_attribution: bool
    target_model: str | None
    target_stack: list[dict[str, Any]]
    scenario_ids: list[str] | None
    sweep_scenario: ScenarioSpec | None
    coverage: dict[str, Any]
    profile: Any
    protocol: str
    name_default: str
    all_targets: list[dict[str, Any]]


def _parse_comparison_selection(
    value: dict[str, Any],
    cfg: WorkflowConfig,
) -> _ComparisonSelection:
    """Validate a comparison request and resolve what it compares: models,
    LoRA stacks, sweep or suite configurations, scenarios, and protocol."""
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
        {
            "configurations",
            "target_model",
            "target_loras",
            "template_id",
            "protocol",
            "scenario_ids",
            "seed_batches",
            "strict_attribution",
        }
        if kind == "suite"
        else {
            "sweep_lora",
            "sweep_mode",
            "prompt",
            "scenario_ids",
            "strength_start",
            "strength_end",
            "strength_step",
            "trigger_strength",
            "trigger_word",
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

    models = available_krea2_models(cfg.model_root)
    published = {target["id"]: target for target in _lora_targets(cfg)}
    raw_configurations = (
        value.get("configurations")
        if kind == "suite"
        else None
    )
    suite_configurations: list[dict[str, Any]] = []
    if raw_configurations is not None:
        suite_configurations = _explicit_configurations(
            value,
            raw_configurations,
            models,
            published,
            include_sensitive=include_sensitive,
        )
        base_model = suite_configurations[0]["model"]
        base_stack = suite_configurations[0]["stack"]
    else:
        suite_configurations = []
        base_model = value.get("base_model", cfg.dit_model_name)
        if base_model not in models:
            raise InvalidComparisonRequest(
                f"base model {base_model!r} is not installed"
            )
        base_stack = _fixed_lora_stack(
            value.get("base_loras"),
            "base_loras",
            published,
            include_sensitive=include_sensitive,
        )

    fields: dict[str, Any] = {
        "suite_configurations": suite_configurations,
        "selected_scenarios": [],
        "prompt_payload": None,
        "sweep_target": None,
        "sweep_strengths": [],
        "sweep_mode": "strength",
        "trigger_strength": None,
        "trigger_word": None,
        "seed_batches": 1,
        "strict_attribution": False,
        "target_model": None,
        "target_stack": [],
        "scenario_ids": None,
        "sweep_scenario": None,
    }
    if kind == "suite":
        fields.update(
            _suite_selection(
                value,
                models,
                published,
                include_sensitive=include_sensitive,
                base_model=base_model,
                base_stack=base_stack,
                suite_configurations=suite_configurations,
            )
        )
    else:
        fields.update(
            _sweep_selection(
                value,
                published,
                include_sensitive=include_sensitive,
                base_stack=base_stack,
            )
        )
    suite_configurations = fields["suite_configurations"]
    target_stack = fields["target_stack"]
    sweep_target = fields["sweep_target"]
    all_targets: list[dict[str, Any]] = []
    configured_stacks = (
        [
            configuration["stack"]
            for configuration in suite_configurations
        ]
        if kind == "suite"
        else [base_stack, target_stack]
    )
    for stack in configured_stacks:
        for target in stack:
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
    return _ComparisonSelection(
        kind=kind,
        include_sensitive=include_sensitive,
        base_model=base_model,
        base_stack=base_stack,
        all_targets=all_targets,
        **fields,
    )


def _explicit_configurations(
    value: dict[str, Any],
    raw_configurations: Any,
    models: Any,
    published: dict[str, dict[str, Any]],
    *,
    include_sensitive: bool,
) -> list[dict[str, Any]]:
    """Validate a suite's explicit ``configurations`` list (configuration A first)."""
    suite_configurations: list[dict[str, Any]] = []
    conflicting = {
        "base_model",
        "base_loras",
        "target_model",
        "target_loras",
    } & set(value)
    if conflicting:
        raise InvalidComparisonRequest(
            "configurations cannot be combined with legacy field "
            f"{sorted(conflicting)[0]}"
        )
    if (
        not isinstance(raw_configurations, list)
        or not raw_configurations
        or len(raw_configurations) > MAX_COMPARISON_CONFIGURATIONS
    ):
        raise InvalidComparisonRequest(
            "configurations must contain between 1 and "
            f"{MAX_COMPARISON_CONFIGURATIONS} configurations"
        )
    signatures: set[tuple[str, tuple[tuple[str, float], ...]]] = set()
    for index, raw_configuration in enumerate(raw_configurations):
        field = f"configurations[{index}]"
        if not isinstance(raw_configuration, dict):
            raise InvalidComparisonRequest(f"{field} must be an object")
        unknown_configuration = set(raw_configuration) - {
            "model",
            "loras",
        }
        if unknown_configuration:
            raise InvalidComparisonRequest(
                f"unknown {field} field: "
                f"{sorted(unknown_configuration)[0]}"
            )
        model = _text(
            raw_configuration.get("model"),
            f"{field}.model",
            255,
        )
        if model not in models:
            raise InvalidComparisonRequest(
                f"{field} model {model!r} is not installed"
            )
        stack = _fixed_lora_stack(
            raw_configuration.get("loras"),
            f"{field}.loras",
            published,
            include_sensitive=include_sensitive,
        )
        signature = (
            model,
            tuple(
                (target["id"], target["_fixed_strength"])
                for target in stack
            ),
        )
        if signature in signatures:
            raise InvalidComparisonRequest(
                "configurations must not contain duplicate configurations"
            )
        signatures.add(signature)
        suite_configurations.append(
            {
                "id": f"configuration-{chr(ord('a') + index)}",
                "model": model,
                "stack": stack,
            }
        )
    return suite_configurations


def _suite_selection(
    value: dict[str, Any],
    models: Any,
    published: dict[str, dict[str, Any]],
    *,
    include_sensitive: bool,
    base_model: str,
    base_stack: list[dict[str, Any]],
    suite_configurations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Selection fields of a template-matrix suite: configurations, template
    scenarios, and seed batches. Legacy requests name a base and a target."""
    scenario_ids: list[str] | None = None
    strict_attribution = value.get("strict_attribution", False)
    if not isinstance(strict_attribution, bool):
        raise InvalidComparisonRequest(
            "strict_attribution must be a boolean"
        )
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
    if not suite_configurations:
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
        suite_configurations = [
            {
                "id": "baseline",
                "model": base_model,
                "stack": base_stack,
            },
            {
                "id": "candidate",
                "model": target_model,
                "stack": target_stack,
            },
        ]
    else:
        target_model = (
            suite_configurations[1]["model"]
            if len(suite_configurations) > 1
            else None
        )
        target_stack = (
            suite_configurations[1]["stack"]
            if len(suite_configurations) > 1
            else []
        )
    if strict_attribution and len(suite_configurations) < 2:
        raise InvalidComparisonRequest(
            "strict_attribution requires at least two configurations"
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
    seed_batches = _seed_batches(
        value.get("seed_batches", 1),
        maximum=MAX_SUITE_SEED_BATCHES,
    )
    coverage["axes"]["seed_batch"] = [
        str(index + 1) for index in range(seed_batches)
    ]
    configuration_labels = [
        _configuration_label(
            configuration["model"],
            configuration["stack"],
        )
        for configuration in suite_configurations
    ]
    name_default = (
        f"{configuration_labels[0]} · template matrix"
        if len(configuration_labels) == 1
        else " vs ".join(configuration_labels)
        if len(configuration_labels) <= 3
        else (
            f"{configuration_labels[0]} vs "
            f"{len(configuration_labels) - 1} alternatives"
        )
    )
    return {
        "suite_configurations": suite_configurations,
        "strict_attribution": strict_attribution,
        "profile": profile,
        "protocol": protocol,
        "target_model": target_model,
        "target_stack": target_stack,
        "scenario_ids": scenario_ids,
        "selected_scenarios": selected_scenarios,
        "coverage": coverage,
        "seed_batches": seed_batches,
        "name_default": name_default,
    }


def _sweep_selection(
    value: dict[str, Any],
    published: dict[str, dict[str, Any]],
    *,
    include_sensitive: bool,
    base_stack: list[dict[str, Any]],
) -> dict[str, Any]:
    """Selection fields of a single-LoRA sweep: strength schedule or trigger
    isolation, over one prompt or scenario."""
    trigger_strength: float | None = None
    trigger_word: str | None = None
    profile = PROFILES["sweep.lora-strength@1"]
    protocol = "quick"
    sweep_mode = value.get("sweep_mode", "strength")
    if (
        not isinstance(sweep_mode, str)
        or sweep_mode not in {"strength", "trigger-isolation"}
    ):
        raise InvalidComparisonRequest(
            "sweep_mode must be strength or trigger-isolation"
        )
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
        [
            {
                "id": sweep_lora_id,
                "strength": _sweep_activation_strength(
                    sweep_target_source,
                ),
            }
        ],
        "sweep_lora",
        published,
        include_sensitive=include_sensitive,
    )[0]
    if any(target["id"] == sweep_lora_id for target in base_stack):
        raise InvalidComparisonRequest(
            "the swept LoRA must not also appear in the fixed stack"
        )
    seed_batches = _seed_batches(
        value.get("seed_batches", 1),
        maximum=MAX_SWEEP_BATCHES,
    )
    if sweep_mode == "strength":
        if "trigger_strength" in value or "trigger_word" in value:
            raise InvalidComparisonRequest(
                "trigger fields require sweep_mode=trigger-isolation"
            )
        sweep_strengths = _sweep_strength_schedule(value, sweep_target)
    else:
        trigger_strength, trigger_word = _trigger_isolation(value, sweep_target)
        sweep_strengths = [0.0, trigger_strength]
    prompt_payload, scenario_ids, sweep_scenario = _sweep_prompt(
        value,
        include_sensitive=include_sensitive,
    )
    coverage = {
        "axes": {
            (
                "strength"
                if sweep_mode == "strength"
                else "trigger_state"
            ): (
                [f"{strength:g}" for strength in sweep_strengths]
                if sweep_mode == "strength"
                else ["off", "on-no-trigger", "on-with-trigger"]
            ),
            "seed_batch": [
                str(index + 1) for index in range(seed_batches)
            ],
        },
        "pair_count": 0,
        "reasons": {},
    }
    name_default = (
        f"{sweep_target['label']} · strength sweep"
        if sweep_mode == "strength"
        else f"{sweep_target['label']} · trigger isolation"
    )
    return {
        "profile": profile,
        "protocol": protocol,
        "sweep_mode": sweep_mode,
        "sweep_target": sweep_target,
        "seed_batches": seed_batches,
        "sweep_strengths": sweep_strengths,
        "trigger_strength": trigger_strength,
        "trigger_word": trigger_word,
        "prompt_payload": prompt_payload,
        "scenario_ids": scenario_ids,
        "sweep_scenario": sweep_scenario,
        "coverage": coverage,
        "name_default": name_default,
    }


def _trigger_isolation(
    value: dict[str, Any],
    sweep_target: dict[str, Any],
) -> tuple[float, str]:
    """The fixed strength and trigger word a trigger-isolation sweep toggles."""
    if any(
        field in value
        for field in (
            "strength_start",
            "strength_end",
            "strength_step",
        )
    ):
        raise InvalidComparisonRequest(
            "strength schedule fields cannot be used with "
            "trigger-isolation"
        )
    raw_strength = value.get(
        "trigger_strength",
        sweep_target["default_strength"],
    )
    if (
        isinstance(raw_strength, bool)
        or not isinstance(raw_strength, (int, float))
        or not math.isfinite(raw_strength)
    ):
        raise InvalidComparisonRequest(
            "trigger_strength must be a finite number"
        )
    trigger_strength = float(raw_strength)
    if (
        trigger_strength == 0
        or trigger_strength < float(sweep_target["min_strength"])
        or trigger_strength > float(sweep_target["max_strength"])
    ):
        raise InvalidComparisonRequest(
            "trigger_strength is outside the published non-zero "
            f"range for {sweep_target['label']}"
        )
    available_triggers = sweep_target["trigger_words"]
    if (
        not available_triggers
        or sweep_target["_evaluation_contract"]["trigger_strategy"]
        == "none"
    ):
        raise InvalidComparisonRequest(
            f"{sweep_target['label']} has no trigger to isolate"
        )
    raw_trigger = value.get("trigger_word", available_triggers[0])
    trigger_word = _text(raw_trigger, "trigger_word", 255)
    if trigger_word not in available_triggers:
        raise InvalidComparisonRequest(
            "trigger_word must be one of the swept LoRA's "
            "published triggers"
        )
    return trigger_strength, trigger_word


def _sweep_prompt(
    value: dict[str, Any],
    *,
    include_sensitive: bool,
) -> tuple[dict[str, Any], list[str] | None, ScenarioSpec | None]:
    """A sweep renders one custom prompt or exactly one published scenario."""
    scenario_ids: list[str] | None = None
    sweep_scenario: ScenarioSpec | None = None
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
                "sweeps require exactly one scenario id"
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
        sweep_scenario = scenario
    else:
        prompt_payload = _custom_prompt_json(
            _text(raw_prompt, "prompt", MAX_PROMPT_CHARS)
        )
    return prompt_payload, scenario_ids, sweep_scenario


def _plan_comparison_cases(
    common_params: dict[str, Any],
    pairs: Any,
    run_id: str,
    selection: _ComparisonSelection,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Expand the selection into review cases and the job requests that render them."""
    cases: list[dict[str, Any]] = []
    requests: list[dict[str, Any]] = []
    case_sources: list[
        tuple[
            dict[str, Any],
            int,
            ScenarioSpec | None,
            int,
            int,
        ]
    ]
    if selection.kind == "suite":
        case_sources = [
            (
                scenario_json(scenario),
                scenario_index + batch_index * len(selection.selected_scenarios),
                scenario,
                scenario_index,
                batch_index,
            )
            for batch_index in range(selection.seed_batches)
            for scenario_index, scenario in enumerate(selection.selected_scenarios)
        ]
    else:
        assert selection.prompt_payload is not None
        case_sources = [
            (dict(selection.prompt_payload), index, selection.sweep_scenario, 0, index)
            for index in range(selection.seed_batches)
        ]

    for case_index, (
        prompt,
        seed_index,
        scenario,
        scenario_index,
        batch_index,
    ) in enumerate(case_sources):
        trigger_index = scenario_index if selection.kind == "suite" else 0
        triggers_by_target = {
            target["id"]: _target_triggers(target, trigger_index)
            for target in selection.all_targets
        }
        prompt = _prompt_with_required_concepts(
            prompt,
            selection.all_targets,
            scenario=scenario,
        )
        base_prompt = prompt["prompt"]
        common_targets = (
            [
                target
                for target in selection.all_targets
                if target["id"] != selection.sweep_target["id"]
            ]
            if selection.sweep_mode == "trigger-isolation"
            and selection.sweep_target is not None
            else selection.all_targets
        )
        flat_triggers = list(
            dict.fromkeys(
                trigger
                for target in common_targets
                for trigger in triggers_by_target[target["id"]]
            )
        )
        prompt["prompt"] = _prepend_triggers(base_prompt, flat_triggers)
        prompt["evaluation_triggers"] = [
            {
                "lora_id": target["id"],
                "triggers": triggers_by_target[target["id"]],
            }
            for target in common_targets
            if triggers_by_target[target["id"]]
        ]
        seed = stable_seed(seed_index)
        case_sampler, case_scheduler = pairs[seed_index % len(pairs)]
        if selection.kind == "suite":
            assert scenario is not None
            specs = [
                {
                    "id": configuration["id"],
                    "label": _configuration_label(
                        configuration["model"],
                        configuration["stack"],
                    ),
                    "model": configuration["model"],
                    "stack": configuration["stack"],
                }
                for configuration in selection.suite_configurations
            ]
            base_case_id = (
                f"{scenario_index + 1:02d}-{scenario.scenario_id}"
            )
            case_id = (
                base_case_id
                if batch_index == 0
                else f"{base_case_id}-seed-{batch_index + 1:02d}"
            )
        else:
            assert selection.sweep_target is not None
            if selection.sweep_mode == "strength":
                specs = []
                for strength in selection.sweep_strengths:
                    sweep_member = dict(selection.sweep_target)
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
                                else f"{selection.sweep_target['label']} · {strength:g}"
                            ),
                            "model": selection.base_model,
                            "stack": (
                                list(selection.base_stack)
                                if strength == 0
                                else [*selection.base_stack, sweep_member]
                            ),
                        }
                    )
            else:
                assert selection.trigger_strength is not None
                assert selection.trigger_word is not None
                if selection.trigger_word.casefold() in prompt["prompt"].casefold():
                    raise InvalidComparisonRequest(
                        "the selected prompt or fixed LoRA triggers already "
                        "contain the isolated trigger"
                    )
                sweep_member = dict(selection.sweep_target)
                sweep_member["_fixed_strength"] = selection.trigger_strength
                with_trigger = _prepend_triggers(
                    prompt["prompt"],
                    [selection.trigger_word],
                )
                specs = [
                    {
                        "id": "lora-off",
                        "label": "LoRA off",
                        "model": selection.base_model,
                        "stack": list(selection.base_stack),
                        "prompt": prompt["prompt"],
                    },
                    {
                        "id": "lora-on-no-trigger",
                        "label": "LoRA on · no trigger",
                        "model": selection.base_model,
                        "stack": [*selection.base_stack, sweep_member],
                        "prompt": prompt["prompt"],
                    },
                    {
                        "id": "lora-on-with-trigger",
                        "label": "LoRA on · with trigger",
                        "model": selection.base_model,
                        "stack": [*selection.base_stack, sweep_member],
                        "prompt": with_trigger,
                    },
                ]
            case_id = f"batch-{case_index + 1:02d}"

        variants: list[dict[str, Any]] = []
        for variant_index, spec in enumerate(specs):
            request_loras = _stack_request_loras(
                spec["stack"],
            )
            request_prompt = spec.get("prompt", prompt["prompt"])
            trigger_omissions = [
                target["id"]
                for target in spec["stack"]
                if target["trigger_policy"] == "required_one"
                and (
                    (
                        triggers_by_target.get(target["id"])
                        and all(
                            trigger.casefold() in request_prompt.casefold()
                            for trigger in triggers_by_target[target["id"]]
                        )
                    )
                    or (
                        selection.sweep_mode == "trigger-isolation"
                        and spec["id"] in {
                            "lora-on-no-trigger",
                            "lora-on-with-trigger",
                        }
                        and selection.sweep_target is not None
                        and target["id"] == selection.sweep_target["id"]
                    )
                )
            ]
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
                    **(
                        {
                            "_comparison_required_trigger_omissions":
                                trigger_omissions
                        }
                        if trigger_omissions
                        else {}
                    ),
                }
            )
            variants.append(
                {
                    "id": spec["id"],
                    "label": spec["label"],
                    "model": spec["model"],
                    "loras": request_loras,
                    "active_lora_count": len(request_loras),
                    "effective_prompt": request_prompt,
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
                "coverage_reason": selection.coverage["reasons"].get(
                    prompt["id"],
                    [],
                ),
                "trigger": (
                    flat_triggers[0] if len(flat_triggers) == 1 else None
                ),
                "triggers": prompt["evaluation_triggers"],
                **(
                    {
                        "isolation_trigger": {
                            "lora_id": selection.sweep_target["id"],
                            "trigger": selection.trigger_word,
                        }
                    }
                    if selection.sweep_mode == "trigger-isolation"
                    and selection.sweep_target is not None
                    else {}
                ),
                "seed": seed,
                **(
                    {
                        "scenario_id": scenario.scenario_id,
                        "seed_batch": batch_index + 1,
                    }
                    if scenario is not None
                    else {"seed_batch": batch_index + 1}
                ),
                "sampler": case_sampler,
                "scheduler": case_scheduler,
                "variants": variants,
            }
        )
    return cases, requests


def _comparison_differences(
    selection: _ComparisonSelection,
    configuration_payloads: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """How each alternative differs from configuration A, plus attribution warnings."""
    differences: list[dict[str, Any]] = []
    if selection.kind == "suite":
        for configuration, configuration_payload in zip(
            selection.suite_configurations[1:],
            configuration_payloads[1:],
            strict=True,
        ):
            differences.append(
                {
                    "configuration_id": configuration["id"],
                    "configuration_label": configuration_payload["label"],
                    **_configuration_difference(
                        selection.base_model,
                        selection.base_stack,
                        configuration["model"],
                        configuration["stack"],
                    ),
                }
            )
        difference = (
            {
                "status": "none",
                "count": 0,
                "variables": [],
            }
            if not differences
            else {
                key: differences[0][key]
                for key in ("status", "count", "variables")
            }
        )
        if selection.strict_attribution and any(
            item["count"] != 1 for item in differences
        ):
            raise InvalidComparisonRequest(
                "strict_attribution requires exactly one pixel-affecting "
                "configuration difference for every alternative"
            )
    elif selection.sweep_mode == "trigger-isolation":
        difference = {
            "status": "single",
            "count": 1,
            "variables": [
                {
                    "kind": "trigger-isolation",
                    "label": "LoRA trigger",
                    "lora_id": selection.sweep_target["id"],
                    "trigger": selection.trigger_word,
                },
            ],
        }
    else:
        difference = {
            "status": "single",
            "count": 1,
            "variables": [
                {
                    "kind": "lora-strength",
                    "label": "LoRA strength",
                    "lora_id": selection.sweep_target["id"],
                }
            ],
        }
    warnings = (
        [
            {
                "code": "multiple_pixel_variables",
                "message": (
                    "one or more alternatives change more than one "
                    "pixel-affecting configuration variable from "
                    "configuration A"
                ),
            }
        ]
        if any(item["status"] == "multiple" for item in differences)
        or (
            selection.kind != "suite"
            and difference["status"] == "multiple"
        )
        else []
    )
    return differences, difference, warnings


def _plan_unified_comparison(
    value: dict[str, Any],
    cfg: WorkflowConfig,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    selection = _parse_comparison_selection(value, cfg)

    sampling_profile, sampler, scheduler, width, height, steps, common_params = _resolve_comparison_sampling(selection.kind, selection.profile, selection.sweep_target, value)
    try:
        JobParameters.from_json(
            {
                **common_params,
                "seed": 0,
                "model": selection.base_model,
                "sampler": sampler,
                "scheduler": scheduler,
                "loras": [],
            }
        )
    except InvalidJobRequest as exc:
        raise InvalidComparisonRequest(str(exc)) from exc

    name = (
        selection.name_default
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
    cases, requests = _plan_comparison_cases(common_params, pairs, run_id, selection)

    render_count = sum(len(case["variants"]) for case in cases)
    pixel_count = _enforce_resource_limits(
        render_count,
        int(width),
        int(height),
    )
    configuration_payloads = (
        [
            {
                "id": configuration["id"],
                "label": _configuration_label(
                    configuration["model"],
                    configuration["stack"],
                ),
                "model": configuration["model"],
                "loras": [
                    _target_payload(target, [target["_fixed_strength"]])
                    for target in configuration["stack"]
                ],
            }
            for configuration in selection.suite_configurations
        ]
        if selection.kind == "suite"
        else []
    )
    base_payloads = (
        configuration_payloads[0]["loras"]
        if selection.kind == "suite"
        else [
            _target_payload(target, [target["_fixed_strength"]])
            for target in selection.base_stack
        ]
    )
    target_payloads = (
        configuration_payloads[1]["loras"]
        if selection.kind == "suite" and len(configuration_payloads) > 1
        else []
        if selection.kind == "suite"
        else [_target_payload(selection.sweep_target, selection.sweep_strengths[1:])]
    )
    differences, difference, warnings = _comparison_differences(selection, configuration_payloads)
    fingerprint_payload = {
        "catalog_version": EVALUATION_CATALOG_VERSION,
        "kind": selection.kind,
        "sweep_mode": selection.sweep_mode if selection.kind == "sweep" else None,
        **(
            {"strict_attribution": True}
            if selection.kind == "suite" and selection.strict_attribution
            else {}
        ),
        "seed_batches": selection.seed_batches,
        "profile": selection.profile.as_json(),
        "protocol": selection.protocol,
        "evaluation_contracts": [
            target["_evaluation_contract"]
            for target in selection.all_targets
        ],
        "base_model": selection.base_model,
        "target_model": selection.target_model,
        "configurations": [
            {
                "id": configuration["id"],
                "model": configuration["model"],
                "loras": [
                    {
                        "id": target["id"],
                        "source_sha256": target.get("source_sha256"),
                        "strength": target["_fixed_strength"],
                    }
                    for target in configuration["stack"]
                ],
            }
            for configuration in selection.suite_configurations
        ],
        "base_loras": [
            {
                "id": target["id"],
                "source_sha256": target.get("source_sha256"),
                "strength": target["_fixed_strength"],
            }
            for target in selection.base_stack
        ],
        "target_loras": (
            [
                {
                    "id": target["id"],
                    "source_sha256": target.get("source_sha256"),
                    "strengths": target_payload["strengths"],
                }
                for target, target_payload in zip(
                    selection.target_stack,
                    target_payloads,
                    strict=True,
                )
            ]
            if selection.kind == "suite"
            else [
                {
                    "id": selection.sweep_target["id"],
                    "source_sha256": selection.sweep_target.get("source_sha256"),
                    "strengths": target_payloads[0]["strengths"],
                }
            ]
        ),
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
                        "prompt": variant["effective_prompt"],
                    }
                    for variant in case["variants"]
                ],
            }
            for case in cases
        ],
    }
    fingerprint = plan_fingerprint(fingerprint_payload)
    _assign_review_pairs(
        cases,
        kind=selection.kind,
        sweep_mode=selection.sweep_mode,
        fingerprint=fingerprint,
    )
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
        "kind": selection.kind,
        "category": selection.kind,
        "suite": selection.protocol,
        "protocol": selection.protocol,
        "catalog_version": EVALUATION_CATALOG_VERSION,
        "profile": selection.profile.as_json(),
        "effect_mode": selection.profile.effect_mode,
        "difference": difference,
        "differences": differences,
        "warnings": warnings,
        "coverage": selection.coverage,
        "fingerprint": fingerprint,
        "base_model": selection.base_model,
        "base_loras": base_payloads,
        "target_model": selection.target_model,
        "target_loras": target_payloads,
        "configurations": configuration_payloads,
        "include_sensitive": selection.include_sensitive,
        "sampling_profile": sampling_profile,
        "width": width,
        "height": height,
        "steps": steps,
        "render_count": render_count,
        "pixel_count": pixel_count,
        "created_at": created_at,
        "cases": cases,
    }
    if selection.kind == "suite":
        plan["template_id"] = selection.profile.profile_id
        plan["seed_batches"] = selection.seed_batches
        plan["strict_attribution"] = selection.strict_attribution
    else:
        sweep_payload = {
            "mode": selection.sweep_mode,
            "lora_id": selection.sweep_target["id"],
            "strengths": selection.sweep_strengths,
            "seed_batches": selection.seed_batches,
            "prompt_source": (
                "scenario" if selection.scenario_ids is not None else "custom"
            ),
            "scenario_id": selection.scenario_ids[0] if selection.scenario_ids else None,
            "prompt": (
                None
                if selection.scenario_ids is not None
                else selection.prompt_payload["prompt"]
            ),
        }
        if selection.sweep_mode == "strength":
            sweep_payload.update(
                {
                    "strength_start": float(
                        value.get(
                            "strength_start",
                            selection.sweep_target["recommended_min_strength"],
                        )
                    ),
                    "strength_end": float(
                        value.get(
                            "strength_end",
                            selection.sweep_target["recommended_max_strength"],
                        )
                    ),
                    "strength_step": float(
                        value.get(
                            "strength_step",
                            selection.sweep_target["strength_step"],
                        )
                    ),
                }
            )
        else:
            sweep_payload.update(
                {
                    "trigger_strength": selection.trigger_strength,
                    "trigger_word": selection.trigger_word,
                }
            )
        plan["sweep"] = sweep_payload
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


def normalize_comparison_run(run: dict[str, Any]) -> dict[str, Any]:
    """Fill additive defaults without rewriting a retained run."""

    normalized = json.loads(json.dumps(run))
    normalized.setdefault("warnings", [])
    if normalized.get("kind") == "suite":
        normalized.setdefault("seed_batches", 1)
        normalized.setdefault("strict_attribution", False)
        if (
            "configurations" not in normalized
            and isinstance(normalized.get("base_model"), str)
        ):
            configurations = [
                {
                    "id": "baseline",
                    "label": _configuration_label(
                        normalized["base_model"],
                        normalized.get("base_loras", []),
                    ),
                    "model": normalized["base_model"],
                    "loras": normalized.get("base_loras", []),
                }
            ]
            if normalized.get("target_model") is not None:
                configurations.append(
                    {
                        "id": "candidate",
                        "label": _configuration_label(
                            normalized["target_model"],
                            normalized.get("target_loras", []),
                        ),
                        "model": normalized["target_model"],
                        "loras": normalized.get("target_loras", []),
                    }
                )
            normalized["configurations"] = configurations
        if (
            "differences" not in normalized
            and normalized.get("target_model") is not None
            and isinstance(normalized.get("difference"), dict)
        ):
            candidate = normalized["configurations"][1]
            normalized["differences"] = [
                {
                    "configuration_id": candidate["id"],
                    "configuration_label": candidate["label"],
                    **normalized["difference"],
                }
            ]
        normalized.setdefault("differences", [])
    sweep = normalized.get("sweep")
    if isinstance(sweep, dict):
        sweep.setdefault("mode", "strength")
    if (
        normalized.get("fingerprint")
        and isinstance(normalized.get("cases"), list)
        and not any(
            isinstance(case, dict)
            and (
                "review_pair" in case
                or "review_order" in case
            )
            for case in normalized["cases"]
        )
    ):
        _assign_review_pairs(
            normalized["cases"],
            kind=str(normalized.get("kind", "")),
            sweep_mode=(
                str(sweep.get("mode", "strength"))
                if isinstance(sweep, dict)
                else "strength"
            ),
            fingerprint=normalized["fingerprint"],
        )
    return normalized


def empty_comparison_review(run_id: str) -> dict[str, Any]:
    return {
        "schema": COMPARISON_REVIEW_VERSION,
        "run_id": run_id,
        "revision": 0,
        "updated_at": "",
        "blind": False,
        "cases": {},
        "overall": None,
        "notes": "",
    }


def comparison_review_summary(
    review: dict[str, Any],
    case_count: int,
) -> dict[str, Any]:
    cases = review.get("cases", {})
    if not isinstance(cases, dict):
        cases = {}
    reviewed = 0
    completed = 0
    decision_counts = {"a": 0, "b": 0, "same": 0}
    defect_counts: dict[str, int] = {}
    defect_case_count = 0
    hard_failure_count = 0
    hard_failure_case_count = 0
    for item in cases.values():
        if not isinstance(item, dict):
            continue
        decision = item.get("decision")
        preferred = item.get("preferred_variant_id")
        raw_defects = item.get("defects", {})
        defects = raw_defects if isinstance(raw_defects, dict) else {}
        has_defects = False
        has_hard_failure = False
        for tags in defects.values():
            if not isinstance(tags, list):
                continue
            for tag in tags:
                if not isinstance(tag, str):
                    continue
                has_defects = True
                defect_counts[tag] = defect_counts.get(tag, 0) + 1
                if tag in COMPARISON_HARD_FAILURE_DEFECT_TAGS:
                    hard_failure_count += 1
                    has_hard_failure = True
        if has_defects:
            defect_case_count += 1
        if has_hard_failure:
            hard_failure_case_count += 1
        if decision in decision_counts:
            decision_counts[decision] += 1
        if decision is not None or preferred is not None:
            completed += 1
        if (
            decision is not None
            or preferred is not None
            or has_defects
            or bool(item.get("notes"))
        ):
            reviewed += 1
    return {
        "reviewed_cases": reviewed,
        "unreviewed_cases": max(case_count - reviewed, 0),
        "completed_cases": completed,
        "remaining_cases": max(case_count - completed, 0),
        "total_cases": case_count,
        "decision_counts": decision_counts,
        "defect_count": sum(defect_counts.values()),
        "defect_case_count": defect_case_count,
        "defect_counts": dict(sorted(defect_counts.items())),
        "hard_failure_count": hard_failure_count,
        "hard_failure_case_count": hard_failure_case_count,
        "hard_failure_defect_tags": sorted(
            COMPARISON_HARD_FAILURE_DEFECT_TAGS
        ),
        "overall": review.get("overall"),
        "updated_at": review.get("updated_at"),
        "revision": review.get("revision", 0),
    }


def _review_text(value: object, field: str, maximum: int) -> str:
    if not isinstance(value, str):
        raise InvalidComparisonRequest(f"{field} must be a string")
    if len(value) > maximum:
        raise InvalidComparisonRequest(
            f"{field} must be at most {maximum} characters"
        )
    return value


def _validated_review(
    run: dict[str, Any],
    value: object,
    *,
    revision: int,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise InvalidComparisonRequest("review must be a JSON object")
    allowed = {
        "expected_revision",
        "blind",
        "cases",
        "overall",
        "notes",
    }
    unknown = set(value) - allowed
    if unknown:
        raise InvalidComparisonRequest(
            f"unknown review field: {sorted(unknown)[0]}"
        )
    blind = value.get("blind", True)
    if not isinstance(blind, bool):
        raise InvalidComparisonRequest("blind must be a boolean")
    overall = value.get("overall")
    if (
        overall is not None
        and (
            not isinstance(overall, str)
            or overall not in {"candidate", "hold", "reject"}
        )
    ):
        raise InvalidComparisonRequest(
            "overall must be candidate, hold, reject, or null"
        )
    raw_cases = value.get("cases", {})
    if not isinstance(raw_cases, dict):
        raise InvalidComparisonRequest("cases must be an object")
    run_cases = {
        case["id"]: case
        for case in run.get("cases", [])
        if isinstance(case, dict) and isinstance(case.get("id"), str)
    }
    unknown_cases = set(raw_cases) - set(run_cases)
    if unknown_cases:
        raise InvalidComparisonRequest(
            f"unknown review case: {sorted(unknown_cases)[0]}"
        )
    cases: dict[str, Any] = {}
    for case_id, raw_case in raw_cases.items():
        if not isinstance(raw_case, dict):
            raise InvalidComparisonRequest(
                f"cases.{case_id} must be an object"
            )
        case_allowed = {
            "decision",
            "preferred_variant_id",
            "defects",
            "notes",
        }
        unknown_case = set(raw_case) - case_allowed
        if unknown_case:
            raise InvalidComparisonRequest(
                f"unknown cases.{case_id} field: {sorted(unknown_case)[0]}"
            )
        decision = raw_case.get("decision")
        if (
            decision is not None
            and (
                not isinstance(decision, str)
                or decision not in {"a", "b", "same"}
            )
        ):
            raise InvalidComparisonRequest(
                f"cases.{case_id}.decision must be a, b, same, or null"
            )
        has_review_pair = "review_pair" in run_cases[case_id]
        if decision is not None and not has_review_pair:
            raise InvalidComparisonRequest(
                f"cases.{case_id}.decision must be null without a review pair"
            )
        variants = {
            variant["id"]
            for variant in run_cases[case_id].get("variants", [])
            if isinstance(variant, dict)
            and isinstance(variant.get("id"), str)
        }
        preferred = raw_case.get("preferred_variant_id")
        if preferred is not None and not isinstance(preferred, str):
            raise InvalidComparisonRequest(
                f"cases.{case_id}.preferred_variant_id must be a string "
                "or null"
            )
        if preferred is not None and has_review_pair:
            raise InvalidComparisonRequest(
                f"cases.{case_id}.preferred_variant_id must be null "
                "for a paired review"
            )
        if preferred is not None and preferred not in variants:
            raise InvalidComparisonRequest(
                f"cases.{case_id}.preferred_variant_id is not a case variant"
            )
        raw_defects = raw_case.get("defects", {})
        if not isinstance(raw_defects, dict):
            raise InvalidComparisonRequest(
                f"cases.{case_id}.defects must be an object"
            )
        if set(raw_defects) - variants:
            raise InvalidComparisonRequest(
                f"cases.{case_id}.defects references an unknown variant"
            )
        defects: dict[str, list[str]] = {}
        for variant_id, tags in raw_defects.items():
            if (
                not isinstance(tags, list)
                or any(
                    not isinstance(tag, str)
                    or tag not in COMPARISON_DEFECT_TAGS
                    for tag in tags
                )
                or len(set(tags)) != len(tags)
            ):
                raise InvalidComparisonRequest(
                    f"cases.{case_id}.defects.{variant_id} is invalid"
                )
            defects[variant_id] = tags
        cases[case_id] = {
            "decision": decision,
            "preferred_variant_id": preferred,
            "defects": defects,
            "notes": _review_text(
                raw_case.get("notes", ""),
                f"cases.{case_id}.notes",
                MAX_REVIEW_CASE_NOTE,
            ),
        }
    return {
        "schema": COMPARISON_REVIEW_VERSION,
        "run_id": run["id"],
        "revision": revision,
        "updated_at": _now(),
        "blind": blind,
        "cases": cases,
        "overall": overall,
        "notes": _review_text(
            value.get("notes", ""),
            "notes",
            MAX_REVIEW_NOTE,
        ),
    }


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
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS comparison_reviews (
                    run_id TEXT PRIMARY KEY,
                    revision INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    review_json TEXT NOT NULL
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
            or run.get("schema") not in READABLE_COMPARISON_STORE_VERSIONS
            or not isinstance(run.get("id"), str)
        ):
            raise OSError("invalid comparison run")
        return normalize_comparison_run(run)

    @staticmethod
    def _decode_review(payload: str) -> dict[str, Any]:
        try:
            review = json.loads(payload)
        except (TypeError, ValueError) as exc:
            raise OSError("invalid comparison review") from exc
        if (
            not isinstance(review, dict)
            or review.get("schema") != COMPARISON_REVIEW_VERSION
            or not isinstance(review.get("run_id"), str)
            or not isinstance(review.get("revision"), int)
        ):
            raise OSError("invalid comparison review")
        return review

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

    def get_review_for_run(
        self,
        run: dict[str, Any],
    ) -> dict[str, Any]:
        """Read the review associated with an already-loaded run snapshot."""

        run_id = run.get("id")
        if not isinstance(run_id, str):
            raise OSError("invalid comparison run")
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT review_json
                FROM comparison_reviews
                WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()
        if row is None:
            return empty_comparison_review(run_id)
        return self._decode_review(row[0])

    def get_review(self, run_id: str) -> dict[str, Any]:
        return self.get_review_for_run(self.get(run_id))

    def save_review(
        self,
        run_id: str,
        value: object,
    ) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise InvalidComparisonRequest("review must be a JSON object")
        expected_revision = value.get("expected_revision")
        if (
            isinstance(expected_revision, bool)
            or not isinstance(expected_revision, int)
            or expected_revision < 0
        ):
            raise InvalidComparisonRequest(
                "expected_revision must be a non-negative integer"
            )
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            run_row = connection.execute(
                "SELECT run_json FROM comparison_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if run_row is None:
                raise ComparisonNotFoundError("comparison run not found")
            run = self._decode(run_row[0])
            review_row = connection.execute(
                """
                SELECT revision
                FROM comparison_reviews
                WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()
            current_revision = int(review_row[0]) if review_row else 0
            if expected_revision != current_revision:
                raise ComparisonReviewConflictError(
                    "comparison review changed; reload it and try again"
                )
            review = _validated_review(
                run,
                value,
                revision=current_revision + 1,
            )
            encoded = json.dumps(
                review,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            connection.execute(
                """
                INSERT INTO comparison_reviews(
                    run_id, revision, updated_at, review_json
                )
                VALUES (?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    revision = excluded.revision,
                    updated_at = excluded.updated_at,
                    review_json = excluded.review_json
                """,
                (
                    run_id,
                    review["revision"],
                    review["updated_at"],
                    encoded,
                ),
            )
        return self._copy(review)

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
                "DELETE FROM comparison_reviews WHERE run_id = ?",
                (run_id,),
            )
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
                "seed_batches",
                "strict_attribution",
                "sweep",
                "difference",
                "warnings",
                "configurations",
                "differences",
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


def comparison_export_json(
    run: dict[str, Any],
    review: dict[str, Any],
) -> dict[str, Any]:
    outcomes: dict[str, Any] = {}
    for case in run.get("cases", []):
        pair = case.get("review_pair")
        case_review = review.get("cases", {}).get(case.get("id"), {})
        decision = case_review.get("decision")
        resolved_variant_id = None
        if isinstance(pair, dict) and decision in {"a", "b"}:
            resolved_variant_id = pair.get(f"{decision}_variant_id")
        outcomes[case["id"]] = {
            "decision": decision,
            "resolved_variant_id": resolved_variant_id,
            "preferred_variant_id": case_review.get(
                "preferred_variant_id"
            ),
        }
    return {
        "schema": 1,
        "exported_at": _now(),
        "run": run,
        "review": review,
        "review_summary": comparison_review_summary(
            review,
            len(run.get("cases", [])),
        ),
        "outcomes": outcomes,
    }


def _markdown_cell(value: object) -> str:
    return str(value or "").replace("\\", "\\\\").replace("|", "\\|").replace(
        "\n",
        "<br>",
    )


def comparison_export_markdown(
    run: dict[str, Any],
    review: dict[str, Any],
) -> str:
    summary = comparison_review_summary(
        review,
        len(run.get("cases", [])),
    )
    decisions = summary["decision_counts"]
    defect_counts = ", ".join(
        f"{tag}: {count}"
        for tag, count in summary["defect_counts"].items()
    ) or "none"
    hard_failure_tags = ", ".join(
        summary["hard_failure_defect_tags"]
    )
    defect_case_label = (
        "case" if summary["defect_case_count"] == 1 else "cases"
    )
    hard_failure_case_label = (
        "case" if summary["hard_failure_case_count"] == 1 else "cases"
    )
    lines = [
        f"# {_markdown_cell(run.get('name', 'Comparison'))}",
        "",
        f"- Run: `{run.get('id', '')}`",
        f"- Kind: {_markdown_cell(run.get('kind'))}",
        f"- Created: {_markdown_cell(run.get('created_at'))}",
        f"- Fingerprint: `{run.get('fingerprint', '')}`",
        "",
        "## Review summary",
        "",
        f"- Overall: {_markdown_cell(review.get('overall') or 'unreviewed')}",
        (
            f"- Completed cases: {summary['completed_cases']}/"
            f"{summary['total_cases']}"
        ),
        (
            f"- Reviewed cases: {summary['reviewed_cases']}/"
            f"{summary['total_cases']}"
        ),
        (
            f"- Decisions: A {decisions['a']}, B {decisions['b']}, "
            f"Same {decisions['same']}"
        ),
        (
            f"- Defects: {summary['defect_count']} across "
            f"{summary['defect_case_count']} {defect_case_label}"
        ),
        (
            f"- Hard failures: {summary['hard_failure_count']} across "
            f"{summary['hard_failure_case_count']} "
            f"{hard_failure_case_label}"
        ),
        f"- Hard-failure tags: {_markdown_cell(hard_failure_tags)}",
        f"- Defects by tag: {_markdown_cell(defect_counts)}",
        "",
        "## Stored review",
        "",
        f"- Schema: {review.get('schema', '')}",
        f"- Revision: {review.get('revision', 0)}",
        f"- Updated: {_markdown_cell(review.get('updated_at'))}",
        f"- Blind: {'yes' if review.get('blind') else 'no'}",
        f"- Overall: {_markdown_cell(review.get('overall') or 'unreviewed')}",
    ]
    if review.get("notes"):
        lines.extend(["", _markdown_cell(review["notes"])])
    lines.extend(
        [
            "",
            "| Case | Prompt | Seed | Decision | Resolved | Defects | Notes |",
            "| --- | --- | ---: | --- | --- | --- | --- |",
        ]
    )
    review_cases = review.get("cases", {})
    for case in run.get("cases", []):
        case_id = case.get("id", "")
        item = review_cases.get(case_id, {})
        decision = item.get("decision")
        pair = case.get("review_pair", {})
        resolved = (
            pair.get(f"{decision}_variant_id", "")
            if decision in {"a", "b"}
            else decision or item.get("preferred_variant_id", "")
        )
        defects = "; ".join(
            f"{variant}: {', '.join(tags)}"
            for variant, tags in item.get("defects", {}).items()
            if tags
        )
        lines.append(
            "| "
            + " | ".join(
                _markdown_cell(value)
                for value in (
                    case_id,
                    case.get("prompt", {}).get("prompt", ""),
                    case.get("seed", ""),
                    decision or "",
                    resolved,
                    defects,
                    item.get("notes", ""),
                )
            )
            + " |"
        )
    return "\n".join(lines) + "\n"
