"""Persistent, paired model and LoRA evaluation plans."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import uuid
from datetime import datetime, timezone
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

if TYPE_CHECKING:
    from .workflow import WorkflowConfig

COMPARISON_STORE_VERSION = 1
MAX_COMPARISON_RUNS = 200
MAX_COMPARISON_NAME = 80
MAX_CUSTOM_PROMPTS = 16
MAX_STRENGTHS = 4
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


def _strengths(
    value: object,
    target: dict[str, Any],
    contract: dict[str, Any],
    protocol: str,
) -> list[float]:
    if value is None:
        strength_protocol = contract["strength_protocol"]
        if strength_protocol in {
            "recommended-endpoints",
            "bidirectional-endpoints",
        }:
            candidates = [
                float(target["recommended_min_strength"]),
                float(target["recommended_max_strength"]),
            ]
            if protocol == "deep":
                candidates.insert(1, float(target["default_strength"]))
        else:
            candidates = [float(target["default_strength"])]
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
        "target_lora",
        "protocol",
        "suite",
        "scenario_ids",
        "include_sensitive",
        "strengths",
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
    if kind not in {"model", "lora"}:
        raise InvalidComparisonRequest("kind must be model or lora")
    protocol = value.get("protocol", value.get("suite", "quick"))
    if protocol not in {"quick", "standard", "deep"}:
        raise InvalidComparisonRequest(
            "protocol must be quick, standard, or deep"
        )
    include_sensitive = value.get("include_sensitive", False)
    if not isinstance(include_sensitive, bool):
        raise InvalidComparisonRequest("include_sensitive must be a boolean")
    sampling_profile = value.get("sampling_profile", "canonical")
    if sampling_profile not in SAMPLING_PROFILES:
        raise InvalidComparisonRequest(
            "sampling_profile must be canonical or robustness"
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

    target: dict[str, Any] | None = None
    target_model: str | None = None
    strengths: list[float] = []
    contract: dict[str, Any] | None = None
    if kind == "model":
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
    else:
        target_id = _text(value.get("target_lora"), "target_lora", 255)
        target = next(
            (item for item in _lora_targets(cfg) if item["id"] == target_id),
            None,
        )
        if target is None:
            raise InvalidComparisonRequest(
                f"target LoRA {target_id!r} is not published"
            )
        if target["sensitive"] and not include_sensitive:
            raise InvalidComparisonRequest(
                "this LoRA requires include_sensitive=true"
            )
        contract = target["_evaluation_contract"]
        if contract["status"] == "invalid":
            raise InvalidComparisonRequest(
                "this LoRA has an invalid evaluation contract: "
                f"{contract['error']}"
            )
        profile = PROFILES[contract["profile"]]
        if contract["status"] == "unprofiled" and protocol != "quick":
            raise InvalidComparisonRequest(
                "unprofiled LoRAs only support the quick loadability check"
            )
        category = target["category"]
        target_label = target["label"]
        strengths = _strengths(
            value.get("strengths"),
            target,
            contract,
            protocol,
        )

    raw_scenario_ids = value.get("scenario_ids")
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
        selected_scenarios, coverage = select_scenarios(
            profile,
            protocol,
            include_sensitive=include_sensitive,
            scenario_ids=scenario_ids,
        )
    except InvalidEvaluationPlan as exc:
        raise InvalidComparisonRequest(str(exc)) from exc

    sampling_contract = (
        contract.get("sampling", {})
        if contract is not None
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
        name = f"{target_label} · {protocol.title()}"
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
    trigger_strategy = (
        contract["trigger_strategy"]
        if contract is not None
        else "none"
    )
    available_triggers = target["trigger_words"] if target else []
    if trigger_strategy in {"selected-one", "each-separately"}:
        if (
            target
            and target["trigger_policy"] == "required_one"
            and not available_triggers
        ):
            raise InvalidComparisonRequest(
                "the evaluation contract requires a published trigger"
            )
    required_concepts = (
        contract.get("prompt_contract", {}).get("required_concepts", [])
        if contract is not None
        else []
    )
    evaluation_cases = _evaluation_cases(
        profile,
        protocol,
        selected_scenarios,
        include_sensitive=include_sensitive,
        scenario_ids=scenario_ids,
        trigger_strategy=trigger_strategy,
        available_triggers=available_triggers,
    )
    scenario_positions = {
        scenario.scenario_id: index
        for index, scenario in enumerate(selected_scenarios)
    }
    covered_triggers: list[str] = []
    for case_index, (scenario, triggers) in enumerate(evaluation_cases):
        prompt = scenario_json(
            scenario,
            required_concepts=required_concepts,
        )
        if triggers:
            prompt["evaluation_trigger"] = triggers[0]
            if triggers[0] not in covered_triggers:
                covered_triggers.append(triggers[0])
        effective_prompt = ", ".join([*triggers, prompt["prompt"]])
        prompt["prompt"] = effective_prompt
        scenario_index = scenario_positions[scenario.scenario_id]
        seed = stable_seed(scenario_index)
        case_sampler, case_scheduler = pairs[scenario_index % len(pairs)]
        variants: list[dict[str, Any]] = []
        specs: list[tuple[str, str, list[dict[str, Any]]]] = [
            ("baseline", base_model, []),
        ]
        if kind == "model":
            specs.append(("target", target_model or "", []))
        else:
            specs.extend(
                (
                    f"strength-{strength:g}",
                    base_model,
                    [
                        {
                            "name": target["id"],
                            "strength": strength,
                            "triggers": triggers,
                        }
                    ],
                )
                for strength in strengths
            )
        trigger_suffix = (
            f"-{_variant_slug(triggers[0])}" if triggers else ""
        )
        case_id = (
            f"{case_index + 1:02d}-{scenario.scenario_id}{trigger_suffix}"
        )
        for variant_index, (variant_id, model, loras) in enumerate(specs):
            if variant_id == "baseline":
                variant_label = "Baseline"
            elif kind == "model":
                variant_label = target_label
            else:
                strength = loras[0]["strength"]
                variant_label = f"{target_label} · {strength:g}"
            subdir = (
                f"comparisons/{run_id}/{case_id}/"
                f"{variant_index + 1:02d}-{_variant_slug(variant_label)}"
            )
            request = {
                "prompt": (
                    scenario_json(
                        scenario,
                        required_concepts=required_concepts,
                    )["prompt"]
                    if loras and triggers
                    else effective_prompt
                ),
                "params": {
                    **common_params,
                    "seed": seed,
                    "model": model,
                    "sampler": case_sampler,
                    "scheduler": case_scheduler,
                    "loras": loras,
                },
                "enhancement": {"preset": "base-only", "revision": 1},
                "output": {"subdir": subdir, "format": "webp"},
            }
            requests.append(request)
            variants.append(
                {
                    "id": variant_id,
                    "label": variant_label,
                    "model": model,
                    "loras": loras,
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
                    scenario.scenario_id,
                    [],
                ) + ([f"trigger={triggers[0]}"] if triggers else []),
                "trigger": triggers[0] if triggers else None,
                "seed": seed,
                "sampler": case_sampler,
                "scheduler": case_scheduler,
                "variants": variants,
            }
        )
    target_payload = (
        {
            key: item
            for key, item in target.items()
            if key != "_evaluation_contract"
        }
        if target is not None
        else None
    )
    if covered_triggers:
        coverage["triggers"] = covered_triggers
        coverage["trigger_count"] = len(covered_triggers)
    fingerprint = plan_fingerprint(
        {
            "catalog_version": EVALUATION_CATALOG_VERSION,
            "profile": profile.as_json(),
            "evaluation_contract": contract,
            "protocol": protocol,
            "base_model": base_model,
            "target_model": target_model,
            "target_lora": (
                {
                    "id": target["id"],
                    "source_sha256": target.get("source_sha256"),
                }
                if target is not None
                else None
            ),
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
                contract["effect_mode"]
                if contract is not None
                else profile.effect_mode
            ),
            "coverage": coverage,
            "fingerprint": fingerprint,
            "base_model": base_model,
            "target_model": target_model,
            "target_lora": target_payload,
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
            target.execute(
                """
                DELETE FROM comparison_runs
                WHERE sequence NOT IN (
                    SELECT sequence
                    FROM comparison_runs
                    ORDER BY sequence DESC
                    LIMIT ?
                )
                """,
                (MAX_COMPARISON_RUNS,),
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
            "target_model",
            "target_lora",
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
