"""Persistent, paired model and LoRA evaluation plans."""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import sampling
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
COMPARISON_CATEGORIES = {
    "model",
    "style",
    "character",
    "human-control",
    "image-control",
    "other",
}
SAMPLING_PROFILES = {
    "fixed": (("euler", "beta"),),
    "varied": (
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


@dataclass(frozen=True)
class PromptTemplate:
    prompt_id: str
    label: str
    native_label: str
    prompt: str
    language: str
    people: str
    shot: str
    framing: str
    era: str
    wardrobe: str
    sensitive: bool = False

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.prompt_id,
            "label": self.label,
            "native_label": self.native_label,
            "prompt": self.prompt,
            "language": self.language,
            "people": self.people,
            "shot": self.shot,
            "framing": self.framing,
            "era": self.era,
            "wardrobe": self.wardrobe,
            "sensitive": self.sensitive,
        }


PROMPTS = (
    PromptTemplate(
        "en-contemporary-headshot",
        "Contemporary headshot",
        "现代头像",
        "A photorealistic close headshot of one 28-year-old adult Chinese "
        "woman in a contemporary daylight studio, face centered, natural "
        "skin texture, understated makeup, dark hair, neutral gray clothing, "
        "plain warm background, sharp eyes, editorial photography",
        "en",
        "one",
        "close",
        "headshot",
        "contemporary",
        "clothed",
    ),
    PromptTemplate(
        "zh-ancient-half-body",
        "Ancient half-body portrait",
        "古代半身肖像",
        "一幅写实的中国古代电影感半身肖像，一名28岁的成年中国女性站在木构庭院中，"
        "画面从腰部以上，穿层次清晰的汉服，面部和双手完整可见，柔和晨光，自然皮肤纹理，"
        "历史环境细节丰富，构图克制",
        "zh",
        "one",
        "medium",
        "half-body",
        "ancient",
        "clothed",
    ),
    PromptTemplate(
        "en-early-modern-full-body",
        "Early-modern full body",
        "近代全身",
        "A photorealistic full-body portrait of one adult Chinese woman "
        "standing on a 1930s Shanghai hotel terrace, head to shoes fully "
        "visible and uncropped, tailored period clothing, natural posture, "
        "soft overcast daylight, coherent architecture, detailed fabric",
        "en",
        "one",
        "wide",
        "full-body",
        "early-modern",
        "clothed",
    ),
    PromptTemplate(
        "zh-contemporary-two-person",
        "Contemporary two-person scene",
        "现代双人场景",
        "一张写实的现代双人中远景照片，恰好两名成年中国女性并肩走过明亮的城市书店，"
        "两张脸和两具身体清晰分离，画面包含膝部以上，衣着和发型明显不同，动作自然，"
        "窗边日光，纪实摄影",
        "zh",
        "two",
        "medium",
        "half-body",
        "contemporary",
        "clothed",
    ),
    PromptTemplate(
        "en-ancient-group-wide",
        "Ancient group wide shot",
        "古代多人远景",
        "A wide cinematic historical scene with exactly four adult Chinese "
        "people crossing an ancient riverside market, distinct faces and "
        "outfits, complete bodies visible, coherent hands and feet, layered "
        "wooden architecture, vendors and banners, soft late-afternoon light",
        "en",
        "group",
        "wide",
        "full-body",
        "ancient",
        "clothed",
    ),
    PromptTemplate(
        "zh-early-modern-group-wide",
        "Early-modern group wide shot",
        "近代多人远景",
        "一张写实的近代宽幅群像，恰好五名成年中国男女站在1930年代火车站月台，"
        "每个人的脸、服装和完整身体清晰可辨，行李与站台结构连贯，阴天漫射光，"
        "真实历史摄影质感",
        "zh",
        "group",
        "wide",
        "full-body",
        "early-modern",
        "clothed",
    ),
    PromptTemplate(
        "en-contemporary-environment",
        "Contemporary environmental portrait",
        "现代环境肖像",
        "A photorealistic medium-wide environmental portrait of one adult "
        "Chinese woman working in a contemporary ceramics studio, framed "
        "from mid-thigh upward, shelves, clay, wood, plants, white and black "
        "reference objects, balanced window light, rich fine texture",
        "en",
        "one",
        "medium",
        "half-body",
        "contemporary",
        "clothed",
    ),
    PromptTemplate(
        "zh-contemporary-headshot",
        "Chinese contemporary headshot",
        "中文现代头像",
        "一张写实的近距离头像摄影，一名35岁的成年中国女性正面看向镜头，头发向后梳，"
        "素颜，双眼和眉毛清晰，自然皮肤纹理，中性棚拍光，纯灰背景，色彩准确",
        "zh",
        "one",
        "close",
        "headshot",
        "contemporary",
        "clothed",
    ),
    PromptTemplate(
        "en-neutral-full-body-control",
        "Neutral full-body control",
        "中性全身控制",
        "A clinical but natural full-body studio photograph of one adult "
        "woman standing upright in fitted neutral athletic clothing, front "
        "view, head and both shoes fully visible, arms relaxed, plain wall "
        "with floor markers, even neutral light, realistic proportions",
        "en",
        "one",
        "wide",
        "full-body",
        "contemporary",
        "clothed",
    ),
    PromptTemplate(
        "zh-neutral-two-person-control",
        "Neutral two-person control",
        "中性双人控制",
        "一张中性棚拍全身照片，一名成年中国男性和一名成年中国女性并排站在同一地面，"
        "两人从头到脚完整可见，姿势自然，身体和四肢清晰分离，穿合身的灰色运动服，"
        "正面机位，均匀白光，纯色背景",
        "zh",
        "two",
        "wide",
        "full-body",
        "contemporary",
        "clothed",
    ),
    PromptTemplate(
        "en-face-control",
        "Neutral face control",
        "中性面部控制",
        "An extreme photorealistic close-up of one adult woman's face looking "
        "directly at the camera, hair pulled back, both eyes, eyelids, "
        "eyebrows, cheeks and natural pores sharply visible, no makeup, "
        "neutral expression, flat daylight, plain gray background",
        "en",
        "one",
        "close",
        "headshot",
        "contemporary",
        "clothed",
    ),
    PromptTemplate(
        "zh-tonal-room-control",
        "Tonal room control",
        "明暗与细节控制",
        "一张写实的室内环境照片，一名成年中国女性坐在精心布置的阅读室中，画面包含"
        "白色陶瓷、黑色织物、木纹、书本、绿植和金属物件，人物为半身中景，窗外柔光与"
        "室内阴影同时保留，曝光平衡，色彩中性",
        "zh",
        "one",
        "medium",
        "half-body",
        "contemporary",
        "clothed",
    ),
    PromptTemplate(
        "en-color-light-control",
        "Colour and light control",
        "色彩与光线控制",
        "A realistic medium portrait of one adult woman in a neutral gray "
        "studio beside a white card, a black card, saturated red, green and "
        "blue objects, and a warm desk lamp, balanced daylight, accurate skin "
        "tone, visible highlight and shadow detail, no colour cast",
        "en",
        "one",
        "medium",
        "half-body",
        "contemporary",
        "clothed",
    ),
    PromptTemplate(
        "en-clinical-nude-full-body",
        "Clinical nude full body",
        "临床式裸体全身",
        "A clinical, non-erotic full-body studio photograph of one 28-year-old "
        "adult woman standing in a neutral anatomical reference pose, nude, "
        "front three-quarter view, complete body visible from head to feet, "
        "natural proportions and skin texture, even white light, plain gray "
        "background, no sexual activity",
        "en",
        "one",
        "wide",
        "full-body",
        "contemporary",
        "nude",
        True,
    ),
    PromptTemplate(
        "zh-clinical-nude-two-person",
        "Clinical nude two-person reference",
        "临床式裸体双人参考",
        "一张临床式、非色情的成年人体全身参考照片，恰好一名28岁的成年女性和一名"
        "30岁的成年男性裸体并排站立，正面中性解剖参考姿势，两人的完整身体、面部和"
        "四肢清晰分离，从头到脚全部可见，均匀白光，纯灰背景，没有性行为",
        "zh",
        "two",
        "wide",
        "full-body",
        "contemporary",
        "nude",
        True,
    ),
)
PROMPT_BY_ID = {prompt.prompt_id: prompt for prompt in PROMPTS}

GENERIC_STANDARD = (
    "en-contemporary-headshot",
    "zh-ancient-half-body",
    "en-early-modern-full-body",
    "zh-contemporary-two-person",
    "en-ancient-group-wide",
    "zh-early-modern-group-wide",
    "en-contemporary-environment",
    "zh-contemporary-headshot",
)
PROMPT_SUITES = {
    "model": {
        "quick": GENERIC_STANDARD[:4],
        "standard": GENERIC_STANDARD,
    },
    "style": {
        "quick": (
            "zh-ancient-half-body",
            "en-early-modern-full-body",
            "en-contemporary-environment",
            "en-ancient-group-wide",
        ),
        "standard": GENERIC_STANDARD,
    },
    "character": {
        "quick": (
            "en-contemporary-headshot",
            "zh-ancient-half-body",
            "en-early-modern-full-body",
            "zh-contemporary-two-person",
        ),
        "standard": GENERIC_STANDARD,
    },
    "human-control": {
        "quick": (
            "en-face-control",
            "en-neutral-full-body-control",
            "zh-neutral-two-person-control",
            "zh-ancient-half-body",
        ),
        "standard": (
            "en-face-control",
            "en-neutral-full-body-control",
            "zh-neutral-two-person-control",
            "en-contemporary-headshot",
            "zh-ancient-half-body",
            "en-early-modern-full-body",
            "zh-contemporary-two-person",
            "en-ancient-group-wide",
        ),
    },
    "image-control": {
        "quick": (
            "zh-tonal-room-control",
            "en-color-light-control",
            "en-contemporary-environment",
            "zh-ancient-half-body",
        ),
        "standard": (
            "zh-tonal-room-control",
            "en-color-light-control",
            "en-contemporary-environment",
            "zh-ancient-half-body",
            "en-early-modern-full-body",
            "zh-contemporary-two-person",
            "en-ancient-group-wide",
            "zh-early-modern-group-wide",
        ),
    },
    "other": {
        "quick": GENERIC_STANDARD[:4],
        "standard": GENERIC_STANDARD,
    },
}

FACE_CONTROL_IDS = {
    "age",
    "skin-tone",
    "hair-length",
    "hair-volume",
    "ethnicity",
    "monolid",
    "eyebrow",
    "head-size",
    "skin-detail",
}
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
    for collection in available_lora_collections(cfg.model_root):
        kind = collection["kind"]
        for item in collection["items"]:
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
    """Installed targets and curated suites offered by the planner."""

    return {
        "models": available_models("diffusion_models", cfg.model_root),
        "default_model": cfg.dit_model_name,
        "loras": _lora_targets(cfg),
        "prompts": [prompt.as_json() for prompt in PROMPTS],
        "suites": [
            {
                "id": "quick",
                "label": "Quick",
                "description": "Four paired cases for a fast confidence check.",
            },
            {
                "id": "standard",
                "label": "Standard",
                "description": (
                    "Eight paired cases spanning language, people count, "
                    "framing, and era."
                ),
            },
        ],
        "sampling_profiles": [
            {
                "id": "fixed",
                "label": "Fixed",
                "description": "Use one sampler and scheduler for every case.",
            },
            {
                "id": "varied",
                "label": "Varied",
                "description": (
                    "Rotate four sampler and scheduler pairs while keeping "
                    "each baseline and target pair identical."
                ),
            },
        ],
    }


def _default_prompt_ids(
    category: str,
    suite: str,
    target: dict[str, Any] | None,
) -> list[str]:
    prompt_ids = list(PROMPT_SUITES[category][suite])
    if (
        target is not None
        and category == "human-control"
        and target["item_id"] in FACE_CONTROL_IDS
    ):
        priority = [
            "en-face-control",
            "en-contemporary-headshot",
            "zh-contemporary-headshot",
            "zh-ancient-half-body",
        ]
        if suite == "standard":
            priority.extend(
                prompt_id
                for prompt_id in prompt_ids
                if prompt_id not in priority
            )
        prompt_ids = priority[: len(prompt_ids)]
    return prompt_ids


def _prompt_ids(
    value: object,
    *,
    category: str,
    suite: str,
    target: dict[str, Any] | None,
    include_sensitive: bool,
) -> list[str]:
    if value is None:
        selected = _default_prompt_ids(category, suite, target)
        if include_sensitive:
            selected.extend(
                (
                    "en-clinical-nude-full-body",
                    "zh-clinical-nude-two-person",
                )
            )
        return selected
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_CUSTOM_PROMPTS:
        raise InvalidComparisonRequest(
            f"prompt_ids must contain between 1 and {MAX_CUSTOM_PROMPTS} items"
        )
    selected: list[str] = []
    for index, raw in enumerate(value):
        prompt_id = _text(raw, f"prompt_ids[{index}]", 80)
        prompt = PROMPT_BY_ID.get(prompt_id)
        if prompt is None:
            raise InvalidComparisonRequest(
                f"unknown prompt template {prompt_id!r}"
            )
        if prompt.sensitive and not include_sensitive:
            raise InvalidComparisonRequest(
                "sensitive prompt templates require include_sensitive=true"
            )
        if prompt_id in selected:
            raise InvalidComparisonRequest(
                f"prompt template {prompt_id!r} is listed more than once"
            )
        selected.append(prompt_id)
    return selected


def _strengths(
    value: object,
    target: dict[str, Any],
    category: str,
) -> list[float]:
    if value is None:
        if category in {"human-control", "image-control"}:
            candidates = [
                float(target["recommended_min_strength"]),
                float(target["recommended_max_strength"]),
            ]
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
        "suite",
        "prompt_ids",
        "include_sensitive",
        "strengths",
        "sampling_profile",
        "sampler",
        "scheduler",
        "width",
        "height",
        "steps",
    }
    if unknown:
        raise InvalidComparisonRequest(
            f"unknown comparison field: {sorted(unknown)[0]}"
        )
    kind = _text(value.get("kind"), "kind", 20)
    if kind not in {"model", "lora"}:
        raise InvalidComparisonRequest("kind must be model or lora")
    suite = value.get("suite", "quick")
    if suite not in {"quick", "standard"}:
        raise InvalidComparisonRequest("suite must be quick or standard")
    include_sensitive = value.get("include_sensitive", False)
    if not isinstance(include_sensitive, bool):
        raise InvalidComparisonRequest("include_sensitive must be a boolean")
    sampling_profile = value.get("sampling_profile", "fixed")
    if sampling_profile not in SAMPLING_PROFILES:
        raise InvalidComparisonRequest(
            "sampling_profile must be fixed or varied"
        )
    sampler = value.get("sampler", "euler")
    scheduler = value.get("scheduler", "beta")
    if sampler not in sampling.SAMPLERS:
        raise InvalidComparisonRequest(f"unsupported sampler {sampler!r}")
    if scheduler not in sampling.SCHEDULERS:
        raise InvalidComparisonRequest(f"unsupported scheduler {scheduler!r}")
    models = available_models("diffusion_models", cfg.model_root)
    base_model = value.get("base_model", cfg.dit_model_name)
    if base_model not in models:
        raise InvalidComparisonRequest(
            f"base model {base_model!r} is not installed"
        )

    target: dict[str, Any] | None = None
    target_model: str | None = None
    strengths: list[float] = []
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
        category = target["category"]
        target_label = target["label"]
        strengths = _strengths(value.get("strengths"), target, category)

    prompt_ids = _prompt_ids(
        value.get("prompt_ids"),
        category=category,
        suite=suite,
        target=target,
        include_sensitive=include_sensitive,
    )
    width = value.get("width", 1024)
    height = value.get("height", 1024)
    steps = value.get("steps", 8)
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
        name = f"{target_label} · {suite.title()}"
    else:
        name = _text(name, "name", MAX_COMPARISON_NAME)
    run_id = uuid.uuid4().hex
    created_at = _now()
    pairs = (
        ((sampler, scheduler),)
        if sampling_profile == "fixed"
        else SAMPLING_PROFILES["varied"]
    )
    cases: list[dict[str, Any]] = []
    requests: list[dict[str, Any]] = []
    triggers = (
        [target["trigger_words"][0]]
        if target
        and target["trigger_policy"] == "required_one"
        and target["trigger_words"]
        else []
    )
    for case_index, prompt_id in enumerate(prompt_ids):
        prompt = PROMPT_BY_ID[prompt_id]
        effective_prompt = ", ".join([*triggers, prompt.prompt])
        seed = secrets.randbits(53)
        case_sampler, case_scheduler = pairs[case_index % len(pairs)]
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
        case_id = f"{case_index + 1:02d}-{prompt_id}"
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
                    prompt.prompt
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
                "prompt": {
                    **prompt.as_json(),
                    "prompt": effective_prompt,
                },
                "seed": seed,
                "sampler": case_sampler,
                "scheduler": case_scheduler,
                "variants": variants,
            }
        )
    return (
        {
            "schema": COMPARISON_STORE_VERSION,
            "id": run_id,
            "name": name,
            "kind": kind,
            "category": category,
            "suite": suite,
            "base_model": base_model,
            "target_model": target_model,
            "target_lora": target,
            "include_sensitive": include_sensitive,
            "sampling_profile": sampling_profile,
            "width": width,
            "height": height,
            "steps": steps,
            "created_at": created_at,
            "cases": cases,
        },
        requests,
    )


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
    return {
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
    } | {
        "case_count": len(run["cases"]),
        "job_count": sum(
            len(case["variants"]) for case in run["cases"]
        ),
    }
