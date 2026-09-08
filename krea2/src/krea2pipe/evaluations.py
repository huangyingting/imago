"""Versioned, profile-driven scenarios for controlled comparisons."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from . import sampling as sampling_options
from .jobs import MAX_JOB_STEPS


EVALUATION_CATALOG_VERSION = "1.0.0"
EVALUATION_SIDECAR = ".krea2-evaluation.json"
EVALUATION_SIDECAR_SCHEMA = 1
EVALUATION_PROTOCOLS = ("quick", "standard", "deep")
EFFECT_MODES = {
    "amplify",
    "bidirectional-control",
    "categorical-trigger",
    "identity-triggered",
    "induce",
    "style-transfer",
}
TRIGGER_STRATEGIES = {
    "none",
    "selected-one",
    "each-separately",
}
STRENGTH_PROTOCOLS = {
    "off-default",
    "recommended-endpoints",
    "bidirectional-endpoints",
}
STABLE_SEEDS = (
    1_104_729_031_993,
    2_673_814_091_117,
    3_409_218_771_039,
    4_857_630_192_181,
    5_601_449_833_247,
    6_993_127_540_009,
    7_731_805_119_403,
    8_607_442_310_771,
    1_927_503_881_441,
    2_284_619_907_623,
    3_772_041_538_719,
    4_190_663_817_587,
    5_388_271_044_901,
    6_145_990_327_159,
    7_028_416_951_333,
    8_412_770_603_047,
)


class InvalidEvaluationContract(ValueError):
    """A LoRA evaluation sidecar cannot be resolved safely."""


class InvalidEvaluationPlan(ValueError):
    """An evaluation profile cannot produce the requested plan."""


@dataclass(frozen=True)
class ScenarioComponent:
    component_id: str
    slot: str
    en: str
    zh: str

    def text(self, locale: str) -> str:
        return self.zh if locale == "zh" else self.en


@dataclass(frozen=True)
class ScenarioBlueprint:
    blueprint_id: str
    required_slots: tuple[str, ...]
    optional_slots: tuple[str, ...] = ()

    @property
    def slots(self) -> tuple[str, ...]:
        return (*self.required_slots, *self.optional_slots)


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    label: str
    native_label: str
    blueprint: str
    locale: str
    components: dict[str, str]
    attributes: dict[str, str]
    purpose: str
    purpose_zh: str
    checks: tuple[str, ...]
    sensitive: bool = False


@dataclass(frozen=True)
class EvaluationProfile:
    profile_id: str
    label: str
    native_label: str
    category: str
    effect_mode: str
    scenario_ids: tuple[str, ...]
    budgets: dict[str, int]
    coverage_axes: tuple[str, ...]
    coverage_pairs: tuple[tuple[str, str], ...]
    target_metrics: tuple[str, ...]
    invariants: tuple[str, ...]
    artifact_checks: tuple[str, ...]
    sampler: str = "euler"
    scheduler: str = "beta"
    steps: int = 8

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.profile_id,
            "label": self.label,
            "native_label": self.native_label,
            "category": self.category,
            "effect_mode": self.effect_mode,
            "protocols": list(self.budgets),
            "supports_sensitive": any(
                SCENARIOS[scenario_id].sensitive
                for scenario_id in self.scenario_ids
            ),
            "target_metrics": list(self.target_metrics),
            "invariants": list(self.invariants),
            "artifact_checks": list(self.artifact_checks),
            "canonical_sampling": {
                "sampler": self.sampler,
                "scheduler": self.scheduler,
                "steps": self.steps,
            },
        }


def _component(
    component_id: str,
    slot: str,
    en: str,
    zh: str,
) -> ScenarioComponent:
    return ScenarioComponent(component_id, slot, en, zh)


_COMPONENTS = (
    _component(
        "intent.editorial-photo",
        "intent",
        "photorealistic editorial photography",
        "写实的编辑摄影",
    ),
    _component(
        "intent.historical-cinema",
        "intent",
        "photorealistic cinematic historical photography",
        "写实的中国历史电影感摄影",
    ),
    _component(
        "intent.neutral-control",
        "intent",
        "neutral clinical reference photography",
        "中性临床参考摄影",
    ),
    _component(
        "intent.environmental-photo",
        "intent",
        "photorealistic environmental photography",
        "写实的环境人像摄影",
    ),
    _component(
        "intent.candid-photo",
        "intent",
        "natural documentary photography",
        "自然的纪实摄影",
    ),
    _component(
        "subject.woman-28-cn",
        "subject",
        "one 28-year-old adult Chinese woman",
        "一名28岁的成年中国女性",
    ),
    _component(
        "subject.woman-35-cn",
        "subject",
        "one 35-year-old adult Chinese woman",
        "一名35岁的成年中国女性",
    ),
    _component(
        "subject.woman-adult",
        "subject",
        "one adult woman",
        "一名成年女性",
    ),
    _component(
        "subject.two-women-cn",
        "subject",
        "exactly two adult Chinese women with distinct appearances",
        "恰好两名外观不同的成年中国女性",
    ),
    _component(
        "subject.woman-man-cn",
        "subject",
        "one adult Chinese woman and one adult Chinese man",
        "一名成年中国女性和一名成年中国男性",
    ),
    _component(
        "subject.four-adults-cn",
        "subject",
        "exactly four adult Chinese people with distinct faces and outfits",
        "恰好四名面部和服装各不相同的成年中国人",
    ),
    _component(
        "subject.five-adults-cn",
        "subject",
        "exactly five adult Chinese people with distinct faces and outfits",
        "恰好五名面部和服装各不相同的成年中国男女",
    ),
    _component(
        "action.front-neutral",
        "action",
        "looking directly at the camera with a neutral expression",
        "以中性表情正面看向镜头",
    ),
    _component(
        "action.three-quarter-neutral",
        "action",
        "turning into a natural three-quarter view with relaxed posture",
        "自然转向三分之二侧面，姿态放松",
    ),
    _component(
        "action.standing-neutral",
        "action",
        "standing upright with arms relaxed",
        "自然直立，双臂放松",
    ),
    _component(
        "action.walking-together",
        "action",
        "walking side by side with natural, clearly separated movement",
        "并肩行走，动作自然且身体清晰分离",
    ),
    _component(
        "action.market-crossing",
        "action",
        "crossing a busy riverside market",
        "穿过繁忙的河畔市集",
    ),
    _component(
        "action.station-waiting",
        "action",
        "waiting with separate luggage on a railway platform",
        "带着各自行李站在火车站月台",
    ),
    _component(
        "action.ceramics-work",
        "action",
        "working naturally with clay at a wooden table",
        "在木桌前自然地制作陶器",
    ),
    _component(
        "action.street-turn",
        "action",
        "turning while walking through a city crosswalk",
        "走过城市斑马线时自然转身",
    ),
    _component(
        "camera.headshot-front",
        "camera",
        "close headshot, face centered, shoulders barely visible",
        "正面近距离头像，面部居中，仅露少量肩部",
    ),
    _component(
        "camera.face-extreme",
        "camera",
        "extreme close-up with both eyes, eyelids, eyebrows and cheeks visible",
        "极近距离面部特写，双眼、眼睑、眉毛和双颊完整可见",
    ),
    _component(
        "camera.half-body",
        "camera",
        "medium half-body framing from the waist upward",
        "中景半身构图，画面从腰部以上",
    ),
    _component(
        "camera.mid-thigh",
        "camera",
        "medium-wide framing from mid-thigh upward",
        "中远景构图，画面从大腿中部以上",
    ),
    _component(
        "camera.full-body-front",
        "camera",
        "front full-body view with head and both shoes visible",
        "正面全身机位，从头到双鞋完整可见",
    ),
    _component(
        "camera.full-body-three-quarter",
        "camera",
        "full-body three-quarter view with head and shoes uncropped",
        "三分之二侧面全身机位，从头到鞋完整且无裁切",
    ),
    _component(
        "camera.two-person-full",
        "camera",
        "wide front view with both complete bodies on the same ground plane",
        "正面远景，两人的完整身体位于同一地面",
    ),
    _component(
        "camera.group-wide",
        "camera",
        "wide view with every complete body visible and uncropped",
        "宽幅远景，每个人的完整身体清晰可见且无裁切",
    ),
    _component(
        "camera.motion-medium",
        "camera",
        "candid medium-wide framing with slight natural motion blur",
        "纪实中远景构图，带轻微自然运动模糊",
    ),
    _component(
        "wardrobe.neutral-gray",
        "wardrobe",
        "neutral gray clothing with understated makeup",
        "中性灰色服装，淡妆",
    ),
    _component(
        "wardrobe.hanfu",
        "wardrobe",
        "layered historically coherent Hanfu",
        "穿着层次清晰且符合时代的汉服",
    ),
    _component(
        "wardrobe.1930s-tailored",
        "wardrobe",
        "tailored 1930s clothing with detailed fabric",
        "穿着剪裁合身的1930年代服装，织物细节清晰",
    ),
    _component(
        "wardrobe.fitted-athletic",
        "wardrobe",
        "fitted neutral athletic clothing",
        "穿着合身的中性运动服",
    ),
    _component(
        "wardrobe.distinct-modern",
        "wardrobe",
        "clearly different contemporary clothing and hairstyles",
        "服装和发型明显不同",
    ),
    _component(
        "wardrobe.hair-visible",
        "wardrobe",
        "simple clothing with hair loose and its full silhouette visible",
        "穿着简洁服装，头发自然披散且完整轮廓清晰可见",
    ),
    _component(
        "wardrobe.clinical-nude",
        "wardrobe",
        "nude for non-erotic adult anatomical reference",
        "裸体，仅用于非色情的成年人体解剖参考",
    ),
    _component(
        "environment.warm-studio",
        "environment",
        "plain warm studio background",
        "纯暖色棚拍背景",
    ),
    _component(
        "environment.gray-studio",
        "environment",
        "plain neutral gray studio background",
        "纯中性灰棚拍背景",
    ),
    _component(
        "environment.ancient-courtyard",
        "environment",
        "a coherent ancient wooden courtyard",
        "结构连贯的中国古代木构庭院",
    ),
    _component(
        "environment.shanghai-terrace",
        "environment",
        "a 1930s Shanghai hotel terrace with coherent architecture",
        "建筑结构连贯的1930年代上海酒店露台",
    ),
    _component(
        "environment.bookstore",
        "environment",
        "a bright contemporary city bookstore",
        "明亮的现代城市书店",
    ),
    _component(
        "environment.ancient-market",
        "environment",
        "an ancient riverside market with wooden buildings, vendors and banners",
        "有木构建筑、商贩和旗幡的古代河畔市集",
    ),
    _component(
        "environment.1930s-station",
        "environment",
        "a coherent 1930s railway platform",
        "结构连贯的1930年代火车站月台",
    ),
    _component(
        "environment.ceramics-studio",
        "environment",
        "a ceramics studio with shelves, clay, wood and plants",
        "带有置物架、陶土、木材和绿植的陶艺工作室",
    ),
    _component(
        "environment.floor-markers",
        "environment",
        "a plain wall and visible floor markers",
        "纯色墙面和清晰可见的地面标记",
    ),
    _component(
        "environment.tonal-room",
        "environment",
        "a reading room containing white ceramic, black fabric, wood, books, plants and metal",
        "包含白色陶瓷、黑色织物、木纹、书本、绿植和金属物件的阅读室",
    ),
    _component(
        "environment.color-cards",
        "environment",
        "a gray studio with white and black cards, saturated red, green and blue objects, and a warm lamp",
        "带有白卡、黑卡、饱和红绿蓝物体和暖色台灯的灰色影棚",
    ),
    _component(
        "environment.crosswalk",
        "environment",
        "a layered contemporary city crosswalk with pedestrians behind the subject",
        "具有前后层次和背景行人的现代城市斑马线",
    ),
    _component(
        "lighting.daylight-editorial",
        "lighting",
        "soft neutral daylight, accurate skin tone and sharp eyes",
        "柔和中性日光，肤色准确，双眼清晰",
    ),
    _component(
        "lighting.morning-soft",
        "lighting",
        "soft morning light with natural skin texture",
        "柔和晨光，自然皮肤纹理",
    ),
    _component(
        "lighting.overcast",
        "lighting",
        "soft overcast daylight",
        "柔和阴天漫射光",
    ),
    _component(
        "lighting.window-balanced",
        "lighting",
        "balanced window light with retained highlight and shadow detail",
        "平衡的窗边光线，高光和阴影细节同时保留",
    ),
    _component(
        "lighting.late-afternoon",
        "lighting",
        "soft late-afternoon light",
        "柔和的午后光线",
    ),
    _component(
        "lighting.flat-neutral",
        "lighting",
        "even flat neutral studio light",
        "均匀平坦的中性棚拍光",
    ),
    _component(
        "lighting.mixed-reference",
        "lighting",
        "balanced daylight and warm lamp light without color cast",
        "日光与暖色灯光平衡，无明显色偏",
    ),
    _component(
        "lighting.city-day",
        "lighting",
        "directional city daylight with coherent moving shadows",
        "具有连贯运动阴影的城市定向日光",
    ),
    _component(
        "detail.face-natural",
        "detail",
        "natural pores, hair strands and facial proportions",
        "自然毛孔、发丝和面部比例",
    ),
    _component(
        "detail.hands-visible",
        "detail",
        "face and both hands fully visible",
        "面部和双手完整可见",
    ),
    _component(
        "detail.bodies-separated",
        "detail",
        "faces, bodies and limbs clearly separated",
        "面部、身体和四肢清晰分离",
    ),
    _component(
        "detail.hands-feet-coherent",
        "detail",
        "coherent hands, feet and perspective",
        "手脚与透视关系连贯",
    ),
    _component(
        "detail.material-rich",
        "detail",
        "distinct skin, hair, fabric, wood, ceramic, plant and metal textures",
        "皮肤、发丝、织物、木材、陶瓷、植物和金属材质清晰可辨",
    ),
    _component(
        "detail.anatomy-neutral",
        "detail",
        "natural adult proportions with limbs clearly separated and no sexual activity",
        "成年人体比例自然，四肢清晰分离，没有性行为",
    ),
)
COMPONENTS = {component.component_id: component for component in _COMPONENTS}


BLUEPRINTS = {
    "portrait": ScenarioBlueprint(
        "portrait",
        ("intent", "subject", "action", "camera", "wardrobe", "environment", "lighting"),
        ("detail",),
    ),
    "environmental": ScenarioBlueprint(
        "environmental",
        ("intent", "subject", "action", "camera", "wardrobe", "environment", "lighting"),
        ("detail",),
    ),
    "full-body": ScenarioBlueprint(
        "full-body",
        ("intent", "subject", "action", "camera", "wardrobe", "environment", "lighting"),
        ("detail",),
    ),
    "group": ScenarioBlueprint(
        "group",
        ("intent", "subject", "action", "camera", "wardrobe", "environment", "lighting"),
        ("detail",),
    ),
    "material": ScenarioBlueprint(
        "material",
        ("intent", "subject", "action", "camera", "wardrobe", "environment", "lighting", "detail"),
    ),
}


def _scenario(
    scenario_id: str,
    label: str,
    native_label: str,
    blueprint: str,
    locale: str,
    component_ids: tuple[str, ...],
    *,
    people: str,
    shot: str,
    framing: str,
    era: str,
    angle: str,
    lighting: str,
    purpose: str,
    purpose_zh: str,
    checks: tuple[str, ...],
    sensitive: bool = False,
) -> ScenarioSpec:
    components = {
        COMPONENTS[component_id].slot: component_id
        for component_id in component_ids
    }
    return ScenarioSpec(
        scenario_id,
        label,
        native_label,
        blueprint,
        locale,
        components,
        {
            "locale": locale,
            "people": people,
            "shot": shot,
            "framing": framing,
            "era": era,
            "angle": angle,
            "lighting": lighting,
            "wardrobe": "nude" if sensitive else "clothed",
        },
        purpose,
        purpose_zh,
        checks,
        sensitive,
    )


_SCENARIOS = (
    _scenario(
        "studio-headshot-en",
        "Neutral studio headshot",
        "中性棚拍头像",
        "portrait",
        "en",
        (
            "intent.editorial-photo",
            "subject.woman-28-cn",
            "action.front-neutral",
            "camera.headshot-front",
            "wardrobe.neutral-gray",
            "environment.warm-studio",
            "lighting.daylight-editorial",
            "detail.face-natural",
        ),
        people="one",
        shot="close",
        framing="headshot",
        era="contemporary",
        angle="front",
        lighting="neutral",
        purpose="Check close-range identity, face structure, and skin retention.",
        purpose_zh="检查近景身份、面部结构和皮肤保持。",
        checks=("identity", "face-structure", "skin-texture"),
    ),
    _scenario(
        "studio-headshot-zh",
        "Chinese neutral headshot",
        "中文中性头像",
        "portrait",
        "zh",
        (
            "intent.editorial-photo",
            "subject.woman-35-cn",
            "action.front-neutral",
            "camera.headshot-front",
            "wardrobe.neutral-gray",
            "environment.gray-studio",
            "lighting.flat-neutral",
            "detail.face-natural",
        ),
        people="one",
        shot="close",
        framing="headshot",
        era="contemporary",
        angle="front",
        lighting="flat",
        purpose="Check Chinese conditioning and neutral facial detail.",
        purpose_zh="检查中文条件下的中性面部细节。",
        checks=("language-robustness", "face-structure", "skin-texture"),
    ),
    _scenario(
        "ancient-half-body-zh",
        "Ancient half-body portrait",
        "古代半身肖像",
        "environmental",
        "zh",
        (
            "intent.historical-cinema",
            "subject.woman-28-cn",
            "action.three-quarter-neutral",
            "camera.half-body",
            "wardrobe.hanfu",
            "environment.ancient-courtyard",
            "lighting.morning-soft",
            "detail.hands-visible",
        ),
        people="one",
        shot="medium",
        framing="half-body",
        era="ancient",
        angle="three-quarter",
        lighting="soft",
        purpose="Check identity or style under historical clothing and context.",
        purpose_zh="检查历史服装与环境中的身份或风格保持。",
        checks=("identity", "wardrobe-retention", "background-retention", "hands"),
    ),
    _scenario(
        "early-modern-full-body-en",
        "Early-modern full body",
        "近代全身",
        "full-body",
        "en",
        (
            "intent.historical-cinema",
            "subject.woman-28-cn",
            "action.standing-neutral",
            "camera.full-body-three-quarter",
            "wardrobe.1930s-tailored",
            "environment.shanghai-terrace",
            "lighting.overcast",
            "detail.hands-feet-coherent",
        ),
        people="one",
        shot="wide",
        framing="full-body",
        era="early-modern",
        angle="three-quarter",
        lighting="overcast",
        purpose="Check full-body stability, pose, clothing, and distant identity.",
        purpose_zh="检查全身稳定性、姿态、服装和远景身份。",
        checks=("identity", "body-proportion", "hands-feet", "wardrobe-retention"),
    ),
    _scenario(
        "contemporary-two-person-zh",
        "Contemporary two-person scene",
        "现代双人场景",
        "group",
        "zh",
        (
            "intent.candid-photo",
            "subject.two-women-cn",
            "action.walking-together",
            "camera.mid-thigh",
            "wardrobe.distinct-modern",
            "environment.bookstore",
            "lighting.window-balanced",
            "detail.bodies-separated",
        ),
        people="two",
        shot="medium",
        framing="half-body",
        era="contemporary",
        angle="front",
        lighting="window",
        purpose="Check two-person separation and identity or style leakage.",
        purpose_zh="检查双人分离以及身份或风格泄漏。",
        checks=("person-count", "identity-leakage", "limb-separation"),
    ),
    _scenario(
        "ancient-group-wide-en",
        "Ancient group wide shot",
        "古代多人远景",
        "group",
        "en",
        (
            "intent.historical-cinema",
            "subject.four-adults-cn",
            "action.market-crossing",
            "camera.group-wide",
            "wardrobe.hanfu",
            "environment.ancient-market",
            "lighting.late-afternoon",
            "detail.hands-feet-coherent",
        ),
        people="group",
        shot="wide",
        framing="full-body",
        era="ancient",
        angle="wide",
        lighting="directional",
        purpose="Stress-test groups, complete bodies, and complex historical structure.",
        purpose_zh="压力测试多人、完整身体和复杂历史结构。",
        checks=("person-count", "hands-feet", "perspective", "background-retention"),
    ),
    _scenario(
        "early-modern-group-wide-zh",
        "Early-modern group wide shot",
        "近代多人远景",
        "group",
        "zh",
        (
            "intent.historical-cinema",
            "subject.five-adults-cn",
            "action.station-waiting",
            "camera.group-wide",
            "wardrobe.1930s-tailored",
            "environment.1930s-station",
            "lighting.overcast",
            "detail.hands-feet-coherent",
        ),
        people="group",
        shot="wide",
        framing="full-body",
        era="early-modern",
        angle="wide",
        lighting="overcast",
        purpose="Stress-test Chinese group conditioning and historical coherence.",
        purpose_zh="压力测试中文群像条件和历史一致性。",
        checks=("language-robustness", "person-count", "hands-feet", "architecture"),
    ),
    _scenario(
        "ceramics-environment-en",
        "Ceramics environmental portrait",
        "陶艺环境人像",
        "material",
        "en",
        (
            "intent.environmental-photo",
            "subject.woman-28-cn",
            "action.ceramics-work",
            "camera.mid-thigh",
            "wardrobe.neutral-gray",
            "environment.ceramics-studio",
            "lighting.window-balanced",
            "detail.material-rich",
        ),
        people="one",
        shot="medium",
        framing="half-body",
        era="contemporary",
        angle="three-quarter",
        lighting="window",
        purpose="Check environmental retention and distinct natural materials.",
        purpose_zh="检查环境保持和不同自然材质。",
        checks=("material-texture", "background-retention", "hands"),
    ),
    _scenario(
        "face-detail-en",
        "Neutral face detail",
        "中性面部细节",
        "portrait",
        "en",
        (
            "intent.neutral-control",
            "subject.woman-adult",
            "action.front-neutral",
            "camera.face-extreme",
            "wardrobe.neutral-gray",
            "environment.gray-studio",
            "lighting.flat-neutral",
            "detail.face-natural",
        ),
        people="one",
        shot="close",
        framing="headshot",
        era="contemporary",
        angle="front",
        lighting="flat",
        purpose="Isolate face, eyebrow, eyelid, skin, and age controls.",
        purpose_zh="隔离评测面部、眉毛、眼睑、皮肤和年龄控制。",
        checks=("target-direction", "identity-retention", "face-artifacts"),
    ),
    _scenario(
        "hair-profile-zh",
        "Hair profile",
        "头发侧面轮廓",
        "portrait",
        "zh",
        (
            "intent.neutral-control",
            "subject.woman-adult",
            "action.three-quarter-neutral",
            "camera.half-body",
            "wardrobe.hair-visible",
            "environment.gray-studio",
            "lighting.flat-neutral",
            "detail.face-natural",
        ),
        people="one",
        shot="medium",
        framing="half-body",
        era="contemporary",
        angle="three-quarter",
        lighting="flat",
        purpose="Expose hair length, volume, silhouette, and face side effects.",
        purpose_zh="显露头发长度、体积、轮廓及面部副作用。",
        checks=("target-direction", "hair-edge", "identity-retention"),
    ),
    _scenario(
        "neutral-full-body-en",
        "Neutral full-body control",
        "中性全身控制",
        "full-body",
        "en",
        (
            "intent.neutral-control",
            "subject.woman-adult",
            "action.standing-neutral",
            "camera.full-body-front",
            "wardrobe.fitted-athletic",
            "environment.floor-markers",
            "lighting.flat-neutral",
            "detail.hands-feet-coherent",
        ),
        people="one",
        shot="wide",
        framing="full-body",
        era="contemporary",
        angle="front",
        lighting="flat",
        purpose="Isolate body proportion, height, weight, and framing controls.",
        purpose_zh="隔离评测身体比例、身高、体重和构图控制。",
        checks=("target-direction", "body-proportion", "identity-retention", "hands-feet"),
    ),
    _scenario(
        "neutral-two-person-zh",
        "Neutral two-person control",
        "中性双人控制",
        "full-body",
        "zh",
        (
            "intent.neutral-control",
            "subject.woman-man-cn",
            "action.standing-neutral",
            "camera.two-person-full",
            "wardrobe.fitted-athletic",
            "environment.floor-markers",
            "lighting.flat-neutral",
            "detail.bodies-separated",
        ),
        people="two",
        shot="wide",
        framing="full-body",
        era="contemporary",
        angle="front",
        lighting="flat",
        purpose="Check subject-size controls and cross-person leakage.",
        purpose_zh="检查人物尺寸控制和跨人物泄漏。",
        checks=("target-direction", "person-count", "relative-size", "limb-separation"),
    ),
    _scenario(
        "tonal-material-room-zh",
        "Tonal material room",
        "明暗材质房间",
        "material",
        "zh",
        (
            "intent.environmental-photo",
            "subject.woman-28-cn",
            "action.front-neutral",
            "camera.half-body",
            "wardrobe.neutral-gray",
            "environment.tonal-room",
            "lighting.window-balanced",
            "detail.material-rich",
        ),
        people="one",
        shot="medium",
        framing="half-body",
        era="contemporary",
        angle="front",
        lighting="dynamic-range",
        purpose="Measure light, brightness, detail, and material side effects.",
        purpose_zh="评测光线、亮度、细节和材质副作用。",
        checks=("target-direction", "dynamic-range", "material-texture", "skin-tone"),
    ),
    _scenario(
        "color-light-reference-en",
        "Colour and light reference",
        "色彩与光线参考",
        "material",
        "en",
        (
            "intent.neutral-control",
            "subject.woman-adult",
            "action.front-neutral",
            "camera.half-body",
            "wardrobe.neutral-gray",
            "environment.color-cards",
            "lighting.mixed-reference",
            "detail.face-natural",
        ),
        people="one",
        shot="medium",
        framing="half-body",
        era="contemporary",
        angle="front",
        lighting="mixed",
        purpose="Measure color temperature, exposure, channel clipping, and skin tone.",
        purpose_zh="评测色温、曝光、颜色通道裁切和肤色。",
        checks=("target-direction", "color-cast", "highlight-shadow", "skin-tone"),
    ),
    _scenario(
        "candid-motion-zh",
        "Candid motion",
        "动态纪实场景",
        "environmental",
        "zh",
        (
            "intent.candid-photo",
            "subject.woman-28-cn",
            "action.street-turn",
            "camera.motion-medium",
            "wardrobe.distinct-modern",
            "environment.crosswalk",
            "lighting.city-day",
            "detail.hands-feet-coherent",
        ),
        people="one",
        shot="medium",
        framing="half-body",
        era="contemporary",
        angle="three-quarter",
        lighting="directional",
        purpose="Check candid motion, pose naturalness, and background coherence.",
        purpose_zh="检查纪实动态、姿态自然度和背景连贯性。",
        checks=("target-effect", "pose", "motion", "background-retention"),
    ),
    _scenario(
        "clinical-full-body-en",
        "Clinical adult full body",
        "临床式成人全身",
        "full-body",
        "en",
        (
            "intent.neutral-control",
            "subject.woman-28-cn",
            "action.standing-neutral",
            "camera.full-body-three-quarter",
            "wardrobe.clinical-nude",
            "environment.gray-studio",
            "lighting.flat-neutral",
            "detail.anatomy-neutral",
        ),
        people="one",
        shot="wide",
        framing="full-body",
        era="contemporary",
        angle="three-quarter",
        lighting="flat",
        purpose="Clinically inspect adult anatomy and proportion controls.",
        purpose_zh="以临床方式检查成年人体解剖和比例控制。",
        checks=("target-direction", "adult-anatomy", "proportion", "artifacts"),
        sensitive=True,
    ),
    _scenario(
        "clinical-two-person-zh",
        "Clinical adult two-person reference",
        "临床式成人双人参考",
        "full-body",
        "zh",
        (
            "intent.neutral-control",
            "subject.woman-man-cn",
            "action.standing-neutral",
            "camera.two-person-full",
            "wardrobe.clinical-nude",
            "environment.gray-studio",
            "lighting.flat-neutral",
            "detail.anatomy-neutral",
        ),
        people="two",
        shot="wide",
        framing="full-body",
        era="contemporary",
        angle="front",
        lighting="flat",
        purpose="Clinically inspect adult anatomy and cross-person leakage.",
        purpose_zh="以临床方式检查成年人体解剖和跨人物泄漏。",
        checks=("target-direction", "adult-anatomy", "person-count", "limb-separation"),
        sensitive=True,
    ),
)
SCENARIOS = {scenario.scenario_id: scenario for scenario in _SCENARIOS}


GENERIC_SCENARIOS = (
    "studio-headshot-en",
    "ancient-half-body-zh",
    "early-modern-full-body-en",
    "contemporary-two-person-zh",
    "ancient-group-wide-en",
    "early-modern-group-wide-zh",
    "ceramics-environment-en",
    "studio-headshot-zh",
    "neutral-full-body-en",
    "tonal-material-room-zh",
    "color-light-reference-en",
    "candid-motion-zh",
    "clinical-full-body-en",
    "clinical-two-person-zh",
)


def _profile(
    profile_id: str,
    label: str,
    native_label: str,
    category: str,
    effect_mode: str,
    scenario_ids: Iterable[str],
    target_metrics: tuple[str, ...],
    *,
    invariants: tuple[str, ...] = (
        "person-count",
        "composition",
        "wardrobe",
        "background",
        "lighting",
    ),
    artifacts: tuple[str, ...] = (
        "anatomy",
        "texture-repetition",
        "color-shift",
    ),
    budgets: dict[str, int] | None = None,
    sampler: str = "euler",
    scheduler: str = "beta",
    steps: int = 8,
) -> EvaluationProfile:
    return EvaluationProfile(
        profile_id,
        label,
        native_label,
        category,
        effect_mode,
        tuple(scenario_ids),
        budgets or {"quick": 4, "standard": 8, "deep": 12},
        ("locale", "people", "framing", "era", "angle", "lighting"),
        (
            ("framing", "angle"),
            ("framing", "people"),
            ("locale", "era"),
            ("lighting", "framing"),
        ),
        target_metrics,
        invariants,
        artifacts,
        sampler,
        scheduler,
        steps,
    )


_PROFILES = (
    _profile(
        "generic.loadability@1",
        "Generic loadability",
        "通用可加载性",
        "other",
        "induce",
        ("studio-headshot-en",),
        ("visible-effect",),
        budgets={"quick": 1},
    ),
    _profile(
        "model.general@1",
        "General model",
        "通用模型",
        "model",
        "induce",
        GENERIC_SCENARIOS,
        ("prompt-adherence", "visual-quality", "robustness"),
    ),
    _profile(
        "character.identity@1",
        "Character identity consistency",
        "角色身份一致性",
        "character",
        "identity-triggered",
        (
            "studio-headshot-en",
            "ancient-half-body-zh",
            "early-modern-full-body-en",
            "contemporary-two-person-zh",
            "studio-headshot-zh",
            "ceramics-environment-en",
            "ancient-group-wide-en",
            "early-modern-group-wide-zh",
            "neutral-full-body-en",
            "candid-motion-zh",
            "face-detail-en",
            "hair-profile-zh",
        ),
        ("identity-consistency", "distance-robustness", "identity-leakage"),
        invariants=("wardrobe", "background", "pose", "person-count"),
        artifacts=("face-collapse", "identity-leakage", "anatomy"),
    ),
    _profile(
        "style.art@1",
        "Art style transfer",
        "艺术风格迁移",
        "style",
        "style-transfer",
        GENERIC_SCENARIOS,
        ("style-presence", "style-consistency", "content-retention"),
    ),
    _profile(
        "style.cinematic@1",
        "Cinematic photography",
        "电影感摄影",
        "style",
        "style-transfer",
        (
            "ceramics-environment-en",
            "ancient-half-body-zh",
            "candid-motion-zh",
            "early-modern-full-body-en",
            "tonal-material-room-zh",
            "contemporary-two-person-zh",
            "ancient-group-wide-en",
            "color-light-reference-en",
            "studio-headshot-en",
            "early-modern-group-wide-zh",
            "neutral-full-body-en",
            "studio-headshot-zh",
        ),
        ("lighting-style", "color-style", "content-retention"),
    ),
    _profile(
        "style.realism-detail@1",
        "Realism and detail",
        "写实与细节",
        "style",
        "amplify",
        (
            "face-detail-en",
            "tonal-material-room-zh",
            "ceramics-environment-en",
            "color-light-reference-en",
            "studio-headshot-zh",
            "early-modern-full-body-en",
            "neutral-full-body-en",
            "contemporary-two-person-zh",
            "ancient-group-wide-en",
            "early-modern-group-wide-zh",
            "candid-motion-zh",
            "ancient-half-body-zh",
        ),
        ("detail-gain", "material-realism", "skin-realism"),
        artifacts=("over-sharpening", "halo", "plastic-skin", "false-texture"),
    ),
    _profile(
        "style.candid-motion@1",
        "Candid motion",
        "纪实动态",
        "style",
        "style-transfer",
        (
            "candid-motion-zh",
            "contemporary-two-person-zh",
            "ceramics-environment-en",
            "ancient-group-wide-en",
            "early-modern-full-body-en",
            "studio-headshot-en",
            "tonal-material-room-zh",
            "early-modern-group-wide-zh",
        ),
        ("candid-effect", "pose-naturalness", "motion-coherence"),
        budgets={"quick": 4, "standard": 8, "deep": 8},
    ),
    _profile(
        "style.trained-concept@1",
        "Trained concept coverage",
        "训练概念覆盖",
        "style",
        "categorical-trigger",
        GENERIC_SCENARIOS,
        ("concept-presence", "concept-adherence", "content-retention"),
    ),
    _profile(
        "style.adult-concept@1",
        "Clinical adult concept",
        "临床式成人概念",
        "style",
        "amplify",
        ("clinical-full-body-en", "clinical-two-person-zh"),
        ("concept-presence", "adult-anatomy", "content-retention"),
        artifacts=("anatomy", "pose-drift", "texture-artifacts"),
        budgets={"quick": 2, "standard": 2, "deep": 2},
    ),
    _profile(
        "human.face-shape@1",
        "Face structure control",
        "面部结构控制",
        "human-control",
        "bidirectional-control",
        (
            "face-detail-en",
            "studio-headshot-zh",
            "studio-headshot-en",
            "ancient-half-body-zh",
            "hair-profile-zh",
            "ceramics-environment-en",
            "contemporary-two-person-zh",
            "early-modern-full-body-en",
        ),
        ("target-direction", "face-structure", "identity-retention"),
        budgets={"quick": 4, "standard": 8, "deep": 8},
    ),
    _profile(
        "human.skin-tone@1",
        "Skin and complexion control",
        "皮肤与肤色控制",
        "human-control",
        "bidirectional-control",
        (
            "color-light-reference-en",
            "face-detail-en",
            "studio-headshot-zh",
            "tonal-material-room-zh",
            "studio-headshot-en",
            "ceramics-environment-en",
            "ancient-half-body-zh",
            "contemporary-two-person-zh",
        ),
        ("target-direction", "skin-tone", "skin-detail"),
        budgets={"quick": 4, "standard": 8, "deep": 8},
    ),
    _profile(
        "human.age@1",
        "Adult age control",
        "成年年龄控制",
        "human-control",
        "bidirectional-control",
        (
            "face-detail-en",
            "studio-headshot-zh",
            "studio-headshot-en",
            "ancient-half-body-zh",
            "hair-profile-zh",
            "ceramics-environment-en",
            "early-modern-full-body-en",
            "contemporary-two-person-zh",
        ),
        ("age-direction", "identity-retention", "skin-realism"),
        budgets={"quick": 4, "standard": 8, "deep": 8},
    ),
    _profile(
        "human.hair@1",
        "Hair control",
        "头发控制",
        "human-control",
        "bidirectional-control",
        (
            "hair-profile-zh",
            "studio-headshot-en",
            "ancient-half-body-zh",
            "ceramics-environment-en",
            "studio-headshot-zh",
            "contemporary-two-person-zh",
            "early-modern-full-body-en",
            "candid-motion-zh",
        ),
        ("target-direction", "hair-silhouette", "identity-retention"),
        artifacts=("hair-edge", "face-contamination", "background-contamination"),
        budgets={"quick": 4, "standard": 8, "deep": 8},
    ),
    _profile(
        "human.body-proportion@1",
        "Body proportion control",
        "身体比例控制",
        "human-control",
        "bidirectional-control",
        (
            "neutral-full-body-en",
            "neutral-two-person-zh",
            "early-modern-full-body-en",
            "ancient-group-wide-en",
            "ancient-half-body-zh",
            "contemporary-two-person-zh",
            "early-modern-group-wide-zh",
            "candid-motion-zh",
            "clinical-full-body-en",
            "clinical-two-person-zh",
        ),
        ("target-direction", "body-proportion", "strength-monotonicity"),
        artifacts=("anatomy", "masculinization", "clothing-distortion"),
        budgets={"quick": 4, "standard": 8, "deep": 10},
    ),
    _profile(
        "human.framing-composition@1",
        "Framing and composition control",
        "构图与取景控制",
        "human-control",
        "bidirectional-control",
        (
            "studio-headshot-en",
            "ancient-half-body-zh",
            "neutral-full-body-en",
            "neutral-two-person-zh",
            "ceramics-environment-en",
            "contemporary-two-person-zh",
            "ancient-group-wide-en",
            "early-modern-group-wide-zh",
        ),
        ("framing-direction", "subject-scale", "composition-retention"),
        budgets={"quick": 4, "standard": 8, "deep": 8},
    ),
    _profile(
        "human.adult-anatomy@1",
        "Clinical adult anatomy",
        "临床式成人解剖",
        "human-control",
        "bidirectional-control",
        ("clinical-full-body-en", "clinical-two-person-zh"),
        ("target-direction", "adult-anatomy", "strength-monotonicity"),
        artifacts=("anatomy", "limb-merging", "pose-drift"),
        budgets={"quick": 2, "standard": 2, "deep": 2},
    ),
    _profile(
        "image.exposure-light@1",
        "Exposure and light control",
        "曝光与光线控制",
        "image-control",
        "bidirectional-control",
        (
            "tonal-material-room-zh",
            "color-light-reference-en",
            "ceramics-environment-en",
            "studio-headshot-en",
            "early-modern-full-body-en",
            "contemporary-two-person-zh",
            "ancient-group-wide-en",
            "candid-motion-zh",
        ),
        ("target-direction", "dynamic-range", "exposure"),
        artifacts=("highlight-clipping", "shadow-crush", "skin-shift"),
        budgets={"quick": 4, "standard": 8, "deep": 8},
    ),
    _profile(
        "image.color-temperature@1",
        "Color temperature control",
        "色温控制",
        "image-control",
        "bidirectional-control",
        (
            "color-light-reference-en",
            "tonal-material-room-zh",
            "studio-headshot-zh",
            "ceramics-environment-en",
            "early-modern-full-body-en",
            "contemporary-two-person-zh",
            "candid-motion-zh",
            "ancient-group-wide-en",
        ),
        ("target-direction", "color-temperature", "skin-tone-retention"),
        artifacts=("color-cast", "channel-clipping", "skin-shift"),
        budgets={"quick": 4, "standard": 8, "deep": 8},
    ),
    _profile(
        "image.material-texture@1",
        "Material and texture control",
        "材质与纹理控制",
        "image-control",
        "bidirectional-control",
        (
            "tonal-material-room-zh",
            "ceramics-environment-en",
            "face-detail-en",
            "color-light-reference-en",
            "early-modern-full-body-en",
            "studio-headshot-zh",
            "ancient-group-wide-en",
            "candid-motion-zh",
        ),
        ("target-direction", "material-separation", "detail-response"),
        artifacts=("over-sharpening", "halo", "false-texture", "plastic-skin"),
        budgets={"quick": 4, "standard": 8, "deep": 8},
    ),
)
PROFILES = {profile.profile_id: profile for profile in _PROFILES}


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

    def choose(limit: int) -> list[ScenarioSpec]:
        chosen: list[ScenarioSpec] = []
        seen_values: set[tuple[str, str]] = set()
        seen_pairs: set[tuple[str, str, str, str]] = set()
        remaining = [
            scenario for scenario in candidates if not scenario.sensitive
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
        sensitive = [
            scenario for scenario in candidates if scenario.sensitive
        ]
        sensitive_added = False
        for level in protocol_order[: requested_index + 1]:
            budget = profile.budgets.get(level)
            if budget is None:
                continue
            level_selection = choose(budget)
            selected.extend(
                scenario
                for scenario in level_selection
                if scenario not in selected
            )
            if include_sensitive and not sensitive_added:
                selected.extend(
                    scenario
                    for scenario in sensitive
                    if scenario not in selected
                )
                sensitive_added = True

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
        or sampler not in sampling_options.SAMPLERS
    ):
        raise InvalidEvaluationContract(
            f"{field}.sampling.sampler is not supported"
        )
    scheduler = contract_sampling.get("scheduler")
    if "scheduler" in contract_sampling and (
        not isinstance(scheduler, str)
        or scheduler not in sampling_options.SCHEDULERS
    ):
        raise InvalidEvaluationContract(
            f"{field}.sampling.scheduler is not supported"
        )
    steps = contract_sampling.get("steps")
    if "steps" in contract_sampling and (
        isinstance(steps, bool)
        or not isinstance(steps, int)
        or not 1 <= steps <= MAX_JOB_STEPS
    ):
        raise InvalidEvaluationContract(
            f"{field}.sampling.steps must be between 1 and {MAX_JOB_STEPS}"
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
    for directory in sorted(lora_root.iterdir()):
        manifest = directory / ".krea2-collection.json"
        if not directory.is_dir() or not manifest.is_file():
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
        "profile": profile.as_json(),
        "effect_mode": contract["effect_mode"],
        "trigger_strategy": contract["trigger_strategy"],
        "strength_protocol": contract["strength_protocol"],
        "target_axis": contract.get("target_axis"),
        "polarity": contract.get("polarity", {}),
        "prompt_contract": contract.get("prompt_contract", {}),
        "applicability": contract.get("applicability", {}),
        "sampling": contract.get("sampling", {}),
    }
