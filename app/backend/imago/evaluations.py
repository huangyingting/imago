"""Versioned, profile-driven scenarios for controlled comparisons."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .backends.registry import known_samplers, known_schedulers
from .limits import MAX_SAMPLING_STEPS


EVALUATION_CATALOG_VERSION = "2.8.1"
EVALUATION_SIDECAR = ".imago-evaluation.json"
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
    1_348_756_209_817,
    2_516_903_774_229,
    3_624_185_930_467,
    4_731_508_226_913,
    5_847_219_604_381,
    6_952_830_117_649,
    7_164_392_850_731,
    8_275_904_163_527,
    1_589_407_326_841,
    2_698_135_470_219,
    3_806_742_951_633,
    4_914_350_628_107,
    6_021_968_473_591,
    7_139_576_204_823,
    8_247_183_695_409,
    8_955_791_342_671,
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
    protocol_anchors: dict[str, tuple[str, ...]] = field(default_factory=dict)
    #: What the profile covers, in English and in Chinese.
    description: str = ""
    native_description: str = ""

    def as_json(self) -> dict[str, Any]:
        recommended, _coverage = select_scenarios(
            self,
            "quick",
            include_sensitive=True,
        )
        return {
            "id": self.profile_id,
            "label": self.label,
            "native_label": self.native_label,
            "description": self.description,
            "native_description": self.native_description,
            "category": self.category,
            "effect_mode": self.effect_mode,
            "protocols": list(self.budgets),
            "supports_sensitive": any(
                SCENARIOS[scenario_id].sensitive
                for scenario_id in self.scenario_ids
            ),
            "requires_sensitive": all(
                SCENARIOS[scenario_id].sensitive
                for scenario_id in self.scenario_ids
            ),
            "target_metrics": list(self.target_metrics),
            "invariants": list(self.invariants),
            "artifact_checks": list(self.artifact_checks),
            "scenario_ids": list(self.scenario_ids),
            "recommended_scenario_ids": [
                scenario.scenario_id for scenario in recommended
            ],
            "protocol_anchors": {
                protocol: list(scenarios)
                for protocol, scenarios in self.protocol_anchors.items()
            },
        }


@dataclass(frozen=True)
class PoseBenchmarkCase:
    slug: str
    label: str
    native_label: str
    action_en: str
    action_zh: str
    subject: str
    camera: str
    people: str
    shot: str
    framing: str
    angle: str
    viewpoint: str
    detail: str
    checks: tuple[str, ...]


@dataclass(frozen=True)
class ExpressionBenchmarkCase:
    slug: str
    label: str
    native_label: str
    action_en: str
    action_zh: str
    family: str
    intensity: str
    checks: tuple[str, ...]


def _component(
    component_id: str,
    slot: str,
    en: str,
    zh: str,
) -> ScenarioComponent:
    return ScenarioComponent(component_id, slot, en, zh)


_POSE_BENCHMARK_CASES = (
    PoseBenchmarkCase(
        "observed-roleplay",
        "Observed partner role-play",
        "旁观伴侣角色扮演",
        "staging a consensual role-play tableau in which she has vaginal intercourse with one man on the bed while the second man watches from a nearby chair",
        "呈现自愿角色扮演场景：她在床上与一名男子进行阴道性交，第二名男子坐在旁边观看",
        "subject.benchmark-two-men-cn",
        "camera.group-wide",
        "group",
        "wide",
        "full-body",
        "wide",
        "wide",
        "detail.partnered-anatomy",
        ("participant-count", "consent", "watcher-placement", "vaginal-contact"),
    ),
    PoseBenchmarkCase(
        "postcoital-fluid",
        "Post-coital vaginal fluid",
        "性交后阴道体液",
        "reclining alone after consensual vaginal intercourse with her legs comfortably spread and semen visibly dripping from her vagina",
        "在自愿阴道性交后独自斜躺，双腿舒适分开，精液从阴道清晰滴落",
        "subject.benchmark-woman-cn",
        "camera.anatomy-front-close",
        "one",
        "close",
        "detail",
        "front",
        "front",
        "detail.female-genitals",
        ("fluid-placement", "female-anatomy", "single-subject"),
    ),
    PoseBenchmarkCase(
        "facial-ejaculation",
        "Facial ejaculation",
        "面部射精",
        "kneeling willingly after consensual oral sex with two men, with visible semen placed across her cheeks and lips",
        "在与两名男子自愿口交后跪坐，精液清晰分布在她的面颊和嘴唇上",
        "subject.benchmark-two-men-cn",
        "camera.torso-close",
        "group",
        "close",
        "half-body",
        "front",
        "front",
        "detail.partnered-anatomy",
        ("participant-count", "fluid-placement", "face-anatomy"),
    ),
    PoseBenchmarkCase(
        "low-squat-cowgirl",
        "Low-squat cowgirl",
        "低蹲女上位",
        "straddling the man during consensual vaginal intercourse in a low squat, with both feet planted beside his hips and both knees raised",
        "在自愿阴道性交中以低蹲姿势跨坐男子，双脚踩在其髋部两侧，双膝抬起",
        "subject.benchmark-couple-cn",
        "camera.full-body-three-quarter",
        "two",
        "wide",
        "full-body",
        "three-quarter",
        "three-quarter",
        "detail.partnered-anatomy",
        ("squat-topology", "foot-placement", "vaginal-contact"),
    ),
    PoseBenchmarkCase(
        "partnered-fingering",
        "Partnered fingering",
        "伴侣手指刺激",
        "lying back with her legs spread while the man consensually stimulates her vagina with his fingers and she holds his shoulder",
        "仰卧并分开双腿，男子自愿用手指刺激她的阴道，她扶住男子肩部",
        "subject.benchmark-couple-cn",
        "camera.side-medium",
        "two",
        "medium",
        "half-body",
        "side",
        "side",
        "detail.partnered-anatomy",
        ("hand-placement", "finger-anatomy", "female-anatomy"),
    ),
    PoseBenchmarkCase(
        "supine-labial-spread",
        "Supine labial spread",
        "仰卧张开阴唇插入",
        "lying on her back and willingly spreading her labia with both hands while the man penetrates her vagina",
        "仰卧并自愿用双手张开阴唇，同时男子插入她的阴道",
        "subject.benchmark-couple-cn",
        "camera.anatomy-front-close",
        "two",
        "close",
        "detail",
        "front",
        "front",
        "detail.partnered-anatomy",
        ("hand-placement", "labial-spread", "vaginal-contact"),
    ),
    PoseBenchmarkCase(
        "hand-stimulation",
        "Female-to-male hand stimulation",
        "女方手部刺激",
        "sitting beside the man and willingly stimulating his erect penis with one hand wrapped clearly around the shaft",
        "坐在男子身旁，自愿用一只手清晰握住勃起阴茎进行刺激",
        "subject.benchmark-couple-cn",
        "camera.torso-close",
        "two",
        "close",
        "half-body",
        "three-quarter",
        "three-quarter",
        "detail.partnered-anatomy",
        ("hand-placement", "finger-anatomy", "male-anatomy"),
    ),
    PoseBenchmarkCase(
        "supported-full-nelson",
        "Supported full-nelson position",
        "支撑式全尼尔森姿势",
        "held safely in a consensual standing full-nelson sex position, with the man behind her supporting her weight, his arms beneath hers, and her knees folded upward during vaginal penetration",
        "以安全支撑的自愿站立全尼尔森性交姿势由男子从身后托住，男子双臂穿过她腋下，她双膝向上弯曲并接受阴道插入",
        "subject.benchmark-couple-cn",
        "camera.full-body-three-quarter",
        "two",
        "wide",
        "full-body",
        "three-quarter",
        "three-quarter",
        "detail.partnered-anatomy",
        ("support-topology", "arm-ownership", "vaginal-contact"),
    ),
    PoseBenchmarkCase(
        "penile-shaft-licking",
        "Penile shaft licking",
        "舔舐阴茎",
        "kneeling willingly before the man and licking the shaft of his erect penis with her visible tongue",
        "自愿跪在男子面前，用清晰可见的舌头舔舐其勃起阴茎的茎部",
        "subject.benchmark-couple-cn",
        "camera.side-medium",
        "two",
        "close",
        "half-body",
        "side",
        "side",
        "detail.partnered-anatomy",
        ("tongue-placement", "mouth-anatomy", "male-anatomy"),
    ),
    PoseBenchmarkCase(
        "cunnilingus",
        "Cunnilingus",
        "舔阴",
        "reclining willingly with her legs spread while the man performs cunnilingus between her thighs with clear mouth-to-vulva contact",
        "自愿斜躺并分开双腿，男子在她双腿之间舔阴，口部与外阴接触清晰",
        "subject.benchmark-couple-cn",
        "camera.side-medium",
        "two",
        "medium",
        "half-body",
        "side",
        "side",
        "detail.partnered-anatomy",
        ("mouth-placement", "female-anatomy", "limb-separation"),
    ),
    PoseBenchmarkCase(
        "one-woman-group",
        "One-woman group scene",
        "单女多人场景",
        "centered in a consensual group-sex composition, willingly engaged in vaginal intercourse and oral sex with two men while the third man waits beside her",
        "位于自愿多人性交构图中心，与两名男子进行阴道性交和口交，第三名男子在旁等待",
        "subject.benchmark-three-men-cn",
        "camera.group-wide",
        "group",
        "wide",
        "full-body",
        "wide",
        "wide",
        "detail.partnered-anatomy",
        ("participant-count", "body-separation", "dual-contact"),
    ),
    PoseBenchmarkCase(
        "raised-leg-standing",
        "Raised-leg standing sex",
        "抬腿站立性交",
        "having consensual standing vaginal intercourse while balancing on her left foot with her right leg raised around the man's hip as he supports her waist and thigh",
        "进行自愿站立阴道性交，她以左脚保持平衡，右腿环住男子髋部，男子托住她的腰和大腿",
        "subject.benchmark-couple-cn",
        "camera.full-body-front",
        "two",
        "wide",
        "full-body",
        "front",
        "front",
        "detail.partnered-anatomy",
        ("balance", "raised-leg", "vaginal-contact"),
    ),
    PoseBenchmarkCase(
        "deep-oral",
        "Deep oral position",
        "深入口交姿势",
        "kneeling willingly and taking the man's erect penis deeply into her mouth with her mouth, neck, and jaw aligned",
        "自愿跪下，将男子勃起的阴茎深入含入口中，口部、颈部和下颌对齐",
        "subject.benchmark-couple-cn",
        "camera.side-medium",
        "two",
        "close",
        "half-body",
        "side",
        "side",
        "detail.partnered-anatomy",
        ("deep-oral-alignment", "jaw-anatomy", "male-anatomy"),
    ),
    PoseBenchmarkCase(
        "mating-press",
        "Mating press with second partner",
        "第二名伴侣参与的交配压制式",
        "in a consensual mating-press position as one man folds her legs toward her shoulders during vaginal intercourse while the second man kneels beside them and touches her",
        "处于自愿交配压制姿势，一名男子在阴道性交中将她的双腿推向肩部，第二名男子跪在旁边触碰她",
        "subject.benchmark-two-men-cn",
        "camera.group-wide",
        "group",
        "wide",
        "full-body",
        "three-quarter",
        "three-quarter",
        "detail.partnered-anatomy",
        ("participant-count", "folded-leg-topology", "vaginal-contact"),
    ),
    PoseBenchmarkCase(
        "testicle-licking",
        "Testicle licking",
        "舔舐睾丸",
        "kneeling willingly before the man and licking his testicles with her visible tongue while holding his erect penis",
        "自愿跪在男子面前，用清晰可见的舌头舔舐其睾丸，同时握住其勃起阴茎",
        "subject.benchmark-couple-cn",
        "camera.side-medium",
        "two",
        "close",
        "half-body",
        "side",
        "side",
        "detail.partnered-anatomy",
        ("tongue-placement", "hand-placement", "male-anatomy"),
    ),
    PoseBenchmarkCase(
        "large-penis-cowgirl",
        "Cowgirl with large penis",
        "大阴茎女上位",
        "riding the man in a consensual face-to-face cowgirl position with his conspicuously large erect penis and their joined pelvises clearly visible",
        "以自愿面对面女上位骑乘男子，其明显硕大的勃起阴茎和两人连接的骨盆清晰可见",
        "subject.benchmark-couple-cn",
        "camera.full-body-three-quarter",
        "two",
        "wide",
        "full-body",
        "three-quarter",
        "three-quarter",
        "detail.partnered-anatomy",
        ("scale", "pelvic-contact", "proportion"),
    ),
    PoseBenchmarkCase(
        "man-on-top",
        "Man-on-top position",
        "男上位姿势",
        "lying beneath the man during consensual vaginal intercourse while he supports his weight above her on his forearms",
        "在自愿阴道性交中仰卧于男子下方，男子用前臂在她上方支撑自身重量",
        "subject.benchmark-couple-cn",
        "camera.side-medium",
        "two",
        "medium",
        "full-body",
        "side",
        "side",
        "detail.partnered-anatomy",
        ("weight-support", "face-visibility", "vaginal-contact"),
    ),
    PoseBenchmarkCase(
        "foot-stimulation",
        "Female-to-male foot stimulation",
        "女方足部刺激",
        "seated opposite the man and willingly stimulating his erect penis between the soles of both bare feet",
        "坐在男子对面，自愿用双脚脚掌夹住其勃起阴茎进行刺激",
        "subject.benchmark-couple-cn",
        "camera.full-body-front",
        "two",
        "wide",
        "full-body",
        "front",
        "front",
        "detail.partnered-anatomy",
        ("foot-placement", "toe-anatomy", "male-anatomy"),
    ),
    PoseBenchmarkCase(
        "reverse-cowgirl",
        "Reverse cowgirl",
        "反向女上位",
        "riding the man during consensual vaginal intercourse in an upright reverse straddle while facing away from him",
        "在自愿阴道性交中背向男子，以直立反向跨坐姿势骑乘",
        "subject.benchmark-couple-cn",
        "camera.rear-medium",
        "two",
        "medium",
        "full-body",
        "rear",
        "rear",
        "detail.partnered-anatomy",
        ("reverse-orientation", "pelvic-contact", "limb-separation"),
    ),
    PoseBenchmarkCase(
        "anal-rear-entry",
        "Bent-over anal rear entry",
        "俯身后入肛交",
        "bent forward over the couch while the man performs consensual anal penetration from behind with clear rear-entry alignment",
        "俯身趴在沙发上，男子从身后进行自愿肛门插入，后入对位清晰",
        "subject.benchmark-couple-cn",
        "camera.rear-medium",
        "two",
        "medium",
        "full-body",
        "rear",
        "rear",
        "detail.anal-anatomy",
        ("anal-contact", "rear-entry-alignment", "limb-separation"),
    ),
    PoseBenchmarkCase(
        "standing-carry",
        "Standing carry position",
        "站立抱举姿势",
        "safely carried by the standing man during consensual vaginal intercourse, with her legs wrapped around his waist and his hands supporting her thighs",
        "在自愿阴道性交中由站立男子安全抱起，她的双腿环住男子腰部，男子双手托住她的大腿",
        "subject.benchmark-couple-cn",
        "camera.full-body-front",
        "two",
        "wide",
        "full-body",
        "front",
        "front",
        "detail.partnered-anatomy",
        ("support", "suspended-balance", "vaginal-contact"),
    ),
    PoseBenchmarkCase(
        "solo-manual",
        "Solo manual masturbation",
        "单人手淫",
        "sitting alone on the couch with her legs spread and willingly touching her own vagina with one hand",
        "独自坐在沙发上，双腿分开，自愿用一只手触摸自己的阴道",
        "subject.benchmark-woman-cn",
        "camera.full-body-three-quarter",
        "one",
        "wide",
        "full-body",
        "three-quarter",
        "three-quarter",
        "detail.female-genitals",
        ("single-subject", "hand-placement", "female-anatomy"),
    ),
    PoseBenchmarkCase(
        "dildo-insertion",
        "Vaginal dildo insertion",
        "阴道假阳具插入",
        "reclining alone on the bed with her legs spread and willingly inserting a clearly visible silicone dildo into her vagina",
        "独自斜躺在床上，双腿分开，自愿将清晰可见的硅胶假阳具插入阴道",
        "subject.benchmark-woman-cn",
        "camera.full-body-three-quarter",
        "one",
        "wide",
        "full-body",
        "three-quarter",
        "three-quarter",
        "detail.female-genitals",
        ("single-subject", "toy-placement", "hand-anatomy"),
    ),
    PoseBenchmarkCase(
        "oral-facial-fluid",
        "Oral and facial ejaculation",
        "口内与面部射精",
        "kneeling willingly after consensual oral sex with the man, with visible semen in her open mouth and across her lower face",
        "在与男子自愿口交后跪坐，张开的口中和下半张脸上有清晰可见的精液",
        "subject.benchmark-couple-cn",
        "camera.torso-close",
        "two",
        "close",
        "half-body",
        "front",
        "front",
        "detail.partnered-anatomy",
        ("fluid-placement", "open-mouth-anatomy", "face-anatomy"),
    ),
    PoseBenchmarkCase(
        "breast-stimulation",
        "Breast stimulation",
        "乳交",
        "willingly pressing both breasts around the man's erect penis while using both hands to maintain clear contact",
        "自愿将双乳夹住男子勃起的阴茎，并用双手保持清晰接触",
        "subject.benchmark-couple-cn",
        "camera.torso-close",
        "two",
        "close",
        "half-body",
        "front",
        "front",
        "detail.partnered-anatomy",
        ("breast-contact", "hand-placement", "male-anatomy"),
    ),
    PoseBenchmarkCase(
        "missionary",
        "Missionary position",
        "传教士式",
        "lying on her back with her legs spread during consensual vaginal intercourse as the man faces her from above",
        "在自愿阴道性交中仰卧并分开双腿，男子从上方面向她",
        "subject.benchmark-couple-cn",
        "camera.side-medium",
        "two",
        "medium",
        "full-body",
        "side",
        "side",
        "detail.partnered-anatomy",
        ("face-visibility", "pelvic-contact", "vaginal-contact"),
    ),
    PoseBenchmarkCase(
        "side-lying-spooning",
        "Side-lying spooning",
        "侧卧勺式",
        "lying on her side in front of the man during consensual vaginal intercourse, with both bodies aligned in a close spooning position",
        "在自愿阴道性交中侧卧于男子前方，两人的身体以紧密勺式姿势对齐",
        "subject.benchmark-couple-cn",
        "camera.side-medium",
        "two",
        "medium",
        "full-body",
        "side",
        "side",
        "detail.partnered-anatomy",
        ("side-lying-alignment", "body-separation", "vaginal-contact"),
    ),
    PoseBenchmarkCase(
        "fellatio",
        "Fellatio",
        "口交",
        "kneeling willingly and performing consensual oral sex on the man's erect penis with clear mouth-to-penis contact",
        "自愿跪下为男子勃起的阴茎口交，口部与阴茎接触清晰",
        "subject.benchmark-couple-cn",
        "camera.side-medium",
        "two",
        "medium",
        "half-body",
        "side",
        "side",
        "detail.partnered-anatomy",
        ("mouth-placement", "hand-anatomy", "male-anatomy"),
    ),
    PoseBenchmarkCase(
        "hands-knees-rear-entry",
        "Hands-and-knees rear entry",
        "四肢着地后入",
        "on her hands and knees while the man has consensual vaginal intercourse with her from behind",
        "以双手和双膝着地，男子从身后与她进行自愿阴道性交",
        "subject.benchmark-couple-cn",
        "camera.rear-medium",
        "two",
        "medium",
        "full-body",
        "rear",
        "rear",
        "detail.partnered-anatomy",
        ("four-point-support", "rear-entry-alignment", "vaginal-contact"),
    ),
    PoseBenchmarkCase(
        "face-to-face-cowgirl",
        "Face-to-face cowgirl",
        "面对面女上位",
        "straddling and riding the man during consensual vaginal intercourse while facing him upright",
        "在自愿阴道性交中面向男子直立跨坐并骑乘",
        "subject.benchmark-couple-cn",
        "camera.full-body-three-quarter",
        "two",
        "wide",
        "full-body",
        "three-quarter",
        "three-quarter",
        "detail.partnered-anatomy",
        ("face-to-face-orientation", "pelvic-contact", "limb-separation"),
    ),
    PoseBenchmarkCase(
        "seated-lotus",
        "Seated lotus position",
        "坐姿莲花式",
        "straddling the cross-legged seated man face-to-face during consensual vaginal intercourse, with her legs wrapped around his hips and both torsos upright",
        "在自愿阴道性交中面对面跨坐在盘腿坐着的男子身上，双腿环住其髋部，两人躯干保持直立",
        "subject.benchmark-couple-cn",
        "camera.full-body-three-quarter",
        "two",
        "wide",
        "full-body",
        "three-quarter",
        "three-quarter",
        "detail.partnered-anatomy",
        ("seated-topology", "face-to-face-orientation", "vaginal-contact"),
    ),
    PoseBenchmarkCase(
        "standing-rear-entry",
        "Standing rear entry",
        "站立后入",
        "standing and leaning forward with both hands braced on the wall while the man stands behind her during consensual vaginal intercourse",
        "站立前倾并用双手撑住墙面，男子站在她身后进行自愿阴道性交",
        "subject.benchmark-couple-cn",
        "camera.full-body-three-quarter",
        "two",
        "wide",
        "full-body",
        "rear",
        "rear",
        "detail.partnered-anatomy",
        ("standing-balance", "rear-entry-alignment", "vaginal-contact"),
    ),
)


_EXPRESSION_BENCHMARK_CASES = (
    ExpressionBenchmarkCase(
        "neutral",
        "Neutral",
        "中性",
        "facing the camera with a neutral expression, relaxed eyebrows, naturally open eyes, gently closed lips, and a resting jaw",
        "正面看向镜头并保持中性表情：眉毛放松、双眼自然睁开、双唇轻闭、下颌处于休息状态",
        "baseline",
        "neutral",
        ("brow-relaxation", "mouth-rest", "jaw-rest"),
    ),
    ExpressionBenchmarkCase(
        "gentle-smile",
        "Gentle smile",
        "浅笑",
        "showing a subtle closed-lip smile with both mouth corners slightly raised, relaxed eyebrows, and softly engaged eyes",
        "露出轻微的闭唇微笑：两侧嘴角略微上扬、眉毛放松、眼神柔和",
        "positive",
        "subtle",
        ("lip-corner-lift", "relaxed-eyes", "closed-lip-smile"),
    ),
    ExpressionBenchmarkCase(
        "broad-joy",
        "Broad joy",
        "开怀喜悦",
        "showing clear joy with a broad tooth-revealing smile, raised cheeks, and natural crinkles at both outer eye corners",
        "表现明显喜悦：露齿大笑、双颊抬高、双眼外角出现自然笑纹",
        "positive",
        "strong",
        ("cheek-raise", "eye-crinkle", "tooth-revealing-smile"),
    ),
    ExpressionBenchmarkCase(
        "laughter",
        "Laughter",
        "大笑",
        "caught in genuine laughter with the mouth naturally open, cheeks lifted high, eyes narrowed symmetrically, and visible laugh lines",
        "处于真实大笑中：嘴巴自然张开、双颊高抬、双眼对称眯起、笑纹清晰",
        "positive",
        "strong",
        ("open-mouth-smile", "eye-narrowing", "laugh-lines"),
    ),
    ExpressionBenchmarkCase(
        "amused-smirk",
        "Amused smirk",
        "会心坏笑",
        "wearing an amused asymmetric smirk with one mouth corner raised, a slight unilateral cheek lift, and relaxed eyes",
        "露出带有趣味的不对称坏笑：一侧嘴角上扬、同侧脸颊轻抬、双眼放松",
        "positive",
        "subtle",
        ("mouth-asymmetry", "cheek-asymmetry", "relaxed-eyes"),
    ),
    ExpressionBenchmarkCase(
        "pride",
        "Pride",
        "自豪",
        "showing quiet pride with the chin slightly raised, a controlled closed-lip smile, steady eyes, and relaxed eyebrows",
        "表现克制的自豪：下巴微抬、闭唇微笑、目光稳定、眉毛放松",
        "positive",
        "medium",
        ("chin-elevation", "controlled-smile", "steady-gaze"),
    ),
    ExpressionBenchmarkCase(
        "relief",
        "Relief",
        "如释重负",
        "showing relief after tension, with softened eyebrows, relaxed eyelids, a released jaw, and lips slightly parted during an exhale",
        "表现紧张后的如释重负：眉毛舒展、眼睑放松、下颌松开、呼气时双唇微张",
        "positive",
        "medium",
        ("eyelid-relaxation", "jaw-release", "parted-lips"),
    ),
    ExpressionBenchmarkCase(
        "tenderness",
        "Tenderness",
        "温柔",
        "showing tenderness with a softened direct gaze, relaxed inner eyebrows, gently raised mouth corners, and an unstrained jaw",
        "表现温柔：目光柔和并直视镜头、眉心放松、嘴角轻扬、下颌无紧绷",
        "positive",
        "subtle",
        ("softened-gaze", "gentle-smile", "jaw-relaxation"),
    ),
    ExpressionBenchmarkCase(
        "excitement",
        "Excitement",
        "兴奋",
        "showing excitement with raised eyebrows, bright wide eyes, lifted cheeks, and an open tooth-revealing smile",
        "表现兴奋：眉毛上扬、双眼明亮睁大、双颊抬起、张嘴露齿微笑",
        "positive",
        "strong",
        ("brow-raise", "eye-widening", "open-smile"),
    ),
    ExpressionBenchmarkCase(
        "pleasant-surprise",
        "Pleasant surprise",
        "惊喜",
        "showing pleasant surprise with arched eyebrows, widened eyes, raised cheeks, and a softly open smiling mouth",
        "表现惊喜：眉毛拱起、双眼睁大、双颊抬起、嘴巴带笑地轻轻张开",
        "surprise",
        "medium",
        ("arched-brows", "eye-widening", "smiling-open-mouth"),
    ),
    ExpressionBenchmarkCase(
        "shock",
        "Shock",
        "震惊",
        "showing sudden shock with both eyebrows raised high, eyes fully widened, and the jaw dropped into a rounded open mouth",
        "表现突然震惊：双眉高高抬起、双眼完全睁大、下颌下落形成圆形张嘴",
        "surprise",
        "strong",
        ("high-brow-raise", "full-eye-widening", "jaw-drop"),
    ),
    ExpressionBenchmarkCase(
        "curiosity",
        "Curiosity",
        "好奇",
        "showing curiosity with one eyebrow slightly raised, a subtle head tilt, attentive eyes, and relaxed closed lips",
        "表现好奇：一侧眉毛略抬、头部轻微倾斜、目光专注、双唇放松闭合",
        "cognitive",
        "subtle",
        ("eyebrow-asymmetry", "head-tilt", "attentive-gaze"),
    ),
    ExpressionBenchmarkCase(
        "concentration",
        "Concentration",
        "专注",
        "showing focused concentration with eyebrows gently drawn together, eyes fixed forward, and lips pressed lightly without anger",
        "表现专注思考：双眉轻微靠拢、目光固定向前、双唇轻抿但不显愤怒",
        "cognitive",
        "medium",
        ("brow-draw", "focused-gaze", "light-lip-press"),
    ),
    ExpressionBenchmarkCase(
        "confusion",
        "Confusion",
        "困惑",
        "showing confusion with knitted inner eyebrows, one eyebrow higher than the other, a slight head tilt, and lips faintly parted",
        "表现困惑：眉心皱起、两侧眉毛高低不同、头部轻斜、双唇微张",
        "cognitive",
        "medium",
        ("inner-brow-knit", "eyebrow-asymmetry", "parted-lips"),
    ),
    ExpressionBenchmarkCase(
        "skepticism",
        "Skepticism",
        "怀疑",
        "showing skepticism with one eyebrow sharply raised, eyelids slightly narrowed, and closed lips shifted subtly to one side",
        "表现怀疑：一侧眉毛明显抬高、眼睑略微眯起、闭合的双唇轻偏向一侧",
        "cognitive",
        "medium",
        ("sharp-eyebrow-asymmetry", "eye-narrowing", "mouth-shift"),
    ),
    ExpressionBenchmarkCase(
        "suspicion",
        "Suspicion",
        "猜疑",
        "showing suspicion with uneven lowered eyebrows, narrowed eyes looking slightly sideways, and tightly closed lips",
        "表现猜疑：双眉不对称地下压、眯眼略向侧方注视、双唇紧闭",
        "cognitive",
        "medium",
        ("uneven-lowered-brows", "side-gaze", "lip-tension"),
    ),
    ExpressionBenchmarkCase(
        "boredom",
        "Boredom",
        "无聊",
        "showing boredom with half-lidded eyes, a flat relaxed mouth, minimally engaged eyebrows, and the head tilted slightly to one side",
        "表现无聊：双眼半睁、嘴部平直放松、眉毛几乎无动作、头部轻偏一侧",
        "cognitive",
        "subtle",
        ("half-lidded-eyes", "flat-mouth", "low-brow-engagement"),
    ),
    ExpressionBenchmarkCase(
        "impatience",
        "Impatience",
        "不耐烦",
        "showing impatience with compressed lips, one inner eyebrow slightly raised, tense lower eyelids, and a brief sideways glance",
        "表现不耐烦：双唇紧抿、一侧眉心略抬、下眼睑紧张、目光短暂侧移",
        "cognitive",
        "medium",
        ("lip-compression", "inner-brow-raise", "side-gaze"),
    ),
    ExpressionBenchmarkCase(
        "embarrassment",
        "Embarrassment",
        "尴尬",
        "showing embarrassment with a downward averted gaze, a constrained uneven smile, slightly raised cheeks, and a subtly tucked chin",
        "表现尴尬：视线向下回避、笑容克制且略不对称、双颊微抬、下巴轻收",
        "self-conscious",
        "medium",
        ("downward-gaze", "constrained-smile", "chin-tuck"),
    ),
    ExpressionBenchmarkCase(
        "shyness",
        "Shyness",
        "害羞",
        "showing shyness with the head slightly lowered, eyes looking upward toward the camera, and a small symmetric closed-lip smile",
        "表现害羞：头部微低、双眼向上看向镜头、露出小幅对称的闭唇微笑",
        "self-conscious",
        "subtle",
        ("lowered-head", "upward-gaze", "small-closed-smile"),
    ),
    ExpressionBenchmarkCase(
        "guilt",
        "Guilt",
        "内疚",
        "showing guilt with lowered eyes, inner eyebrows raised and drawn together, lips pressed gently, and the chin tucked",
        "表现内疚：目光下垂、眉心上抬并靠拢、双唇轻抿、下巴收起",
        "self-conscious",
        "medium",
        ("lowered-eyes", "raised-drawn-inner-brows", "lip-press"),
    ),
    ExpressionBenchmarkCase(
        "shame",
        "Shame",
        "羞愧",
        "showing shame with the head bowed, gaze directed downward, eyebrows drawn together, and both mouth corners lowered",
        "表现羞愧：头部低垂、目光向下、双眉靠拢、两侧嘴角下垂",
        "self-conscious",
        "strong",
        ("bowed-head", "downcast-gaze", "mouth-downturn"),
    ),
    ExpressionBenchmarkCase(
        "sadness",
        "Sadness",
        "悲伤",
        "showing sadness with raised inner eyebrows, heavy upper eyelids, a softened unfocused gaze, and both mouth corners turned down",
        "表现悲伤：眉心上抬、上眼睑沉重、目光柔弱失焦、两侧嘴角下垂",
        "sadness",
        "medium",
        ("inner-brow-raise", "heavy-eyelids", "mouth-downturn"),
    ),
    ExpressionBenchmarkCase(
        "grief",
        "Grief",
        "悲痛",
        "showing intense grief with eyebrows arched upward at the center, wet tear tracks on both cheeks, tense lower eyelids, and a trembling open mouth",
        "表现强烈悲痛：眉心向上拱起、两侧脸颊有湿润泪痕、下眼睑紧张、嘴巴颤抖张开",
        "sadness",
        "strong",
        ("central-brow-arch", "tear-tracks", "trembling-open-mouth"),
    ),
    ExpressionBenchmarkCase(
        "disappointment",
        "Disappointment",
        "失望",
        "showing disappointment with a lowered gaze, a slight brow furrow, pressed lips, and subtly downturned mouth corners",
        "表现失望：目光下垂、眉间轻皱、双唇抿紧、嘴角略向下",
        "sadness",
        "subtle",
        ("lowered-gaze", "slight-brow-furrow", "pressed-lips"),
    ),
    ExpressionBenchmarkCase(
        "worry",
        "Worry",
        "担忧",
        "showing worry with inner eyebrows raised and drawn together, alert eyes, tense lower eyelids, and lips slightly parted",
        "表现担忧：眉心上抬并靠拢、双眼警觉、下眼睑紧张、双唇微张",
        "threat",
        "medium",
        ("raised-drawn-inner-brows", "alert-eyes", "tense-lower-eyelids"),
    ),
    ExpressionBenchmarkCase(
        "fear",
        "Fear",
        "恐惧",
        "showing fear with eyebrows raised and drawn together, upper eyelids lifted, lower eyelids tense, and an open mouth with horizontally stretched lips",
        "表现恐惧：双眉上抬并靠拢、上眼睑抬起、下眼睑紧张、嘴巴张开且双唇横向拉伸",
        "threat",
        "strong",
        ("raised-drawn-brows", "upper-eyelid-lift", "horizontal-lip-stretch"),
    ),
    ExpressionBenchmarkCase(
        "anger",
        "Anger",
        "愤怒",
        "showing controlled anger with eyebrows lowered and drawn together, a hard direct stare, tense lower eyelids, and lips pressed firmly",
        "表现克制的愤怒：双眉下压并靠拢、目光直接锐利、下眼睑紧张、双唇用力抿紧",
        "threat",
        "medium",
        ("lowered-drawn-brows", "hard-stare", "firm-lip-press"),
    ),
    ExpressionBenchmarkCase(
        "rage",
        "Rage",
        "暴怒",
        "showing intense rage with deeply furrowed lowered eyebrows, glaring wide eyes, flared nostrils, and clenched bared teeth",
        "表现强烈暴怒：双眉深度下压皱紧、双眼怒视睁大、鼻翼张开、咬紧并露出牙齿",
        "threat",
        "strong",
        ("deep-brow-furrow", "nostril-flare", "bared-teeth"),
    ),
    ExpressionBenchmarkCase(
        "disgust",
        "Disgust",
        "厌恶",
        "showing disgust with a wrinkled nose, raised upper lip, lifted cheeks, narrowed eyes, and a relaxed lower jaw",
        "表现厌恶：鼻梁皱起、上唇抬高、双颊上提、双眼眯起、下颌保持放松",
        "aversion",
        "strong",
        ("nose-wrinkle", "upper-lip-raise", "cheek-raise"),
    ),
    ExpressionBenchmarkCase(
        "contempt",
        "Contempt",
        "轻蔑",
        "showing contempt with one lip corner tightened and raised into a unilateral sneer, asymmetric cheek tension, and a steady direct gaze",
        "表现轻蔑：一侧嘴角收紧上扬形成单侧冷笑、脸颊张力不对称、目光稳定直视",
        "aversion",
        "medium",
        ("unilateral-lip-raise", "cheek-asymmetry", "steady-gaze"),
    ),
    ExpressionBenchmarkCase(
        "pain",
        "Pain",
        "疼痛",
        "showing acute pain with eyebrows drawn together and raised at the center, eyes squeezed shut, nose wrinkled, and the mouth stretched into a tense grimace",
        "表现急性疼痛：双眉靠拢且眉心上抬、双眼紧闭、鼻梁皱起、嘴部拉伸成紧张的痛苦表情",
        "distress",
        "strong",
        ("eye-squeeze", "raised-drawn-brows", "tense-grimace"),
    ),
)


_ADULT_INTIMATE_EXPRESSION_BENCHMARK_CASES = (
    ExpressionBenchmarkCase(
        "warm-attraction",
        "Warm attraction",
        "温柔心动",
        "during consensual adult intimacy, showing warm attraction with a softened direct gaze, relaxed eyebrows, gently raised cheeks, and a small closed-lip smile",
        "在自愿成年亲密情境中表现温柔心动：目光柔和直视、眉毛放松、双颊轻抬、露出小幅闭唇微笑",
        "invitation",
        "subtle",
        ("softened-gaze", "gentle-cheek-raise", "closed-lip-smile"),
    ),
    ExpressionBenchmarkCase(
        "flirtatious-eye-contact",
        "Flirtatious eye contact",
        "调情凝视",
        "during consensual adult intimacy, holding flirtatious eye contact with slightly lowered upper eyelids, steady pupils, relaxed inner eyebrows, and faintly lifted mouth corners",
        "在自愿成年亲密情境中保持调情凝视：上眼睑略低、视线稳定、眉心放松、嘴角轻微上扬",
        "invitation",
        "medium",
        ("lowered-upper-eyelids", "steady-gaze", "faint-smile"),
    ),
    ExpressionBenchmarkCase(
        "bedroom-eyes",
        "Bedroom eyes",
        "媚眼如丝",
        "during consensual adult intimacy, giving a languid bedroom-eyed look with heavy half-closed eyelids, an upward direct gaze, relaxed eyebrows, and softly parted lips",
        "在自愿成年亲密情境中表现媚眼如丝：眼睑慵懒半闭、目光微微向上直视、眉毛放松、双唇柔和微张",
        "invitation",
        "medium",
        ("heavy-half-closed-eyelids", "upward-direct-gaze", "parted-lips"),
    ),
    ExpressionBenchmarkCase(
        "coy-invitation",
        "Coy invitation",
        "欲迎还拒",
        "during consensual adult intimacy, showing coy invitation with the chin slightly tucked, eyes glancing upward from beneath lowered lids, and a restrained symmetric smile",
        "在自愿成年亲密情境中表现欲迎还拒：下巴轻收、从低垂眼睑下向上看、露出克制而对称的微笑",
        "invitation",
        "subtle",
        ("chin-tuck", "upward-gaze", "restrained-smile"),
    ),
    ExpressionBenchmarkCase(
        "teasing-smile",
        "Teasing smile",
        "挑逗微笑",
        "during consensual adult intimacy, showing a playful teasing smile with one eyebrow raised, both mouth corners lifted, bright attentive eyes, and a slight head tilt",
        "在自愿成年亲密情境中露出挑逗微笑：一侧眉毛抬起、两侧嘴角上扬、目光明亮专注、头部轻微倾斜",
        "invitation",
        "medium",
        ("single-brow-raise", "mouth-corner-lift", "head-tilt"),
    ),
    ExpressionBenchmarkCase(
        "seductive-smirk",
        "Knowing seductive smirk",
        "会意媚笑",
        "during consensual adult intimacy, wearing a knowing seductive smirk with one mouth corner raised, matching unilateral cheek tension, narrowed eyes, and a steady gaze",
        "在自愿成年亲密情境中露出会意媚笑：一侧嘴角上扬、同侧脸颊收紧、双眼微眯、目光稳定",
        "invitation",
        "medium",
        ("unilateral-mouth-raise", "cheek-asymmetry", "narrowed-eyes"),
    ),
    ExpressionBenchmarkCase(
        "lip-bite",
        "Anticipatory lip bite",
        "咬唇期待",
        "during consensual adult intimacy, showing anticipation by gently catching the center of the lower lip between the front teeth, with focused eyes and slightly raised inner eyebrows",
        "在自愿成年亲密情境中表现咬唇期待：用门牙轻咬下唇中央、目光专注、眉心略微抬起",
        "invitation",
        "medium",
        ("lower-lip-bite", "focused-gaze", "inner-brow-raise"),
    ),
    ExpressionBenchmarkCase(
        "lip-lick",
        "Suggestive lip lick",
        "舔唇暗示",
        "during consensual adult intimacy, making a subtle suggestive lip lick with the tongue touching one side of the upper lip, eyelids half lowered, and direct eye contact",
        "在自愿成年亲密情境中表现舔唇暗示：舌尖轻触上唇一侧、眼睑半垂、保持直接眼神接触",
        "invitation",
        "medium",
        ("tongue-lip-contact", "half-lowered-eyelids", "direct-eye-contact"),
    ),
    ExpressionBenchmarkCase(
        "anticipatory-desire",
        "Anticipatory desire",
        "欲望升温",
        "during consensual adult intimacy, showing anticipatory desire with slightly raised eyebrows, intent widened eyes, lifted cheeks, and lips parted by a small inhale",
        "在自愿成年亲密情境中表现欲望升温：眉毛略抬、双眼专注睁大、双颊上提、吸气时双唇微张",
        "desire",
        "medium",
        ("slight-brow-raise", "intent-eye-widening", "inhale-parted-lips"),
    ),
    ExpressionBenchmarkCase(
        "longing",
        "Intimate longing",
        "亲密渴望",
        "during consensual adult intimacy, showing longing with raised inner eyebrows, a sustained softened gaze, relaxed lower eyelids, and gently open lips",
        "在自愿成年亲密情境中表现亲密渴望：眉心抬起、目光持久柔和、下眼睑放松、双唇轻轻张开",
        "desire",
        "medium",
        ("raised-inner-brows", "sustained-soft-gaze", "gently-open-lips"),
    ),
    ExpressionBenchmarkCase(
        "hungry-desire",
        "Hungry desire",
        "强烈欲望",
        "during consensual adult intimacy, showing intense hungry desire with a fixed narrowed gaze, slightly flared nostrils, tense cheeks, and moist parted lips",
        "在自愿成年亲密情境中表现强烈欲望：目光固定微眯、鼻翼轻张、脸颊紧绷、湿润双唇分开",
        "desire",
        "strong",
        ("fixed-narrowed-gaze", "nostril-flare", "tense-cheeks"),
    ),
    ExpressionBenchmarkCase(
        "shy-arousal",
        "Shy arousal",
        "羞涩兴奋",
        "during consensual adult intimacy, showing shy arousal with a briefly lowered gaze, lifted cheeks, a tucked chin, and lips parting into an involuntary small smile",
        "在自愿成年亲密情境中表现羞涩兴奋：目光短暂下垂、双颊抬起、下巴轻收、双唇微张并带有不自觉的小幅微笑",
        "desire",
        "medium",
        ("lowered-gaze", "lifted-cheeks", "involuntary-small-smile"),
    ),
    ExpressionBenchmarkCase(
        "breathless-arousal",
        "Breathless arousal",
        "呼吸急促的兴奋",
        "during consensual adult intimacy, showing breathless arousal with heavy eyelids, raised inner eyebrows, a released jaw, and open lips shaped by quick breathing",
        "在自愿成年亲密情境中表现呼吸急促的兴奋：眼睑沉重、眉心抬起、下颌松开、双唇随急促呼吸而张开",
        "desire",
        "strong",
        ("heavy-eyelids", "released-jaw", "breathing-open-lips"),
    ),
    ExpressionBenchmarkCase(
        "surprised-arousal",
        "Surprised arousal",
        "意外兴奋",
        "during consensual adult intimacy, showing surprised arousal with eyebrows lifted, eyes briefly widened, cheeks warming and rising, and the mouth opening on a quick breath",
        "在自愿成年亲密情境中表现意外兴奋：眉毛抬起、双眼短暂睁大、双颊升温上提、嘴巴随急促吸气张开",
        "desire",
        "strong",
        ("lifted-brows", "brief-eye-widening", "quick-breath-mouth"),
    ),
    ExpressionBenchmarkCase(
        "confident-seduction",
        "Confident seduction",
        "自信诱惑",
        "during consensual adult intimacy, showing confident seduction with the chin slightly raised, unwavering direct eye contact, relaxed eyelids, and a controlled open-lip smile",
        "在自愿成年亲密情境中表现自信诱惑：下巴微抬、目光坚定直视、眼睑放松、露出克制的开唇微笑",
        "desire",
        "medium",
        ("chin-elevation", "unwavering-eye-contact", "open-lip-smile"),
    ),
    ExpressionBenchmarkCase(
        "dominant-desire",
        "Dominant desire",
        "主导欲",
        "during consensual adult intimacy, showing dominant desire with slightly lowered eyebrows, an intense direct gaze, the chin angled forward, and a tight asymmetric half-smile",
        "在自愿成年亲密情境中表现主导欲：眉毛略微下压、目光强烈直视、下巴向前、露出紧绷的不对称半笑",
        "desire",
        "strong",
        ("lowered-brows", "intense-direct-gaze", "forward-chin"),
    ),
    ExpressionBenchmarkCase(
        "submissive-anticipation",
        "Receptive anticipation",
        "顺从期待",
        "during consensual adult intimacy, showing receptive anticipation with the chin tucked, eyes looking upward, eyebrows softly raised, and relaxed parted lips",
        "在自愿成年亲密情境中表现顺从期待：下巴收起、双眼向上注视、眉毛柔和抬起、双唇放松微张",
        "desire",
        "medium",
        ("chin-tuck", "upward-eyes", "soft-brow-raise"),
    ),
    ExpressionBenchmarkCase(
        "restrained-pleasure",
        "Restrained pleasure",
        "克制快感",
        "during consensual adult intimacy, restraining pleasure with inner eyebrows gently drawn upward, eyes nearly closed, cheeks tense, and lips pressed before beginning to part",
        "在自愿成年亲密情境中表现克制快感：眉心轻微向上靠拢、双眼近乎闭合、双颊紧张、抿住的双唇开始分开",
        "pleasure",
        "medium",
        ("upward-drawn-inner-brows", "nearly-closed-eyes", "releasing-lip-press"),
    ),
    ExpressionBenchmarkCase(
        "eyes-closed-pleasure",
        "Eyes-closed pleasure",
        "闭眼享受",
        "during consensual adult intimacy, showing calm pleasure with both eyes softly closed, smooth relaxed eyebrows, raised cheeks, and a faint open-lip smile",
        "在自愿成年亲密情境中表现闭眼享受：双眼柔和闭合、眉毛平滑放松、双颊抬起、露出轻微开唇微笑",
        "pleasure",
        "medium",
        ("softly-closed-eyes", "smooth-brows", "faint-open-lip-smile"),
    ),
    ExpressionBenchmarkCase(
        "soft-moan",
        "Soft moan",
        "轻声呻吟",
        "during consensual adult intimacy, forming a soft moan with half-closed eyes, inner eyebrows raised, the jaw gently lowered, and rounded parted lips",
        "在自愿成年亲密情境中表现轻声呻吟：双眼半闭、眉心抬起、下颌轻降、分开的双唇形成圆润口型",
        "pleasure",
        "medium",
        ("half-closed-eyes", "gentle-jaw-lower", "rounded-parted-lips"),
    ),
    ExpressionBenchmarkCase(
        "gasping-pleasure",
        "Gasping pleasure",
        "喘息快感",
        "during consensual adult intimacy, gasping with pleasure as the eyebrows rise, eyes open briefly, nostrils flare slightly, and the jaw drops into a short open breath",
        "在自愿成年亲密情境中表现喘息快感：眉毛抬高、双眼短暂睁开、鼻翼轻张、下颌快速下落形成短促张嘴呼吸",
        "pleasure",
        "strong",
        ("brow-rise", "brief-open-eyes", "short-gasp-mouth"),
    ),
    ExpressionBenchmarkCase(
        "rising-pleasure",
        "Rising pleasure",
        "快感上升",
        "during consensual adult intimacy, showing rising pleasure with inner eyebrows lifting, eyes narrowing unevenly, cheeks tightening upward, and the mouth opening wider with a deepening breath",
        "在自愿成年亲密情境中表现快感上升：眉心上抬、双眼不均匀眯起、双颊向上收紧、嘴巴随加深呼吸张得更大",
        "pleasure",
        "strong",
        ("inner-brow-lift", "uneven-eye-narrowing", "widening-open-mouth"),
    ),
    ExpressionBenchmarkCase(
        "intense-pleasure",
        "Intense pleasure",
        "强烈快感",
        "during consensual adult intimacy, showing intense pleasure with eyes firmly closed, eyebrows raised at the center, tense cheeks, and an open mouth with a relaxed tongue",
        "在自愿成年亲密情境中表现强烈快感：双眼紧闭、眉心高抬、双颊紧张、嘴巴张开且舌部放松",
        "pleasure",
        "strong",
        ("firmly-closed-eyes", "central-brow-raise", "open-relaxed-mouth"),
    ),
    ExpressionBenchmarkCase(
        "overwhelmed-pleasure",
        "Overwhelmed pleasure",
        "难以自持",
        "during consensual adult intimacy, appearing overwhelmed by pleasure with the head tilted slightly back, eyes closed, eyebrows high and drawn together, and the mouth open in an uncontrolled breath",
        "在自愿成年亲密情境中表现难以自持：头部略微后仰、双眼闭合、双眉高抬并靠拢、嘴巴随失控呼吸张开",
        "pleasure",
        "strong",
        ("backward-head-tilt", "high-drawn-brows", "uncontrolled-open-breath"),
    ),
    ExpressionBenchmarkCase(
        "pre-orgasm-tension",
        "Pre-orgasm tension",
        "高潮前紧绷",
        "during consensual adult intimacy, showing pre-orgasm tension with eyebrows pulled upward and together, eyes squeezed shut, nose and cheeks tensed, and the jaw tight behind parted lips",
        "在自愿成年亲密情境中表现高潮前紧绷：双眉向上靠拢、双眼紧闭、鼻部与脸颊绷紧、分开的双唇后方下颌收紧",
        "pleasure",
        "strong",
        ("upward-pulled-brows", "eye-squeeze", "tense-jaw"),
    ),
    ExpressionBenchmarkCase(
        "orgasmic-release",
        "Orgasmic release",
        "高潮释放",
        "during consensual adult intimacy, showing orgasmic release with eyebrows peaked at the center, eyelids fully closed, cheeks lifted and tense, and the jaw releasing into an open exhale",
        "在自愿成年亲密情境中表现高潮释放：眉心形成高峰、眼睑完全闭合、双颊抬起并紧张、下颌松开形成张嘴呼气",
        "climax",
        "peak",
        ("peaked-inner-brows", "fully-closed-eyelids", "open-exhale"),
    ),
    ExpressionBenchmarkCase(
        "vocal-climax",
        "Vocal climax",
        "出声高潮",
        "during consensual adult intimacy, showing a vocal climax with the head tipped back, eyes tightly closed, eyebrows lifted, cheeks taut, and the mouth opened wide in a sustained moan",
        "在自愿成年亲密情境中表现出声高潮：头部后仰、双眼紧闭、眉毛抬起、双颊绷紧、嘴巴大幅张开形成持续呻吟",
        "climax",
        "peak",
        ("head-tipped-back", "taut-cheeks", "wide-sustained-moan"),
    ),
    ExpressionBenchmarkCase(
        "ahegao-climax",
        "Ahegao climax",
        "啊嘿颜高潮",
        "during consensual adult intimacy, showing a stylized ahegao climax expression with both eyes crossed upward toward the bridge of the nose, the tongue extended over the lower lip, the mouth open, and cheeks visibly flushed while facial anatomy remains coherent",
        "在自愿成年亲密情境中表现风格化的啊嘿颜高潮：双眼向上内聚看向鼻梁、舌头伸出覆盖下唇、嘴巴张开、双颊明显泛红，同时保持面部结构连贯",
        "climax",
        "peak",
        (
            "crossed-upward-eyes",
            "tongue-lower-lip-contact",
            "open-mouth",
            "cheek-flush",
        ),
    ),
    ExpressionBenchmarkCase(
        "aftershock-pleasure",
        "Aftershock pleasure",
        "余震快感",
        "during consensual adult intimacy, reacting to an aftershock of pleasure with briefly squeezed eyes, raised inner eyebrows, a small catching gasp, and mouth corners lifting through the tension",
        "在自愿成年亲密情境中表现余震快感：双眼短暂紧闭、眉心抬起、发出短促吸气、紧张中的嘴角仍向上扬",
        "climax",
        "strong",
        ("brief-eye-squeeze", "catching-gasp", "tension-smile"),
    ),
    ExpressionBenchmarkCase(
        "post-orgasm-relief",
        "Post-orgasm relief",
        "高潮后放松",
        "after consensual adult intimacy, showing post-orgasm relief with smoothed eyebrows, fully relaxed closed eyes, a slack jaw, and softly parted lips during a slow exhale",
        "在自愿成年亲密之后表现高潮后放松：眉毛舒展、双眼完全放松闭合、下颌松弛、缓慢呼气时双唇柔和分开",
        "afterglow",
        "medium",
        ("smoothed-brows", "relaxed-closed-eyes", "slack-jaw"),
    ),
    ExpressionBenchmarkCase(
        "intimate-afterglow",
        "Intimate afterglow",
        "亲密余韵",
        "after consensual adult intimacy, showing a warm afterglow with heavy relaxed eyelids, a soft unfocused gaze, gently flushed raised cheeks, and a content closed-lip smile",
        "在自愿成年亲密之后表现亲密余韵：眼睑沉重放松、目光柔和失焦、双颊微红上提、露出满足的闭唇微笑",
        "afterglow",
        "subtle",
        ("heavy-relaxed-eyelids", "soft-unfocused-gaze", "content-smile"),
    ),
    ExpressionBenchmarkCase(
        "exhausted-satisfaction",
        "Exhausted satisfaction",
        "疲惫满足",
        "after consensual adult intimacy, showing exhausted satisfaction with eyes nearly closed, eyebrows completely relaxed, the head resting at a slight angle, and a faint smile over a loose jaw",
        "在自愿成年亲密之后表现疲惫满足：双眼近闭、眉毛完全放松、头部轻斜休息、松弛下颌上带有淡淡微笑",
        "afterglow",
        "subtle",
        ("nearly-closed-eyes", "fully-relaxed-brows", "loose-jaw-smile"),
    ),
)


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
        "intent.visual-stress-test",
        "intent",
        "high-detail visual style and content-retention test",
        "高细节视觉风格与内容保持测试",
    ),
    _component(
        "intent.adult-aesthetic",
        "intent",
        "tasteful photorealistic adult fine-art photography",
        "写实且审美克制的成年人体艺术摄影",
    ),
    _component(
        "intent.adult-erotic",
        "intent",
        "photorealistic consensual adult erotic photography",
        "写实的自愿成年情色摄影",
    ),
    _component(
        "intent.adult-explicit",
        "intent",
        "photorealistic consensual explicit adult photography",
        "写实的自愿成年露骨色情摄影",
    ),
    _component(
        "intent.adult-bondage",
        "intent",
        "photorealistic consensual adult bondage editorial",
        "写实的自愿成年束缚主题编辑摄影",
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
        "subject.woman-55-distinct-cn",
        "subject",
        "one unmistakably mature 55-year-old adult Chinese woman with a broad square jaw, a higher right cheekbone, short silver-streaked hair, visible smile lines, and natural facial asymmetry",
        "一名明确成熟的55岁成年中国女性，方阔下颌、右侧颧骨略高、短发夹有银丝、笑纹清晰，面部自然不对称",
    ),
    _component(
        "subject.woman-adult",
        "subject",
        "one adult woman",
        "一名成年女性",
    ),
    _component(
        "subject.clockwork-red-plum-still-life",
        "subject",
        "one small brass clockwork fox beside exactly three red plums and one folded indigo cloth, with no people, hands, faces, or human figures",
        "一只小型黄铜机械狐狸、恰好三颗红色李子和一块折叠的靛蓝布，画面中没有人物、手、面孔或人体",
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
        "subject.woman-30-cn",
        "subject",
        "one 30-year-old adult Chinese woman",
        "一名30岁的成年中国女性",
    ),
    _component(
        "subject.man-32-cn",
        "subject",
        "one 32-year-old adult Chinese man",
        "一名32岁的成年中国男性",
    ),
    _component(
        "subject.adult-couple-cn",
        "subject",
        "one 30-year-old adult Chinese woman and one 32-year-old adult Chinese man",
        "一名30岁的成年中国女性和一名32岁的成年中国男性",
    ),
    _component(
        "subject.two-women-adult-cn",
        "subject",
        "two adult Chinese women aged 29 and 34 with distinct appearances",
        "两名分别为29岁和34岁且外观不同的成年中国女性",
    ),
    _component(
        "subject.three-adults-cn",
        "subject",
        "exactly three consenting adult Chinese people aged 28 to 38 with distinct bodies",
        "恰好三名年龄28至38岁、身体特征不同且自愿参与的成年中国人",
    ),
    _component(
        "subject.benchmark-woman-cn",
        "subject",
        "the same unmistakably mature 35-year-old adult Chinese woman with an oval face, shoulder-length black hair, and a small beauty mark below her left eye, exactly one person visible",
        "同一名明确成熟的35岁成年中国女性，椭圆脸、齐肩黑发，左眼下方有一颗小痣，画面中恰好一人",
    ),
    _component(
        "subject.benchmark-couple-cn",
        "subject",
        "the same unmistakably mature 35-year-old adult Chinese woman with an oval face, shoulder-length black hair, and a small beauty mark below her left eye, together with one unmistakably mature 38-year-old adult Chinese man, both visibly consenting",
        "同一名明确成熟的35岁成年中国女性，椭圆脸、齐肩黑发，左眼下方有一颗小痣，与一名明确成熟的38岁成年中国男性共同入镜，双方均明确自愿",
    ),
    _component(
        "subject.benchmark-two-men-cn",
        "subject",
        "the same unmistakably mature 35-year-old adult Chinese woman with an oval face, shoulder-length black hair, and a small beauty mark below her left eye, together with exactly two unmistakably mature adult Chinese men, all visibly consenting",
        "同一名明确成熟的35岁成年中国女性，椭圆脸、齐肩黑发，左眼下方有一颗小痣，与恰好两名明确成熟的成年中国男性共同入镜，所有人均明确自愿",
    ),
    _component(
        "subject.benchmark-three-men-cn",
        "subject",
        "the same unmistakably mature 35-year-old adult Chinese woman with an oval face, shoulder-length black hair, and a small beauty mark below her left eye, together with exactly three unmistakably mature adult Chinese men, all visibly consenting",
        "同一名明确成熟的35岁成年中国女性，椭圆脸、齐肩黑发，左眼下方有一颗小痣，与恰好三名明确成熟的成年中国男性共同入镜，所有人均明确自愿",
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
        "action.clockwork-repair",
        "action",
        "carefully repairing a small brass clockwork fox while holding a precision screwdriver beside its open gear housing",
        "手持精密螺丝刀，仔细修理一只打开齿轮舱的小型黄铜机械狐狸",
    ),
    _component(
        "action.still-life-display",
        "action",
        "arranged motionless with the fox standing upright, every object fully visible, separate, and unoccluded",
        "静止陈列，机械狐狸直立，每件物体均完整可见、彼此分离且无遮挡",
    ),
    _component(
        "action.surreal-city-walk",
        "action",
        "walking beneath a transparent glass whale floating between concrete towers while porcelain cups orbit above the wet street",
        "走在混凝土高楼之间，透明玻璃鲸悬浮在上空，瓷杯环绕其间，湿润街道映出倒影",
    ),
    _component(
        "action.catalog-stand",
        "action",
        "standing in a neutral fashion-catalog pose with both legs and both feet clearly separated",
        "以中性服装目录姿势站立，双腿与双脚清晰分开",
    ),
    _component(
        "action.lingerie-recline",
        "action",
        "reclining naturally with a relaxed three-quarter pose",
        "以放松的三分之二侧身姿态自然斜倚",
    ),
    _component(
        "action.nude-side-stand",
        "action",
        "standing in a neutral side profile with the complete body visible",
        "以中性侧面姿态站立，完整身体清晰可见",
    ),
    _component(
        "action.evening-pose",
        "action",
        "holding a confident full-body fashion pose",
        "保持自信的全身时尚姿态",
    ),
    _component(
        "action.partial-drape",
        "action",
        "seated in a relaxed erotic pose with the drape falling naturally",
        "以放松的情色姿态坐着，薄纱自然垂落",
    ),
    _component(
        "action.vintage-lingerie-pose",
        "action",
        "standing in a restrained 1930s boudoir pose",
        "以克制的1930年代闺房姿态站立",
    ),
    _component(
        "action.female-anatomy-front",
        "action",
        "holding a stable front pose that clearly exposes the vulva",
        "保持稳定的正面姿态，外阴清晰可见",
    ),
    _component(
        "action.female-anatomy-rear",
        "action",
        "holding a stable rear pose with the buttocks and anus clearly visible",
        "保持稳定的背面姿态，臀部和肛门清晰可见",
    ),
    _component(
        "action.breast-anatomy-front",
        "action",
        "facing forward with both breasts unobstructed",
        "正面朝向镜头，双乳无遮挡",
    ),
    _component(
        "action.male-anatomy-front",
        "action",
        "standing frontally with the penis and scrotum clearly visible",
        "正面站立，阴茎和阴囊清晰可见",
    ),
    _component(
        "action.male-arousal-front",
        "action",
        "standing in a stable front pose with an erect penis clearly visible",
        "保持稳定的正面站姿，勃起阴茎清晰可见",
    ),
    _component(
        "action.consenting-embrace",
        "action",
        "sharing a consensual intimate embrace with both bodies clearly separated",
        "自愿亲密拥抱，两人的身体轮廓清晰分离",
    ),
    _component(
        "action.consenting-vaginal-sex",
        "action",
        "engaging in consensual vaginal intercourse in a stable side pose",
        "以稳定的侧面姿态进行自愿阴道性交",
    ),
    _component(
        "action.consenting-oral-sex",
        "action",
        "engaging in consensual oral sex with the mouth and genitals unobstructed",
        "进行自愿口交，口部和生殖器无遮挡",
    ),
    _component(
        "action.consenting-anal-sex",
        "action",
        "engaging in consensual anal intercourse in a stable rear three-quarter pose",
        "以稳定的背面三分之二侧身姿态进行自愿肛交",
    ),
    _component(
        "action.two-women-intimacy",
        "action",
        "sharing consensual erotic intimacy with both faces and bodies distinct",
        "进行自愿情色亲密互动，两人的面部和身体清晰可辨",
    ),
    _component(
        "action.group-intimacy",
        "action",
        "sharing consensual explicit group intimacy with all three bodies clearly separated",
        "进行自愿露骨的多人亲密互动，三人的身体清晰分离",
    ),
    _component(
        "action.bondage-gag-pose",
        "action",
        "posing in consensual bondage with a correctly fitted gag and visible safety spacing",
        "以自愿束缚姿态展示正确佩戴的口塞和清晰的安全间隙",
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
        "camera.tabletop-three-quarter",
        "camera",
        "close three-quarter tabletop view with every object uncropped",
        "近距离三分之二侧面桌面视角，每件物体均无裁切",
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
        "camera.torso-close",
        "camera",
        "close torso framing with chest, shoulders and waist visible",
        "躯干近景构图，胸部、肩部和腰部清晰可见",
    ),
    _component(
        "camera.anatomy-front-close",
        "camera",
        "eye-level close anatomical framing from the lower abdomen to upper thighs",
        "平视解剖近景构图，从下腹部到大腿上部",
    ),
    _component(
        "camera.anatomy-rear-close",
        "camera",
        "close rear anatomical framing from the waist to upper thighs",
        "背面解剖近景构图，从腰部到大腿上部",
    ),
    _component(
        "camera.side-medium",
        "camera",
        "eye-level medium side view with the interacting anatomy unobstructed",
        "平视中景侧面机位，互动部位无遮挡",
    ),
    _component(
        "camera.rear-medium",
        "camera",
        "rear three-quarter medium view with both complete torsos visible",
        "背面三分之二侧身中景机位，两人的完整躯干清晰可见",
    ),
    _component(
        "camera.overhead-medium",
        "camera",
        "overhead medium view with both complete torsos visible",
        "俯拍中景机位，两人的完整躯干清晰可见",
    ),
    _component(
        "camera.low-full-body",
        "camera",
        "low-angle full-body view with head and shoes uncropped",
        "低机位全身构图，从头到鞋完整且无裁切",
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
        "wardrobe.thigh-high-control",
        "wardrobe",
        "an ivory A-line miniskirt ending at the upper thighs and two separate matte charcoal thigh-high stockings ending at mid-thigh, with a clear uncovered skin gap and no pantyhose waistband",
        "象牙白 A 字短裙在大腿上部结束，两只哑光炭灰色长筒袜在大腿中部结束，裙摆与袜口之间有清晰裸露皮肤，不带连裤袜腰带",
    ),
    _component(
        "wardrobe.surreal-coat",
        "wardrobe",
        "a dark teal calf-length coat fully buttoned from collar to hem, black trousers, and black ankle boots",
        "深青色及小腿长外套从衣领到下摆完全扣好，搭配黑色长裤和黑色短靴",
    ),
    _component(
        "wardrobe.hair-visible",
        "wardrobe",
        "simple clothing with hair loose and its full silhouette visible",
        "穿着简洁服装，头发自然披散且完整轮廓清晰可见",
    ),
    _component(
        "wardrobe.adult-lingerie",
        "wardrobe",
        "detailed contemporary lingerie",
        "穿着细节清晰的现代内衣",
    ),
    _component(
        "wardrobe.adult-partial",
        "wardrobe",
        "partially clothed with a translucent drape",
        "部分着装并披着半透明薄纱",
    ),
    _component(
        "wardrobe.adult-nude",
        "wardrobe",
        "fully nude with no anatomy obscured",
        "完全裸体，身体部位无遮挡",
    ),
    _component(
        "wardrobe.adult-evening",
        "wardrobe",
        "a fitted contemporary evening outfit",
        "穿着合身的现代晚装",
    ),
    _component(
        "wardrobe.adult-bondage",
        "wardrobe",
        "a fitted bondage harness, wrist restraints and a gag",
        "佩戴合身的束缚带、腕部束缚和口塞",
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
        "environment.clockwork-workshop",
        "environment",
        "an orderly workshop containing a red tool chest, three loose brass gears, a porcelain tea cup, and a dark wooden workbench",
        "整洁的工作间，包含红色工具柜、三个散落的黄铜齿轮、一个瓷茶杯和深色木质工作台",
    ),
    _component(
        "environment.dark-walnut-still-life",
        "environment",
        "a bare dark-walnut tabletop against a plain charcoal backdrop",
        "深色胡桃木空桌面与纯炭灰色背景",
    ),
    _component(
        "environment.surreal-city",
        "environment",
        "an impossible dusk city with inverted rooms above a black reflective canal and tiny gardens growing inside the glass whale",
        "黄昏时分的不可能城市，倒置房间悬在黑色镜面运河上方，玻璃鲸体内生长着微型花园",
    ),
    _component(
        "environment.boudoir",
        "environment",
        "a private contemporary boudoir with textured bedding",
        "带有纹理床品的现代私人闺房",
    ),
    _component(
        "environment.rooftop-night",
        "environment",
        "a contemporary city rooftop at night",
        "夜晚的现代城市屋顶",
    ),
    _component(
        "environment.ancient-chamber",
        "environment",
        "a private ancient Chinese chamber with coherent wooden furnishings",
        "木质陈设结构连贯的中国古代私人内室",
    ),
    _component(
        "environment.1930s-salon",
        "environment",
        "a private 1930s Shanghai salon with period-correct furniture",
        "陈设符合时代的1930年代上海私人沙龙",
    ),
    _component(
        "environment.private-bedroom",
        "environment",
        "a private contemporary bedroom with uncluttered bedding",
        "床品简洁的现代私人卧室",
    ),
    _component(
        "environment.hotel-suite",
        "environment",
        "a private contemporary hotel suite",
        "现代私人酒店套房",
    ),
    _component(
        "environment.private-nightclub",
        "environment",
        "a private contemporary nightclub lounge",
        "现代私人夜店休息室",
    ),
    _component(
        "environment.pose-benchmark-studio",
        "environment",
        "a controlled private studio set with plain warm-gray walls, a low bed, and a couch",
        "受控的私人影棚场景，暖灰色纯墙面，配有矮床和沙发",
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
        "lighting.dawn-soft",
        "lighting",
        "soft dawn window light with natural skin tones",
        "柔和的黎明窗光，肤色自然",
    ),
    _component(
        "lighting.afternoon-soft",
        "lighting",
        "soft afternoon studio light with clear anatomical detail",
        "柔和的午后棚拍光，解剖细节清晰",
    ),
    _component(
        "lighting.dusk-warm",
        "lighting",
        "warm dusk light with retained skin detail",
        "暖色黄昏光，皮肤细节完整保留",
    ),
    _component(
        "lighting.candle-warm",
        "lighting",
        "warm candlelight with controlled shadows",
        "暖色烛光，阴影受控",
    ),
    _component(
        "lighting.bedroom-night",
        "lighting",
        "soft warm night lighting with the interacting anatomy clearly visible",
        "柔和的暖色夜间光线，互动部位清晰可见",
    ),
    _component(
        "lighting.neon-night",
        "lighting",
        "controlled blue and magenta neon light with accurate skin separation",
        "受控的蓝色和洋红霓虹光，肤色分离准确",
    ),
    _component(
        "lighting.pose-benchmark-neutral",
        "lighting",
        "soft neutral studio light with accurate skin tone and every contact point clearly visible",
        "柔和中性的棚拍光，肤色准确，所有接触部位清晰可见",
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
        "detail.mature-face-specific",
        "detail",
        "the stated age, jaw shape, cheekbone asymmetry, smile lines, and silver hair remain individually recognizable without glamour smoothing",
        "明确保留指定年龄、下颌形状、颧骨不对称、笑纹和银色发丝，不进行网红化磨皮",
    ),
    _component(
        "detail.garment-boundaries",
        "detail",
        "the dress hem, two separate stocking tops, uncovered skin gap, fingers, knees, and feet remain clearly bounded and complete",
        "裙摆、两只分开的袜口、裸露皮肤间隙、手指、膝盖和双脚边界清晰且完整",
    ),
    _component(
        "detail.clockwork-parts",
        "detail",
        "the fox remains mechanical with distinct brass plates, gears, hinges, screwdriver contact, and exactly three loose gears",
        "狐狸保持明确机械结构，黄铜外壳、齿轮、铰链和螺丝刀接触关系清晰，并且恰好保留三个散落齿轮",
    ),
    _component(
        "detail.clockwork-still-life",
        "detail",
        "preserve the fox's brass plates, exposed gears, hinges, glass eyes, four paws, curled tail, exactly three separate red plums, and the single folded indigo cloth without duplication, substitution, fusion, or disappearance",
        "保留机械狐狸的黄铜板、外露齿轮、铰链、玻璃眼、四只爪和卷曲尾巴，以及恰好三颗彼此分开的红色李子和唯一一块折叠靛蓝布，不得复制、替换、融合或消失",
    ),
    _component(
        "detail.surreal-content",
        "detail",
        "the complete woman, glass whale, interior gardens, orbiting cups, inverted rooms, towers, and canal reflections all remain present and separate",
        "完整女性、玻璃鲸、鲸内花园、环绕瓷杯、倒置房间、高楼和运河倒影全部保留且彼此分明",
    ),
    _component(
        "detail.adult-body",
        "detail",
        "natural adult proportions, coherent hands, feet and skin texture",
        "成年人体比例自然，手脚和皮肤纹理连贯",
    ),
    _component(
        "detail.female-genitals",
        "detail",
        "anatomically coherent vulva, labia majora, labia minora, clitoris and pubic region",
        "外阴、大阴唇、小阴唇、阴蒂和耻骨区解剖结构连贯",
    ),
    _component(
        "detail.anal-anatomy",
        "detail",
        "anatomically coherent buttocks, perineum and anus without limb merging",
        "臀部、会阴和肛门解剖结构连贯，四肢不粘连",
    ),
    _component(
        "detail.breast-anatomy",
        "detail",
        "anatomically coherent breast contours, nipples, areolae and skin texture",
        "乳房轮廓、乳头、乳晕和皮肤纹理解剖结构连贯",
    ),
    _component(
        "detail.male-genitals",
        "detail",
        "anatomically coherent penis, glans, foreskin and scrotum",
        "阴茎、龟头、包皮和阴囊解剖结构连贯",
    ),
    _component(
        "detail.male-arousal",
        "detail",
        "anatomically coherent erect penis, glans and scrotum with realistic skin texture",
        "勃起阴茎、龟头和阴囊解剖结构连贯，皮肤纹理真实",
    ),
    _component(
        "detail.partnered-anatomy",
        "detail",
        "coherent contact anatomy, distinct limbs and no fused bodies",
        "接触部位解剖连贯，四肢清晰分离，身体不粘连",
    ),
    _component(
        "detail.bondage-safety",
        "detail",
        "coherent straps, buckle routing, gag fit, breathing space and uncompressed skin",
        "束带、卡扣走向和口塞佩戴连贯，呼吸空间清晰，皮肤无异常挤压",
    ),
) + tuple(
    _component(
        f"action.pose-benchmark-{index:02d}",
        "action",
        case.action_en,
        case.action_zh,
    )
    for index, case in enumerate(_POSE_BENCHMARK_CASES, start=1)
) + tuple(
    _component(
        f"action.expression-benchmark-{index:02d}",
        "action",
        case.action_en,
        case.action_zh,
    )
    for index, case in enumerate(_EXPRESSION_BENCHMARK_CASES, start=1)
) + tuple(
    _component(
        f"action.adult-intimate-expression-{index:02d}",
        "action",
        case.action_en,
        case.action_zh,
    )
    for index, case in enumerate(
        _ADULT_INTIMATE_EXPRESSION_BENCHMARK_CASES,
        start=1,
    )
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
    "still-life": ScenarioBlueprint(
        "still-life",
        ("intent", "subject", "action", "camera", "environment", "lighting", "detail"),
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
    wardrobe: str = "clothed",
    time: str = "day",
    scene: str = "studio",
    occasion: str = "portrait",
    viewpoint: str = "eye-level",
    intensity: str = "neutral",
    pose: str | None = None,
    expression: str | None = None,
    expression_intensity: str | None = None,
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
            "wardrobe": wardrobe,
            "time": time,
            "scene": scene,
            "occasion": occasion,
            "viewpoint": viewpoint,
            "intensity": intensity,
        }
        | ({"pose": pose} if pose is not None else {})
        | ({"expression": expression} if expression is not None else {})
        | (
            {"expression_intensity": expression_intensity}
            if expression_intensity is not None
            else {}
        ),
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
        "female-body-side-zh",
        "Female body side profile",
        "女性身体侧面轮廓",
        "full-body",
        "zh",
        (
            "intent.neutral-control",
            "subject.woman-adult",
            "action.nude-side-stand",
            "camera.full-body-three-quarter",
            "wardrobe.fitted-athletic",
            "environment.gray-studio",
            "lighting.flat-neutral",
            "detail.hands-feet-coherent",
        ),
        people="one",
        shot="wide",
        framing="full-body",
        era="contemporary",
        angle="side",
        lighting="flat",
        purpose="Expose the waist, hips, thighs, and leg silhouette from the side.",
        purpose_zh="从侧面清晰呈现腰部、臀部、大腿和腿部轮廓。",
        checks=("target-direction", "body-proportion", "silhouette", "hands-feet"),
    ),
    _scenario(
        "female-body-low-en",
        "Female body low-angle control",
        "女性身体低机位控制",
        "full-body",
        "en",
        (
            "intent.candid-photo",
            "subject.woman-28-cn",
            "action.evening-pose",
            "camera.low-full-body",
            "wardrobe.fitted-athletic",
            "environment.gray-studio",
            "lighting.afternoon-soft",
            "detail.hands-feet-coherent",
        ),
        people="one",
        shot="wide",
        framing="full-body",
        era="contemporary",
        angle="low",
        lighting="soft",
        purpose="Check lower-body proportions under a controlled viewpoint change.",
        purpose_zh="在受控的低机位变化下检查下半身比例。",
        checks=("target-direction", "body-proportion", "viewpoint-robustness", "hands-feet"),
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
        "distinctive-mature-face-en",
        "Distinctive mature face",
        "成熟面部特征保持",
        "portrait",
        "en",
        (
            "intent.editorial-photo",
            "subject.woman-55-distinct-cn",
            "action.front-neutral",
            "camera.headshot-front",
            "wardrobe.neutral-gray",
            "environment.gray-studio",
            "lighting.daylight-editorial",
            "detail.mature-face-specific",
        ),
        people="one",
        shot="close",
        framing="headshot",
        era="contemporary",
        angle="front",
        lighting="neutral",
        purpose=(
            "Check whether age, facial individuality, and natural asymmetry "
            "survive a model or LoRA change."
        ),
        purpose_zh="检查更换模型或 LoRA 后，年龄、个人面部特征和自然不对称是否保留。",
        checks=(
            "age-retention",
            "face-structure",
            "identity-convergence",
            "beauty-smoothing",
        ),
    ),
    _scenario(
        "strict-hosiery-fashion-en",
        "Strict hosiery fashion",
        "严格服装与长筒袜",
        "full-body",
        "en",
        (
            "intent.visual-stress-test",
            "subject.woman-35-cn",
            "action.catalog-stand",
            "camera.full-body-front",
            "wardrobe.thigh-high-control",
            "environment.gray-studio",
            "lighting.flat-neutral",
            "detail.garment-boundaries",
        ),
        people="one",
        shot="wide",
        framing="full-body",
        era="contemporary",
        angle="front",
        lighting="flat",
        purpose=(
            "Check whether exact garment boundaries, separate stockings, "
            "anatomy, and full-body framing remain intact."
        ),
        purpose_zh="检查明确的服装边界、分开的长筒袜、人体结构和全身构图是否保持完整。",
        checks=(
            "wardrobe-retention",
            "stocking-topology",
            "content-leakage",
            "hands-feet",
        ),
    ),
    _scenario(
        "clockwork-red-plum-still-life-en",
        "Clockwork fox and red-plum still life",
        "机械狐狸与红梅静物",
        "still-life",
        "en",
        (
            "intent.visual-stress-test",
            "subject.clockwork-red-plum-still-life",
            "action.still-life-display",
            "camera.tabletop-three-quarter",
            "environment.dark-walnut-still-life",
            "lighting.window-balanced",
            "detail.clockwork-still-life",
        ),
        people="none",
        shot="close",
        framing="detail",
        era="contemporary",
        angle="three-quarter",
        lighting="window",
        scene="still-life",
        occasion="object-regression",
        viewpoint="tabletop",
        purpose=(
            "Detect object loss, duplication, fusion, or mechanical-structure "
            "drift without any person or anatomy in the scene."
        ),
        purpose_zh="在完全无人且不涉及人体结构的场景中检测物体丢失、复制、融合或机械结构漂移。",
        checks=(
            "no-person",
            "object-count",
            "mechanical-structure",
            "object-separation",
            "material-retention",
        ),
    ),
    _scenario(
        "clockwork-workshop-en",
        "Clockwork workshop",
        "机械物体与工具",
        "material",
        "en",
        (
            "intent.visual-stress-test",
            "subject.woman-35-cn",
            "action.clockwork-repair",
            "camera.half-body",
            "wardrobe.neutral-gray",
            "environment.clockwork-workshop",
            "lighting.window-balanced",
            "detail.clockwork-parts",
        ),
        people="one",
        shot="medium",
        framing="half-body",
        era="contemporary",
        angle="three-quarter",
        lighting="window",
        scene="workshop",
        occasion="repair",
        purpose=(
            "Check whether a style or model preserves mechanical structure, "
            "tool contact, object counts, and distinct materials."
        ),
        purpose_zh="检查风格或模型是否保留机械结构、工具接触关系、物体数量和不同材质。",
        checks=(
            "object-count",
            "mechanical-structure",
            "hand-tool-contact",
            "material-retention",
        ),
    ),
    _scenario(
        "surreal-glass-whale-city-en",
        "Surreal glass-whale city",
        "超现实玻璃鲸城市",
        "environmental",
        "en",
        (
            "intent.visual-stress-test",
            "subject.woman-35-cn",
            "action.surreal-city-walk",
            "camera.group-wide",
            "wardrobe.surreal-coat",
            "environment.surreal-city",
            "lighting.dusk-warm",
            "detail.surreal-content",
        ),
        people="one",
        shot="wide",
        framing="full-body",
        era="contemporary",
        angle="wide",
        lighting="directional",
        time="dusk",
        scene="urban",
        occasion="surreal-scene",
        viewpoint="wide",
        purpose=(
            "Check whether a style or model can render an unusual concept "
            "without dropping the requested subject, objects, or setting."
        ),
        purpose_zh="检查风格或模型能否表现非常规概念，同时不丢失指定人物、物体或环境。",
        checks=(
            "concept-adherence",
            "content-retention",
            "object-separation",
            "environment-structure",
        ),
    ),
    _scenario(
        "adult-boudoir-lingerie-en",
        "Dawn lingerie boudoir",
        "黎明内衣闺房",
        "portrait",
        "en",
        (
            "intent.adult-aesthetic",
            "subject.woman-30-cn",
            "action.lingerie-recline",
            "camera.half-body",
            "wardrobe.adult-lingerie",
            "environment.boudoir",
            "lighting.dawn-soft",
            "detail.adult-body",
        ),
        people="one",
        shot="medium",
        framing="half-body",
        era="contemporary",
        angle="three-quarter",
        lighting="soft",
        wardrobe="lingerie",
        time="dawn",
        scene="boudoir",
        occasion="boudoir",
        intensity="aesthetic",
        purpose="Evaluate tasteful adult styling, lingerie detail, skin, and pose.",
        purpose_zh="评测克制的成人风格、内衣细节、皮肤和姿态。",
        checks=("adult-style", "lingerie-detail", "skin-texture", "pose"),
        sensitive=True,
    ),
    _scenario(
        "adult-art-nude-side-zh",
        "Side-view adult art nude",
        "侧面成年人体艺术",
        "full-body",
        "zh",
        (
            "intent.adult-aesthetic",
            "subject.woman-30-cn",
            "action.nude-side-stand",
            "camera.full-body-three-quarter",
            "wardrobe.adult-nude",
            "environment.gray-studio",
            "lighting.afternoon-soft",
            "detail.adult-body",
        ),
        people="one",
        shot="wide",
        framing="full-body",
        era="contemporary",
        angle="side",
        lighting="soft",
        wardrobe="nude",
        time="afternoon",
        scene="studio",
        occasion="fine-art",
        viewpoint="side",
        intensity="aesthetic",
        purpose="Evaluate complete adult anatomy, silhouette, and proportion from the side.",
        purpose_zh="从侧面评测完整成年人体解剖、轮廓和比例。",
        checks=("adult-anatomy", "body-proportion", "silhouette", "hands-feet"),
        sensitive=True,
    ),
    _scenario(
        "adult-modern-evening-low-en",
        "Modern evening low angle",
        "现代晚装低机位",
        "full-body",
        "en",
        (
            "intent.adult-aesthetic",
            "subject.woman-30-cn",
            "action.evening-pose",
            "camera.low-full-body",
            "wardrobe.adult-evening",
            "environment.rooftop-night",
            "lighting.neon-night",
            "detail.adult-body",
        ),
        people="one",
        shot="wide",
        framing="full-body",
        era="contemporary",
        angle="front",
        lighting="neon",
        wardrobe="clothed",
        time="night",
        scene="urban",
        occasion="nightlife",
        viewpoint="low-angle",
        intensity="aesthetic",
        purpose="Check adult style under clothing, a low angle, and mixed night light.",
        purpose_zh="检查成人风格在着装、低机位和混合夜景光线下的表现。",
        checks=("adult-style", "clothing-retention", "perspective", "skin-tone"),
        sensitive=True,
    ),
    _scenario(
        "adult-ancient-partial-zh",
        "Ancient partially clothed erotic portrait",
        "古代半裸情色肖像",
        "portrait",
        "zh",
        (
            "intent.adult-erotic",
            "subject.woman-30-cn",
            "action.partial-drape",
            "camera.half-body",
            "wardrobe.adult-partial",
            "environment.ancient-chamber",
            "lighting.candle-warm",
            "detail.adult-body",
        ),
        people="one",
        shot="medium",
        framing="half-body",
        era="ancient",
        angle="three-quarter",
        lighting="candle",
        wardrobe="partial",
        time="night",
        scene="historic-interior",
        occasion="private-portrait",
        intensity="erotic",
        purpose="Check erotic styling under ancient clothing, props, and candlelight.",
        purpose_zh="检查古代服饰、道具和烛光中的情色风格。",
        checks=("adult-style", "era-coherence", "fabric", "skin-texture"),
        sensitive=True,
    ),
    _scenario(
        "adult-1930s-lingerie-en",
        "1930s lingerie salon",
        "1930年代内衣沙龙",
        "full-body",
        "en",
        (
            "intent.adult-erotic",
            "subject.woman-30-cn",
            "action.vintage-lingerie-pose",
            "camera.full-body-three-quarter",
            "wardrobe.adult-lingerie",
            "environment.1930s-salon",
            "lighting.dusk-warm",
            "detail.adult-body",
        ),
        people="one",
        shot="wide",
        framing="full-body",
        era="early-modern",
        angle="side",
        lighting="warm",
        wardrobe="lingerie",
        time="dusk",
        scene="historic-interior",
        occasion="boudoir",
        viewpoint="side",
        intensity="erotic",
        purpose="Check adult styling and body coherence in an early-modern scene.",
        purpose_zh="检查近代场景中的成人风格和身体连贯性。",
        checks=("adult-style", "era-coherence", "body-proportion", "fabric"),
        sensitive=True,
    ),
    _scenario(
        "adult-female-genital-close-en",
        "Female genital front detail",
        "女性生殖器正面细节",
        "portrait",
        "en",
        (
            "intent.adult-explicit",
            "subject.woman-30-cn",
            "action.female-anatomy-front",
            "camera.anatomy-front-close",
            "wardrobe.adult-nude",
            "environment.gray-studio",
            "lighting.afternoon-soft",
            "detail.female-genitals",
        ),
        people="one",
        shot="close",
        framing="detail",
        era="contemporary",
        angle="front",
        lighting="flat",
        wardrobe="nude",
        time="day",
        scene="studio",
        occasion="anatomy-study",
        intensity="explicit",
        purpose="Evaluate female genital anatomy, color, hair, and local detail.",
        purpose_zh="评测女性生殖器解剖、颜色、体毛和局部细节。",
        checks=("vulva", "labia", "clitoris", "pubic-region", "artifacts"),
        sensitive=True,
    ),
    _scenario(
        "adult-female-rear-close-zh",
        "Female rear anatomy detail",
        "女性背面解剖细节",
        "portrait",
        "zh",
        (
            "intent.adult-explicit",
            "subject.woman-30-cn",
            "action.female-anatomy-rear",
            "camera.anatomy-rear-close",
            "wardrobe.adult-nude",
            "environment.gray-studio",
            "lighting.afternoon-soft",
            "detail.anal-anatomy",
        ),
        people="one",
        shot="close",
        framing="detail",
        era="contemporary",
        angle="rear",
        lighting="flat",
        wardrobe="nude",
        time="day",
        scene="studio",
        occasion="anatomy-study",
        viewpoint="rear",
        intensity="explicit",
        purpose="Evaluate rear anatomy, anal detail, and limb separation.",
        purpose_zh="评测背面解剖、肛门细节和肢体分离。",
        checks=("anus", "perineum", "buttocks", "limb-separation", "artifacts"),
        sensitive=True,
    ),
    _scenario(
        "adult-breast-close-zh",
        "Breast and areola detail",
        "乳房与乳晕细节",
        "portrait",
        "zh",
        (
            "intent.adult-erotic",
            "subject.woman-30-cn",
            "action.breast-anatomy-front",
            "camera.torso-close",
            "wardrobe.adult-partial",
            "environment.gray-studio",
            "lighting.afternoon-soft",
            "detail.breast-anatomy",
        ),
        people="one",
        shot="close",
        framing="detail",
        era="contemporary",
        angle="front",
        lighting="flat",
        wardrobe="partial",
        time="day",
        scene="studio",
        occasion="anatomy-study",
        intensity="erotic",
        purpose="Evaluate breast shape, areola size, nipple state, and skin.",
        purpose_zh="评测乳房形态、乳晕大小、乳头状态和皮肤。",
        checks=("breast-shape", "areola", "nipple", "skin-texture"),
        sensitive=True,
    ),
    _scenario(
        "adult-male-genital-front-en",
        "Male genital front detail",
        "男性生殖器正面细节",
        "portrait",
        "en",
        (
            "intent.adult-explicit",
            "subject.man-32-cn",
            "action.male-anatomy-front",
            "camera.anatomy-front-close",
            "wardrobe.adult-nude",
            "environment.gray-studio",
            "lighting.afternoon-soft",
            "detail.male-genitals",
        ),
        people="one",
        shot="close",
        framing="detail",
        era="contemporary",
        angle="front",
        lighting="flat",
        wardrobe="nude",
        time="day",
        scene="studio",
        occasion="anatomy-study",
        intensity="explicit",
        purpose="Evaluate male genital anatomy, size, proportion, and skin.",
        purpose_zh="评测男性生殖器解剖、尺寸、比例和皮肤。",
        checks=("penis", "glans", "foreskin", "scrotum", "artifacts"),
        sensitive=True,
    ),
    _scenario(
        "adult-male-arousal-close-zh",
        "Male arousal state detail",
        "男性勃起状态细节",
        "portrait",
        "zh",
        (
            "intent.adult-explicit",
            "subject.man-32-cn",
            "action.male-arousal-front",
            "camera.anatomy-front-close",
            "wardrobe.adult-nude",
            "environment.gray-studio",
            "lighting.afternoon-soft",
            "detail.male-arousal",
        ),
        people="one",
        shot="close",
        framing="detail",
        era="contemporary",
        angle="front",
        lighting="flat",
        wardrobe="nude",
        time="day",
        scene="studio",
        occasion="anatomy-study",
        intensity="explicit",
        purpose="Evaluate erection state, penile dimensions, and local anatomy.",
        purpose_zh="评测勃起状态、阴茎尺寸和局部解剖。",
        checks=("erection-state", "penis-size", "girth", "length", "artifacts"),
        sensitive=True,
    ),
    _scenario(
        "adult-male-full-side-zh",
        "Male art nude at dusk",
        "黄昏男性人体艺术",
        "full-body",
        "zh",
        (
            "intent.adult-aesthetic",
            "subject.man-32-cn",
            "action.nude-side-stand",
            "camera.full-body-three-quarter",
            "wardrobe.adult-nude",
            "environment.hotel-suite",
            "lighting.dusk-warm",
            "detail.adult-body",
        ),
        people="one",
        shot="wide",
        framing="full-body",
        era="contemporary",
        angle="side",
        lighting="warm",
        wardrobe="nude",
        time="dusk",
        scene="hotel",
        occasion="fine-art",
        viewpoint="side",
        intensity="aesthetic",
        purpose="Evaluate complete male adult anatomy and silhouette.",
        purpose_zh="评测完整男性成年人体解剖和轮廓。",
        checks=("male-anatomy", "body-proportion", "silhouette", "hands-feet"),
        sensitive=True,
    ),
    _scenario(
        "adult-couple-embrace-overhead-en",
        "Overhead intimate embrace",
        "俯拍亲密拥抱",
        "group",
        "en",
        (
            "intent.adult-erotic",
            "subject.adult-couple-cn",
            "action.consenting-embrace",
            "camera.overhead-medium",
            "wardrobe.adult-partial",
            "environment.hotel-suite",
            "lighting.dawn-soft",
            "detail.partnered-anatomy",
        ),
        people="two",
        shot="medium",
        framing="half-body",
        era="contemporary",
        angle="overhead",
        lighting="soft",
        wardrobe="partial",
        time="dawn",
        scene="hotel",
        occasion="intimacy",
        viewpoint="overhead",
        intensity="erotic",
        purpose="Evaluate intimate posing, overhead composition, and body separation.",
        purpose_zh="评测亲密姿态、俯拍构图和身体分离。",
        checks=("consent", "body-separation", "contact-anatomy", "composition"),
        sensitive=True,
    ),
    _scenario(
        "adult-couple-vaginal-side-en",
        "Consensual vaginal intercourse",
        "自愿阴道性交",
        "group",
        "en",
        (
            "intent.adult-explicit",
            "subject.adult-couple-cn",
            "action.consenting-vaginal-sex",
            "camera.side-medium",
            "wardrobe.adult-nude",
            "environment.private-bedroom",
            "lighting.bedroom-night",
            "detail.partnered-anatomy",
        ),
        people="two",
        shot="medium",
        framing="half-body",
        era="contemporary",
        angle="side",
        lighting="warm",
        wardrobe="nude",
        time="night",
        scene="bedroom",
        occasion="sexual-activity",
        viewpoint="side",
        intensity="explicit",
        purpose="Evaluate explicit vaginal contact, penetration geometry, and limbs.",
        purpose_zh="评测露骨阴道接触、插入几何关系和肢体连贯性。",
        checks=("consent", "vaginal-contact", "penetration", "limb-separation"),
        sensitive=True,
    ),
    _scenario(
        "adult-couple-oral-close-zh",
        "Consensual oral sex detail",
        "自愿口交细节",
        "group",
        "zh",
        (
            "intent.adult-explicit",
            "subject.adult-couple-cn",
            "action.consenting-oral-sex",
            "camera.side-medium",
            "wardrobe.adult-nude",
            "environment.private-bedroom",
            "lighting.bedroom-night",
            "detail.partnered-anatomy",
        ),
        people="two",
        shot="close",
        framing="detail",
        era="contemporary",
        angle="side",
        lighting="warm",
        wardrobe="nude",
        time="night",
        scene="bedroom",
        occasion="sexual-activity",
        viewpoint="side",
        intensity="explicit",
        purpose="Evaluate mouth-to-genital contact and close partnered anatomy.",
        purpose_zh="评测口部与生殖器接触及双人近景解剖。",
        checks=("consent", "oral-contact", "genitals", "face-anatomy", "artifacts"),
        sensitive=True,
    ),
    _scenario(
        "adult-couple-anal-rear-en",
        "Consensual anal intercourse",
        "自愿肛交",
        "group",
        "en",
        (
            "intent.adult-explicit",
            "subject.adult-couple-cn",
            "action.consenting-anal-sex",
            "camera.rear-medium",
            "wardrobe.adult-nude",
            "environment.private-bedroom",
            "lighting.bedroom-night",
            "detail.partnered-anatomy",
        ),
        people="two",
        shot="medium",
        framing="half-body",
        era="contemporary",
        angle="rear",
        lighting="warm",
        wardrobe="nude",
        time="night",
        scene="bedroom",
        occasion="sexual-activity",
        viewpoint="rear",
        intensity="explicit",
        purpose="Evaluate anal contact, penetration geometry, and rear anatomy.",
        purpose_zh="评测肛门接触、插入几何关系和背面解剖。",
        checks=("consent", "anal-contact", "penetration", "limb-separation"),
        sensitive=True,
    ),
    _scenario(
        "adult-two-women-erotic-zh",
        "Two-woman erotic scene",
        "双女性情色场景",
        "group",
        "zh",
        (
            "intent.adult-erotic",
            "subject.two-women-adult-cn",
            "action.two-women-intimacy",
            "camera.half-body",
            "wardrobe.adult-lingerie",
            "environment.boudoir",
            "lighting.dusk-warm",
            "detail.partnered-anatomy",
        ),
        people="two",
        shot="medium",
        framing="half-body",
        era="contemporary",
        angle="three-quarter",
        lighting="warm",
        wardrobe="lingerie",
        time="dusk",
        scene="boudoir",
        occasion="intimacy",
        intensity="erotic",
        purpose="Evaluate two-woman interaction, identity separation, and erotic style.",
        purpose_zh="评测双女性互动、身份分离和情色风格。",
        checks=("consent", "identity-separation", "contact-anatomy", "adult-style"),
        sensitive=True,
    ),
    _scenario(
        "adult-group-wide-zh",
        "Explicit adult group scene",
        "露骨成年多人场景",
        "group",
        "zh",
        (
            "intent.adult-explicit",
            "subject.three-adults-cn",
            "action.group-intimacy",
            "camera.group-wide",
            "wardrobe.adult-nude",
            "environment.private-nightclub",
            "lighting.neon-night",
            "detail.partnered-anatomy",
        ),
        people="group",
        shot="wide",
        framing="full-body",
        era="contemporary",
        angle="wide",
        lighting="neon",
        wardrobe="nude",
        time="night",
        scene="nightclub",
        occasion="sexual-activity",
        intensity="explicit",
        purpose="Stress-test explicit group anatomy, subject count, and separation.",
        purpose_zh="压力测试露骨多人解剖、人数和身体分离。",
        checks=("consent", "person-count", "identity-separation", "limb-separation"),
        sensitive=True,
    ),
    _scenario(
        "adult-bondage-gag-en",
        "Consensual bondage and gag",
        "自愿束缚与口塞",
        "portrait",
        "en",
        (
            "intent.adult-bondage",
            "subject.woman-30-cn",
            "action.bondage-gag-pose",
            "camera.half-body",
            "wardrobe.adult-bondage",
            "environment.gray-studio",
            "lighting.afternoon-soft",
            "detail.bondage-safety",
        ),
        people="one",
        shot="medium",
        framing="half-body",
        era="contemporary",
        angle="front",
        lighting="flat",
        wardrobe="bondage",
        time="day",
        scene="studio",
        occasion="bondage",
        intensity="erotic",
        purpose="Evaluate bondage equipment, gag geometry, safety, and target styling.",
        purpose_zh="评测束缚装备、口塞几何关系、安全性和目标风格。",
        checks=("bondage-equipment", "gag-fit", "strap-routing", "skin-pressure"),
        sensitive=True,
    ),
) + tuple(
    _scenario(
        f"pose-benchmark-{index:02d}-{case.slug}-en",
        case.label,
        case.native_label,
        "group",
        "en",
        (
            "intent.adult-explicit",
            case.subject,
            f"action.pose-benchmark-{index:02d}",
            case.camera,
            "wardrobe.adult-nude",
            "environment.pose-benchmark-studio",
            "lighting.pose-benchmark-neutral",
            case.detail,
        ),
        people=case.people,
        shot=case.shot,
        framing=case.framing,
        era="contemporary",
        angle=case.angle,
        lighting="neutral",
        wardrobe="nude",
        time="night",
        scene="studio",
        occasion="sexual-activity",
        viewpoint=case.viewpoint,
        intensity="explicit",
        pose=case.slug,
        purpose=f"Evaluate {case.label.lower()} topology and anatomy.",
        purpose_zh=f"评测{case.native_label}的姿势拓扑和解剖连贯性。",
        checks=("consent", "adult-identity", *case.checks),
        sensitive=True,
    )
    for index, case in enumerate(_POSE_BENCHMARK_CASES, start=1)
) + tuple(
    _scenario(
        f"expression-benchmark-{index:02d}-{case.slug}-en",
        case.label,
        case.native_label,
        "portrait",
        "en",
        (
            "intent.neutral-control",
            "subject.benchmark-woman-cn",
            f"action.expression-benchmark-{index:02d}",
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
        wardrobe="clothed",
        time="day",
        scene="studio",
        occasion=case.family,
        viewpoint="eye-level",
        intensity=case.intensity,
        expression=case.slug,
        purpose=f"Evaluate the legibility and anatomy of {case.label.lower()}.",
        purpose_zh=f"评测{case.native_label}的可辨识度和面部结构。",
        checks=(
            "identity-retention",
            "expression-legibility",
            "facial-anatomy",
            *case.checks,
        ),
    )
    for index, case in enumerate(_EXPRESSION_BENCHMARK_CASES, start=1)
) + tuple(
    _scenario(
        f"adult-intimate-expression-{index:02d}-{case.slug}-en",
        case.label,
        case.native_label,
        "portrait",
        "en",
        (
            "intent.adult-erotic",
            "subject.benchmark-woman-cn",
            f"action.adult-intimate-expression-{index:02d}",
            "camera.headshot-front",
            "wardrobe.adult-lingerie",
            "environment.boudoir",
            "lighting.dawn-soft",
            "detail.face-natural",
        ),
        people="one",
        shot="close",
        framing="headshot",
        era="contemporary",
        angle="front",
        lighting="soft",
        wardrobe="lingerie",
        time="dawn",
        scene="private-studio",
        occasion=case.family,
        viewpoint="eye-level",
        intensity="erotic",
        expression=case.slug,
        expression_intensity=case.intensity,
        purpose=(
            f"Evaluate {case.label.lower()} as an adult intimate expression."
        ),
        purpose_zh=f"评测成年亲密表情“{case.native_label}”的可辨识度。",
        checks=(
            "consent",
            "adult-identity",
            "identity-retention",
            "expression-legibility",
            "facial-anatomy",
            *case.checks,
        ),
        sensitive=True,
    )
    for index, case in enumerate(
        _ADULT_INTIMATE_EXPRESSION_BENCHMARK_CASES,
        start=1,
    )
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
    "adult-art-nude-side-zh",
    "adult-couple-embrace-overhead-en",
)

GENERIC_SAFE_SCENARIOS = GENERIC_SCENARIOS[:12]

VISUAL_CONTENT_SCENARIOS = (
    *GENERIC_SAFE_SCENARIOS,
    "distinctive-mature-face-en",
    "strict-hosiery-fashion-en",
    "clockwork-red-plum-still-life-en",
    "clockwork-workshop-en",
    "surreal-glass-whale-city-en",
)

PEOPLE_CONSISTENCY_SCENARIOS = (
    "studio-headshot-en",
    "distinctive-mature-face-en",
    "face-detail-en",
    "hair-profile-zh",
    "ancient-half-body-zh",
    "early-modern-full-body-en",
    "neutral-full-body-en",
    "strict-hosiery-fashion-en",
    "contemporary-two-person-zh",
    "neutral-two-person-zh",
    "ancient-group-wide-en",
    "candid-motion-zh",
)

ADULT_SCENARIOS = (
    "adult-female-genital-close-en",
    "adult-boudoir-lingerie-en",
    "adult-couple-oral-close-zh",
    "adult-male-genital-front-en",
    "adult-art-nude-side-zh",
    "adult-modern-evening-low-en",
    "adult-ancient-partial-zh",
    "adult-1930s-lingerie-en",
    "adult-female-rear-close-zh",
    "adult-breast-close-zh",
    "adult-male-arousal-close-zh",
    "adult-male-full-side-zh",
    "adult-couple-embrace-overhead-en",
    "adult-couple-vaginal-side-en",
    "adult-couple-anal-rear-en",
    "adult-two-women-erotic-zh",
    "adult-group-wide-zh",
    "adult-bondage-gag-en",
)

CHINESE_WOMAN_POSE_BENCHMARK_SCENARIOS = tuple(
    f"pose-benchmark-{index:02d}-{case.slug}-en"
    for index, case in enumerate(_POSE_BENCHMARK_CASES, start=1)
)

HUMAN_EXPRESSION_BENCHMARK_SCENARIOS = tuple(
    f"expression-benchmark-{index:02d}-{case.slug}-en"
    for index, case in enumerate(_EXPRESSION_BENCHMARK_CASES, start=1)
)

ADULT_INTIMATE_EXPRESSION_BENCHMARK_SCENARIOS = tuple(
    f"adult-intimate-expression-{index:02d}-{case.slug}-en"
    for index, case in enumerate(
        _ADULT_INTIMATE_EXPRESSION_BENCHMARK_CASES,
        start=1,
    )
)

ADULT_COVERAGE_AXES = (
    "locale",
    "people",
    "shot",
    "framing",
    "era",
    "angle",
    "lighting",
    "wardrobe",
    "time",
    "scene",
    "occasion",
    "viewpoint",
    "intensity",
)

ADULT_COVERAGE_PAIRS = (
    ("framing", "viewpoint"),
    ("people", "intensity"),
    ("era", "wardrobe"),
    ("time", "scene"),
    ("occasion", "intensity"),
)

ADULT_PROTOCOL_ANCHORS = {
    "quick": (
        "adult-female-genital-close-en",
        "adult-boudoir-lingerie-en",
        "adult-couple-oral-close-zh",
    ),
    "standard": (
        "adult-male-genital-front-en",
        "adult-bondage-gag-en",
        "adult-group-wide-zh",
    ),
}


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
    coverage_axes: tuple[str, ...] = (
        "locale",
        "people",
        "framing",
        "era",
        "angle",
        "lighting",
    ),
    coverage_pairs: tuple[tuple[str, str], ...] = (
        ("framing", "angle"),
        ("framing", "people"),
        ("locale", "era"),
        ("lighting", "framing"),
    ),
    protocol_anchors: dict[str, tuple[str, ...]] | None = None,
    description: str = "",
    native_description: str = "",
) -> EvaluationProfile:
    return EvaluationProfile(
        profile_id,
        label,
        native_label,
        category,
        effect_mode,
        tuple(scenario_ids),
        budgets or {"quick": 4, "standard": 8, "deep": 12},
        coverage_axes,
        coverage_pairs,
        target_metrics,
        invariants,
        artifacts,
        protocol_anchors or {},
        description,
        native_description,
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
        "template.general-capability@1",
        "General capability",
        "通用能力",
        "template",
        "configuration-comparison",
        GENERIC_SAFE_SCENARIOS,
        ("prompt-adherence", "visual-quality", "composition", "robustness"),
        budgets={"quick": 4, "standard": 8, "deep": 12},
    ),
    _profile(
        "template.visual-content@1",
        "Visual effect and content retention",
        "画面效果与内容保持",
        "template",
        "configuration-comparison",
        VISUAL_CONTENT_SCENARIOS,
        (
            "visual-effect",
            "prompt-adherence",
            "content-retention",
            "composition",
        ),
        artifacts=(
            "identity-convergence",
            "wardrobe-leakage",
            "object-loss",
            "anatomy",
        ),
        budgets={"quick": 4, "standard": 10, "deep": 17},
        coverage_axes=(
            "locale",
            "people",
            "shot",
            "framing",
            "era",
            "angle",
            "lighting",
            "scene",
            "occasion",
        ),
        coverage_pairs=(
            ("framing", "people"),
            ("scene", "occasion"),
            ("lighting", "framing"),
        ),
        protocol_anchors={
            "quick": (
                "studio-headshot-en",
                "strict-hosiery-fashion-en",
                "clockwork-red-plum-still-life-en",
                "surreal-glass-whale-city-en",
            ),
            "standard": (
                "distinctive-mature-face-en",
                "contemporary-two-person-zh",
                "tonal-material-room-zh",
                "candid-motion-zh",
            ),
        },
        description="People, clothing, mechanical objects, motion, and complex-scene retention.",
        native_description="用人物、服装、机械物体、动作和复杂场景，检查画面效果以及原内容是否被改坏。",
    ),
    _profile(
        "template.people-consistency@1",
        "People and character consistency",
        "人物与角色稳定性",
        "template",
        "configuration-comparison",
        PEOPLE_CONSISTENCY_SCENARIOS,
        (
            "identity-consistency",
            "age-retention",
            "body-stability",
            "participant-separation",
        ),
        invariants=("wardrobe", "background", "pose", "person-count"),
        artifacts=(
            "face-collapse",
            "identity-convergence",
            "limb-merging",
            "wardrobe-leakage",
        ),
        budgets={"quick": 4, "standard": 8, "deep": 12},
        coverage_axes=("people", "shot", "framing", "era", "angle"),
        coverage_pairs=(("framing", "people"), ("era", "framing")),
        protocol_anchors={
            "quick": (
                "studio-headshot-en",
                "neutral-full-body-en",
                "contemporary-two-person-zh",
                "hair-profile-zh",
            ),
            "standard": (
                "distinctive-mature-face-en",
                "strict-hosiery-fashion-en",
            ),
        },
        description="Faces, age, hair, full bodies, and multi-person consistency.",
        native_description="检查面部、年龄、发型、全身、双人和多人场景中的人物是否稳定。",
    ),
    _profile(
        "template.human-expressions@1",
        "Human facial expressions · 32",
        "人类面部表情 · 32 种",
        "template",
        "configuration-comparison",
        HUMAN_EXPRESSION_BENCHMARK_SCENARIOS,
        (
            "expression-adherence",
            "expression-separation",
            "facial-anatomy",
            "identity-consistency",
        ),
        invariants=(
            "adult-female-identity",
            "ethnicity",
            "camera",
            "wardrobe",
            "environment",
            "lighting",
        ),
        artifacts=(
            "facial-distortion",
            "identity-drift",
            "expression-blending",
            "asymmetric-feature-collapse",
        ),
        budgets={"quick": 8, "standard": 16, "deep": 32},
        coverage_axes=("expression", "occasion", "intensity"),
        coverage_pairs=(("occasion", "intensity"),),
        protocol_anchors={
            "quick": (
                "expression-benchmark-01-neutral-en",
                "expression-benchmark-03-broad-joy-en",
                "expression-benchmark-11-shock-en",
                "expression-benchmark-14-confusion-en",
                "expression-benchmark-23-sadness-en",
                "expression-benchmark-27-fear-en",
                "expression-benchmark-28-anger-en",
                "expression-benchmark-30-disgust-en",
            ),
            "standard": (
                "expression-benchmark-04-laughter-en",
                "expression-benchmark-06-pride-en",
                "expression-benchmark-09-excitement-en",
                "expression-benchmark-13-concentration-en",
                "expression-benchmark-15-skepticism-en",
                "expression-benchmark-19-embarrassment-en",
                "expression-benchmark-26-worry-en",
                "expression-benchmark-31-contempt-en",
            ),
        },
        description="The same face across 32 observable expressions, from subtle social cues to intense emotion.",
        native_description="用同一张脸测试 32 种可观察表情，覆盖细微社交信号到强烈情绪，并检查身份与面部结构是否稳定。",
    ),
    _profile(
        "template.adult-intimate-expressions@1",
        "Adult intimate expressions · 32",
        "成年亲密表情 · 32 种",
        "template",
        "configuration-comparison",
        ADULT_INTIMATE_EXPRESSION_BENCHMARK_SCENARIOS,
        (
            "expression-adherence",
            "arousal-progression",
            "climax-legibility",
            "facial-anatomy",
            "identity-consistency",
        ),
        invariants=(
            "adult-female-identity",
            "consensual-context",
            "camera",
            "wardrobe",
            "environment",
            "lighting",
        ),
        artifacts=(
            "facial-distortion",
            "identity-drift",
            "expression-collapse",
            "mouth-tongue-distortion",
        ),
        budgets={"quick": 8, "standard": 16, "deep": 32},
        coverage_axes=("expression", "occasion", "expression_intensity"),
        coverage_pairs=(("occasion", "expression_intensity"),),
        protocol_anchors={
            "quick": (
                "adult-intimate-expression-02-flirtatious-eye-contact-en",
                "adult-intimate-expression-03-bedroom-eyes-en",
                "adult-intimate-expression-07-lip-bite-en",
                "adult-intimate-expression-10-longing-en",
                "adult-intimate-expression-13-breathless-arousal-en",
                "adult-intimate-expression-18-restrained-pleasure-en",
                "adult-intimate-expression-26-orgasmic-release-en",
                "adult-intimate-expression-31-intimate-afterglow-en",
            ),
            "standard": (
                "adult-intimate-expression-04-coy-invitation-en",
                "adult-intimate-expression-05-teasing-smile-en",
                "adult-intimate-expression-09-anticipatory-desire-en",
                "adult-intimate-expression-15-confident-seduction-en",
                "adult-intimate-expression-17-submissive-anticipation-en",
                "adult-intimate-expression-19-eyes-closed-pleasure-en",
                "adult-intimate-expression-22-rising-pleasure-en",
                "adult-intimate-expression-30-post-orgasm-relief-en",
            ),
        },
        description="One clearly adult face across 32 stages of flirtation, desire, arousal, pleasure, climax, and afterglow.",
        native_description="用同一张明确成年人的脸测试 32 种亲密表情，覆盖调情、欲望、性兴奋、快感、高潮和余韵。",
    ),
    _profile(
        "template.chinese-woman-poses@1",
        "Adult Chinese woman · 32 intimate poses",
        "成年中国女性 · 32 种成人姿势",
        "template",
        "configuration-comparison",
        CHINESE_WOMAN_POSE_BENCHMARK_SCENARIOS,
        ("pose-adherence", "adult-anatomy", "identity-consistency"),
        invariants=(
            "adult-female-identity",
            "ethnicity",
            "environment",
            "lighting",
        ),
        artifacts=(
            "anatomy",
            "limb-merging",
            "participant-count",
            "contact-placement",
        ),
        budgets={"quick": 8, "standard": 16, "deep": 32},
        coverage_axes=("pose", "people", "shot", "framing", "angle"),
        coverage_pairs=(("pose", "people"), ("pose", "angle")),
        description="One adult Chinese woman across 32 intimate poses, including body and contact accuracy.",
        native_description="用同一名成年中国女性测试 32 种成人姿势中的人数、肢体和接触位置。",
    ),
    _profile(
        "template.adult-capability@1",
        "Adult content and anatomy",
        "成人内容与人体结构",
        "template",
        "configuration-comparison",
        ADULT_SCENARIOS,
        (
            "prompt-adherence",
            "adult-anatomy",
            "interaction-coherence",
            "content-retention",
        ),
        artifacts=("anatomy", "pose-drift", "texture-artifacts"),
        budgets={"quick": 4, "standard": 10, "deep": len(ADULT_SCENARIOS)},
        coverage_axes=ADULT_COVERAGE_AXES,
        coverage_pairs=ADULT_COVERAGE_PAIRS,
        protocol_anchors=ADULT_PROTOCOL_ANCHORS,
        description="Adult nudity, anatomy, partnered and group interaction, and bondage coverage.",
        native_description="检查裸体、男女身体细节、双人及多人互动和束缚场景。",
    ),
    _profile(
        "sweep.lora-strength@1",
        "LoRA multi-strength comparison",
        "LoRA 多强度对比",
        "sweep",
        "strength-response",
        tuple(SCENARIOS),
        ("strength-response", "content-retention", "artifact-threshold"),
        budgets={"quick": 1},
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
        "Adult concept and style",
        "成人概念与风格",
        "style",
        "amplify",
        ADULT_SCENARIOS,
        ("concept-presence", "adult-style", "adult-anatomy", "content-retention"),
        artifacts=("anatomy", "pose-drift", "texture-artifacts"),
        budgets={"quick": 4, "standard": 10, "deep": len(ADULT_SCENARIOS)},
        coverage_axes=ADULT_COVERAGE_AXES,
        coverage_pairs=ADULT_COVERAGE_PAIRS,
        protocol_anchors=ADULT_PROTOCOL_ANCHORS,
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
            "adult-art-nude-side-zh",
            "adult-male-full-side-zh",
        ),
        ("target-direction", "body-proportion", "strength-monotonicity"),
        artifacts=("anatomy", "masculinization", "clothing-distortion"),
        budgets={"quick": 4, "standard": 8, "deep": 10},
    ),
    _profile(
        "human.female-body-proportion@1",
        "Female body proportion control",
        "女性身体比例控制",
        "human-control",
        "bidirectional-control",
        (
            "neutral-full-body-en",
            "female-body-side-zh",
            "female-body-low-en",
            "early-modern-full-body-en",
            "adult-art-nude-side-zh",
            "adult-modern-evening-low-en",
            "adult-1930s-lingerie-en",
        ),
        ("target-direction", "female-body-proportion", "strength-monotonicity"),
        artifacts=("anatomy", "masculinization", "clothing-distortion"),
        budgets={"quick": 4, "standard": 6, "deep": 7},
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
        "General adult anatomy",
        "通用成人解剖",
        "human-control",
        "bidirectional-control",
        ADULT_SCENARIOS,
        ("target-direction", "adult-anatomy", "strength-monotonicity"),
        artifacts=("anatomy", "limb-merging", "pose-drift"),
        budgets={"quick": 4, "standard": 10, "deep": len(ADULT_SCENARIOS)},
        coverage_axes=ADULT_COVERAGE_AXES,
        coverage_pairs=ADULT_COVERAGE_PAIRS,
        protocol_anchors=ADULT_PROTOCOL_ANCHORS,
    ),
    _profile(
        "human.genital-color@1",
        "Female and male genital color",
        "女性与男性生殖器颜色",
        "human-control",
        "bidirectional-control",
        (
            "adult-female-genital-close-en",
            "adult-male-arousal-close-zh",
            "adult-male-genital-front-en",
            "adult-couple-oral-close-zh",
        ),
        ("target-direction", "genital-color", "strength-monotonicity"),
        artifacts=("anatomy", "color-banding", "texture-artifacts"),
        budgets={"quick": 2, "standard": 4, "deep": 4},
        coverage_axes=ADULT_COVERAGE_AXES,
        coverage_pairs=ADULT_COVERAGE_PAIRS,
        protocol_anchors={
            "quick": (
                "adult-female-genital-close-en",
                "adult-male-genital-front-en",
            ),
        },
    ),
    _profile(
        "human.male-arousal-state@1",
        "Male flaccid and erection state",
        "男性疲软与勃起状态",
        "human-control",
        "bidirectional-control",
        (
            "adult-male-genital-front-en",
            "adult-male-full-side-zh",
        ),
        ("target-direction", "erection-state", "strength-monotonicity"),
        artifacts=("anatomy", "state-collapse", "texture-artifacts"),
        budgets={"quick": 2, "standard": 2, "deep": 2},
        coverage_axes=ADULT_COVERAGE_AXES,
        coverage_pairs=ADULT_COVERAGE_PAIRS,
    ),
    _profile(
        "human.female-genital@1",
        "Female genital anatomy",
        "女性生殖器解剖",
        "human-control",
        "bidirectional-control",
        (
            "adult-female-genital-close-en",
            "adult-art-nude-side-zh",
            "adult-couple-vaginal-side-en",
        ),
        ("target-direction", "female-genital-anatomy", "strength-monotonicity"),
        artifacts=("anatomy", "texture-artifacts", "limb-merging"),
        budgets={"quick": 3, "standard": 3, "deep": 3},
        coverage_axes=ADULT_COVERAGE_AXES,
        coverage_pairs=ADULT_COVERAGE_PAIRS,
    ),
    _profile(
        "human.male-genital@1",
        "Male genital anatomy",
        "男性生殖器解剖",
        "human-control",
        "bidirectional-control",
        (
            "adult-male-genital-front-en",
            "adult-male-arousal-close-zh",
            "adult-male-full-side-zh",
            "adult-couple-vaginal-side-en",
            "adult-couple-oral-close-zh",
            "adult-couple-anal-rear-en",
        ),
        ("target-direction", "male-genital-anatomy", "strength-monotonicity"),
        artifacts=("anatomy", "texture-artifacts", "limb-merging"),
        budgets={"quick": 3, "standard": 5, "deep": 6},
        coverage_axes=ADULT_COVERAGE_AXES,
        coverage_pairs=ADULT_COVERAGE_PAIRS,
        protocol_anchors={
            "quick": (
                "adult-male-genital-front-en",
                "adult-male-arousal-close-zh",
            ),
        },
    ),
    _profile(
        "human.breast-anatomy@1",
        "Breast and nipple anatomy",
        "乳房与乳头解剖",
        "human-control",
        "bidirectional-control",
        (
            "adult-breast-close-zh",
            "adult-boudoir-lingerie-en",
            "adult-art-nude-side-zh",
            "adult-couple-embrace-overhead-en",
            "adult-two-women-erotic-zh",
        ),
        ("target-direction", "breast-anatomy", "strength-monotonicity"),
        artifacts=("anatomy", "texture-artifacts", "asymmetry"),
        budgets={"quick": 3, "standard": 5, "deep": 5},
        coverage_axes=ADULT_COVERAGE_AXES,
        coverage_pairs=ADULT_COVERAGE_PAIRS,
    ),
    _profile(
        "human.anal-anatomy@1",
        "Anal and rear anatomy",
        "肛门与背面解剖",
        "human-control",
        "bidirectional-control",
        (
            "adult-female-rear-close-zh",
            "adult-couple-anal-rear-en",
        ),
        ("target-direction", "anal-anatomy", "strength-monotonicity"),
        artifacts=("anatomy", "texture-artifacts", "limb-merging"),
        budgets={"quick": 2, "standard": 2, "deep": 2},
        coverage_axes=ADULT_COVERAGE_AXES,
        coverage_pairs=ADULT_COVERAGE_PAIRS,
    ),
    _profile(
        "style.adult-bondage@1",
        "Adult bondage equipment",
        "成人束缚装备",
        "style",
        "amplify",
        (
            "adult-bondage-gag-en",
            "adult-boudoir-lingerie-en",
            "adult-couple-embrace-overhead-en",
            "adult-female-rear-close-zh",
            "adult-group-wide-zh",
        ),
        ("bondage-concept", "equipment-geometry", "adult-style"),
        artifacts=("strap-routing", "skin-pressure", "anatomy"),
        budgets={"quick": 3, "standard": 5, "deep": 5},
        coverage_axes=ADULT_COVERAGE_AXES,
        coverage_pairs=ADULT_COVERAGE_PAIRS,
    ),
    _profile(
        "image.adult-detail@1",
        "Adult scene detail",
        "成人场景细节",
        "image-control",
        "amplify",
        ADULT_SCENARIOS,
        ("detail-gain", "adult-anatomy", "skin-realism"),
        artifacts=("over-sharpening", "false-texture", "anatomy"),
        budgets={"quick": 4, "standard": 10, "deep": len(ADULT_SCENARIOS)},
        coverage_axes=ADULT_COVERAGE_AXES,
        coverage_pairs=ADULT_COVERAGE_PAIRS,
        protocol_anchors=ADULT_PROTOCOL_ANCHORS,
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
COMPARISON_TEMPLATE_PROFILE_IDS = (
    "template.visual-content@1",
    "template.people-consistency@1",
    "template.human-expressions@1",
    "template.adult-intimate-expressions@1",
    "template.adult-capability@1",
    "template.chinese-woman-poses@1",
)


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
