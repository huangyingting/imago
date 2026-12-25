import { type Locale, serviceLabel, useI18n } from "../../i18n";
import { fileName } from "../../lib/format";
import type {
  ComparisonCase,
  ComparisonCaseReview,
  ComparisonCategory,
  ComparisonEvaluationProfile,
  ComparisonLoraTarget,
  ComparisonOptions,
  ComparisonPrompt,
  ComparisonReview,
  ComparisonReviewSummary,
  ComparisonRun,
  ComparisonRunLoraTarget,
  ComparisonRunState,
  ComparisonRunSummary,
  ComparisonSuite,
  ComparisonVariant,
} from "../../types/api";
import { readStored, writeStored } from "../../lib/storage";
import { STORAGE_KEYS } from "../../lib/storageKeys";

/** A request to open one comparison run, e.g. from a job notification. */
export interface ComparisonFocus {
  runId: string;
  token: number;
}

export const ACTIVE_POLL_MS = 2_500;
export const PREVIEW_DELAY_MS = 80;
const SELECTED_COMPARISON_STORAGE_KEY = STORAGE_KEYS.selectedComparison;

export interface SelectedComparisonResult {
  variant: ComparisonVariant;
  item: ComparisonCase;
  caseIndex: number;
  variantIndex: number;
}

export type ComparisonViewerMode = "single" | "group";
export type ComparisonPlannerMode = "suite" | "sweep";

export interface ComparisonLoraDraft {
  id: string;
  strength: number;
}

export interface AdditionalConfigurationDraft {
  key: string;
  model: string;
  loras: ComparisonLoraDraft[];
}

/** The published targets of LoRA ``selections``, skipping unknown ones. */
export function loraTargets(
  selections: readonly ComparisonLoraDraft[],
  options: ComparisonOptions | null,
): ComparisonLoraTarget[] {
  return selections.flatMap((selection) => {
    const target = options?.loras.find((item) => item.id === selection.id);
    return target ? [target] : [];
  });
}

/** What makes two configurations render the same: the model and its LoRAs. */
export function configurationSignature(
  model: string,
  loras: readonly ComparisonLoraDraft[],
): string {
  return JSON.stringify([model, loras]);
}

export function configurationBadge(index: number): string {
  return String.fromCharCode("A".charCodeAt(0) + index);
}

export function runConfigurations(run: ComparisonRun | ComparisonRunSummary) {
  if (run.configurations?.length) return run.configurations;
  return [
    {
      id: "baseline",
      label: configurationLabel(run.base_model, run.base_loras, "en-US"),
      model: run.base_model,
      loras: run.base_loras,
    },
    ...(run.target_model
      ? [{
          id: "candidate",
          label: configurationLabel(
            run.target_model,
            run.target_loras,
            "en-US",
          ),
          model: run.target_model,
          loras: run.target_loras,
        }]
      : []),
  ];
}

export function hasBlindOrder(item: ComparisonCase): boolean {
  return Boolean(item.review_pair || item.review_order?.length);
}

export function targetLabel(
  target: ComparisonLoraTarget,
  locale: string,
): string {
  const translated = target.translations?.[locale]?.label;
  return translated
    || (locale === "zh-CN" ? target.native_label : undefined)
    || target.label;
}

export function configurationLabel(
  model: string,
  loras: ComparisonRunLoraTarget[],
  locale: string,
): string {
  const stack = loras.map((target) => targetLabel(target, locale)).join(" + ");
  return stack ? `${fileName(model)} + ${stack}` : fileName(model);
}

export function categoryLabel(
  category: ComparisonCategory,
  t: ReturnType<typeof useI18n>["t"],
): string {
  return {
    suite: t("Template matrix"),
    sweep: t("Strength sweep"),
    style: t("Style LoRA"),
    character: t("Character LoRA"),
    "human-control": t("Human control"),
    "image-control": t("Image control"),
    other: t("Other LoRA"),
  }[category];
}

export function stateLabel(
  state: ComparisonRunState,
  t: ReturnType<typeof useI18n>["t"],
): string {
  return {
    queued: t("Queued"),
    running: t("Rendering…"),
    succeeded: t("Complete"),
    failed: t("Failed"),
    cancelled: t("Cancelled"),
    missing: t("Unavailable"),
  }[state];
}

export function promptLabel(prompt: ComparisonPrompt, locale: string): string {
  return locale === "zh-CN" ? prompt.native_label : prompt.label;
}

export function promptPeopleLabel(
  people: ComparisonPrompt["people"],
  t: ReturnType<typeof useI18n>["t"],
): string {
  return {
    none: t("no people"),
    one: t("one person"),
    two: t("two people"),
    group: t("group"),
  }[people];
}

export function formatRunDate(value: string, locale: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? value
    : new Intl.DateTimeFormat(locale, {
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      }).format(date);
}

export function formatStrength(value: number, locale: string): string {
  return value.toLocaleString(locale, {
    maximumFractionDigits: 3,
  });
}

export function coverageAxisLabel(axis: string, locale: string): string {
  if (locale !== "zh-CN") return axis.replaceAll("-", " ").replaceAll("_", " ");
  return {
    locale: "提示词语言",
    people: "人数",
    shot: "景别",
    framing: "取景范围",
    era: "时代",
    angle: "拍摄角度",
    lighting: "光线",
    wardrobe: "衣着",
    time: "时间",
    scene: "场景",
    occasion: "内容类型",
    viewpoint: "视角",
    intensity: "内容尺度",
    pose: "姿势",
    seed_batch: "种子批次",
  }[axis] ?? axis;
}

const ZH_CHECK_EXACT: Record<string, string> = {
  "adult-anatomy": "成人解剖结构",
  "adult-identity": "成年人特征",
  "adult-style": "成人风格",
  "age-retention": "年龄保持",
  "arm-ownership": "手臂归属",
  "architecture": "建筑结构",
  "artifacts": "画面伪影",
  "background-retention": "背景保持",
  "balance": "重心平衡",
  "beauty-smoothing": "过度磨皮",
  "body-proportion": "身材比例",
  "body-separation": "身体分离度",
  "bondage-equipment": "束缚道具",
  "breast-shape": "胸型",
  "clothing-retention": "服装保持",
  "color-cast": "色偏控制",
  "composition": "构图",
  "concept-adherence": "概念遵循",
  "consent": "画面合规",
  "contact-anatomy": "接触解剖",
  "content-leakage": "内容泄漏",
  "content-retention": "内容保持",
  "dynamic-range": "动态范围",
  "environment-structure": "环境结构",
  "era-coherence": "时代一致性",
  "expression-legibility": "表情清晰度",
  "fabric": "织物质感",
  "face-anatomy": "面部解剖",
  "face-artifacts": "面部伪影",
  "face-structure": "五官结构",
  "face-to-face-orientation": "面对面朝向",
  "face-visibility": "面部可见度",
  "facial-anatomy": "面部解剖",
  "female-anatomy": "女性解剖",
  "finger-anatomy": "手指结构",
  "folded-leg-topology": "折腿拓扑",
  "foot-placement": "脚部位置",
  "four-point-support": "四点支撑",
  "gag-fit": "口球贴合",
  "hair-edge": "发丝边缘",
  "hand-anatomy": "手部结构",
  "hand-placement": "手部位置",
  "hand-tool-contact": "手持道具接触",
  "hands": "手部",
  "hands-feet": "手脚细节",
  "highlight-shadow": "高光阴影",
  "identity": "人物身份",
  "identity-convergence": "身份趋同",
  "identity-leakage": "身份串扰",
  "identity-retention": "身份保持",
  "identity-separation": "多人身份区分",
  "language-robustness": "多语言稳健性",
  "limb-separation": "四肢分离",
  "lingerie-detail": "内衣细节",
  "male-anatomy": "男性解剖",
  "material-retention": "材质保持",
  "material-texture": "材质纹理",
  "mechanical-structure": "机械结构",
  "motion": "动态感",
  "no-person": "无人物误入",
  "object-count": "物体数量",
  "object-separation": "物体分离",
  "participant-count": "人物数量",
  "person-count": "人数准确",
  "perspective": "透视关系",
  "pose": "姿势",
  "proportion": "比例",
  "relative-size": "相对尺寸",
  "reverse-orientation": "反向朝向",
  "scale": "尺度比例",
  "seated-topology": "坐姿拓扑",
  "silhouette": "剪影轮廓",
  "single-subject": "单一主体",
  "skin-pressure": "皮肤受压形变",
  "skin-texture": "皮肤质感",
  "skin-tone": "肤色自然度",
  "squat-topology": "蹲姿拓扑",
  "standing-balance": "站姿平衡",
  "stocking-topology": "丝袜拓扑",
  "strap-routing": "绑带走向",
  "support": "支撑关系",
  "support-topology": "支撑拓扑",
  "suspended-balance": "悬空平衡",
  "target-direction": "目标方向",
  "target-effect": "目标效果",
  "tear-tracks": "泪痕细节",
  "toe-anatomy": "脚趾结构",
  "toy-placement": "道具位置",
  "viewpoint-robustness": "视角稳健性",
  "wardrobe-retention": "服饰保持",
  "watcher-placement": "旁观者位置",
  "weight-support": "受力支撑",
};

const ZH_CHECK_TOKENS: Record<string, string> = {
  adult: "成人",
  age: "年龄",
  alert: "警觉",
  alignment: "对齐",
  anal: "肛部",
  anatomy: "解剖",
  anus: "肛门",
  arch: "弓起",
  arched: "上扬",
  areola: "乳晕",
  asymmetry: "不对称",
  attentive: "专注",
  back: "后仰",
  backward: "后仰",
  balance: "平衡",
  bared: "露齿",
  bite: "轻咬",
  bowed: "低垂",
  breast: "胸部",
  breath: "呼吸",
  breathing: "呼吸",
  brief: "短暂",
  brow: "眉",
  brows: "眉毛",
  buttocks: "臀部",
  catching: "倒吸",
  central: "眉心",
  cheek: "脸颊",
  cheeks: "双颊",
  chin: "下巴",
  clitoris: "阴蒂",
  closed: "闭合",
  compression: "紧抿",
  constrained: "克制",
  contact: "接触",
  content: "惬意",
  controlled: "克制",
  corner: "嘴角",
  count: "数量",
  crinkle: "眼角纹",
  crossed: "翻眼",
  deep: "深",
  direct: "直视",
  downcast: "低垂",
  downturn: "下撇",
  downward: "向下",
  draw: "聚拢",
  drawn: "挑起",
  drop: "张落",
  dual: "双重",
  elevation: "扬起",
  engagement: "发力",
  entry: "入位",
  erection: "勃起",
  exhale: "呼气",
  eye: "眼部",
  eyebrow: "眉毛",
  eyelid: "眼睑",
  eyelids: "眼睑",
  eyes: "双眼",
  faint: "微弱",
  firm: "紧闭",
  firmly: "紧闭",
  fixed: "凝视",
  flare: "张开",
  flat: "平直",
  fluid: "液体",
  flush: "泛红",
  focused: "专注",
  foreskin: "包皮",
  forward: "前探",
  full: "完全",
  fully: "完全",
  furrow: "皱眉",
  gasp: "喘息",
  gaze: "视线",
  genitals: "私密部位",
  gentle: "轻柔",
  gently: "微",
  girth: "粗细",
  glans: "龟头",
  grimace: "紧绷表情",
  half: "半",
  hard: "锐利",
  head: "头部",
  heavy: "沉重",
  high: "高",
  horizontal: "横向",
  inhale: "吸气",
  inner: "内眉",
  intense: "强烈",
  intent: "专注",
  involuntary: "不自觉",
  jaw: "下颌",
  knit: "紧锁",
  labia: "阴唇",
  labial: "阴唇",
  laugh: "笑纹",
  leg: "腿部",
  length: "长度",
  lidded: "半垂",
  lift: "上提",
  lifted: "上提",
  light: "轻",
  lines: "纹路",
  lip: "嘴唇",
  lips: "双唇",
  loose: "放松",
  low: "低",
  lower: "下",
  lowered: "下垂",
  lying: "侧卧",
  moan: "呻吟",
  mouth: "口部",
  narrowed: "微眯",
  narrowing: "眯眼",
  nearly: "近乎",
  nipple: "乳头",
  nose: "鼻",
  nostril: "鼻翼",
  open: "张开",
  oral: "口腔",
  parted: "微张",
  peaked: "上挑",
  pelvic: "骨盆",
  penetration: "结合部位",
  penis: "阴茎",
  perineum: "会阴",
  placement: "位置",
  press: "抿唇",
  pressed: "紧抿",
  pubic: "耻骨区",
  pulled: "上拉",
  quick: "急促",
  raise: "上扬",
  raised: "抬起",
  rear: "后入",
  region: "区域",
  relaxation: "放松",
  relaxed: "放松",
  release: "放松",
  released: "放松",
  releasing: "松开",
  rest: "自然闭合",
  restrained: "克制",
  revealing: "露齿",
  rise: "上扬",
  rounded: "圆润",
  scrotum: "阴囊",
  sharp: "明显",
  shift: "偏移",
  short: "短促",
  side: "侧向",
  single: "单侧",
  size: "尺寸",
  slack: "松弛",
  slight: "轻微",
  small: "浅",
  smile: "微笑",
  smiling: "微笑",
  smooth: "舒展",
  smoothed: "舒展",
  soft: "柔和",
  softened: "柔和",
  softly: "轻闭",
  spread: "张开",
  squeeze: "紧闭",
  stare: "凝视",
  state: "状态",
  steady: "平稳",
  stretch: "拉伸",
  sustained: "持续",
  taut: "紧绷",
  teeth: "牙齿",
  tense: "紧绷",
  tension: "紧绷",
  tilt: "偏斜",
  tipped: "后仰",
  tongue: "舌部",
  tooth: "露齿",
  trembling: "微颤",
  tuck: "内收",
  uncontrolled: "失控",
  uneven: "不均",
  unfocused: "迷离",
  unilateral: "单侧",
  unwavering: "坚定",
  upper: "上",
  upward: "向上",
  vaginal: "阴道",
  vulva: "外阴",
  wide: "大幅",
  widening: "睁大",
  wrinkle: "皱起",
};

export function checkLabel(check: string, locale: Locale): string {
  if (locale !== "zh-CN") return check;
  const exact = ZH_CHECK_EXACT[check];
  if (exact) return exact;
  const parts = check.split(/[-_]+/).filter(Boolean);
  if (parts.length > 0 && parts.every((part) => part in ZH_CHECK_TOKENS)) {
    return parts.map((part) => ZH_CHECK_TOKENS[part]).join("");
  }
  return check;
}

export function differenceVariableLabel(
  variable: { kind: string; label: string },
  t: ReturnType<typeof useI18n>["t"],
): string {
  return {
    model: t("Checkpoint"),
    "lora-stack": t("LoRA stack"),
    "lora-added": t("LoRA added"),
    "lora-removed": t("LoRA removed"),
    "lora-order": t("LoRA order"),
    "lora-strength": t("LoRA strength"),
    "trigger-isolation": t("LoRA trigger"),
  }[variable.kind] ?? variable.label;
}

export function comparisonWarningMessage(
  warning: { code: string; message: string },
  t: ReturnType<typeof useI18n>["t"],
): string {
  return warning.code === "multiple_pixel_variables"
    ? t("Baseline and candidate change more than one pixel-affecting setting.")
    : warning.message;
}

export function visibleComparisonWarnings(
  difference: ComparisonRun["difference"],
  warnings: ComparisonRun["warnings"],
) {
  return (warnings ?? []).filter(
    (warning) =>
      !(
        difference?.status === "multiple"
        && warning.code === "multiple_pixel_variables"
      ),
  );
}

export function variantDisplayLabel(
  variant: ComparisonVariant,
  locale: string,
): string {
  return locale === "zh-CN" && variant.label === "LoRA off"
    ? "不使用 LoRA"
    : variant.label;
}

export function reviewVariantRole(
  item: ComparisonCase,
  variant: ComparisonVariant,
): "a" | "b" | "reference" | null {
  if (!item.review_pair) return null;
  if (variant.id === item.review_pair.a_variant_id) return "a";
  if (variant.id === item.review_pair.b_variant_id) return "b";
  if (variant.id === item.review_pair.reference_variant_id) return "reference";
  return null;
}

export function reviewVariantLabel(
  item: ComparisonCase,
  variant: ComparisonVariant,
  locale: string,
  blind: boolean,
): string {
  if (blind && item.review_pair) {
    const role = reviewVariantRole(item, variant);
    if (role === "a") return "A";
    if (role === "b") return "B";
    if (role === "reference") {
      return locale === "zh-CN" ? "参考" : "Reference";
    }
  }
  if (blind && item.review_order) {
    const index = item.review_order.indexOf(variant.id);
    if (index >= 0) return configurationBadge(index);
  }
  return variantDisplayLabel(variant, locale);
}

export function orderedVariants(
  item: ComparisonCase,
  blind: boolean,
): ComparisonVariant[] {
  if (!blind || !hasBlindOrder(item)) return item.variants;
  const order = item.review_pair
    ? [
        item.review_pair.a_variant_id,
        item.review_pair.b_variant_id,
        item.review_pair.reference_variant_id,
      ].filter((id): id is string => Boolean(id))
    : item.review_order ?? [];
  return [...item.variants].sort((left, right) => {
    const leftIndex = order.indexOf(left.id);
    const rightIndex = order.indexOf(right.id);
    return (leftIndex < 0 ? order.length : leftIndex)
      - (rightIndex < 0 ? order.length : rightIndex);
  });
}

export function emptyCaseReview(): ComparisonCaseReview {
  return {
    decision: null,
    preferred_variant_id: null,
    defects: {},
    notes: "",
  };
}

export function emptyReview(runId: string): ComparisonReview {
  return {
    schema: 1,
    run_id: runId,
    revision: 0,
    updated_at: "",
    blind: false,
    cases: {},
    overall: null,
    notes: "",
  };
}

/** The display values of the review summary the service computes. */
export function reviewSummaryValues(summary: ComparisonReviewSummary) {
  return {
    reviewed: summary.reviewed_cases,
    total: summary.total_cases,
    ...summary.decision_counts,
    defects: summary.defect_count,
    hardFailures: summary.hard_failure_count,
    overall: summary.overall,
  };
}

/** How many cases a review being edited has touched. */
export function reviewedCaseCount(review: ComparisonReview): number {
  return Object.values(review.cases).filter(
    (item) =>
      item.decision !== null
      || item.preferred_variant_id !== null
      || Object.values(item.defects).some((defects) => defects.length > 0)
      || Boolean(item.notes),
  ).length;
}

export function localizedPurpose(
  item: Pick<ComparisonCase, "purpose" | "purpose_zh" | "prompt">,
  locale: string,
): string {
  return locale === "zh-CN"
    ? item.purpose_zh || item.prompt.purpose_zh
    : item.purpose || item.prompt.purpose;
}

export function requiredConcepts(
  target: ComparisonLoraTarget | null,
  scenario: ComparisonPrompt | null,
  locale: string,
): string[] {
  const contractConcepts =
    target?.evaluation.prompt_contract?.required_concepts?.flatMap((concept) => {
      const value = locale === "zh-CN" ? concept.zh ?? concept.en : concept.en ?? concept.zh;
      return value ? [value] : [];
    }) ?? [];
  return [...new Set([
    ...contractConcepts,
    ...(scenario?.evaluation_concepts ?? []),
  ])];
}

export function visibleComparisonPrompt(
  item: ComparisonCase,
  variant: ComparisonVariant,
  blind: boolean,
): string {
  return blind && hasBlindOrder(item)
    ? item.prompt.prompt
    : (variant.effective_prompt ?? item.prompt.prompt);
}

export function readStoredComparisonId(): string | null {
  return readStored(SELECTED_COMPARISON_STORAGE_KEY);
}

export function persistComparisonId(id: string | null): void {
  writeStored(SELECTED_COMPARISON_STORAGE_KEY, id);
}

function loraSearchTerms(target: ComparisonRunSummary["base_loras"][number]) {
  return [
    target.id,
    target.item_id,
    target.label,
    target.native_label,
    target.collection_id,
    target.collection_label,
    target.category,
  ];
}

export function comparisonSearchText(item: ComparisonRunSummary): string {
  return [
    item.name,
    item.kind,
    item.protocol,
    item.progress.state,
    item.base_model,
    item.target_model,
    item.template_id,
    item.sweep?.lora_id,
    item.sweep?.prompt,
    item.profile?.id,
    item.profile?.label,
    item.profile?.native_label,
    ...item.base_loras.flatMap(loraSearchTerms),
    ...item.target_loras.flatMap(loraSearchTerms),
    ...(item.configurations ?? []).flatMap((configuration) => [
      configuration.label,
      configuration.model,
      ...configuration.loras.flatMap(loraSearchTerms),
    ]),
  ]
    .filter(Boolean)
    .join("\n")
    .toLocaleLowerCase();
}

/** A protocol's label as the service publishes it. */
export function protocolLabel(
  protocol: ComparisonSuite,
  protocols: ComparisonOptions["protocols"],
  locale: Locale,
  t: ReturnType<typeof useI18n>["t"],
): string {
  const option = protocols.find((item) => item.id === protocol);
  return option ? serviceLabel(option.label, locale, t) : protocol;
}

/** What a template covers, in the reader's language. */
export function templateDescription(
  template: Pick<ComparisonEvaluationProfile, "description" | "native_description">,
  locale: Locale,
): string {
  return locale === "zh-CN" ? template.native_description : template.description;
}

export function variantRoleLabel(
  run: ComparisonRun,
  variant: ComparisonVariant,
  variantIndex: number,
  t: ReturnType<typeof useI18n>["t"],
): string {
  if (run.kind === "suite") {
    if (runConfigurations(run).length === 2) {
      return variantIndex === 0
        ? t("Baseline configuration")
        : t("Candidate configuration");
    }
    return t("Configuration {label}", {
      label: configurationBadge(variantIndex),
    });
  }
  return (variant.active_lora_count ?? 0) === 0
    ? t("Reference · LoRA off")
    : t("Swept LoRA strength");
}

export function runSummary(run: ComparisonRun): ComparisonRunSummary {
  const { cases, schema: _schema, review: _review, ...summary } = run;
  return {
    ...summary,
    case_count: cases.length,
    job_count: cases.reduce(
      (count, item) => count + item.variants.length,
      0,
    ),
  };
}
