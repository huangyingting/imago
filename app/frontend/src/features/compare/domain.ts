import { useI18n } from "../../i18n";
import { fileName } from "../../lib/format";
import type {
  ComparisonCase,
  ComparisonCaseReview,
  ComparisonCategory,
  ComparisonLoraTarget,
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
import { REVIEW_HARD_FAILURE_DEFECTS } from "./components/ReviewPanel";

/** A request to open one comparison run, e.g. from a job notification. */
export interface ComparisonFocus {
  runId: string;
  token: number;
}

export const ACTIVE_POLL_MS = 2_500;
export const PREVIEW_DELAY_MS = 80;
const SELECTED_COMPARISON_STORAGE_KEY = "imago-studio:selected-comparison";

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
  if (locale !== "zh-CN") return axis.replaceAll("-", " ");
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
  }[axis] ?? axis;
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

export function reviewSummaryValues(
  summary: ComparisonReviewSummary | undefined,
  review: ComparisonReview | null,
  totalCases: number,
) {
  const cases = Object.values(review?.cases ?? {});
  const decisions = {
    a: summary?.decision_counts?.a
      ?? cases.filter((item) => item.decision === "a").length,
    b: summary?.decision_counts?.b
      ?? cases.filter((item) => item.decision === "b").length,
    same: summary?.decision_counts?.same
      ?? cases.filter((item) => item.decision === "same").length,
  };
  const allDefects = cases.flatMap((item) => Object.values(item.defects).flat());
  return {
    reviewed: summary?.reviewed_cases ?? cases.filter(
      (item) =>
        item.decision !== null
        || item.preferred_variant_id !== null
        || Object.values(item.defects).some((defects) => defects.length > 0)
        || Boolean(item.notes),
    ).length,
    total: summary?.total_cases ?? totalCases,
    ...decisions,
    defects: summary?.defect_count ?? allDefects.length,
    hardFailures: summary?.hard_failure_count
      ?? allDefects.filter((defect) =>
        REVIEW_HARD_FAILURE_DEFECTS.includes(defect)
      ).length,
    overall: summary?.overall ?? review?.overall ?? null,
  };
}

function summarizeReview(
  review: ComparisonReview,
  totalCases: number,
): ComparisonReviewSummary {
  const values = reviewSummaryValues(undefined, review, totalCases);
  const cases = Object.values(review.cases);
  const defectCounts = cases.reduce<Record<string, number>>(
    (counts, item) => {
      Object.values(item.defects).flat().forEach((defect) => {
        counts[defect] = (counts[defect] ?? 0) + 1;
      });
      return counts;
    },
    {},
  );
  const hardFailureTags = Object.keys(defectCounts).filter((defect) =>
    REVIEW_HARD_FAILURE_DEFECTS.includes(defect)
  );
  const completedCases = cases.filter(
    (item) => item.decision !== null || item.preferred_variant_id !== null,
  ).length;
  return {
    reviewed_cases: values.reviewed,
    unreviewed_cases: Math.max(0, totalCases - values.reviewed),
    completed_cases: completedCases,
    remaining_cases: Math.max(0, totalCases - completedCases),
    total_cases: values.total,
    decision_counts: {
      a: values.a,
      b: values.b,
      same: values.same,
    },
    defect_count: values.defects,
    defect_case_count: cases.filter((item) =>
      Object.values(item.defects).some((defects) => defects.length > 0)
    ).length,
    defect_counts: defectCounts,
    hard_failure_count: values.hardFailures,
    hard_failure_case_count: cases.filter((item) =>
      Object.values(item.defects).some((defects) =>
        defects.some((defect) => hardFailureTags.includes(defect))
      )
    ).length,
    hard_failure_defect_tags: hardFailureTags,
    overall: values.overall,
    updated_at: review.updated_at,
    revision: review.revision,
  };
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
  try {
    return window.localStorage.getItem(SELECTED_COMPARISON_STORAGE_KEY);
  } catch {
    // Comparisons still work when browser storage is unavailable.
    return null;
  }
}

export function persistComparisonId(id: string | null): void {
  try {
    if (id) {
      window.localStorage.setItem(SELECTED_COMPARISON_STORAGE_KEY, id);
    } else {
      window.localStorage.removeItem(SELECTED_COMPARISON_STORAGE_KEY);
    }
  } catch {
    // Ignore unavailable local storage.
  }
}

export function comparisonSearchText(item: ComparisonRunSummary): string {
  return [
    item.name,
    item.kind,
    item.category,
    item.suite,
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
    ...item.base_loras.flatMap((target) => [
      target.id,
      target.item_id,
      target.label,
      target.native_label,
      target.collection_id,
      target.collection_label,
      target.category,
    ]),
    ...item.target_loras.flatMap((target) => [
      target.id,
      target.item_id,
      target.label,
      target.native_label,
      target.collection_id,
      target.collection_label,
      target.category,
    ]),
    ...(item.configurations ?? []).flatMap((configuration) => [
      configuration.label,
      configuration.model,
      ...configuration.loras.flatMap((target) => [
        target.id,
        target.item_id,
        target.label,
        target.native_label,
        target.collection_id,
        target.collection_label,
        target.category,
      ]),
    ]),
  ]
    .filter(Boolean)
    .join("\n")
    .toLocaleLowerCase();
}

export function protocolLabel(
  protocol: ComparisonSuite,
  t: ReturnType<typeof useI18n>["t"],
): string {
  return {
    quick: t("Quick"),
    standard: t("Standard"),
    deep: t("Deep"),
  }[protocol];
}

export function templateDescription(
  id: string,
  t: ReturnType<typeof useI18n>["t"],
): string {
  return {
    "template.visual-content@1": t(
      "People, clothing, mechanical objects, motion, and complex-scene retention.",
    ),
    "template.people-consistency@1": t(
      "Faces, age, hair, full bodies, and multi-person consistency.",
    ),
    "template.human-expressions@1": t(
      "The same face across 32 observable expressions, from subtle social cues to intense emotion.",
    ),
    "template.adult-intimate-expressions@1": t(
      "One clearly adult face across 32 stages of flirtation, desire, arousal, pleasure, climax, and afterglow.",
    ),
    "template.chinese-woman-poses@1": t(
      "One adult Chinese woman across 32 intimate poses, including body and contact accuracy.",
    ),
    "template.adult-capability@1": t(
      "Adult nudity, anatomy, partnered and group interaction, and bondage coverage.",
    ),
  }[id] ?? t("Reusable built-in prompt coverage.");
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
    review_summary: summary.review_summary
      ?? (_review ? summarizeReview(_review, cases.length) : undefined),
    case_count: cases.length,
    job_count: cases.reduce(
      (count, item) => count + item.variants.length,
      0,
    ),
  };
}
