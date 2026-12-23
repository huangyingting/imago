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
