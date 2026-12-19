import {
  ArrowDown,
  ArrowUp,
  ChevronLeft,
  ChevronRight,
  CircleAlert,
  Copy,
  Download,
  Ellipsis,
  EyeOff,
  GitCompareArrows,
  Image as ImageIcon,
  Info,
  LayoutTemplate,
  LoaderCircle,
  Minus,
  PanelRightClose,
  PanelRightOpen,
  Pencil,
  Plus,
  Play,
  RefreshCw,
  RotateCcw,
  Save,
  Search,
  Settings2,
  SlidersHorizontal,
  Trash2,
  X,
} from "lucide-react";
import {
  memo,
  type KeyboardEvent as ReactKeyboardEvent,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { createPortal } from "react-dom";

import { Modal } from "../components/Modal";
import { Select } from "../components/Select";
import { Tooltip } from "../components/Tooltip";
import type { NotificationInput } from "../hooks/useNotifications";
import { useDismissiblePopover } from "../hooks/useDismissiblePopover";
import { useDialogFocus, useScrollLock } from "../hooks/useOverlay";
import { useSwipe } from "../hooks/useSwipe";
import { useI18n } from "../i18n";
import { ApiError, api, errorMessage } from "../lib/api";
import { fileName } from "../lib/format";
import { SAMPLERS } from "../lib/generation";
import {
  GRID_THUMBNAIL_SIDES,
  thumbnailSrcSet,
  thumbnailUrl,
} from "../lib/images";
import { isEditableTarget } from "../lib/keyboard";
import {
  calculateComparisonViewerLayout,
} from "../lib/comparisonViewer";
import type {
  ComparisonCategory,
  ComparisonCase,
  ComparisonKind,
  ComparisonLoraTarget,
  ComparisonOptions,
  ComparisonPlan,
  ComparisonPrompt,
  ComparisonReview,
  ComparisonCaseReview,
  ComparisonExportFormat,
  ComparisonReviewSummary,
  ComparisonRun,
  ComparisonRunLoraTarget,
  ComparisonRunState,
  ComparisonRunSummary,
  ComparisonSamplingProfile,
  ComparisonSubmission,
  ComparisonSuite,
  ComparisonSweepMode,
  ComparisonVariant,
  Sampler,
  Scheduler,
} from "../types/api";

const ACTIVE_POLL_MS = 2_500;
const PREVIEW_DELAY_MS = 80;
const SELECTED_COMPARISON_STORAGE_KEY = "imago-studio:selected-comparison";

export interface ComparisonFocus {
  runId: string;
  token: number;
}

interface CompareViewProps {
  onNotify: (input: NotificationInput) => void;
  focus?: ComparisonFocus | null;
  onFocusHandled?: (token: number) => void;
}

interface SelectedComparisonResult {
  variant: ComparisonVariant;
  item: ComparisonCase;
  caseIndex: number;
  variantIndex: number;
}

type ComparisonViewerMode = "single" | "group";
type ComparisonPlannerMode = "suite" | "sweep";

interface ComparisonLoraDraft {
  id: string;
  strength: number;
}

interface AdditionalConfigurationDraft {
  key: string;
  model: string;
  loras: ComparisonLoraDraft[];
}

function configurationBadge(index: number): string {
  return String.fromCharCode("A".charCodeAt(0) + index);
}

function runConfigurations(run: ComparisonRun | ComparisonRunSummary) {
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

function hasBlindOrder(item: ComparisonCase): boolean {
  return Boolean(item.review_pair || item.review_order?.length);
}

function targetLabel(
  target: ComparisonLoraTarget,
  locale: string,
): string {
  const translated = target.translations?.[locale]?.label;
  return translated
    || (locale === "zh-CN" ? target.native_label : undefined)
    || target.label;
}

function configurationLabel(
  model: string,
  loras: ComparisonRunLoraTarget[],
  locale: string,
): string {
  const stack = loras.map((target) => targetLabel(target, locale)).join(" + ");
  return stack ? `${fileName(model)} + ${stack}` : fileName(model);
}

function categoryLabel(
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

function stateLabel(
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

function promptLabel(prompt: ComparisonPrompt, locale: string): string {
  return locale === "zh-CN" ? prompt.native_label : prompt.label;
}

function promptPeopleLabel(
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

function formatRunDate(value: string, locale: string): string {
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

function formatStrength(value: number, locale: string): string {
  return value.toLocaleString(locale, {
    maximumFractionDigits: 3,
  });
}

function coverageAxisLabel(axis: string, locale: string): string {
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

function differenceVariableLabel(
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

function comparisonWarningMessage(
  warning: { code: string; message: string },
  t: ReturnType<typeof useI18n>["t"],
): string {
  return warning.code === "multiple_pixel_variables"
    ? t("Baseline and candidate change more than one pixel-affecting setting.")
    : warning.message;
}

function visibleComparisonWarnings(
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

function variantDisplayLabel(
  variant: ComparisonVariant,
  locale: string,
): string {
  return locale === "zh-CN" && variant.label === "LoRA off"
    ? "不使用 LoRA"
    : variant.label;
}

function reviewVariantRole(
  item: ComparisonCase,
  variant: ComparisonVariant,
): "a" | "b" | "reference" | null {
  if (!item.review_pair) return null;
  if (variant.id === item.review_pair.a_variant_id) return "a";
  if (variant.id === item.review_pair.b_variant_id) return "b";
  if (variant.id === item.review_pair.reference_variant_id) return "reference";
  return null;
}

function reviewVariantLabel(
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

function orderedVariants(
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

function emptyCaseReview(): ComparisonCaseReview {
  return {
    decision: null,
    preferred_variant_id: null,
    defects: {},
    notes: "",
  };
}

function emptyReview(runId: string): ComparisonReview {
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

function reviewSummaryValues(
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

function ReviewSummaryLine({
  summary,
  review = null,
  totalCases,
  compact = false,
}: {
  summary?: ComparisonReviewSummary;
  review?: ComparisonReview | null;
  totalCases: number;
  compact?: boolean;
}) {
  const { t } = useI18n();
  if (!summary && !review) return null;
  const values = reviewSummaryValues(summary, review, totalCases);
  const overall = values.overall === "candidate"
    ? t("Candidate")
    : values.overall === "hold"
      ? t("Hold")
      : values.overall === "reject"
        ? t("Reject")
        : t("No disposition");
  return (
    <span
      className="comparison-review-summary"
      data-compact={compact || undefined}
      aria-label={t("Review summary")}
    >
      <b>{t("{reviewed}/{total} reviewed", {
        reviewed: values.reviewed,
        total: values.total,
      })}</b>
      <em>A {values.a} · B {values.b} · = {values.same}</em>
      <em>
        {t("{defects} defects / {hard} hard failures", {
          defects: values.defects,
          hard: values.hardFailures,
        })}
      </em>
      <em>{overall}</em>
    </span>
  );
}

function localizedPurpose(
  item: Pick<ComparisonCase, "purpose" | "purpose_zh" | "prompt">,
  locale: string,
): string {
  return locale === "zh-CN"
    ? item.purpose_zh || item.prompt.purpose_zh
    : item.purpose || item.prompt.purpose;
}

function requiredConcepts(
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

function visibleComparisonPrompt(
  item: ComparisonCase,
  variant: ComparisonVariant,
  blind: boolean,
): string {
  return blind && hasBlindOrder(item)
    ? item.prompt.prompt
    : (variant.effective_prompt ?? item.prompt.prompt);
}

function readStoredComparisonId(): string | null {
  try {
    return window.localStorage.getItem(SELECTED_COMPARISON_STORAGE_KEY);
  } catch {
    // Comparisons still work when browser storage is unavailable.
    return null;
  }
}

function persistComparisonId(id: string | null): void {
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

function comparisonSearchText(item: ComparisonRunSummary): string {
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

function protocolLabel(
  protocol: ComparisonSuite,
  t: ReturnType<typeof useI18n>["t"],
): string {
  return {
    quick: t("Quick"),
    standard: t("Standard"),
    deep: t("Deep"),
  }[protocol];
}

function templateDescription(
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

function HelpTip({ label }: { label: string }) {
  return (
    <Tooltip label={label} placement="right">
      <button type="button" className="field__info" aria-label={label}>
        <Info size={13} aria-hidden="true" />
      </button>
    </Tooltip>
  );
}

function LoraStackEditor({
  id,
  label,
  selections,
  loras,
  max,
  onChange,
}: {
  id: string;
  label: string;
  selections: ComparisonLoraDraft[];
  loras: ComparisonLoraTarget[];
  max: number;
  onChange: (value: ComparisonLoraDraft[]) => void;
}) {
  const { locale, t } = useI18n();
  const selected = useMemo(
    () =>
      selections.flatMap((selection) => {
        const target = loras.find((item) => item.id === selection.id);
        return target ? [{ selection, target }] : [];
      }),
    [loras, selections],
  );
  const available = useMemo(
    () =>
      loras.filter(
        (target) =>
          target.evaluation.status !== "invalid"
          && !selections.some((selection) => selection.id === target.id),
      ),
    [loras, selections],
  );
  const [candidate, setCandidate] = useState("");

  useEffect(() => {
    setCandidate((current) =>
      available.some((target) => target.id === current)
        ? current
        : (available[0]?.id ?? "")
    );
  }, [available]);

  const add = () => {
    const target = available.find((item) => item.id === candidate);
    if (!target || selections.length >= max) return;
    onChange([
      ...selections,
      { id: target.id, strength: target.default_strength },
    ]);
  };

  return (
    <div className="comparison-config-stack">
      <div className="field__label-row">
        <span className="comparison-field-label">
          <span>{label}</span>
          <HelpTip
            label={t(
              "LoRAs are applied in order at the fixed strengths shown here.",
            )}
          />
        </span>
        <small>{selections.length}/{max}</small>
      </div>
      {selected.length > 0 && (
        <div className="comparison-stack" aria-label={label}>
          {selected.map(({ selection, target }, index) => (
            <div
              className="comparison-stack__member"
              data-fixed-strength
              key={target.id}
            >
              <span>
                <b>{index + 1}</b>
                <span>
                  <strong title={targetLabel(target, locale)}>
                    {targetLabel(target, locale)}
                  </strong>
                  <small>{categoryLabel(target.category, t)}</small>
                </span>
              </span>
              <input
                type="number"
                min={target.min_strength}
                max={target.max_strength}
                step={target.strength_step}
                value={selection.strength}
                aria-label={t("Strength for {label}", {
                  label: targetLabel(target, locale),
                })}
                onChange={(event) =>
                  onChange(
                    selections.map((item) =>
                      item.id === target.id
                        ? { ...item, strength: Number(event.target.value) }
                        : item
                    ),
                  )
                }
              />
              <span className="comparison-stack__actions">
                <Tooltip
                  label={t("Move {label} up", {
                    label: targetLabel(target, locale),
                  })}
                  placement="left"
                >
                  <button
                    type="button"
                    className="icon-button"
                    disabled={index === 0}
                    aria-label={t("Move {label} up", {
                      label: targetLabel(target, locale),
                    })}
                    onClick={() => {
                      const next = [...selections];
                      [next[index - 1], next[index]] = [
                        next[index]!,
                        next[index - 1]!,
                      ];
                      onChange(next);
                    }}
                  >
                    <ArrowUp size={13} aria-hidden="true" />
                  </button>
                </Tooltip>
                <Tooltip
                  label={t("Move {label} down", {
                    label: targetLabel(target, locale),
                  })}
                  placement="left"
                >
                  <button
                    type="button"
                    className="icon-button"
                    disabled={index === selected.length - 1}
                    aria-label={t("Move {label} down", {
                      label: targetLabel(target, locale),
                    })}
                    onClick={() => {
                      const next = [...selections];
                      [next[index], next[index + 1]] = [
                        next[index + 1]!,
                        next[index]!,
                      ];
                      onChange(next);
                    }}
                  >
                    <ArrowDown size={13} aria-hidden="true" />
                  </button>
                </Tooltip>
                <Tooltip
                  label={t("Remove {label}", {
                    label: targetLabel(target, locale),
                  })}
                  placement="left"
                >
                  <button
                    type="button"
                    className="icon-button"
                    aria-label={t("Remove {label}", {
                      label: targetLabel(target, locale),
                    })}
                    onClick={() =>
                      onChange(
                        selections.filter((item) => item.id !== target.id),
                      )
                    }
                  >
                    <Trash2 size={13} aria-hidden="true" />
                  </button>
                </Tooltip>
              </span>
            </div>
          ))}
        </div>
      )}
      {selections.length < max && available.length > 0 && (
        <div className="comparison-stack__add">
          <Select
            id={`${id}-add-lora`}
            value={candidate}
            onChange={setCandidate}
            compact
            options={available.map((target) => ({
              value: target.id,
              label: targetLabel(target, locale),
              hint: categoryLabel(target.category, t),
            }))}
          />
          <Tooltip label={t("Add LoRA")} placement="left">
            <button
              type="button"
              className="icon-button comparison-stack__add-button"
              aria-label={t("Add LoRA")}
              onClick={add}
            >
              <Plus size={15} aria-hidden="true" />
            </button>
          </Tooltip>
        </div>
      )}
      {selections.length === 0 && (
        <small className="field__hint">{t("No LoRA")}</small>
      )}
    </div>
  );
}

function ConfigurationEditor({
  id,
  title,
  badge,
  model,
  models,
  loras,
  availableLoras,
  maxLoras,
  onModelChange,
  onLorasChange,
  onRemove,
}: {
  id: string;
  title: string;
  badge: string;
  model: string;
  models: string[];
  loras: ComparisonLoraDraft[];
  availableLoras: ComparisonLoraTarget[];
  maxLoras: number;
  onModelChange: (value: string) => void;
  onLorasChange: (value: ComparisonLoraDraft[]) => void;
  onRemove?: () => void;
}) {
  const { t } = useI18n();
  return (
    <section
      id={id}
      className="comparison-config-card"
      aria-labelledby={`${id}-title`}
    >
      <header>
        <b aria-hidden="true">{badge}</b>
        <strong id={`${id}-title`}>{title}</strong>
        {onRemove && (
          <Tooltip
            label={t("Remove configuration {label}", { label: badge })}
            placement="left"
          >
            <button
              type="button"
              className="icon-button comparison-config-card__remove"
              aria-label={t("Remove configuration {label}", { label: badge })}
              onClick={onRemove}
            >
              <Trash2 size={13} aria-hidden="true" />
            </button>
          </Tooltip>
        )}
      </header>
      <div className="field">
        <label htmlFor={`${id}-model`}>{t("Model")}</label>
        <Select
          id={`${id}-model`}
          value={model}
          onChange={onModelChange}
          compact
          disabled={!models.length}
          options={models.map((item) => ({ value: item, label: item }))}
        />
      </div>
      <LoraStackEditor
        id={id}
        label={t("LoRA stack")}
        selections={loras}
        loras={availableLoras}
        max={maxLoras}
        onChange={onLorasChange}
      />
    </section>
  );
}

function variantRoleLabel(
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

function runSummary(run: ComparisonRun): ComparisonRunSummary {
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

const ResultGrid = memo(function ResultGrid({
  run,
  review,
  onOpen,
}: {
  run: ComparisonRun;
  review: ComparisonReview;
  onOpen: (
    variant: ComparisonVariant,
    item: ComparisonCase,
    caseIndex: number,
    variantIndex: number,
  ) => void;
}) {
  const { locale, t } = useI18n();
  const [openDetails, setOpenDetails] = useState<string | null>(null);
  const variantCount = Math.max(
    1,
    ...run.cases.map((item) => item.variants.length),
  );
  const columnCount =
    run.kind === "suite" && variantCount > 2 ? variantCount : 4;
  useEffect(() => setOpenDetails(null), [run.id]);

  return (
    <div className="comparison-grid-scroll">
      <div
        className="comparison-grid"
        data-columns={columnCount}
        style={{
          gridTemplateColumns:
            `repeat(${columnCount}, minmax(180px, 1fr))`,
          minWidth: `${columnCount * 180}px`,
        }}
      >
        {run.cases.flatMap((item, caseIndex) =>
          orderedVariants(item, review.blind).map((variant) => {
            const variantIndex = item.variants.findIndex(
              (candidate) => candidate.id === variant.id,
            );
            return (
            <figure
              className="comparison-grid__cell"
              data-state={variant.state}
              key={`${item.id}:${variant.id}`}
            >
              <div className="comparison-grid__media">
                {variant.image ? (
                  <>
                    <button
                      type="button"
                      className="comparison-grid__image"
                      onClick={() =>
                        onOpen(variant, item, caseIndex, variantIndex)
                      }
                      aria-label={t("Open {label} result", {
                        label: reviewVariantLabel(
                          item,
                          variant,
                          locale,
                          review.blind,
                        ),
                      })}
                    >
                      <img
                        src={thumbnailUrl(
                          variant.image,
                          GRID_THUMBNAIL_SIDES[1],
                        )}
                        srcSet={thumbnailSrcSet(variant.image)}
                        sizes="(max-width: 420px) 100vw, (max-width: 720px) 50vw, 25vw"
                        alt={reviewVariantLabel(
                          item,
                          variant,
                          locale,
                          review.blind,
                        )}
                        loading="lazy"
                        decoding="async"
                        draggable={false}
                      />
                    </button>
                    {openDetails === `${item.id}:${variant.id}` && (
                      <div
                        className="comparison-grid__details"
                        id={`comparison-details-${caseIndex}-${variantIndex}`}
                        role="region"
                        aria-label={t("Show {label} details", {
                          label: reviewVariantLabel(
                            item,
                            variant,
                            locale,
                            review.blind,
                          ),
                        })}
                      >
                        <strong>
                          {String(caseIndex + 1).padStart(2, "0")}
                          {" · "}
                          {promptLabel(item.prompt, locale)}
                        </strong>
                        <div>
                          {item.trigger && !(review.blind && hasBlindOrder(item)) && (
                            <span>{item.trigger}</span>
                          )}
                          <span>
                            {review.blind && hasBlindOrder(item)
                              ? t("Blind comparison")
                              : variantRoleLabel(
                                  run,
                                  variant,
                                  variantIndex,
                                  t,
                                )}
                          </span>
                          <span>{item.sampler}/{item.scheduler}</span>
                        </div>
                        {localizedPurpose(item, locale) && (
                          <p className="comparison-grid__purpose">
                            {localizedPurpose(item, locale)}
                          </p>
                        )}
                        {(item.checks ?? item.prompt.checks).length > 0 && (
                          <div className="comparison-grid__checks">
                            {(item.checks ?? item.prompt.checks).map((check) => (
                              <span key={check}>{check}</span>
                            ))}
                          </div>
                        )}
                        <p lang={item.prompt.language === "zh" ? "zh-CN" : "en"}>
                          {visibleComparisonPrompt(item, variant, review.blind)}
                        </p>
                      </div>
                    )}
                  </>
                ) : (
                  <div
                    className="comparison-grid__pending"
                    data-state={variant.state}
                  >
                    {variant.state === "failed" || variant.state === "missing" ? (
                      <CircleAlert size={24} aria-hidden="true" />
                    ) : variant.state === "running" ? (
                      <LoaderCircle className="spin" size={24} aria-hidden="true" />
                    ) : (
                      <ImageIcon size={24} aria-hidden="true" />
                    )}
                    <span>
                      {variant.job?.error
                        || (variant.state === "queued"
                          ? t("Waiting for a slot")
                          : stateLabel(variant.state, t))}
                    </span>
                  </div>
                )}
              </div>

              <figcaption className="comparison-grid__caption">
                <div className="comparison-grid__variant">
                  <Tooltip
                    label={reviewVariantLabel(
                      item,
                      variant,
                      locale,
                      review.blind,
                    )}
                    placement="top"
                  >
                    <strong tabIndex={0}>
                      {reviewVariantLabel(
                        item,
                        variant,
                        locale,
                        review.blind,
                      )}
                    </strong>
                  </Tooltip>
                  {variant.image ? (
                    <Tooltip
                      label={
                        openDetails === `${item.id}:${variant.id}`
                          ? t("Hide {label} details", {
                              label: reviewVariantLabel(
                                item,
                                variant,
                                locale,
                                review.blind,
                              ),
                            })
                          : t("Show {label} details", {
                              label: reviewVariantLabel(
                                item,
                                variant,
                                locale,
                                review.blind,
                              ),
                            })
                      }
                      placement="top"
                    >
                      <button
                        type="button"
                        className="comparison-grid__info-toggle"
                        aria-label={
                          openDetails === `${item.id}:${variant.id}`
                            ? t("Hide {label} details", {
                                label: reviewVariantLabel(
                                  item,
                                  variant,
                                  locale,
                                  review.blind,
                                ),
                              })
                            : t("Show {label} details", {
                                label: reviewVariantLabel(
                                  item,
                                  variant,
                                  locale,
                                  review.blind,
                                ),
                              })
                        }
                        aria-expanded={
                          openDetails === `${item.id}:${variant.id}`
                        }
                        aria-pressed={
                          openDetails === `${item.id}:${variant.id}`
                        }
                        aria-controls={`comparison-details-${caseIndex}-${variantIndex}`}
                        onClick={() =>
                          setOpenDetails((current) =>
                            current === `${item.id}:${variant.id}`
                              ? null
                              : `${item.id}:${variant.id}`
                          )
                        }
                      >
                        <Info size={17} strokeWidth={2.2} aria-hidden="true" />
                      </button>
                    </Tooltip>
                  ) : (
                    <span data-state={variant.state}>
                      {stateLabel(variant.state, t)}
                    </span>
                  )}
                </div>
              </figcaption>
            </figure>
            );
          }),
        )}
      </div>
    </div>
  );
});

const REVIEW_DEFECTS = [
  "anatomy",
  "identity",
  "prompt-adherence",
  "artifacts",
  "style",
] as const;
const REVIEW_HARD_FAILURE_DEFECTS: readonly string[] = [
  "anatomy",
  "artifacts",
  "content-loss",
  "identity",
  "prompt-adherence",
  "trigger-leakage",
];
const REVIEW_DECISIONS = ["a", "b", "same"] as const;
const REVIEW_OVERALL = ["candidate", "hold", "reject"] as const;
const DEFAULT_MAX_CASE_NOTE = 2_000;
const DEFAULT_MAX_REVIEW_NOTE = 4_000;

function defectTagLabel(
  defect: string,
  t: ReturnType<typeof useI18n>["t"],
): string {
  return {
    anatomy: t("anatomy"),
    artifacts: t("artifacts"),
    composition: t("composition"),
    "content-loss": t("content-loss"),
    identity: t("identity"),
    lighting: t("lighting"),
    "prompt-adherence": t("prompt-adherence"),
    style: t("style"),
    texture: t("texture"),
    "trigger-leakage": t("trigger-leakage"),
    wardrobe: t("wardrobe"),
    other: t("other"),
  }[defect] ?? defect.replaceAll("-", " ");
}

function ReviewPanel({
  run,
  review,
  reviewOptions,
  dirty,
  saving,
  error,
  onChange,
  onSave,
}: {
  run: ComparisonRun;
  review: ComparisonReview;
  reviewOptions?: ComparisonOptions["review"];
  dirty: boolean;
  saving: boolean;
  error: string | null;
  onChange: (review: ComparisonReview) => void;
  onSave: () => void;
}) {
  const { locale, t } = useI18n();
  const defectTags = reviewOptions?.defect_tags.length
    ? reviewOptions.defect_tags
    : REVIEW_DEFECTS;
  const hardFailureTags = new Set(
    reviewOptions?.hard_failure_defect_tags ?? [],
  );
  const decisions = reviewOptions?.decisions.length
    ? reviewOptions.decisions
    : REVIEW_DECISIONS;
  const overallOptions = reviewOptions?.overall.length
    ? reviewOptions.overall
    : REVIEW_OVERALL;
  const maxCaseNote =
    reviewOptions?.max_case_note ?? DEFAULT_MAX_CASE_NOTE;
  const maxReviewNote =
    reviewOptions?.max_note ?? DEFAULT_MAX_REVIEW_NOTE;
  const pairwiseReview = run.cases.every((item) => Boolean(item.review_pair));
  const reviewProgress = reviewSummaryValues(
    undefined,
    review,
    run.cases.length,
  );
  const updateCase = (
    caseId: string,
    update: (current: ComparisonCaseReview) => ComparisonCaseReview,
  ) => {
    onChange({
      ...review,
      cases: {
        ...review.cases,
        [caseId]: update(review.cases[caseId] ?? emptyCaseReview()),
      },
    });
  };
  const decisionLabel = (
    item: ComparisonCase,
    decision: "a" | "b" | "same",
  ) => {
    if (decision === "same") return t("Same");
    const letter = decision.toUpperCase();
    if (review.blind || !item.review_pair) return letter;
    const variantId = decision === "a"
      ? item.review_pair.a_variant_id
      : item.review_pair.b_variant_id;
    const variant = item.variants.find((candidate) => candidate.id === variantId);
    if (!variant) return letter;
    const variantIndex = item.variants.findIndex(
      (candidate) => candidate.id === variant.id,
    );
    const mappedLabel = run.kind === "suite"
      ? variantRoleLabel(run, variant, variantIndex, t)
      : variantDisplayLabel(variant, locale);
    return `${letter} · ${mappedLabel}`;
  };

  return (
    <section
      className="comparison-review"
      id="comparison-review-panel"
      aria-labelledby="comparison-review-title"
    >
      <header>
        <div>
          <h2 id="comparison-review-title">{t("Review")}</h2>
          <small>
            {t("{reviewed}/{total} reviewed", {
              reviewed: reviewProgress.reviewed,
              total: reviewProgress.total,
            })}
          </small>
        </div>
        <label className="comparison-review__blind">
          <input
            type="checkbox"
            checked={review.blind}
            disabled={saving}
            onChange={(event) =>
              onChange({ ...review, blind: event.target.checked })
            }
          />
          <EyeOff size={14} aria-hidden="true" />
          <span>{t(pairwiseReview ? "Blind A/B" : "Blind review")}</span>
        </label>
      </header>
      <div className="comparison-review__body">
        <div className="comparison-review__cases">
          {run.cases.map((item, caseIndex) => {
            const caseReview = review.cases[item.id] ?? emptyCaseReview();
            const preferredVariant = item.variants.find(
              (variant) => variant.id === caseReview.preferred_variant_id,
            );
            return (
              <details className="comparison-review__case" key={item.id}>
                <summary>
                  <span>
                    <b>{String(caseIndex + 1).padStart(2, "0")}</b>
                    <span>
                      <strong>{promptLabel(item.prompt, locale)}</strong>
                      <small>{localizedPurpose(item, locale)}</small>
                    </span>
                  </span>
                  <i>
                    {item.review_pair
                      ? caseReview.decision
                        ? decisionLabel(item, caseReview.decision)
                        : t("Not reviewed")
                      : preferredVariant
                        ? reviewVariantLabel(
                            item,
                            preferredVariant,
                            locale,
                            review.blind,
                          )
                        : t("Not reviewed")}
                  </i>
                </summary>
                <div className="comparison-review__case-body">
                  {item.review_pair ? (
                    <div
                      className="segmented comparison-review__decision"
                      role="group"
                      aria-label={t("Decision for {label}", {
                        label: promptLabel(item.prompt, locale),
                      })}
                    >
                      {decisions.map((decision) => (
                        <button
                          type="button"
                          className={`segmented__option ${
                            caseReview.decision === decision ? "is-active" : ""
                          }`}
                          aria-pressed={caseReview.decision === decision}
                          disabled={saving}
                          onClick={() =>
                            updateCase(item.id, (current) => ({
                              ...current,
                              decision: current.decision === decision ? null : decision,
                            }))
                          }
                          key={decision}
                        >
                          {decisionLabel(item, decision)}
                        </button>
                      ))}
                    </div>
                  ) : (
                    <label className="comparison-review__preferred">
                      <span>{t("Preferred result")}</span>
                      <select
                        value={caseReview.preferred_variant_id ?? ""}
                        disabled={saving}
                        onChange={(event) =>
                          updateCase(item.id, (current) => ({
                            ...current,
                            preferred_variant_id: event.target.value || null,
                          }))
                        }
                      >
                        <option value="">{t("No preference")}</option>
                        {orderedVariants(item, review.blind).map((variant) => (
                          <option value={variant.id} key={variant.id}>
                            {reviewVariantLabel(item, variant, locale, review.blind)}
                          </option>
                        ))}
                      </select>
                    </label>
                  )}
                  <div className="comparison-review__variants">
                    {orderedVariants(item, review.blind).map((variant) => (
                      <fieldset key={variant.id}>
                        <legend>
                          {reviewVariantLabel(item, variant, locale, review.blind)}
                        </legend>
                        <div className="comparison-review__defects">
                          {defectTags.map((defect) => {
                            const selected =
                              caseReview.defects[variant.id]?.includes(defect) ?? false;
                            const hardFailure = hardFailureTags.has(defect);
                            return (
                              <label
                                data-hard-failure={hardFailure || undefined}
                                key={defect}
                              >
                                <input
                                  type="checkbox"
                                  checked={selected}
                                  disabled={saving}
                                  onChange={() =>
                                    updateCase(item.id, (current) => {
                                      const existing = current.defects[variant.id] ?? [];
                                      return {
                                        ...current,
                                        defects: {
                                          ...current.defects,
                                          [variant.id]: selected
                                            ? existing.filter((itemDefect) => itemDefect !== defect)
                                            : [...existing, defect],
                                        },
                                      };
                                    })
                                  }
                                />
                                <span>
                                  {defectTagLabel(defect, t)}
                                  {hardFailure && (
                                    <small>{t("Hard failure")}</small>
                                  )}
                                </span>
                              </label>
                            );
                          })}
                        </div>
                      </fieldset>
                    ))}
                  </div>
                  <label className="comparison-review__notes">
                    <span>{t("Case notes")}</span>
                    <textarea
                      rows={2}
                      maxLength={maxCaseNote}
                      value={caseReview.notes}
                      disabled={saving}
                      onChange={(event) =>
                        updateCase(item.id, (current) => ({
                          ...current,
                          notes: event.target.value,
                        }))
                      }
                    />
                  </label>
                </div>
              </details>
            );
          })}
        </div>
        <div
          className="comparison-review__overall"
          data-pairwise={pairwiseReview || undefined}
        >
          {pairwiseReview && (
            <div
              className="segmented"
              role="group"
              aria-label={t("Overall decision")}
            >
              {overallOptions.map(
                (decision) => (
                  <button
                    type="button"
                    className={`segmented__option ${
                      review.overall === decision ? "is-active" : ""
                    }`}
                    aria-pressed={review.overall === decision}
                    disabled={saving}
                    onClick={() =>
                      onChange({
                        ...review,
                        overall: review.overall === decision ? null : decision,
                      })
                    }
                    key={decision}
                  >
                    {decision === "candidate"
                      ? t("Candidate")
                      : decision === "hold"
                        ? t("Hold")
                        : t("Reject")}
                  </button>
                ),
              )}
            </div>
          )}
          <label>
            <span>{t("Overall notes")}</span>
            <textarea
              rows={3}
              maxLength={maxReviewNote}
              value={review.notes}
              disabled={saving}
              onChange={(event) => onChange({ ...review, notes: event.target.value })}
            />
          </label>
          {error && <p className="field__error" role="alert">{error}</p>}
          <button
            type="button"
            className="button button--primary button--small comparison-review__save"
            disabled={!dirty || saving}
            aria-busy={saving}
            onClick={onSave}
          >
            {saving ? (
              <LoaderCircle className="spin" size={15} aria-hidden="true" />
            ) : (
              <Save size={15} aria-hidden="true" />
            )}
            {t("Save review")}
          </button>
        </div>
      </div>
    </section>
  );
}

function FullscreenResult({
  selection,
  run,
  review,
  onSelect,
  onClose,
}: {
  selection: SelectedComparisonResult;
  run: ComparisonRun;
  review: ComparisonReview;
  onSelect: (selection: SelectedComparisonResult) => void;
  onClose: () => void;
}) {
  const { locale, t } = useI18n();
  const dialogRef = useRef<HTMLElement>(null);
  const layoutRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const [mode, setMode] = useState<ComparisonViewerMode>("group");
  const [promptOpen, setPromptOpen] = useState(false);
  const [workspaceSize, setWorkspaceSize] = useState(() => ({
    width: window.innerWidth,
    height: window.innerHeight,
  }));
  useScrollLock(true);
  useDialogFocus(true, onClose, dialogRef, closeRef);

  const { variant, item, caseIndex, variantIndex } = selection;
  const imageGroups = useMemo(
    () => run.cases.flatMap((groupItem, groupCaseIndex) => {
      const results = orderedVariants(groupItem, review.blind).flatMap(
        (candidate) => {
          const candidateIndex = groupItem.variants.findIndex(
            (variantItem) => variantItem.id === candidate.id,
          );
          return candidate.image
            ? [{
                variant: candidate,
                item: groupItem,
                caseIndex: groupCaseIndex,
                variantIndex: candidateIndex,
              }]
            : [];
        },
      );
      return results.length > 0
        ? [{ item: groupItem, caseIndex: groupCaseIndex, results }]
        : [];
    }),
    [review.blind, run],
  );
  const allResults = useMemo(
    () => imageGroups.flatMap((group) => group.results),
    [imageGroups],
  );
  const caseResults =
    imageGroups.find((group) => group.item.id === item.id)?.results ?? [];
  const singleIndex = allResults.findIndex(
    (result) =>
      result.item.id === item.id
      && result.variant.id === variant.id,
  );
  const groupIndex = imageGroups.findIndex(
    (group) => group.item.id === item.id,
  );
  const resultFromGroup = (targetIndex: number) => {
    const target = imageGroups[targetIndex];
    if (!target) return null;
    if (review.blind) {
      const role = reviewVariantRole(item, variant);
      if (role && target.item.review_pair) {
        const targetVariantId = role === "a"
          ? target.item.review_pair.a_variant_id
          : role === "b"
            ? target.item.review_pair.b_variant_id
            : target.item.review_pair.reference_variant_id;
        return target.results.find(
          (result) => result.variant.id === targetVariantId,
        )
          ?? target.results[0]
          ?? null;
      }
    }
    return target.results.find(
      (result) => result.variant.id === variant.id,
    )
      ?? target.results.find(
        (result) => result.variantIndex === variantIndex,
      )
      ?? target.results[0]
      ?? null;
  };
  const previousSelection = mode === "group"
    ? resultFromGroup(groupIndex - 1)
    : allResults[singleIndex - 1] ?? null;
  const nextSelection = mode === "group"
    ? resultFromGroup(groupIndex + 1)
    : allResults[singleIndex + 1] ?? null;
  const firstSelection = mode === "group"
    ? resultFromGroup(0)
    : allResults[0] ?? null;
  const lastSelection = mode === "group"
    ? resultFromGroup(imageGroups.length - 1)
    : allResults.at(-1) ?? null;
  const onPrevious = previousSelection
    ? () => onSelect(previousSelection)
    : null;
  const onNext = nextSelection
    ? () => onSelect(nextSelection)
    : null;
  const navigationPosition = mode === "group"
    ? groupIndex + 1
    : singleIndex + 1;
  const navigationTotal = mode === "group"
    ? imageGroups.length
    : allResults.length;
  const swipe = useSwipe({
    onSwipeLeft: onNext,
    onSwipeRight: onPrevious,
  });
  const visibleResults = mode === "group" ? caseResults : [selection];
  const layout = calculateComparisonViewerLayout(
    visibleResults.map((result) => ({
      id: result.variant.id,
      width: result.variant.image?.width ?? 1,
      height: result.variant.image?.height ?? 1,
    })),
    workspaceSize.width,
    workspaceSize.height,
  );
  const selectedPlacement = layout.images.find(
    (candidate) => candidate.id === variant.id,
  );
  const selectedLabel = reviewVariantLabel(
    item,
    variant,
    locale,
    review.blind,
  );
  const promptToggleLabel = promptOpen
    ? t("Hide {label} prompt", { label: selectedLabel })
    : t("Show {label} prompt", { label: selectedLabel });
  useEffect(() => {
    setPromptOpen(false);
  }, [item.id, mode, variant.id]);
  useLayoutEffect(() => {
    const node = layoutRef.current;
    if (!node) return;
    node.style.setProperty("--viewer-columns", String(layout.columns));
    node.style.setProperty("--viewer-rows", String(layout.rows));
    node.style.setProperty(
      "--viewer-stage-width",
      `${layout.stageWidth}px`,
    );
    node.style.setProperty(
      "--viewer-stage-height",
      `${layout.stageHeight}px`,
    );
    node.style.setProperty(
      "--viewer-info-size",
      `${layout.infoSize}px`,
    );
  }, [
    layout.columns,
    layout.rows,
    layout.infoSize,
    layout.stageHeight,
    layout.stageWidth,
  ]);
  useLayoutEffect(() => {
    const measure = () => {
      const bounds = layoutRef.current?.getBoundingClientRect();
      const width = bounds?.width || window.innerWidth;
      const height = bounds?.height || window.innerHeight;
      setWorkspaceSize((current) =>
        current.width === width && current.height === height
          ? current
          : { width, height }
      );
    };
    measure();
    const observer = typeof ResizeObserver === "undefined"
      ? null
      : new ResizeObserver(measure);
    if (layoutRef.current) observer?.observe(layoutRef.current);
    window.addEventListener("resize", measure);
    return () => {
      observer?.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, []);
  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (
        event.defaultPrevented
        || event.isComposing
        || event.altKey
        || event.ctrlKey
        || event.metaKey
        || isEditableTarget(event.target)
      ) {
        return;
      }
      if (
        (event.key === "ArrowLeft" || event.key === "PageUp")
        && onPrevious
      ) {
        event.preventDefault();
        onPrevious();
      } else if (
        (event.key === "ArrowRight" || event.key === "PageDown")
        && onNext
      ) {
        event.preventDefault();
        onNext();
      } else if (
        event.key === "Home"
        && navigationPosition > 1
        && firstSelection
      ) {
        event.preventDefault();
        onSelect(firstSelection);
      } else if (
        event.key === "End"
        && navigationPosition < navigationTotal
        && lastSelection
      ) {
        event.preventDefault();
        onSelect(lastSelection);
      }
    };
    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [
    firstSelection,
    lastSelection,
    navigationPosition,
    navigationTotal,
    onNext,
    onPrevious,
    onSelect,
  ]);

  if (!variant.image) return null;
  const stepButton = (
    direction: "previous" | "next",
    className: string,
  ) => {
    const previous = direction === "previous";
    const label = mode === "group"
      ? previous
        ? t("Previous group")
        : t("Next group")
      : previous
        ? t("Previous image")
        : t("Next image");
    const action = previous ? onPrevious : onNext;
    return (
      <button
        type="button"
        className={`icon-button ${className}`}
        aria-label={label}
        onClick={() => action?.()}
        disabled={!action}
      >
        {previous ? (
          <ChevronLeft size={22} aria-hidden="true" />
        ) : (
          <ChevronRight size={22} aria-hidden="true" />
        )}
      </button>
    );
  };
  return createPortal(
    <div className="comparison-image-viewer">
      <section
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="comparison-image-title"
        aria-describedby={promptOpen ? "comparison-image-prompt" : undefined}
        aria-keyshortcuts="ArrowLeft ArrowRight PageUp PageDown Home End Escape"
        data-view-mode={mode}
        data-layout={`${layout.columns}x${layout.rows}`}
      >
        <div
          ref={layoutRef}
          className="comparison-image-viewer__layout"
          data-view-mode={mode}
          data-info-position={layout.infoPosition}
          data-stage-fill-axis={layout.stageFillAxis}
          data-uniform-aspect-ratio={layout.uniformAspectRatio}
          {...swipe}
        >
          <div className="comparison-image-viewer__stage">
            {visibleResults.map((result) => {
              const selected = result.variant.id === variant.id;
              const placement = layout.images.find(
                (candidate) => candidate.id === result.variant.id,
              );
              return (
                <button
                  type="button"
                  className={`comparison-image-viewer__tile ${
                    selected ? "is-selected" : ""
                  }`}
                  aria-pressed={selected}
                  aria-label={t("Show {label} details", {
                    label: reviewVariantLabel(
                      result.item,
                      result.variant,
                      locale,
                      review.blind,
                    ),
                  })}
                  onClick={() => {
                    if (mode === "group") onSelect(result);
                  }}
                  key={result.variant.id}
                  style={{
                    gridColumn: placement?.column,
                    gridRow: placement?.row,
                  }}
                >
                  <span className="comparison-image-viewer__media">
                    <img
                      src={result.variant.image!.urls.image}
                      alt={reviewVariantLabel(
                        result.item,
                        result.variant,
                        locale,
                        review.blind,
                      )}
                      width={result.variant.image!.width}
                      height={result.variant.image!.height}
                      decoding="async"
                      draggable={false}
                    />
                  </span>
                </button>
              );
            })}
            {promptOpen && (
              <section
                className="comparison-image-viewer__prompt-overlay"
                id="comparison-image-prompt-overlay"
                role="region"
                aria-label={t("Prompt for {label}", { label: selectedLabel })}
                style={{
                  gridColumn: selectedPlacement?.column,
                  gridRow: selectedPlacement?.row,
                }}
              >
                <p
                  id="comparison-image-prompt"
                  className="comparison-image-viewer__prompt"
                  lang={item.prompt.language === "zh" ? "zh-CN" : "en"}
                >
                  {visibleComparisonPrompt(item, variant, review.blind)}
                </p>
              </section>
            )}
            <Tooltip label={promptToggleLabel} placement="left">
              <button
                type="button"
                className="comparison-image-viewer__prompt-toggle"
                aria-label={promptToggleLabel}
                aria-expanded={promptOpen}
                aria-pressed={promptOpen}
                aria-controls="comparison-image-prompt-overlay"
                onClick={() => setPromptOpen((current) => !current)}
                style={{
                  gridColumn: selectedPlacement?.column,
                  gridRow: selectedPlacement?.row,
                }}
              >
                <Info size={18} strokeWidth={2.2} aria-hidden="true" />
              </button>
            </Tooltip>
          </div>
          <aside className="comparison-image-viewer__info">
            <header className="comparison-image-viewer__controls">
              <div className="comparison-image-viewer__title">
                <span className="comparison-image-viewer__index">
                  {navigationPosition} / {navigationTotal}
                </span>
                <h2 id="comparison-image-title">
                  {reviewVariantLabel(item, variant, locale, review.blind)}
                </h2>
              </div>
              {caseResults.length > 1 && (
                <div
                  className="comparison-image-viewer__mode-switch"
                  role="group"
                  aria-label={t("Viewer mode")}
                >
                  <button
                    type="button"
                    className={`button button--small ${
                      mode === "single"
                        ? "button--primary"
                        : "button--secondary"
                    }`}
                    aria-pressed={mode === "single"}
                    onClick={() => setMode("single")}
                  >
                    {t("Single image")}
                  </button>
                  <button
                    type="button"
                    className={`button button--small ${
                      mode === "group"
                        ? "button--primary"
                        : "button--secondary"
                    }`}
                    aria-pressed={mode === "group"}
                    onClick={() => setMode("group")}
                  >
                    {t("Image group")}
                  </button>
                </div>
              )}
              <div className="comparison-image-viewer__controls-actions">
                <div className="comparison-image-viewer__paging">
                  {navigationTotal > 1 &&
                    stepButton(
                      "previous",
                      "comparison-image-viewer__control-step",
                    )}
                  {navigationTotal > 1 &&
                    stepButton(
                      "next",
                      "comparison-image-viewer__control-step",
                    )}
                </div>
                <button
                  ref={closeRef}
                  type="button"
                  className="icon-button comparison-image-viewer__close"
                  aria-label={t("Close image detail")}
                  onClick={onClose}
                >
                  <X size={18} aria-hidden="true" />
                </button>
              </div>
            </header>
            <div className="comparison-image-viewer__content">
              <div className="comparison-image-viewer__meta">
                <span>{String(caseIndex + 1).padStart(2, "0")}</span>
                <span>{promptLabel(item.prompt, locale)}</span>
                {item.trigger && !(review.blind && hasBlindOrder(item)) && (
                  <span>{item.trigger}</span>
                )}
                <span>
                  {review.blind && hasBlindOrder(item)
                    ? t("Blind comparison")
                    : variantRoleLabel(run, variant, variantIndex, t)}
                </span>
                <span>{item.sampler}/{item.scheduler}</span>
                <span>
                  {variant.image.width} × {variant.image.height}
                </span>
              </div>
              {localizedPurpose(item, locale) && (
                <p className="comparison-image-viewer__purpose">
                  <strong>{t("Purpose")}: </strong>
                  {localizedPurpose(item, locale)}
                </p>
              )}
              {(item.checks ?? item.prompt.checks).length > 0 && (
                <div className="comparison-image-viewer__checks">
                  <strong>{t("Checks")}</strong>
                  {(item.checks ?? item.prompt.checks).map((check) => (
                    <span key={check}>{check}</span>
                  ))}
                </div>
              )}
            </div>
          </aside>
        </div>
      </section>
    </div>,
    document.body,
  );
}

function CompareViewComponent({
  onNotify,
  focus,
  onFocusHandled,
}: CompareViewProps) {
  const { locale, t } = useI18n();
  const [options, setOptions] = useState<ComparisonOptions | null>(null);
  const [runs, setRuns] = useState<ComparisonRunSummary[]>([]);
  const [historyQuery, setHistoryQuery] = useState("");
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [initialSelectedRunId] = useState(readStoredComparisonId);
  const selectedRunIdRef = useRef<string | null>(initialSelectedRunId);
  const [run, setRun] = useState<ComparisonRun | null>(null);
  const [detailRefreshVersion, setDetailRefreshVersion] = useState(0);
  const [preview, setPreview] = useState<ComparisonPlan | null>(null);
  const [previewDraftKey, setPreviewDraftKey] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [previewing, setPreviewing] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [sidebarTab, setSidebarTab] = useState<"new" | "recent">("new");
  const [selectedResult, setSelectedResult] =
    useState<SelectedComparisonResult | null>(null);
  const [runMenuOpen, setRunMenuOpen] = useState(false);
  const [runAction, setRunAction] = useState<"rename" | "delete" | null>(
    null,
  );
  const [runName, setRunName] = useState("");
  const [runActionError, setRunActionError] = useState<string | null>(null);
  const [runBusy, setRunBusy] = useState(false);
  const [exporting, setExporting] = useState<ComparisonExportFormat | null>(null);
  const [review, setReview] = useState<ComparisonReview | null>(null);
  const [reviewOpen, setReviewOpen] = useState(false);
  const [reviewDirty, setReviewDirty] = useState(false);
  const [reviewSaving, setReviewSaving] = useState(false);
  const [reviewError, setReviewError] = useState<string | null>(null);
  const reviewRef = useRef<ComparisonReview | null>(null);
  const reviewDirtyRef = useRef(false);
  const reviewDraftsRef = useRef(new Map<string, ComparisonReview>());
  const sidebarToggleRef = useRef<HTMLButtonElement>(null);
  const restoreSidebarFocusRef = useRef(false);
  const runMenuRef = useRef<HTMLDivElement>(null);
  const runMenuButtonRef = useRef<HTMLButtonElement>(null);
  const runMenu = useDismissiblePopover({
    open: runMenuOpen,
    containerRef: runMenuRef,
    triggerRef: runMenuButtonRef,
    onOpen: () => setRunMenuOpen(true),
    onClose: () => setRunMenuOpen(false),
    initialFocusSelector: '[role="menuitem"]:not(:disabled)',
    keyboardNavigation: true,
  });
  const runNameRef = useRef<HTMLInputElement>(null);
  const deleteRunKeepRef = useRef<HTMLButtonElement>(null);

  const [kind, setKind] = useState<ComparisonPlannerMode>("suite");
  const [baseModel, setBaseModel] = useState("");
  const [targetModel, setTargetModel] = useState("");
  const [baseLoras, setBaseLoras] = useState<ComparisonLoraDraft[]>([]);
  const [targetLoras, setTargetLoras] = useState<ComparisonLoraDraft[]>([]);
  const [includeTargetConfiguration, setIncludeTargetConfiguration] =
    useState(true);
  const [additionalConfigurations, setAdditionalConfigurations] = useState<
    AdditionalConfigurationDraft[]
  >([]);
  const nextConfigurationKeyRef = useRef(1);
  const [templateId, setTemplateId] = useState(
    "template.visual-content@1",
  );
  const [sweepLoraId, setSweepLoraId] = useState("");
  const [sweepPromptMode, setSweepPromptMode] =
    useState<"builtin" | "custom">("builtin");
  const [sweepScenarioId, setSweepScenarioId] =
    useState("studio-headshot-en");
  const [sweepPrompt, setSweepPrompt] = useState("");
  const [sweepMode, setSweepMode] =
    useState<ComparisonSweepMode>("strength");
  const [sweepStart, setSweepStart] = useState(0);
  const [sweepEnd, setSweepEnd] = useState(1);
  const [sweepStep, setSweepStep] = useState(0.2);
  const [triggerStrength, setTriggerStrength] = useState(1);
  const [triggerWord, setTriggerWord] = useState("");
  const [sweepBatches, setSweepBatches] = useState(1);
  const [suiteSeedBatches, setSuiteSeedBatches] = useState<1 | 2 | 3 | 4>(1);
  const [strictAttribution, setStrictAttribution] = useState(false);
  const [protocol, setProtocol] = useState<ComparisonSuite>("quick");
  const [samplingProfile, setSamplingProfile] =
    useState<ComparisonSamplingProfile>("canonical");
  const [overrideSampling, setOverrideSampling] = useState(false);
  const [sampler, setSampler] = useState<Sampler>("euler");
  const [scheduler, setScheduler] = useState<Scheduler>("beta");
  const [size, setSize] = useState<1024 | 2048>(1024);
  const [steps, setSteps] = useState(8);
  const [sensitiveOptIn, setSensitiveOptIn] = useState(false);
  const maxSuiteSeedBatches = Math.min(
    4,
    Math.max(1, options?.limits.max_suite_seed_batches ?? 4),
  );
  const maxConfigurations = Math.min(
    8,
    Math.max(1, options?.limits.max_configurations ?? 2),
  );
  const suiteConfigurationCount =
    1
    + (includeTargetConfiguration ? 1 : 0)
    + additionalConfigurations.length;

  const closeSidebar = useCallback((restoreFocus = false) => {
    restoreSidebarFocusRef.current = restoreFocus;
    setSidebarOpen(false);
  }, []);
  const handleSidebarKeyDown = useCallback(
    (event: ReactKeyboardEvent<HTMLElement>) => {
      if (
        event.key !== "Escape"
        || event.defaultPrevented
        || isEditableTarget(event.target)
      ) {
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      closeSidebar(true);
    },
    [closeSidebar],
  );
  const handleSidebarTabKeyDown = useCallback(
    (event: ReactKeyboardEvent<HTMLButtonElement>) => {
      let next: "new" | "recent" | null = null;
      if (event.key === "Home") next = "new";
      if (event.key === "End") next = "recent";
      if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
        next = sidebarTab === "new" ? "recent" : "new";
      }
      if (event.key === "ArrowRight" || event.key === "ArrowDown") {
        next = sidebarTab === "new" ? "recent" : "new";
      }
      if (!next) return;
      event.preventDefault();
      setSidebarTab(next);
      window.requestAnimationFrame(() => {
        document.getElementById(`comparison-tab-${next}`)?.focus({
          preventScroll: true,
        });
      });
    },
    [sidebarTab],
  );

  const selectRun = useCallback((id: string | null) => {
    const currentId = selectedRunIdRef.current;
    if (currentId !== id) {
      if (
        currentId
        && reviewDirtyRef.current
        && reviewRef.current?.run_id === currentId
      ) {
        reviewDraftsRef.current.set(currentId, reviewRef.current);
      }
      const draft = id ? reviewDraftsRef.current.get(id) ?? null : null;
      setLoadError(null);
      setRunMenuOpen(false);
      setRunAction(null);
      reviewRef.current = draft;
      reviewDirtyRef.current = draft !== null;
      setReview(draft);
      setReviewDirty(draft !== null);
      setReviewError(null);
    }
    selectedRunIdRef.current = id;
    setSelectedRunId(id);
    persistComparisonId(id);
  }, []);

  useEffect(() => {
    if (
      sidebarOpen
      || selectedResult
      || !restoreSidebarFocusRef.current
    ) {
      return;
    }
    restoreSidebarFocusRef.current = false;
    sidebarToggleRef.current?.focus({ preventScroll: true });
  }, [selectedResult, sidebarOpen]);

  useEffect(() => {
    if (!focus) return;
    selectRun(focus.runId);
    setSelectedResult(null);
    closeSidebar(true);
    onFocusHandled?.(focus.token);
  }, [closeSidebar, focus, onFocusHandled, selectRun]);

  const loadIndex = useCallback(
    async (signal?: AbortSignal) => {
      const response = await api.comparisons(signal);
      setOptions(response.options);
      setRuns(response.runs);
      const current = selectedRunIdRef.current;
      selectRun(
        current && response.runs.some((item) => item.id === current)
          ? current
          : (response.runs[0]?.id ?? null),
      );
      setLoadError(null);
      return response;
    },
    [selectRun],
  );

  useEffect(() => {
    const controller = new AbortController();
    loadIndex(controller.signal)
      .catch((error) => {
        if (!controller.signal.aborted) {
          setLoadError(errorMessage(error, locale));
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [loadIndex, locale]);

  useEffect(() => {
    if (!options) return;
    const preferred = options.models.includes(baseModel)
      ? baseModel
      : options.default_model;
    const resolvedBase = options.models.includes(preferred)
      ? preferred
      : (options.models[0] ?? "");
    setBaseModel(resolvedBase);
    setTargetModel((current) =>
      options.models.includes(current)
        ? current
        : (
          options.models.find((model) => model !== resolvedBase)
          ?? resolvedBase
        ),
    );
    setAdditionalConfigurations((current) =>
      current.map((configuration) => ({
        ...configuration,
        model: options.models.includes(configuration.model)
          ? configuration.model
          : resolvedBase,
      }))
    );
    setTemplateId((current) =>
      options.templates.some((template) => template.id === current)
        ? current
        : (options.templates[0]?.id ?? "")
    );
    setSweepScenarioId((current) =>
      options.scenarios.some((scenario) => scenario.id === current)
        ? current
        : (options.scenarios[0]?.id ?? "")
    );
    setSweepLoraId((current) =>
      options.loras.some(
        (target) =>
          target.id === current && target.evaluation.status !== "invalid",
      )
        ? current
        : (
          options.loras.find(
            (target) => target.evaluation.status !== "invalid",
          )?.id ?? ""
        )
    );
  }, [baseModel, options]);

  useEffect(() => {
    setSuiteSeedBatches((current) =>
      Math.min(maxSuiteSeedBatches, Math.max(1, current)) as 1 | 2 | 3 | 4
    );
  }, [maxSuiteSeedBatches]);

  useEffect(() => {
    if (!selectedRunId) {
      setRun(null);
      return;
    }
    setRun((current) =>
      current?.id === selectedRunId ? current : null
    );
    let timer: number | undefined;
    let stopped = false;
    let controller = new AbortController();
    const refresh = async () => {
      try {
        const response = await api.comparison(
          selectedRunId,
          controller.signal,
        );
        if (stopped) return;
        const detailedRun = response.run;
        setRun((current) => {
          const heldReview = (
            reviewRef.current?.run_id === detailedRun.id
            && reviewRef.current.revision
              > (detailedRun.review?.revision ?? -1)
          )
            ? reviewRef.current
            : null;
          const heldSummary = (
            current?.id === detailedRun.id
            && (current.review_summary?.revision ?? -1)
              > (detailedRun.review_summary?.revision ?? -1)
          )
            ? current.review_summary
            : null;
          return heldReview || heldSummary
            ? {
                ...detailedRun,
                review: heldReview ?? detailedRun.review,
                review_summary: heldSummary ?? detailedRun.review_summary,
              }
            : detailedRun;
        });
        setLoadError(null);
        setRuns((current) => {
          let summary = runSummary(detailedRun);
          const retained = current.find((item) => item.id === summary.id);
          if (
            retained?.review_summary
            && retained.review_summary.revision
              > (summary.review_summary?.revision ?? -1)
          ) {
            summary = {
              ...summary,
              review_summary: retained.review_summary,
            };
          }
          return current.some((item) => item.id === summary.id)
            ? current.map((item) =>
                item.id === summary.id ? summary : item
              )
            : [summary, ...current];
        });
        if (
          detailedRun.progress.state === "queued"
          || detailedRun.progress.state === "running"
        ) {
          timer = window.setTimeout(() => {
            controller = new AbortController();
            void refresh();
          }, ACTIVE_POLL_MS);
        }
      } catch (error) {
        if (!controller.signal.aborted && !stopped) {
          setLoadError(errorMessage(error, locale));
          timer = window.setTimeout(() => {
            controller = new AbortController();
            void refresh();
          }, ACTIVE_POLL_MS);
        }
      }
    };
    void refresh();
    return () => {
      stopped = true;
      controller.abort();
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [detailRefreshVersion, locale, selectedRunId]);

  useEffect(() => {
    if (!run || reviewDirty) return;
    const next = run.review ?? emptyReview(run.id);
    reviewRef.current = next;
    reviewDirtyRef.current = false;
    setReview(next);
    setReviewError(null);
  }, [reviewDirty, run, run?.review?.revision]);

  const selectedBaseTargets = useMemo(
    () =>
      baseLoras.flatMap((selection) => {
        const target = options?.loras.find(
          (item) => item.id === selection.id,
        );
        return target ? [target] : [];
      }),
    [baseLoras, options],
  );
  const selectedTargetConfigurationTargets = useMemo(
    () =>
      targetLoras.flatMap((selection) => {
        const target = options?.loras.find(
          (item) => item.id === selection.id,
        );
        return target ? [target] : [];
      }),
    [options, targetLoras],
  );
  const additionalConfigurationTargets = useMemo(
    () =>
      additionalConfigurations.map((configuration) =>
        configuration.loras.flatMap((selection) => {
          const target = options?.loras.find(
            (item) => item.id === selection.id,
          );
          return target ? [target] : [];
        })
      ),
    [additionalConfigurations, options],
  );
  const selectedTargets = useMemo(
    () =>
      [
        ...(includeTargetConfiguration
          ? selectedTargetConfigurationTargets
          : []),
        ...additionalConfigurationTargets.flat(),
      ],
    [
      additionalConfigurationTargets,
      includeTargetConfiguration,
      selectedTargetConfigurationTargets,
    ],
  );
  const selectedTemplate = useMemo(
    () => options?.templates.find((item) => item.id === templateId) ?? null,
    [options, templateId],
  );
  const sweepTarget = useMemo(
    () => options?.loras.find((item) => item.id === sweepLoraId) ?? null,
    [options, sweepLoraId],
  );
  const sweepScenario = useMemo(
    () =>
      options?.scenarios.find((item) => item.id === sweepScenarioId) ?? null,
    [options, sweepScenarioId],
  );
  const sweepPromptOptions = useMemo(() => {
    const recommended = new Set(
      sweepTarget?.evaluation.profile?.recommended_scenario_ids ?? [],
    );
    const compatible = new Set(
      sweepTarget?.evaluation.profile?.scenario_ids ?? [],
    );
    return [...(options?.scenarios ?? [])].sort((left, right) => {
      const rank = (scenario: ComparisonPrompt) =>
        recommended.has(scenario.id) ? 0 : compatible.has(scenario.id) ? 1 : 2;
      return rank(left) - rank(right);
    }).map((scenario) => ({
      scenario,
      recommendation: recommended.has(scenario.id)
        ? "recommended"
        : compatible.has(scenario.id)
          ? "compatible"
          : "other",
    }));
  }, [options?.scenarios, sweepTarget]);
  const sweepRequiredConcepts = useMemo(
    () => requiredConcepts(
      sweepTarget,
      sweepPromptMode === "builtin" ? sweepScenario : null,
      locale,
    ),
    [locale, sweepPromptMode, sweepScenario, sweepTarget],
  );

  useEffect(() => {
    const valid = (current: ComparisonLoraDraft[]) =>
      current.filter(
        (selection, index) =>
          current.findIndex((item) => item.id === selection.id) === index
          && options?.loras.some((target) => target.id === selection.id),
      );
    setBaseLoras(valid);
    setTargetLoras(valid);
      setAdditionalConfigurations((current) =>
        current.map((configuration) => ({
          ...configuration,
          loras: valid(configuration.loras),
        }))
      );
  }, [options]);

  useEffect(() => {
      if (maxConfigurations === 1) {
        setIncludeTargetConfiguration(false);
        setAdditionalConfigurations([]);
        return;
      }
      const maximumAdditional = Math.max(
        0,
        maxConfigurations - 1 - (includeTargetConfiguration ? 1 : 0),
      );
      setAdditionalConfigurations((current) =>
        current.length > maximumAdditional
          ? current.slice(0, maximumAdditional)
          : current
      );
  }, [includeTargetConfiguration, maxConfigurations]);

  useEffect(() => {
      if (suiteConfigurationCount < 2 && strictAttribution) {
        setStrictAttribution(false);
      }
  }, [strictAttribution, suiteConfigurationCount]);

  const lastSweepTargetRef = useRef("");
  useEffect(() => {
    if (
      !sweepTarget
      || lastSweepTargetRef.current === sweepTarget.id
    ) {
      return;
    }
    lastSweepTargetRef.current = sweepTarget.id;
    const start = sweepTarget.recommended_min_strength;
    const end = sweepTarget.recommended_max_strength;
    const baseStep = sweepTarget.strength_step;
    const maxStrengths = options?.limits.max_sweep_strengths ?? 12;
    const baseCount = Math.floor((end - start) / baseStep + 1e-9) + 1;
    const stride = Math.max(1, Math.ceil(baseCount / maxStrengths));
    setSweepStart(start);
    setSweepEnd(end);
    setSweepStep(Number((baseStep * stride).toFixed(6)));
    setTriggerStrength(sweepTarget.default_strength);
    setTriggerWord(sweepTarget.trigger_words[0] ?? "");
  }, [options?.limits.max_sweep_strengths, sweepTarget]);

  useEffect(() => {
    if (
      sweepMode === "trigger-isolation"
      && !(sweepTarget?.trigger_words.length)
    ) {
      setSweepMode("strength");
    }
  }, [sweepMode, sweepTarget]);

  const lastPromptTargetRef = useRef("");
  useEffect(() => {
    if (!sweepTarget || lastPromptTargetRef.current === sweepTarget.id) return;
    lastPromptTargetRef.current = sweepTarget.id;
    if (sweepPromptMode !== "builtin") return;
    const profile = sweepTarget.evaluation.profile;
    const recommended = profile?.recommended_scenario_ids ?? [];
    const compatible = profile?.scenario_ids ?? [];
    const nextId = [...recommended, ...compatible].find((id) =>
      options?.scenarios.some((scenario) => scenario.id === id)
    );
    if (nextId) setSweepScenarioId(nextId);
  }, [options?.scenarios, sweepPromptMode, sweepTarget?.id]);

  const configurationSensitive = [
    ...selectedBaseTargets,
    ...(kind === "suite" ? selectedTargets : []),
    ...(kind === "sweep" && sweepTarget ? [sweepTarget] : []),
  ].some(
    (target) =>
      target.sensitive || target.evaluation.profile?.requires_sensitive,
  );
  const contentSensitive =
    kind === "suite"
      ? Boolean(selectedTemplate?.requires_sensitive)
      : sweepPromptMode === "builtin" && Boolean(sweepScenario?.sensitive);
  const sensitiveRequired = configurationSensitive || contentSensitive;
  const includeSensitive = sensitiveOptIn;
  const configurationSignature = (
    model: string,
    loras: ComparisonLoraDraft[],
  ) => JSON.stringify([model, loras]);
  const suiteConfigurations = useMemo(
    () => [
      {
        key: "baseline",
        model: baseModel,
        loras: baseLoras,
      },
      ...(includeTargetConfiguration
        ? [{
            key: "candidate",
            model: targetModel,
            loras: targetLoras,
          }]
        : []),
      ...additionalConfigurations,
    ],
    [
      additionalConfigurations,
      baseLoras,
      baseModel,
      includeTargetConfiguration,
      targetLoras,
      targetModel,
    ],
  );
  const configurationSignatures = suiteConfigurations.map(
    (configuration) =>
      configurationSignature(configuration.model, configuration.loras),
  );
  const configurationsDiffer =
    new Set(configurationSignatures).size === configurationSignatures.length;

  const draft = useMemo<ComparisonSubmission | null>(() => {
    if (
      !options
      || !baseModel
      || (sensitiveRequired && !sensitiveOptIn)
    ) {
      return null;
    }
    const renderSettings = {
      sampling_profile:
        kind === "suite" ? samplingProfile : ("canonical" as const),
      width: size,
      height: size,
      include_sensitive: includeSensitive,
      ...(overrideSampling ? { sampler, scheduler, steps } : {}),
    };
    if (kind === "suite") {
      if (
        !templateId
        || !configurationsDiffer
        || suiteConfigurations.some((configuration) => !configuration.model)
      ) {
        return null;
      }
      const suiteSettings = {
        ...renderSettings,
        kind,
        protocol,
        seed_batches: suiteSeedBatches,
        ...(strictAttribution ? { strict_attribution: true } : {}),
        template_id: templateId,
      };
      return suiteConfigurations.length === 2
        ? {
            ...suiteSettings,
            base_model: suiteConfigurations[0]!.model,
            base_loras: suiteConfigurations[0]!.loras,
            target_model: suiteConfigurations[1]!.model,
            target_loras: suiteConfigurations[1]!.loras,
          }
        : {
            ...suiteSettings,
            configurations: suiteConfigurations.map(
              (configuration) => ({
                model: configuration.model,
                loras: configuration.loras,
              }),
            ),
          };
    }
    if (
      !sweepTarget
      || baseLoras.some((selection) => selection.id === sweepTarget.id)
      || (sweepPromptMode === "builtin"
        ? !sweepScenario
        : !sweepPrompt.trim())
    ) {
      return null;
    }
    if (
      sweepMode === "trigger-isolation"
      && !sweepTarget.trigger_words.includes(triggerWord)
    ) {
      return null;
    }
    const sweepCommon = {
      ...renderSettings,
      kind,
      base_model: baseModel,
      base_loras: baseLoras,
      sweep_lora: sweepTarget.id,
      ...(sweepPromptMode === "builtin"
        ? { scenario_ids: [sweepScenario!.id] }
        : { prompt: sweepPrompt.trim() }),
      seed_batches: sweepBatches,
    };
    return sweepMode === "trigger-isolation"
      ? {
          ...sweepCommon,
          sweep_mode: "trigger-isolation",
          trigger_strength: triggerStrength,
          trigger_word: triggerWord,
        }
      : {
          ...sweepCommon,
          sweep_mode: "strength",
          strength_start: sweepStart,
          strength_end: sweepEnd,
          strength_step: sweepStep,
        };
  }, [
    baseLoras,
    baseModel,
    configurationsDiffer,
    includeSensitive,
    kind,
    options,
    overrideSampling,
    protocol,
    sampler,
    samplingProfile,
    scheduler,
    sensitiveOptIn,
    sensitiveRequired,
    size,
    steps,
    strictAttribution,
    suiteConfigurations,
    suiteSeedBatches,
    sweepBatches,
    sweepEnd,
    sweepPrompt,
    sweepPromptMode,
    sweepScenario,
    sweepMode,
    sweepStart,
    sweepStep,
    sweepTarget,
    triggerStrength,
    triggerWord,
    targetLoras,
    targetModel,
    templateId,
  ]);
  const draftKey = useMemo(
    () => draft ? JSON.stringify(draft) : null,
    [draft],
  );
  const filteredRuns = useMemo(() => {
    const terms = historyQuery
      .trim()
      .toLocaleLowerCase()
      .split(/\s+/)
      .filter(Boolean);
    if (!terms.length) return runs;
    return runs.filter((item) => {
      const searchText = comparisonSearchText(item);
      return terms.every((term) => searchText.includes(term));
    });
  }, [historyQuery, runs]);

  useEffect(() => {
    setPreview(null);
    setPreviewDraftKey(null);
    setPreviewError(null);
    setPreviewing(false);
    if (!draft || !draftKey) return;
    const requestKey = draftKey;
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      setPreviewing(true);
      api.previewComparison(draft, controller.signal)
        .then((response) => {
          if (!controller.signal.aborted) {
            setPreview(response.preview);
            setPreviewDraftKey(requestKey);
          }
        })
        .catch((error) => {
          if (!controller.signal.aborted) {
            setPreviewError(errorMessage(error, locale));
          }
        })
        .finally(() => {
          if (!controller.signal.aborted) setPreviewing(false);
        });
    }, PREVIEW_DELAY_MS);
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [draft, draftKey, locale]);

  const selectBaseModel = (value: string) => {
    setBaseModel(value);
  };

  const copyBaseLoras = () =>
    baseLoras.map((selection) => ({ ...selection }));

  const addSuiteConfiguration = () => {
    if (suiteConfigurationCount >= maxConfigurations) return;
    if (!includeTargetConfiguration) {
      setTargetModel(baseModel);
      setTargetLoras(copyBaseLoras());
      setIncludeTargetConfiguration(true);
      return;
    }
    setAdditionalConfigurations((current) => [
      ...current,
      {
        key: `configuration-${nextConfigurationKeyRef.current++}`,
        model: baseModel,
        loras: copyBaseLoras(),
      },
    ]);
  };

  const removeTargetConfiguration = () => {
    const [next, ...remaining] = additionalConfigurations;
    if (next) {
      setTargetModel(next.model);
      setTargetLoras(next.loras);
      setAdditionalConfigurations(remaining);
      return;
    }
    setIncludeTargetConfiguration(false);
  };

  const removeLastSuiteConfiguration = () => {
    if (additionalConfigurations.length > 0) {
      setAdditionalConfigurations((current) => current.slice(0, -1));
      return;
    }
    if (includeTargetConfiguration) {
      setIncludeTargetConfiguration(false);
    }
  };

  const updateAdditionalConfiguration = (
    index: number,
    update: (
      configuration: AdditionalConfigurationDraft,
    ) => AdditionalConfigurationDraft,
  ) => {
    setAdditionalConfigurations((current) =>
      current.map((configuration, configurationIndex) =>
        configurationIndex === index
          ? update(configuration)
          : configuration
      )
    );
  };

  const selectKind = (value: ComparisonPlannerMode) => {
    if (value === kind) return;
    setKind(value);
    setSensitiveOptIn(false);
    if (value === "sweep") {
      setSamplingProfile("canonical");
    }
  };

  const openResult = useCallback((
    variant: ComparisonVariant,
    item: ComparisonCase,
    caseIndex: number,
    variantIndex: number,
  ) => {
    setSelectedResult({ variant, item, caseIndex, variantIndex });
  }, []);
  const availableResults = useMemo(
    () =>
      run?.cases.flatMap((item, caseIndex) =>
        item.variants.flatMap((variant, variantIndex) =>
          variant.image
            ? [{ variant, item, caseIndex, variantIndex }]
            : [],
        ),
      ) ?? [],
    [run],
  );
  const selectedResultIndex = selectedResult
    ? availableResults.findIndex(
        ({ item, variant }) =>
          item.id === selectedResult.item.id
          && variant.id === selectedResult.variant.id,
      )
    : -1;
  const currentSelectedResult =
    selectedResultIndex >= 0
      ? availableResults[selectedResultIndex]
      : selectedResult;

  const useRunSettings = () => {
    if (!run || !options) return;
    const storedConfigurations =
      run.kind === "suite" ? runConfigurations(run) : [];
    if (
      !options.models.includes(run.base_model)
      || storedConfigurations.some(
        (configuration) => !options.models.includes(configuration.model),
      )
    ) {
      onNotify({
        tone: "error",
        title: t("One or more models are no longer installed."),
      });
      return;
    }
    const resolveLoras = (
      selections: ComparisonRun["target_loras"],
    ): ComparisonLoraDraft[] | null => {
      const resolved = selections.map((selection) => ({
        selection,
        target: options.loras.find(
          (target) =>
            target.id === selection.id
            && target.evaluation.status !== "invalid",
        ),
      }));
      if (resolved.some(({ target }) => !target)) return null;
      return resolved.map(({ selection, target }) => ({
        id: selection.id,
        strength: selection.strengths?.[0]
          ?? target!.default_strength,
      }));
    };
    const resolvedBaseLoras = resolveLoras(run.base_loras);
    if (!resolvedBaseLoras) {
      onNotify({
        tone: "error",
        title: t("One or more LoRAs are no longer installed."),
      });
      return;
    }
    if (run.kind === "sweep") {
      const sweep = run.sweep;
      const target = sweep
        ? options.loras.find(
          (item) =>
            item.id === sweep.lora_id
            && item.evaluation.status !== "invalid",
        )
        : null;
      if (!sweep || !target) {
        onNotify({
          tone: "error",
          title: t("One or more LoRAs are no longer installed."),
        });
        return;
      }
      setKind("sweep");
      setStrictAttribution(false);
      setBaseLoras(resolvedBaseLoras);
      lastSweepTargetRef.current = target.id;
      lastPromptTargetRef.current = target.id;
      setSweepLoraId(target.id);
      setSweepBatches(sweep.seed_batches);
      const restoredTrigger = sweep.trigger_word
        && target.trigger_words.includes(sweep.trigger_word)
        ? sweep.trigger_word
        : (target.trigger_words[0] ?? "");
      setSweepMode(
        sweep.mode === "trigger-isolation" && restoredTrigger
          ? "trigger-isolation"
          : "strength",
      );
      setSweepStart(sweep.strength_start ?? target.recommended_min_strength);
      setSweepEnd(sweep.strength_end ?? target.recommended_max_strength);
      setSweepStep(sweep.strength_step ?? target.strength_step);
      setTriggerStrength(sweep.trigger_strength ?? target.default_strength);
      setTriggerWord(restoredTrigger);
      if (sweep.prompt_source === "scenario" && sweep.scenario_id) {
        setSweepPromptMode("builtin");
        setSweepScenarioId(sweep.scenario_id);
      } else {
        setSweepPromptMode("custom");
        setSweepPrompt(sweep.prompt ?? "");
      }
    } else {
      if (!storedConfigurations.length) {
        onNotify({
          tone: "error",
          title: t("One or more models are no longer installed."),
        });
        return;
      }
      const restoredConfigurations = storedConfigurations.map(
        (configuration) => ({
          configuration,
          loras: resolveLoras(configuration.loras),
        }),
      );
      if (
        restoredConfigurations.some(({ loras }) => !loras)
        || !run.template_id
        || !options.templates.some(
          (template) => template.id === run.template_id,
        )
      ) {
        onNotify({
          tone: "error",
          title: t("This comparison template is no longer available."),
        });
        return;
      }
      setKind("suite");
      setTemplateId(run.template_id);
      setStrictAttribution(Boolean(run.strict_attribution));
      setSuiteSeedBatches(
        Math.min(
          maxSuiteSeedBatches,
          Math.max(1, run.seed_batches ?? 1),
        ) as 1 | 2 | 3 | 4,
      );
      const [restoredBase, restoredTarget, ...restoredAdditional] =
        restoredConfigurations;
      setBaseModel(restoredBase!.configuration.model);
      setBaseLoras(restoredBase!.loras!);
      setIncludeTargetConfiguration(Boolean(restoredTarget));
      if (restoredTarget) {
        setTargetModel(restoredTarget.configuration.model);
        setTargetLoras(restoredTarget.loras!);
      }
      setAdditionalConfigurations(
        restoredAdditional.map(({ configuration, loras }, index) => ({
          key: `restored-${nextConfigurationKeyRef.current++}-${index}`,
          model: configuration.model,
          loras: loras!,
        })),
      );
    }
    if (run.kind === "sweep") setBaseModel(run.base_model);
    setProtocol(run.protocol ?? run.suite);
    setSamplingProfile(run.sampling_profile);
    setSize(run.width === 2048 && run.height === 2048 ? 2048 : 1024);
    setSteps(run.steps);
    const firstCase = run.cases[0];
    if (run.sampling_profile === "canonical" && firstCase) {
      setSampler(firstCase.sampler);
      setScheduler(firstCase.scheduler);
      setOverrideSampling(true);
    } else {
      setOverrideSampling(false);
    }
    setSensitiveOptIn(run.include_sensitive);
    setRunMenuOpen(false);
    setSidebarTab("new");
    setSidebarOpen(true);
  };

  const openRenameRun = () => {
    if (!run) return;
    setRunName(run.name);
    setRunActionError(null);
    setRunMenuOpen(false);
    setRunAction("rename");
  };

  const renameRun = async () => {
    if (!run || !runName.trim()) return;
    setRunBusy(true);
    setRunActionError(null);
    try {
      const response = await api.renameComparison(run.id, runName.trim());
      setRun(response.run);
      setRuns((current) =>
        current.map((item) =>
          item.id === response.run.id ? runSummary(response.run) : item
        )
      );
      setRunAction(null);
      onNotify({
        tone: "success",
        title: t("Comparison renamed"),
      });
    } catch (error) {
      setRunActionError(errorMessage(error, locale));
    } finally {
      setRunBusy(false);
    }
  };

  const deleteRun = async () => {
    if (!run) return;
    setRunBusy(true);
    setRunActionError(null);
    try {
      await api.deleteComparison(run.id);
      const remaining = runs.filter((item) => item.id !== run.id);
      reviewDraftsRef.current.delete(run.id);
      reviewRef.current = null;
      reviewDirtyRef.current = false;
      setReview(null);
      setReviewDirty(false);
      setRuns(remaining);
      setRun(null);
      selectRun(remaining[0]?.id ?? null);
      setRunAction(null);
      onNotify({
        tone: "success",
        title: t("Comparison deleted"),
      });
    } catch (error) {
      setRunActionError(errorMessage(error, locale));
    } finally {
      setRunBusy(false);
    }
  };

  const refreshIndex = async () => {
    setRefreshing(true);
    try {
      await loadIndex();
    } catch (error) {
      setLoadError(errorMessage(error, locale));
    } finally {
      setRefreshing(false);
    }
  };

  const retryLoad = () => {
    if (selectedRunId) {
      setLoadError(null);
      setDetailRefreshVersion((version) => version + 1);
      return;
    }
    void refreshIndex();
  };

  const submit = async () => {
    if (
      !draft
      || !draftKey
      || previewDraftKey !== draftKey
      || !preview?.fingerprint
    ) {
      return;
    }
    setSubmitting(true);
    try {
      const response = await api.createComparison({
        ...draft,
        preview_fingerprint: preview.fingerprint,
      });
      setRun(response.run);
      selectRun(response.run.id);
      setRuns((current) => [
        runSummary(response.run),
        ...current.filter((item) => item.id !== response.run.id),
      ]);
      closeSidebar(true);
      onNotify({
        key: `comparison:${response.run.id}`,
        priority: -1,
        tone: "success",
        title: t("Comparison queued"),
      });
    } catch (error) {
      onNotify({
        tone: "error",
        title: t("Could not queue comparison"),
        description: errorMessage(error, locale),
      });
    } finally {
      setSubmitting(false);
    }
  };

  const changeReview = (next: ComparisonReview) => {
    reviewRef.current = next;
    reviewDirtyRef.current = true;
    setReview(next);
    setReviewDirty(true);
    setReviewError(null);
  };

  const saveReview = async () => {
    if (!displayedRun || !review || reviewSaving) return;
    const savedRunId = displayedRun.id;
    setReviewSaving(true);
    setReviewError(null);
    try {
      const response = await api.saveComparisonReview(savedRunId, {
        expected_revision: review.revision,
        blind: review.blind,
        cases: review.cases,
        overall: review.overall,
        notes: review.notes,
      });
      reviewDraftsRef.current.delete(savedRunId);
      if (selectedRunIdRef.current === savedRunId) {
        reviewRef.current = response.review;
        reviewDirtyRef.current = false;
        setReview(response.review);
        setReviewDirty(false);
      }
      setRun((current) =>
        current?.id === savedRunId
          ? {
              ...current,
              review: response.review,
              review_summary: response.review_summary,
            }
          : current
      );
      setRuns((current) =>
        current.map((item) =>
          item.id === savedRunId
            ? {
                ...item,
                review_summary: response.review_summary,
              }
            : item
        )
      );
      onNotify({ tone: "success", title: t("Review saved") });
    } catch (error) {
      if (selectedRunIdRef.current === savedRunId) {
        if (error instanceof ApiError && error.status === 409) {
          setReviewError(t("This review changed elsewhere. Reload the run before saving again."));
        } else {
          setReviewError(errorMessage(error, locale));
        }
      } else {
        onNotify({
          tone: "error",
          title: t("Could not save review"),
          description: errorMessage(error, locale),
        });
      }
    } finally {
      setReviewSaving(false);
    }
  };

  const downloadExport = async (format: ComparisonExportFormat) => {
    if (!displayedRun || exporting) return;
    setExporting(format);
    try {
      const blob = await api.exportComparison(displayedRun.id, format);
      const href = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = href;
      anchor.download = `${displayedRun.name.replace(/[^\p{L}\p{N}._-]+/gu, "-") || "comparison"}.${
        format === "json" ? "json" : "md"
      }`;
      document.body.append(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => URL.revokeObjectURL(href), 30_000);
    } catch (error) {
      onNotify({
        tone: "error",
        title: t("Could not download comparison"),
        description: errorMessage(error, locale),
      });
    } finally {
      setExporting(null);
    }
  };

  const supportedProtocols = kind === "suite"
    ? (
      selectedTemplate?.protocols
      ?? (["quick", "standard", "deep"] as ComparisonSuite[])
    )
    : (["quick"] as ComparisonSuite[]);
  useEffect(() => {
    if (
      kind === "suite"
      && supportedProtocols.length
      && !supportedProtocols.includes(protocol)
    ) {
      setProtocol(supportedProtocols[0]);
    }
  }, [kind, protocol, supportedProtocols]);
  const stackStrengthsValid = (
    selections: ComparisonLoraDraft[],
    targets: ComparisonLoraTarget[],
  ) =>
    targets.length === selections.length
    && targets.every((target, index) => {
      const candidate = selections[index]?.strength;
      return (
        Number.isFinite(candidate)
        && candidate !== 0
        && candidate >= target.min_strength
        && candidate <= target.max_strength
      );
    });
  const sweepStrengths = useMemo(() => {
    if (
      !Number.isFinite(sweepStart)
      || !Number.isFinite(sweepEnd)
      || !Number.isFinite(sweepStep)
      || sweepStep <= 0
      || sweepStart > sweepEnd
    ) {
      return [];
    }
    const values = [0];
    for (
      let value = sweepStart, count = 0;
      value <= sweepEnd + 1e-9 && count <= 100;
      value += sweepStep, count += 1
    ) {
      const rounded = Number(value.toFixed(6));
      if (rounded !== 0 && !values.includes(rounded)) values.push(rounded);
    }
    return values;
  }, [sweepEnd, sweepStart, sweepStep]);
  const sweepStrengthsValid = Boolean(
    sweepTarget
    && sweepStrengths.length > 1
    && sweepStrengths.length - 1 <= (options?.limits.max_sweep_strengths ?? 0)
    && sweepStrengths.slice(1).every(
      (strength) =>
        strength >= sweepTarget.min_strength
        && strength <= sweepTarget.max_strength,
    )
    && Number.isInteger(sweepBatches)
    && sweepBatches >= 1
    && sweepBatches <= (options?.limits.max_sweep_batches ?? 0),
  );
  const triggerIsolationValid = Boolean(
    sweepTarget
    && Number.isFinite(triggerStrength)
    && triggerStrength >= sweepTarget.min_strength
    && triggerStrength <= sweepTarget.max_strength
    && sweepTarget.trigger_words.length > 0
    && sweepTarget.trigger_words.includes(triggerWord)
    && Number.isInteger(sweepBatches)
    && sweepBatches >= 1
    && sweepBatches <= (options?.limits.max_sweep_batches ?? 0),
  );
  const estimatedRenderCount = kind === "suite"
    ? (
      selectedTemplate?.budgets[protocol] ?? 0
    ) * suiteConfigurationCount * suiteSeedBatches
    : (sweepMode === "trigger-isolation" ? 3 : sweepStrengths.length)
      * sweepBatches;
  const withinRenderBudget =
    estimatedRenderCount <= (options?.limits.max_renders ?? 0);
  const canSubmit = Boolean(
    draft
    && preview?.fingerprint
    && previewDraftKey === draftKey
    && !previewError
    && (!sensitiveRequired || includeSensitive)
    && selectedBaseTargets.every(
      (target) => target.evaluation.status !== "invalid",
    )
    && selectedTargets.every(
      (target) => target.evaluation.status !== "invalid",
    )
    && stackStrengthsValid(baseLoras, selectedBaseTargets)
    && (
      kind === "suite"
        ? (
          configurationsDiffer
          && suiteConfigurationCount <= maxConfigurations
          && suiteSeedBatches <= maxSuiteSeedBatches
          && (!strictAttribution || suiteConfigurationCount >= 2)
          && (
            !includeTargetConfiguration
            || stackStrengthsValid(
              targetLoras,
              selectedTargetConfigurationTargets,
            )
          )
          && additionalConfigurations.every(
            (configuration, index) =>
              stackStrengthsValid(
                configuration.loras,
                additionalConfigurationTargets[index] ?? [],
              ),
          )
        )
        : (
          sweepMode === "trigger-isolation"
            ? triggerIsolationValid
            : sweepStrengthsValid
        )
    )
    && withinRenderBudget
    && (
      !overrideSampling
      || (Number.isInteger(steps) && steps >= 1 && steps <= 100)
    ),
  );
  const displayedRun = run?.id === selectedRunId ? run : null;
  const runLoading = selectedRunId !== null
    && displayedRun === null
    && loadError === null;
  const displayedTarget = displayedRun
    ? displayedRun.kind === "suite"
      ? runConfigurations(displayedRun)
        .map((configuration) =>
          configurationLabel(
            configuration.model,
            configuration.loras,
            locale,
          )
        )
        .join(` ${t("versus")} `)
      : `${fileName(displayedRun.sweep?.lora_id ?? "")} · ${t("Strength sweep")}`
    : null;
  const resultsToolbar = (
    <header className="comparison__toolbar">
      <div className="comparison__toolbar-leading">
        <div className="comparison__current">
          <strong>
            {runLoading
              ? t("Loading comparisons…")
              : (displayedRun?.name ?? t("Compare"))}
          </strong>
          {displayedRun && (
            <div
              className="comparison__toolbar-summary"
              aria-label={t("Comparison summary")}
            >
              {displayedTarget && (
                <span className="comparison__toolbar-target">
                  {displayedTarget}
                </span>
              )}
              <span>
                {protocolLabel(displayedRun.protocol ?? displayedRun.suite, t)}
              </span>
              <span>
                {displayedRun.cases.length} {t("scenarios")}
              </span>
              <span>
                {displayedRun.width} × {displayedRun.height}
              </span>
              <span>{displayedRun.steps} {t("steps")}</span>
              <span data-state={displayedRun.progress.state}>
                {displayedRun.progress.completed}/{displayedRun.progress.total}
                {" · "}
                {stateLabel(displayedRun.progress.state, t)}
              </span>
              <ReviewSummaryLine
                summary={displayedRun.review_summary}
                review={review}
                totalCases={displayedRun.cases.length}
                compact
              />
            </div>
          )}
        </div>
      </div>
      <div className="comparison__toolbar-actions">
        {displayedRun && (
          <Tooltip label={t("Review")} placement="bottom">
            <button
              type="button"
              role="switch"
              className={`icon-button comparison-review-switch${
                reviewOpen ? " is-active" : ""
              }`}
              aria-label={t("Review")}
              aria-checked={reviewOpen}
              aria-controls="comparison-review-panel"
              disabled={reviewSaving}
              onClick={() => setReviewOpen((current) => !current)}
            >
              <Pencil size={17} aria-hidden="true" />
            </button>
          </Tooltip>
        )}
        {displayedRun && (
          <div
            className="comparison-run-menu"
            ref={runMenuRef}
            onBlur={runMenu.onBlur}
          >
            <Tooltip label={t("Manage comparison")} placement="bottom">
              <button
                type="button"
                className="icon-button"
                ref={runMenuButtonRef}
                aria-label={t("Manage comparison")}
                aria-expanded={runMenuOpen}
                aria-haspopup="menu"
                aria-controls="comparison-run-menu"
                onClick={() => setRunMenuOpen((current) => !current)}
                onKeyDown={runMenu.onTriggerKeyDown}
              >
                <Ellipsis size={17} aria-hidden="true" />
              </button>
            </Tooltip>
            {runMenuOpen && (
              <div
                className="comparison-run-menu__popover"
                id="comparison-run-menu"
                role="menu"
              >
                {(["json", "markdown"] as ComparisonExportFormat[]).map(
                  (format) => (
                    <button
                      type="button"
                      role="menuitem"
                      disabled={exporting !== null}
                      aria-busy={exporting === format}
                      onClick={() => {
                        setRunMenuOpen(false);
                        void downloadExport(format);
                      }}
                      key={format}
                    >
                      {exporting === format ? (
                        <LoaderCircle
                          className="spin"
                          size={15}
                          aria-hidden="true"
                        />
                      ) : (
                        <Download size={15} aria-hidden="true" />
                      )}
                      {format === "json"
                        ? t("Download JSON")
                        : t("Download Markdown")}
                    </button>
                  ),
                )}
                <button type="button" role="menuitem" onClick={openRenameRun}>
                  <Pencil size={15} aria-hidden="true" />
                  {t("Rename comparison")}
                </button>
                <button type="button" role="menuitem" onClick={useRunSettings}>
                  <RotateCcw size={15} aria-hidden="true" />
                  {t("Use settings for new comparison")}
                </button>
                <button
                  type="button"
                  role="menuitem"
                  className="is-danger"
                  disabled={
                    displayedRun.progress.state === "queued"
                    || displayedRun.progress.state === "running"
                  }
                  onClick={() => {
                    setRunActionError(null);
                    setRunMenuOpen(false);
                    setRunAction("delete");
                  }}
                >
                  <Trash2 size={15} aria-hidden="true" />
                  {displayedRun.progress.state === "queued"
                    || displayedRun.progress.state === "running"
                    ? t("Delete after completion")
                    : t("Delete comparison")}
                </button>
              </div>
            )}
          </div>
        )}
        <Tooltip
          label={
            sidebarOpen
              ? t("Close comparison sidebar")
              : t("Open comparison sidebar")
          }
          placement="left"
        >
          <button
            type="button"
            className="icon-button"
            ref={sidebarToggleRef}
            aria-label={
              sidebarOpen
                ? t("Close comparison sidebar")
                : t("Open comparison sidebar")
            }
            aria-expanded={sidebarOpen}
            aria-controls="comparison-sidebar"
            onClick={() => setSidebarOpen((current) => !current)}
          >
            {sidebarOpen ? (
              <PanelRightClose size={17} aria-hidden="true" />
            ) : (
              <PanelRightOpen size={17} aria-hidden="true" />
            )}
          </button>
        </Tooltip>
      </div>
    </header>
  );

  return (
    <div className="comparison">
      <h1 className="sr-only">{t("Compare")}</h1>
      <div
        className="comparison__workspace"
        data-sidebar-open={sidebarOpen || undefined}
      >
      {sidebarOpen && (
        <aside
          className="comparison-sidebar"
          id="comparison-sidebar"
          data-scroll-region="sidebar"
          aria-label={t("Comparison controls")}
          onKeyDown={handleSidebarKeyDown}
        >
          <header className="comparison-sidebar__head">
            <div
              className="comparison-sidebar__tabs"
              role="tablist"
              aria-label={t("Comparison controls")}
            >
              <button
                type="button"
                id="comparison-tab-new"
                role="tab"
                aria-selected={sidebarTab === "new"}
                aria-controls="comparison-panel-new"
                tabIndex={sidebarTab === "new" ? 0 : -1}
                className={sidebarTab === "new" ? "is-active" : ""}
                onClick={() => setSidebarTab("new")}
                onKeyDown={handleSidebarTabKeyDown}
              >
                {t("New comparison")}
              </button>
              <button
                type="button"
                id="comparison-tab-recent"
                role="tab"
                aria-selected={sidebarTab === "recent"}
                aria-controls="comparison-panel-recent"
                tabIndex={sidebarTab === "recent" ? 0 : -1}
                className={sidebarTab === "recent" ? "is-active" : ""}
                onClick={() => setSidebarTab("recent")}
                onKeyDown={handleSidebarTabKeyDown}
              >
                {t("Comparison history")}
                {runs.length ? <span>{runs.length}</span> : null}
              </button>
            </div>
            <button
              type="button"
              className="icon-button comparison-sidebar__close"
              aria-label={t("Close comparison sidebar")}
              aria-expanded="true"
              aria-controls="comparison-sidebar"
              onClick={() => closeSidebar(true)}
            >
              <PanelRightClose size={17} aria-hidden="true" />
            </button>
          </header>
          {sidebarTab === "new" ? (
        <section
          id="comparison-panel-new"
          className="comparison-planner"
          data-scroll-region="sidebar-panel"
          role="tabpanel"
          aria-labelledby="comparison-tab-new"
        >
          <div className="comparison-planner__body">
            <div
              className="comparison-workflow-picker"
              role="group"
              aria-label={t("Comparison workflow")}
            >
              <button
                type="button"
                className={kind === "suite" ? "is-active" : ""}
                aria-pressed={kind === "suite"}
                onClick={() => selectKind("suite")}
              >
                <LayoutTemplate size={17} aria-hidden="true" />
                <span>
                  <strong>{t("Template matrix")}</strong>
                  <small>{t("Compare one to N complete configurations")}</small>
                </span>
              </button>
              <button
                type="button"
                className={kind === "sweep" ? "is-active" : ""}
                aria-pressed={kind === "sweep"}
                onClick={() => selectKind("sweep")}
              >
                <SlidersHorizontal size={17} aria-hidden="true" />
                <span>
                  <strong>{t("Strength sweep")}</strong>
                  <small>{t("Find a LoRA's useful range")}</small>
                </span>
              </button>
            </div>

            {kind === "suite" ? (
              <>
                <section className="comparison-workflow-section">
                  <header>
                    <span>
                      <b>1</b>
                      <strong>{t("Choose a prompt template")}</strong>
                    </span>
                    <HelpTip
                      label={t(
                        "A template is a reusable set of built-in prompts. All configurations receive the same prompt and seed.",
                      )}
                    />
                  </header>
                  <div className="field">
                    <Select
                      id="comparison-template"
                      value={templateId}
                      onChange={setTemplateId}
                      compact
                      options={(options?.templates ?? []).map((template) => ({
                        value: template.id,
                        label: locale === "zh-CN"
                          ? template.native_label
                          : template.label,
                        hint: templateDescription(template.id, t),
                      }))}
                    />
                    {selectedTemplate && (
                      <p className="field__hint">
                        {templateDescription(selectedTemplate.id, t)}
                      </p>
                    )}
                  </div>
                  <div className="field">
                    <div className="field__label-row">
                      <label>{t("Evaluation depth")}</label>
                      <small>
                        {selectedTemplate?.budgets[protocol] ?? 0}
                        {" "}{t("prompts")}
                      </small>
                    </div>
                    <div className="segmented comparison-planner__suite">
                      {(["quick", "standard", "deep"] as ComparisonSuite[]).map(
                        (value) => (
                          <button
                            type="button"
                            className={`segmented__option ${protocol === value ? "is-active" : ""}`}
                            aria-pressed={protocol === value}
                            disabled={!supportedProtocols.includes(value)}
                            onClick={() => setProtocol(value)}
                            key={value}
                          >
                            {protocolLabel(value, t)}
                            <small>
                              {selectedTemplate?.budgets[value] ?? 0}
                            </small>
                          </button>
                        ),
                      )}
                    </div>
                    <label className="comparison-seed-batches" htmlFor="comparison-suite-seed-batches">
                      <span>
                        <strong>{t("Seed batches")}</strong>
                        <small>
                          {t(
                            "Repeat every planned configuration group with another matched seed.",
                          )}
                        </small>
                      </span>
                      <input
                        id="comparison-suite-seed-batches"
                        type="number"
                        min={1}
                        max={maxSuiteSeedBatches}
                        step={1}
                        value={suiteSeedBatches}
                        onChange={(event) =>
                          setSuiteSeedBatches(
                            Math.min(
                              maxSuiteSeedBatches,
                              Math.max(1, Number(event.target.value)),
                            ) as 1 | 2 | 3 | 4,
                          )
                        }
                      />
                    </label>
                  </div>
                </section>
                <section className="comparison-workflow-section">
                  <header>
                    <span>
                      <b>2</b>
                      <strong>{t("Build configurations")}</strong>
                    </span>
                    <span>{t("{count} / {max} renders", {
                      count: estimatedRenderCount,
                      max: options?.limits.max_renders ?? 64,
                    })}</span>
                  </header>
                  <div className="comparison-configuration-count">
                    <span>
                      <strong>{t("Configuration count")}</strong>
                      <small>
                        {t(
                          suiteConfigurationCount === 1
                            ? "Capability evaluation"
                            : "Configuration comparison",
                        )}
                      </small>
                    </span>
                    <div
                      className="comparison-configuration-count__stepper"
                      role="group"
                      aria-label={t("Configuration count")}
                    >
                      <Tooltip
                        label={t("Remove last configuration")}
                        placement="top"
                      >
                        <button
                          type="button"
                          className="icon-button"
                          aria-label={t("Remove last configuration")}
                          disabled={suiteConfigurationCount <= 1}
                          onClick={removeLastSuiteConfiguration}
                        >
                          <Minus size={15} aria-hidden="true" />
                        </button>
                      </Tooltip>
                      <output aria-live="polite">
                        {suiteConfigurationCount}
                      </output>
                      <Tooltip label={t("Add configuration")} placement="top">
                        <button
                          type="button"
                          className="icon-button"
                          aria-label={t("Add configuration")}
                          disabled={suiteConfigurationCount >= maxConfigurations}
                          onClick={addSuiteConfiguration}
                        >
                          <Plus size={15} aria-hidden="true" />
                        </button>
                      </Tooltip>
                    </div>
                  </div>
                  <ConfigurationEditor
                    id="comparison-baseline"
                    title={t(
                      suiteConfigurationCount === 1
                        ? "Capability configuration"
                        : "Baseline configuration",
                    )}
                    badge="A"
                    model={baseModel}
                    models={options?.models ?? []}
                    loras={baseLoras}
                    availableLoras={options?.loras ?? []}
                    maxLoras={options?.limits.max_lora_stack ?? 4}
                    onModelChange={selectBaseModel}
                    onLorasChange={setBaseLoras}
                  />
                  {includeTargetConfiguration && (
                    <>
                      <div className="comparison-config-divider">
                        <span>{t("versus")}</span>
                        <button
                          type="button"
                          className="button button--secondary button--small"
                          onClick={() => {
                            setTargetModel(baseModel);
                            setTargetLoras(copyBaseLoras());
                          }}
                        >
                          <Copy size={13} aria-hidden="true" />
                          {t("Copy baseline")}
                        </button>
                      </div>
                      <ConfigurationEditor
                        id="comparison-candidate"
                        title={t("Candidate configuration")}
                        badge="B"
                        model={targetModel}
                        models={options?.models ?? []}
                        loras={targetLoras}
                        availableLoras={options?.loras ?? []}
                        maxLoras={options?.limits.max_lora_stack ?? 4}
                        onModelChange={setTargetModel}
                        onLorasChange={setTargetLoras}
                        onRemove={removeTargetConfiguration}
                      />
                    </>
                  )}
                  {additionalConfigurations.map((configuration, index) => {
                    const badge = configurationBadge(index + 2);
                    return (
                      <div
                        className="comparison-additional-config"
                        key={configuration.key}
                      >
                        <div className="comparison-config-divider">
                          <span>{t("versus")}</span>
                          <button
                            type="button"
                            className="button button--secondary button--small"
                            onClick={() =>
                              updateAdditionalConfiguration(
                                index,
                                (current) => ({
                                  ...current,
                                  model: baseModel,
                                  loras: copyBaseLoras(),
                                }),
                              )
                            }
                          >
                            <Copy size={13} aria-hidden="true" />
                            {t("Copy baseline")}
                          </button>
                        </div>
                        <ConfigurationEditor
                          id={`comparison-configuration-${index + 3}`}
                          title={t("Configuration {label}", { label: badge })}
                          badge={badge}
                          model={configuration.model}
                          models={options?.models ?? []}
                          loras={configuration.loras}
                          availableLoras={options?.loras ?? []}
                          maxLoras={options?.limits.max_lora_stack ?? 4}
                          onModelChange={(model) =>
                            updateAdditionalConfiguration(
                              index,
                              (current) => ({ ...current, model }),
                            )
                          }
                          onLorasChange={(loras) =>
                            updateAdditionalConfiguration(
                              index,
                              (current) => ({ ...current, loras }),
                            )
                          }
                          onRemove={() =>
                            setAdditionalConfigurations((current) =>
                              current.filter(
                                (_, configurationIndex) =>
                                  configurationIndex !== index,
                              )
                            )
                          }
                        />
                      </div>
                    );
                  })}
                  {!configurationsDiffer && (
                    <p className="comparison-inline-notice">
                      <CircleAlert size={14} aria-hidden="true" />
                      {t("Every configuration must use a unique model and LoRA stack.")}
                    </p>
                  )}
                  {suiteConfigurationCount >= 2 && (
                    <>
                      <label className="comparison-strict-attribution">
                        <input
                          type="checkbox"
                          checked={strictAttribution}
                          onChange={(event) =>
                            setStrictAttribution(event.target.checked)
                          }
                        />
                        <span>
                          <strong>{t("Require one meaningful change")}</strong>
                          <small>
                            {t(
                              "Require every alternative to differ from configuration A in exactly one meaningful way.",
                            )}
                          </small>
                        </span>
                      </label>
                      {strictAttribution && (
                        <p className="comparison-attribution-warning" role="alert">
                          <CircleAlert size={14} aria-hidden="true" />
                          <span>
                            <strong>{t("Strict attribution is on")}</strong>
                            {t("Preview must find exactly one meaningful change.")}
                          </span>
                        </p>
                      )}
                    </>
                  )}
                </section>
              </>
            ) : (
              <>
                <section className="comparison-workflow-section">
                  <header>
                    <span>
                      <b>1</b>
                      <strong>{t("Build the fixed configuration")}</strong>
                    </span>
                  </header>
                  <ConfigurationEditor
                    id="comparison-sweep-base"
                    title={t("Base configuration")}
                    badge="A"
                    model={baseModel}
                    models={options?.models ?? []}
                    loras={baseLoras}
                    availableLoras={
                      (options?.loras ?? []).filter(
                        (target) => target.id !== sweepLoraId,
                      )
                    }
                    maxLoras={options?.limits.max_lora_stack ?? 4}
                    onModelChange={selectBaseModel}
                    onLorasChange={setBaseLoras}
                  />
                  <div className="field comparison-sweep-target">
                    <div className="field__label-row">
                      <label htmlFor="comparison-sweep-lora">
                        {t("Swept LoRA")}
                      </label>
                      <HelpTip
                        label={t(
                          "This LoRA is rendered once while off, then at every strength in the schedule.",
                        )}
                      />
                    </div>
                    <Select
                      id="comparison-sweep-lora"
                      value={sweepLoraId}
                      onChange={setSweepLoraId}
                      compact
                      options={(options?.loras ?? [])
                        .filter(
                          (target) =>
                            target.evaluation.status !== "invalid"
                            && !baseLoras.some(
                              (selection) => selection.id === target.id,
                            ),
                        )
                        .map((target) => ({
                          value: target.id,
                          label: targetLabel(target, locale),
                          hint: categoryLabel(target.category, t),
                        }))}
                    />
                    {sweepTarget && (
                      <p className="field__hint">
                        {t("Published range {min}–{max}; recommended {recommendedMin}–{recommendedMax}", {
                          min: formatStrength(sweepTarget.min_strength, locale),
                          max: formatStrength(sweepTarget.max_strength, locale),
                          recommendedMin: formatStrength(
                            sweepTarget.recommended_min_strength,
                            locale,
                          ),
                          recommendedMax: formatStrength(
                            sweepTarget.recommended_max_strength,
                            locale,
                          ),
                        })}
                      </p>
                    )}
                  </div>
                  <div
                    className="segmented"
                    role="group"
                    aria-label={t("Sweep mode")}
                  >
                    {(["strength", "trigger-isolation"] as ComparisonSweepMode[]).map(
                      (value) => (
                        <button
                          type="button"
                          className={`segmented__option ${
                            sweepMode === value ? "is-active" : ""
                          }`}
                          aria-pressed={sweepMode === value}
                          disabled={
                            value === "trigger-isolation"
                            && !(sweepTarget?.trigger_words.length)
                          }
                          onClick={() => setSweepMode(value)}
                          key={value}
                        >
                          {value === "strength"
                            ? t("Strength range")
                            : t("Trigger isolation")}
                        </button>
                      ),
                    )}
                  </div>
                  {sweepMode === "trigger-isolation" && (
                    <p className="field__hint">
                      {t("Compare LoRA off, LoRA on without its trigger, and LoRA on with its trigger.")}
                    </p>
                  )}
                  {sweepTarget && sweepTarget.trigger_words.length === 0 && (
                    <p className="field__hint">
                      {t("Trigger isolation needs a published trigger word.")}
                    </p>
                  )}
                </section>
                <section className="comparison-workflow-section">
                  <header>
                    <span>
                      <b>2</b>
                      <strong>{t("Choose one prompt")}</strong>
                    </span>
                  </header>
                  <div
                    className="segmented"
                    role="group"
                    aria-label={t("Prompt source")}
                  >
                    {(["builtin", "custom"] as const).map((value) => (
                      <button
                        type="button"
                        className={`segmented__option ${sweepPromptMode === value ? "is-active" : ""}`}
                        aria-pressed={sweepPromptMode === value}
                        onClick={() => {
                          setSweepPromptMode(value);
                          if (value === "builtin") {
                            const recommended = sweepPromptOptions.find(
                              (item) => item.recommendation === "recommended",
                            ) ?? sweepPromptOptions.find(
                              (item) => item.recommendation === "compatible",
                            );
                            if (recommended) {
                              setSweepScenarioId(recommended.scenario.id);
                            }
                          }
                        }}
                        key={value}
                      >
                        {value === "builtin"
                          ? t("Built-in prompt")
                          : t("Custom prompt")}
                      </button>
                    ))}
                  </div>
                  {sweepPromptMode === "builtin" ? (
                    <div className="field">
                      <Select
                        id="comparison-sweep-scenario"
                        value={sweepScenarioId}
                        onChange={setSweepScenarioId}
                        compact
                        options={sweepPromptOptions.map((item) => ({
                          value: item.scenario.id,
                          label: promptLabel(item.scenario, locale),
                          hint: `${
                            item.recommendation === "recommended"
                              ? t("Recommended")
                              : item.recommendation === "compatible"
                                ? t("Compatible")
                                : t("Other")
                          } · ${promptPeopleLabel(item.scenario.people, t)} · ${
                            item.scenario.sensitive
                              ? t("Adult")
                              : item.scenario.language.toUpperCase()
                          }`,
                        }))}
                      />
                      {sweepScenario && (
                        <p className="field__hint">
                          {locale === "zh-CN"
                            ? sweepScenario.purpose_zh
                            : sweepScenario.purpose}
                        </p>
                      )}
                      {sweepRequiredConcepts.length > 0 && (
                        <div className="comparison-required-concepts">
                          <strong>{t("Required prompt concepts")}</strong>
                          <span>{sweepRequiredConcepts.join(" · ")}</span>
                        </div>
                      )}
                    </div>
                  ) : (
                    <div className="field">
                      <label htmlFor="comparison-sweep-prompt">
                        {t("Custom prompt")}
                      </label>
                      <textarea
                        id="comparison-sweep-prompt"
                        rows={4}
                        maxLength={2_000}
                        value={sweepPrompt}
                        onChange={(event) => setSweepPrompt(event.target.value)}
                        placeholder={t("Describe the single scene to repeat at every strength.")}
                      />
                      {sweepRequiredConcepts.length > 0 && (
                        <div className="comparison-required-concepts">
                          <strong>{t("Added to the effective prompt")}</strong>
                          <span>{sweepRequiredConcepts.join(" · ")}</span>
                        </div>
                      )}
                    </div>
                  )}
                </section>
                <section className="comparison-workflow-section">
                  <header>
                    <span>
                      <b>3</b>
                      <strong>
                        {sweepMode === "strength"
                          ? t("Set the strength schedule")
                          : t("Set trigger isolation")}
                      </strong>
                    </span>
                    <span>{t("{count} / {max} renders", {
                      count: estimatedRenderCount,
                      max: options?.limits.max_renders ?? 64,
                    })}</span>
                  </header>
                  {sweepMode === "strength" ? (
                    <>
                      <div className="comparison-sweep-grid">
                        {[
                          ["start", t("Start"), sweepStart, setSweepStart],
                          ["end", t("End"), sweepEnd, setSweepEnd],
                          ["step", t("Step"), sweepStep, setSweepStep],
                          ["batches", t("Seed batches"), sweepBatches, setSweepBatches],
                        ].map(([id, label, value, setter]) => (
                          <label key={id as string}>
                            <span>{label as string}</span>
                            <input
                              type="number"
                              min={id === "batches" ? 1 : undefined}
                              max={
                                id === "batches"
                                  ? options?.limits.max_sweep_batches
                                  : undefined
                              }
                              step={id === "batches" ? 1 : "any"}
                              value={value as number}
                              onChange={(event) =>
                                (setter as (value: number) => void)(
                                  Number(event.target.value),
                                )
                              }
                            />
                          </label>
                        ))}
                      </div>
                      <div
                        className="comparison-sweep-schedule"
                        aria-label={t("Strength schedule")}
                      >
                        {sweepStrengths.map((strength) => (
                          <span key={strength}>
                            {strength === 0
                              ? t("Off · 0")
                              : formatStrength(strength, locale)}
                          </span>
                        ))}
                      </div>
                    </>
                  ) : (
                    <div className="comparison-trigger-grid">
                      <label>
                        <span>{t("Trigger strength")}</span>
                        <input
                          type="number"
                          min={sweepTarget?.min_strength}
                          max={sweepTarget?.max_strength}
                          step={sweepTarget?.strength_step ?? "any"}
                          value={triggerStrength}
                          onChange={(event) =>
                            setTriggerStrength(Number(event.target.value))
                          }
                        />
                      </label>
                      <label>
                        <span>{t("Trigger word")}</span>
                        <Select
                          id="comparison-trigger-word"
                          value={triggerWord}
                          onChange={setTriggerWord}
                          compact
                          disabled={!sweepTarget?.trigger_words.length}
                          options={(sweepTarget?.trigger_words ?? []).map((word) => ({
                            value: word,
                            label: word,
                          }))}
                        />
                      </label>
                      <label>
                        <span>{t("Seed batches")}</span>
                        <input
                          type="number"
                          min={1}
                          max={options?.limits.max_sweep_batches}
                          step={1}
                          value={sweepBatches}
                          onChange={(event) => setSweepBatches(Number(event.target.value))}
                        />
                      </label>
                    </div>
                  )}
                  <p className="field__hint">
                    {t(
                      sweepMode === "strength"
                        ? "Each seed batch repeats the full schedule with one matched seed."
                        : "Each seed batch repeats all three trigger-isolation variants with one matched seed.",
                    )}
                  </p>
                </section>
              </>
            )}

            {!withinRenderBudget && (
              <p className="comparison-inline-notice" role="alert">
                <CircleAlert size={14} aria-hidden="true" />
                {t("This plan exceeds the {max}-render budget.", {
                  max: options?.limits.max_renders ?? 0,
                })}
              </p>
            )}

            {sensitiveRequired && (
              <label className="comparison-consent">
                <input
                  type="checkbox"
                  checked={sensitiveOptIn}
                  onChange={(event) =>
                    setSensitiveOptIn(event.target.checked)
                  }
                />
                <span>
                  <strong>{t("Adult-content confirmation required")}</strong>
                  <small>
                    {t(
                      "I confirm that every depicted person is an adult and consent to queue this evaluation.",
                    )}
                  </small>
                </span>
              </label>
            )}

            {(previewing || preview || previewError) && (
              <div
                className="comparison-profile"
                data-status={
                  !stackStrengthsValid(baseLoras, selectedBaseTargets)
                  || (
                    kind === "suite"
                    && (
                      (
                        includeTargetConfiguration
                        && !stackStrengthsValid(
                          targetLoras,
                          selectedTargetConfigurationTargets,
                        )
                      )
                      || additionalConfigurations.some(
                        (configuration, index) =>
                          !stackStrengthsValid(
                            configuration.loras,
                            additionalConfigurationTargets[index] ?? [],
                          ),
                      )
                    )
                  )
                    ? "invalid"
                    : undefined
                }
              >
                {previewing ? (
                  <span>
                    <LoaderCircle className="spin" size={14} aria-hidden="true" />
                    {t("Building evaluation plan…")}
                  </span>
                ) : preview ? (
                  <>
                    <strong>
                      {locale === "zh-CN"
                        ? preview.profile?.native_label
                        : preview.profile?.label}
                    </strong>
                    <span>
                      {preview.cases.length} {t("scenarios")}
                      {" · "}
                      {preview.render_count} {t("renders")}
                      {" · "}
                      {((preview.pixel_count ?? 0) / 1_000_000).toFixed(1)} MP
                    </span>
                    <small>
                      {t("Coverage")}: {
                        Object.entries(preview.coverage?.axes ?? {})
                          .filter(([, values]) => values.length > 1)
                          .map(
                            ([axis, values]) =>
                              `${coverageAxisLabel(axis, locale)} ${values.length}`,
                          )
                          .join(" · ")
                      }
                    </small>
                    {(
                      preview.differences?.length
                        ? preview.differences
                        : preview.difference
                          ? [preview.difference]
                          : []
                    ).filter(
                      (difference) => difference.status === "multiple",
                    ).map((difference, index) => (
                      <p
                        className="comparison-attribution-warning"
                        role="alert"
                        key={index}
                      >
                        <CircleAlert size={14} aria-hidden="true" />
                        <span>
                          <strong>
                            {"configuration_label" in difference
                              ? `${difference.configuration_label}: `
                              : ""}
                            {t("Multiple variables changed")}
                          </strong>
                          {t("Results cannot be attributed to one change alone.")}{" "}
                          {difference.variables
                            .map((variable) =>
                              differenceVariableLabel(variable, t)
                            )
                            .join(" · ")}
                        </span>
                      </p>
                    ))}
                    {visibleComparisonWarnings(
                      preview.difference,
                      preview.warnings,
                    ).map((warning) => (
                      <p className="comparison-plan-warning" key={warning.code}>
                        <CircleAlert size={13} aria-hidden="true" />
                        <span>{comparisonWarningMessage(warning, t)}</span>
                      </p>
                    ))}
                    <details className="comparison-profile__details">
                      <summary>{t("Plan details")}</summary>
                      <dl>
                        <div>
                          <dt>{t("Profile")}</dt>
                          <dd>
                            {protocolLabel(
                              preview.protocol ?? preview.suite,
                              t,
                            )}
                          </dd>
                        </div>
                        {(
                          preview.configurations?.some(
                            (configuration) => configuration.loras.length > 0,
                          )
                          || preview.target_loras.length > 0
                        ) && (
                          <div>
                            <dt>{t("Strengths")}</dt>
                            <dd>
                              {(preview.configurations?.length
                                ? preview.configurations.flatMap(
                                    (configuration, configurationIndex) =>
                                      configuration.loras.map((target) => ({
                                        configurationIndex,
                                        target,
                                      })),
                                  )
                                : preview.target_loras.map((target) => ({
                                    configurationIndex: 1,
                                    target,
                                  }))
                              ).map(({ configurationIndex, target }) => (
                                <span
                                  key={`${configurationIndex}:${target.id}`}
                                >
                                  {configurationBadge(configurationIndex)}
                                  {" · "}
                                  {targetLabel(target, locale)}{" "}
                                  {(target.strengths ?? [])
                                    .map((strength) =>
                                      formatStrength(strength, locale)
                                    )
                                    .join(" / ")}
                                </span>
                              ))}
                            </dd>
                          </div>
                        )}
                        <div>
                          <dt>{t("Sampling")}</dt>
                          <dd>
                            {preview.sampling_profile === "canonical"
                              ? t("Canonical profile")
                              : t("Sampling robustness")}{" "}
                            · {preview.steps}{" "}
                            {t("steps")} · {preview.width} × {preview.height}
                          </dd>
                        </div>
                        <div>
                          <dt>{t("Fixed variables")}</dt>
                          <dd>
                            {t(
                              kind === "sweep"
                                ? "Prompt, seed, model, fixed LoRAs, size, steps, and sampling stay matched across strengths."
                                : "Prompt, seed, size, steps, and sampling stay matched within every configuration group.",
                            )}
                          </dd>
                        </div>
                      </dl>
                      <div className="comparison-profile__axes">
                        {Object.entries(preview.coverage?.axes ?? {}).map(
                          ([axis, values]) => (
                            <span key={axis}>
                              <b>{coverageAxisLabel(axis, locale)}</b>
                              {values.length} {locale === "zh-CN" ? "类" : "types"}
                            </span>
                          ),
                        )}
                      </div>
                      <div className="comparison-plan-cases">
                        <strong>{t("Planned cases")}</strong>
                        {preview.cases.map((item, index) => (
                          <details key={item.id}>
                            <summary>
                              <span>
                                {String(index + 1).padStart(2, "0")} ·{" "}
                                {promptLabel(item.prompt, locale)}
                              </span>
                              <small>
                                {t("seed {seed}", { seed: String(item.seed) })}
                                {item.seed_batch ? ` · ${t("Batch {count}", {
                                  count: item.seed_batch,
                                })}` : ""}
                              </small>
                            </summary>
                            <div>
                              <p>{localizedPurpose(item, locale)}</p>
                              {(item.checks ?? item.prompt.checks).length > 0 && (
                                <p>
                                  <b>{t("Checks")}:</b>{" "}
                                  {(item.checks ?? item.prompt.checks).join(" · ")}
                                </p>
                              )}
                              <p>
                                <b>{t("Sampling")}:</b>{" "}
                                {item.sampler}/{item.scheduler} · {preview.steps}{" "}
                                {t("steps")}
                              </p>
                              <p>
                                <b>{t("Variants")}:</b>{" "}
                                {item.variants.map((variant) => variant.label).join(" · ")}
                              </p>
                              {item.prompt.evaluation_concepts?.length ? (
                                <p>
                                  <b>{t("Required prompt concepts")}:</b>{" "}
                                  {item.prompt.evaluation_concepts.join(" · ")}
                                </p>
                              ) : null}
                              {item.variants.some((variant) => variant.effective_prompt) && (
                                <div className="comparison-plan-effective-prompts">
                                  <b>{t("Effective prompt additions")}</b>
                                  {item.variants.flatMap((variant) =>
                                    variant.effective_prompt
                                    && variant.effective_prompt !== item.prompt.prompt
                                      ? [(
                                          <span key={variant.id}>
                                            <strong>{variant.label}:</strong>{" "}
                                            {variant.effective_prompt}
                                          </span>
                                        )]
                                      : []
                                  )}
                                </div>
                              )}
                            </div>
                          </details>
                        ))}
                      </div>
                    </details>
                  </>
                ) : previewError ? (
                  <>
                    <strong>{t("Evaluation plan unavailable")}</strong>
                    <small>{previewError}</small>
                  </>
                ) : null}
              </div>
            )}

            <details className="comparison-advanced">
              <summary>
                <Settings2 size={15} aria-hidden="true" />
                {t("Evaluation settings")}
              </summary>
              <div className="comparison-advanced__body">
                {kind === "suite" && (
                  <div className="field">
                    <div className="field__label-row">
                      <label htmlFor="comparison-sampling">{t("Sampling coverage")}</label>
                      <HelpTip
                        label={t(
                          "Canonical uses the evaluation profile. Robustness rotates sampler and scheduler pairs.",
                        )}
                      />
                    </div>
                    <Select
                      id="comparison-sampling"
                      value={samplingProfile}
                      compact
                      onChange={(value) => {
                        const next = value as ComparisonSamplingProfile;
                        setSamplingProfile(next);
                        if (next === "robustness") {
                          setOverrideSampling(false);
                        }
                      }}
                      options={[
                        { value: "canonical", label: t("Canonical profile") },
                        { value: "robustness", label: t("Sampling robustness") },
                      ]}
                    />
                  </div>
                )}
                {samplingProfile === "canonical" && (
                  <div className="comparison-switch-with-help">
                    <label className="field__switch">
                      <input
                        type="checkbox"
                        checked={overrideSampling}
                        onChange={(event) => setOverrideSampling(event.target.checked)}
                      />
                      <span>{t("Override profile sampling")}</span>
                    </label>
                    <HelpTip
                      label={t(
                        "Use custom sampler, scheduler, and steps instead of the profile defaults.",
                      )}
                    />
                  </div>
                )}
                {samplingProfile === "canonical" && overrideSampling && (
                  <>
                    <div className="field">
                      <div className="field__label-row">
                        <label htmlFor="comparison-sampling-preset">
                          {t("Tested combination")}
                        </label>
                        <HelpTip
                          label={t(
                            "Choose a benchmarked Krea 2 combination, or set each value yourself.",
                          )}
                        />
                      </div>
                      <Select
                        id="comparison-sampling-preset"
                        value={
                          (options?.sampling_presets ?? []).find(
                            (preset) =>
                              preset.sampler === sampler
                              && preset.scheduler === scheduler
                              && preset.size === size,
                          )?.id ?? "custom"
                        }
                        compact
                        onChange={(value) => {
                          const preset = (options?.sampling_presets ?? []).find(
                            (candidate) => candidate.id === value,
                          );
                          if (!preset) return;
                          setSampler(preset.sampler);
                          setScheduler(preset.scheduler);
                          setSize(preset.size);
                        }}
                        options={[
                          { value: "custom", label: t("Set manually") },
                          ...(options?.sampling_presets ?? []).map((preset) => ({
                            value: preset.id,
                            label: locale === "zh-CN"
                              ? preset.native_label
                              : preset.label,
                          })),
                        ]}
                      />
                      {(() => {
                        const preset = (options?.sampling_presets ?? []).find(
                          (candidate) =>
                            candidate.sampler === sampler
                            && candidate.scheduler === scheduler
                            && candidate.size === size,
                        );
                        return preset ? (
                          <small className="field__hint">
                            {locale === "zh-CN"
                              ? preset.native_description
                              : preset.description}
                          </small>
                        ) : null;
                      })()}
                    </div>
                    <div className="comparison-advanced__pair">
                      <div className="field">
                        <div className="field__label-row">
                          <label htmlFor="comparison-sampler">{t("Sampler")}</label>
                          <HelpTip
                            label={t("Sampler controls the denoising algorithm.")}
                          />
                        </div>
                        <Select
                          id="comparison-sampler"
                          value={sampler}
                          compact
                          onChange={(value) => setSampler(value as Sampler)}
                          options={SAMPLERS
                            .map((value) => ({ value, label: value }))}
                        />
                      </div>
                      <div className="field">
                        <div className="field__label-row">
                          <label htmlFor="comparison-scheduler">{t("Scheduler")}</label>
                          <HelpTip
                            label={t("Scheduler controls how noise changes across steps.")}
                          />
                        </div>
                        <Select
                          id="comparison-scheduler"
                          value={scheduler}
                          compact
                          onChange={(value) => setScheduler(value as Scheduler)}
                          options={(["beta", "simple", "normal", "sgm_uniform"] as Scheduler[])
                            .map((value) => ({ value, label: value }))}
                        />
                      </div>
                    </div>
                    <div className="field">
                      <div className="field__label-row">
                        <label htmlFor="comparison-steps">{t("Steps")}</label>
                        <HelpTip
                          label={t("More steps can refine detail but take longer.")}
                        />
                      </div>
                      <input
                        id="comparison-steps"
                        type="number"
                        min={1}
                        max={100}
                        value={steps}
                        onChange={(event) => setSteps(Number(event.target.value))}
                      />
                    </div>
                  </>
                )}
                <div className="field">
                  <div className="field__label-row">
                    <label>{t("Image size")}</label>
                    <HelpTip
                      label={t("Every image in the comparison uses this size.")}
                    />
                  </div>
                  <div className="segmented">
                    {([1024, 2048] as const).map((value) => (
                      <button
                        type="button"
                        className={`segmented__option ${size === value ? "is-active" : ""}`}
                        aria-pressed={size === value}
                        onClick={() => setSize(value)}
                        key={value}
                      >
                        {value}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            </details>
          </div>

          <footer className="comparison-planner__footer">
            <p>
              {t(
                kind === "sweep"
                  ? "Only swept LoRA strength changes within each matched batch."
                  : "Same effective prompt and settings within every configuration group.",
              )}
            </p>
            <button
              type="button"
              className="button button--primary"
              disabled={!canSubmit || submitting}
              aria-busy={submitting}
              onClick={() => void submit()}
            >
              {submitting ? (
                <LoaderCircle className="spin" size={16} aria-hidden="true" />
              ) : (
                <Play size={16} aria-hidden="true" />
              )}
              {t("Queue comparison")}
            </button>
          </footer>
        </section>
          ) : (
        <section
          id="comparison-panel-recent"
          className="comparison-history"
          role="tabpanel"
          aria-labelledby="comparison-tab-recent"
        >
          <header>
            <h2 id="comparison-history-title">{t("Comparison history")}</h2>
            <Tooltip label={t("Refresh comparisons")} placement="left">
              <button
                type="button"
                className="icon-button"
                aria-label={t("Refresh comparisons")}
                disabled={refreshing}
                aria-busy={refreshing}
                onClick={() => void refreshIndex()}
              >
                <RefreshCw
                  className={refreshing ? "spin" : undefined}
                  size={15}
                  aria-hidden="true"
                />
              </button>
            </Tooltip>
          </header>
          <label className="comparison-history__search">
            <Search size={14} aria-hidden="true" />
            <span className="sr-only">{t("Search comparisons")}</span>
            <input
              type="search"
              value={historyQuery}
              onChange={(event) => setHistoryQuery(event.target.value)}
              placeholder={t("Search comparisons")}
            />
            {historyQuery ? (
              <Tooltip label={t("Clear comparison search")} placement="left">
                <button
                  type="button"
                  aria-label={t("Clear comparison search")}
                  onClick={() => setHistoryQuery("")}
                >
                  <X size={13} aria-hidden="true" />
                </button>
              </Tooltip>
            ) : null}
          </label>
          <p className="comparison-history__count" aria-live="polite">
            {t("{visible} of {total} comparisons", {
              visible: filteredRuns.length,
              total: runs.length,
            })}
          </p>
          <div
            className="comparison-history__list"
            data-scroll-region="comparison-list"
          >
            {runs.length ? (
              <>
                {filteredRuns.map((item) => (
                  <button
                    type="button"
                    className={item.id === selectedRunId ? "is-active" : ""}
                    aria-current={
                      item.id === selectedRunId ? "true" : undefined
                    }
                    onClick={() => {
                      selectRun(item.id);
                      closeSidebar(true);
                    }}
                    key={item.id}
                  >
                    <span>
                      <strong>{item.name}</strong>
                      <small>
                        {categoryLabel(item.category, t)} ·{" "}
                        {protocolLabel(item.protocol ?? item.suite, t)} ·{" "}
                        {formatRunDate(item.created_at, locale)}
                      </small>
                      <small>
                        {item.kind === "suite"
                          ? runConfigurations(item).length === 1
                            ? configurationLabel(
                                item.base_model,
                                item.base_loras,
                                locale,
                              )
                            : t("{count} configurations", {
                                count: runConfigurations(item).length,
                              })
                          : fileName(item.sweep?.lora_id ?? "")}{" "}
                        ·{" "}
                        {item.progress.completed}/{item.progress.total}
                      </small>
                      {item.review_summary && (
                        <ReviewSummaryLine
                          summary={item.review_summary}
                          totalCases={item.case_count}
                          compact
                        />
                      )}
                    </span>
                    <i data-state={item.progress.state}>
                      {stateLabel(item.progress.state, t)}
                    </i>
                  </button>
                ))}
                {!filteredRuns.length ? (
                  <div className="comparison-history__empty">
                    <Search size={18} aria-hidden="true" />
                    <span>{t("No comparisons match your search.")}</span>
                  </div>
                ) : null}
              </>
            ) : (
              <p className="comparison-history__empty">
                {t("No comparisons yet.")}
              </p>
            )}
          </div>
        </section>
          )}
        </aside>
      )}

      {displayedRun && runAction === "rename" && (
        <Modal
          title={t("Rename comparison")}
          onClose={() => setRunAction(null)}
          closeLabel={t("Cancel")}
          closeDisabled={runBusy}
          initialFocusRef={runNameRef}
          className="comparison-run-dialog"
        >
          <form
            className="comparison-run-dialog__body"
            onSubmit={(event) => {
              event.preventDefault();
              void renameRun();
            }}
          >
            <label htmlFor="comparison-run-name">{t("Comparison name")}</label>
            <input
              id="comparison-run-name"
              ref={runNameRef}
              value={runName}
              maxLength={80}
              onChange={(event) => setRunName(event.target.value)}
            />
            {runActionError && (
              <p className="field__error">{runActionError}</p>
            )}
            <footer>
              <button
                type="button"
                className="button button--secondary"
                disabled={runBusy}
                onClick={() => setRunAction(null)}
              >
                {t("Cancel")}
              </button>
              <button
                type="submit"
                className="button button--primary"
                disabled={runBusy || !runName.trim()}
                aria-busy={runBusy}
              >
                {runBusy ? (
                  <LoaderCircle className="spin" size={15} aria-hidden="true" />
                ) : (
                  <Pencil size={15} aria-hidden="true" />
                )}
                {t("Rename")}
              </button>
            </footer>
          </form>
        </Modal>
      )}

      {displayedRun && runAction === "delete" && (
        <Modal
          title={t("Delete comparison")}
          onClose={() => setRunAction(null)}
          closeLabel={t("Keep")}
          closeDisabled={runBusy}
          className="comparison-run-dialog"
          initialFocusRef={deleteRunKeepRef}
        >
          <div className="comparison-run-dialog__body">
            <p>
              {t("Delete this comparison and all of its WebP results?")}
            </p>
            <strong>{displayedRun.name}</strong>
            <small>{t("This cannot be undone.")}</small>
            {runActionError && (
              <p className="field__error">{runActionError}</p>
            )}
            <footer>
              <button
                type="button"
                className="button button--secondary"
                disabled={runBusy}
                onClick={() => setRunAction(null)}
                ref={deleteRunKeepRef}
              >
                {t("Keep")}
              </button>
              <button
                type="button"
                className="button button--danger"
                disabled={runBusy}
                aria-busy={runBusy}
                onClick={() => void deleteRun()}
              >
                {runBusy ? (
                  <LoaderCircle className="spin" size={15} aria-hidden="true" />
                ) : (
                  <Trash2 size={15} aria-hidden="true" />
                )}
                {t("Delete")}
              </button>
            </footer>
          </div>
        </Modal>
      )}

      <section
        className="comparison__results"
      >
        {resultsToolbar}
        <div
          className="comparison__results-body"
          data-scroll-region="results"
          data-review-open={reviewOpen || undefined}
        >
          {loading || runLoading ? (
            <div className="comparison-empty">
              <LoaderCircle className="spin" size={22} aria-hidden="true" />
              <p>{t("Loading comparisons…")}</p>
            </div>
          ) : loadError && !displayedRun ? (
            <div className="comparison-empty comparison-empty--error">
              <CircleAlert size={22} aria-hidden="true" />
              <h2>{t("Comparisons are unavailable")}</h2>
              <p>{loadError}</p>
              <button
                type="button"
                className="button button--secondary button--small"
                onClick={retryLoad}
              >
                {t("Try again")}
              </button>
            </div>
          ) : !displayedRun ? (
            <div className="comparison-empty">
              <span className="comparison-empty__icon" aria-hidden="true">
                <GitCompareArrows size={24} />
              </span>
              <h2>{t("Start with a comparison workflow")}</h2>
              <p>
                {t(
                  "Choose a template matrix or strength sweep in the sidebar to start.",
                )}
              </p>
              <button
                type="button"
                className="button button--primary"
                onClick={() => {
                  setSidebarTab("new");
                  setSidebarOpen(true);
                }}
              >
                <GitCompareArrows size={16} aria-hidden="true" />
                {t("New comparison")}
              </button>
            </div>
          ) : (
            <div className="comparison-result-content">
              {(displayedRun.difference?.status === "multiple"
                || (displayedRun.warnings?.length ?? 0) > 0) && (
                <div className="comparison-run-warnings">
                  {displayedRun.difference?.status === "multiple" && (
                    <p role="alert">
                      <CircleAlert size={14} aria-hidden="true" />
                      <span>
                        <strong>{t("Multiple variables changed")}</strong>{" "}
                        {t("Results cannot be attributed to one change alone.")}{" "}
                        {displayedRun.difference.variables
                          .map((variable) =>
                            differenceVariableLabel(variable, t)
                          )
                          .join(" · ")}
                      </span>
                    </p>
                  )}
                  {visibleComparisonWarnings(
                    displayedRun.difference,
                    displayedRun.warnings,
                  ).map((warning) => (
                    <p key={warning.code}>
                      <CircleAlert size={14} aria-hidden="true" />
                      <span>{comparisonWarningMessage(warning, t)}</span>
                    </p>
                  ))}
                </div>
              )}
              <ResultGrid
                run={displayedRun}
                review={review ?? emptyReview(displayedRun.id)}
                onOpen={openResult}
              />
              {reviewOpen && (
                <ReviewPanel
                  key={displayedRun.id}
                  run={displayedRun}
                  review={review ?? emptyReview(displayedRun.id)}
                  reviewOptions={options?.review}
                  dirty={reviewDirty}
                  saving={reviewSaving}
                  error={reviewError}
                  onChange={changeReview}
                  onSave={() => void saveReview()}
                />
              )}
            </div>
          )}
        </div>
      </section>
      </div>

      {currentSelectedResult?.variant.image && displayedRun && (
        <FullscreenResult
          selection={currentSelectedResult}
          run={displayedRun}
          review={review ?? emptyReview(displayedRun.id)}
          onSelect={setSelectedResult}
          onClose={() => setSelectedResult(null)}
        />
      )}
    </div>
  );
}

export const CompareView = memo(CompareViewComponent);
