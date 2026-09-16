import {
  ArrowDown,
  ArrowUp,
  ChevronLeft,
  ChevronRight,
  CircleAlert,
  Copy,
  Ellipsis,
  GitCompareArrows,
  Image as ImageIcon,
  Info,
  LayoutTemplate,
  LoaderCircle,
  PanelRightClose,
  PanelRightOpen,
  Pencil,
  Plus,
  Play,
  RefreshCw,
  RotateCcw,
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
import { api, errorMessage } from "../lib/api";
import { fileName } from "../lib/format";
import {
  GRID_THUMBNAIL_SIDES,
  thumbnailSrcSet,
  thumbnailUrl,
} from "../lib/images";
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
  ComparisonRun,
  ComparisonRunLoraTarget,
  ComparisonRunState,
  ComparisonRunSummary,
  ComparisonSamplingProfile,
  ComparisonSubmission,
  ComparisonSuite,
  ComparisonVariant,
  Sampler,
  Scheduler,
} from "../types/api";

const ACTIVE_POLL_MS = 2_500;
const PREVIEW_DELAY_MS = 80;
const SELECTED_COMPARISON_STORAGE_KEY = "krea2-studio:selected-comparison";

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

function variantDisplayLabel(
  variant: ComparisonVariant,
  locale: string,
): string {
  return locale === "zh-CN" && variant.label === "LoRA off"
    ? "不使用 LoRA"
    : variant.label;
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
                  <strong>{targetLabel(target, locale)}</strong>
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
    return variantIndex === 0
      ? t("Baseline configuration")
      : t("Candidate configuration");
  }
  return (variant.active_lora_count ?? 0) === 0
    ? t("Reference · LoRA off")
    : t("Swept LoRA strength");
}

function runSummary(run: ComparisonRun): ComparisonRunSummary {
  const { cases, schema: _schema, ...summary } = run;
  return {
    ...summary,
    case_count: cases.length,
    job_count: cases.reduce(
      (count, item) => count + item.variants.length,
      0,
    ),
  };
}

const ResultGrid = memo(function ResultGrid({
  run,
  onOpen,
}: {
  run: ComparisonRun;
  onOpen: (
    variant: ComparisonVariant,
    item: ComparisonCase,
    caseIndex: number,
    variantIndex: number,
  ) => void;
}) {
  const { locale, t } = useI18n();
  const [openDetails, setOpenDetails] = useState<string | null>(null);
  useEffect(() => setOpenDetails(null), [run.id]);

  return (
    <div className="comparison-grid-scroll">
      <div className="comparison-grid" data-columns="4">
        {run.cases.flatMap((item, caseIndex) =>
          item.variants.map((variant, variantIndex) => (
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
                        label: variantDisplayLabel(variant, locale),
                      })}
                    >
                      <img
                        src={thumbnailUrl(
                          variant.image,
                          GRID_THUMBNAIL_SIDES[1],
                        )}
                        srcSet={thumbnailSrcSet(variant.image)}
                        sizes="(max-width: 420px) 100vw, (max-width: 720px) 50vw, 25vw"
                        alt={variantDisplayLabel(variant, locale)}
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
                          label: variantDisplayLabel(variant, locale),
                        })}
                      >
                        <strong>
                          {String(caseIndex + 1).padStart(2, "0")}
                          {" · "}
                          {promptLabel(item.prompt, locale)}
                        </strong>
                        <div>
                          {item.trigger && <span>{item.trigger}</span>}
                          <span>
                            {variantRoleLabel(
                              run,
                              variant,
                              variantIndex,
                              t,
                            )}
                          </span>
                          <span>{item.sampler}/{item.scheduler}</span>
                        </div>
                        <p lang={item.prompt.language === "zh" ? "zh-CN" : "en"}>
                          {item.prompt.prompt}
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
                    label={variantDisplayLabel(variant, locale)}
                    placement="top"
                  >
                    <strong tabIndex={0}>
                      {variantDisplayLabel(variant, locale)}
                    </strong>
                  </Tooltip>
                  {variant.image ? (
                    <Tooltip
                      label={
                        openDetails === `${item.id}:${variant.id}`
                          ? t("Hide {label} details", {
                              label: variantDisplayLabel(variant, locale),
                            })
                          : t("Show {label} details", {
                              label: variantDisplayLabel(variant, locale),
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
                                label: variantDisplayLabel(variant, locale),
                              })
                            : t("Show {label} details", {
                                label: variantDisplayLabel(variant, locale),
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
          )),
        )}
      </div>
    </div>
  );
});

function FullscreenResult({
  selection,
  run,
  onSelect,
  onClose,
}: {
  selection: SelectedComparisonResult;
  run: ComparisonRun;
  onSelect: (selection: SelectedComparisonResult) => void;
  onClose: () => void;
}) {
  const { locale, t } = useI18n();
  const dialogRef = useRef<HTMLElement>(null);
  const layoutRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const [mode, setMode] = useState<ComparisonViewerMode>("group");
  const [viewerSize, setViewerSize] = useState(() => ({
    width: window.innerWidth,
    height: window.innerHeight,
  }));
  useScrollLock(true);
  useDialogFocus(true, onClose, dialogRef, closeRef);

  const { variant, item, caseIndex, variantIndex } = selection;
  const imageGroups = useMemo(
    () => run.cases.flatMap((groupItem, groupCaseIndex) => {
      const results = groupItem.variants.flatMap(
        (candidate, candidateIndex) =>
          candidate.image
            ? [{
                variant: candidate,
                item: groupItem,
                caseIndex: groupCaseIndex,
                variantIndex: candidateIndex,
              }]
            : [],
      );
      return results.length > 0
        ? [{ item: groupItem, caseIndex: groupCaseIndex, results }]
        : [];
    }),
    [run],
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
    viewerSize.width,
    viewerSize.height,
  );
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
  }, [
    layout.columns,
    layout.rows,
    layout.stageHeight,
    layout.stageWidth,
  ]);
  useLayoutEffect(() => {
    const measure = () => {
      const bounds = dialogRef.current?.getBoundingClientRect();
      const width = bounds?.width || window.innerWidth;
      const height = bounds?.height || window.innerHeight;
      setViewerSize((current) =>
        current.width === width && current.height === height
          ? current
          : { width, height }
      );
    };
    measure();
    const observer = typeof ResizeObserver === "undefined"
      ? null
      : new ResizeObserver(measure);
    if (dialogRef.current) observer?.observe(dialogRef.current);
    window.addEventListener("resize", measure);
    return () => {
      observer?.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, []);
  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "ArrowLeft" && onPrevious) {
        event.preventDefault();
        onPrevious();
      } else if (event.key === "ArrowRight" && onNext) {
        event.preventDefault();
        onNext();
      }
    };
    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [onNext, onPrevious]);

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
        className={className}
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
        aria-describedby="comparison-image-prompt"
        data-view-mode={mode}
        data-layout={`${layout.columns}x${layout.rows}`}
      >
        <div
          ref={layoutRef}
          className="comparison-image-viewer__layout"
          data-view-mode={mode}
          data-info-position={layout.infoPosition}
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
                    label: variantDisplayLabel(result.variant, locale),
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
                      alt={variantDisplayLabel(result.variant, locale)}
                      width={result.variant.image!.width}
                      height={result.variant.image!.height}
                      decoding="async"
                      draggable={false}
                    />
                  </span>
                </button>
              );
            })}
          </div>
          <aside className="comparison-image-viewer__info">
            <div className="comparison-image-viewer__content">
              {caseResults.length > 1 && (
                <button
                  type="button"
                  className="comparison-image-viewer__mode-switch"
                  role="switch"
                  aria-checked={mode === "group"}
                  aria-label={t("Viewer mode")}
                  onClick={() =>
                    setMode(mode === "single" ? "group" : "single")
                  }
                >
                  <span>{t("Single image")}</span>
                  <span>{t("Image group")}</span>
                </button>
              )}
              <header>
                <span className="comparison-image-viewer__index">
                  {navigationPosition} / {navigationTotal}
                </span>
                <h2 id="comparison-image-title">
                  {variantDisplayLabel(variant, locale)}
                </h2>
              </header>
              <div className="comparison-image-viewer__meta">
                <span>{String(caseIndex + 1).padStart(2, "0")}</span>
                <span>{promptLabel(item.prompt, locale)}</span>
                {item.trigger && <span>{item.trigger}</span>}
                <span>{variantRoleLabel(run, variant, variantIndex, t)}</span>
                <span>{item.sampler}/{item.scheduler}</span>
                <span>
                  {variant.image.width} × {variant.image.height}
                </span>
              </div>
              <p
                id="comparison-image-prompt"
                className="comparison-image-viewer__prompt"
                lang={item.prompt.language === "zh" ? "zh-CN" : "en"}
              >
                {item.prompt.prompt}
              </p>
              <footer>
                <div className="comparison-image-viewer__paging">
                  {navigationTotal > 1 &&
                    stepButton(
                      "previous",
                      "comparison-image-viewer__info-step",
                    )}
                  {navigationTotal > 1 &&
                    stepButton(
                      "next",
                      "comparison-image-viewer__info-step",
                    )}
                </div>
                <button
                  ref={closeRef}
                  type="button"
                  className="button button--secondary comparison-image-viewer__close"
                  aria-label={t("Close image detail")}
                  onClick={onClose}
                >
                  <X size={16} aria-hidden="true" />
                  <span>{t("Close")}</span>
                </button>
              </footer>
            </div>
          </aside>
        </div>
      </section>
    </div>,
    document.body,
  );
}

export function CompareView({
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
  const sidebarToggleRef = useRef<HTMLButtonElement>(null);
  const restoreSidebarFocusRef = useRef(false);
  const runMenuRef = useRef<HTMLDivElement>(null);
  const runMenuButtonRef = useRef<HTMLButtonElement>(null);
  const runMenu = useDismissiblePopover({
    open: runMenuOpen,
    containerRef: runMenuRef,
    triggerRef: runMenuButtonRef,
    onClose: () => setRunMenuOpen(false),
    initialFocusSelector: '[role="menuitem"]:not(:disabled)',
    keyboardNavigation: true,
  });
  const runNameRef = useRef<HTMLInputElement>(null);

  const [kind, setKind] = useState<ComparisonPlannerMode>("suite");
  const [baseModel, setBaseModel] = useState("");
  const [targetModel, setTargetModel] = useState("");
  const [baseLoras, setBaseLoras] = useState<ComparisonLoraDraft[]>([]);
  const [targetLoras, setTargetLoras] = useState<ComparisonLoraDraft[]>([]);
  const [templateId, setTemplateId] = useState(
    "template.visual-content@1",
  );
  const [sweepLoraId, setSweepLoraId] = useState("");
  const [sweepPromptMode, setSweepPromptMode] =
    useState<"builtin" | "custom">("builtin");
  const [sweepScenarioId, setSweepScenarioId] =
    useState("studio-headshot-en");
  const [sweepPrompt, setSweepPrompt] = useState("");
  const [sweepStart, setSweepStart] = useState(0);
  const [sweepEnd, setSweepEnd] = useState(1);
  const [sweepStep, setSweepStep] = useState(0.2);
  const [sweepBatches, setSweepBatches] = useState(1);
  const [protocol, setProtocol] = useState<ComparisonSuite>("quick");
  const [samplingProfile, setSamplingProfile] =
    useState<ComparisonSamplingProfile>("canonical");
  const [overrideSampling, setOverrideSampling] = useState(false);
  const [sampler, setSampler] = useState<Sampler>("euler");
  const [scheduler, setScheduler] = useState<Scheduler>("beta");
  const [size, setSize] = useState<1024 | 2048>(1024);
  const [steps, setSteps] = useState(8);
  const [sensitiveOptIn, setSensitiveOptIn] = useState(false);

  const closeSidebar = useCallback((restoreFocus = false) => {
    restoreSidebarFocusRef.current = restoreFocus;
    setSidebarOpen(false);
  }, []);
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
    if (selectedRunIdRef.current !== id) {
      setLoadError(null);
      setRunMenuOpen(false);
      setRunAction(null);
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
        setRun(response.run);
        setLoadError(null);
        setRuns((current) => {
          const summary = runSummary(response.run);
          return current.some((item) => item.id === summary.id)
            ? current.map((item) =>
                item.id === summary.id ? summary : item
              )
            : [summary, ...current];
        });
        if (
          response.run.progress.state === "queued"
          || response.run.progress.state === "running"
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
  const selectedTargets = useMemo(
    () =>
      targetLoras.flatMap((selection) => {
        const target = options?.loras.find(
          (item) => item.id === selection.id,
        );
        return target ? [target] : [];
      }),
    [options, targetLoras],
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

  useEffect(() => {
    const valid = (current: ComparisonLoraDraft[]) =>
      current.filter(
        (selection, index) =>
          current.findIndex((item) => item.id === selection.id) === index
          && options?.loras.some((target) => target.id === selection.id),
      );
    setBaseLoras(valid);
    setTargetLoras(valid);
  }, [options]);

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
  }, [options?.limits.max_sweep_strengths, sweepTarget]);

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
  const configurationsDiffer =
    configurationSignature(baseModel, baseLoras)
    !== configurationSignature(targetModel, targetLoras);

  const draft = useMemo<ComparisonSubmission | null>(() => {
    if (
      !options
      || !baseModel
      || (sensitiveRequired && !sensitiveOptIn)
    ) {
      return null;
    }
    const common = {
      base_model: baseModel,
      base_loras: baseLoras,
      sampling_profile:
        kind === "suite" ? samplingProfile : ("canonical" as const),
      width: size,
      height: size,
      include_sensitive: includeSensitive,
      ...(overrideSampling ? { sampler, scheduler, steps } : {}),
    };
    if (kind === "suite") {
      if (!targetModel || !templateId || !configurationsDiffer) {
        return null;
      }
      return {
        ...common,
        kind,
        protocol,
        target_model: targetModel,
        target_loras: targetLoras,
        template_id: templateId,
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
    return {
      ...common,
      kind,
      sweep_lora: sweepTarget.id,
      ...(sweepPromptMode === "builtin"
        ? { scenario_ids: [sweepScenario!.id] }
        : { prompt: sweepPrompt.trim() }),
      strength_start: sweepStart,
      strength_end: sweepEnd,
      strength_step: sweepStep,
      seed_batches: sweepBatches,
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
    sweepBatches,
    sweepEnd,
    sweepPrompt,
    sweepPromptMode,
    sweepScenario,
    sweepStart,
    sweepStep,
    sweepTarget,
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
    if (
      !options.models.includes(run.base_model)
      || (
        run.target_model !== null
        && !options.models.includes(run.target_model)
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
      setBaseLoras(resolvedBaseLoras);
      lastSweepTargetRef.current = target.id;
      setSweepLoraId(target.id);
      setSweepBatches(sweep.seed_batches);
      setSweepStart(sweep.strength_start);
      setSweepEnd(sweep.strength_end);
      setSweepStep(sweep.strength_step);
      if (sweep.prompt_source === "scenario" && sweep.scenario_id) {
        setSweepPromptMode("builtin");
        setSweepScenarioId(sweep.scenario_id);
      } else {
        setSweepPromptMode("custom");
        setSweepPrompt(sweep.prompt ?? "");
      }
    } else {
      if (!run.target_model) {
        onNotify({
          tone: "error",
          title: t("The target model is no longer installed."),
        });
        return;
      }
      const resolvedTargetLoras = resolveLoras(run.target_loras);
      if (
        !resolvedTargetLoras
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
      setBaseLoras(resolvedBaseLoras);
      setTargetModel(run.target_model);
      setTargetLoras(resolvedTargetLoras);
    }
    setBaseModel(run.base_model);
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
  const estimatedRenderCount = kind === "suite"
    ? (
      selectedTemplate?.budgets[protocol] ?? 0
    ) * 2
    : sweepStrengths.length * sweepBatches;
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
          && stackStrengthsValid(targetLoras, selectedTargets)
        )
        : sweepStrengthsValid
    )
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
      ? `${configurationLabel(
        displayedRun.base_model,
        displayedRun.base_loras,
        locale,
      )} ${t("versus")} ${configurationLabel(
        displayedRun.target_model ?? displayedRun.base_model,
        displayedRun.target_loras,
        locale,
      )}`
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
            </div>
          )}
        </div>
      </div>
      <div className="comparison__toolbar-actions">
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
              onClick={() => closeSidebar()}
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
                  <small>{t("Compare two complete configurations")}</small>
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
                        "A template is a reusable set of built-in prompts. Both configurations receive the same prompt and seed.",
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
                  <ConfigurationEditor
                    id="comparison-baseline"
                    title={t("Baseline configuration")}
                    badge="A"
                    model={baseModel}
                    models={options?.models ?? []}
                    loras={baseLoras}
                    availableLoras={options?.loras ?? []}
                    maxLoras={options?.limits.max_lora_stack ?? 4}
                    onModelChange={selectBaseModel}
                    onLorasChange={setBaseLoras}
                  />
                  <div className="comparison-config-divider">
                    <span>{t("versus")}</span>
                    <button
                      type="button"
                      className="button button--ghost button--compact"
                      onClick={() => {
                        setTargetModel(baseModel);
                        setTargetLoras(baseLoras.map((item) => ({ ...item })));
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
                  />
                  {!configurationsDiffer && (
                    <p className="comparison-inline-notice">
                      <CircleAlert size={14} aria-hidden="true" />
                      {t("Change model, LoRA order, or strength in configuration B.")}
                    </p>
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
                        onClick={() => setSweepPromptMode(value)}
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
                        options={(options?.scenarios ?? []).map((scenario) => ({
                          value: scenario.id,
                          label: promptLabel(scenario, locale),
                          hint: scenario.sensitive
                            ? t("Adult")
                            : scenario.language.toUpperCase(),
                        }))}
                      />
                      {sweepScenario && (
                        <p className="field__hint">
                          {locale === "zh-CN"
                            ? sweepScenario.purpose_zh
                            : sweepScenario.purpose}
                        </p>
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
                    </div>
                  )}
                </section>
                <section className="comparison-workflow-section">
                  <header>
                    <span>
                      <b>3</b>
                      <strong>{t("Set the strength schedule")}</strong>
                    </span>
                    <span>{t("{count} / {max} renders", {
                      count: estimatedRenderCount,
                      max: options?.limits.max_renders ?? 64,
                    })}</span>
                  </header>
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
                  <p className="field__hint">
                    {t("Each seed batch repeats the full schedule with one matched seed.")}
                  </p>
                </section>
              </>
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
                    && !stackStrengthsValid(targetLoras, selectedTargets)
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
                        {preview.target_loras.length > 0 && (
                          <div>
                            <dt>{t("Strengths")}</dt>
                            <dd>
                              {preview.target_loras.map((target) => (
                                <span key={target.id}>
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
                                : "Prompt, seed, size, steps, and sampling stay matched within every comparison pair.",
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
                          options={(["euler", "er_sde", "euler_ancestral", "heunpp2"] as Sampler[])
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
                  : "Same effective prompt and settings within every pair.",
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
                          ? configurationLabel(
                            item.target_model ?? item.base_model,
                            item.target_loras,
                            locale,
                          )
                          : fileName(item.sweep?.lora_id ?? "")}{" "}
                        ·{" "}
                        {item.progress.completed}/{item.progress.total}
                      </small>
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
            <ResultGrid run={displayedRun} onOpen={openResult} />
          )}
        </div>
      </section>
      </div>

      {currentSelectedResult?.variant.image && displayedRun && (
        <FullscreenResult
          selection={currentSelectedResult}
          run={displayedRun}
          onSelect={setSelectedResult}
          onClose={() => setSelectedResult(null)}
        />
      )}
    </div>
  );
}
