import {
  ChevronLeft,
  ChevronRight,
  CircleAlert,
  Ellipsis,
  GitCompareArrows,
  Image as ImageIcon,
  Info,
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

function targetLabel(
  target: ComparisonLoraTarget,
  locale: string,
): string {
  const translated = target.translations?.[locale]?.label;
  return translated
    || (locale === "zh-CN" ? target.native_label : undefined)
    || target.label;
}

function categoryLabel(
  category: ComparisonCategory,
  t: ReturnType<typeof useI18n>["t"],
): string {
  return {
    model: t("Models"),
    benchmark: t("Pose benchmark"),
    style: t("Style LoRA"),
    character: t("Character LoRA"),
    "human-control": t("Human control"),
    "image-control": t("Image control"),
    stack: t("LoRA stack"),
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
    item.profile?.id,
    item.profile?.label,
    item.profile?.native_label,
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

function HelpTip({ label }: { label: string }) {
  return (
    <Tooltip label={label} placement="right">
      <button type="button" className="field__info" aria-label={label}>
        <Info size={13} aria-hidden="true" />
      </button>
    </Tooltip>
  );
}

function variantRoleLabel(
  run: ComparisonRun,
  variant: ComparisonVariant,
  variantIndex: number,
  t: ReturnType<typeof useI18n>["t"],
): string {
  if (run.kind === "benchmark") {
    return t("Benchmark render · LoRA off");
  }
  if (variantIndex === 0) {
    return run.target_model
      ? t("Base checkpoint")
      : t("Baseline · LoRA off");
  }
  if (run.target_model && (variant.active_lora_count ?? 0) === 0) {
    return t("Target checkpoint");
  }
  return run.category === "stack"
    ? t("Cumulative LoRA stack step")
    : t("Only the target changes");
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
                        label: variant.label,
                      })}
                    >
                      <img
                        src={thumbnailUrl(
                          variant.image,
                          GRID_THUMBNAIL_SIDES[1],
                        )}
                        srcSet={thumbnailSrcSet(variant.image)}
                        sizes="(max-width: 420px) 100vw, (max-width: 720px) 50vw, 25vw"
                        alt={variant.label}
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
                          label: variant.label,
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
                  <Tooltip label={variant.label} placement="top">
                    <strong tabIndex={0}>{variant.label}</strong>
                  </Tooltip>
                  {variant.image ? (
                    <Tooltip
                      label={
                        openDetails === `${item.id}:${variant.id}`
                          ? t("Hide {label} details", {
                              label: variant.label,
                            })
                          : t("Show {label} details", {
                              label: variant.label,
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
                                label: variant.label,
                              })
                            : t("Show {label} details", {
                                label: variant.label,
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
                    label: result.variant.label,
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
                      alt={result.variant.label}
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
                <h2 id="comparison-image-title">{variant.label}</h2>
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

  const [kind, setKind] = useState<ComparisonKind>("lora");
  const [baseModel, setBaseModel] = useState("");
  const [targetModel, setTargetModel] = useState("");
  const [targetLoras, setTargetLoras] = useState<Array<{
    id: string;
    strength: number;
  }>>([]);
  const [stackCandidate, setStackCandidate] = useState("");
  const [protocol, setProtocol] = useState<ComparisonSuite>("quick");
  const [samplingProfile, setSamplingProfile] =
    useState<ComparisonSamplingProfile>("canonical");
  const [overrideSampling, setOverrideSampling] = useState(false);
  const [sampler, setSampler] = useState<Sampler>("euler");
  const [scheduler, setScheduler] = useState<Scheduler>("beta");
  const [size, setSize] = useState<1024 | 2048>(1024);
  const [steps, setSteps] = useState(8);
  const [sensitiveOptIn, setSensitiveOptIn] = useState(false);
  const [customStrength, setCustomStrength] = useState(false);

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
      options.models.includes(current) && current !== resolvedBase
        ? current
        : (options.models.find((model) => model !== resolvedBase) ?? ""),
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
  const availableStackTargets = useMemo(
    () => {
      const selectedIds = new Set(selectedTargets.map((target) => target.id));
      return (options?.loras ?? []).filter(
        (target) =>
          !selectedIds.has(target.id)
          && target.evaluation.status !== "invalid",
      );
    },
    [options, selectedTargets],
  );

  useEffect(() => {
    setTargetLoras((current) =>
      current.filter(
        (selection, index) =>
          current.findIndex((item) => item.id === selection.id) === index
          && options?.loras.some((target) => target.id === selection.id),
      )
    );
  }, [options]);

  useEffect(() => {
    setStackCandidate((current) =>
      availableStackTargets.some((target) => target.id === current)
        ? current
        : (availableStackTargets[0]?.id ?? "")
    );
  }, [availableStackTargets]);

  const sensitiveRequired = kind === "lora"
    && selectedTargets.some(
      (target) =>
        target.sensitive || target.evaluation.profile?.requires_sensitive,
    );
  const includeSensitive = sensitiveRequired || sensitiveOptIn;

  const draft = useMemo<ComparisonSubmission | null>(() => {
    if (
      !options
      || !baseModel
      || (kind === "benchmark" && !sensitiveOptIn)
      || (
        kind === "model"
          ? !targetModel || targetModel === baseModel
          : kind === "lora"
            ? !targetLoras.length
            : false
      )
    ) {
      return null;
    }
    const common = {
      base_model: baseModel,
      protocol,
      sampling_profile: samplingProfile,
      width: size,
      height: size,
      include_sensitive: includeSensitive,
      ...(kind !== "benchmark" && overrideSampling
        ? { sampler, scheduler, steps }
        : {}),
    };
    if (kind === "model") {
      return {
        ...common,
        kind,
        target_model: targetModel,
      };
    }
    if (kind === "benchmark") {
      return {
        ...common,
        kind,
      };
    }
    return {
      ...common,
      kind,
      target_loras: targetLoras.map((selection) => ({
        id: selection.id,
        ...(
          customStrength || targetLoras.length > 1
            ? { strength: selection.strength }
            : {}
        ),
      })),
    };
  }, [
    baseModel,
    customStrength,
    includeSensitive,
    kind,
    options,
    overrideSampling,
    protocol,
    sampler,
    samplingProfile,
    scheduler,
    size,
    steps,
    targetLoras,
    targetModel,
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

  const selectKind = (value: ComparisonKind) => {
    if (value === kind) return;
    setKind(value);
    setSensitiveOptIn(false);
    if (value === "benchmark") {
      setTargetLoras([]);
      setCustomStrength(false);
      setProtocol("deep");
      setSamplingProfile("canonical");
      setOverrideSampling(false);
    }
  };

  const addStackLora = () => {
    const target = availableStackTargets.find(
      (item) => item.id === stackCandidate,
    );
    if (!target || selectedTargets.length >= 4) return;
    setTargetLoras((current) => [
      ...current,
      {
        id: target.id,
        strength: target.default_strength,
      },
    ]);
    const protocols = target.evaluation.profile?.protocols;
    if (protocols && !protocols.includes(protocol)) {
      setProtocol(protocols[0] ?? "quick");
    }
  };

  const updateStackStrength = (id: string, value: number) => {
    setTargetLoras((current) =>
      current.map((selection) =>
        selection.id === id
          ? { ...selection, strength: value }
          : selection
      )
    );
  };

  const removeStackLora = (id: string) => {
    setTargetLoras((current) =>
      current.filter((selection) => selection.id !== id)
    );
    setCustomStrength(false);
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
    if (run.kind === "benchmark") {
      setKind("benchmark");
      setTargetLoras([]);
      setCustomStrength(false);
    } else if (run.kind === "model") {
      if (!run.target_model) {
        onNotify({
          tone: "error",
          title: t("The target model is no longer installed."),
        });
        return;
      }
      setKind("model");
      setTargetModel(run.target_model);
      setTargetLoras([]);
    } else {
      if (run.target_model !== null) {
        onNotify({
          tone: "error",
          title: t(
            "Combined comparisons must be recreated as separate runs.",
          ),
        });
        return;
      }
      const resolved = run.target_loras.map((selection) => ({
        selection,
        target: options.loras.find(
          (target) => target.id === selection.id,
        ),
      }));
      const missing = resolved.find(({ target }) => !target);
      if (!resolved.length || missing) {
        onNotify({
          tone: "error",
          title: t("One or more LoRAs are no longer installed."),
        });
        return;
      }
      const first = resolved[0];
      if (!first?.target) return;
      setKind("lora");
      setCustomStrength(
        resolved.length === 1
        && first.selection.strengths?.length === 1,
      );
      setTargetLoras(
        resolved.map(({ selection, target }) => ({
          id: selection.id,
          strength: selection.strengths?.[0]
            ?? target?.default_strength
            ?? 1,
        })),
      );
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
    const runRequiresSensitive = run.kind === "benchmark"
      || run.target_loras.some((target) =>
          target.sensitive || target.evaluation.profile?.requires_sensitive
        );
    setSensitiveOptIn(
      run.include_sensitive && !runRequiresSensitive,
    );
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

  const profile = preview?.profile
    ?? (
      kind === "lora"
        ? selectedTargets[0]?.evaluation.profile
        : options?.profiles.find((item) =>
            item.id === (
              kind === "benchmark"
                ? "benchmark.chinese-woman-poses@1"
                : "model.general@1"
            )
          )
    );
  const supportedProtocols = kind === "benchmark"
    ? (["deep"] as ComparisonSuite[])
    : kind === "model"
      ? (["quick", "standard", "deep"] as ComparisonSuite[])
      : preview?.profile?.protocols
        ?? (["quick", "standard", "deep"] as ComparisonSuite[]).filter(
          (candidate) =>
            selectedTargets.length > 0
            && selectedTargets.every((target) =>
              target.evaluation.profile?.protocols.includes(candidate)
            ),
        );
  const stackStrengthsValid = selectedTargets.every((target, index) => {
    const candidate = targetLoras[index]?.strength;
    return (
      Number.isFinite(candidate)
      && candidate !== 0
      && candidate >= target.min_strength
      && candidate <= target.max_strength
    );
  });
  useEffect(() => {
    if (
      kind === "lora"
      && supportedProtocols.length
      && !supportedProtocols.includes(protocol)
    ) {
      setProtocol(supportedProtocols[0]);
    }
  }, [kind, protocol, supportedProtocols]);
  const canSubmit = Boolean(
    draft
    && preview?.fingerprint
    && previewDraftKey === draftKey
    && !previewError
    && (
      kind !== "lora"
      || !selectedTargets.some((target) =>
          target.sensitive || target.evaluation.profile?.requires_sensitive
        )
      || includeSensitive
    )
    && (
      kind !== "lora"
      || selectedTargets.every(
        (target) => target.evaluation.status !== "invalid",
      )
    )
    && (
      kind !== "lora"
      || (selectedTargets.length === 1 && !customStrength)
      || stackStrengthsValid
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
    ? displayedRun.kind === "model"
      ? fileName(displayedRun.target_model ?? displayedRun.base_model)
      : displayedRun.kind === "benchmark"
        ? fileName(displayedRun.base_model)
        : displayedRun.target_loras
          .map((target) => targetLabel(target, locale))
          .join(" + ")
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
              className="segmented comparison-planner__mode"
              role="group"
              aria-label={t("Comparison type")}
            >
              {(["model", "lora", "benchmark"] as ComparisonKind[]).map(
                (value) => (
                  <button
                    type="button"
                    className={`segmented__option ${kind === value ? "is-active" : ""}`}
                    aria-pressed={kind === value}
                    onClick={() => selectKind(value)}
                    key={value}
                  >
                    {value === "model"
                      ? t("Models")
                      : value === "lora"
                        ? t("LoRA")
                        : t("32 poses")}
                  </button>
                ),
              )}
            </div>
            <section
              className="comparison-target-config"
              aria-labelledby="comparison-target-config-title"
            >
              <header>
                <div>
                  <strong id="comparison-target-config-title">
                    {kind === "model"
                      ? t("Model comparison")
                      : kind === "lora"
                        ? t("LoRA comparison")
                        : t("32-pose benchmark")}
                  </strong>
                  <HelpTip
                    label={
                      kind === "model"
                        ? t("Compare two checkpoints with matched renders.")
                        : kind === "lora"
                          ? t("Evaluate one or more LoRAs on a fixed model.")
                          : t(
                              "Render all 32 adult poses with one checkpoint and no LoRA.",
                            )
                    }
                  />
                </div>
              </header>
              <div className="field">
                <div className="field__label-row">
                  <label htmlFor="comparison-base-model">
                    {kind === "model" ? t("Base model") : t("Model")}
                  </label>
                  <HelpTip
                    label={t(
                      kind === "benchmark"
                        ? "Every pose uses this checkpoint with LoRA disabled."
                        : "The base checkpoint is shared by every paired render.",
                    )}
                  />
                </div>
                <Select
                  id="comparison-base-model"
                  value={baseModel}
                  onChange={selectBaseModel}
                  compact
                  disabled={!options?.models.length}
                  options={(options?.models ?? []).map((model) => ({
                    value: model,
                    label: model,
                  }))}
                />
              </div>
              {kind === "benchmark" && (
                <p className="field__hint">
                  {t(
                    "32 fixed poses · one adult Chinese woman · one render per pose · LoRA off",
                  )}
                </p>
              )}
              {kind === "model" && (
                <div className="field">
                  <div className="field__label-row">
                    <label htmlFor="comparison-target-model">{t("Target model")}</label>
                    <HelpTip
                      label={t(
                        "Only the target checkpoint changes; prompt, seed, size, and sampling stay fixed.",
                      )}
                    />
                  </div>
                  <Select
                    id="comparison-target-model"
                    value={targetModel}
                    onChange={setTargetModel}
                    compact
                    disabled={(options?.models.length ?? 0) < 2}
                    options={(options?.models ?? [])
                      .filter((model) => model !== baseModel)
                      .map((model) => ({
                        value: model,
                        label: model,
                      }))}
                  />
                </div>
              )}
            </section>

            {kind === "lora" && (
              <div className="field comparison-lora-targets">
              <div className="field__label-row">
                <span className="comparison-field-label">
                  <label>{t("LoRA stack")}</label>
                  <HelpTip
                    label={t(
                      "LoRAs are applied in order. Stacks use one fixed strength per member.",
                    )}
                  />
                </span>
                <small>{selectedTargets.length}/4</small>
              </div>
              {selectedTargets.length > 0 && (
                <div
                  className="comparison-stack"
                  aria-label={t("LoRA stack")}
                >
                  {selectedTargets.map((target, index) => {
                    const value = targetLoras[index]?.strength
                      ?? target.default_strength;
                    const fixedStrength = targetLoras.length > 1;
                    return (
                      <div
                        className="comparison-stack__member"
                        data-fixed-strength={fixedStrength || undefined}
                        key={target.id}
                      >
                        <span>
                          <b>{index + 1}</b>
                          <span>
                            <strong>{targetLabel(target, locale)}</strong>
                            <small>
                              {target.evaluation.profile?.[
                                locale === "zh-CN"
                                  ? "native_label"
                                  : "label"
                              ] ?? categoryLabel(target.category, t)}
                            </small>
                          </span>
                        </span>
                        {fixedStrength && (
                          <input
                            type="number"
                            min={target.min_strength}
                            max={target.max_strength}
                            step={target.strength_step}
                            value={value}
                            aria-label={t("Strength for {label}", {
                              label: targetLabel(target, locale),
                            })}
                            onChange={(event) =>
                              updateStackStrength(
                                target.id,
                                Number(event.target.value),
                              )
                            }
                          />
                        )}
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
                            onClick={() => removeStackLora(target.id)}
                          >
                            <Trash2 size={14} aria-hidden="true" />
                          </button>
                        </Tooltip>
                      </div>
                    );
                  })}
                  <small>
                    {t("Each column adds the next LoRA in order.")}
                  </small>
                </div>
              )}
              {selectedTargets.length < 4 && availableStackTargets.length > 0 && (
                <div className="comparison-stack__add">
                  <Select
                    id="comparison-add-lora"
                    value={stackCandidate}
                    onChange={setStackCandidate}
                    compact
                    options={availableStackTargets.map((target) => ({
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
                      onClick={addStackLora}
                    >
                      <Plus size={15} aria-hidden="true" />
                      <span className="sr-only">{t("Add LoRA")}</span>
                    </button>
                  </Tooltip>
                </div>
              )}
              {selectedTargets.length === 0 && (
                <p className="field__hint">
                  {t("Choose a LoRA to continue.")}
                </p>
              )}
              </div>
            )}

            {kind !== "benchmark" && (
              <div className="field">
                <div className="field__label-row">
                  <label>{t("Evaluation depth")}</label>
                  <HelpTip
                    label={t(
                      "Quick checks the recommended range. Standard adds broader coverage. Deep also tests published extremes.",
                    )}
                  />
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
                      </button>
                    ),
                  )}
                </div>
              </div>
            )}

            {(previewing || preview || previewError) && (
              <div
                className="comparison-profile"
                data-status={
                  kind === "lora"
                  && selectedTargets.some(
                    (target) => target.evaluation.status === "invalid",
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
                          .map(([axis, values]) => `${axis} ${values.length}`)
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
                              kind === "benchmark"
                                ? "Each pose uses a stable seed; checkpoint, size, steps, sampling, environment, and LoRA-off state stay fixed."
                                : "Prompt, seed, size, steps, and sampling stay matched within every comparison pair.",
                            )}
                          </dd>
                        </div>
                      </dl>
                      <div className="comparison-profile__axes">
                        {Object.entries(preview.coverage?.axes ?? {}).map(
                          ([axis, values]) => (
                            <span key={axis}>
                              <b>{axis}</b>
                              {values.join(" · ")}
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
                {kind !== "benchmark" && (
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
                {kind !== "benchmark" && samplingProfile === "canonical" && (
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
                {kind !== "benchmark"
                  && samplingProfile === "canonical"
                  && overrideSampling && (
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
                {kind === "lora"
                  && selectedTargets.length === 1
                  && selectedTargets[0] && (
                  <div className="field">
                    <div className="comparison-switch-with-help">
                      <label className="field__switch">
                        <input
                          type="checkbox"
                          checked={customStrength}
                          onChange={(event) => setCustomStrength(event.target.checked)}
                        />
                        <span>{t("Use one custom strength")}</span>
                      </label>
                      <HelpTip
                        label={t(
                          "Pin this LoRA to one value instead of the automatic strength plan.",
                        )}
                      />
                    </div>
                    {customStrength && (
                      <input
                        aria-label={t("Custom LoRA strength")}
                        type="number"
                        min={selectedTargets[0].min_strength}
                        max={selectedTargets[0].max_strength}
                        step={selectedTargets[0].strength_step}
                        value={
                          targetLoras[0]?.strength
                          ?? selectedTargets[0].default_strength
                        }
                        onChange={(event) =>
                          updateStackStrength(
                            selectedTargets[0].id,
                            Number(event.target.value),
                          )
                        }
                      />
                    )}
                  </div>
                )}
                {(
                  profile?.supports_sensitive
                  || (
                    kind === "lora"
                    && selectedTargets.some((target) =>
                      target.evaluation.profile?.supports_sensitive
                    )
                  )
                ) && (
                  <div className="comparison-switch-with-help">
                    <label className="field__switch">
                      <input
                        type="checkbox"
                        checked={includeSensitive}
                        disabled={sensitiveRequired}
                        onChange={(event) =>
                          setSensitiveOptIn(event.target.checked)
                        }
                      />
                      <span>
                        {t(
                          kind === "benchmark"
                            ? "I consent to run adult benchmark scenes"
                            : "Include adult evaluations",
                        )}
                      </span>
                    </label>
                    <HelpTip
                      label={t(
                        kind === "benchmark"
                          ? "The 32-pose benchmark contains explicit adult scenes and requires your confirmation."
                          : "Include adult scenarios when the selected profile supports them.",
                      )}
                    />
                  </div>
                )}
              </div>
            </details>
          </div>

          <footer className="comparison-planner__footer">
            <p>
              {t(
                kind === "benchmark"
                  ? "One base-only WebP per pose. Results are kept locally."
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
                        {item.kind === "model"
                          ? fileName(item.target_model ?? item.base_model)
                          : item.kind === "benchmark"
                            ? fileName(item.base_model)
                            : item.target_loras
                              .map((target) => targetLabel(target, locale))
                              .join(", ")}{" "}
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
              <h2>{t("A controlled comparison starts here")}</h2>
              <p>
                {t(
                  "Choose Models, LoRA, or 32 poses in the sidebar to start.",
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
