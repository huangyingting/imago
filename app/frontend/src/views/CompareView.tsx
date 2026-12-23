import {
  CircleAlert,
  Download,
  Ellipsis,
  GitCompareArrows,
  LayoutTemplate,
  LoaderCircle,
  PanelRightClose,
  PanelRightOpen,
  Pencil,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Trash2,
} from "lucide-react";
import {
  memo,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import { Tooltip } from "../components/Tooltip";

import { FullscreenResult } from "../features/compare/components/FullscreenResult";

import { ResultGrid } from "../features/compare/components/ResultGrid";
import { ReviewPanel } from "../features/compare/components/ReviewPanel";
import { ReviewSummaryLine } from "../features/compare/components/ReviewSummaryLine";
import {
  type AdditionalConfigurationDraft,
  type ComparisonLoraDraft,
  type ComparisonPlannerMode,
  PREVIEW_DELAY_MS,
  type SelectedComparisonResult,
  comparisonSearchText,
  comparisonWarningMessage,
  configurationLabel,
  differenceVariableLabel,
  emptyReview,
  protocolLabel,
  readStoredComparisonId,
  requiredConcepts,
  runConfigurations,
  stateLabel,
  visibleComparisonWarnings,
} from "../features/compare/domain";
import { useDismissiblePopover } from "../hooks/useDismissiblePopover";
import type { NotificationInput } from "../hooks/useNotifications";
import { useI18n } from "../i18n";
import { api, errorMessage } from "../lib/api";
import { fileName } from "../lib/format";

import type {
  ComparisonExportFormat,
  ComparisonOptions,
  ComparisonPlan,
  ComparisonPrompt,
  ComparisonReview,
  ComparisonRun,
  ComparisonRunSummary,
  ComparisonSamplingProfile,
  ComparisonSuite,
  ComparisonSweepMode,
  Sampler,
  Scheduler,
} from "../types/api";
import { useComparisonRunActions } from "../features/compare/hooks/useComparisonRunActions";
import { useApplyRunSettings } from "../features/compare/hooks/useApplyRunSettings";
import { useComparisonConfigurations } from "../features/compare/hooks/useComparisonConfigurations";
import { useComparisonDraft } from "../features/compare/hooks/useComparisonDraft";
import { useComparisonNavigation } from "../features/compare/hooks/useComparisonNavigation";

import type { ComparisonFocus } from "../features/compare/domain";
import { SweepPlanner } from "../features/compare/components/SweepPlanner";
import { SuitePlanner } from "../features/compare/components/SuitePlanner";
import { ComparisonRunDialogs } from "../features/compare/components/ComparisonRunDialogs";
import { ComparisonPreviewPanel } from "../features/compare/components/ComparisonPreviewPanel";
import { ComparisonHistory } from "../features/compare/components/ComparisonHistory";
import { ComparisonAdvancedSettings } from "../features/compare/components/ComparisonAdvancedSettings";

export type { ComparisonFocus };

interface CompareViewProps {
  onNotify: (input: NotificationInput) => void;
  focus?: ComparisonFocus | null;
  onFocusHandled?: (token: number) => void;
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
  const [suiteSeedBatches, setSuiteSeedBatches] = useState<number>(1);
  const [strictAttribution, setStrictAttribution] = useState(false);
  const [protocol, setProtocol] = useState<ComparisonSuite>("quick");
  const [samplingProfile, setSamplingProfile] =
    useState<ComparisonSamplingProfile>("canonical");
  const [overrideSampling, setOverrideSampling] = useState(false);
  const [sampler, setSampler] = useState<Sampler>("");
  const [scheduler, setScheduler] = useState<Scheduler>("");
  // The chosen render size; the service's default until one is chosen.
  const [chosenSize, setSize] = useState<number | null>(null);
  const size = chosenSize ?? options?.limits.sizes[0] ?? 0;
  const [steps, setSteps] = useState(0);
  // Until the comparison overrides it, sampling is the base model's own
  // published preset.
  const baseSampling = options?.model_sampling[baseModel]?.default;
  useEffect(() => {
    if (!baseSampling || overrideSampling) return;
    setSampler(baseSampling.sampler);
    setScheduler(baseSampling.scheduler);
    setSteps(baseSampling.steps);
  }, [baseSampling, overrideSampling]);
  // Robustness rotates the base model's own pairs; a model without them
  // compares canonically.
  const baseRobustness = options?.model_sampling[baseModel]?.robustness;
  useEffect(() => {
    if (baseRobustness === false && samplingProfile === "robustness") {
      setSamplingProfile("canonical");
    }
  }, [baseRobustness, samplingProfile]);
  const [sensitiveOptIn, setSensitiveOptIn] = useState(false);
  // The service's bounds; nothing is clamped until it answers.
  const maxSuiteSeedBatches = options?.limits.max_suite_seed_batches;
  const maxConfigurations = options?.limits.max_configurations;
  const suiteConfigurationCount =
    1
    + (includeTargetConfiguration ? 1 : 0)
    + additionalConfigurations.length;

  const closeSidebar = useCallback((restoreFocus = false) => {
    restoreSidebarFocusRef.current = restoreFocus;
    setSidebarOpen(false);
  }, []);
  const {
    handleSidebarKeyDown,
    handleSidebarTabKeyDown,
    loadIndex,
    selectRun,
  } = useComparisonNavigation({
    baseModel,
    closeSidebar,
    detailRefreshVersion,
    focus,
    locale,
    maxSuiteSeedBatches,
    onFocusHandled,
    options,
    restoreSidebarFocusRef,
    reviewDirtyRef,
    reviewDraftsRef,
    reviewRef,
    selectedResult,
    selectedRunId,
    selectedRunIdRef,
    setAdditionalConfigurations,
    setBaseModel,
    setLoadError,
    setLoading,
    setOptions,
    setReview,
    setReviewDirty,
    setReviewError,
    setRun,
    setRunAction,
    setRunMenuOpen,
    setRuns,
    setSelectedResult,
    setSelectedRunId,
    setSidebarTab,
    setSuiteSeedBatches,
    setSweepLoraId,
    setSweepScenarioId,
    setTargetModel,
    setTemplateId,
    sidebarOpen,
    sidebarTab,
    sidebarToggleRef,
  });

  useEffect(() => {
    if (!run || reviewDirty) return;
    const next = run.review;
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
      if (maxConfigurations === undefined) return;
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
    const maxStrengths = options?.limits.max_sweep_strengths;
    const baseCount = Math.floor((end - start) / baseStep + 1e-9) + 1;
    const stride = maxStrengths === undefined
      ? 1
      : Math.max(1, Math.ceil(baseCount / maxStrengths));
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
  const {
    configurationsDiffer,
    draft,
    draftKey,
  } = useComparisonDraft({
    additionalConfigurations,
    baseLoras,
    baseModel,
    configurationSignature,
    includeSensitive,
    includeTargetConfiguration,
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
    suiteSeedBatches,
    sweepBatches,
    sweepEnd,
    sweepMode,
    sweepPrompt,
    sweepPromptMode,
    sweepScenario,
    sweepStart,
    sweepStep,
    sweepTarget,
    targetLoras,
    targetModel,
    templateId,
    triggerStrength,
    triggerWord,
  });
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

  const {
    addSuiteConfiguration,
    copyBaseLoras,
    currentSelectedResult,
    openResult,
    removeLastSuiteConfiguration,
    removeTargetConfiguration,
    selectBaseModel,
    selectKind,
    updateAdditionalConfiguration,
  } = useComparisonConfigurations({
    additionalConfigurations,
    baseLoras,
    baseModel,
    includeTargetConfiguration,
    kind,
    maxConfigurations,
    nextConfigurationKeyRef,
    run,
    selectedResult,
    setAdditionalConfigurations,
    setBaseModel,
    setIncludeTargetConfiguration,
    setKind,
    setSamplingProfile,
    setSelectedResult,
    setSensitiveOptIn,
    setTargetLoras,
    setTargetModel,
    suiteConfigurationCount,
  });

  const {
    useRunSettings,
  } = useApplyRunSettings({
    lastPromptTargetRef,
    lastSweepTargetRef,
    maxSuiteSeedBatches,
    nextConfigurationKeyRef,
    onNotify,
    options,
    run,
    setAdditionalConfigurations,
    setBaseLoras,
    setBaseModel,
    setIncludeTargetConfiguration,
    setKind,
    setOverrideSampling,
    setProtocol,
    setRunMenuOpen,
    setSampler,
    setSamplingProfile,
    setScheduler,
    setSensitiveOptIn,
    setSidebarOpen,
    setSidebarTab,
    setSize,
    setSteps,
    setStrictAttribution,
    setSuiteSeedBatches,
    setSweepBatches,
    setSweepEnd,
    setSweepLoraId,
    setSweepMode,
    setSweepPrompt,
    setSweepPromptMode,
    setSweepScenarioId,
    setSweepStart,
    setSweepStep,
    setTargetLoras,
    setTargetModel,
    setTemplateId,
    setTriggerStrength,
    setTriggerWord,
    t,
  });

  const openRenameRun = () => {
    if (!run) return;
    setRunName(run.name);
    setRunActionError(null);
    setRunMenuOpen(false);
    setRunAction("rename");
  };

  const {
    canSubmit,
    changeReview,
    deleteRun,
    displayedRun,
    downloadExport,
    estimatedRenderCount,
    refreshIndex,
    renameRun,
    retryLoad,
    runLoading,
    saveReview,
    stackStrengthsValid,
    submit,
    supportedProtocols,
    sweepStrengths,
    withinRenderBudget,
  } = useComparisonRunActions({
    additionalConfigurationTargets,
    additionalConfigurations,
    baseLoras,
    closeSidebar,
    configurationsDiffer,
    draft,
    draftKey,
    exporting,
    includeSensitive,
    includeTargetConfiguration,
    kind,
    loadError,
    loadIndex,
    locale,
    maxConfigurations,
    maxSuiteSeedBatches,
    onNotify,
    options,
    overrideSampling,
    preview,
    previewDraftKey,
    previewError,
    protocol,
    review,
    reviewDirtyRef,
    reviewDraftsRef,
    reviewRef,
    reviewSaving,
    run,
    runName,
    runs,
    selectRun,
    selectedBaseTargets,
    selectedRunId,
    selectedRunIdRef,
    selectedTargetConfigurationTargets,
    selectedTargets,
    selectedTemplate,
    sensitiveRequired,
    setDetailRefreshVersion,
    setExporting,
    setLoadError,
    setProtocol,
    setRefreshing,
    setReview,
    setReviewDirty,
    setReviewError,
    setReviewSaving,
    setRun,
    setRunAction,
    setRunActionError,
    setRunBusy,
    setRuns,
    setSubmitting,
    steps,
    strictAttribution,
    suiteConfigurationCount,
    suiteSeedBatches,
    sweepBatches,
    sweepEnd,
    sweepMode,
    sweepStart,
    sweepStep,
    sweepTarget,
    t,
    targetLoras,
    triggerStrength,
    triggerWord,
  });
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
                {protocolLabel(displayedRun.protocol, options?.protocols ?? [], locale, t)}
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
              <SuitePlanner
                addSuiteConfiguration={addSuiteConfiguration}
                additionalConfigurations={additionalConfigurations}
                baseLoras={baseLoras}
                baseModel={baseModel}
                configurationsDiffer={configurationsDiffer}
                copyBaseLoras={copyBaseLoras}
                estimatedRenderCount={estimatedRenderCount}
                includeTargetConfiguration={includeTargetConfiguration}
                locale={locale}
                maxConfigurations={maxConfigurations}
                maxSuiteSeedBatches={maxSuiteSeedBatches}
                options={options}
                protocol={protocol}
                removeLastSuiteConfiguration={removeLastSuiteConfiguration}
                removeTargetConfiguration={removeTargetConfiguration}
                selectBaseModel={selectBaseModel}
                selectedTemplate={selectedTemplate}
                setAdditionalConfigurations={setAdditionalConfigurations}
                setBaseLoras={setBaseLoras}
                setProtocol={setProtocol}
                setStrictAttribution={setStrictAttribution}
                setSuiteSeedBatches={setSuiteSeedBatches}
                setTargetLoras={setTargetLoras}
                setTargetModel={setTargetModel}
                setTemplateId={setTemplateId}
                size={size}
                strictAttribution={strictAttribution}
                suiteConfigurationCount={suiteConfigurationCount}
                suiteSeedBatches={suiteSeedBatches}
                supportedProtocols={supportedProtocols}
                t={t}
                targetLoras={targetLoras}
                targetModel={targetModel}
                templateId={templateId}
                updateAdditionalConfiguration={updateAdditionalConfiguration}
              />
            ) : (
              <SweepPlanner
                baseLoras={baseLoras}
                baseModel={baseModel}
                estimatedRenderCount={estimatedRenderCount}
                locale={locale}
                options={options}
                selectBaseModel={selectBaseModel}
                setBaseLoras={setBaseLoras}
                setSweepBatches={setSweepBatches}
                setSweepEnd={setSweepEnd}
                setSweepLoraId={setSweepLoraId}
                setSweepMode={setSweepMode}
                setSweepPrompt={setSweepPrompt}
                setSweepPromptMode={setSweepPromptMode}
                setSweepScenarioId={setSweepScenarioId}
                setSweepStart={setSweepStart}
                setSweepStep={setSweepStep}
                setTriggerStrength={setTriggerStrength}
                setTriggerWord={setTriggerWord}
                sweepBatches={sweepBatches}
                sweepEnd={sweepEnd}
                sweepLoraId={sweepLoraId}
                sweepMode={sweepMode}
                sweepPrompt={sweepPrompt}
                sweepPromptMode={sweepPromptMode}
                sweepPromptOptions={sweepPromptOptions}
                sweepRequiredConcepts={sweepRequiredConcepts}
                sweepScenario={sweepScenario}
                sweepScenarioId={sweepScenarioId}
                sweepStart={sweepStart}
                sweepStep={sweepStep}
                sweepStrengths={sweepStrengths}
                sweepTarget={sweepTarget}
                t={t}
                triggerStrength={triggerStrength}
                triggerWord={triggerWord}
              />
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

            <ComparisonPreviewPanel
              protocols={options?.protocols ?? []}
              additionalConfigurationTargets={additionalConfigurationTargets}
              additionalConfigurations={additionalConfigurations}
              baseLoras={baseLoras}
              includeTargetConfiguration={includeTargetConfiguration}
              kind={kind}
              locale={locale}
              preview={preview}
              previewError={previewError}
              previewing={previewing}
              selectedBaseTargets={selectedBaseTargets}
              selectedTargetConfigurationTargets={selectedTargetConfigurationTargets}
              size={size}
              stackStrengthsValid={stackStrengthsValid}
              steps={steps}
              t={t}
              targetLoras={targetLoras}
            />

            <ComparisonAdvancedSettings
              baseModel={baseModel}
              kind={kind}
              locale={locale}
              options={options}
              overrideSampling={overrideSampling}
              sampler={sampler}
              samplingProfile={samplingProfile}
              scheduler={scheduler}
              setOverrideSampling={setOverrideSampling}
              setSampler={setSampler}
              setSamplingProfile={setSamplingProfile}
              setScheduler={setScheduler}
              setSize={setSize}
              setSteps={setSteps}
              size={size}
              steps={steps}
              t={t}
            />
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
        <ComparisonHistory
          closeSidebar={closeSidebar}
          filteredRuns={filteredRuns}
          historyQuery={historyQuery}
          locale={locale}
          protocols={options?.protocols ?? []}
          refreshIndex={refreshIndex}
          refreshing={refreshing}
          runs={runs}
          selectRun={selectRun}
          selectedRunId={selectedRunId}
          setHistoryQuery={setHistoryQuery}
          size={size}
          t={t}
        />
          )}
        </aside>
      )}

      <ComparisonRunDialogs
        deleteRun={deleteRun}
        deleteRunKeepRef={deleteRunKeepRef}
        displayedRun={displayedRun}
        renameRun={renameRun}
        run={run}
        runAction={runAction}
        runActionError={runActionError}
        runBusy={runBusy}
        runName={runName}
        runNameRef={runNameRef}
        setRunAction={setRunAction}
        setRunName={setRunName}
        size={size}
        submit={submit}
        t={t}
      />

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
              {reviewOpen && options && (
                <ReviewPanel
                  key={displayedRun.id}
                  run={displayedRun}
                  review={review ?? emptyReview(displayedRun.id)}
                  reviewOptions={options.review}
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
