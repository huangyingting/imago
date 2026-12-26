import {
  memo,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import { ComparisonResultsBody } from "../features/compare/components/ComparisonResultsBody";
import { ComparisonRunDialogs } from "../features/compare/components/ComparisonRunDialogs";
import { ComparisonSidebar } from "../features/compare/components/ComparisonSidebar";
import { ComparisonToolbar } from "../features/compare/components/ComparisonToolbar";
import { FullscreenResult } from "../features/compare/components/FullscreenResult";
import {
  type ComparisonLoraDraft,
  PREVIEW_DELAY_MS,
  type SelectedComparisonResult,
  comparisonSearchText,
  configurationLabel,
  emptyReview,
  loraTargets,
  readStoredComparisonId,
  requiredConcepts,
  runConfigurations,
} from "../features/compare/domain";
import { useApplyRunSettings } from "../features/compare/hooks/useApplyRunSettings";
import { useComparisonConfigurations } from "../features/compare/hooks/useComparisonConfigurations";
import { useComparisonDraft } from "../features/compare/hooks/useComparisonDraft";
import { useComparisonNavigation } from "../features/compare/hooks/useComparisonNavigation";
import { useComparisonPlanner } from "../features/compare/hooks/useComparisonPlanner";
import { useComparisonRunActions } from "../features/compare/hooks/useComparisonRunActions";
import { useDismissiblePopover } from "../hooks/useDismissiblePopover";
import type { NotificationInput } from "../hooks/useNotifications";
import { useSidePanel } from "../hooks/useSidePanel";
import { useI18n } from "../i18n";
import { api, errorMessage } from "../lib/api";
import { fileName } from "../lib/format";
import { getActiveQueryClient } from "../lib/queryClient";
import { queryKeys } from "../lib/queryKeys";
import type {
  ComparisonExportFormat,
  ComparisonOptions,
  ComparisonPlan,
  ComparisonPrompt,
  ComparisonReview,
  ComparisonRun,
  ComparisonRunSummary,
} from "../types/api";
import type { ComparisonFocus } from "../types/workspace";

export type { ComparisonFocus };

interface CompareViewProps {
  onNotify: (input: NotificationInput) => void;
  /** Bumps on every job event of a comparison run. */
  jobsVersion?: number;
  changedRunId?: string | null;
  streamLive?: boolean;
  focus?: ComparisonFocus | null;
  onFocusHandled?: (token: number) => void;
  onSelectedRunChange?: (runId: string | null) => void;
  queueOpen?: boolean;
  onCloseQueue?: () => void;
}
function CompareViewComponent({
  onNotify,
  jobsVersion = 0,
  changedRunId = null,
  streamLive = false,
  focus,
  onFocusHandled,
  onSelectedRunChange,
  queueOpen = false,
  onCloseQueue,
}: CompareViewProps) {
  const { locale, t } = useI18n();
  const cachedRuns = getActiveQueryClient().getQueryData<ComparisonRunSummary[]>(
    queryKeys.comparisons.list(),
  );
  const [options, setOptions] = useState<ComparisonOptions | null>(
    () => api.cachedComparisonOptions()?.options ?? null,
  );
  const [runs, setRuns] = useState<ComparisonRunSummary[]>(() => cachedRuns ?? []);
  const [historyQuery, setHistoryQuery] = useState("");
  const [initialSelectedRunId] = useState(readStoredComparisonId);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const selectedRunIdRef = useRef<string | null>(initialSelectedRunId);

  useEffect(() => {
    onSelectedRunChange?.(selectedRunId);
  }, [onSelectedRunChange, selectedRunId]);
  const [run, setRun] = useState<ComparisonRun | null>(() =>
    initialSelectedRunId
      ? getActiveQueryClient().getQueryData<ComparisonRun>(
          queryKeys.comparisons.detail(initialSelectedRunId),
        ) ?? null
      : null,
  );
  const [detailRefreshVersion, setDetailRefreshVersion] = useState(0);
  const [preview, setPreview] = useState<ComparisonPlan | null>(null);
  const [previewDraftKey, setPreviewDraftKey] = useState<string | null>(null);
  const [loading, setLoading] = useState(() => cachedRuns === undefined);
  const [refreshing, setRefreshing] = useState(false);
  const [previewing, setPreviewing] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const sidebar = useSidePanel({ initialOpen: true, queueOpen, onCloseQueue });
  const { open: sidebarOpen, setOpen: setSidebarOpen } = sidebar;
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

  const planner = useComparisonPlanner(options);
  const {
    additionalConfigurations,
    baseLoras,
    includeTargetConfiguration,
    kind,
    sensitiveOptIn,
    setAdditionalConfigurations,
    setBaseLoras,
    setIncludeTargetConfiguration,
    setStrictAttribution,
    setSweepEnd,
    setSweepMode,
    setSweepScenarioId,
    setSweepStart,
    setSweepStep,
    setTargetLoras,
    setTriggerStrength,
    setTriggerWord,
    strictAttribution,
    sweepLoraId,
    sweepMode,
    sweepPromptMode,
    sweepScenarioId,
    targetLoras,
    templateId,
  } = planner;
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
    planner,
    closeSidebar,
    comparisonsVersion: jobsVersion,
    changedRunId,
    streamLive,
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
    () => loraTargets(baseLoras, options),
    [baseLoras, options],
  );
  const selectedTargetConfigurationTargets = useMemo(
    () => loraTargets(targetLoras, options),
    [options, targetLoras],
  );
  const additionalConfigurationTargets = useMemo(
    () =>
      additionalConfigurations.map((configuration) =>
        loraTargets(configuration.loras, options)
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
  const {
    configurationsDiffer,
    draft,
    draftKey,
  } = useComparisonDraft({
    planner,
    includeSensitive,
    options,
    sensitiveRequired,
    sweepScenario,
    sweepTarget,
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
    planner,
    maxConfigurations,
    run,
    selectedResult,
    setSelectedResult,
    suiteConfigurationCount,
  });

  const {
    useRunSettings,
  } = useApplyRunSettings({
    planner,
    lastPromptTargetRef,
    lastSweepTargetRef,
    maxSuiteSeedBatches,
    onNotify,
    options,
    run,
    setRunMenuOpen,
    setSidebarOpen,
    setSidebarTab,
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
    planner,
    additionalConfigurationTargets,
    closeSidebar,
    configurationsDiffer,
    draft,
    draftKey,
    exporting,
    includeSensitive,
    loadError,
    loadIndex,
    locale,
    maxConfigurations,
    maxSuiteSeedBatches,
    onNotify,
    options,
    preview,
    previewDraftKey,
    previewError,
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
    suiteConfigurationCount,
    sweepTarget,
    t,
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
  return (
    <div className="comparison">
      <h1 className="sr-only">{t("Compare")}</h1>
      <div
        className="comparison__workspace"
        data-sidebar-open={sidebarOpen || undefined}
      >
        {sidebarOpen && (
          <ComparisonSidebar
            planner={planner}
            sidebarTab={sidebarTab}
            setSidebarTab={setSidebarTab}
            closeSidebar={closeSidebar}
            handleSidebarKeyDown={handleSidebarKeyDown}
            handleSidebarTabKeyDown={handleSidebarTabKeyDown}
            selectKind={selectKind}
            addSuiteConfiguration={addSuiteConfiguration}
            configurationsDiffer={configurationsDiffer}
            copyBaseLoras={copyBaseLoras}
            estimatedRenderCount={estimatedRenderCount}
            maxConfigurations={maxConfigurations}
            maxSuiteSeedBatches={maxSuiteSeedBatches}
            options={options}
            removeLastSuiteConfiguration={removeLastSuiteConfiguration}
            removeTargetConfiguration={removeTargetConfiguration}
            selectBaseModel={selectBaseModel}
            selectedTemplate={selectedTemplate}
            suiteConfigurationCount={suiteConfigurationCount}
            supportedProtocols={supportedProtocols}
            updateAdditionalConfiguration={updateAdditionalConfiguration}
            sweepPromptOptions={sweepPromptOptions}
            sweepRequiredConcepts={sweepRequiredConcepts}
            sweepScenario={sweepScenario}
            sweepStrengths={sweepStrengths}
            sweepTarget={sweepTarget}
            withinRenderBudget={withinRenderBudget}
            sensitiveRequired={sensitiveRequired}
            additionalConfigurationTargets={additionalConfigurationTargets}
            preview={preview}
            previewError={previewError}
            previewing={previewing}
            selectedBaseTargets={selectedBaseTargets}
            selectedTargetConfigurationTargets={
              selectedTargetConfigurationTargets
            }
            stackStrengthsValid={stackStrengthsValid}
            canSubmit={canSubmit}
            submitting={submitting}
            onSubmit={() => void submit()}
            filteredRuns={filteredRuns}
            historyQuery={historyQuery}
            setHistoryQuery={setHistoryQuery}
            refreshIndex={refreshIndex}
            refreshing={refreshing}
            runs={runs}
            selectRun={selectRun}
            selectedRunId={selectedRunId}
          />
        )}

        <ComparisonRunDialogs
          deleteRun={deleteRun}
          deleteRunKeepRef={deleteRunKeepRef}
          displayedRun={displayedRun}
          renameRun={renameRun}
          runAction={runAction}
          runActionError={runActionError}
          runBusy={runBusy}
          runName={runName}
          runNameRef={runNameRef}
          setRunAction={setRunAction}
          setRunName={setRunName}
          t={t}
        />

        <section className="comparison__results [grid-column:1] [grid-row:1] grid-rows-[auto_minmax(0,1fr)] h-full min-w-0 min-h-0 overflow-hidden">
          <ComparisonToolbar
            runLoading={runLoading}
            displayedRun={displayedRun}
            displayedTarget={displayedTarget}
            protocols={options?.protocols ?? []}
            reviewOpen={reviewOpen}
            reviewSaving={reviewSaving}
            onToggleReview={() => setReviewOpen((current) => !current)}
            runMenuRef={runMenuRef}
            runMenuButtonRef={runMenuButtonRef}
            runMenuOpen={runMenuOpen}
            onToggleRunMenu={() => setRunMenuOpen((current) => !current)}
            onRunMenuBlur={runMenu.onBlur}
            onRunMenuTriggerKeyDown={runMenu.onTriggerKeyDown}
            exporting={exporting}
            onDownloadExport={(format) => {
              setRunMenuOpen(false);
              void downloadExport(format);
            }}
            onOpenRenameRun={openRenameRun}
            onUseRunSettings={useRunSettings}
            onOpenDeleteRun={() => {
              setRunActionError(null);
              setRunMenuOpen(false);
              setRunAction("delete");
            }}
            sidebarOpen={sidebarOpen}
            sidebarToggleRef={sidebarToggleRef}
            onToggleSidebar={sidebar.toggle}
          />
          <ComparisonResultsBody
            loading={loading}
            runLoading={runLoading}
            loadError={loadError}
            displayedRun={displayedRun}
            options={options}
            review={review}
            reviewOpen={reviewOpen}
            reviewDirty={reviewDirty}
            reviewSaving={reviewSaving}
            reviewError={reviewError}
            onRetryLoad={retryLoad}
            onStartNewComparison={() => {
              setSidebarTab("new");
              setSidebarOpen(true);
            }}
            onOpenResult={openResult}
            onChangeReview={changeReview}
            onSaveReview={() => void saveReview()}
          />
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
