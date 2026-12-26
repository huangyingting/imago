import type { Locale } from "../../../i18n";
import type { ComparisonFocus } from "../domain";
import {
  type Dispatch,
  type KeyboardEvent as ReactKeyboardEvent,
  type RefObject,
  type SetStateAction,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import { useCoalescedRefresh } from "../../../hooks/useCoalescedRefresh";
import { useJobRefresh } from "../../../hooks/useJobRefresh";
import { api, errorMessage } from "../../../lib/api";
import { isEditableTarget } from "../../../lib/keyboard";
import { getActiveQueryClient } from "../../../lib/queryClient";
import { queryKeys } from "../../../lib/queryKeys";
import type {
  ComparisonOptions,
  ComparisonReview,
  ComparisonRun,
  ComparisonRunSummary,
} from "../../../types/api";
import {
  ACTIVE_POLL_MS,
  type SelectedComparisonResult,
  persistComparisonId,
  runSummary,
} from "../domain";
import type { ComparisonPlanner } from "./useComparisonPlanner";

export interface UseComparisonNavigationInputs {
  /** The comparison being planned. */
  planner: ComparisonPlanner;
  closeSidebar: (restoreFocus?: boolean) => void;
  /** Bumps on every job event of a comparison run (from the event stream). */
  comparisonsVersion: number;
  changedRunId?: string | null;
  streamLive?: boolean;
  detailRefreshVersion: number;
  focus: ComparisonFocus | null | undefined;
  locale: Locale;
  maxSuiteSeedBatches: number | undefined;
  onFocusHandled: ((token: number) => void) | undefined;
  options: ComparisonOptions | null;
  restoreSidebarFocusRef: RefObject<boolean>;
  reviewDirtyRef: RefObject<boolean>;
  reviewDraftsRef: RefObject<Map<string, ComparisonReview>>;
  reviewRef: RefObject<ComparisonReview | null>;
  selectedResult: SelectedComparisonResult | null;
  selectedRunId: string | null;
  selectedRunIdRef: RefObject<string | null>;
  setLoadError: Dispatch<SetStateAction<string | null>>;
  setLoading: Dispatch<SetStateAction<boolean>>;
  setOptions: Dispatch<SetStateAction<ComparisonOptions | null>>;
  setReview: Dispatch<SetStateAction<ComparisonReview | null>>;
  setReviewDirty: Dispatch<SetStateAction<boolean>>;
  setReviewError: Dispatch<SetStateAction<string | null>>;
  setRun: Dispatch<SetStateAction<ComparisonRun | null>>;
  setRunAction: Dispatch<SetStateAction<"rename" | "delete" | null>>;
  setRunMenuOpen: Dispatch<SetStateAction<boolean>>;
  setRuns: Dispatch<SetStateAction<ComparisonRunSummary[]>>;
  setSelectedResult: Dispatch<SetStateAction<SelectedComparisonResult | null>>;
  setSelectedRunId: Dispatch<SetStateAction<string | null>>;
  setSidebarTab: Dispatch<SetStateAction<"new" | "recent">>;
  sidebarOpen: boolean;
  sidebarTab: "new" | "recent";
  sidebarToggleRef: RefObject<HTMLButtonElement | null>;
}

/** Sidebar keyboard navigation, run selection, and run index loading. */
export function useComparisonNavigation({
  planner,
  closeSidebar,
  comparisonsVersion,
  changedRunId = null,
  streamLive = false,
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
}: UseComparisonNavigationInputs) {
  const {
    baseModel,
    setAdditionalConfigurations,
    setBaseModel,
    setSuiteSeedBatches,
    setSweepLoraId,
    setSweepScenarioId,
    setTargetModel,
    setTemplateId,
  } = planner;
  // Errors read the current language; switching it does not reload anything.
  const localeRef = useRef(locale);
  localeRef.current = locale;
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

  const optionsLoadedRef = useRef(options !== null);
  optionsLoadedRef.current = options !== null;

  const loadIndex = useCallback(
    async (signal?: AbortSignal) => {
      const [response, optionsResponse] = await Promise.all([
        api.comparisons(signal),
        optionsLoadedRef.current
          ? Promise.resolve(null)
          : api.currentComparisonOptions(signal),
      ]);
      if (optionsResponse) {
        setOptions(optionsResponse.options);
      }
      setRuns(response.runs);
      getActiveQueryClient().setQueryData(queryKeys.comparisons.list(), response.runs);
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
          setLoadError(errorMessage(error, localeRef.current));
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [loadIndex]);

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
    if (maxSuiteSeedBatches === undefined) return;
    setSuiteSeedBatches((current) =>
      Math.min(maxSuiteSeedBatches, Math.max(1, current))
    );
  }, [maxSuiteSeedBatches]);

  // The selected run reloads on each of its job events, with a backup poll
  // while it is active (or its last load failed).
  const [runActive, setRunActive] = useState(false);
  const runRequestRef = useRef<{ runId: string; controller: AbortController } | null>(null);
  const loadRun = useCoalescedRefresh(async (runId: string) => {
    const request = runRequestRef.current;
    if (!request || request.runId !== runId || request.controller.signal.aborted) return;
    const { controller } = request;
    try {
      const response = await api.comparison(runId, controller.signal);
      if (controller.signal.aborted) return;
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
        const nextRun = heldReview || heldSummary
          ? {
              ...detailedRun,
              review: heldReview ?? detailedRun.review,
              review_summary: heldSummary ?? detailedRun.review_summary,
            }
          : detailedRun;
        getActiveQueryClient().setQueryData(queryKeys.comparisons.detail(nextRun.id), nextRun);
        return nextRun;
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
        const nextRuns = current.some((item) => item.id === summary.id)
          ? current.map((item) =>
              item.id === summary.id ? summary : item
            )
          : [summary, ...current];
        getActiveQueryClient().setQueryData(queryKeys.comparisons.list(), nextRuns);
        return nextRuns;
      });
      setRunActive(
        detailedRun.progress.state === "queued"
        || detailedRun.progress.state === "running",
      );
    } catch (error) {
      if (controller.signal.aborted) return;
      setLoadError(errorMessage(error, localeRef.current));
      setRunActive(true);
    }
  });

  useEffect(() => {
    if (!selectedRunId) {
      runRequestRef.current = null;
      setRun(null);
      setRunActive(false);
      return;
    }
    setRun((current) => {
      if (current?.id === selectedRunId) return current;
      return getActiveQueryClient().getQueryData<ComparisonRun>(
        queryKeys.comparisons.detail(selectedRunId),
      ) ?? null;
    });
    const request = { runId: selectedRunId, controller: new AbortController() };
    runRequestRef.current = request;
    loadRun(selectedRunId);
    return () => {
      request.controller.abort();
      if (runRequestRef.current === request) runRequestRef.current = null;
    };
  }, [detailRefreshVersion, loadRun, selectedRunId]);

  useJobRefresh(
    (source) => {
      const request = runRequestRef.current;
      if (!request) return;
      if (source === "event" && changedRunId && changedRunId !== request.runId) {
        return;
      }
      loadRun(request.runId);
    },
    {
      jobsVersion: comparisonsVersion,
      active: runActive,
      intervalMs: ACTIVE_POLL_MS,
      live: streamLive,
    },
  );

  return {
    handleSidebarKeyDown,
    handleSidebarTabKeyDown,
    loadIndex,
    selectRun,
  };
}
