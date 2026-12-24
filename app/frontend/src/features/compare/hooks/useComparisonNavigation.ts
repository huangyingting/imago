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
} from "react";
import { api, errorMessage } from "../../../lib/api";
import { isEditableTarget } from "../../../lib/keyboard";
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
    let active = false;
    let inFlight = false;
    let controller = new AbortController();
    const refresh = async () => {
      inFlight = true;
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
        active = detailedRun.progress.state === "queued" || detailedRun.progress.state === "running";
      } catch (error) {
        if (controller.signal.aborted || stopped) return;
        setLoadError(errorMessage(error, localeRef.current));
        active = true;
      } finally {
        inFlight = false;
      }
      schedule();
    };
    // Poll an active run (or retry a failed load) only while the page is visible.
    const schedule = () => {
      if (timer !== undefined) window.clearTimeout(timer);
      timer = undefined;
      if (stopped || !active || document.hidden) return;
      timer = window.setTimeout(() => {
        timer = undefined;
        controller = new AbortController();
        void refresh();
      }, ACTIVE_POLL_MS);
    };
    // Back on the page, an active run reloads at once.
    const handleVisibility = () => {
      if (document.hidden || !active || inFlight) {
        schedule();
        return;
      }
      if (timer !== undefined) window.clearTimeout(timer);
      timer = undefined;
      controller = new AbortController();
      void refresh();
    };
    void refresh();
    document.addEventListener("visibilitychange", handleVisibility);
    return () => {
      stopped = true;
      controller.abort();
      if (timer !== undefined) window.clearTimeout(timer);
      document.removeEventListener("visibilitychange", handleVisibility);
    };
  }, [detailRefreshVersion, selectedRunId]);

  return {
    handleSidebarKeyDown,
    handleSidebarTabKeyDown,
    loadIndex,
    selectRun,
  };
}
