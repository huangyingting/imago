import type { Locale, Translate } from "../../../i18n";
import { type Dispatch, type RefObject, type SetStateAction, useEffect, useMemo } from "react";
import type { NotificationInput } from "../../../hooks/useNotifications";
import { ApiError, api, errorMessage } from "../../../lib/api";
import type {
  ComparisonExportFormat,
  ComparisonLoraTarget,
  ComparisonOptions,
  ComparisonPlan,
  ComparisonReview,
  ComparisonRun,
  ComparisonRunSummary,
  ComparisonSubmission,
  ComparisonSuite,
  ComparisonSweepMode,
  ComparisonTemplate,
  ComparisonsResponse,
} from "../../../types/api";
import {
  type AdditionalConfigurationDraft,
  type ComparisonLoraDraft,
  type ComparisonPlannerMode,
  runSummary,
} from "../domain";

export interface UseComparisonRunActionsInputs {
  additionalConfigurationTargets: ComparisonLoraTarget[][];
  additionalConfigurations: AdditionalConfigurationDraft[];
  baseLoras: ComparisonLoraDraft[];
  closeSidebar: (restoreFocus?: boolean) => void;
  configurationsDiffer: boolean;
  draft: ComparisonSubmission | null;
  draftKey: string | null;
  exporting: ComparisonExportFormat | null;
  includeSensitive: boolean;
  includeTargetConfiguration: boolean;
  kind: ComparisonPlannerMode;
  loadError: string | null;
  loadIndex: (signal?: AbortSignal) => Promise<ComparisonsResponse>;
  locale: Locale;
  maxConfigurations: number | undefined;
  maxSuiteSeedBatches: number | undefined;
  onNotify: (input: NotificationInput) => void;
  options: ComparisonOptions | null;
  overrideSampling: boolean;
  preview: ComparisonPlan | null;
  previewDraftKey: string | null;
  previewError: string | null;
  protocol: ComparisonSuite;
  review: ComparisonReview | null;
  reviewDirtyRef: RefObject<boolean>;
  reviewDraftsRef: RefObject<Map<string, ComparisonReview>>;
  reviewRef: RefObject<ComparisonReview | null>;
  reviewSaving: boolean;
  run: ComparisonRun | null;
  runName: string;
  runs: ComparisonRunSummary[];
  selectRun: (id: string | null) => void;
  selectedBaseTargets: ComparisonLoraTarget[];
  selectedRunId: string | null;
  selectedRunIdRef: RefObject<string | null>;
  selectedTargetConfigurationTargets: ComparisonLoraTarget[];
  selectedTargets: ComparisonLoraTarget[];
  selectedTemplate: ComparisonTemplate | null;
  sensitiveRequired: boolean;
  setDetailRefreshVersion: Dispatch<SetStateAction<number>>;
  setExporting: Dispatch<SetStateAction<ComparisonExportFormat | null>>;
  setLoadError: Dispatch<SetStateAction<string | null>>;
  setProtocol: Dispatch<SetStateAction<ComparisonSuite>>;
  setRefreshing: Dispatch<SetStateAction<boolean>>;
  setReview: Dispatch<SetStateAction<ComparisonReview | null>>;
  setReviewDirty: Dispatch<SetStateAction<boolean>>;
  setReviewError: Dispatch<SetStateAction<string | null>>;
  setReviewSaving: Dispatch<SetStateAction<boolean>>;
  setRun: Dispatch<SetStateAction<ComparisonRun | null>>;
  setRunAction: Dispatch<SetStateAction<"rename" | "delete" | null>>;
  setRunActionError: Dispatch<SetStateAction<string | null>>;
  setRunBusy: Dispatch<SetStateAction<boolean>>;
  setRuns: Dispatch<SetStateAction<ComparisonRunSummary[]>>;
  setSubmitting: Dispatch<SetStateAction<boolean>>;
  steps: number;
  strictAttribution: boolean;
  suiteConfigurationCount: number;
  suiteSeedBatches: number;
  sweepBatches: number;
  sweepEnd: number;
  sweepMode: ComparisonSweepMode;
  sweepStart: number;
  sweepStep: number;
  sweepTarget: ComparisonLoraTarget | null;
  t: Translate;
  targetLoras: ComparisonLoraDraft[];
  triggerStrength: number;
  triggerWord: string;
}

/** Run rename, deletion, submission, review saving, and export, with the submit-readiness checks they share. */
export function useComparisonRunActions({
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
}: UseComparisonRunActionsInputs) {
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

  // A template publishes the protocols it supports; a sweep runs one.
  const supportedProtocols = selectedTemplate?.protocols ?? [];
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
    : (sweepMode === "trigger-isolation"
      ? (options?.limits.trigger_isolation_variants ?? 0)
      : sweepStrengths.length)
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
          && maxConfigurations !== undefined
          && suiteConfigurationCount <= maxConfigurations
          && maxSuiteSeedBatches !== undefined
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
      || (
        Number.isInteger(steps)
        && steps >= 1
        && steps <= (options?.limits.max_steps ?? 0)
      )
    ),
  );
  const displayedRun = run?.id === selectedRunId ? run : null;
  const runLoading = selectedRunId !== null
    && displayedRun === null
    && loadError === null;

  return {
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
  };
}
