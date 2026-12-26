import { CircleAlert, GitCompareArrows, LoaderCircle } from "lucide-react";

import { useI18n } from "../../../i18n";
import type {
  ComparisonCase,
  ComparisonOptions,
  ComparisonReview,
  ComparisonRun,
  ComparisonVariant,
} from "../../../types/api";
import {
  comparisonWarningMessage,
  differenceVariableLabel,
  emptyReview,
  visibleComparisonWarnings,
} from "../domain";
import { ResultGrid } from "./ResultGrid";
import { ReviewPanel } from "./ReviewPanel";

export interface ComparisonResultsBodyProps {
  loading: boolean;
  runLoading: boolean;
  loadError: string | null;
  displayedRun: ComparisonRun | null;
  options: ComparisonOptions | null;
  review: ComparisonReview | null;
  reviewOpen: boolean;
  reviewDirty: boolean;
  reviewSaving: boolean;
  reviewError: string | null;
  onRetryLoad: () => void;
  onStartNewComparison: () => void;
  onOpenResult: (
    variant: ComparisonVariant,
    item: ComparisonCase,
    caseIndex: number,
    variantIndex: number,
  ) => void;
  onChangeReview: (next: ComparisonReview) => void;
  onSaveReview: () => void;
}

export function ComparisonResultsBody({
  loading,
  runLoading,
  loadError,
  displayedRun,
  options,
  review,
  reviewOpen,
  reviewDirty,
  reviewSaving,
  reviewError,
  onRetryLoad,
  onStartNewComparison,
  onOpenResult,
  onChangeReview,
  onSaveReview,
}: ComparisonResultsBodyProps) {
  const { t } = useI18n();

  return (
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
            onClick={onRetryLoad}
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
            onClick={onStartNewComparison}
          >
            <GitCompareArrows size={16} aria-hidden="true" />
            {t("New comparison")}
          </button>
        </div>
      ) : (
        <div className="comparison-result-content">
          {(displayedRun.difference?.status === "multiple" ||
            (displayedRun.warnings?.length ?? 0) > 0) && (
            <div className="comparison-run-warnings">
              {displayedRun.difference?.status === "multiple" && (
                <p role="alert">
                  <CircleAlert size={14} aria-hidden="true" />
                  <span>
                    <strong>{t("Multiple variables changed")}</strong>{" "}
                    {t("Results cannot be attributed to one change alone.")}{" "}
                    {displayedRun.difference.variables
                      .map((variable) => differenceVariableLabel(variable, t))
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
            onOpen={onOpenResult}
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
              onChange={onChangeReview}
              onSave={onSaveReview}
            />
          )}
        </div>
      )}
    </div>
  );
}
