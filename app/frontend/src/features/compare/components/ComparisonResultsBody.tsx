import { CircleAlert, GitCompareArrows, LoaderCircle } from "lucide-react";

import { Button, EmptyState } from "../../../components/ui";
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
        <EmptyState
          as="div"
          icon={<LoaderCircle className="spin" size={22} />}
          description={t("Loading comparisons…")}
        />
      ) : loadError && !displayedRun ? (
        <EmptyState
          as="div"
          icon={<CircleAlert size={22} />}
          title={t("Comparisons are unavailable")}
          description={loadError}
          className="empty-state--error"
          action={
            <Button variant="secondary" size="small" onClick={onRetryLoad}>
              {t("Try again")}
            </Button>
          }
        />
      ) : !displayedRun ? (
        <EmptyState
          as="div"
          icon={<GitCompareArrows size={24} />}
          title={t("Start with a comparison workflow")}
          description={t(
            "Choose a template matrix or strength sweep in the sidebar to start.",
          )}
          action={
            <Button
              variant="primary"
              icon={<GitCompareArrows size={16} aria-hidden="true" />}
              onClick={onStartNewComparison}
            >
              {t("New comparison")}
            </Button>
          }
        />
      ) : (
        <div className="comparison-result-content">
          {(displayedRun.difference?.status === "multiple" ||
            (displayedRun.warnings?.length ?? 0) > 0) && (
            <div className="comparison-run-warnings grid gap-[5px] py-2 px-2.5 bg-[color-mix(in_srgb,var(--hot)_7%,var(--surface))] border-b border-b-[color-mix(in_srgb,var(--hot)_30%,var(--line))]">
              {displayedRun.difference?.status === "multiple" && (
                <p className="flex items-start gap-1.5 min-w-0 m-0 text-hot text-2xs leading-[1.35] wrap-anywhere" role="alert">
                  <CircleAlert className="flex-none" size={14} aria-hidden="true" />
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
                <p className="flex items-start gap-1.5 min-w-0 m-0 text-hot text-2xs leading-[1.35] wrap-anywhere" key={warning.code}>
                  <CircleAlert className="flex-none" size={14} aria-hidden="true" />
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
