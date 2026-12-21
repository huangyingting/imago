import { useI18n } from "../../../i18n";
import type { ComparisonReview, ComparisonReviewSummary } from "../../../types/api";
import { reviewSummaryValues } from "../domain";

export function ReviewSummaryLine({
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
