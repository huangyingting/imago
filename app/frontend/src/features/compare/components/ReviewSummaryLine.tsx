import { useI18n } from "../../../i18n";
import type { ComparisonReviewSummary } from "../../../types/api";
import { reviewSummaryValues } from "../domain";

export function ReviewSummaryLine({
  summary,
  compact = false,
  className,
}: {
  summary: ComparisonReviewSummary;
  compact?: boolean;
  className?: string;
}) {
  const { t } = useI18n();
  const values = reviewSummaryValues(summary);
  const overall = values.overall === "candidate"
    ? t("Candidate")
    : values.overall === "hold"
      ? t("Hold")
      : values.overall === "reject"
        ? t("Reject")
        : t("No disposition");
  return (
    <span
      className={[
        "comparison-review-summary inline-flex items-center gap-[5px] min-w-0 max-w-full text-muted font-mono text-2xs whitespace-nowrap not-italic",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
      data-compact={compact || undefined}
      aria-label={t("Review summary")}
    >
      <b className="flex-none text-ink-soft text-[length:inherit] not-italic font-semibold">{t("{reviewed}/{total} reviewed", {
        reviewed: values.reviewed,
        total: values.total,
      })}</b>
      <em className="flex-none text-[length:inherit] not-italic font-medium">A {values.a} · B {values.b} · = {values.same}</em>
      <em className="flex-none text-[length:inherit] not-italic font-medium">
        {t("{defects} defects / {hard} hard failures", {
          defects: values.defects,
          hard: values.hardFailures,
        })}
      </em>
      <em className="flex-none text-[length:inherit] not-italic font-medium">{overall}</em>
    </span>
  );
}
