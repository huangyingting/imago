import { EyeOff, LoaderCircle, Save } from "lucide-react";
import { useI18n } from "../../../i18n";
import type {
  ComparisonCase,
  ComparisonCaseReview,
  ComparisonOptions,
  ComparisonReview,
  ComparisonRun,
} from "../../../types/api";
import {
  emptyCaseReview,
  localizedPurpose,
  orderedVariants,
  promptLabel,
  reviewSummaryValues,
  reviewVariantLabel,
  variantDisplayLabel,
  variantRoleLabel,
} from "../domain";

const REVIEW_DEFECTS = [
  "anatomy",
  "identity",
  "prompt-adherence",
  "artifacts",
  "style",
] as const;
export const REVIEW_HARD_FAILURE_DEFECTS: readonly string[] = [
  "anatomy",
  "artifacts",
  "content-loss",
  "identity",
  "prompt-adherence",
  "trigger-leakage",
];
const REVIEW_DECISIONS = ["a", "b", "same"] as const;
const REVIEW_OVERALL = ["candidate", "hold", "reject"] as const;
const DEFAULT_MAX_CASE_NOTE = 2_000;
const DEFAULT_MAX_REVIEW_NOTE = 4_000;

function defectTagLabel(
  defect: string,
  t: ReturnType<typeof useI18n>["t"],
): string {
  return {
    anatomy: t("anatomy"),
    artifacts: t("artifacts"),
    composition: t("composition"),
    "content-loss": t("content-loss"),
    identity: t("identity"),
    lighting: t("lighting"),
    "prompt-adherence": t("prompt-adherence"),
    style: t("style"),
    texture: t("texture"),
    "trigger-leakage": t("trigger-leakage"),
    wardrobe: t("wardrobe"),
    other: t("other"),
  }[defect] ?? defect.replaceAll("-", " ");
}

export function ReviewPanel({
  run,
  review,
  reviewOptions,
  dirty,
  saving,
  error,
  onChange,
  onSave,
}: {
  run: ComparisonRun;
  review: ComparisonReview;
  reviewOptions?: ComparisonOptions["review"];
  dirty: boolean;
  saving: boolean;
  error: string | null;
  onChange: (review: ComparisonReview) => void;
  onSave: () => void;
}) {
  const { locale, t } = useI18n();
  const defectTags = reviewOptions?.defect_tags.length
    ? reviewOptions.defect_tags
    : REVIEW_DEFECTS;
  const hardFailureTags = new Set(
    reviewOptions?.hard_failure_defect_tags ?? [],
  );
  const decisions = reviewOptions?.decisions.length
    ? reviewOptions.decisions
    : REVIEW_DECISIONS;
  const overallOptions = reviewOptions?.overall.length
    ? reviewOptions.overall
    : REVIEW_OVERALL;
  const maxCaseNote =
    reviewOptions?.max_case_note ?? DEFAULT_MAX_CASE_NOTE;
  const maxReviewNote =
    reviewOptions?.max_note ?? DEFAULT_MAX_REVIEW_NOTE;
  const pairwiseReview = run.cases.every((item) => Boolean(item.review_pair));
  const reviewProgress = reviewSummaryValues(
    undefined,
    review,
    run.cases.length,
  );
  const updateCase = (
    caseId: string,
    update: (current: ComparisonCaseReview) => ComparisonCaseReview,
  ) => {
    onChange({
      ...review,
      cases: {
        ...review.cases,
        [caseId]: update(review.cases[caseId] ?? emptyCaseReview()),
      },
    });
  };
  const decisionLabel = (
    item: ComparisonCase,
    decision: "a" | "b" | "same",
  ) => {
    if (decision === "same") return t("Same");
    const letter = decision.toUpperCase();
    if (review.blind || !item.review_pair) return letter;
    const variantId = decision === "a"
      ? item.review_pair.a_variant_id
      : item.review_pair.b_variant_id;
    const variant = item.variants.find((candidate) => candidate.id === variantId);
    if (!variant) return letter;
    const variantIndex = item.variants.findIndex(
      (candidate) => candidate.id === variant.id,
    );
    const mappedLabel = run.kind === "suite"
      ? variantRoleLabel(run, variant, variantIndex, t)
      : variantDisplayLabel(variant, locale);
    return `${letter} · ${mappedLabel}`;
  };

  return (
    <section
      className="comparison-review"
      id="comparison-review-panel"
      aria-labelledby="comparison-review-title"
    >
      <header>
        <div>
          <h2 id="comparison-review-title">{t("Review")}</h2>
          <small>
            {t("{reviewed}/{total} reviewed", {
              reviewed: reviewProgress.reviewed,
              total: reviewProgress.total,
            })}
          </small>
        </div>
        <label className="comparison-review__blind">
          <input
            type="checkbox"
            checked={review.blind}
            disabled={saving}
            onChange={(event) =>
              onChange({ ...review, blind: event.target.checked })
            }
          />
          <EyeOff size={14} aria-hidden="true" />
          <span>{t(pairwiseReview ? "Blind A/B" : "Blind review")}</span>
        </label>
      </header>
      <div className="comparison-review__body">
        <div className="comparison-review__cases">
          {run.cases.map((item, caseIndex) => {
            const caseReview = review.cases[item.id] ?? emptyCaseReview();
            const preferredVariant = item.variants.find(
              (variant) => variant.id === caseReview.preferred_variant_id,
            );
            return (
              <details className="comparison-review__case" key={item.id}>
                <summary>
                  <span>
                    <b>{String(caseIndex + 1).padStart(2, "0")}</b>
                    <span>
                      <strong>{promptLabel(item.prompt, locale)}</strong>
                      <small>{localizedPurpose(item, locale)}</small>
                    </span>
                  </span>
                  <i>
                    {item.review_pair
                      ? caseReview.decision
                        ? decisionLabel(item, caseReview.decision)
                        : t("Not reviewed")
                      : preferredVariant
                        ? reviewVariantLabel(
                            item,
                            preferredVariant,
                            locale,
                            review.blind,
                          )
                        : t("Not reviewed")}
                  </i>
                </summary>
                <div className="comparison-review__case-body">
                  {item.review_pair ? (
                    <div
                      className="segmented comparison-review__decision"
                      role="group"
                      aria-label={t("Decision for {label}", {
                        label: promptLabel(item.prompt, locale),
                      })}
                    >
                      {decisions.map((decision) => (
                        <button
                          type="button"
                          className={`segmented__option ${
                            caseReview.decision === decision ? "is-active" : ""
                          }`}
                          aria-pressed={caseReview.decision === decision}
                          disabled={saving}
                          onClick={() =>
                            updateCase(item.id, (current) => ({
                              ...current,
                              decision: current.decision === decision ? null : decision,
                            }))
                          }
                          key={decision}
                        >
                          {decisionLabel(item, decision)}
                        </button>
                      ))}
                    </div>
                  ) : (
                    <label className="comparison-review__preferred">
                      <span>{t("Preferred result")}</span>
                      <select
                        value={caseReview.preferred_variant_id ?? ""}
                        disabled={saving}
                        onChange={(event) =>
                          updateCase(item.id, (current) => ({
                            ...current,
                            preferred_variant_id: event.target.value || null,
                          }))
                        }
                      >
                        <option value="">{t("No preference")}</option>
                        {orderedVariants(item, review.blind).map((variant) => (
                          <option value={variant.id} key={variant.id}>
                            {reviewVariantLabel(item, variant, locale, review.blind)}
                          </option>
                        ))}
                      </select>
                    </label>
                  )}
                  <div className="comparison-review__variants">
                    {orderedVariants(item, review.blind).map((variant) => (
                      <fieldset key={variant.id}>
                        <legend>
                          {reviewVariantLabel(item, variant, locale, review.blind)}
                        </legend>
                        <div className="comparison-review__defects">
                          {defectTags.map((defect) => {
                            const selected =
                              caseReview.defects[variant.id]?.includes(defect) ?? false;
                            const hardFailure = hardFailureTags.has(defect);
                            return (
                              <label
                                data-hard-failure={hardFailure || undefined}
                                key={defect}
                              >
                                <input
                                  type="checkbox"
                                  checked={selected}
                                  disabled={saving}
                                  onChange={() =>
                                    updateCase(item.id, (current) => {
                                      const existing = current.defects[variant.id] ?? [];
                                      return {
                                        ...current,
                                        defects: {
                                          ...current.defects,
                                          [variant.id]: selected
                                            ? existing.filter((itemDefect) => itemDefect !== defect)
                                            : [...existing, defect],
                                        },
                                      };
                                    })
                                  }
                                />
                                <span>
                                  {defectTagLabel(defect, t)}
                                  {hardFailure && (
                                    <small>{t("Hard failure")}</small>
                                  )}
                                </span>
                              </label>
                            );
                          })}
                        </div>
                      </fieldset>
                    ))}
                  </div>
                  <label className="comparison-review__notes">
                    <span>{t("Case notes")}</span>
                    <textarea
                      rows={2}
                      maxLength={maxCaseNote}
                      value={caseReview.notes}
                      disabled={saving}
                      onChange={(event) =>
                        updateCase(item.id, (current) => ({
                          ...current,
                          notes: event.target.value,
                        }))
                      }
                    />
                  </label>
                </div>
              </details>
            );
          })}
        </div>
        <div
          className="comparison-review__overall"
          data-pairwise={pairwiseReview || undefined}
        >
          {pairwiseReview && (
            <div
              className="segmented"
              role="group"
              aria-label={t("Overall decision")}
            >
              {overallOptions.map(
                (decision) => (
                  <button
                    type="button"
                    className={`segmented__option ${
                      review.overall === decision ? "is-active" : ""
                    }`}
                    aria-pressed={review.overall === decision}
                    disabled={saving}
                    onClick={() =>
                      onChange({
                        ...review,
                        overall: review.overall === decision ? null : decision,
                      })
                    }
                    key={decision}
                  >
                    {decision === "candidate"
                      ? t("Candidate")
                      : decision === "hold"
                        ? t("Hold")
                        : t("Reject")}
                  </button>
                ),
              )}
            </div>
          )}
          <label>
            <span>{t("Overall notes")}</span>
            <textarea
              rows={3}
              maxLength={maxReviewNote}
              value={review.notes}
              disabled={saving}
              onChange={(event) => onChange({ ...review, notes: event.target.value })}
            />
          </label>
          {error && <p className="field__error" role="alert">{error}</p>}
          <button
            type="button"
            className="button button--primary button--small comparison-review__save"
            disabled={!dirty || saving}
            aria-busy={saving}
            onClick={onSave}
          >
            {saving ? (
              <LoaderCircle className="spin" size={15} aria-hidden="true" />
            ) : (
              <Save size={15} aria-hidden="true" />
            )}
            {t("Save review")}
          </button>
        </div>
      </div>
    </section>
  );
}
