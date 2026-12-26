import { EyeOff, LoaderCircle, Save } from "lucide-react";
import { Select } from "../../../components/Select";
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
  reviewedCaseCount,
  reviewVariantLabel,
  variantDisplayLabel,
  variantRoleLabel,
} from "../domain";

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
  reviewOptions: ComparisonOptions["review"];
  dirty: boolean;
  saving: boolean;
  error: string | null;
  onChange: (review: ComparisonReview) => void;
  onSave: () => void;
}) {
  const { locale, t } = useI18n();
  const {
    defect_tags: defectTags,
    decisions,
    overall: overallOptions,
    max_case_note: maxCaseNote,
    max_note: maxReviewNote,
  } = reviewOptions;
  const hardFailureTags = new Set(reviewOptions.hard_failure_defect_tags);
  const pairwiseReview = run.cases.every((item) => Boolean(item.review_pair));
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
      <header className="flex items-center justify-between gap-2 min-w-0 min-h-[38px] py-[5px] px-2 bg-panel border-b border-b-line">
        <div className="flex items-baseline gap-[7px] min-w-0">
          <h2 id="comparison-review-title" className="m-0 text-sm">{t("Review")}</h2>
          <small className="text-muted text-2xs">
            {t("{reviewed}/{total} reviewed", {
              reviewed: reviewedCaseCount(review),
              total: run.cases.length,
            })}
          </small>
        </div>
        <label className="comparison-review__blind flex items-center gap-[5px] flex-none text-ink-soft text-2xs cursor-pointer">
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
                <summary className="flex items-center justify-between gap-2 min-w-0 min-h-[34px] py-[5px] px-2 cursor-pointer list-none">
                  <span className="flex items-center gap-[7px] min-w-0">
                    <b className="u-mono-meta">{String(caseIndex + 1).padStart(2, "0")}</b>
                    <span className="grid min-w-0">
                      <strong className="u-truncate text-2xs">{promptLabel(item.prompt, locale)}</strong>
                      <small className="u-truncate text-muted text-2xs not-italic">{localizedPurpose(item, locale)}</small>
                    </span>
                  </span>
                  <i className="text-muted text-2xs not-italic">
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
                <div className="grid gap-1.5 min-w-0 p-[7px] border-t border-t-line">
                  {item.review_pair ? (
                    <div
                      className="segmented segmented--fill comparison-review__decision"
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
                    <div className="comparison-review__preferred grid gap-1 min-w-0 text-muted text-2xs">
                      <span>{t("Preferred result")}</span>
                      <Select
                        compact
                        ariaLabel={t("Preferred result")}
                        value={caseReview.preferred_variant_id ?? ""}
                        disabled={saving}
                        options={[
                          { value: "", label: t("No preference") },
                          ...orderedVariants(item, review.blind).map((variant) => ({
                            value: variant.id,
                            label: reviewVariantLabel(item, variant, locale, review.blind),
                          })),
                        ]}
                        onChange={(next) =>
                          updateCase(item.id, (current) => ({
                            ...current,
                            preferred_variant_id: next || null,
                          }))
                        }
                      />
                    </div>
                  )}
                  <div className="comparison-review__variants">
                    {orderedVariants(item, review.blind).map((variant) => (
                      <fieldset className="min-w-0 m-0 p-[5px] border border-line rounded-xs" key={variant.id}>
                        <legend className="py-0 px-1 text-ink-soft text-2xs font-semibold">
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
                  <label className="comparison-review__notes grid gap-1 min-w-0 text-muted text-2xs">
                    <span>{t("Case notes")}</span>
                    <textarea
                      className="field-control"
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
              className="segmented segmented--fill segmented--tight"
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
          <label className="grid gap-1 min-w-0 text-muted text-2xs">
            <span>{t("Overall notes")}</span>
            <textarea
              className="field-control"
              rows={3}
              maxLength={maxReviewNote}
              value={review.notes}
              disabled={saving}
              onChange={(event) => onChange({ ...review, notes: event.target.value })}
            />
          </label>
          {error && <p className="field__error m-0" role="alert">{error}</p>}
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
