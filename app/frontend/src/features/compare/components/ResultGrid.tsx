import { CircleAlert, Image as ImageIcon, Info, LoaderCircle } from "lucide-react";
import { memo, useEffect, useState } from "react";
import { Tooltip } from "../../../components/Tooltip";
import { useI18n } from "../../../i18n";
import { GRID_THUMBNAIL_SIDES, thumbnailSrcSet, thumbnailUrl } from "../../../lib/images";
import type {
  ComparisonCase,
  ComparisonReview,
  ComparisonRun,
  ComparisonVariant,
} from "../../../types/api";
import {
  checkLabel,
  hasBlindOrder,
  localizedPurpose,
  orderedVariants,
  promptLabel,
  reviewVariantLabel,
  stateLabel,
  variantRoleLabel,
  visibleComparisonPrompt,
} from "../domain";

export const ResultGrid = memo(function ResultGrid({
  run,
  review,
  onOpen,
}: {
  run: ComparisonRun;
  review: ComparisonReview;
  onOpen: (
    variant: ComparisonVariant,
    item: ComparisonCase,
    caseIndex: number,
    variantIndex: number,
  ) => void;
}) {
  const { locale, t } = useI18n();
  const [openDetails, setOpenDetails] = useState<string | null>(null);
  const variantCount = Math.max(
    1,
    ...run.cases.map((item) => item.variants.length),
  );
  const columnCount =
    run.kind === "suite" && variantCount > 2 ? variantCount : 4;
  useEffect(() => setOpenDetails(null), [run.id]);

  return (
    <div className="comparison-grid-scroll">
      <div
        className="comparison-grid"
        data-columns={columnCount}
        style={{
          gridTemplateColumns:
            `repeat(${columnCount}, minmax(180px, 1fr))`,
          minWidth: `${columnCount * 180}px`,
        }}
      >
        {run.cases.flatMap((item, caseIndex) =>
          orderedVariants(item, review.blind).map((variant) => {
            const variantIndex = item.variants.findIndex(
              (candidate) => candidate.id === variant.id,
            );
            const key = `${item.id}:${variant.id}`;
            const label = reviewVariantLabel(item, variant, locale, review.blind);
            const detailsOpen = openDetails === key;
            const detailsLabel = detailsOpen
              ? t("Hide {label} details", { label })
              : t("Show {label} details", { label });
            return (
            <figure
              className="comparison-grid__cell"
              data-state={variant.state}
              key={key}
            >
              <div className="comparison-grid__media">
                {variant.image ? (
                  <>
                    <button
                      type="button"
                      className="comparison-grid__image"
                      onClick={() =>
                        onOpen(variant, item, caseIndex, variantIndex)
                      }
                      aria-label={t("Open {label} result", {
                        label,
                      })}
                    >
                      <img
                        className="media-cover"
                        src={thumbnailUrl(
                          variant.image,
                          GRID_THUMBNAIL_SIDES[1],
                        )}
                        srcSet={thumbnailSrcSet(variant.image)}
                        sizes="(max-width: 420px) 100vw, (max-width: 720px) 50vw, 25vw"
                        alt={label}
                        loading="lazy"
                        decoding="async"
                        draggable={false}
                      />
                    </button>
                    {detailsOpen && (
                      <div
                        className="comparison-grid__details"
                        id={`comparison-details-${caseIndex}-${variantIndex}`}
                        role="region"
                        aria-label={t("Show {label} details", { label })}
                      >
                        <strong>
                          {String(caseIndex + 1).padStart(2, "0")}
                          {" · "}
                          {promptLabel(item.prompt, locale)}
                        </strong>
                        <div>
                          {item.trigger && !(review.blind && hasBlindOrder(item)) && (
                            <span>{item.trigger}</span>
                          )}
                          <span>
                            {review.blind && hasBlindOrder(item)
                              ? t("Blind comparison")
                              : variantRoleLabel(
                                  run,
                                  variant,
                                  variantIndex,
                                  t,
                                )}
                          </span>
                          <span>{item.sampler}/{item.scheduler}</span>
                        </div>
                        {localizedPurpose(item, locale) && (
                          <p className="comparison-grid__purpose">
                            {localizedPurpose(item, locale)}
                          </p>
                        )}
                        {(item.checks ?? item.prompt.checks).length > 0 && (
                          <div className="comparison-grid__checks">
                            {(item.checks ?? item.prompt.checks).map((check) => (
                              <span key={check} className="chip chip--sm">{checkLabel(check, locale)}</span>
                            ))}
                          </div>
                        )}
                        <p lang={item.prompt.language === "zh" ? "zh-CN" : "en"}>
                          {visibleComparisonPrompt(item, variant, review.blind)}
                        </p>
                      </div>
                    )}
                  </>
                ) : (
                  <div
                    className="comparison-grid__pending"
                    data-state={variant.state}
                  >
                    {variant.state === "failed" || variant.state === "missing" ? (
                      <CircleAlert size={24} aria-hidden="true" />
                    ) : variant.state === "running" ? (
                      <LoaderCircle className="spin" size={24} aria-hidden="true" />
                    ) : (
                      <ImageIcon size={24} aria-hidden="true" />
                    )}
                    <span>
                      {variant.job?.error
                        || (variant.state === "queued"
                          ? t("Waiting for a slot")
                          : stateLabel(variant.state, t))}
                    </span>
                  </div>
                )}
              </div>

              <figcaption className="comparison-grid__caption">
                <div className="comparison-grid__variant">
                  <Tooltip
                    label={label}
                    placement="top"
                  >
                    <strong className="u-truncate" tabIndex={0}>
                      {label}
                    </strong>
                  </Tooltip>
                  {variant.image ? (
                    <Tooltip label={detailsLabel} placement="top">
                      <button
                        type="button"
                        className="icon-button icon-button--quiet icon-button--xs comparison-grid__info-toggle"
                        aria-label={detailsLabel}
                        aria-expanded={detailsOpen}
                        aria-pressed={detailsOpen}
                        aria-controls={`comparison-details-${caseIndex}-${variantIndex}`}
                        onClick={() =>
                          setOpenDetails((current) => (current === key ? null : key))
                        }
                      >
                        <Info size={17} strokeWidth={2.2} aria-hidden="true" />
                      </button>
                    </Tooltip>
                  ) : (
                    <span data-state={variant.state}>
                      {stateLabel(variant.state, t)}
                    </span>
                  )}
                </div>
              </figcaption>
            </figure>
            );
          }),
        )}
      </div>
    </div>
  );
});
