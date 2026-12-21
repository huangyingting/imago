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
            return (
            <figure
              className="comparison-grid__cell"
              data-state={variant.state}
              key={`${item.id}:${variant.id}`}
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
                        label: reviewVariantLabel(
                          item,
                          variant,
                          locale,
                          review.blind,
                        ),
                      })}
                    >
                      <img
                        src={thumbnailUrl(
                          variant.image,
                          GRID_THUMBNAIL_SIDES[1],
                        )}
                        srcSet={thumbnailSrcSet(variant.image)}
                        sizes="(max-width: 420px) 100vw, (max-width: 720px) 50vw, 25vw"
                        alt={reviewVariantLabel(
                          item,
                          variant,
                          locale,
                          review.blind,
                        )}
                        loading="lazy"
                        decoding="async"
                        draggable={false}
                      />
                    </button>
                    {openDetails === `${item.id}:${variant.id}` && (
                      <div
                        className="comparison-grid__details"
                        id={`comparison-details-${caseIndex}-${variantIndex}`}
                        role="region"
                        aria-label={t("Show {label} details", {
                          label: reviewVariantLabel(
                            item,
                            variant,
                            locale,
                            review.blind,
                          ),
                        })}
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
                              <span key={check}>{check}</span>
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
                    label={reviewVariantLabel(
                      item,
                      variant,
                      locale,
                      review.blind,
                    )}
                    placement="top"
                  >
                    <strong tabIndex={0}>
                      {reviewVariantLabel(
                        item,
                        variant,
                        locale,
                        review.blind,
                      )}
                    </strong>
                  </Tooltip>
                  {variant.image ? (
                    <Tooltip
                      label={
                        openDetails === `${item.id}:${variant.id}`
                          ? t("Hide {label} details", {
                              label: reviewVariantLabel(
                                item,
                                variant,
                                locale,
                                review.blind,
                              ),
                            })
                          : t("Show {label} details", {
                              label: reviewVariantLabel(
                                item,
                                variant,
                                locale,
                                review.blind,
                              ),
                            })
                      }
                      placement="top"
                    >
                      <button
                        type="button"
                        className="comparison-grid__info-toggle"
                        aria-label={
                          openDetails === `${item.id}:${variant.id}`
                            ? t("Hide {label} details", {
                                label: reviewVariantLabel(
                                  item,
                                  variant,
                                  locale,
                                  review.blind,
                                ),
                              })
                            : t("Show {label} details", {
                                label: reviewVariantLabel(
                                  item,
                                  variant,
                                  locale,
                                  review.blind,
                                ),
                              })
                        }
                        aria-expanded={
                          openDetails === `${item.id}:${variant.id}`
                        }
                        aria-pressed={
                          openDetails === `${item.id}:${variant.id}`
                        }
                        aria-controls={`comparison-details-${caseIndex}-${variantIndex}`}
                        onClick={() =>
                          setOpenDetails((current) =>
                            current === `${item.id}:${variant.id}`
                              ? null
                              : `${item.id}:${variant.id}`
                          )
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
