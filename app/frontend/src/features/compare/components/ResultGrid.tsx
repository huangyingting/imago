import { CircleAlert, Image as ImageIcon, Info, LoaderCircle } from "lucide-react";
import { memo, useEffect, useState } from "react";
import { Tooltip } from "../../../components/ui/Tooltip";
import { Chip, IconButton } from "../../../components/ui";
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
        className="comparison-grid grid grid-cols-4 min-w-0 m-0 p-0 gap-0 max-tablet:grid-cols-2 max-mobile:grid-cols-1"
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
              className="comparison-grid__cell flex flex-col min-w-0 m-0 p-0 bg-surface border-0 rounded-none [contain:layout_paint_style]"
              data-state={variant.state}
              key={key}
            >
              <div className="comparison-grid__media">
                {variant.image ? (
                  <>
                    <button
                      type="button"
                      className="comparison-grid__image focus-visible:outline-2 focus-visible:outline-accent focus-visible:-outline-offset-2 size-full grid p-0 bg-media border-0 rounded-none cursor-pointer focus-visible:relative focus-visible:z-1"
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
                        className="comparison-grid__details absolute inset-0 z-2 grid place-content-center justify-items-center overflow-hidden text-media-ink text-center border-0 rounded-none backdrop-blur-[8px]"
                        id={`comparison-details-${caseIndex}-${variantIndex}`}
                        role="region"
                        aria-label={t("Show {label} details", { label })}
                      >
                        <strong className="text-2xs leading-[1.35]">
                          {String(caseIndex + 1).padStart(2, "0")}
                          {" · "}
                          {promptLabel(item.prompt, locale)}
                        </strong>
                        <div className="flex justify-center gap-y-1 gap-x-[9px] flex-wrap font-mono text-2xs text-media-ink/72">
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
                          <p className="comparison-grid__purpose overflow-hidden text-2xs leading-[1.45] whitespace-pre-wrap m-0 font-semibold">
                            {localizedPurpose(item, locale)}
                          </p>
                        )}
                        {(item.checks ?? item.prompt.checks).length > 0 && (
                          <div className="comparison-grid__checks flex gap-[3px] flex-wrap justify-center gap-y-1 gap-x-[9px] font-mono text-2xs">
                            {(item.checks ?? item.prompt.checks).map((check) => (
                              <Chip as="span" key={check} size="sm" className="py-0.5 px-1 border-0 text-inherit bg-media-ink/12 cursor-default">
                                {checkLabel(check, locale)}
                              </Chip>
                            ))}
                          </div>
                        )}
                        <p className="overflow-hidden text-2xs leading-[1.45] whitespace-pre-wrap" lang={item.prompt.language === "zh" ? "zh-CN" : "en"}>
                          {visibleComparisonPrompt(item, variant, review.blind)}
                        </p>
                      </div>
                    )}
                  </>
                ) : (
                  <div
                    className="comparison-grid__pending size-full grid place-items-center content-center gap-2 p-5 text-muted text-center data-[state=failed]:text-hot data-[state=missing]:text-hot"
                    data-state={variant.state}
                  >
                    {variant.state === "failed" || variant.state === "missing" ? (
                      <CircleAlert size={24} aria-hidden="true" />
                    ) : variant.state === "running" ? (
                      <LoaderCircle className="spin" size={24} aria-hidden="true" />
                    ) : (
                      <ImageIcon size={24} aria-hidden="true" />
                    )}
                    <span className="max-w-[28ch] text-xs wrap-anywhere">
                      {variant.job?.error
                        || (variant.state === "queued"
                          ? t("Waiting for a slot")
                          : stateLabel(variant.state, t))}
                    </span>
                  </div>
                )}
              </div>

              <figcaption className="comparison-grid__caption grid min-w-0 min-h-[31px] py-[7px] px-2 overflow-hidden text-ink bg-surface border-b border-b-line">
                <div className="comparison-grid__variant flex items-center justify-between gap-2 min-w-0 text-2xs leading-[1.25]">
                  <Tooltip
                    label={label}
                    placement="top"
                  >
                    <strong className="u-truncate" tabIndex={0}>
                      {label}
                    </strong>
                  </Tooltip>
                  {variant.image ? (
                    <IconButton
                      variant="quiet"
                      size="xs"
                      className={`comparison-grid__info-toggle focus-visible:outline-accent focus-visible:outline-offset-2 size-5 flex-none ${
                        detailsOpen
                          ? "text-accent-contrast"
                          : "text-muted hover:text-accent hover:bg-transparent hover:border-transparent"
                      }`}
                      tooltipPlacement="top"
                      label={detailsLabel}
                      aria-expanded={detailsOpen}
                      aria-pressed={detailsOpen}
                      aria-controls={`comparison-details-${caseIndex}-${variantIndex}`}
                      onClick={() =>
                        setOpenDetails((current) => (current === key ? null : key))
                      }
                    >
                      <Info
                        size={17}
                        strokeWidth={2.2}
                        className={detailsOpen ? "fill-accent" : undefined}
                        aria-hidden="true"
                      />
                    </IconButton>
                  ) : (
                    <span className="flex-none text-muted text-2xs font-semibold data-[state=succeeded]:text-teal data-[state=failed]:text-hot data-[state=missing]:text-hot" data-state={variant.state}>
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
