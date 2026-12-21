import { ChevronLeft, ChevronRight, Info, X } from "lucide-react";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Tooltip } from "../../../components/Tooltip";
import { useDialogFocus, useScrollLock } from "../../../hooks/useOverlay";
import { useSwipe } from "../../../hooks/useSwipe";
import { useI18n } from "../../../i18n";
import { calculateComparisonViewerLayout } from "../../../lib/comparisonViewer";
import { isEditableTarget } from "../../../lib/keyboard";
import type { ComparisonReview, ComparisonRun } from "../../../types/api";
import {
  type ComparisonViewerMode,
  type SelectedComparisonResult,
  hasBlindOrder,
  localizedPurpose,
  orderedVariants,
  promptLabel,
  reviewVariantLabel,
  reviewVariantRole,
  variantRoleLabel,
  visibleComparisonPrompt,
} from "../domain";

export function FullscreenResult({
  selection,
  run,
  review,
  onSelect,
  onClose,
}: {
  selection: SelectedComparisonResult;
  run: ComparisonRun;
  review: ComparisonReview;
  onSelect: (selection: SelectedComparisonResult) => void;
  onClose: () => void;
}) {
  const { locale, t } = useI18n();
  const dialogRef = useRef<HTMLElement>(null);
  const layoutRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const [mode, setMode] = useState<ComparisonViewerMode>("group");
  const [promptOpen, setPromptOpen] = useState(false);
  const [workspaceSize, setWorkspaceSize] = useState(() => ({
    width: window.innerWidth,
    height: window.innerHeight,
  }));
  useScrollLock(true);
  useDialogFocus(true, onClose, dialogRef, closeRef);

  const { variant, item, caseIndex, variantIndex } = selection;
  const imageGroups = useMemo(
    () => run.cases.flatMap((groupItem, groupCaseIndex) => {
      const results = orderedVariants(groupItem, review.blind).flatMap(
        (candidate) => {
          const candidateIndex = groupItem.variants.findIndex(
            (variantItem) => variantItem.id === candidate.id,
          );
          return candidate.image
            ? [{
                variant: candidate,
                item: groupItem,
                caseIndex: groupCaseIndex,
                variantIndex: candidateIndex,
              }]
            : [];
        },
      );
      return results.length > 0
        ? [{ item: groupItem, caseIndex: groupCaseIndex, results }]
        : [];
    }),
    [review.blind, run],
  );
  const allResults = useMemo(
    () => imageGroups.flatMap((group) => group.results),
    [imageGroups],
  );
  const caseResults =
    imageGroups.find((group) => group.item.id === item.id)?.results ?? [];
  const singleIndex = allResults.findIndex(
    (result) =>
      result.item.id === item.id
      && result.variant.id === variant.id,
  );
  const groupIndex = imageGroups.findIndex(
    (group) => group.item.id === item.id,
  );
  const resultFromGroup = (targetIndex: number) => {
    const target = imageGroups[targetIndex];
    if (!target) return null;
    if (review.blind) {
      const role = reviewVariantRole(item, variant);
      if (role && target.item.review_pair) {
        const targetVariantId = role === "a"
          ? target.item.review_pair.a_variant_id
          : role === "b"
            ? target.item.review_pair.b_variant_id
            : target.item.review_pair.reference_variant_id;
        return target.results.find(
          (result) => result.variant.id === targetVariantId,
        )
          ?? target.results[0]
          ?? null;
      }
    }
    return target.results.find(
      (result) => result.variant.id === variant.id,
    )
      ?? target.results.find(
        (result) => result.variantIndex === variantIndex,
      )
      ?? target.results[0]
      ?? null;
  };
  const previousSelection = mode === "group"
    ? resultFromGroup(groupIndex - 1)
    : allResults[singleIndex - 1] ?? null;
  const nextSelection = mode === "group"
    ? resultFromGroup(groupIndex + 1)
    : allResults[singleIndex + 1] ?? null;
  const firstSelection = mode === "group"
    ? resultFromGroup(0)
    : allResults[0] ?? null;
  const lastSelection = mode === "group"
    ? resultFromGroup(imageGroups.length - 1)
    : allResults.at(-1) ?? null;
  const onPrevious = previousSelection
    ? () => onSelect(previousSelection)
    : null;
  const onNext = nextSelection
    ? () => onSelect(nextSelection)
    : null;
  const navigationPosition = mode === "group"
    ? groupIndex + 1
    : singleIndex + 1;
  const navigationTotal = mode === "group"
    ? imageGroups.length
    : allResults.length;
  const swipe = useSwipe({
    onSwipeLeft: onNext,
    onSwipeRight: onPrevious,
  });
  const visibleResults = mode === "group" ? caseResults : [selection];
  const layout = calculateComparisonViewerLayout(
    visibleResults.map((result) => ({
      id: result.variant.id,
      width: result.variant.image?.width ?? 1,
      height: result.variant.image?.height ?? 1,
    })),
    workspaceSize.width,
    workspaceSize.height,
  );
  const selectedPlacement = layout.images.find(
    (candidate) => candidate.id === variant.id,
  );
  const selectedLabel = reviewVariantLabel(
    item,
    variant,
    locale,
    review.blind,
  );
  const promptToggleLabel = promptOpen
    ? t("Hide {label} prompt", { label: selectedLabel })
    : t("Show {label} prompt", { label: selectedLabel });
  useEffect(() => {
    setPromptOpen(false);
  }, [item.id, mode, variant.id]);
  useLayoutEffect(() => {
    const node = layoutRef.current;
    if (!node) return;
    node.style.setProperty("--viewer-columns", String(layout.columns));
    node.style.setProperty("--viewer-rows", String(layout.rows));
    node.style.setProperty(
      "--viewer-stage-width",
      `${layout.stageWidth}px`,
    );
    node.style.setProperty(
      "--viewer-stage-height",
      `${layout.stageHeight}px`,
    );
    node.style.setProperty(
      "--viewer-info-size",
      `${layout.infoSize}px`,
    );
  }, [
    layout.columns,
    layout.rows,
    layout.infoSize,
    layout.stageHeight,
    layout.stageWidth,
  ]);
  useLayoutEffect(() => {
    const measure = () => {
      const bounds = layoutRef.current?.getBoundingClientRect();
      const width = bounds?.width || window.innerWidth;
      const height = bounds?.height || window.innerHeight;
      setWorkspaceSize((current) =>
        current.width === width && current.height === height
          ? current
          : { width, height }
      );
    };
    measure();
    const observer = typeof ResizeObserver === "undefined"
      ? null
      : new ResizeObserver(measure);
    if (layoutRef.current) observer?.observe(layoutRef.current);
    window.addEventListener("resize", measure);
    return () => {
      observer?.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, []);
  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (
        event.defaultPrevented
        || event.isComposing
        || event.altKey
        || event.ctrlKey
        || event.metaKey
        || isEditableTarget(event.target)
      ) {
        return;
      }
      if (
        (event.key === "ArrowLeft" || event.key === "PageUp")
        && onPrevious
      ) {
        event.preventDefault();
        onPrevious();
      } else if (
        (event.key === "ArrowRight" || event.key === "PageDown")
        && onNext
      ) {
        event.preventDefault();
        onNext();
      } else if (
        event.key === "Home"
        && navigationPosition > 1
        && firstSelection
      ) {
        event.preventDefault();
        onSelect(firstSelection);
      } else if (
        event.key === "End"
        && navigationPosition < navigationTotal
        && lastSelection
      ) {
        event.preventDefault();
        onSelect(lastSelection);
      }
    };
    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [
    firstSelection,
    lastSelection,
    navigationPosition,
    navigationTotal,
    onNext,
    onPrevious,
    onSelect,
  ]);

  if (!variant.image) return null;
  const stepButton = (
    direction: "previous" | "next",
    className: string,
  ) => {
    const previous = direction === "previous";
    const label = mode === "group"
      ? previous
        ? t("Previous group")
        : t("Next group")
      : previous
        ? t("Previous image")
        : t("Next image");
    const action = previous ? onPrevious : onNext;
    return (
      <button
        type="button"
        className={`icon-button ${className}`}
        aria-label={label}
        onClick={() => action?.()}
        disabled={!action}
      >
        {previous ? (
          <ChevronLeft size={22} aria-hidden="true" />
        ) : (
          <ChevronRight size={22} aria-hidden="true" />
        )}
      </button>
    );
  };
  return createPortal(
    <div className="comparison-image-viewer">
      <section
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="comparison-image-title"
        aria-describedby={promptOpen ? "comparison-image-prompt" : undefined}
        aria-keyshortcuts="ArrowLeft ArrowRight PageUp PageDown Home End Escape"
        data-view-mode={mode}
        data-layout={`${layout.columns}x${layout.rows}`}
      >
        <div
          ref={layoutRef}
          className="comparison-image-viewer__layout"
          data-view-mode={mode}
          data-info-position={layout.infoPosition}
          data-stage-fill-axis={layout.stageFillAxis}
          data-uniform-aspect-ratio={layout.uniformAspectRatio}
          {...swipe}
        >
          <div className="comparison-image-viewer__stage">
            {visibleResults.map((result) => {
              const selected = result.variant.id === variant.id;
              const placement = layout.images.find(
                (candidate) => candidate.id === result.variant.id,
              );
              return (
                <button
                  type="button"
                  className={`comparison-image-viewer__tile ${
                    selected ? "is-selected" : ""
                  }`}
                  aria-pressed={selected}
                  aria-label={t("Show {label} details", {
                    label: reviewVariantLabel(
                      result.item,
                      result.variant,
                      locale,
                      review.blind,
                    ),
                  })}
                  onClick={() => {
                    if (mode === "group") onSelect(result);
                  }}
                  key={result.variant.id}
                  style={{
                    gridColumn: placement?.column,
                    gridRow: placement?.row,
                  }}
                >
                  <span className="comparison-image-viewer__media">
                    <img
                      src={result.variant.image!.urls.image}
                      alt={reviewVariantLabel(
                        result.item,
                        result.variant,
                        locale,
                        review.blind,
                      )}
                      width={result.variant.image!.width}
                      height={result.variant.image!.height}
                      decoding="async"
                      draggable={false}
                    />
                  </span>
                </button>
              );
            })}
            {promptOpen && (
              <section
                className="comparison-image-viewer__prompt-overlay"
                id="comparison-image-prompt-overlay"
                role="region"
                aria-label={t("Prompt for {label}", { label: selectedLabel })}
                style={{
                  gridColumn: selectedPlacement?.column,
                  gridRow: selectedPlacement?.row,
                }}
              >
                <p
                  id="comparison-image-prompt"
                  className="comparison-image-viewer__prompt"
                  lang={item.prompt.language === "zh" ? "zh-CN" : "en"}
                >
                  {visibleComparisonPrompt(item, variant, review.blind)}
                </p>
              </section>
            )}
            <Tooltip label={promptToggleLabel} placement="left">
              <button
                type="button"
                className="comparison-image-viewer__prompt-toggle"
                aria-label={promptToggleLabel}
                aria-expanded={promptOpen}
                aria-pressed={promptOpen}
                aria-controls="comparison-image-prompt-overlay"
                onClick={() => setPromptOpen((current) => !current)}
                style={{
                  gridColumn: selectedPlacement?.column,
                  gridRow: selectedPlacement?.row,
                }}
              >
                <Info size={18} strokeWidth={2.2} aria-hidden="true" />
              </button>
            </Tooltip>
          </div>
          <aside className="comparison-image-viewer__info">
            <header className="comparison-image-viewer__controls">
              <div className="comparison-image-viewer__title">
                <span className="comparison-image-viewer__index">
                  {navigationPosition} / {navigationTotal}
                </span>
                <h2 id="comparison-image-title">
                  {reviewVariantLabel(item, variant, locale, review.blind)}
                </h2>
              </div>
              {caseResults.length > 1 && (
                <div
                  className="comparison-image-viewer__mode-switch"
                  role="group"
                  aria-label={t("Viewer mode")}
                >
                  <button
                    type="button"
                    className={`button button--small ${
                      mode === "single"
                        ? "button--primary"
                        : "button--secondary"
                    }`}
                    aria-pressed={mode === "single"}
                    onClick={() => setMode("single")}
                  >
                    {t("Single image")}
                  </button>
                  <button
                    type="button"
                    className={`button button--small ${
                      mode === "group"
                        ? "button--primary"
                        : "button--secondary"
                    }`}
                    aria-pressed={mode === "group"}
                    onClick={() => setMode("group")}
                  >
                    {t("Image group")}
                  </button>
                </div>
              )}
              <div className="comparison-image-viewer__controls-actions">
                <div className="comparison-image-viewer__paging">
                  {navigationTotal > 1 &&
                    stepButton(
                      "previous",
                      "comparison-image-viewer__control-step",
                    )}
                  {navigationTotal > 1 &&
                    stepButton(
                      "next",
                      "comparison-image-viewer__control-step",
                    )}
                </div>
                <button
                  ref={closeRef}
                  type="button"
                  className="icon-button comparison-image-viewer__close"
                  aria-label={t("Close image detail")}
                  onClick={onClose}
                >
                  <X size={18} aria-hidden="true" />
                </button>
              </div>
            </header>
            <div className="comparison-image-viewer__content">
              <div className="comparison-image-viewer__meta">
                <span>{String(caseIndex + 1).padStart(2, "0")}</span>
                <span>{promptLabel(item.prompt, locale)}</span>
                {item.trigger && !(review.blind && hasBlindOrder(item)) && (
                  <span>{item.trigger}</span>
                )}
                <span>
                  {review.blind && hasBlindOrder(item)
                    ? t("Blind comparison")
                    : variantRoleLabel(run, variant, variantIndex, t)}
                </span>
                <span>{item.sampler}/{item.scheduler}</span>
                <span>
                  {variant.image.width} × {variant.image.height}
                </span>
              </div>
              {localizedPurpose(item, locale) && (
                <p className="comparison-image-viewer__purpose">
                  <strong>{t("Purpose")}: </strong>
                  {localizedPurpose(item, locale)}
                </p>
              )}
              {(item.checks ?? item.prompt.checks).length > 0 && (
                <div className="comparison-image-viewer__checks">
                  <strong>{t("Checks")}</strong>
                  {(item.checks ?? item.prompt.checks).map((check) => (
                    <span key={check}>{check}</span>
                  ))}
                </div>
              )}
            </div>
          </aside>
        </div>
      </section>
    </div>,
    document.body,
  );
}
