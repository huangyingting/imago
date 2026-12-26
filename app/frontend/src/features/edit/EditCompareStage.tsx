import {
  Columns2,
  Download,
  ExternalLink,
  Image as ImageIcon,
  Info,
  LoaderCircle,
  PanelLeft,
  ScanFace,
  Sparkles,
  Trash2,
  Wand2,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import type {
  MouseEvent as ReactMouseEvent,
  PointerEvent as ReactPointerEvent,
} from "react";

import { ImageQualityNotice } from "../../components/ImageQualityNotice";
import { Select, type SelectOption } from "../../components/Select";
import { Tooltip } from "../../components/Tooltip";
import { Badge, IconButton, ZoomHud } from "../../components/ui";
import { useZoomPan, type ZoomPoint } from "../../hooks/useZoomPan";
import { serviceLabel, useI18n } from "../../i18n";
import type {
  ComposerOptions,
  EditSession,
  EditSessionTurn,
  ImageRecord,
} from "../../types/api";
import {
  referenceFullUrl,
  referenceThumbnailUrl,
} from "../../lib/images";
import { isActiveState } from "../../lib/jobs";

type CompareTarget = "original" | "parent";

interface EditCompareStageProps {
  session: EditSession;
  turns: EditSessionTurn[];
  selectedTurnId: string | null;
  onSelectTurn: (turnId: string | null) => void;
  sessionCount: number;
  sidebarOpen: boolean;
  onToggleSidebar: () => void;
  finishPresets: ComposerOptions["enhancement"]["presets"];
  promotePreset: string;
  onPromotePresetChange: (preset: string) => void;
  promoting: boolean;
  onPromoteTurn: (turn: EditSessionTurn) => void;
  deletingTurn?: boolean;
  onDeleteTurn?: (turn: EditSessionTurn) => void;
  onOpenRedraw: (image: ImageRecord, initialPrompt?: string) => void;
  onOpenGallery: (outputPath: string) => void;
  onSendToWorkflow?: (imageId: string) => void;
}

export function EditCompareStage({
  session,
  turns,
  selectedTurnId,
  onSelectTurn,
  sessionCount,
  sidebarOpen,
  onToggleSidebar,
  finishPresets,
  promotePreset,
  onPromotePresetChange,
  promoting,
  onPromoteTurn,
  deletingTurn = false,
  onDeleteTurn,
  onOpenRedraw,
  onOpenGallery,
  onSendToWorkflow,
}: EditCompareStageProps) {
  const { locale, t } = useI18n();
  const [compareMode, setCompareMode] = useState(false);
  const [compareTarget, setCompareTarget] = useState<CompareTarget>("original");
  const [splitPercent, setSplitPercent] = useState(50);
  const [promoteOpen, setPromoteOpen] = useState(false);
  const [confirmDeleteTurn, setConfirmDeleteTurn] = useState(false);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const promoteRef = useRef<HTMLDivElement | null>(null);
  const draggingSplitRef = useRef(false);
  const panDragRef = useRef<{
    pointerId: number;
    x: number;
    y: number;
    panStart: ZoomPoint;
  } | null>(null);

  const selectedTurn = selectedTurnId
    ? turns.find((item) => item.id === selectedTurnId) ?? null
    : null;
  const parentTurn =
    selectedTurn?.parent_turn_id
      ? turns.find((item) => item.id === selectedTurn.parent_turn_id) ?? null
      : null;

  const activeOutput = selectedTurn?.outputs[0];
  const latestPromoted =
    selectedTurn?.promoted_jobs?.[selectedTurn.promoted_jobs.length - 1] ?? null;
  const promotedOutput =
    latestPromoted?.state === "succeeded" ? latestPromoted.outputs[0] : undefined;

  const afterUrl =
    promotedOutput?.image?.urls.image ??
    activeOutput?.image?.urls.image ??
    (selectedTurn?.result_reference_id
      ? referenceFullUrl(selectedTurn.result_reference_id)
      : referenceFullUrl(session.source_reference_id));

  const originalUrl = referenceFullUrl(session.source_reference_id);
  const parentUrl =
    parentTurn?.outputs[0]?.image?.urls.image ??
    (parentTurn?.result_reference_id
      ? referenceFullUrl(parentTurn.result_reference_id)
      : originalUrl);

  const beforeUrl =
    compareTarget === "parent" && parentTurn ? parentUrl : originalUrl;
  const canCompare =
    Boolean(selectedTurn) &&
    selectedTurn?.state === "succeeded" &&
    Boolean(activeOutput?.image?.urls.image || selectedTurn?.result_reference_id);

  useEffect(() => {
    if (!canCompare && compareMode) {
      setCompareMode(false);
    }
  }, [canCompare, compareMode]);

  useEffect(() => {
    if (!parentTurn && compareTarget === "parent") {
      setCompareTarget("original");
    }
  }, [parentTurn, compareTarget]);

  useEffect(() => {
    setPromoteOpen(false);
    setConfirmDeleteTurn(false);
  }, [selectedTurnId, session.id]);

  useEffect(() => {
    if (!promoteOpen) return;
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target as Node | null;
      if (!target) return;
      if (promoteRef.current?.contains(target)) return;
      if (target instanceof Element && target.closest(".select__menu")) return;
      setPromoteOpen(false);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setPromoteOpen(false);
      }
    };
    window.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [promoteOpen]);

  const compareTargetOptions = useMemo<SelectOption[]>(
    () => [
      { value: "original", label: t("vs Original") },
      ...(parentTurn
        ? [
            {
              value: "parent",
              label: t("vs Turn #{index}", { index: parentTurn.index }),
            },
          ]
        : []),
    ],
    [parentTurn, t],
  );

  const promotePresetOptions = useMemo<SelectOption[]>(
    () => [
      { value: "default", label: t("Default 4K") },
      ...finishPresets.map((preset) => ({
        value: preset.id,
        label: serviceLabel(preset.label, locale, t),
      })),
    ],
    [finishPresets, locale, t],
  );

  const baseInfoNote = session.base_recovered
    ? {
        shortLabel: t("Base canvas"),
        detail: t(
          "Recovered the pre-upscale base canvas ({baseW}×{baseH}) from your 4K output ({origW}×{origH}) so edits stay fast and sharp.",
          {
            baseW: session.source_width ?? "?",
            baseH: session.source_height ?? "?",
            origW: session.original_width ?? "?",
            origH: session.original_height ?? "?",
          },
        ),
      }
    : session.source_downscaled
      ? {
          shortLabel: t("Scaled input"),
          detail: t(
            "Scaled 4K input ({origW}×{origH}) down to a fast {baseW}×{baseH} working canvas. Finish in 4K once your edits look right.",
            {
              baseW: session.source_width ?? "?",
              baseH: session.source_height ?? "?",
              origW: session.original_width ?? "?",
              origH: session.original_height ?? "?",
            },
          ),
        }
      : null;

  const updateSplitFromClientX = (clientX: number) => {
    const rect = stageRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplitPercent(Math.max(2, Math.min(98, Math.round(pct))));
  };

  const isRunning = selectedTurn ? isActiveState(selectedTurn.state) : false;
  const canPromote =
    Boolean(selectedTurn) &&
    selectedTurn?.state === "succeeded" &&
    selectedTurn.draft &&
    Boolean(selectedTurn.job_id) &&
    latestPromoted?.state !== "queued" &&
    latestPromoted?.state !== "running";
  const activeImageRecord =
    promotedOutput?.image ?? activeOutput?.image ?? null;

  const isStageHudTarget = (target: EventTarget | null) =>
    target instanceof Element &&
    Boolean(target.closest('[data-zoom-hud="true"], input, button, a, select'));

  const naturalWidth =
    activeImageRecord?.width ?? session.source_width ?? 0;
  const naturalHeight =
    activeImageRecord?.height ?? session.source_height ?? 0;

  const {
    scale,
    animatedZoom,
    setAnimatedZoom,
    dragging: panDragging,
    setDragging: setPanDragging,
    isZoomed,
    zoomPercent,
    transformStyle,
    panRef,
    zoomIn,
    zoomOut,
    resetZoom,
    toggleActualSize,
    toggleQuickZoom,
    panBy,
  } = useZoomPan({
    containerRef: stageRef,
    naturalWidth,
    naturalHeight,
    resetKey: `${session.id}:${selectedTurnId ?? "source"}:${afterUrl}`,
    disabled: isRunning,
    ignoreTarget: isStageHudTarget,
  });

  const handleCanvasPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (isRunning || isStageHudTarget(event.target)) return;
    if (event.pointerType === "mouse" && event.button !== 0) return;

    const targetEl = event.target instanceof Element ? event.target : null;
    const hitDivider = Boolean(targetEl?.closest('[data-compare-handle="true"]'));

    if (compareMode && canCompare && (hitDivider || !isZoomed)) {
      draggingSplitRef.current = true;
      updateSplitFromClientX(event.clientX);
      return;
    }

    if (isZoomed) {
      panDragRef.current = {
        pointerId: event.pointerId,
        x: event.clientX,
        y: event.clientY,
        panStart: { ...panRef.current },
      };
      setPanDragging(true);
      setAnimatedZoom(false);
      try {
        event.currentTarget.setPointerCapture(event.pointerId);
      } catch {
        // Synthetic test events may not have a capturable pointer.
      }
    }
  };

  const handleCanvasPointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (draggingSplitRef.current && compareMode) {
      updateSplitFromClientX(event.clientX);
      return;
    }
    const drag = panDragRef.current;
    if (drag && drag.pointerId === event.pointerId) {
      panBy(drag.panStart, event.clientX - drag.x, event.clientY - drag.y);
    }
  };

  const handleCanvasPointerEnd = (event: ReactPointerEvent<HTMLDivElement>) => {
    draggingSplitRef.current = false;
    if (panDragRef.current?.pointerId === event.pointerId) {
      panDragRef.current = null;
      setPanDragging(false);
      try {
        if (event.currentTarget.hasPointerCapture?.(event.pointerId)) {
          event.currentTarget.releasePointerCapture(event.pointerId);
        }
      } catch {
        // Ignore capture release errors on detached pointers.
      }
    }
  };

  const handleCanvasDoubleClick = (event: ReactMouseEvent<HTMLDivElement>) => {
    if (isRunning || isStageHudTarget(event.target)) return;
    toggleQuickZoom({ x: event.clientX, y: event.clientY });
  };

  const showPromoteAction = Boolean(
    selectedTurn && (canPromote || promotedOutput || latestPromoted),
  );
  const promoteBusy =
    promoting ||
    latestPromoted?.state === "queued" ||
    latestPromoted?.state === "running";
  const promoteFailed = latestPromoted?.state === "failed" && !promotedOutput;
  const promoteAriaLabel = promotedOutput
    ? t("4K Ready")
    : promoting
      ? t("Queueing 4K…")
      : latestPromoted?.state === "running"
        ? t("4K Upscaling…")
        : latestPromoted?.state === "queued"
          ? t("4K Queued")
          : promoteFailed
            ? t("4K Failed")
            : t("Finish 4K");
  const promoteTooltipLabel = promotedOutput
    ? t("4K final image is ready.")
    : promoteBusy
      ? promoteAriaLabel
      : t("Happy with this edit? Finish this turn in 4K.");
  const hasPrimaryRightControls = showPromoteAction || canCompare;

  return (
    <div className="surface-panel flex flex-col gap-2 min-w-0 min-h-0 py-2.5 px-3 overflow-hidden max-desktop:overflow-visible">
      <div className="relative flex flex-none items-center justify-between gap-2 h-8 min-h-8 flex-nowrap max-desktop:h-auto max-desktop:min-h-8 max-desktop:flex-wrap max-desktop:gap-y-1.5 [&_.icon-button]:relative [&_.icon-button]:size-[30px] [&_.icon-button]:flex-none">
        <div className="surface-row surface-row--tight flex-auto gap-[5px] flex-nowrap overflow-hidden">
          <IconButton
            size="sm"
            variant="soft"
            active={sidebarOpen}
            className="edit-stage__sessions-btn"
            label={t("Toggle sessions")}
            aria-expanded={sidebarOpen}
            onClick={onToggleSidebar}
          >
            <PanelLeft size={15} aria-hidden="true" />
            {sessionCount > 0 && (
              <span className="-top-[3px] -right-[3px] absolute inline-flex items-center justify-center min-w-[15px] h-3.5 py-0 px-[3px] rounded-full bg-accent-fill text-accent-contrast shadow-[0_0_0_1.5px_var(--panel-surface)] font-mono text-3xs font-semibold leading-none tracking-[-0.02em] pointer-events-none">{sessionCount}</span>
            )}
          </IconButton>
          <span className="u-truncate text-xs font-semibold">
            {selectedTurn
              ? t("Turn #{index}", { index: selectedTurn.index })
              : t("Original photo")}
          </span>
          {selectedTurn && (
            <span className="u-mono-meta whitespace-nowrap flex-none">
              {selectedTurn.reference_resolution}px
            </span>
          )}
          {!selectedTurn && session.source_width && session.source_height && (
            <span className="u-mono-meta whitespace-nowrap flex-none">
              {session.source_width}×{session.source_height}
            </span>
          )}
          {baseInfoNote && (
            <IconButton
              size="xs"
              round
              tooltip={baseInfoNote.detail}
              tooltipOpenOnClick
              label={`${baseInfoNote.shortLabel}: ${baseInfoNote.detail}`}
              className="size-[26px] flex-none border-[color-mix(in_srgb,var(--accent-fill)_35%,var(--line))] bg-[color-mix(in_srgb,var(--accent-fill)_10%,var(--surface))] text-accent-ink hover:border-accent-fill"
            >
              <Info size={14} aria-hidden="true" />
            </IconButton>
          )}
          {session.source_quality && (
            <ImageQualityNotice badge iconOnly quality={session.source_quality} />
          )}
        </div>

        <div className="surface-row surface-row--tight flex-none flex-nowrap justify-end gap-1 max-desktop:w-full max-desktop:flex-wrap max-desktop:justify-start max-desktop:gap-[5px]">
          {showPromoteAction && selectedTurn && (
            <div className="relative" ref={promoteRef}>
              <IconButton
                variant="soft"
                active={promoteOpen}
                tooltip={promoteTooltipLabel}
                label={promoteAriaLabel}
                className={
                  promotedOutput
                    ? "is-ready border-[color-mix(in_srgb,var(--teal)_45%,var(--line))] bg-teal-soft text-teal"
                    : promoteFailed
                      ? "is-error border-[color-mix(in_srgb,var(--hot)_45%,var(--line))] bg-hot-soft text-hot"
                      : "is-accent"
                }
                aria-expanded={promoteOpen}
                aria-haspopup="dialog"
                disabled={promoting}
                onClick={() => setPromoteOpen((prev) => !prev)}
              >
                {promoteBusy ? (
                  <LoaderCircle size={15} className="spin" aria-hidden="true" />
                ) : (
                  <Sparkles size={15} aria-hidden="true" />
                )}
                <span
                  className={`-top-[3px] -right-[3px] absolute inline-flex items-center justify-center min-w-[15px] h-3.5 py-0 px-[3px] rounded-full shadow-[0_0_0_1.5px_var(--panel-surface)] font-mono text-3xs font-semibold leading-none tracking-[-0.02em] pointer-events-none ${
                    promotedOutput
                      ? "bg-teal text-accent-contrast"
                      : promoteFailed
                        ? "bg-hot text-hot-contrast"
                        : "bg-accent-fill text-accent-contrast"
                  }`}
                >
                  4K
                </span>
              </IconButton>

              {promoteOpen && (
                <div
                  className="popover-menu top-[calc(100%_+_6px)] right-0 max-desktop:left-0 max-desktop:right-auto gap-2.5 w-[min(296px,_calc(100vw_-_32px))] p-3"
                  role="dialog"
                  aria-label={t("Finish in 4K")}
                >
                  {promotedOutput ? (
                    <>
                      <p className="edit-stage__promote-note flex items-start gap-[7px] m-0 text-xs text-ink-soft leading-[1.45]">
                        <Sparkles className="flex-none mt-0.5 text-accent-ink" size={14} aria-hidden="true" />
                        <span>{t("4K final image is ready.")}</span>
                      </p>
                      <div className="surface-row edit-stage__promote-popover-row">
                        <button
                          type="button"
                          className="button button--primary button--small"
                          onClick={() => {
                            setPromoteOpen(false);
                            onOpenGallery(promotedOutput.path);
                          }}
                        >
                          {t("Open 4K in Gallery")}
                        </button>
                      </div>
                      {canPromote && (
                        <div className="flex flex-col gap-2 pt-2.5 border-t border-t-line">
                          <Select
                            compact
                            ariaLabel={t("Refinish pipeline")}
                            value={promotePreset}
                            disabled={promoting}
                            options={promotePresetOptions}
                            onChange={onPromotePresetChange}
                          />
                          <button
                            type="button"
                            className="button button--secondary button--small"
                            disabled={promoting}
                            onClick={() => {
                              setPromoteOpen(false);
                              onPromoteTurn(selectedTurn);
                            }}
                          >
                            {t("Re-upscale")}
                          </button>
                        </div>
                      )}
                    </>
                  ) : (
                    <>
                      <p className="edit-stage__promote-note flex items-start gap-[7px] m-0 text-xs text-ink-soft leading-[1.45]">
                        <Sparkles className="flex-none mt-0.5 text-accent-ink" size={14} aria-hidden="true" />
                        <span>
                          {t("Happy with this edit? Finish this turn in 4K.")}
                        </span>
                      </p>
                      <Select
                        compact
                        ariaLabel={t("Refinish pipeline")}
                        value={promotePreset}
                        disabled={promoting}
                        options={promotePresetOptions}
                        onChange={onPromotePresetChange}
                      />
                      <button
                        type="button"
                        className="button button--primary button--small w-full justify-center"
                        disabled={promoting || !canPromote}
                        onClick={() => {
                          setPromoteOpen(false);
                          onPromoteTurn(selectedTurn);
                        }}
                      >
                        {promoteBusy ? (
                          <LoaderCircle
                            size={14}
                            className="spin"
                            aria-hidden="true"
                          />
                        ) : (
                          <Sparkles size={14} aria-hidden="true" />
                        )}
                        <span>
                          {promoteBusy ? promoteAriaLabel : t("Finish in 4K")}
                        </span>
                      </button>
                    </>
                  )}
                </div>
              )}
            </div>
          )}

          {canCompare && (
            <div className="surface-row surface-row--tight gap-[5px]">
              <IconButton
                active={compareMode}
                label={t("Compare")}
                aria-pressed={compareMode}
                onClick={() => setCompareMode((prev) => !prev)}
              >
                <Columns2 size={15} aria-hidden="true" />
              </IconButton>
              {compareMode && parentTurn && (
                <Select
                  compact
                  className="min-w-[108px] max-w-[148px]"
                  ariaLabel={t("Compare against")}
                  value={compareTarget}
                  options={compareTargetOptions}
                  onChange={(next) => setCompareTarget(next as CompareTarget)}
                />
              )}
            </div>
          )}

          {hasPrimaryRightControls && (
            <span className="w-px h-4 my-0 mx-0.5 bg-line flex-none" aria-hidden="true" />
          )}

          {activeImageRecord && onSendToWorkflow && (
            <IconButton
              label={t("Use in Template")}
              onClick={() => onSendToWorkflow(activeImageRecord.id)}
            >
              <Wand2 size={15} aria-hidden="true" />
            </IconButton>
          )}

          {activeImageRecord && (
            <IconButton
              label={t("Region redraw")}
              onClick={() =>
                onOpenRedraw(activeImageRecord, selectedTurn?.instruction)
              }
            >
              <ScanFace size={15} aria-hidden="true" />
            </IconButton>
          )}

          {(promotedOutput ?? activeOutput) && (
            <IconButton
              label={t("Open in Gallery")}
              onClick={() =>
                onOpenGallery((promotedOutput ?? activeOutput)!.path)
              }
            >
              <ExternalLink size={15} aria-hidden="true" />
            </IconButton>
          )}

          <Tooltip label={t("Download image")} placement="bottom">
            <a
              className="icon-button"
              href={afterUrl}
              download
              aria-label={t("Download image")}
            >
              <Download size={15} aria-hidden="true" />
            </a>
          </Tooltip>

          {selectedTurn && onDeleteTurn && (
            confirmDeleteTurn ? (
              <button
                type="button"
                className="button button--danger button--small edit-stage__delete-confirm h-7 py-0 px-2 text-2xs"
                disabled={deletingTurn}
                onBlur={() => setConfirmDeleteTurn(false)}
                onClick={() => {
                  setConfirmDeleteTurn(false);
                  onDeleteTurn(selectedTurn);
                }}
              >
                {t("Delete")}
              </button>
            ) : (
              <IconButton
                variant="danger"
                className="edit-stage__delete-btn"
                label={t("Delete turn")}
                disabled={deletingTurn}
                onClick={() => setConfirmDeleteTurn(true)}
              >
                <Trash2 size={15} aria-hidden="true" />
              </IconButton>
            )
          )}
        </div>
      </div>

      <div
        ref={stageRef}
        className={`media-stage relative flex flex-1 items-center justify-center min-h-0 rounded-md border border-line bg-[color-mix(in_srgb,var(--surface)_70%,var(--paper-sunk))] overflow-hidden select-none data-[zoomed=true]:cursor-grab data-[zoomed=true]:touch-none data-[dragging=true]:cursor-grabbing max-desktop:flex-none max-desktop:min-h-[280px] max-desktop:max-h-[56vh] ${compareMode ? "is-comparing" : ""}`.trim()}
        data-zoomed={isZoomed ? "true" : "false"}
        data-dragging={panDragging ? "true" : "false"}
        onPointerDown={handleCanvasPointerDown}
        onPointerMove={handleCanvasPointerMove}
        onPointerUp={handleCanvasPointerEnd}
        onPointerCancel={handleCanvasPointerEnd}
        onPointerLeave={() => {
          draggingSplitRef.current = false;
        }}
        onDoubleClick={handleCanvasDoubleClick}
      >
        {isRunning ? (
          <div className="size-full relative flex items-center justify-center">
            <img
              className="max-w-full max-h-full object-contain blur-[4px] brightness-[0.65] max-desktop:max-h-[56vh]"
              src={beforeUrl}
              alt={t("Source photo")}
            />
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 p-5 bg-media-control text-media-ink text-center">
              <LoaderCircle size={26} className="spin" aria-hidden="true" />
              <strong>
                {selectedTurn?.state === "running"
                  ? t("Applying edit at {res}px…", {
                      res: selectedTurn.reference_resolution,
                    })
                  : t("Queued for editing…")}
              </strong>
              <p className="max-w-[420px] m-0 text-sm opacity-[0.92]">{selectedTurn?.instruction}</p>
            </div>
          </div>
        ) : compareMode && canCompare ? (
          <div className="relative inline-grid place-items-center max-w-full max-h-full touch-none overflow-hidden cursor-ew-resize data-[zoomed=true]:cursor-grab max-desktop:max-h-[56vh]" data-zoomed={isZoomed ? "true" : "false"}>
            <div
              className={`[grid-area:1/1] origin-center will-change-transform size-full flex items-center justify-center ${animatedZoom ? "transition-transform duration-med ease-out-expo" : ""}`.trim()}
              style={transformStyle}
            >
              <img
                className="[grid-area:1/1] block max-w-full max-h-full object-contain pointer-events-none max-desktop:max-h-[56vh]"
                src={afterUrl}
                alt={t("Edited result")}
                draggable={false}
              />
            </div>
            <div
              className="[grid-area:1/1] size-full flex items-center justify-center pointer-events-none"
              style={{ clipPath: `inset(0 ${100 - splitPercent}% 0 0)` }}
            >
              <div
                className={`origin-center will-change-transform size-full flex items-center justify-center ${animatedZoom ? "transition-transform duration-med ease-out-expo" : ""}`.trim()}
                style={transformStyle}
              >
                <img
                  className="[grid-area:1/1] block max-w-full max-h-full object-contain pointer-events-none max-desktop:max-h-[56vh]"
                  src={beforeUrl}
                  alt={t("Before edit")}
                  draggable={false}
                />
              </div>
            </div>
            <div
              className="top-0 bottom-0 absolute w-0.5 -translate-x-px bg-media-ink shadow-media pointer-events-auto cursor-ew-resize z-3"
              data-compare-handle="true"
              style={{ left: `${splitPercent}%` }}
            >
              <span className="top-[50%] left-[50%] -translate-x-1/2 -translate-y-1/2 size-7 absolute rounded-full border-2 border-media-control bg-media-ink shadow-media cursor-ew-resize" data-compare-handle="true" />
            </div>
            <Badge tone="overlay" className="top-2.5 absolute pointer-events-none left-2.5">
              {compareTarget === "parent" && parentTurn
                ? t("Turn #{index}", { index: parentTurn.index })
                : t("Original image")}
            </Badge>
            <Badge tone="overlay" className="top-2.5 absolute pointer-events-none right-2.5">
              {promotedOutput
                ? t("Turn #{index} · 4K", { index: selectedTurn?.index ?? 0 })
                : t("Turn #{index}", { index: selectedTurn?.index ?? 0 })}
            </Badge>
            <input
              type="range"
              min={2}
              max={98}
              value={splitPercent}
              aria-label={t("Before and after split position")}
              className="absolute inset-x-3 bottom-2.5 top-auto w-[calc(100%_-_24px)] accent-accent-fill cursor-ew-resize"
              onChange={(event) => setSplitPercent(Number(event.target.value))}
            />
          </div>
        ) : (
          <div
            className={`origin-center will-change-transform size-full flex items-center justify-center ${animatedZoom ? "transition-transform duration-med ease-out-expo" : ""}`.trim()}
            style={transformStyle}
          >
            <img
              className="block max-w-full max-h-full object-contain max-desktop:max-h-[56vh]"
              src={afterUrl}
              alt={selectedTurn ? selectedTurn.instruction : session.title}
              draggable={false}
            />
          </div>
        )}

        {!isRunning && (
          <ZoomHud
            className={`left-[50%] -translate-x-1/2 absolute z-4 ${compareMode ? "bottom-[42px]" : "bottom-3"}`}
            zoomPercent={`${zoomPercent}%`}
            isZoomed={isZoomed}
            canZoomOut={scale > 1.01}
            onZoomOut={zoomOut}
            onZoomIn={zoomIn}
            onActualSize={() => toggleActualSize()}
            onResetZoom={resetZoom}
            ariaLabel={t("Zoom controls")}
            zoomOutLabel={t("Zoom out")}
            zoomInLabel={t("Zoom in")}
            actualSizeLabel={t("Actual size (1:1)")}
            resetLabel={t("Fit to screen")}
          />
        )}
      </div>

      <div className="flex flex-none items-center [justify-content:safe_center] gap-1.5 pb-0.5 overflow-x-auto" role="list" aria-label={t("Edit history")}>
        <Tooltip label={t("Original photo")} placement="top">
          <button
            type="button"
            role="listitem"
            className={`flex flex-none flex-col items-center gap-[3px] w-14 p-[3px] rounded-sm border-[1.5px] bg-surface text-ink cursor-pointer transition-[border-color,transform] duration-fast ease-standard ${
              selectedTurnId === null
                ? "is-selected border-accent-fill"
                : "border-line hover:border-line-strong"
            }`}
            onClick={() => onSelectTurn(null)}
          >
            <img className="size-11 flex items-center justify-center rounded-xs bg-control object-cover"
              src={referenceThumbnailUrl(session.source_reference_id)}
              alt={t("Original photo")}
            />
            <span className="text-2xs font-semibold whitespace-nowrap">{t("Original image")}</span>
          </button>
        </Tooltip>

        {turns.map((turn) => {
          const thumbUrl =
            turn.outputs[0]?.image?.urls.thumbnail ??
            (turn.result_reference_id
              ? referenceThumbnailUrl(turn.result_reference_id)
              : null);
          const has4k = turn.promoted_jobs.some((job) => job.state === "succeeded");
          const active = selectedTurnId === turn.id;
          return (
            <Tooltip key={turn.id} label={turn.instruction} placement="top">
              <button
                type="button"
                role="listitem"
                className={`flex flex-none flex-col items-center gap-[3px] w-14 p-[3px] rounded-sm border-[1.5px] bg-surface text-ink cursor-pointer transition-[border-color,transform] duration-fast ease-standard ${
                  active
                    ? "is-selected border-accent-fill"
                    : "border-line hover:border-line-strong"
                } is-${turn.state}`}
                onClick={() => onSelectTurn(turn.id)}
              >
                {thumbUrl ? (
                  <img className="size-11 flex items-center justify-center rounded-xs bg-control object-cover" src={thumbUrl} alt={turn.instruction} />
                ) : (
                  <div className="size-11 flex items-center justify-center rounded-xs bg-control object-cover">
                    {turn.state === "running" || turn.state === "queued" ? (
                      <LoaderCircle size={16} className="spin" aria-hidden="true" />
                    ) : (
                      <ImageIcon size={16} aria-hidden="true" />
                    )}
                  </div>
                )}
                <span className="text-2xs font-semibold whitespace-nowrap">
                  #{turn.index}
                  {has4k ? " · 4K" : ""}
                </span>
              </button>
            </Tooltip>
          );
        })}
      </div>
    </div>
  );
}
