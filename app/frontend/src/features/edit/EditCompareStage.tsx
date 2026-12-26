import {
  Columns2,
  Download,
  ExternalLink,
  Image as ImageIcon,
  Info,
  LoaderCircle,
  Minus,
  PanelLeft,
  Plus,
  RotateCcw,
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
import { Badge } from "../../components/ui";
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
    <div className="surface-panel edit-stage">
      <div className="edit-stage__toolbar">
        <div className="surface-row surface-row--tight edit-stage__toolbar-left">
          <Tooltip label={t("Toggle sessions")} placement="bottom">
            <button
              type="button"
              className={`icon-button icon-button--sm icon-button--soft edit-stage__sessions-btn ${sidebarOpen ? "is-active" : ""}`}
              aria-expanded={sidebarOpen}
              aria-label={t("Toggle sessions")}
              onClick={onToggleSidebar}
            >
              <PanelLeft size={15} aria-hidden="true" />
              {sessionCount > 0 && (
                <span className="edit-stage__corner-badge">{sessionCount}</span>
              )}
            </button>
          </Tooltip>
          <span className="u-truncate edit-stage__caption">
            {selectedTurn
              ? t("Turn #{index}", { index: selectedTurn.index })
              : t("Original photo")}
          </span>
          {selectedTurn && (
            <span className="u-mono-meta edit-stage__dims">
              {selectedTurn.reference_resolution}px
            </span>
          )}
          {!selectedTurn && session.source_width && session.source_height && (
            <span className="u-mono-meta edit-stage__dims">
              {session.source_width}×{session.source_height}
            </span>
          )}
          {baseInfoNote && (
            <Tooltip label={baseInfoNote.detail} placement="bottom" openOnClick>
              <button
                type="button"
                className="icon-button icon-button--xs icon-button--round edit-stage__status-icon edit-stage__status-icon--info"
                aria-label={`${baseInfoNote.shortLabel}: ${baseInfoNote.detail}`}
              >
                <Info size={14} aria-hidden="true" />
              </button>
            </Tooltip>
          )}
          {session.source_quality && (
            <ImageQualityNotice badge iconOnly quality={session.source_quality} />
          )}
        </div>

        <div className="surface-row surface-row--tight edit-stage__toolbar-right">
          {showPromoteAction && selectedTurn && (
            <div className="edit-stage__promote-wrap" ref={promoteRef}>
              <Tooltip label={promoteTooltipLabel} placement="bottom">
                <button
                  type="button"
                  className={`icon-button icon-button--soft edit-stage__promote-btn ${
                    promotedOutput
                      ? "is-ready"
                      : promoteFailed
                        ? "is-error"
                        : "is-accent"
                  } ${promoteOpen ? "is-active" : ""}`}
                  aria-label={promoteAriaLabel}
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
                  <span className="edit-stage__corner-badge">4K</span>
                </button>
              </Tooltip>

              {promoteOpen && (
                <div
                  className="popover-menu edit-stage__promote-popover"
                  role="dialog"
                  aria-label={t("Finish in 4K")}
                >
                  {promotedOutput ? (
                    <>
                      <p className="edit-stage__promote-note">
                        <Sparkles size={14} aria-hidden="true" />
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
                        <div className="edit-stage__promote-popover-divider">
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
                      <p className="edit-stage__promote-note">
                        <Sparkles size={14} aria-hidden="true" />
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
                        className="button button--primary button--small edit-stage__promote-submit"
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
            <div className="surface-row surface-row--tight edit-stage__compare-controls">
              <Tooltip label={t("Compare")} placement="bottom">
                <button
                  type="button"
                  className={`icon-button ${compareMode ? "is-active" : ""}`}
                  aria-label={t("Compare")}
                  aria-pressed={compareMode}
                  onClick={() => setCompareMode((prev) => !prev)}
                >
                  <Columns2 size={15} aria-hidden="true" />
                </button>
              </Tooltip>
              {compareMode && parentTurn && (
                <Select
                  compact
                  className="edit-stage__select"
                  ariaLabel={t("Compare against")}
                  value={compareTarget}
                  options={compareTargetOptions}
                  onChange={(next) => setCompareTarget(next as CompareTarget)}
                />
              )}
            </div>
          )}

          {hasPrimaryRightControls && (
            <span className="edit-stage__toolbar-sep" aria-hidden="true" />
          )}

          {activeImageRecord && onSendToWorkflow && (
            <Tooltip label={t("Use in Template")} placement="bottom">
              <button
                type="button"
                className="icon-button"
                aria-label={t("Use in Template")}
                onClick={() => onSendToWorkflow(activeImageRecord.id)}
              >
                <Wand2 size={15} aria-hidden="true" />
              </button>
            </Tooltip>
          )}

          {activeImageRecord && (
            <Tooltip label={t("Region redraw")} placement="bottom">
              <button
                type="button"
                className="icon-button"
                aria-label={t("Region redraw")}
                onClick={() =>
                  onOpenRedraw(activeImageRecord, selectedTurn?.instruction)
                }
              >
                <ScanFace size={15} aria-hidden="true" />
              </button>
            </Tooltip>
          )}

          {(promotedOutput ?? activeOutput) && (
            <Tooltip label={t("Open in Gallery")} placement="bottom">
              <button
                type="button"
                className="icon-button"
                aria-label={t("Open in Gallery")}
                onClick={() =>
                  onOpenGallery((promotedOutput ?? activeOutput)!.path)
                }
              >
                <ExternalLink size={15} aria-hidden="true" />
              </button>
            </Tooltip>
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
                className="button button--danger button--small edit-stage__delete-confirm"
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
              <Tooltip label={t("Delete turn")} placement="bottom">
                <button
                  type="button"
                  className="icon-button icon-button--danger edit-stage__delete-btn"
                  aria-label={t("Delete turn")}
                  disabled={deletingTurn}
                  onClick={() => setConfirmDeleteTurn(true)}
                >
                  <Trash2 size={15} aria-hidden="true" />
                </button>
              </Tooltip>
            )
          )}
        </div>
      </div>

      <div
        ref={stageRef}
        className={`media-stage edit-stage__canvas ${compareMode ? "is-comparing" : ""}`.trim()}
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
          <div className="edit-stage__pending">
            <img
              className="edit-stage__pending-bg"
              src={beforeUrl}
              alt={t("Source photo")}
            />
            <div className="edit-stage__pending-overlay">
              <LoaderCircle size={26} className="spin" aria-hidden="true" />
              <strong>
                {selectedTurn?.state === "running"
                  ? t("Applying edit at {res}px…", {
                      res: selectedTurn.reference_resolution,
                    })
                  : t("Queued for editing…")}
              </strong>
              <p>{selectedTurn?.instruction}</p>
            </div>
          </div>
        ) : compareMode && canCompare ? (
          <div className="edit-compare" data-zoomed={isZoomed ? "true" : "false"}>
            <div
              className={`edit-stage__zoom-layer ${animatedZoom ? "is-animated" : ""}`.trim()}
              style={transformStyle}
            >
              <img
                className="edit-compare__img"
                src={afterUrl}
                alt={t("Edited result")}
                draggable={false}
              />
            </div>
            <div
              className="edit-compare__before-clip"
              style={{ clipPath: `inset(0 ${100 - splitPercent}% 0 0)` }}
            >
              <div
                className={`edit-stage__zoom-layer ${animatedZoom ? "is-animated" : ""}`.trim()}
                style={transformStyle}
              >
                <img
                  className="edit-compare__img"
                  src={beforeUrl}
                  alt={t("Before edit")}
                  draggable={false}
                />
              </div>
            </div>
            <div
              className="edit-compare__divider"
              data-compare-handle="true"
              style={{ left: `${splitPercent}%` }}
            >
              <span className="edit-compare__handle" data-compare-handle="true" />
            </div>
            <Badge tone="overlay" className="edit-compare__badge edit-compare__badge--before">
              {compareTarget === "parent" && parentTurn
                ? t("Turn #{index}", { index: parentTurn.index })
                : t("Original image")}
            </Badge>
            <Badge tone="overlay" className="edit-compare__badge edit-compare__badge--after">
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
              className="edit-compare__range"
              onChange={(event) => setSplitPercent(Number(event.target.value))}
            />
          </div>
        ) : (
          <div
            className={`edit-stage__zoom-layer ${animatedZoom ? "is-animated" : ""}`.trim()}
            style={transformStyle}
          >
            <img
              className="edit-stage__img"
              src={afterUrl}
              alt={selectedTurn ? selectedTurn.instruction : session.title}
              draggable={false}
            />
          </div>
        )}

        {!isRunning && (
          <div
            className="media-hud edit-stage__zoom-hud"
            data-zoom-hud="true"
            role="group"
            aria-label={t("Zoom controls")}
          >
            <Tooltip label={t("Zoom out")} placement="top">
              <button
                type="button"
                className="media-hud__btn"
                aria-label={t("Zoom out")}
                onClick={zoomOut}
                disabled={scale <= 1.01}
              >
                <Minus size={14} aria-hidden="true" />
              </button>
            </Tooltip>
            <span className="media-hud__readout" aria-live="polite">
              {zoomPercent}%
            </span>
            <Tooltip label={t("Zoom in")} placement="top">
              <button
                type="button"
                className="media-hud__btn"
                aria-label={t("Zoom in")}
                onClick={zoomIn}
              >
                <Plus size={14} aria-hidden="true" />
              </button>
            </Tooltip>
            <Tooltip label={t("Actual size (1:1)")} placement="top">
              <button
                type="button"
                className="media-hud__chip"
                aria-label={t("Actual size (1:1)")}
                onClick={() => toggleActualSize()}
              >
                1:1
              </button>
            </Tooltip>
            {isZoomed && (
              <Tooltip label={t("Fit to screen")} placement="top">
                <button
                  type="button"
                  className="media-hud__btn"
                  aria-label={t("Fit to screen")}
                  onClick={resetZoom}
                >
                  <RotateCcw size={13} aria-hidden="true" />
                </button>
              </Tooltip>
            )}
          </div>
        )}
      </div>

      <div className="edit-filmstrip" role="list" aria-label={t("Edit history")}>
        <Tooltip label={t("Original photo")} placement="top">
          <button
            type="button"
            role="listitem"
            className={`edit-filmstrip__item ${selectedTurnId === null ? "is-selected" : ""}`}
            onClick={() => onSelectTurn(null)}
          >
            <img
              src={referenceThumbnailUrl(session.source_reference_id)}
              alt={t("Original photo")}
            />
            <span className="edit-filmstrip__label">{t("Original image")}</span>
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
                className={`edit-filmstrip__item ${active ? "is-selected" : ""} is-${turn.state}`}
                onClick={() => onSelectTurn(turn.id)}
              >
                {thumbUrl ? (
                  <img src={thumbUrl} alt={turn.instruction} />
                ) : (
                  <div className="edit-filmstrip__placeholder">
                    {turn.state === "running" || turn.state === "queued" ? (
                      <LoaderCircle size={16} className="spin" aria-hidden="true" />
                    ) : (
                      <ImageIcon size={16} aria-hidden="true" />
                    )}
                  </div>
                )}
                <span className="edit-filmstrip__label">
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
