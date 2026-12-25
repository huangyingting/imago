import {
  Columns2,
  Download,
  ExternalLink,
  Image as ImageIcon,
  Info,
  LoaderCircle,
  Minus,
  Plus,
  RotateCcw,
  ScanFace,
  Sparkles,
  Wand2,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type {
  MouseEvent as ReactMouseEvent,
  PointerEvent as ReactPointerEvent,
} from "react";

import { ImageQualityNotice } from "../../components/ImageQualityNotice";
import { Tooltip } from "../../components/Tooltip";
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
} from "../workflows/domain";
import { isActiveState } from "../../lib/jobs";

type CompareTarget = "original" | "parent";

interface EditCompareStageProps {
  session: EditSession;
  turns: EditSessionTurn[];
  selectedTurnId: string | null;
  onSelectTurn: (turnId: string | null) => void;
  finishPresets: ComposerOptions["enhancement"]["presets"];
  promotePreset: string;
  onPromotePresetChange: (preset: string) => void;
  promoting: boolean;
  onPromoteTurn: (turn: EditSessionTurn) => void;
  onOpenRedraw: (image: ImageRecord, initialPrompt?: string) => void;
  onOpenGallery: (outputPath: string) => void;
  onSendToWorkflow?: (imageId: string) => void;
}

export function EditCompareStage({
  session,
  turns,
  selectedTurnId,
  onSelectTurn,
  finishPresets,
  promotePreset,
  onPromotePresetChange,
  promoting,
  onPromoteTurn,
  onOpenRedraw,
  onOpenGallery,
  onSendToWorkflow,
}: EditCompareStageProps) {
  const { locale, t } = useI18n();
  const [compareMode, setCompareMode] = useState(false);
  const [compareTarget, setCompareTarget] = useState<CompareTarget>("original");
  const [splitPercent, setSplitPercent] = useState(50);
  const stageRef = useRef<HTMLDivElement | null>(null);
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

  return (
    <div className="edit-stage">
      {session.base_recovered && (
        <div className="edit-stage__banner" role="status">
          <Info size={15} aria-hidden="true" />
          <span>
            {t(
              "Recovered the pre-upscale base canvas ({baseW}×{baseH}) from your 4K output ({origW}×{origH}) so edits stay fast and sharp.",
              {
                baseW: session.source_width ?? "?",
                baseH: session.source_height ?? "?",
                origW: session.original_width ?? "?",
                origH: session.original_height ?? "?",
              },
            )}
          </span>
        </div>
      )}

      {!session.base_recovered && session.source_downscaled && (
        <div className="edit-stage__banner" role="status">
          <Info size={15} aria-hidden="true" />
          <span>
            {t(
              "Scaled 4K input ({origW}×{origH}) down to a fast {baseW}×{baseH} working canvas. Finish in 4K once your edits look right.",
              {
                baseW: session.source_width ?? "?",
                baseH: session.source_height ?? "?",
                origW: session.original_width ?? "?",
                origH: session.original_height ?? "?",
              },
            )}
          </span>
        </div>
      )}

      {session.source_quality && (
        <ImageQualityNotice compact quality={session.source_quality} />
      )}

      <div className="edit-stage__toolbar">
        <div className="edit-stage__toolbar-left">
          <span className="edit-stage__caption">
            {selectedTurn
              ? t("Turn #{index}", { index: selectedTurn.index })
              : t("Original photo")}
          </span>
          {selectedTurn && (
            <span className="edit-stage__dims">
              {selectedTurn.reference_resolution}px
            </span>
          )}
          {!selectedTurn && session.source_width && session.source_height && (
            <span className="edit-stage__dims">
              {session.source_width}×{session.source_height}
            </span>
          )}
          {selectedTurn && selectedTurn.draft && !promotedOutput && (
            <span className="workflow-status-pill workflow-status-pill--draft">
              {t("Base draft")}
            </span>
          )}
          {latestPromoted && (
            <span
              className={`workflow-status-pill workflow-status-pill--${
                latestPromoted.state === "succeeded"
                  ? "ok"
                  : latestPromoted.state === "failed"
                    ? "err"
                    : "live"
              }`}
            >
              {latestPromoted.state === "succeeded"
                ? t("4K Ready")
                : latestPromoted.state === "running"
                  ? t("4K Upscaling…")
                  : latestPromoted.state === "queued"
                    ? t("4K Queued")
                    : t("4K Failed")}
            </span>
          )}
        </div>

        <div className="edit-stage__toolbar-right">
          {canCompare && (
            <div className="edit-stage__compare-controls">
              <button
                type="button"
                className={`button button--small ${compareMode ? "button--primary" : "button--secondary"}`}
                aria-pressed={compareMode}
                onClick={() => setCompareMode((prev) => !prev)}
              >
                <Columns2 size={14} aria-hidden="true" />
                <span>{t("Compare")}</span>
              </button>
              {compareMode && parentTurn && (
                <select
                  aria-label={t("Compare against")}
                  value={compareTarget}
                  onChange={(event) =>
                    setCompareTarget(event.target.value as CompareTarget)
                  }
                  className="edit-stage__select"
                >
                  <option value="original">{t("vs Original")}</option>
                  <option value="parent">
                    {t("vs Turn #{index}", { index: parentTurn.index })}
                  </option>
                </select>
              )}
            </div>
          )}

          {activeImageRecord && onSendToWorkflow && (
            <button
              type="button"
              className="button button--secondary button--small"
              onClick={() => onSendToWorkflow(activeImageRecord.id)}
            >
              <Wand2 size={14} aria-hidden="true" />
              <span>{t("Use in Template")}</span>
            </button>
          )}

          {activeImageRecord && (
            <button
              type="button"
              className="button button--secondary button--small"
              onClick={() =>
                onOpenRedraw(activeImageRecord, selectedTurn?.instruction)
              }
            >
              <ScanFace size={14} aria-hidden="true" />
              <span>{t("Region redraw")}</span>
            </button>
          )}

          {(promotedOutput ?? activeOutput) && (
            <button
              type="button"
              className="icon-button"
              title={t("Open in Gallery")}
              aria-label={t("Open in Gallery")}
              onClick={() =>
                onOpenGallery((promotedOutput ?? activeOutput)!.path)
              }
            >
              <ExternalLink size={15} aria-hidden="true" />
            </button>
          )}

          <a
            className="icon-button"
            href={afterUrl}
            download
            title={t("Download image")}
            aria-label={t("Download image")}
          >
            <Download size={15} aria-hidden="true" />
          </a>
        </div>
      </div>

      <div
        ref={stageRef}
        className={`edit-stage__canvas ${compareMode ? "is-comparing" : ""}`}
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
            <span className="edit-compare__badge edit-compare__badge--before">
              {compareTarget === "parent" && parentTurn
                ? t("Turn #{index}", { index: parentTurn.index })
                : t("Original image")}
            </span>
            <span className="edit-compare__badge edit-compare__badge--after">
              {promotedOutput
                ? t("Turn #{index} · 4K", { index: selectedTurn?.index ?? 0 })
                : t("Turn #{index}", { index: selectedTurn?.index ?? 0 })}
            </span>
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
            className="viewer-zoom-hud edit-stage__zoom-hud"
            data-zoom-hud="true"
            role="group"
            aria-label={t("Zoom controls")}
          >
            <Tooltip label={t("Zoom out")} placement="top">
              <button
                type="button"
                className="viewer-zoom-hud__btn"
                aria-label={t("Zoom out")}
                onClick={zoomOut}
                disabled={scale <= 1.01}
              >
                <Minus size={14} aria-hidden="true" />
              </button>
            </Tooltip>
            <span className="viewer-zoom-hud__pct" aria-live="polite">
              {zoomPercent}%
            </span>
            <Tooltip label={t("Zoom in")} placement="top">
              <button
                type="button"
                className="viewer-zoom-hud__btn"
                aria-label={t("Zoom in")}
                onClick={zoomIn}
              >
                <Plus size={14} aria-hidden="true" />
              </button>
            </Tooltip>
            <Tooltip label={t("Actual size (1:1)")} placement="top">
              <button
                type="button"
                className="viewer-zoom-hud__btn viewer-zoom-hud__btn--text"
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
                  className="viewer-zoom-hud__btn"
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

      {selectedTurn && (canPromote || promotedOutput) && (
        <div className="edit-stage__promote-bar">
          {promotedOutput ? (
            <div className="edit-stage__promote-ready">
              <Sparkles size={15} aria-hidden="true" />
              <span>{t("4K final image is ready.")}</span>
              <button
                type="button"
                className="button button--secondary button--small"
                onClick={() => onOpenGallery(promotedOutput.path)}
              >
                {t("Open 4K in Gallery")}
              </button>
              {canPromote && (
                <button
                  type="button"
                  className="text-button"
                  disabled={promoting}
                  onClick={() => onPromoteTurn(selectedTurn)}
                >
                  {t("Re-upscale")}
                </button>
              )}
            </div>
          ) : (
            <>
              <div className="edit-stage__promote-copy">
                <Sparkles size={15} aria-hidden="true" />
                <span>
                  {t("Happy with this edit? Finish this turn in 4K.")}
                </span>
              </div>
              <div className="edit-stage__promote-actions">
                <select
                  aria-label={t("Refinish pipeline")}
                  value={promotePreset}
                  disabled={promoting}
                  onChange={(event) => onPromotePresetChange(event.target.value)}
                  className="edit-stage__select"
                >
                  <option value="default">{t("Default 4K")}</option>
                  {finishPresets.map((preset) => (
                    <option key={preset.id} value={preset.id}>
                      {serviceLabel(preset.label, locale, t)}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  className="button button--primary button--small"
                  disabled={promoting}
                  onClick={() => onPromoteTurn(selectedTurn)}
                >
                  {promoting ? (
                    <LoaderCircle size={14} className="spin" aria-hidden="true" />
                  ) : (
                    <Sparkles size={14} aria-hidden="true" />
                  )}
                  <span>
                    {promoting ? t("Queueing 4K…") : t("Finish in 4K")}
                  </span>
                </button>
              </div>
            </>
          )}
        </div>
      )}

      <div className="edit-filmstrip" role="list" aria-label={t("Edit history")}>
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

        {turns.map((turn) => {
          const thumbUrl =
            turn.outputs[0]?.image?.urls.thumbnail ??
            (turn.result_reference_id
              ? referenceThumbnailUrl(turn.result_reference_id)
              : null);
          const has4k = turn.promoted_jobs.some((job) => job.state === "succeeded");
          const active = selectedTurnId === turn.id;
          return (
            <button
              key={turn.id}
              type="button"
              role="listitem"
              className={`edit-filmstrip__item ${active ? "is-selected" : ""} is-${turn.state}`}
              onClick={() => onSelectTurn(turn.id)}
              title={turn.instruction}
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
          );
        })}
      </div>
    </div>
  );
}
