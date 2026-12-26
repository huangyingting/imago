import {
  Brush,
  Eraser,
  FlipHorizontal2,
  LoaderCircle,
  RotateCcw,
  Trash2,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import { Modal } from "../../../components/Modal";
import { Notice } from "../../../components/ui";
import { useI18n } from "../../../i18n";
import { api, errorMessage } from "../../../lib/api";
import { type CanvasRect, canvasPngBlob, loadImage } from "../../../lib/canvas";
import {
  MaskHistory,
  MaskOverlay,
  binaryMask,
  clearMask,
  invertMask,
  maskHasPaint,
  newMask,
  paintMaskStroke,
} from "../../../lib/mask";
import type { IdentityReference } from "../../../types/api";
import { referenceFullUrl } from "../domain";

interface MaskPainterModalProps {
  open: boolean;
  sourceRefId: string | null;
  sourceUrl?: string | null;
  onClose: () => void;
  onSaved: (reference: IdentityReference) => void;
}

const MAX_UNDO_STEPS = 12;
/** The overlay color of painted areas, and its opacity (0–255). */
const MASK_TINT = [244, 63, 94] as const;
const MASK_TINT_ALPHA = 133;

export function MaskPainterModal({
  open,
  sourceRefId,
  sourceUrl,
  onClose,
  onSaved,
}: MaskPainterModalProps) {
  const { locale, t } = useI18n();
  const displayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const maskCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);
  const drawingRef = useRef(false);
  const lastPointRef = useRef<{ x: number; y: number } | null>(null);
  const historyRef = useRef(new MaskHistory(MAX_UNDO_STEPS));
  const overlayRef = useRef(new MaskOverlay(MASK_TINT, MASK_TINT_ALPHA));

  const [tool, setTool] = useState<"brush" | "eraser">("brush");
  const [brushSize, setBrushSize] = useState(48);
  const [canvasDims, setCanvasDims] = useState<{ width: number; height: number }>({
    width: 1024,
    height: 1024,
  });
  const [imageLoaded, setImageLoaded] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [canUndo, setCanUndo] = useState(false);

  /** Repaint the photo and its mask, only inside ``rect`` when given. */
  const redrawDisplay = useCallback((rect?: CanvasRect) => {
    const display = displayCanvasRef.current;
    const mask = maskCanvasRef.current;
    if (!display || !mask) return;
    const ctx = display.getContext("2d");
    if (!ctx) return;
    ctx.save();
    if (rect) {
      ctx.beginPath();
      ctx.rect(rect.x, rect.y, rect.width, rect.height);
      ctx.clip();
    }
    ctx.clearRect(0, 0, display.width, display.height);
    if (imageRef.current) {
      ctx.drawImage(imageRef.current, 0, 0, display.width, display.height);
    } else {
      ctx.fillStyle = "#18181b";
      ctx.fillRect(0, 0, display.width, display.height);
    }
    const overlay = overlayRef.current.update(mask, rect);
    if (overlay) ctx.drawImage(overlay, 0, 0, display.width, display.height);
    ctx.restore();
  }, []);

  const pushUndo = useCallback(() => {
    const mask = maskCanvasRef.current;
    if (!mask) return;
    historyRef.current.push(mask);
    setCanUndo(true);
  }, []);

  const initCanvases = useCallback(
    (w: number, h: number) => {
      setCanvasDims({ width: w, height: h });
      maskCanvasRef.current = newMask(w, h);
      historyRef.current.clear();
      setCanUndo(false);
      const display = displayCanvasRef.current;
      if (display) {
        display.width = w;
        display.height = h;
      }
      redrawDisplay();
    },
    [redrawDisplay],
  );

  useEffect(() => {
    if (!open) return;
    setError(null);
    setImageLoaded(false);
    imageRef.current = null;
    const resolvedSourceUrl = sourceUrl ?? (sourceRefId ? referenceFullUrl(sourceRefId) : null);
    if (!resolvedSourceUrl) {
      initCanvases(1024, 1024);
      setImageLoaded(true);
      return;
    }
    let cancelled = false;
    loadImage(resolvedSourceUrl).then(
      (img) => {
        if (cancelled) return;
        imageRef.current = img;
        initCanvases(img.naturalWidth || 1024, img.naturalHeight || 1024);
        setImageLoaded(true);
      },
      () => {
        if (cancelled) return;
        setError(t("Could not load source photo for mask overlay."));
        initCanvases(1024, 1024);
        setImageLoaded(true);
      },
    );
    return () => {
      cancelled = true;
    };
  }, [open, sourceRefId, sourceUrl, initCanvases, t]);

  if (!open) return null;

  const canvasCoords = (event: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = displayCanvasRef.current;
    if (!canvas) return { x: 0, y: 0 };
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / Math.max(1, rect.width);
    const scaleY = canvas.height / Math.max(1, rect.height);
    return {
      x: (event.clientX - rect.left) * scaleX,
      y: (event.clientY - rect.top) * scaleY,
    };
  };

  const paintStroke = (
    from: { x: number; y: number },
    to: { x: number; y: number },
  ) => {
    const mask = maskCanvasRef.current;
    if (!mask) return;
    const scaledBrush =
      brushSize * Math.max(1, Math.min(mask.width, mask.height) / 768);
    redrawDisplay(paintMaskStroke(mask, from, to, scaledBrush, tool === "eraser"));
  };

  const handlePointerDown = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (!imageLoaded) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    pushUndo();
    drawingRef.current = true;
    const pt = canvasCoords(event);
    lastPointRef.current = pt;
    paintStroke(pt, { x: pt.x + 0.1, y: pt.y + 0.1 });
  };

  const handlePointerMove = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (!drawingRef.current || !lastPointRef.current) return;
    const pt = canvasCoords(event);
    paintStroke(lastPointRef.current, pt);
    lastPointRef.current = pt;
  };

  const handlePointerUp = () => {
    drawingRef.current = false;
    lastPointRef.current = null;
  };

  const handleUndo = () => {
    const mask = maskCanvasRef.current;
    if (mask && historyRef.current.restore(mask)) redrawDisplay();
    setCanUndo(historyRef.current.size > 0);
  };

  const handleClear = () => {
    const mask = maskCanvasRef.current;
    if (!mask) return;
    pushUndo();
    clearMask(mask);
    redrawDisplay();
  };

  const handleInvert = () => {
    const mask = maskCanvasRef.current;
    if (!mask) return;
    pushUndo();
    invertMask(mask);
    redrawDisplay();
  };

  const handleSave = async () => {
    const mask = maskCanvasRef.current;
    if (!mask) return;
    setSaving(true);
    setError(null);
    try {
      // Export a binary mask PNG: white = painted region, black = keep.
      if (!maskHasPaint(mask)) {
        setError(t("Paint over at least one area before saving the mask."));
        setSaving(false);
        return;
      }
      const out = binaryMask(mask);
      const blob = await canvasPngBlob(out);
      const response = await api.uploadEditReference(blob, "mask");
      onSaved(response.reference);
      onClose();
    } catch (err) {
      setError(errorMessage(err, locale));
    } finally {
      setSaving(false);
    }
  };

  return (
    <Modal
      title={t("Paint edit mask")}
      description={t(
        "Paint over the areas to edit or remove. Highlighted areas become white in the saved mask.",
      )}
      onClose={onClose}
      closeLabel={t("Close")}
      closeDisabled={saving}
      size="xl"
      className="workflow-mask-painter"
    >

        <div className="surface-row surface-row--between surface-row--wrap gap-2.5">
          <div className="surface-row surface-row--wrap surface-row--tight workflow-mask-painter__tools">
            <button
              type="button"
              className={`button button--small ${tool === "brush" ? "button--primary" : "button--secondary"}`}
              onClick={() => setTool("brush")}
            >
              <Brush size={14} aria-hidden="true" />
              <span>{t("Brush")}</span>
            </button>
            <button
              type="button"
              className={`button button--small ${tool === "eraser" ? "button--primary" : "button--secondary"}`}
              onClick={() => setTool("eraser")}
            >
              <Eraser size={14} aria-hidden="true" />
              <span>{t("Eraser")}</span>
            </button>
          </div>

          <label className="inline-flex items-center gap-2 text-xs text-ink-soft">
            <span>
              {t("Brush size")} ({brushSize}px)
            </span>
            <input
              type="range"
              min={8}
              max={160}
              step={2}
              value={brushSize}
              onChange={(event) => setBrushSize(Number(event.target.value))}
            />
          </label>

          <div className="surface-row surface-row--wrap surface-row--tight workflow-mask-painter__tools">
            <button
              type="button"
              className="button button--secondary button--small"
              disabled={!canUndo}
              onClick={handleUndo}
            >
              <RotateCcw size={13} aria-hidden="true" />
              <span>{t("Undo")}</span>
            </button>
            <button
              type="button"
              className="button button--secondary button--small"
              onClick={handleInvert}
            >
              <FlipHorizontal2 size={13} aria-hidden="true" />
              <span>{t("Invert")}</span>
            </button>
            <button
              type="button"
              className="button button--secondary button--small"
              onClick={handleClear}
            >
              <Trash2 size={13} aria-hidden="true" />
              <span>{t("Clear")}</span>
            </button>
          </div>
        </div>

        {error && (
          <Notice tone="danger" compact role="alert">
            {error}
          </Notice>
        )}

        <div className="flex items-center justify-center p-2.5 rounded-sm border border-line bg-media overflow-auto min-h-[260px] max-h-[58vh]">
          <canvas
            ref={displayCanvasRef}
            width={canvasDims.width}
            height={canvasDims.height}
            className="size-auto block max-w-full max-h-[54vh] cursor-crosshair touch-none rounded-xs shadow-md"
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
          />
        </div>

        <footer className="flex justify-end gap-2 pt-3 border-t border-t-line">
          <span className="text-muted text-sm">
            {canvasDims.width} × {canvasDims.height}
          </span>
          <div className="surface-row workflow-mask-painter__foot-actions">
            <button
              type="button"
              className="button button--secondary"
              onClick={onClose}
              disabled={saving}
            >
              {t("Cancel")}
            </button>
            <button
              type="button"
              className="button button--primary"
              disabled={saving || !imageLoaded}
              onClick={() => void handleSave()}
            >
              {saving && (
                <LoaderCircle size={14} className="spin" aria-hidden="true" />
              )}
              <span>{saving ? t("Saving mask…") : t("Use painted mask")}</span>
            </button>
          </div>
        </footer>
    </Modal>
  );
}
