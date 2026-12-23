import {
  Brush,
  Eraser,
  FlipHorizontal2,
  LoaderCircle,
  RotateCcw,
  Trash2,
  X,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import { useDialogFocus, useScrollLock } from "../../../hooks/useOverlay";
import { useI18n } from "../../../i18n";
import { api } from "../../../lib/api";
import { type CanvasRect, copyCanvas, strokeRect } from "../../../lib/canvas";
import type { IdentityReference } from "../../../types/api";
import { referenceFullUrl } from "../domain";

interface MaskPainterModalProps {
  open: boolean;
  sourceRefId: string | null;
  onClose: () => void;
  onSaved: (reference: IdentityReference) => void;
}

const MAX_UNDO_STEPS = 12;

export function MaskPainterModal({
  open,
  sourceRefId,
  onClose,
  onSaved,
}: MaskPainterModalProps) {
  const { t } = useI18n();
  const displayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const maskCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);
  const drawingRef = useRef(false);
  const lastPointRef = useRef<{ x: number; y: number } | null>(null);
  const undoStackRef = useRef<HTMLCanvasElement[]>([]);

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
    ctx.globalAlpha = 0.52;
    ctx.drawImage(mask, 0, 0, display.width, display.height);
    ctx.restore();
  }, []);

  const pushUndo = useCallback(() => {
    const mask = maskCanvasRef.current;
    if (!mask) return;
    undoStackRef.current.push(copyCanvas(mask));
    if (undoStackRef.current.length > MAX_UNDO_STEPS) {
      undoStackRef.current.shift();
    }
    setCanUndo(undoStackRef.current.length > 0);
  }, []);

  const initCanvases = useCallback(
    (w: number, h: number) => {
      setCanvasDims({ width: w, height: h });
      const mask = document.createElement("canvas");
      mask.width = w;
      mask.height = h;
      maskCanvasRef.current = mask;
      undoStackRef.current = [];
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
    if (!sourceRefId) {
      initCanvases(1024, 1024);
      setImageLoaded(true);
      return;
    }
    let cancelled = false;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (cancelled) return;
      imageRef.current = img;
      const w = img.naturalWidth || 1024;
      const h = img.naturalHeight || 1024;
      initCanvases(w, h);
      setImageLoaded(true);
    };
    img.onerror = () => {
      if (cancelled) return;
      setError(t("Could not load source photo for mask overlay."));
      initCanvases(1024, 1024);
      setImageLoaded(true);
    };
    img.src = referenceFullUrl(sourceRefId);
    return () => {
      cancelled = true;
    };
  }, [open, sourceRefId, initCanvases, t]);

  // Escape closes only the top-most dialog; focus stays inside it.
  const dialogRef = useRef<HTMLDivElement>(null);
  useScrollLock(open);
  useDialogFocus(open, () => {
    if (!saving) onClose();
  }, dialogRef);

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
    const ctx = mask.getContext("2d");
    if (!ctx) return;
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    const scaledBrush =
      brushSize * Math.max(1, Math.min(mask.width, mask.height) / 768);
    ctx.lineWidth = scaledBrush;
    if (tool === "eraser") {
      ctx.globalCompositeOperation = "destination-out";
      ctx.strokeStyle = "rgba(0,0,0,1)";
    } else {
      ctx.globalCompositeOperation = "source-over";
      ctx.strokeStyle = "rgba(244, 63, 94, 1)";
    }
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
    ctx.restore();
    redrawDisplay(strokeRect(from, to, scaledBrush));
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
    const prev = undoStackRef.current.pop();
    setCanUndo(undoStackRef.current.length > 0);
    if (!mask || !prev) return;
    const ctx = mask.getContext("2d");
    if (!ctx) return;
    // The mask is paint on transparency: clear before drawing the copy.
    ctx.clearRect(0, 0, mask.width, mask.height);
    ctx.drawImage(prev, 0, 0);
    redrawDisplay();
  };

  const handleClear = () => {
    const mask = maskCanvasRef.current;
    if (!mask) return;
    pushUndo();
    const ctx = mask.getContext("2d");
    ctx?.clearRect(0, 0, mask.width, mask.height);
    redrawDisplay();
  };

  const handleInvert = () => {
    const mask = maskCanvasRef.current;
    if (!mask) return;
    pushUndo();
    const ctx = mask.getContext("2d");
    if (!ctx) return;
    const data = ctx.getImageData(0, 0, mask.width, mask.height);
    const pixels = data.data;
    for (let i = 0; i < pixels.length; i += 4) {
      const painted = pixels[i + 3] > 16;
      if (painted) {
        pixels[i] = 0;
        pixels[i + 1] = 0;
        pixels[i + 2] = 0;
        pixels[i + 3] = 0;
      } else {
        pixels[i] = 244;
        pixels[i + 1] = 63;
        pixels[i + 2] = 94;
        pixels[i + 3] = 255;
      }
    }
    ctx.putImageData(data, 0, 0);
    redrawDisplay();
  };

  const handleSave = async () => {
    const mask = maskCanvasRef.current;
    if (!mask) return;
    setSaving(true);
    setError(null);
    try {
      // Export binary grayscale mask PNG: white = painted region, black = keep.
      const out = document.createElement("canvas");
      out.width = mask.width;
      out.height = mask.height;
      const outCtx = out.getContext("2d");
      const maskCtx = mask.getContext("2d");
      if (!outCtx || !maskCtx) {
        throw new Error("Canvas context unavailable.");
      }
      const src = maskCtx.getImageData(0, 0, mask.width, mask.height);
      const dst = outCtx.createImageData(mask.width, mask.height);
      let paintedPixels = 0;
      for (let i = 0; i < src.data.length; i += 4) {
        const on = src.data[i + 3] > 16;
        const val = on ? 255 : 0;
        if (on) paintedPixels += 1;
        dst.data[i] = val;
        dst.data[i + 1] = val;
        dst.data[i + 2] = val;
        dst.data[i + 3] = 255;
      }
      if (paintedPixels === 0) {
        setError(t("Paint over at least one area before saving the mask."));
        setSaving(false);
        return;
      }
      outCtx.putImageData(dst, 0, 0);
      const blob = await new Promise<Blob>((resolve, reject) => {
        out.toBlob(
          (result) =>
            result
              ? resolve(result)
              : reject(new Error("Could not encode mask PNG.")),
          "image/png",
        );
      });
      const response = await api.uploadEditReference(blob, "mask");
      onSaved(response.reference);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onClick={(event) => {
        if (event.target === event.currentTarget && !saving) onClose();
      }}
    >
      <div
        className="modal workflow-mask-painter"
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="workflow-mask-painter-title"
      >
        <header className="workflow-editor-modal__head">
          <div>
            <h2 id="workflow-mask-painter-title">{t("Paint edit mask")}</h2>
            <p className="workflow-editor-modal__sub">
              {t(
                "Paint over the areas to edit or remove. Highlighted areas become white in the saved mask.",
              )}
            </p>
          </div>
          <button
            type="button"
            className="icon-button"
            aria-label={t("Close")}
            onClick={onClose}
            disabled={saving}
          >
            <X size={16} aria-hidden="true" />
          </button>
        </header>

        <div className="workflow-mask-painter__toolbar">
          <div className="workflow-mask-painter__tools">
            <button
              type="button"
              className={`button button--sm ${tool === "brush" ? "button--primary" : "button--ghost"}`}
              onClick={() => setTool("brush")}
            >
              <Brush size={14} aria-hidden="true" />
              <span>{t("Brush")}</span>
            </button>
            <button
              type="button"
              className={`button button--sm ${tool === "eraser" ? "button--primary" : "button--ghost"}`}
              onClick={() => setTool("eraser")}
            >
              <Eraser size={14} aria-hidden="true" />
              <span>{t("Eraser")}</span>
            </button>
          </div>

          <label className="workflow-mask-painter__size">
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

          <div className="workflow-mask-painter__tools">
            <button
              type="button"
              className="button button--ghost button--sm"
              disabled={!canUndo}
              onClick={handleUndo}
            >
              <RotateCcw size={13} aria-hidden="true" />
              <span>{t("Undo")}</span>
            </button>
            <button
              type="button"
              className="button button--ghost button--sm"
              onClick={handleInvert}
            >
              <FlipHorizontal2 size={13} aria-hidden="true" />
              <span>{t("Invert")}</span>
            </button>
            <button
              type="button"
              className="button button--ghost button--sm"
              onClick={handleClear}
            >
              <Trash2 size={13} aria-hidden="true" />
              <span>{t("Clear")}</span>
            </button>
          </div>
        </div>

        {error && (
          <p className="workflow-inline-error" role="alert">
            {error}
          </p>
        )}

        <div className="workflow-mask-painter__stage">
          <canvas
            ref={displayCanvasRef}
            width={canvasDims.width}
            height={canvasDims.height}
            className="workflow-mask-painter__canvas"
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
          />
        </div>

        <footer className="workflow-editor-modal__foot">
          <span className="workflow-muted">
            {canvasDims.width} × {canvasDims.height}
          </span>
          <div className="workflow-mask-painter__foot-actions">
            <button
              type="button"
              className="button button--ghost"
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
      </div>
    </div>
  );
}
