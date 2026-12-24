import {
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import { type SelectOption } from "../../components/Select";
import { lockScroll, unlockScroll } from "../../hooks/useOverlay";
import { useI18n } from "../../i18n";
import { api, errorMessage, exactSeed } from "../../lib/api";
import { type CanvasRect, canvasPngDataUrl, loadImage, newCanvas } from "../../lib/canvas";
import {
  MaskHistory,
  MaskOverlay,
  clearMask,
  invertMask,
  maskHasPaint,
  newMask,
  paintMaskStroke,
  tintMask,
} from "../../lib/mask";
import { thumbnailUrl } from "../../lib/images";
import type {
  DetectedRegion,
  IdentityReference,
  RedrawMode,
  RegionCapabilitiesResponse,
  RegionLabel,
  RegionRedrawItemRequest,
  RegionSegmentPoint,
} from "../../types/api";

export type EditorTool = "smart" | "brush" | "eraser";
export type StageMode = "edit" | "compare";
export type QuickPresetId = "face-detail" | "fix-hand" | "face-rescue" | "clean-edit";

export interface HistoryStep {
  id: string;
  label: string;
  previewId: string | null;
  previewUrl: string;
  width: number;
  height: number;
  totalMs?: number;
  regionsCount?: number;
}

/** The editor's canvas side when the service publishes no thumbnail limit. */
export const FALLBACK_CANVAS_SIDE = 1024;
export const MAX_UNDO_STEPS = 16;

export const PRESET_PROMPTS: Record<QuickPresetId, string> = {
  "face-detail":
    "natural detailed face, crisp realistic eyes, refined skin texture, natural lighting, matching photo style",
  "fix-hand":
    "natural human hand with five well-proportioned fingers, realistic skin folds and fingernails, anatomically accurate",
  "face-rescue":
    "preserve exact facial identity and natural expression from reference face, realistic skin texture, seamless lighting match",
  "clean-edit": "",
};

export const REGION_COLORS: Record<RegionLabel, string> = {
  face: "#38bdf8",
  hand: "#f59e0b",
  person: "#a78bfa",
};

export function shortModelName(modelId: string): string {
  const leaf = modelId.split("/").pop() ?? modelId;
  return leaf.replace(/\.[^.]+$/, "");
}

export function fitCanvasSize(width: number, height: number, maxSide: number): { width: number; height: number } {
  const safeW = Math.max(64, width || 1024);
  const safeH = Math.max(64, height || 1024);
  const longest = Math.max(safeW, safeH);
  if (longest <= maxSide) {
    return { width: safeW, height: safeH };
  }
  const scale = maxSide / longest;
  return {
    width: Math.max(64, Math.round(safeW * scale)),
    height: Math.max(64, Math.round(safeH * scale)),
  };
}

export const MASK_TINT: readonly [number, number, number] = [244, 63, 94];
export const REGION_TINTS: Record<RegionLabel, readonly [number, number, number]> = {
  face: [56, 189, 248],
  hand: [245, 158, 11],
  person: [167, 139, 250],
};

import type { RedrawEditorModalProps } from "./RedrawEditorModal";

/** The redraw editor's state and actions, shared by its panels. */
export function useRedrawEditor({
  image,
  initialPrompt = "",
  onClose,
  onSaved,
  onNotify,
}: RedrawEditorModalProps) {
  const { locale, t } = useI18n();

  const [capabilities, setCapabilities] = useState<RegionCapabilitiesResponse | null>(null);
  const [capabilitiesError, setCapabilitiesError] = useState<string | null>(null);
  const [references, setReferences] = useState<IdentityReference[]>([]);

  const [steps, setSteps] = useState<HistoryStep[]>(() => [
    {
      id: "original",
      label: t("Original image"),
      previewId: null,
      // The largest thumbnail, which the image detail view usually has
      // cached already; the service redraws from the original file.
      previewUrl: thumbnailUrl(image, api.cachedDefaults()?.options.limits.max_thumbnail_side ?? FALLBACK_CANVAS_SIDE),
      width: image.width,
      height: image.height,
    },
  ]);
  const [activeStepIndex, setActiveStepIndex] = useState(0);
  const [savedPreviewIds, setSavedPreviewIds] = useState<Set<string>>(() => new Set());

  const [stageMode, setStageMode] = useState<StageMode>("edit");
  const [compareSplit, setCompareSplit] = useState(50);

  // Detection + region selection
  const [detectThreshold, setDetectThreshold] = useState(0.45);
  const [detecting, setDetecting] = useState(false);
  const [detectedRegions, setDetectedRegions] = useState<DetectedRegion[]>([]);
  const [selectedRegionIds, setSelectedRegionIds] = useState<Set<string>>(() => new Set());
  const [maskVersion, setMaskVersion] = useState(0);

  // Drawing + SAM 2.1 interactive point segmentation
  const [tool, setTool] = useState<EditorTool>("brush");
  const [smartPolarity, setSmartPolarity] = useState<1 | 0>(1);
  const [smartPoints, setSmartPoints] = useState<RegionSegmentPoint[]>([]);
  const [segmenting, setSegmenting] = useState(false);
  const [brushSize, setBrushSize] = useState(44);
  const [peekOriginal, setPeekOriginal] = useState(false);
  const [customMaskDirty, setCustomMaskDirty] = useState(false);
  const [hasCustomMask, setHasCustomMask] = useState(false);
  const [undoCount, setUndoCount] = useState(0);

  // Redraw parameters
  const [mode, setMode] = useState<RedrawMode>("refine");
  const [model, setModel] = useState<string>("");
  const [prompt, setPrompt] = useState(initialPrompt);
  const [identityReferenceId, setIdentityReferenceId] = useState<string>("");
  const [uploadingRef, setUploadingRef] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [denoise, setDenoise] = useState(0.45);
  const [stepsCount, setStepsCount] = useState<number>(9);
  const [guideSize, setGuideSize] = useState<number>(768);
  const [dilatePx, setDilatePx] = useState<number>(8);
  const [featherPx, setFeatherPx] = useState<number>(16);
  const [colorMatch, setColorMatch] = useState<boolean>(true);
  const [seedInput, setSeedInput] = useState<string>("");

  const [redrawing, setRedrawing] = useState(false);
  const [saving, setSaving] = useState(false);

  // Canvas refs
  const displayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const maskCanvasRef = useRef<HTMLCanvasElement | null>(null);
  // The source image scaled to the canvas once, and the tinted overlays
  // drawn over it, so a repaint composites a few canvases.
  const baseCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const maskOverlayRef = useRef(new MaskOverlay(MASK_TINT, 145));
  const regionTintsRef = useRef<Map<string, HTMLCanvasElement>>(new Map());
  const detectedMaskImgsRef = useRef<Map<string, HTMLImageElement>>(new Map());
  const historyRef = useRef(new MaskHistory(MAX_UNDO_STEPS));
  const samBaseRef = useRef<ImageData | null>(null);
  const drawingRef = useRef(false);
  const lastPointRef = useRef<{ x: number; y: number } | null>(null);
  const refUploadInputRef = useRef<HTMLInputElement | null>(null);
  const canvasSide = api.cachedDefaults()?.options.limits.max_thumbnail_side ?? FALLBACK_CANVAS_SIDE;
  const canvasSize = useMemo(
    () => fitCanvasSize(image.width, image.height, canvasSide),
    [canvasSide, image.width, image.height],
  );

  const activeStep = steps[activeStepIndex] ?? steps[0];

  const modelsForMode = useMemo(() => {
    if (!capabilities) return [];
    return capabilities.models.filter((item) => item.modes.includes(mode));
  }, [capabilities, mode]);

  const selectedDetectedRegions = useMemo(
    () => detectedRegions.filter((region) => selectedRegionIds.has(region.id)),
    [detectedRegions, selectedRegionIds],
  );

  const canRedraw = useMemo(() => {
    if (redrawing || detecting || segmenting) return false;
    if (!model) return false;
    if (mode === "identity" && !identityReferenceId) return false;
    if (customMaskDirty) return hasCustomMask;
    return selectedDetectedRegions.length > 0;
  }, [
    customMaskDirty,
    detecting,
    hasCustomMask,
    identityReferenceId,
    mode,
    model,
    redrawing,
    segmenting,
    selectedDetectedRegions.length,
  ]);

  // Lock page scroll while modal is open
  useEffect(() => {
    lockScroll();
    return () => unlockScroll();
  }, []);

  // Load capabilities and existing identity references on mount
  // The language only words a load error; switching it must not reload
  // capabilities and reset the editor mid-edit.
  const localeRef = useRef(locale);
  localeRef.current = locale;
  useEffect(() => {
    const controller = new AbortController();
    api
      .regionCapabilities(controller.signal)
      .then((caps) => {
        setCapabilities(caps);
        setCapabilitiesError(null);
        setGuideSize(caps.defaults.guide_size ?? 768);
        setDilatePx(caps.defaults.dilate_px ?? 10);
        setFeatherPx(caps.defaults.feather_px ?? 18);
        setColorMatch(caps.defaults.color_match ?? true);
        if (caps.segmenter_available) {
          setTool("smart");
        }
        const initialMode: RedrawMode =
          caps.recommended.refine
            ? "refine"
            : caps.recommended.edit
              ? "edit"
              : caps.recommended.identity
                ? "identity"
                : "refine";
        setMode(initialMode);
        const defaultModel =
          caps.recommended[initialMode] ??
          caps.models.find((m) => m.modes.includes(initialMode))?.model ??
          caps.models[0]?.model ??
          "";
        setModel(defaultModel);
        const modelInfo = caps.models.find((m) => m.model === defaultModel);
        if (modelInfo) {
          setStepsCount(
            initialMode === "refine" ? modelInfo.refine_steps : modelInfo.default_steps,
          );
          setDenoise(modelInfo.refine_denoise);
        }
      })
      .catch((error) => {
        if (controller.signal.aborted) return;
        setCapabilitiesError(errorMessage(error, localeRef.current));
      });

    api
      .identityReferences(controller.signal)
      .then((response) => {
        setReferences(response.references ?? []);
      })
      .catch(() => {
        /* References are optional until the user selects Identity Rescue. */
      });

    return () => controller.abort();
  }, []);

  // Keep selected model valid whenever mode changes
  useEffect(() => {
    if (!capabilities) return;
    const valid = capabilities.models.filter((m) => m.modes.includes(mode));
    if (valid.length === 0) return;
    if (!valid.some((m) => m.model === model)) {
      const preferredId = capabilities.recommended[mode];
      const next = valid.find((m) => m.model === preferredId) ?? valid[0];
      setModel(next.model);
      setStepsCount(mode === "refine" ? next.refine_steps : next.default_steps);
      if (mode === "refine") {
        setDenoise(next.refine_denoise);
      }
    }
  }, [capabilities, mode, model]);

  // Render composite image + mask overlay + detection boxes + SAM pins
  const renderCanvas = useCallback((dirty?: CanvasRect) => {
    const display = displayCanvasRef.current;
    if (!display) return;
    const ctx = display.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, display.width, display.height);
    const base = baseCanvasRef.current;
    if (base) {
      ctx.drawImage(base, 0, 0, display.width, display.height);
    } else {
      ctx.fillStyle = "#18181b";
      ctx.fillRect(0, 0, display.width, display.height);
    }

    if (peekOriginal) return;

    if (customMaskDirty) {
      // Anything but a brush segment may have changed the whole mask.
      const overlay = maskCanvasRef.current && maskOverlayRef.current.update(maskCanvasRef.current, dirty);
      if (overlay) ctx.drawImage(overlay, 0, 0, display.width, display.height);
    } else if (detectedRegions.length > 0) {
      // Draw detected masks & bounding boxes scaled to canvas coordinates
      const sx = display.width / Math.max(1, activeStep.width);
      const sy = display.height / Math.max(1, activeStep.height);

      for (const region of detectedRegions) {
        const isSelected = selectedRegionIds.has(region.id);
        const color = REGION_COLORS[region.label] ?? "#38bdf8";

        if (isSelected) {
          const tint = regionTintsRef.current.get(region.id);
          if (tint) {
            ctx.drawImage(tint, 0, 0, display.width, display.height);
          }
        }

        const [x0, y0, x1, y1] = region.bbox;
        const rx = x0 * sx;
        const ry = y0 * sy;
        const rw = Math.max(4, (x1 - x0) * sx);
        const rh = Math.max(4, (y1 - y0) * sy);

        ctx.save();
        ctx.strokeStyle = isSelected ? color : "rgba(255,255,255,0.35)";
        ctx.lineWidth = isSelected ? 2.5 : 1.5;
        if (!isSelected) ctx.setLineDash([5, 4]);
        ctx.strokeRect(rx, ry, rw, rh);

        const badge = `${region.id} · ${Math.round(region.score * 100)}%`;
        ctx.font = "600 12px ui-sans-serif, system-ui, sans-serif";
        const textWidth = ctx.measureText(badge).width;
        const pillX = Math.max(2, Math.min(display.width - textWidth - 14, rx));
        const pillY = Math.max(2, ry - 22);
        ctx.fillStyle = isSelected ? color : "rgba(24,24,27,0.8)";
        ctx.fillRect(pillX, pillY, textWidth + 10, 19);
        ctx.fillStyle = isSelected ? "#09090b" : "#e4e4e7";
        ctx.fillText(badge, pillX + 5, pillY + 13.5);
        ctx.restore();
      }
    }

    // Draw Smart Click SAM 2.1 points
    if (smartPoints.length > 0) {
      const sx = display.width / Math.max(1, activeStep.width);
      const sy = display.height / Math.max(1, activeStep.height);
      for (const pt of smartPoints) {
        const px = pt.x * sx;
        const py = pt.y * sy;
        ctx.save();
        ctx.beginPath();
        ctx.arc(px, py, 7, 0, Math.PI * 2);
        ctx.fillStyle = pt.label === 1 ? "#22c55e" : "#ef4444";
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#ffffff";
        ctx.stroke();
        ctx.fillStyle = "#ffffff";
        ctx.font = "700 11px ui-sans-serif, system-ui, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(pt.label === 1 ? "+" : "−", px, py + 0.5);
        ctx.restore();
      }
    }
  }, [
    activeStep.height,
    activeStep.width,
    customMaskDirty,
    detectedRegions,
    peekOriginal,
    selectedRegionIds,
    smartPoints,
  ]);
  const renderRef = useRef(renderCanvas);
  renderRef.current = renderCanvas;

  // Initialize hidden mask canvas & load active step image onto display canvas
  useEffect(() => {
    maskCanvasRef.current = newMask(canvasSize.width, canvasSize.height);
    maskOverlayRef.current.reset();
    historyRef.current.clear();
    samBaseRef.current = null;
    setUndoCount(0);
    setCustomMaskDirty(false);
    setHasCustomMask(false);
    setSmartPoints([]);
  }, [canvasSize.height, canvasSize.width, activeStepIndex]);

  // Decode the step's image once and scale it to the canvas once; repaints
  // only composite it.
  useEffect(() => {
    let cancelled = false;
    loadImage(activeStep.previewUrl)
      .then((img) => {
        if (cancelled) return;
        const base = newCanvas(canvasSize.width, canvasSize.height);
        base.getContext("2d")?.drawImage(img, 0, 0, base.width, base.height);
        baseCanvasRef.current = base;
        renderRef.current();
      })
      .catch(() => {
        if (!cancelled) renderRef.current();
      });
    return () => {
      cancelled = true;
    };
  }, [activeStep.previewUrl, canvasSize.height, canvasSize.width]);

  useEffect(() => {
    if (stageMode === "edit") {
      renderCanvas();
    }
  }, [renderCanvas, stageMode, maskVersion]);

  // Push current mask state to undo stack
  const pushUndoSnapshot = useCallback(() => {
    const maskCanvas = maskCanvasRef.current;
    if (!maskCanvas) return;
    historyRef.current.push(maskCanvas);
    setUndoCount(historyRef.current.size);
  }, []);

  // Copy currently selected detected masks onto the editable mask canvas when entering custom mask edit
  const materializeDetectedRegionsIntoMaskCanvas = useCallback(() => {
    if (customMaskDirty) return;
    const maskCanvas = maskCanvasRef.current;
    const ctx = maskCanvas?.getContext("2d");
    if (!maskCanvas || !ctx) return;

    clearMask(maskCanvas);

    const sx = maskCanvas.width / Math.max(1, activeStep.width);
    const sy = maskCanvas.height / Math.max(1, activeStep.height);

    for (const region of selectedDetectedRegions) {
      const maskImg = detectedMaskImgsRef.current.get(region.id);
      if (maskImg) {
        ctx.save();
        ctx.globalCompositeOperation = "lighten";
        ctx.drawImage(maskImg, 0, 0, maskCanvas.width, maskCanvas.height);
        ctx.restore();
      } else {
        const [x0, y0, x1, y1] = region.bbox;
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(x0 * sx, y0 * sy, Math.max(1, (x1 - x0) * sx), Math.max(1, (y1 - y0) * sy));
      }
    }
  }, [activeStep.height, activeStep.width, customMaskDirty, selectedDetectedRegions]);

  const handleUndo = useCallback(() => {
    const maskCanvas = maskCanvasRef.current;
    if (!maskCanvas || !historyRef.current.restore(maskCanvas)) return;
    setUndoCount(historyRef.current.size);
    setSmartPoints([]);
    samBaseRef.current = null;
    const hasPixels = maskHasPaint(maskCanvas);
    setHasCustomMask(hasPixels);
    if (!hasPixels && detectedRegions.length > 0 && selectedRegionIds.size > 0) {
      setCustomMaskDirty(false);
    }
    setMaskVersion((v) => v + 1);
  }, [detectedRegions.length, selectedRegionIds.size]);

  // Keyboard shortcuts: Escape closes modal (without closing parent drawer); Cmd/Ctrl+Z undoes mask edit
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        if (document.querySelector(".select__menu")) return;
        event.preventDefault();
        event.stopPropagation();
        onClose();
        return;
      }
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "z") {
        const target = event.target as HTMLElement | null;
        if (target && (target.tagName === "TEXTAREA" || target.tagName === "INPUT")) {
          return;
        }
        event.preventDefault();
        handleUndo();
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [handleUndo, onClose]);

  const handleClearMask = useCallback(() => {
    const maskCanvas = maskCanvasRef.current;
    if (maskCanvas) {
      if (customMaskDirty && hasCustomMask) {
        pushUndoSnapshot();
      }
      clearMask(maskCanvas);
    }
    setCustomMaskDirty(false);
    setHasCustomMask(false);
    setSelectedRegionIds(new Set());
    setSmartPoints([]);
    samBaseRef.current = null;
    setMaskVersion((v) => v + 1);
  }, [customMaskDirty, hasCustomMask, pushUndoSnapshot]);

  const handleInvertMask = useCallback(() => {
    const maskCanvas = maskCanvasRef.current;
    if (!maskCanvas) return;

    if (!customMaskDirty) {
      materializeDetectedRegionsIntoMaskCanvas();
    }
    pushUndoSnapshot();
    invertMask(maskCanvas);
    setCustomMaskDirty(true);
    setHasCustomMask(maskHasPaint(maskCanvas));
    setSmartPoints([]);
    samBaseRef.current = null;
    setMaskVersion((v) => v + 1);
  }, [
    customMaskDirty,
    materializeDetectedRegionsIntoMaskCanvas,
    pushUndoSnapshot,
  ]);

  // Auto-Detect (D-FINE + SAM 2.1)
  const handleDetect = useCallback(
    async (targets: RegionLabel[]) => {
      if (detecting) return;
      setDetecting(true);
      setStageMode("edit");
      try {
        const response = await api.detectRegions({
          image_id: activeStep.previewId ? undefined : image.id,
          preview_id: activeStep.previewId ?? undefined,
          labels: targets,
          threshold: detectThreshold,
          refine_masks: true,
        });

        const maskMap = new Map<string, HTMLImageElement>();
        const tints = new Map<string, HTMLCanvasElement>();
        detectedMaskImgsRef.current = maskMap;
        regionTintsRef.current = tints;
        setDetectedRegions(response.regions);
        setSelectedRegionIds(new Set(response.regions.map((r) => r.id)));
        setCustomMaskDirty(false);
        setSmartPoints([]);
        samBaseRef.current = null;

        // Decode mask PNGs asynchronously so region chips and Redraw are immediately usable.
        for (const region of response.regions) {
          if (!region.mask_png) continue;
          void loadImage(region.mask_png)
            .then((img) => {
              if (detectedMaskImgsRef.current !== maskMap) return;
              maskMap.set(region.id, img);
              const mask = newCanvas(canvasSize.width, canvasSize.height);
              const maskCtx = mask.getContext("2d", { willReadFrequently: true });
              const tint = newCanvas(canvasSize.width, canvasSize.height);
              const tintCtx = tint.getContext("2d");
              if (maskCtx && tintCtx) {
                maskCtx.drawImage(img, 0, 0, mask.width, mask.height);
                tintMask(maskCtx, tintCtx, REGION_TINTS[region.label] ?? REGION_TINTS.face, 135);
                tints.set(region.id, tint);
              }
              setMaskVersion((v) => v + 1);
            })
            .catch(() => {
              /* Bounding box highlight remains visible if mask decode fails. */
            });
        }

        if (response.regions.length === 0) {
          onNotify({
            tone: "info",
            title: t("No matching regions found"),
            description: t("Try lowering the detection threshold or use Smart Click / Brush."),
          });
        }
      } catch (error) {
        onNotify({
          tone: "error",
          title: t("Region detection failed"),
          description: errorMessage(error, locale),
        });
      } finally {
        setDetecting(false);
      }
    },
    [activeStep.previewId, canvasSize.height, canvasSize.width, detectThreshold, detecting, image.id, locale, onNotify, t],
  );

  const toggleRegionSelected = useCallback((regionId: string) => {
    setCustomMaskDirty(false);
    setSmartPoints([]);
    samBaseRef.current = null;
    setSelectedRegionIds((prev) => {
      const next = new Set(prev);
      if (next.has(regionId)) {
        next.delete(regionId);
      } else {
        next.add(regionId);
      }
      return next;
    });
  }, []);

  // Coordinate mapping from pointer event to canvas pixels & original image pixels
  const pointerToCoords = useCallback(
    (clientX: number, clientY: number) => {
      const canvas = displayCanvasRef.current;
      if (!canvas) return null;
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      const nx = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
      const ny = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height));
      return {
        cx: nx * canvas.width,
        cy: ny * canvas.height,
        ix: Math.round(nx * activeStep.width),
        iy: Math.round(ny * activeStep.height),
      };
    },
    [activeStep.height, activeStep.width],
  );

  // Brush / Eraser painting
  const paintStroke = useCallback(
    (from: { x: number; y: number }, to: { x: number; y: number }) => {
      const maskCanvas = maskCanvasRef.current;
      if (!maskCanvas) return;
      renderCanvas(paintMaskStroke(maskCanvas, from, to, brushSize, tool === "eraser"));
    },
    [brushSize, renderCanvas, tool],
  );

  // Smart Click (SAM 2.1 point segmentation)
  const triggerSmartClick = useCallback(
    async (ix: number, iy: number, label: 0 | 1) => {
      if (segmenting) return;
      const maskCanvas = maskCanvasRef.current;
      if (!maskCanvas) return;
      const mctx = maskCanvas.getContext("2d");
      if (!mctx) return;

      if (!customMaskDirty) {
        materializeDetectedRegionsIntoMaskCanvas();
      }
      if (samBaseRef.current === null) {
        pushUndoSnapshot();
        samBaseRef.current = mctx.getImageData(0, 0, maskCanvas.width, maskCanvas.height);
      }

      const nextPoints: RegionSegmentPoint[] = [...smartPoints, { x: ix, y: iy, label }];
      setSmartPoints(nextPoints);
      setCustomMaskDirty(true);
      setSegmenting(true);

      try {
        const result = await api.segmentRegion({
          image_id: activeStep.previewId ? undefined : image.id,
          preview_id: activeStep.previewId ?? undefined,
          points: nextPoints,
        });
        const samMaskImg = await loadImage(result.mask_png);
        if (samBaseRef.current) {
          mctx.putImageData(samBaseRef.current, 0, 0);
        }
        mctx.save();
        mctx.globalCompositeOperation = "lighten";
        mctx.drawImage(samMaskImg, 0, 0, maskCanvas.width, maskCanvas.height);
        mctx.restore();
        setHasCustomMask(maskHasPaint(maskCanvas));
        setMaskVersion((v) => v + 1);
      } catch (error) {
        setSmartPoints(smartPoints);
        onNotify({
          tone: "error",
          title: t("Smart selection failed"),
          description: errorMessage(error, locale),
        });
      } finally {
        setSegmenting(false);
      }
    },
    [
      activeStep.previewId,
      customMaskDirty,
      image.id,
      locale,
      materializeDetectedRegionsIntoMaskCanvas,
      onNotify,
      pushUndoSnapshot,
      segmenting,
      smartPoints,
      t,
    ],
  );

  const handleCanvasPointerDown = useCallback(
    (event: ReactPointerEvent<HTMLCanvasElement>) => {
      if (stageMode !== "edit") return;
      const coords = pointerToCoords(event.clientX, event.clientY);
      if (!coords) return;

      if (tool === "smart") {
        // Right click or Alt/Shift click adds an exclude (-) point
        const label: 0 | 1 =
          event.button === 2 || event.altKey || event.shiftKey
            ? 0
            : smartPolarity;
        void triggerSmartClick(coords.ix, coords.iy, label);
        return;
      }

      if (event.button !== 0) return;
      event.currentTarget.setPointerCapture(event.pointerId);
      if (!customMaskDirty) {
        materializeDetectedRegionsIntoMaskCanvas();
      }
      pushUndoSnapshot();
      samBaseRef.current = null;
      setSmartPoints((points) => (points.length ? [] : points));
      setCustomMaskDirty(true);
      drawingRef.current = true;
      const pt = { x: coords.cx, y: coords.cy };
      lastPointRef.current = pt;
      paintStroke(pt, pt);
    },
    [
      customMaskDirty,
      materializeDetectedRegionsIntoMaskCanvas,
      paintStroke,
      pointerToCoords,
      pushUndoSnapshot,
      smartPolarity,
      stageMode,
      tool,
      triggerSmartClick,
    ],
  );

  const handleCanvasPointerMove = useCallback(
    (event: ReactPointerEvent<HTMLCanvasElement>) => {
      if (!drawingRef.current || tool === "smart") return;
      const coords = pointerToCoords(event.clientX, event.clientY);
      if (!coords) return;
      const next = { x: coords.cx, y: coords.cy };
      paintStroke(lastPointRef.current ?? next, next);
      lastPointRef.current = next;
    },
    [paintStroke, pointerToCoords, tool],
  );

  const handleCanvasPointerUp = useCallback(() => {
    if (!drawingRef.current) return;
    drawingRef.current = false;
    lastPointRef.current = null;
    setHasCustomMask(tool === "eraser" ? maskHasPaint(maskCanvasRef.current) : true);
  }, [tool]);

  const handleCanvasContextMenu = useCallback(
    (event: ReactMouseEvent<HTMLCanvasElement>) => {
      if (tool === "smart") {
        event.preventDefault();
      }
    },
    [tool],
  );

  // Quick preset selector
  const applyPreset = useCallback(
    (presetId: QuickPresetId) => {
      const hasMode = (candidate: RedrawMode) =>
        Boolean(capabilities?.models.some((m) => m.modes.includes(candidate)));

      if (presetId === "face-detail") {
        if (hasMode("refine")) setMode("refine");
        setDenoise(0.38);
        setGuideSize(768);
        setDilatePx(8);
        setFeatherPx(16);
      } else if (presetId === "fix-hand") {
        if (hasMode("edit")) {
          setMode("edit");
        } else if (hasMode("refine")) {
          setMode("refine");
          setDenoise(0.55);
        }
        setGuideSize(768);
        setDilatePx(12);
        setFeatherPx(16);
      } else if (presetId === "face-rescue") {
        if (hasMode("identity")) {
          setMode("identity");
        } else if (hasMode("refine")) {
          setMode("refine");
          setDenoise(0.45);
        }
        setGuideSize(1024);
        setDilatePx(12);
        setFeatherPx(20);
      } else if (presetId === "clean-edit") {
        if (hasMode("edit")) {
          setMode("edit");
        } else if (hasMode("refine")) {
          setMode("refine");
          setDenoise(0.65);
        }
        setGuideSize(1024);
      }

      if (PRESET_PROMPTS[presetId]) {
        setPrompt(PRESET_PROMPTS[presetId]);
      }
    },
    [capabilities],
  );

  // Upload a new Identity Reference face photo
  const handleReferenceUpload = useCallback(
    async (file: File) => {
      setUploadingRef(true);
      try {
        const res = await api.uploadReferenceImage(file);
        setReferences((prev) => [res.reference, ...prev.filter((r) => r.id !== res.reference.id)]);
        setIdentityReferenceId(res.reference.id);
      } catch (error) {
        onNotify({
          tone: "error",
          title: t("Could not upload reference photo"),
          description: errorMessage(error, locale),
        });
      } finally {
        setUploadingRef(false);
      }
    },
    [locale, onNotify, t],
  );

  // Execute targeted redraw
  const runRedraw = useCallback(async () => {
    if (!canRedraw) return;

    // Seeds reach 2^64 - 1, beyond a JavaScript number's exact range.
    const parsedSeed = exactSeed(seedInput);

    const sharedItemParams: Omit<RegionRedrawItemRequest, "mask_png" | "bbox" | "label"> = {
      mode,
      model,
      prompt: prompt.trim() || undefined,
      reference_id:
        mode === "identity" || (mode === "edit" && identityReferenceId)
          ? identityReferenceId || undefined
          : undefined,
      denoise: mode === "refine" ? denoise : undefined,
      steps: stepsCount,
      guide_size: guideSize,
      dilate_px: dilatePx,
      feather_px: featherPx,
      color_match: colorMatch,
      seed: parsedSeed,
    };

    const regionsPayload: RegionRedrawItemRequest[] = [];
    if (customMaskDirty) {
      const maskCanvas = maskCanvasRef.current;
      if (!maskCanvas) return;
      regionsPayload.push({
        ...sharedItemParams,
        label: "custom",
        mask_png: await canvasPngDataUrl(maskCanvas),
      });
    } else {
      for (const region of selectedDetectedRegions) {
        regionsPayload.push({
          ...sharedItemParams,
          label: region.label,
          ...(region.mask_png
            ? { mask_png: region.mask_png, bbox: region.bbox }
            : { bbox: region.bbox }),
        });
      }
    }

    if (regionsPayload.length === 0) return;

    setRedrawing(true);
    try {
      const response = await api.redrawRegions({
        image_id: activeStep.previewId ? undefined : image.id,
        preview_id: activeStep.previewId ?? undefined,
        regions: regionsPayload,
      });

      const nextIndex = activeStepIndex + 1;
      const newStep: HistoryStep = {
        id: response.preview_id,
        label: t("Step {index}", { index: nextIndex }),
        previewId: response.preview_id,
        previewUrl: response.preview_url,
        width: response.width,
        height: response.height,
        totalMs: response.total_ms,
        regionsCount: response.regions_applied.length,
      };

      setSteps((prev) => [...prev.slice(0, activeStepIndex + 1), newStep]);
      setActiveStepIndex(nextIndex);
      setDetectedRegions([]);
      setSelectedRegionIds(new Set());
      setStageMode("compare");
      setCompareSplit(50);
    } catch (error) {
      onNotify({
        tone: "error",
        title: t("Targeted redraw failed"),
        description: errorMessage(error, locale),
      });
    } finally {
      setRedrawing(false);
    }
  }, [
    activeStep.previewId,
    activeStepIndex,
    canRedraw,
    colorMatch,
    customMaskDirty,
    denoise,
    dilatePx,
    featherPx,
    guideSize,
    identityReferenceId,
    image.id,
    locale,
    mode,
    model,
    onNotify,
    prompt,
    seedInput,
    selectedDetectedRegions,
    stepsCount,
    t,
  ]);

  // A ref, not state: two quick clicks arrive before a re-render would
  // disable the button, and the mask is exported before the request starts.
  const redrawStarted = useRef(false);
  const handleRedraw = useCallback(async () => {
    if (redrawStarted.current) return;
    redrawStarted.current = true;
    try {
      await runRedraw();
    } finally {
      redrawStarted.current = false;
    }
  }, [runRedraw]);

  // Save current redraw preview into Gallery
  const handleSaveToGallery = useCallback(async () => {
    if (!activeStep.previewId || saving) return;
    setSaving(true);
    try {
      const result = await api.saveRedraw({
        preview_id: activeStep.previewId,
        source_image_id: image.id,
      });
      setSavedPreviewIds((prev) => {
        const next = new Set(prev);
        if (activeStep.previewId) next.add(activeStep.previewId);
        return next;
      });
      onNotify({
        tone: "success",
        title: t("Redraw saved to Gallery"),
      });
      onSaved?.(result.image);
    } catch (error) {
      onNotify({
        tone: "error",
        title: t("Could not save redraw"),
        description: errorMessage(error, locale),
      });
    } finally {
      setSaving(false);
    }
  }, [activeStep.previewId, image.id, locale, onNotify, onSaved, saving, t]);

  const activeStepSaved = Boolean(
    activeStep.previewId && savedPreviewIds.has(activeStep.previewId),
  );

  const modelOptions = useMemo<SelectOption[]>(
    () =>
      modelsForMode.map((item) => ({
        value: item.model,
        label: shortModelName(item.model),
        hint: item.family_label || undefined,
        group: item.family_label || undefined,
      })),
    [modelsForMode],
  );

  const cropSizeOptions = useMemo<SelectOption[]>(
    () => [
      { value: "512", label: "512 px" },
      { value: "768", label: "768 px" },
      { value: "1024", label: "1024 px" },
      { value: "1280", label: "1280 px" },
    ],
    [],
  );

  const compareDraggingRef = useRef(false);
  const updateCompareFromPointer = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = Math.round(
      Math.max(0, Math.min(100, ((event.clientX - rect.left) / rect.width) * 100)),
    );
    setCompareSplit(pct);
  }, []);

  const selectionStatusText = customMaskDirty
    ? hasCustomMask
      ? t("Custom mask ready")
      : t("Paint or click a region to redraw")
    : selectedDetectedRegions.length > 0
      ? t("{count} detected regions selected (per-region high-res crop)", {
          count: selectedDetectedRegions.length,
        })
      : t("Auto-detect faces/hands or paint a mask");

  return {
    image,
    initialPrompt,
    onClose,
    onSaved,
    onNotify,
    locale,
    t,
    capabilities,
    setCapabilities,
    capabilitiesError,
    setCapabilitiesError,
    references,
    setReferences,
    steps,
    setSteps,
    activeStepIndex,
    setActiveStepIndex,
    savedPreviewIds,
    setSavedPreviewIds,
    stageMode,
    setStageMode,
    compareSplit,
    setCompareSplit,
    detectThreshold,
    setDetectThreshold,
    detecting,
    setDetecting,
    detectedRegions,
    setDetectedRegions,
    selectedRegionIds,
    setSelectedRegionIds,
    maskVersion,
    setMaskVersion,
    tool,
    setTool,
    smartPolarity,
    setSmartPolarity,
    smartPoints,
    setSmartPoints,
    segmenting,
    setSegmenting,
    brushSize,
    setBrushSize,
    peekOriginal,
    setPeekOriginal,
    customMaskDirty,
    setCustomMaskDirty,
    hasCustomMask,
    setHasCustomMask,
    undoCount,
    setUndoCount,
    mode,
    setMode,
    model,
    setModel,
    prompt,
    setPrompt,
    identityReferenceId,
    setIdentityReferenceId,
    uploadingRef,
    setUploadingRef,
    showAdvanced,
    setShowAdvanced,
    denoise,
    setDenoise,
    stepsCount,
    setStepsCount,
    guideSize,
    setGuideSize,
    dilatePx,
    setDilatePx,
    featherPx,
    setFeatherPx,
    colorMatch,
    setColorMatch,
    seedInput,
    setSeedInput,
    redrawing,
    setRedrawing,
    saving,
    setSaving,
    displayCanvasRef,
    maskCanvasRef,
    baseCanvasRef,
    maskOverlayRef,
    regionTintsRef,
    detectedMaskImgsRef,
    historyRef,
    samBaseRef,
    drawingRef,
    lastPointRef,
    refUploadInputRef,
    canvasSide,
    canvasSize,
    activeStep,
    modelsForMode,
    selectedDetectedRegions,
    canRedraw,
    renderCanvas,
    renderRef,
    pushUndoSnapshot,
    materializeDetectedRegionsIntoMaskCanvas,
    handleUndo,
    handleClearMask,
    handleInvertMask,
    handleDetect,
    toggleRegionSelected,
    pointerToCoords,
    paintStroke,
    triggerSmartClick,
    handleCanvasPointerDown,
    handleCanvasPointerMove,
    handleCanvasPointerUp,
    handleCanvasContextMenu,
    applyPreset,
    handleReferenceUpload,
    handleRedraw,
    handleSaveToGallery,
    activeStepSaved,
    modelOptions,
    cropSizeOptions,
    compareDraggingRef,
    updateCompareFromPointer,
    selectionStatusText,
  };
}

export type RedrawEditorState = ReturnType<typeof useRedrawEditor>;
