import {
  Brush,
  Check,
  ChevronDown,
  ChevronUp,
  Columns2,
  Eraser,
  Eye,
  Hand,
  LoaderCircle,
  MousePointerClick,
  RotateCcw,
  Save,
  ScanFace,
  Sparkles,
  Trash2,
  Undo2,
  Upload,
  Users,
  X,
} from "lucide-react";
import {
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { createPortal } from "react-dom";

import type { NotificationInput } from "../../hooks/useNotifications";
import { lockScroll, unlockScroll } from "../../hooks/useOverlay";
import { useI18n } from "../../i18n";
import { api, errorMessage } from "../../lib/api";
import type {
  DetectedRegion,
  IdentityReference,
  ImageRecord,
  RedrawMode,
  RegionCapabilitiesResponse,
  RegionLabel,
  RegionRedrawItemRequest,
  RegionSegmentPoint,
} from "../../types/api";

type EditorTool = "smart" | "brush" | "eraser";
type StageMode = "edit" | "compare";
type QuickPresetId = "face-detail" | "fix-hand" | "face-rescue" | "clean-edit";

interface HistoryStep {
  id: string;
  label: string;
  previewId: string | null;
  previewUrl: string;
  width: number;
  height: number;
  totalMs?: number;
  regionsCount?: number;
}

export interface RedrawEditorModalProps {
  image: ImageRecord;
  initialPrompt?: string;
  onClose: () => void;
  onSaved?: (saved: ImageRecord) => void;
  onNotify: (notification: NotificationInput) => void;
}

const MAX_CANVAS_SIDE = 1280;
const MAX_UNDO_STEPS = 16;

const PRESET_PROMPTS: Record<QuickPresetId, string> = {
  "face-detail":
    "natural detailed face, crisp realistic eyes, refined skin texture, natural lighting, matching photo style",
  "fix-hand":
    "natural human hand with five well-proportioned fingers, realistic skin folds and fingernails, anatomically accurate",
  "face-rescue":
    "preserve exact facial identity and natural expression from reference face, realistic skin texture, seamless lighting match",
  "clean-edit": "",
};

const REGION_COLORS: Record<RegionLabel, string> = {
  face: "#38bdf8",
  hand: "#f59e0b",
  person: "#a78bfa",
};

function shortModelName(modelId: string): string {
  const leaf = modelId.split("/").pop() ?? modelId;
  return leaf.replace(/\.[^.]+$/, "");
}

function fitCanvasSize(width: number, height: number): { width: number; height: number } {
  const safeW = Math.max(64, width || 1024);
  const safeH = Math.max(64, height || 1024);
  const longest = Math.max(safeW, safeH);
  if (longest <= MAX_CANVAS_SIDE) {
    return { width: safeW, height: safeH };
  }
  const scale = MAX_CANVAS_SIDE / longest;
  return {
    width: Math.max(64, Math.round(safeW * scale)),
    height: Math.max(64, Math.round(safeH * scale)),
  };
}

function loadHtmlImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not load image"));
    img.src = src;
  });
}

function canvasHasPaintedPixels(canvas: HTMLCanvasElement | null): boolean {
  if (!canvas || canvas.width <= 0 || canvas.height <= 0) return false;
  const ctx = canvas.getContext("2d");
  if (!ctx) return false;
  const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
  for (let i = 0; i < data.length; i += 4) {
    if (data[i] > 16 || data[i + 1] > 16 || data[i + 2] > 16) {
      return true;
    }
  }
  return false;
}

export function RedrawEditorModal({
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
      previewUrl: image.urls.image,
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
  const sourceImageRef = useRef<HTMLImageElement | null>(null);
  const detectedMaskImgsRef = useRef<Map<string, HTMLImageElement>>(new Map());
  const undoStackRef = useRef<ImageData[]>([]);
  const samBaseRef = useRef<ImageData | null>(null);
  const drawingRef = useRef(false);
  const lastPointRef = useRef<{ x: number; y: number } | null>(null);
  const refUploadInputRef = useRef<HTMLInputElement | null>(null);
  const canvasSize = useMemo(
    () => fitCanvasSize(image.width, image.height),
    [image.width, image.height],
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
        setCapabilitiesError(errorMessage(error, locale));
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
  }, [locale]);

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
  const renderCanvas = useCallback(() => {
    const display = displayCanvasRef.current;
    if (!display) return;
    const ctx = display.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, display.width, display.height);
    const img = sourceImageRef.current;
    if (img) {
      ctx.drawImage(img, 0, 0, display.width, display.height);
    } else {
      ctx.fillStyle = "#18181b";
      ctx.fillRect(0, 0, display.width, display.height);
    }

    if (peekOriginal) return;

    if (customMaskDirty) {
      const maskCanvas = maskCanvasRef.current;
      if (maskCanvas) {
        const maskCtx = maskCanvas.getContext("2d");
        if (maskCtx) {
          const overlay = document.createElement("canvas");
          overlay.width = display.width;
          overlay.height = display.height;
          const octx = overlay.getContext("2d");
          if (octx) {
            const maskImg = maskCtx.getImageData(
              0,
              0,
              maskCanvas.width,
              maskCanvas.height,
            );
            const tint = octx.createImageData(display.width, display.height);
            const src = maskImg.data;
            const dst = tint.data;
            for (let i = 0; i < src.length; i += 4) {
              const v = src[i];
              if (v > 16) {
                dst[i] = 244;
                dst[i + 1] = 63;
                dst[i + 2] = 94;
                dst[i + 3] = Math.round((v / 255) * 145);
              }
            }
            octx.putImageData(tint, 0, 0);
            ctx.drawImage(overlay, 0, 0);
          }
        }
      }
    } else if (detectedRegions.length > 0) {
      // Draw detected masks & bounding boxes scaled to canvas coordinates
      const sx = display.width / Math.max(1, activeStep.width);
      const sy = display.height / Math.max(1, activeStep.height);

      for (const region of detectedRegions) {
        const isSelected = selectedRegionIds.has(region.id);
        const color = REGION_COLORS[region.label] ?? "#38bdf8";

        if (isSelected) {
          const maskImg = detectedMaskImgsRef.current.get(region.id);
          if (maskImg) {
            const off = document.createElement("canvas");
            off.width = display.width;
            off.height = display.height;
            const octx = off.getContext("2d");
            if (octx) {
              octx.drawImage(maskImg, 0, 0, display.width, display.height);
              const imgData = octx.getImageData(0, 0, display.width, display.height);
              const d = imgData.data;
              const rgb =
                region.label === "hand"
                  ? [245, 158, 11]
                  : region.label === "person"
                    ? [167, 139, 250]
                    : [56, 189, 248];
              for (let i = 0; i < d.length; i += 4) {
                const v = d[i];
                if (v > 16) {
                  d[i] = rgb[0];
                  d[i + 1] = rgb[1];
                  d[i + 2] = rgb[2];
                  d[i + 3] = Math.round((v / 255) * 135);
                } else {
                  d[i + 3] = 0;
                }
              }
              octx.putImageData(imgData, 0, 0);
              ctx.drawImage(off, 0, 0);
            }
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

  // Initialize hidden mask canvas & load active step image onto display canvas
  useEffect(() => {
    const maskCanvas = document.createElement("canvas");
    maskCanvas.width = canvasSize.width;
    maskCanvas.height = canvasSize.height;
    const mctx = maskCanvas.getContext("2d");
    if (mctx) {
      mctx.fillStyle = "#000000";
      mctx.fillRect(0, 0, maskCanvas.width, maskCanvas.height);
    }
    maskCanvasRef.current = maskCanvas;
    undoStackRef.current = [];
    samBaseRef.current = null;
    setUndoCount(0);
    setCustomMaskDirty(false);
    setHasCustomMask(false);
    setSmartPoints([]);
  }, [canvasSize.height, canvasSize.width, activeStepIndex]);

  useEffect(() => {
    let cancelled = false;
    loadHtmlImage(activeStep.previewUrl)
      .then((img) => {
        if (cancelled) return;
        sourceImageRef.current = img;
        renderCanvas();
      })
      .catch(() => {
        if (!cancelled) renderCanvas();
      });
    return () => {
      cancelled = true;
    };
  }, [activeStep.previewUrl, renderCanvas, stageMode]);

  useEffect(() => {
    if (stageMode === "edit") {
      renderCanvas();
    }
  }, [renderCanvas, stageMode, maskVersion]);

  // Push current mask state to undo stack
  const pushUndoSnapshot = useCallback(() => {
    const maskCanvas = maskCanvasRef.current;
    if (!maskCanvas) return;
    const ctx = maskCanvas.getContext("2d");
    if (!ctx) return;
    const snap = ctx.getImageData(0, 0, maskCanvas.width, maskCanvas.height);
    undoStackRef.current.push(snap);
    if (undoStackRef.current.length > MAX_UNDO_STEPS) {
      undoStackRef.current.shift();
    }
    setUndoCount(undoStackRef.current.length);
  }, []);

  // Copy currently selected detected masks onto the editable mask canvas when entering custom mask edit
  const materializeDetectedRegionsIntoMaskCanvas = useCallback(() => {
    if (customMaskDirty) return;
    const maskCanvas = maskCanvasRef.current;
    if (!maskCanvas) return;
    const ctx = maskCanvas.getContext("2d");
    if (!ctx) return;

    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, maskCanvas.width, maskCanvas.height);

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
    if (!maskCanvas || undoStackRef.current.length === 0) return;
    const ctx = maskCanvas.getContext("2d");
    if (!ctx) return;
    const previous = undoStackRef.current.pop();
    if (!previous) return;
    ctx.putImageData(previous, 0, 0);
    setUndoCount(undoStackRef.current.length);
    setSmartPoints([]);
    samBaseRef.current = null;
    const hasPixels = canvasHasPaintedPixels(maskCanvas);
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
      const ctx = maskCanvas.getContext("2d");
      if (ctx) {
        if (customMaskDirty && hasCustomMask) {
          pushUndoSnapshot();
        }
        ctx.fillStyle = "#000000";
        ctx.fillRect(0, 0, maskCanvas.width, maskCanvas.height);
      }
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
    const ctx = maskCanvas.getContext("2d");
    if (!ctx) return;

    if (!customMaskDirty) {
      materializeDetectedRegionsIntoMaskCanvas();
    }
    pushUndoSnapshot();
    const img = ctx.getImageData(0, 0, maskCanvas.width, maskCanvas.height);
    const data = img.data;
    for (let i = 0; i < data.length; i += 4) {
      const inv = 255 - data[i];
      data[i] = inv;
      data[i + 1] = inv;
      data[i + 2] = inv;
      data[i + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    setCustomMaskDirty(true);
    setHasCustomMask(canvasHasPaintedPixels(maskCanvas));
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
        detectedMaskImgsRef.current = maskMap;
        setDetectedRegions(response.regions);
        setSelectedRegionIds(new Set(response.regions.map((r) => r.id)));
        setCustomMaskDirty(false);
        setSmartPoints([]);
        samBaseRef.current = null;

        // Decode mask PNGs asynchronously so region chips and Redraw are immediately usable.
        for (const region of response.regions) {
          if (!region.mask_png) continue;
          void loadHtmlImage(region.mask_png)
            .then((img) => {
              if (detectedMaskImgsRef.current !== maskMap) return;
              maskMap.set(region.id, img);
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
    [activeStep.previewId, detectThreshold, detecting, image.id, locale, onNotify, t],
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
      const ctx = maskCanvas.getContext("2d");
      if (!ctx) return;
      ctx.save();
      ctx.strokeStyle = tool === "eraser" ? "#000000" : "#ffffff";
      ctx.fillStyle = tool === "eraser" ? "#000000" : "#ffffff";
      ctx.lineWidth = brushSize;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.beginPath();
      ctx.moveTo(from.x, from.y);
      ctx.lineTo(to.x, to.y);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(to.x, to.y, brushSize / 2, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
      renderCanvas();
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
        const samMaskImg = await loadHtmlImage(result.mask_png);
        if (samBaseRef.current) {
          mctx.putImageData(samBaseRef.current, 0, 0);
        }
        mctx.save();
        mctx.globalCompositeOperation = "lighten";
        mctx.drawImage(samMaskImg, 0, 0, maskCanvas.width, maskCanvas.height);
        mctx.restore();
        setHasCustomMask(canvasHasPaintedPixels(maskCanvas));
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
      setSmartPoints([]);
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
    setHasCustomMask(canvasHasPaintedPixels(maskCanvasRef.current));
  }, []);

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
  const handleRedraw = useCallback(async () => {
    if (!canRedraw) return;

    const parsedSeed =
      seedInput.trim() !== "" && /^\d+$/.test(seedInput.trim())
        ? Number.parseInt(seedInput.trim(), 10)
        : undefined;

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
        mask_png: maskCanvas.toDataURL("image/png"),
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

  const selectionStatusText = customMaskDirty
    ? hasCustomMask
      ? t("Custom mask ready")
      : t("Paint or click a region to redraw")
    : selectedDetectedRegions.length > 0
      ? t("{count} detected regions selected (per-region high-res crop)", {
          count: selectedDetectedRegions.length,
        })
      : t("Auto-detect faces/hands or paint a mask");

  const modal = (
    <div
      className="modal-layer redraw-editor__backdrop"
      role="presentation"
      onClick={(event) => {
        if (event.target === event.currentTarget) {
          onClose();
        }
      }}
    >
      <section
        className="modal redraw-editor"
        role="dialog"
        aria-modal="true"
        aria-label={t("Region redraw editor")}
      >
        <header className="redraw-editor__head">
          <div className="redraw-editor__title-wrap">
            <h2 className="redraw-editor__title">{t("Region redraw editor")}</h2>
            <span className="redraw-editor__meta">
              {activeStep.width} × {activeStep.height}
              {activeStep.totalMs ? ` · ${(activeStep.totalMs / 1000).toFixed(1)}s` : ""}
            </span>
          </div>

          <div className="redraw-editor__head-actions">
            {activeStep.previewId && (
              <div className="redraw-editor__stage-tabs" role="tablist">
                <button
                  type="button"
                  role="tab"
                  aria-selected={stageMode === "compare"}
                  className={`button button--small ${
                    stageMode === "compare" ? "button--primary" : "button--secondary"
                  }`}
                  onClick={() => setStageMode("compare")}
                >
                  <Columns2 size={14} aria-hidden="true" />
                  <span>{t("Compare")}</span>
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={stageMode === "edit"}
                  className={`button button--small ${
                    stageMode === "edit" ? "button--primary" : "button--secondary"
                  }`}
                  onClick={() => setStageMode("edit")}
                >
                  <Brush size={14} aria-hidden="true" />
                  <span>{t("Continue editing")}</span>
                </button>
              </div>
            )}

            <button
              type="button"
              className="button button--primary button--small"
              disabled={!activeStep.previewId || saving || activeStepSaved}
              aria-busy={saving}
              onClick={() => void handleSaveToGallery()}
            >
              {saving ? (
                <LoaderCircle size={14} className="spin" aria-hidden="true" />
              ) : activeStepSaved ? (
                <Check size={14} aria-hidden="true" />
              ) : (
                <Save size={14} aria-hidden="true" />
              )}
              <span>{activeStepSaved ? t("Saved") : t("Save to Gallery")}</span>
            </button>

            <button
              type="button"
              className="icon-button icon-button--quiet"
              aria-label={t("Close")}
              onClick={onClose}
            >
              <X size={18} aria-hidden="true" />
            </button>
          </div>
        </header>

        <div className="redraw-editor__body">
          {/* Left: Toolbar + Interactive Stage + History */}
          <div className="redraw-editor__workspace">
            {/* Auto-Detect & Drawing Toolbars */}
            <div className="redraw-editor__toolbars">
              <div className="redraw-editor__detect-bar">
                <span className="redraw-editor__group-label">{t("Auto-detect")}</span>
                <button
                  type="button"
                  className="button button--secondary button--small"
                  disabled={detecting || capabilities?.detector_available === false}
                  aria-busy={detecting}
                  onClick={() => void handleDetect(["face", "hand"])}
                >
                  {detecting ? (
                    <LoaderCircle size={14} className="spin" aria-hidden="true" />
                  ) : (
                    <ScanFace size={14} aria-hidden="true" />
                  )}
                  <span>{t("Faces & hands")}</span>
                </button>
                <button
                  type="button"
                  className="button button--secondary button--small"
                  disabled={detecting || capabilities?.detector_available === false}
                  onClick={() => void handleDetect(["face"])}
                >
                  <span>{t("Faces")}</span>
                </button>
                <button
                  type="button"
                  className="button button--secondary button--small"
                  disabled={detecting || capabilities?.detector_available === false}
                  onClick={() => void handleDetect(["hand"])}
                >
                  <Hand size={14} aria-hidden="true" />
                  <span>{t("Hands")}</span>
                </button>
                <button
                  type="button"
                  className="button button--secondary button--small"
                  disabled={detecting || capabilities?.detector_available === false}
                  onClick={() => void handleDetect(["person"])}
                >
                  <Users size={14} aria-hidden="true" />
                  <span>{t("People")}</span>
                </button>
                <label className="redraw-editor__inline-slider">
                  <span>{t("Threshold")}</span>
                  <input
                    type="range"
                    min={0.25}
                    max={0.85}
                    step={0.05}
                    value={detectThreshold}
                    aria-label={t("Detection threshold")}
                    onChange={(event) => setDetectThreshold(Number(event.target.value))}
                  />
                  <span>{Math.round(detectThreshold * 100)}%</span>
                </label>
              </div>

              <div className="redraw-editor__draw-bar">
                <div className="redraw-editor__tools" role="group" aria-label={t("Mask tools")}>
                  <button
                    type="button"
                    className={`button button--small ${
                      tool === "smart" ? "button--primary" : "button--secondary"
                    }`}
                    disabled={capabilities?.segmenter_available === false}
                    onClick={() => {
                      setTool("smart");
                      setStageMode("edit");
                    }}
                  >
                    <MousePointerClick size={14} aria-hidden="true" />
                    <span>{t("Smart click")}</span>
                  </button>
                  <button
                    type="button"
                    className={`button button--small ${
                      tool === "brush" ? "button--primary" : "button--secondary"
                    }`}
                    onClick={() => {
                      setTool("brush");
                      setStageMode("edit");
                    }}
                  >
                    <Brush size={14} aria-hidden="true" />
                    <span>{t("Brush")}</span>
                  </button>
                  <button
                    type="button"
                    className={`button button--small ${
                      tool === "eraser" ? "button--primary" : "button--secondary"
                    }`}
                    onClick={() => {
                      setTool("eraser");
                      setStageMode("edit");
                    }}
                  >
                    <Eraser size={14} aria-hidden="true" />
                    <span>{t("Eraser")}</span>
                  </button>
                </div>

                {tool === "smart" ? (
                  <div className="redraw-editor__smart-opts">
                    <button
                      type="button"
                      className={`button button--small ${
                        smartPolarity === 1 ? "button--primary" : "button--secondary"
                      }`}
                      onClick={() => setSmartPolarity(1)}
                    >
                      {t("+ Include")}
                    </button>
                    <button
                      type="button"
                      className={`button button--small ${
                        smartPolarity === 0 ? "button--primary" : "button--secondary"
                      }`}
                      onClick={() => setSmartPolarity(0)}
                    >
                      {t("− Exclude")}
                    </button>
                    {smartPoints.length > 0 && (
                      <button
                        type="button"
                        className="button button--secondary button--small"
                        onClick={() => {
                          samBaseRef.current = null;
                          setSmartPoints([]);
                        }}
                      >
                        {t("Lock selection")}
                      </button>
                    )}
                    {segmenting && <LoaderCircle size={14} className="spin" aria-hidden="true" />}
                  </div>
                ) : (
                  <label className="redraw-editor__inline-slider">
                    <span>{t("Brush size")}</span>
                    <input
                      type="range"
                      min={8}
                      max={160}
                      step={2}
                      value={brushSize}
                      aria-label={t("Brush size")}
                      onChange={(event) => setBrushSize(Number(event.target.value))}
                    />
                    <span>{brushSize}px</span>
                  </label>
                )}

                <div className="redraw-editor__mask-actions">
                  <button
                    type="button"
                    className="button button--secondary button--small"
                    disabled={undoCount === 0}
                    onClick={handleUndo}
                    title={t("Undo")}
                  >
                    <Undo2 size={14} aria-hidden="true" />
                    <span>{t("Undo")}</span>
                  </button>
                  <button
                    type="button"
                    className="button button--secondary button--small"
                    onClick={handleInvertMask}
                  >
                    <RotateCcw size={14} aria-hidden="true" />
                    <span>{t("Invert")}</span>
                  </button>
                  <button
                    type="button"
                    className="button button--secondary button--small"
                    onClick={handleClearMask}
                  >
                    <Trash2 size={14} aria-hidden="true" />
                    <span>{t("Clear")}</span>
                  </button>
                  <button
                    type="button"
                    className={`button button--small ${
                      peekOriginal ? "button--primary" : "button--secondary"
                    }`}
                    aria-pressed={peekOriginal}
                    onClick={() => setPeekOriginal((prev) => !prev)}
                    title={t("Peek original")}
                  >
                    <Eye size={14} aria-hidden="true" />
                  </button>
                </div>
              </div>

              {detectedRegions.length > 0 && stageMode === "edit" && (
                <div className="redraw-editor__chips" aria-label={t("Detected regions")}>
                  {detectedRegions.map((region) => {
                    const checked = !customMaskDirty && selectedRegionIds.has(region.id);
                    return (
                      <button
                        key={region.id}
                        type="button"
                        className={`redraw-editor__chip ${checked ? "is-selected" : ""}`}
                        aria-pressed={checked}
                        onClick={() => toggleRegionSelected(region.id)}
                      >
                        <span
                          className="redraw-editor__chip-dot"
                          style={{ background: REGION_COLORS[region.label] ?? "#38bdf8" }}
                        />
                        <span>{region.id}</span>
                        <span className="redraw-editor__chip-score">
                          {Math.round(region.score * 100)}%
                        </span>
                      </button>
                    );
                  })}
                  <button
                    type="button"
                    className="redraw-editor__chip redraw-editor__chip--action"
                    onClick={() => {
                      setCustomMaskDirty(false);
                      setSelectedRegionIds(new Set(detectedRegions.map((r) => r.id)));
                    }}
                  >
                    {t("Select all")}
                  </button>
                </div>
              )}
            </div>

            {/* Canvas or Before/After Comparison Stage */}
            <div className="redraw-editor__stage">
              {stageMode === "compare" && activeStep.previewId ? (
                <div className="redraw-editor__compare">
                  <div className="redraw-editor__compare-frame">
                    <img
                      className="redraw-editor__compare-img"
                      src={steps[0].previewUrl}
                      alt={t("Original image")}
                    />
                    <div
                      className="redraw-editor__compare-after"
                      style={{ clipPath: `inset(0 ${100 - compareSplit}% 0 0)` }}
                    >
                      <img
                        className="redraw-editor__compare-img"
                        src={activeStep.previewUrl}
                        alt={activeStep.label}
                      />
                    </div>
                    <div
                      className="redraw-editor__compare-divider"
                      style={{ left: `${compareSplit}%` }}
                    />
                    <span className="redraw-editor__compare-badge redraw-editor__compare-badge--left">
                      {activeStep.label}
                    </span>
                    <span className="redraw-editor__compare-badge redraw-editor__compare-badge--right">
                      {t("Original image")}
                    </span>
                  </div>
                  <label className="redraw-editor__compare-slider">
                    <span>{t("Compare split")}</span>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      value={compareSplit}
                      aria-label={t("Compare split")}
                      onChange={(event) => setCompareSplit(Number(event.target.value))}
                    />
                    <span>{compareSplit}%</span>
                  </label>
                </div>
              ) : (
                <canvas
                  ref={displayCanvasRef}
                  width={canvasSize.width}
                  height={canvasSize.height}
                  className={`redraw-editor__canvas redraw-editor__canvas--${tool}`}
                  onPointerDown={handleCanvasPointerDown}
                  onPointerMove={handleCanvasPointerMove}
                  onPointerUp={handleCanvasPointerUp}
                  onPointerCancel={handleCanvasPointerUp}
                  onContextMenu={handleCanvasContextMenu}
                />
              )}
            </div>

            {/* Footer status & non-destructive history strip */}
            <div className="redraw-editor__history">
              <div className="redraw-editor__history-steps" role="list">
                {steps.map((step, index) => (
                  <button
                    key={step.id}
                    type="button"
                    className={`redraw-editor__step ${
                      index === activeStepIndex ? "is-active" : ""
                    }`}
                    onClick={() => {
                      setActiveStepIndex(index);
                      setStageMode(step.previewId ? "compare" : "edit");
                    }}
                  >
                    <span>{step.label}</span>
                    {step.totalMs ? (
                      <span className="redraw-editor__step-meta">
                        {(step.totalMs / 1000).toFixed(1)}s
                      </span>
                    ) : null}
                  </button>
                ))}
              </div>
              <span className="redraw-editor__status-note">{selectionStatusText}</span>
            </div>
          </div>

          {/* Right: Presets, Mode, Model, Prompt, Reference & Advanced Controls */}
          <aside className="redraw-editor__inspector">
            {capabilitiesError && (
              <div className="redraw-editor__alert" role="alert">
                {capabilitiesError}
              </div>
            )}

            <div className="redraw-editor__section">
              <span className="redraw-editor__label">{t("Quick presets")}</span>
              <div className="redraw-editor__presets">
                <button
                  type="button"
                  className="button button--secondary button--small"
                  onClick={() => applyPreset("face-detail")}
                >
                  {t("Fix face")}
                </button>
                <button
                  type="button"
                  className="button button--secondary button--small"
                  onClick={() => applyPreset("fix-hand")}
                >
                  {t("Fix hand")}
                </button>
                <button
                  type="button"
                  className="button button--secondary button--small"
                  onClick={() => applyPreset("face-rescue")}
                >
                  {t("Face rescue")}
                </button>
                <button
                  type="button"
                  className="button button--secondary button--small"
                  onClick={() => applyPreset("clean-edit")}
                >
                  {t("Clean / edit")}
                </button>
              </div>
            </div>

            <div className="redraw-editor__section">
              <span className="redraw-editor__label">{t("Redraw mode")}</span>
              <div className="redraw-editor__modes" role="radiogroup" aria-label={t("Redraw mode")}>
                {(
                  [
                    { id: "refine", label: t("Detail refine") },
                    { id: "edit", label: t("Semantic edit") },
                    { id: "identity", label: t("Identity rescue") },
                  ] as const
                ).map((item) => {
                  const available = Boolean(
                    capabilities?.models.some((m) => m.modes.includes(item.id)),
                  );
                  return (
                    <button
                      key={item.id}
                      type="button"
                      role="radio"
                      aria-checked={mode === item.id}
                      disabled={!available}
                      className={`button button--small ${
                        mode === item.id ? "button--primary" : "button--secondary"
                      }`}
                      onClick={() => setMode(item.id)}
                    >
                      {item.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="redraw-editor__section">
              <label className="redraw-editor__label" htmlFor="redraw-model-select">
                {t("Model")}
              </label>
              <select
                id="redraw-model-select"
                className="redraw-editor__select"
                value={model}
                disabled={modelsForMode.length === 0}
                onChange={(event) => {
                  const nextId = event.target.value;
                  setModel(nextId);
                  const found = modelsForMode.find((m) => m.model === nextId);
                  if (found) {
                    setStepsCount(mode === "refine" ? found.refine_steps : found.default_steps);
                    if (mode === "refine") setDenoise(found.refine_denoise);
                  }
                }}
              >
                {modelsForMode.map((item) => (
                  <option key={item.model} value={item.model}>
                    {item.family_label
                      ? `${item.family_label} · ${shortModelName(item.model)}`
                      : shortModelName(item.model)}
                  </option>
                ))}
              </select>
            </div>

            {(mode === "identity" || mode === "edit") && (
              <div className="redraw-editor__section">
                <div className="redraw-editor__row">
                  <span className="redraw-editor__label">
                    {mode === "identity"
                      ? t("Reference face (required)")
                      : t("Reference image (optional)")}
                  </span>
                  <button
                    type="button"
                    className="button button--secondary button--small"
                    disabled={uploadingRef}
                    onClick={() => refUploadInputRef.current?.click()}
                  >
                    {uploadingRef ? (
                      <LoaderCircle size={13} className="spin" aria-hidden="true" />
                    ) : (
                      <Upload size={13} aria-hidden="true" />
                    )}
                    <span>{t("Upload")}</span>
                  </button>
                  <input
                    ref={refUploadInputRef}
                    type="file"
                    accept="image/png,image/jpeg,image/webp"
                    hidden
                    onChange={(event) => {
                      const file = event.target.files?.[0];
                      event.target.value = "";
                      if (file) void handleReferenceUpload(file);
                    }}
                  />
                </div>
                {references.length > 0 ? (
                  <div className="redraw-editor__ref-grid">
                    {mode === "edit" && (
                      <button
                        type="button"
                        className={`redraw-editor__ref-none ${
                          !identityReferenceId ? "is-selected" : ""
                        }`}
                        onClick={() => setIdentityReferenceId("")}
                      >
                        {t("No reference")}
                      </button>
                    )}
                    {references.slice(0, 8).map((ref) => (
                      <button
                        key={ref.id}
                        type="button"
                        className={`redraw-editor__ref-thumb ${
                          identityReferenceId === ref.id ? "is-selected" : ""
                        }`}
                        aria-pressed={identityReferenceId === ref.id}
                        onClick={() => setIdentityReferenceId(ref.id)}
                      >
                        <img src={ref.url} alt="" />
                      </button>
                    ))}
                  </div>
                ) : (
                  <p className="redraw-editor__hint">
                    {t("Upload a clear portrait photo to preserve facial identity.")}
                  </p>
                )}
              </div>
            )}

            <div className="redraw-editor__section">
              <label className="redraw-editor__label" htmlFor="redraw-prompt-input">
                {t("Region prompt")}
              </label>
              <textarea
                id="redraw-prompt-input"
                className="redraw-editor__textarea"
                rows={4}
                value={prompt}
                placeholder={t(
                  "Describe the desired face, hand, or local repair details…",
                )}
                onChange={(event) => setPrompt(event.target.value)}
              />
            </div>

            {mode === "refine" && (
              <div className="redraw-editor__section">
                <div className="redraw-editor__row">
                  <label className="redraw-editor__label" htmlFor="redraw-denoise">
                    {t("Denoise strength")}
                  </label>
                  <span className="redraw-editor__value">{denoise.toFixed(2)}</span>
                </div>
                <input
                  id="redraw-denoise"
                  type="range"
                  min={0.1}
                  max={0.95}
                  step={0.05}
                  value={denoise}
                  onChange={(event) => setDenoise(Number(event.target.value))}
                />
              </div>
            )}

            <div className="redraw-editor__section">
              <button
                type="button"
                className="redraw-editor__accordion"
                aria-expanded={showAdvanced}
                onClick={() => setShowAdvanced((prev) => !prev)}
              >
                <span>{t("Redraw parameters")}</span>
                {showAdvanced ? (
                  <ChevronUp size={15} aria-hidden="true" />
                ) : (
                  <ChevronDown size={15} aria-hidden="true" />
                )}
              </button>

              {showAdvanced && (
                <div className="redraw-editor__advanced">
                  <div className="redraw-editor__field-grid">
                    <label className="redraw-editor__mini-field">
                      <span>{t("Crop size")}</span>
                      <select
                        value={guideSize}
                        onChange={(event) => setGuideSize(Number(event.target.value))}
                      >
                        <option value={512}>512 px</option>
                        <option value={768}>768 px</option>
                        <option value={1024}>1024 px</option>
                        <option value={1280}>1280 px</option>
                      </select>
                    </label>
                    <label className="redraw-editor__mini-field">
                      <span>{t("Steps")}</span>
                      <input
                        type="number"
                        min={1}
                        max={60}
                        value={stepsCount}
                        onChange={(event) =>
                          setStepsCount(Math.max(1, Math.min(60, Number(event.target.value) || 1)))
                        }
                      />
                    </label>
                    <label className="redraw-editor__mini-field">
                      <span>{t("Mask expand (px)")}</span>
                      <input
                        type="number"
                        min={0}
                        max={48}
                        value={dilatePx}
                        onChange={(event) =>
                          setDilatePx(Math.max(0, Math.min(48, Number(event.target.value) || 0)))
                        }
                      />
                    </label>
                    <label className="redraw-editor__mini-field">
                      <span>{t("Feather blur (px)")}</span>
                      <input
                        type="number"
                        min={0}
                        max={48}
                        value={featherPx}
                        onChange={(event) =>
                          setFeatherPx(Math.max(0, Math.min(48, Number(event.target.value) || 0)))
                        }
                      />
                    </label>
                  </div>

                  <label className="redraw-editor__checkbox">
                    <input
                      type="checkbox"
                      checked={colorMatch}
                      onChange={(event) => setColorMatch(event.target.checked)}
                    />
                    <span>{t("Color match boundary")}</span>
                  </label>

                  <label className="redraw-editor__mini-field">
                    <span>{t("Seed (optional)")}</span>
                    <input
                      type="text"
                      inputMode="numeric"
                      placeholder={t("Random")}
                      value={seedInput}
                      onChange={(event) => setSeedInput(event.target.value)}
                    />
                  </label>
                </div>
              )}
            </div>

            <div className="redraw-editor__cta">
              <button
                type="button"
                className="button button--primary redraw-editor__run-btn"
                disabled={!canRedraw}
                aria-busy={redrawing}
                onClick={() => void handleRedraw()}
              >
                {redrawing ? (
                  <LoaderCircle size={16} className="spin" aria-hidden="true" />
                ) : (
                  <Sparkles size={16} aria-hidden="true" />
                )}
                <span>
                  {redrawing
                    ? t("Redrawing region…")
                    : !customMaskDirty && selectedDetectedRegions.length > 1
                      ? t("Redraw {count} regions", {
                          count: selectedDetectedRegions.length,
                        })
                      : t("Redraw selection")}
                </span>
              </button>
            </div>
          </aside>
        </div>
      </section>
    </div>
  );

  return createPortal(modal, document.body);
}
