import { useCallback, useEffect, useRef, useState } from "react";

export interface ZoomPoint {
  x: number;
  y: number;
}

export interface ZoomRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

export interface UseZoomPanOptions {
  /** Element whose bounds determine fit size & pan clamping (fallback: viewport). */
  containerRef: React.RefObject<HTMLElement | null>;
  /** Natural image dimensions for accurate 1:1 actual-pixel zoom & pan clamping. */
  naturalWidth?: number;
  naturalHeight?: number;
  /** Reset zoom & pan whenever this key changes (e.g. active image or turn id). */
  resetKey?: string | number | null;
  /** Disable wheel zoom (e.g. while a nested modal or pending state is active). */
  disabled?: boolean;
  /** Ignore wheel/gesture events originating inside matching HUD/control targets. */
  ignoreTarget?: (target: EventTarget | null) => boolean;
  /** Called whenever scale changes (e.g. to trigger auto full-resolution loading). */
  onScaleChange?: (scale: number) => void;
  /** Called on user zoom/pan activity (e.g. to wake auto-hiding HUD). */
  onActivity?: () => void;
  /** Optional custom anchor rect resolver for multi-tile synchronized stages. */
  resolveAnchorRect?: (target: EventTarget | null) => ZoomRect | null;
  minScale?: number;
  baseMaxScale?: number;
  zoomStep?: number;
}

export const DEFAULT_MIN_SCALE = 1;
export const DEFAULT_BASE_MAX_SCALE = 5;
export const DEFAULT_ZOOM_STEP = 1.35;

export function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

/** The zoom commands every image stage answers to from the keyboard. */
export type ZoomKeyAction =
  | "zoomIn"
  | "zoomOut"
  | "resetZoom"
  | "toggleActualSize"
  | "toggleQuickZoom";

/** The shared zoom shortcut for a key: +/=, -/_, 0 (fit), 1 (1:1), Z (quick zoom). */
export function zoomKeyAction(key: string): ZoomKeyAction | null {
  switch (key) {
    case "+":
    case "=":
      return "zoomIn";
    case "-":
    case "_":
      return "zoomOut";
    case "0":
      return "resetZoom";
    case "1":
      return "toggleActualSize";
    case "z":
    case "Z":
      return "toggleQuickZoom";
    default:
      return null;
  }
}

export function useZoomPan({
  containerRef,
  naturalWidth = 0,
  naturalHeight = 0,
  resetKey,
  disabled = false,
  ignoreTarget,
  onScaleChange,
  onActivity,
  resolveAnchorRect,
  minScale = DEFAULT_MIN_SCALE,
  baseMaxScale = DEFAULT_BASE_MAX_SCALE,
  zoomStep = DEFAULT_ZOOM_STEP,
}: UseZoomPanOptions) {
  const [scale, setScale] = useState(minScale);
  const [pan, setPan] = useState<ZoomPoint>({ x: 0, y: 0 });
  const [animatedZoom, setAnimatedZoom] = useState(false);
  const [dragging, setDragging] = useState(false);

  const scaleRef = useRef(scale);
  const panRef = useRef(pan);
  scaleRef.current = scale;
  panRef.current = pan;

  const onScaleChangeRef = useRef(onScaleChange);
  const onActivityRef = useRef(onActivity);
  const ignoreTargetRef = useRef(ignoreTarget);
  const resolveAnchorRectRef = useRef(resolveAnchorRect);
  onScaleChangeRef.current = onScaleChange;
  onActivityRef.current = onActivity;
  ignoreTargetRef.current = ignoreTarget;
  resolveAnchorRectRef.current = resolveAnchorRect;

  const stageMetrics = useCallback(
    (overrideRect?: ZoomRect | null) => {
      const rect = overrideRect ?? containerRef.current?.getBoundingClientRect();
      const stageW =
        rect && rect.width > 0 ? rect.width : window.innerWidth || 1024;
      const stageH =
        rect && rect.height > 0 ? rect.height : window.innerHeight || 768;
      const hasNatural = naturalWidth > 0 && naturalHeight > 0;
      const imgW = hasNatural ? naturalWidth : stageW;
      const imgH = hasNatural ? naturalHeight : stageH;
      const imgAspect = imgW / Math.max(1, imgH);
      const stageAspect = stageW / Math.max(1, stageH);
      const fitW = imgAspect > stageAspect ? stageW : stageH * imgAspect;
      const fitH = imgAspect > stageAspect ? stageW / imgAspect : stageH;
      const actualScale = hasNatural && fitW > 0 ? imgW / fitW : 2;
      const maxScale = Math.max(
        baseMaxScale,
        Math.min(8, Math.ceil(actualScale * 1.5)),
      );
      return {
        left: rect?.left ?? 0,
        top: rect?.top ?? 0,
        stageW,
        stageH,
        fitW,
        fitH,
        actualScale,
        maxScale,
      };
    },
    [baseMaxScale, containerRef, naturalHeight, naturalWidth],
  );

  const clampPan = useCallback(
    (
      nextPan: ZoomPoint,
      nextScale: number,
      overrideRect?: ZoomRect | null,
    ): ZoomPoint => {
      if (nextScale <= minScale + 0.005) {
        return { x: 0, y: 0 };
      }
      const { stageW, stageH, fitW, fitH } = stageMetrics(overrideRect);
      const maxX = Math.max(0, (fitW * nextScale - stageW) / 2);
      const maxY = Math.max(0, (fitH * nextScale - stageH) / 2);
      return {
        x: clamp(nextPan.x, -maxX, maxX),
        y: clamp(nextPan.y, -maxY, maxY),
      };
    },
    [minScale, stageMetrics],
  );

  const setTransform = useCallback(
    (nextScale: number, nextPan: ZoomPoint, animate = false) => {
      setAnimatedZoom(animate);
      scaleRef.current = nextScale;
      panRef.current = nextPan;
      setScale(nextScale);
      setPan(nextPan);
      onScaleChangeRef.current?.(nextScale);
    },
    [],
  );

  const applyZoom = useCallback(
    (
      targetScale: number,
      anchorClient?: ZoomPoint,
      options?: { animate?: boolean; anchorRect?: ZoomRect | null },
    ) => {
      const { left, top, stageW, stageH, maxScale } = stageMetrics(
        options?.anchorRect,
      );
      const oldScale = scaleRef.current;
      const clampedScale =
        targetScale <= minScale + 0.03
          ? minScale
          : clamp(targetScale, minScale, maxScale);
      let nextPan: ZoomPoint = { x: 0, y: 0 };
      if (clampedScale > minScale) {
        const ratio = clampedScale / oldScale;
        if (anchorClient) {
          const dx = anchorClient.x - (left + stageW / 2);
          const dy = anchorClient.y - (top + stageH / 2);
          nextPan = clampPan(
            {
              x: dx - (dx - panRef.current.x) * ratio,
              y: dy - (dy - panRef.current.y) * ratio,
            },
            clampedScale,
            options?.anchorRect,
          );
        } else {
          nextPan = clampPan(
            {
              x: panRef.current.x * ratio,
              y: panRef.current.y * ratio,
            },
            clampedScale,
            options?.anchorRect,
          );
        }
      }
      setTransform(clampedScale, nextPan, Boolean(options?.animate));
    },
    [clampPan, minScale, setTransform, stageMetrics],
  );

  const resetZoom = useCallback(() => {
    applyZoom(minScale, undefined, { animate: true });
  }, [applyZoom, minScale]);

  const zoomIn = useCallback(() => {
    applyZoom(scaleRef.current * zoomStep, undefined, { animate: true });
  }, [applyZoom, zoomStep]);

  const zoomOut = useCallback(() => {
    applyZoom(scaleRef.current / zoomStep, undefined, { animate: true });
  }, [applyZoom, zoomStep]);

  const computeOneToOneScale = useCallback(
    (overrideRect?: ZoomRect | null) => {
      const { actualScale, maxScale } = stageMetrics(overrideRect);
      const target = actualScale > 1.15 ? actualScale : 2;
      return clamp(target, 1.5, maxScale);
    },
    [stageMetrics],
  );

  const toggleActualSize = useCallback(
    (anchorClient?: ZoomPoint, anchorRect?: ZoomRect | null) => {
      const target = computeOneToOneScale(anchorRect);
      if (Math.abs(scaleRef.current - target) < 0.12) {
        applyZoom(minScale, undefined, { animate: true, anchorRect });
      } else {
        applyZoom(target, anchorClient, { animate: true, anchorRect });
      }
    },
    [applyZoom, computeOneToOneScale, minScale],
  );

  const toggleQuickZoom = useCallback(
    (anchorClient?: ZoomPoint, anchorRect?: ZoomRect | null) => {
      if (scaleRef.current > minScale + 0.05) {
        applyZoom(minScale, undefined, { animate: true, anchorRect });
      } else {
        applyZoom(computeOneToOneScale(anchorRect), anchorClient, {
          animate: true,
          anchorRect,
        });
      }
    },
    [applyZoom, computeOneToOneScale, minScale],
  );

  const panBy = useCallback(
    (
      originPan: ZoomPoint,
      dx: number,
      dy: number,
      overrideRect?: ZoomRect | null,
    ) => {
      const nextPan = clampPan(
        { x: originPan.x + dx, y: originPan.y + dy },
        scaleRef.current,
        overrideRect,
      );
      panRef.current = nextPan;
      setPan(nextPan);
    },
    [clampPan],
  );

  // Reset zoom and pan when active target changes.
  useEffect(() => {
    scaleRef.current = minScale;
    panRef.current = { x: 0, y: 0 };
    setAnimatedZoom(false);
    setDragging(false);
    setScale(minScale);
    setPan({ x: 0, y: 0 });
  }, [minScale, resetKey]);

  // Keep pan clamped when container resizes.
  useEffect(() => {
    const node = containerRef.current;
    if (!node) return undefined;
    const reclamp = () => {
      if (scaleRef.current <= minScale + 0.005) return;
      const nextPan = clampPan(panRef.current, scaleRef.current);
      panRef.current = nextPan;
      setPan(nextPan);
    };
    if (typeof ResizeObserver !== "undefined") {
      const observer = new ResizeObserver(reclamp);
      observer.observe(node);
      return () => observer.disconnect();
    }
    window.addEventListener("resize", reclamp);
    return () => window.removeEventListener("resize", reclamp);
  }, [clampPan, containerRef, minScale]);

  // Non-passive wheel listener for smooth cursor-anchored zooming without page scroll.
  useEffect(() => {
    const node = containerRef.current;
    if (!node) return undefined;
    const onWheel = (event: WheelEvent) => {
      if (disabled || ignoreTargetRef.current?.(event.target)) {
        return;
      }
      event.preventDefault();
      onActivityRef.current?.();
      const factor = Math.exp(
        -event.deltaY * (event.ctrlKey ? 0.008 : 0.0024),
      );
      const anchorRect = resolveAnchorRectRef.current?.(event.target) ?? null;
      applyZoom(
        scaleRef.current * factor,
        { x: event.clientX, y: event.clientY },
        { animate: false, anchorRect },
      );
    };
    node.addEventListener("wheel", onWheel, { passive: false });
    return () => node.removeEventListener("wheel", onWheel);
  }, [applyZoom, containerRef, disabled]);

  const isZoomed = scale > minScale + 0.01;
  const isActualSize =
    isZoomed && Math.abs(scale - computeOneToOneScale()) < 0.12;
  const zoomPercent = Math.round(scale * 100);
  const transformStyle = isZoomed
    ? {
        transform: `translate3d(${pan.x}px, ${pan.y}px, 0) scale(${scale})`,
      }
    : undefined;

  return {
    scale,
    pan,
    scaleRef,
    panRef,
    animatedZoom,
    setAnimatedZoom,
    dragging,
    setDragging,
    isZoomed,
    isActualSize,
    zoomPercent,
    transformStyle,
    stageMetrics,
    clampPan,
    setTransform,
    applyZoom,
    zoomIn,
    zoomOut,
    resetZoom,
    computeOneToOneScale,
    toggleActualSize,
    toggleQuickZoom,
    panBy,
  };
}
