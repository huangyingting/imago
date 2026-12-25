import {
  ChevronLeft,
  ChevronRight,
  CircleAlert,
  Download,
  GalleryHorizontalEnd,
  Heart,
  Info,
  LoaderCircle,
  Maximize,
  Minimize,
  Minus,
  PanelRightClose,
  PanelRightOpen,
  Plus,
  RotateCcw,
  X,
} from "lucide-react";
import {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from "react";
import type {
  MouseEvent as ReactMouseEvent,
  PointerEvent as ReactPointerEvent,
} from "react";

import { useI18n } from "../i18n";
import { fileName } from "../lib/format";
import type { ImageSource } from "../lib/images";
import type { ImageRecord } from "../types/api";
import { LightboxFilmstrip } from "./LightboxFilmstrip";
import { Tooltip } from "./Tooltip";

const MIN_SCALE = 1;
const BASE_MAX_SCALE = 5;
const ZOOM_STEP = 1.35;
const HUD_IDLE_MS = 2200;
const DOUBLE_TAP_MS = 300;
const DOUBLE_TAP_DISTANCE = 28;
const SWIPE_HORIZONTAL_THRESHOLD = 56;
const SWIPE_VERTICAL_OPEN_THRESHOLD = 56;
const SWIPE_VERTICAL_CLOSE_THRESHOLD = 84;
const SWIPE_DIRECTION_RATIO = 1.4;
const SWIPE_TIMEOUT_MS = 800;

export interface LightboxStageHandle {
  zoomIn: () => void;
  zoomOut: () => void;
  resetZoom: () => void;
  toggleActualSize: () => void;
  toggleQuickZoom: () => void;
  wakeHud: () => void;
}

interface LightboxStageProps {
  image: ImageRecord;
  imageRevision: string;
  placeholder: ImageSource;
  preview: ImageSource;
  altText: string;
  previewLoaded: boolean;
  previewFailed: boolean;
  fullRequested: boolean;
  fullLoaded: boolean;
  offersFullResolution: boolean;
  onPreviewLoad: () => void;
  onPreviewError: () => void;
  onFullLoad: () => void;
  onFullError: () => void;
  onRequestFull: () => void;
  infoOpen: boolean;
  isMobile: boolean;
  deleting: boolean;
  interactionDisabled: boolean;
  onToggleInfo: () => void;
  onClose: () => void;
  onPrevious?: (() => void) | null;
  onNext?: (() => void) | null;
  position?: number;
  total?: number;
  onToggleFavorite?: (image: ImageRecord) => void;
  favoritePending?: boolean;
  fullscreenSupported: boolean;
  isFullscreen: boolean;
  onToggleFullscreen: () => void;
  items?: readonly ImageRecord[];
  onSelectImage?: (image: ImageRecord) => void;
  filmstripOpen: boolean;
  onToggleFilmstrip: () => void;
}

interface Point {
  x: number;
  y: number;
}

interface PointerOrigin {
  id: number;
  x: number;
  y: number;
  at: number;
  pointerType: string;
  panStart: Point;
  moved: boolean;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function isHudTarget(target: EventTarget | null): boolean {
  return (
    target instanceof Element &&
    Boolean(target.closest('[data-lightbox-hud="true"], button, a, input, select, textarea'))
  );
}

function distanceBetween(a: Point, b: Point): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

export const LightboxStage = forwardRef<LightboxStageHandle, LightboxStageProps>(
  function LightboxStage(
    {
      image,
      imageRevision,
      placeholder,
      preview,
      altText,
      previewLoaded,
      previewFailed,
      fullRequested,
      fullLoaded,
      offersFullResolution,
      onPreviewLoad,
      onPreviewError,
      onFullLoad,
      onFullError,
      onRequestFull,
      infoOpen,
      isMobile,
      deleting,
      interactionDisabled,
      onToggleInfo,
      onClose,
      onPrevious = null,
      onNext = null,
      position,
      total,
      onToggleFavorite,
      favoritePending = false,
      fullscreenSupported,
      isFullscreen,
      onToggleFullscreen,
      items,
      onSelectImage,
      filmstripOpen,
      onToggleFilmstrip,
    },
    ref,
  ) {
    const { t } = useI18n();
    const stageRef = useRef<HTMLDivElement>(null);
    const [scale, setScale] = useState(MIN_SCALE);
    const [pan, setPan] = useState<Point>({ x: 0, y: 0 });
    const [animatedZoom, setAnimatedZoom] = useState(false);
    const [dragging, setDragging] = useState(false);
    const [hudIdle, setHudIdle] = useState(false);

    const scaleRef = useRef(scale);
    const panRef = useRef(pan);
    scaleRef.current = scale;
    panRef.current = pan;

    const autoFullRequestedRef = useRef<string | null>(null);
    const idleTimerRef = useRef<number | null>(null);
    const pointersRef = useRef<Map<number, Point>>(new Map());
    const singleOriginRef = useRef<PointerOrigin | null>(null);
    const pinchRef = useRef<{
      startDistance: number;
      startScale: number;
      startPan: Point;
      startMidpoint: Point;
    } | null>(null);
    const lastTapRef = useRef<{ at: number; x: number; y: number } | null>(null);

    const stageMetrics = useCallback(() => {
      const rect = stageRef.current?.getBoundingClientRect();
      const stageW = rect?.width && rect.width > 0 ? rect.width : window.innerWidth || 1024;
      const stageH = rect?.height && rect.height > 0 ? rect.height : window.innerHeight || 768;
      const imgW = Math.max(1, image.width || 1);
      const imgH = Math.max(1, image.height || 1);
      const imgAspect = imgW / imgH;
      const stageAspect = stageW / stageH;
      const fitW = imgAspect > stageAspect ? stageW : stageH * imgAspect;
      const fitH = imgAspect > stageAspect ? stageW / imgAspect : stageH;
      const actualScale = fitW > 0 ? imgW / fitW : 2;
      const maxScale = Math.max(
        BASE_MAX_SCALE,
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
    }, [image.width, image.height]);

    const clampPan = useCallback(
      (nextPan: Point, nextScale: number): Point => {
        if (nextScale <= MIN_SCALE + 0.005) {
          return { x: 0, y: 0 };
        }
        const { stageW, stageH, fitW, fitH } = stageMetrics();
        const maxX = Math.max(0, (fitW * nextScale - stageW) / 2);
        const maxY = Math.max(0, (fitH * nextScale - stageH) / 2);
        return {
          x: clamp(nextPan.x, -maxX, maxX),
          y: clamp(nextPan.y, -maxY, maxY),
        };
      },
      [stageMetrics],
    );

    const maybeAutoUpgradeFull = useCallback(
      (nextScale: number) => {
        if (
          nextScale > 1.05 &&
          offersFullResolution &&
          !fullRequested &&
          !fullLoaded &&
          autoFullRequestedRef.current !== imageRevision
        ) {
          autoFullRequestedRef.current = imageRevision;
          onRequestFull();
        }
      },
      [fullLoaded, fullRequested, imageRevision, offersFullResolution, onRequestFull],
    );

    const applyZoom = useCallback(
      (
        targetScale: number,
        anchorClient?: Point,
        options?: { animate?: boolean },
      ) => {
        const { left, top, stageW, stageH, maxScale } = stageMetrics();
        const oldScale = scaleRef.current;
        const clampedScale =
          targetScale <= 1.03 ? MIN_SCALE : clamp(targetScale, MIN_SCALE, maxScale);
        let nextPan: Point = { x: 0, y: 0 };
        if (clampedScale > MIN_SCALE) {
          if (anchorClient) {
            const dx = anchorClient.x - (left + stageW / 2);
            const dy = anchorClient.y - (top + stageH / 2);
            const ratio = clampedScale / oldScale;
            nextPan = clampPan(
              {
                x: dx - (dx - panRef.current.x) * ratio,
                y: dy - (dy - panRef.current.y) * ratio,
              },
              clampedScale,
            );
          } else {
            const ratio = clampedScale / oldScale;
            nextPan = clampPan(
              {
                x: panRef.current.x * ratio,
                y: panRef.current.y * ratio,
              },
              clampedScale,
            );
          }
        }
        setAnimatedZoom(Boolean(options?.animate));
        scaleRef.current = clampedScale;
        panRef.current = nextPan;
        setScale(clampedScale);
        setPan(nextPan);
        maybeAutoUpgradeFull(clampedScale);
      },
      [clampPan, maybeAutoUpgradeFull, stageMetrics],
    );

    const resetZoom = useCallback(() => {
      applyZoom(MIN_SCALE, undefined, { animate: true });
    }, [applyZoom]);

    const zoomIn = useCallback(() => {
      applyZoom(scaleRef.current * ZOOM_STEP, undefined, { animate: true });
    }, [applyZoom]);

    const zoomOut = useCallback(() => {
      applyZoom(scaleRef.current / ZOOM_STEP, undefined, { animate: true });
    }, [applyZoom]);

    const computeOneToOneScale = useCallback(() => {
      const { actualScale, maxScale } = stageMetrics();
      const target = actualScale > 1.15 ? actualScale : 2;
      return clamp(target, 1.5, maxScale);
    }, [stageMetrics]);

    const toggleActualSize = useCallback(
      (anchorClient?: Point) => {
        const target = computeOneToOneScale();
        if (Math.abs(scaleRef.current - target) < 0.12) {
          applyZoom(MIN_SCALE, undefined, { animate: true });
        } else {
          applyZoom(target, anchorClient, { animate: true });
        }
      },
      [applyZoom, computeOneToOneScale],
    );

    const toggleQuickZoom = useCallback(
      (anchorClient?: Point) => {
        if (scaleRef.current > 1.05) {
          applyZoom(MIN_SCALE, undefined, { animate: true });
        } else {
          applyZoom(computeOneToOneScale(), anchorClient, { animate: true });
        }
      },
      [applyZoom, computeOneToOneScale],
    );

    const clearIdleTimer = useCallback(() => {
      if (idleTimerRef.current !== null) {
        window.clearTimeout(idleTimerRef.current);
        idleTimerRef.current = null;
      }
    }, []);

    const scheduleIdle = useCallback(() => {
      clearIdleTimer();
      if (infoOpen || interactionDisabled) {
        setHudIdle(false);
        return;
      }
      idleTimerRef.current = window.setTimeout(() => {
        const stage = stageRef.current;
        const activeElement = document.activeElement;
        if (
          stage &&
          activeElement instanceof Element &&
          stage.contains(activeElement) &&
          activeElement.closest('[data-lightbox-hud="true"]')
        ) {
          return;
        }
        setHudIdle(true);
      }, HUD_IDLE_MS);
    }, [clearIdleTimer, infoOpen, interactionDisabled]);

    const wakeHud = useCallback(() => {
      setHudIdle(false);
      scheduleIdle();
    }, [scheduleIdle]);

    useImperativeHandle(
      ref,
      () => ({
        zoomIn,
        zoomOut,
        resetZoom,
        toggleActualSize: () => toggleActualSize(),
        toggleQuickZoom: () => toggleQuickZoom(),
        wakeHud,
      }),
      [resetZoom, toggleActualSize, toggleQuickZoom, wakeHud, zoomIn, zoomOut],
    );

    // Reset zoom/pan and auto-full-res guard whenever the active image changes.
    useEffect(() => {
      scaleRef.current = MIN_SCALE;
      panRef.current = { x: 0, y: 0 };
      setAnimatedZoom(false);
      setDragging(false);
      setScale(MIN_SCALE);
      setPan({ x: 0, y: 0 });
      pointersRef.current.clear();
      singleOriginRef.current = null;
      pinchRef.current = null;
      autoFullRequestedRef.current = null;
    }, [imageRevision]);

    // Keep HUD visible whenever the info drawer opens; auto-fade only in immersion mode.
    useEffect(() => {
      if (infoOpen) {
        clearIdleTimer();
        setHudIdle(false);
      } else {
        scheduleIdle();
      }
      return clearIdleTimer;
    }, [clearIdleTimer, infoOpen, scheduleIdle]);

    // Keep pan within valid bounds when window or stage resizes (e.g. toggling drawer).
    useEffect(() => {
      const stage = stageRef.current;
      if (!stage) return undefined;
      const reclamp = () => {
        if (scaleRef.current <= MIN_SCALE + 0.005) return;
        const nextPan = clampPan(panRef.current, scaleRef.current);
        panRef.current = nextPan;
        setPan(nextPan);
      };
      if (typeof ResizeObserver !== "undefined") {
        const observer = new ResizeObserver(reclamp);
        observer.observe(stage);
        return () => observer.disconnect();
      }
      window.addEventListener("resize", reclamp);
      return () => window.removeEventListener("resize", reclamp);
    }, [clampPan]);

    // Non-passive wheel listener so mouse-wheel / trackpad pinch zooms smoothly without page scroll.
    useEffect(() => {
      const stage = stageRef.current;
      if (!stage) return undefined;
      const onWheel = (event: WheelEvent) => {
        if (interactionDisabled || isHudTarget(event.target)) {
          return;
        }
        event.preventDefault();
        wakeHud();
        const factor = Math.exp(-event.deltaY * (event.ctrlKey ? 0.008 : 0.0024));
        applyZoom(
          scaleRef.current * factor,
          { x: event.clientX, y: event.clientY },
          { animate: false },
        );
      };
      stage.addEventListener("wheel", onWheel, { passive: false });
      return () => stage.removeEventListener("wheel", onWheel);
    }, [applyZoom, interactionDisabled, wakeHud]);

    const handlePointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
      if (interactionDisabled || isHudTarget(event.target)) {
        return;
      }
      if (event.pointerType === "mouse" && event.button !== 0) {
        return;
      }
      wakeHud();
      const point = { x: event.clientX, y: event.clientY };
      pointersRef.current.set(event.pointerId, point);

      if (pointersRef.current.size === 2) {
        const [first, second] = [...pointersRef.current.values()];
        pinchRef.current = {
          startDistance: Math.max(1, distanceBetween(first, second)),
          startScale: scaleRef.current,
          startPan: { ...panRef.current },
          startMidpoint: {
            x: (first.x + second.x) / 2,
            y: (first.y + second.y) / 2,
          },
        };
        singleOriginRef.current = null;
        setDragging(true);
        setAnimatedZoom(false);
        return;
      }

      if (pointersRef.current.size === 1) {
        singleOriginRef.current = {
          id: event.pointerId,
          x: event.clientX,
          y: event.clientY,
          at: Date.now(),
          pointerType: event.pointerType,
          panStart: { ...panRef.current },
          moved: false,
        };
        if (scaleRef.current > MIN_SCALE + 0.02) {
          setDragging(true);
          setAnimatedZoom(false);
          try {
            event.currentTarget.setPointerCapture(event.pointerId);
          } catch {
            // Synthetic events in tests may not carry a capturable pointer.
          }
        }
      }
    };

    const handlePointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
      if (event.pointerType === "mouse" && pointersRef.current.size === 0) {
        if (!infoOpen) {
          wakeHud();
        }
        return;
      }
      if (!pointersRef.current.has(event.pointerId)) {
        return;
      }
      pointersRef.current.set(event.pointerId, {
        x: event.clientX,
        y: event.clientY,
      });

      if (pointersRef.current.size === 2 && pinchRef.current) {
        const [first, second] = [...pointersRef.current.values()];
        const currentDistance = Math.max(1, distanceBetween(first, second));
        const midpoint = {
          x: (first.x + second.x) / 2,
          y: (first.y + second.y) / 2,
        };
        const { left, top, stageW, stageH, maxScale } = stageMetrics();
        const nextScale = clamp(
          pinchRef.current.startScale *
            (currentDistance / pinchRef.current.startDistance),
          MIN_SCALE,
          maxScale,
        );
        const startDx = pinchRef.current.startMidpoint.x - (left + stageW / 2);
        const startDy = pinchRef.current.startMidpoint.y - (top + stageH / 2);
        const curDx = midpoint.x - (left + stageW / 2);
        const curDy = midpoint.y - (top + stageH / 2);
        const ratio = nextScale / pinchRef.current.startScale;
        const nextPan = clampPan(
          {
            x: curDx - (startDx - pinchRef.current.startPan.x) * ratio,
            y: curDy - (startDy - pinchRef.current.startPan.y) * ratio,
          },
          nextScale,
        );
        scaleRef.current = nextScale;
        panRef.current = nextPan;
        setScale(nextScale);
        setPan(nextPan);
        maybeAutoUpgradeFull(nextScale);
        return;
      }

      const origin = singleOriginRef.current;
      if (!origin || origin.id !== event.pointerId) {
        return;
      }
      const dx = event.clientX - origin.x;
      const dy = event.clientY - origin.y;
      if (Math.hypot(dx, dy) > 6) {
        origin.moved = true;
      }
      if (scaleRef.current > MIN_SCALE + 0.02) {
        const nextPan = clampPan(
          {
            x: origin.panStart.x + dx,
            y: origin.panStart.y + dy,
          },
          scaleRef.current,
        );
        panRef.current = nextPan;
        setPan(nextPan);
      }
    };

    const handlePointerUp = (event: ReactPointerEvent<HTMLDivElement>) => {
      pointersRef.current.delete(event.pointerId);
      if (pointersRef.current.size < 2) {
        pinchRef.current = null;
      }

      const origin = singleOriginRef.current;
      if (origin && origin.id === event.pointerId) {
        singleOriginRef.current = null;
        if (dragging) {
          setDragging(false);
          try {
            if (event.currentTarget.hasPointerCapture?.(event.pointerId)) {
              event.currentTarget.releasePointerCapture(event.pointerId);
            }
          } catch {
            // Ignore capture release errors on detached pointers.
          }
        }

        // Touch/pen swipe gestures apply only when fitted to screen (not zoomed/panning).
        if (
          origin.pointerType !== "mouse" &&
          scaleRef.current <= MIN_SCALE + 0.02 &&
          !interactionDisabled
        ) {
          const dx = event.clientX - origin.x;
          const dy = event.clientY - origin.y;
          const elapsed = Date.now() - origin.at;
          if (elapsed <= SWIPE_TIMEOUT_MS) {
            if (
              Math.abs(dx) >= SWIPE_HORIZONTAL_THRESHOLD &&
              Math.abs(dx) >= Math.abs(dy) * SWIPE_DIRECTION_RATIO
            ) {
              const move = dx < 0 ? onNext : onPrevious;
              move?.();
              return;
            }
            if (
              isMobile &&
              !infoOpen &&
              Math.abs(dy) >= Math.abs(dx) * SWIPE_DIRECTION_RATIO
            ) {
              if (dy >= SWIPE_VERTICAL_CLOSE_THRESHOLD && !deleting) {
                onClose();
                return;
              }
              if (dy <= -SWIPE_VERTICAL_OPEN_THRESHOLD) {
                onToggleInfo();
                return;
              }
            }
          }

          // Double-tap on touch toggles Fit <-> 1:1; single tap toggles HUD visibility.
          if (!origin.moved) {
            const now = Date.now();
            const previousTap = lastTapRef.current;
            if (
              previousTap &&
              now - previousTap.at <= DOUBLE_TAP_MS &&
              distanceBetween(previousTap, { x: event.clientX, y: event.clientY }) <=
                DOUBLE_TAP_DISTANCE
            ) {
              lastTapRef.current = null;
              toggleQuickZoom({ x: event.clientX, y: event.clientY });
            } else {
              lastTapRef.current = { at: now, x: event.clientX, y: event.clientY };
              if (!infoOpen) {
                setHudIdle((idle) => {
                  const nextIdle = !idle;
                  if (nextIdle) {
                    clearIdleTimer();
                  } else {
                    scheduleIdle();
                  }
                  return nextIdle;
                });
              }
            }
          }
        }
      } else if (pointersRef.current.size === 0 && dragging) {
        setDragging(false);
      }
    };

    const handlePointerCancel = (event: ReactPointerEvent<HTMLDivElement>) => {
      pointersRef.current.delete(event.pointerId);
      if (pointersRef.current.size < 2) {
        pinchRef.current = null;
      }
      if (singleOriginRef.current?.id === event.pointerId) {
        singleOriginRef.current = null;
      }
      if (pointersRef.current.size === 0) {
        setDragging(false);
      }
    };

    const handleDoubleClick = (event: ReactMouseEvent<HTMLDivElement>) => {
      if (interactionDisabled || isHudTarget(event.target)) {
        return;
      }
      wakeHud();
      toggleQuickZoom({ x: event.clientX, y: event.clientY });
    };

    const isZoomed = scale > MIN_SCALE + 0.02;
    const oneToOneScale = computeOneToOneScale();
    const isActualSize = Math.abs(scale - oneToOneScale) < 0.12 && isZoomed;
    const zoomPercent = `${Math.round(scale * 100)}%`;
    const hasFilmstripItems = Boolean(items && items.length > 1 && onSelectImage);
    const showFilmstrip = hasFilmstripItems && filmstripOpen;
    const showStageClose = !infoOpen || isMobile;
    const resolutionLabel = fullLoaded
      ? t("Full")
      : fullRequested
        ? t("Loading original")
        : t("Preview");

    return (
      <div
        ref={stageRef}
        className="image-detail__stage"
        data-zoomed={isZoomed ? "true" : "false"}
        data-dragging={dragging ? "true" : "false"}
        data-hud-idle={hudIdle ? "true" : "false"}
        data-filmstrip-open={showFilmstrip ? "true" : "false"}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerCancel}
        onDoubleClick={handleDoubleClick}
      >
        <div
          className={`viewer ${previewLoaded ? "is-preview-ready" : ""} ${
            fullLoaded ? "is-full-ready" : ""
          }`}
          aria-busy={
            (!previewLoaded && !previewFailed && !fullLoaded) ||
            (fullRequested && !fullLoaded)
          }
        >
          <div className="viewer__frame">
            <div
              className={`viewer__canvas ${animatedZoom ? "is-animated" : ""}`.trim()}
              style={{
                transform: `translate3d(${pan.x}px, ${pan.y}px, 0) scale(${scale})`,
              }}
            >
              <img
                key={`placeholder-${imageRevision}`}
                className="viewer__layer viewer__layer--placeholder"
                src={placeholder.src}
                alt=""
                aria-hidden="true"
                decoding="async"
                draggable={false}
              />
              <img
                key={`preview-${imageRevision}`}
                className={`viewer__layer viewer__layer--preview ${
                  previewLoaded ? "is-loaded" : ""
                }`}
                src={preview.src}
                width={preview.width}
                height={preview.height}
                alt={altText}
                decoding="async"
                draggable={false}
                onLoad={onPreviewLoad}
                onError={onPreviewError}
              />
              {fullRequested && (
                <img
                  key={`full-${imageRevision}`}
                  className={`viewer__layer viewer__layer--full ${
                    fullLoaded ? "is-loaded" : ""
                  }`}
                  src={image.urls.image}
                  alt=""
                  aria-hidden="true"
                  decoding="async"
                  draggable={false}
                  onLoad={onFullLoad}
                  onError={onFullError}
                />
              )}
            </div>

            {previewFailed && !fullLoaded && (
              <div className="viewer__error" role="alert" data-lightbox-hud="true">
                <CircleAlert size={22} aria-hidden="true" />
                <p>{t("Could not load image preview")}</p>
                <button
                  type="button"
                  className="button button--secondary button--small"
                  onClick={onRequestFull}
                  disabled={fullRequested}
                  aria-busy={fullRequested}
                >
                  {fullRequested && (
                    <LoaderCircle
                      size={14}
                      className="spin"
                      aria-hidden="true"
                    />
                  )}
                  {t("Load original")}
                </button>
              </div>
            )}
          </div>
        </div>

        {/* Top-left floating counter & resolution status */}
        <div
          className="image-detail__stage-meta"
          data-lightbox-hud="true"
          onPointerEnter={clearIdleTimer}
          onPointerLeave={scheduleIdle}
        >
          {position !== undefined && total !== undefined && total > 0 && (
            <span className="image-detail__stage-pill image-detail__stage-counter">
              {position} / {total}
            </span>
          )}
          <span
            className={`image-detail__stage-pill image-detail__stage-quality ${
              fullLoaded ? "is-full" : ""
            }`.trim()}
          >
            {fullRequested && !fullLoaded && (
              <LoaderCircle size={12} className="spin" aria-hidden="true" />
            )}
            <span>{resolutionLabel}</span>
          </span>
        </div>

        {/* Top-right floating quick actions */}
        <div
          className="image-detail__stage-hud"
          data-lightbox-hud="true"
          onPointerEnter={clearIdleTimer}
          onPointerLeave={scheduleIdle}
        >
          {(!infoOpen || isMobile) && onToggleFavorite && (
            <Tooltip
              label={
                image.favorite ? t("Remove from saved") : t("Save this image")
              }
              placement="bottom"
            >
              <button
                type="button"
                className={`image-detail__stage-btn ${
                  image.favorite ? "is-favorite" : ""
                }`.trim()}
                onClick={() => onToggleFavorite(image)}
                disabled={favoritePending}
                aria-busy={favoritePending}
                aria-pressed={image.favorite === true}
                aria-keyshortcuts="F"
                aria-label={
                  image.favorite
                    ? t("Remove from saved")
                    : t("Save this image")
                }
              >
                <Heart size={16} aria-hidden="true" />
              </button>
            </Tooltip>
          )}

          <Tooltip label={t("Download original")} placement="bottom">
            <a
              className="image-detail__stage-btn"
              href={image.urls.image}
              download={fileName(image.path)}
              aria-label={t("Download original")}
            >
              <Download size={16} aria-hidden="true" />
            </a>
          </Tooltip>

          {fullscreenSupported && (
            <Tooltip
              label={isFullscreen ? t("Exit fullscreen") : t("Enter fullscreen")}
              placement="bottom"
            >
              <button
                type="button"
                className="image-detail__stage-btn"
                onClick={onToggleFullscreen}
                aria-pressed={isFullscreen}
                aria-label={
                  isFullscreen ? t("Exit fullscreen") : t("Enter fullscreen")
                }
              >
                {isFullscreen ? (
                  <Minimize size={16} aria-hidden="true" />
                ) : (
                  <Maximize size={16} aria-hidden="true" />
                )}
              </button>
            </Tooltip>
          )}

          <Tooltip
            label={infoOpen ? t("Hide details") : t("Show details")}
            placement="bottom"
          >
            <button
              type="button"
              className={`image-detail__stage-btn image-detail__info-toggle ${
                infoOpen ? "is-active" : ""
              }`.trim()}
              onClick={onToggleInfo}
              aria-pressed={!infoOpen}
              aria-keyshortcuts="I"
              aria-label={infoOpen ? t("Hide details") : t("Show details")}
            >
              {isMobile ? (
                <Info size={16} aria-hidden="true" />
              ) : infoOpen ? (
                <PanelRightClose size={16} aria-hidden="true" />
              ) : (
                <PanelRightOpen size={16} aria-hidden="true" />
              )}
            </button>
          </Tooltip>

          {showStageClose && (
            <Tooltip label={t("Close")} placement="bottom">
              <button
                type="button"
                className="image-detail__stage-btn"
                onClick={onClose}
                disabled={deleting}
                aria-label={t("Close")}
              >
                <X size={16} aria-hidden="true" />
              </button>
            </Tooltip>
          )}
        </div>

        {/* Floating left / right edge navigation arrows (available in both split and immersion modes) */}
        {onPrevious && (
          <button
            type="button"
            data-lightbox-hud="true"
            className="image-detail__stage-nav image-detail__stage-nav--prev"
            onClick={onPrevious}
            onPointerEnter={clearIdleTimer}
            onPointerLeave={scheduleIdle}
            aria-label={t("Previous image")}
          >
            <ChevronLeft size={20} aria-hidden="true" />
          </button>
        )}
        {onNext && (
          <button
            type="button"
            data-lightbox-hud="true"
            className="image-detail__stage-nav image-detail__stage-nav--next"
            onClick={onNext}
            onPointerEnter={clearIdleTimer}
            onPointerLeave={scheduleIdle}
            aria-label={t("Next image")}
          >
            <ChevronRight size={20} aria-hidden="true" />
          </button>
        )}

        {/* Bottom floating zoom pill + optional filmstrip */}
        <div
          className="image-detail__stage-bottom"
          data-lightbox-hud="true"
          onPointerEnter={clearIdleTimer}
          onPointerLeave={scheduleIdle}
        >
          <div className="lightbox-zoom-bar" role="toolbar" aria-label={t("Zoom in")}>
            <Tooltip label={t("Zoom out")} placement="top">
              <button
                type="button"
                className="lightbox-zoom-bar__btn"
                onClick={zoomOut}
                disabled={!isZoomed}
                aria-label={t("Zoom out")}
                aria-keyshortcuts="-"
              >
                <Minus size={14} aria-hidden="true" />
              </button>
            </Tooltip>

            <Tooltip
              label={isZoomed ? t("Reset zoom") : t("Actual size (1:1)")}
              placement="top"
            >
              <button
                type="button"
                className={`lightbox-zoom-bar__readout ${
                  isZoomed ? "is-active" : ""
                }`.trim()}
                onClick={() => (isZoomed ? resetZoom() : toggleActualSize())}
                aria-label={isZoomed ? t("Reset zoom") : t("Actual size (1:1)")}
                aria-keyshortcuts="0"
              >
                {isZoomed ? zoomPercent : t("Fit")}
              </button>
            </Tooltip>

            <Tooltip label={t("Zoom in")} placement="top">
              <button
                type="button"
                className="lightbox-zoom-bar__btn"
                onClick={zoomIn}
                aria-label={t("Zoom in")}
                aria-keyshortcuts="+"
              >
                <Plus size={14} aria-hidden="true" />
              </button>
            </Tooltip>

            <span className="lightbox-zoom-bar__sep" aria-hidden="true" />

            <Tooltip label={t("Actual size (1:1)")} placement="top">
              <button
                type="button"
                className={`lightbox-zoom-bar__chip ${
                  isActualSize ? "is-active" : ""
                }`.trim()}
                onClick={() => toggleActualSize()}
                aria-pressed={isActualSize}
                aria-label={t("Actual size (1:1)")}
                aria-keyshortcuts="1"
              >
                1:1
              </button>
            </Tooltip>

            {isZoomed && (
              <Tooltip label={t("Reset zoom")} placement="top">
                <button
                  type="button"
                  className="lightbox-zoom-bar__btn"
                  onClick={resetZoom}
                  aria-label={t("Reset zoom")}
                >
                  <RotateCcw size={13} aria-hidden="true" />
                </button>
              </Tooltip>
            )}

            {hasFilmstripItems && (
              <>
                <span className="lightbox-zoom-bar__sep" aria-hidden="true" />
                <Tooltip
                  label={
                    filmstripOpen ? t("Hide filmstrip") : t("Show filmstrip")
                  }
                  placement="top"
                >
                  <button
                    type="button"
                    className={`lightbox-zoom-bar__btn ${
                      filmstripOpen ? "is-active" : ""
                    }`.trim()}
                    onClick={onToggleFilmstrip}
                    aria-pressed={filmstripOpen}
                    aria-keyshortcuts="T"
                    aria-label={
                      filmstripOpen ? t("Hide filmstrip") : t("Show filmstrip")
                    }
                  >
                    <GalleryHorizontalEnd size={14} aria-hidden="true" />
                  </button>
                </Tooltip>
              </>
            )}
          </div>

          {showFilmstrip && items && onSelectImage && (
            <LightboxFilmstrip
              items={items}
              activeId={image.id}
              onSelect={onSelectImage}
            />
          )}
        </div>
      </div>
    );
  },
);
