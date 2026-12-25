import {
  Check,
  ChevronLeft,
  ChevronRight,
  CircleAlert,
  Download,
  Ellipsis,
  GalleryHorizontalEnd,
  Heart,
  ImagePlus,
  Info,
  LoaderCircle,
  Maximize,
  Maximize2,
  MessageSquareText,
  MessagesSquare,
  Minimize,
  Minus,
  Plus,
  ScanFace,
  Scissors,
  Sparkles,
  Trash2,
  Wand2,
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
  ReactNode,
  RefObject,
} from "react";

import { serviceLabel, useI18n } from "../i18n";
import { useDismissiblePopover } from "../hooks/useDismissiblePopover";
import {
  DEFAULT_BASE_MAX_SCALE,
  DEFAULT_MIN_SCALE,
  DEFAULT_ZOOM_STEP,
  useZoomPan,
  type ZoomPoint,
} from "../hooks/useZoomPan";
import { fileName, formatBytes } from "../lib/format";
import type { ImageSource } from "../lib/images";
import type { ImageRecord, StudioWorkflowDefinition } from "../types/api";
import { LightboxFilmstrip } from "./LightboxFilmstrip";
import { Tooltip } from "./Tooltip";

const MIN_SCALE = DEFAULT_MIN_SCALE;
const BASE_MAX_SCALE = DEFAULT_BASE_MAX_SCALE;
const ZOOM_STEP = DEFAULT_ZOOM_STEP;
const HUD_IDLE_MS = 1800;
const HUD_WAKE_MOVE_THRESHOLD = 6;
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
  toggleHud: () => void;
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
  closeButtonRef?: RefObject<HTMLButtonElement | null>;
  onOpenChatEdit?: () => void;
  onRemix?: () => void;
  onOpenRedraw?: () => void;
  editWorkflows?: readonly StudioWorkflowDefinition[];
  sendingEdit?: string | null;
  onSelectEditWorkflow?: (workflowId: string) => void;
  onSendToWorkflow?: () => void;
  onDescribe?: () => void;
  describing?: boolean;
  onRequestDelete?: () => void;
  draftPromote?: ReactNode;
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

function isKeyboardFocused(element: Element): boolean {
  try {
    return element.matches(":focus-visible");
  } catch {
    return false;
  }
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
      closeButtonRef,
      onOpenChatEdit,
      onRemix,
      onOpenRedraw,
      editWorkflows = [],
      sendingEdit = null,
      onSelectEditWorkflow,
      onSendToWorkflow,
      onDescribe,
      describing = false,
      onRequestDelete,
      draftPromote,
    },
    ref,
  ) {
    const { locale, t } = useI18n();
    const stageRef = useRef<HTMLDivElement>(null);
    const moreContainerRef = useRef<HTMLDivElement>(null);
    const moreTriggerRef = useRef<HTMLButtonElement>(null);
    const [hudIdle, setHudIdle] = useState(false);
    const [moreMenuOpen, setMoreMenuOpen] = useState(false);

    const { onBlur: handleMoreBlur, onTriggerKeyDown: handleMoreTriggerKeyDown } =
      useDismissiblePopover({
        open: moreMenuOpen,
        containerRef: moreContainerRef,
        triggerRef: moreTriggerRef,
        onOpen: () => setMoreMenuOpen(true),
        onClose: () => setMoreMenuOpen(false),
        initialFocusSelector: '[role="menuitem"]:not(:disabled)',
        keyboardNavigation: true,
      });

    const idleTimerRef = useRef<number | null>(null);
    const hudIdleRef = useRef(false);
    const lastPointerRef = useRef<Point | null>(null);
    const idlePointerRef = useRef<Point | null>(null);
    const pointersRef = useRef<Map<number, ZoomPoint>>(new Map());
    const singleOriginRef = useRef<PointerOrigin | null>(null);
    const pinchRef = useRef<{
      startDistance: number;
      startScale: number;
      startPan: ZoomPoint;
      startMidpoint: ZoomPoint;
    } | null>(null);
    const lastTapRef = useRef<{ at: number; x: number; y: number } | null>(null);

    const setIdleState = useCallback((nextIdle: boolean) => {
      hudIdleRef.current = nextIdle;
      if (nextIdle) {
        idlePointerRef.current = lastPointerRef.current
          ? { ...lastPointerRef.current }
          : null;
      } else {
        idlePointerRef.current = null;
      }
      setHudIdle(nextIdle);
    }, []);

    const clearIdleTimer = useCallback(() => {
      if (idleTimerRef.current !== null) {
        window.clearTimeout(idleTimerRef.current);
        idleTimerRef.current = null;
      }
    }, []);

    const scheduleIdle = useCallback(() => {
      clearIdleTimer();
      if (infoOpen || moreMenuOpen || interactionDisabled) {
        setIdleState(false);
        return;
      }
      idleTimerRef.current = window.setTimeout(() => {
        const stage = stageRef.current;
        const activeElement = document.activeElement;
        if (
          stage &&
          activeElement instanceof Element &&
          stage.contains(activeElement) &&
          activeElement.closest('[data-lightbox-hud="true"]') &&
          isKeyboardFocused(activeElement)
        ) {
          return;
        }
        setIdleState(true);
      }, HUD_IDLE_MS);
    }, [clearIdleTimer, infoOpen, interactionDisabled, moreMenuOpen, setIdleState]);

    const wakeHud = useCallback(() => {
      setIdleState(false);
      scheduleIdle();
    }, [scheduleIdle, setIdleState]);

    const toggleHud = useCallback(() => {
      if (infoOpen || moreMenuOpen || interactionDisabled) {
        return;
      }
      if (hudIdleRef.current) {
        wakeHud();
      } else {
        clearIdleTimer();
        setIdleState(true);
      }
    }, [clearIdleTimer, infoOpen, interactionDisabled, moreMenuOpen, setIdleState, wakeHud]);

    const {
      scale,
      pan,
      scaleRef,
      panRef,
      animatedZoom,
      setAnimatedZoom,
      dragging,
      setDragging,
      stageMetrics,
      clampPan,
      setTransform,
      zoomIn,
      zoomOut,
      resetZoom,
      toggleActualSize,
      toggleQuickZoom,
      panBy,
    } = useZoomPan({
      containerRef: stageRef,
      naturalWidth: image.width,
      naturalHeight: image.height,
      resetKey: imageRevision,
      disabled: interactionDisabled,
      ignoreTarget: isHudTarget,
      onActivity: wakeHud,
      minScale: MIN_SCALE,
      baseMaxScale: BASE_MAX_SCALE,
      zoomStep: ZOOM_STEP,
    });

    const computeOneToOneScale = useCallback(() => {
      const { actualScale, maxScale } = stageMetrics();
      const target = actualScale > 1.15 ? actualScale : 2;
      return clamp(target, 1.5, maxScale);
    }, [stageMetrics]);

    useImperativeHandle(
      ref,
      () => ({
        zoomIn,
        zoomOut,
        resetZoom,
        toggleActualSize: () => toggleActualSize(),
        toggleQuickZoom: () => toggleQuickZoom(),
        wakeHud,
        toggleHud,
      }),
      [resetZoom, toggleActualSize, toggleHud, toggleQuickZoom, wakeHud, zoomIn, zoomOut],
    );

    // Reset transient gesture refs whenever active image changes.
    useEffect(() => {
      pointersRef.current.clear();
      singleOriginRef.current = null;
      pinchRef.current = null;
      setMoreMenuOpen(false);
    }, [imageRevision]);

    // Keep HUD visible whenever the info drawer or overflow menu opens; auto-fade only in immersion mode.
    useEffect(() => {
      if (infoOpen || moreMenuOpen) {
        clearIdleTimer();
        setIdleState(false);
      } else {
        scheduleIdle();
      }
      return clearIdleTimer;
    }, [clearIdleTimer, infoOpen, moreMenuOpen, scheduleIdle, setIdleState]);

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
      const nextPoint = { x: event.clientX, y: event.clientY };
      lastPointerRef.current = nextPoint;
      if (event.pointerType === "mouse" && pointersRef.current.size === 0) {
        if (!infoOpen) {
          if (hudIdleRef.current) {
            if (
              !idlePointerRef.current ||
              distanceBetween(idlePointerRef.current, nextPoint) >=
                HUD_WAKE_MOVE_THRESHOLD
            ) {
              wakeHud();
            }
          } else {
            scheduleIdle();
          }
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
        setTransform(nextScale, nextPan, false);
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
        panBy(origin.panStart, dx, dy);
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
                toggleHud();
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
    const canLoadFull = (offersFullResolution || previewFailed) && !fullLoaded;
    const hasNavigation = Boolean(
      onPrevious || onNext || (position !== undefined && total !== undefined && total > 1),
    );
    const hasMoreItems = Boolean(
      (isMobile &&
        (onOpenChatEdit ||
          onRemix ||
          onOpenRedraw ||
          onRequestDelete ||
          fullscreenSupported)) ||
      (onSelectEditWorkflow && editWorkflows.length > 0) ||
      onSendToWorkflow ||
      onDescribe,
    );
    const hasCreativeRailGroup = Boolean(
      (!isMobile && (onOpenChatEdit || onRemix || onOpenRedraw)) || hasMoreItems,
    );
    const hudTooltipPlacement = isMobile ? "bottom" : "left";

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

        {/* Right-edge slim vertical HUD on desktop (compact top-right bar on mobile) */}
        <div
          className="image-detail__stage-hud"
          data-lightbox-hud="true"
        >
          <div
            className="image-detail__stage-close"
            onPointerEnter={clearIdleTimer}
            onPointerLeave={scheduleIdle}
          >
            <Tooltip label={t("Close")} placement={hudTooltipPlacement}>
              <button
                ref={closeButtonRef}
                type="button"
                className="image-detail__stage-btn image-detail__stage-btn--close"
                onClick={onClose}
                disabled={deleting}
                aria-label={t("Close image detail")}
              >
                <X size={16} aria-hidden="true" />
              </button>
            </Tooltip>
          </div>

          <div
            className="image-detail__stage-rail"
            role="toolbar"
            aria-label={t("Image actions")}
            onPointerEnter={clearIdleTimer}
            onPointerLeave={scheduleIdle}
          >
            <Tooltip
              label={infoOpen ? t("Hide details") : t("Show details")}
              placement={hudTooltipPlacement}
            >
              <button
                type="button"
                className={`image-detail__rail-btn image-detail__info-toggle ${
                  infoOpen ? "is-active" : ""
                }`.trim()}
                onClick={onToggleInfo}
                aria-pressed={infoOpen}
                aria-keyshortcuts="I"
                aria-label={t("Details")}
              >
                <Info size={16} aria-hidden="true" />
              </button>
            </Tooltip>

            {!isMobile && fullscreenSupported && (
              <Tooltip
                label={isFullscreen ? t("Exit fullscreen") : t("Enter fullscreen")}
                placement={hudTooltipPlacement}
              >
                <button
                  type="button"
                  className={`image-detail__rail-btn ${
                    isFullscreen ? "is-active" : ""
                  }`.trim()}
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

            <span className="image-detail__rail-sep" aria-hidden="true" />

            {onToggleFavorite && (
              <Tooltip
                label={
                  image.favorite ? t("Remove from saved") : t("Save this image")
                }
                placement={hudTooltipPlacement}
              >
                <button
                  type="button"
                  className={`image-detail__rail-btn ${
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

            <Tooltip label={t("Download original")} placement={hudTooltipPlacement}>
              <a
                className="image-detail__rail-btn"
                href={image.urls.image}
                download={fileName(image.path)}
                aria-label={t("Download original")}
              >
                <Download size={16} aria-hidden="true" />
              </a>
            </Tooltip>

            {!isMobile && onRequestDelete && (
              <Tooltip label={t("Delete image")} placement={hudTooltipPlacement}>
                <button
                  type="button"
                  className="image-detail__rail-btn image-detail__rail-btn--danger"
                  onClick={onRequestDelete}
                  disabled={deleting}
                  aria-label={t("Delete image")}
                  aria-keyshortcuts="Delete"
                >
                  <Trash2 size={16} aria-hidden="true" />
                </button>
              </Tooltip>
            )}

            {hasCreativeRailGroup && (
              <span className="image-detail__rail-sep" aria-hidden="true" />
            )}

            {!isMobile && onOpenChatEdit && (
              <Tooltip label={t("Chat edit")} placement={hudTooltipPlacement}>
                <button
                  type="button"
                  className="image-detail__rail-btn"
                  onClick={onOpenChatEdit}
                  aria-label={t("Chat edit")}
                >
                  <MessagesSquare size={16} aria-hidden="true" />
                </button>
              </Tooltip>
            )}

            {!isMobile && onRemix && (
              <Tooltip label={t("Remix in Studio")} placement={hudTooltipPlacement}>
                <button
                  type="button"
                  className="image-detail__rail-btn"
                  onClick={onRemix}
                  aria-label={t("Remix in Studio")}
                >
                  <Sparkles size={16} aria-hidden="true" />
                </button>
              </Tooltip>
            )}

            {!isMobile && onOpenRedraw && (
              <Tooltip label={t("Region redraw")} placement={hudTooltipPlacement}>
                <button
                  type="button"
                  className="image-detail__rail-btn"
                  onClick={onOpenRedraw}
                  aria-label={t("Region redraw")}
                >
                  <ScanFace size={16} aria-hidden="true" />
                </button>
              </Tooltip>
            )}

            {hasMoreItems && (
              <div
                ref={moreContainerRef}
                className="image-detail__more"
                onBlur={handleMoreBlur}
              >
                <Tooltip label={t("More actions")} placement={hudTooltipPlacement}>
                  <button
                    ref={moreTriggerRef}
                    type="button"
                    className={`image-detail__rail-btn ${
                      moreMenuOpen ? "is-active" : ""
                    }`.trim()}
                    onClick={() => setMoreMenuOpen((open) => !open)}
                    onKeyDown={handleMoreTriggerKeyDown}
                    aria-haspopup="menu"
                    aria-expanded={moreMenuOpen}
                    aria-label={t("More actions")}
                  >
                    <Ellipsis size={16} aria-hidden="true" />
                  </button>
                </Tooltip>
                {moreMenuOpen && (
                  <div
                    className="image-detail__more-menu"
                    role="menu"
                    aria-label={t("More actions")}
                  >
                    {isMobile && onOpenChatEdit && (
                      <button
                        type="button"
                        role="menuitem"
                        className="image-detail__more-item"
                        onClick={() => {
                          setMoreMenuOpen(false);
                          onOpenChatEdit();
                        }}
                      >
                        <MessagesSquare size={15} aria-hidden="true" />
                        <span>{t("Chat edit")}</span>
                      </button>
                    )}
                    {isMobile && onRemix && (
                      <button
                        type="button"
                        role="menuitem"
                        className="image-detail__more-item"
                        onClick={() => {
                          setMoreMenuOpen(false);
                          onRemix();
                        }}
                      >
                        <Sparkles size={15} aria-hidden="true" />
                        <span>{t("Remix in Studio")}</span>
                      </button>
                    )}
                    {isMobile && onOpenRedraw && (
                      <button
                        type="button"
                        role="menuitem"
                        className="image-detail__more-item"
                        onClick={() => {
                          setMoreMenuOpen(false);
                          onOpenRedraw();
                        }}
                      >
                        <ScanFace size={15} aria-hidden="true" />
                        <span>{t("Region redraw")}</span>
                      </button>
                    )}
                    {onSelectEditWorkflow &&
                      editWorkflows.map((workflow) => {
                        const label = serviceLabel(workflow.label, locale, t);
                        return (
                          <button
                            key={workflow.id}
                            type="button"
                            role="menuitem"
                            className="image-detail__more-item"
                            disabled={sendingEdit !== null}
                            aria-busy={sendingEdit === workflow.id}
                            onClick={() => {
                              setMoreMenuOpen(false);
                              onSelectEditWorkflow(workflow.id);
                            }}
                          >
                            {sendingEdit === workflow.id ? (
                              <LoaderCircle
                                size={15}
                                className="spin"
                                aria-hidden="true"
                              />
                            ) : workflow.canvas === "single-source-cutout" ? (
                              <Scissors size={15} aria-hidden="true" />
                            ) : (
                              <ImagePlus size={15} aria-hidden="true" />
                            )}
                            <span>{label}</span>
                          </button>
                        );
                      })}
                    {onSendToWorkflow && (
                      <button
                        type="button"
                        role="menuitem"
                        className="image-detail__more-item"
                        onClick={() => {
                          setMoreMenuOpen(false);
                          onSendToWorkflow();
                        }}
                      >
                        <Wand2 size={15} aria-hidden="true" />
                        <span>{t("Run in Workflows")}</span>
                      </button>
                    )}
                    {onDescribe && (
                      <button
                        type="button"
                        role="menuitem"
                        className="image-detail__more-item"
                        disabled={describing}
                        aria-busy={describing}
                        onClick={() => {
                          setMoreMenuOpen(false);
                          onDescribe();
                        }}
                      >
                        {describing ? (
                          <LoaderCircle
                            size={15}
                            className="spin"
                            aria-hidden="true"
                          />
                        ) : (
                          <MessageSquareText size={15} aria-hidden="true" />
                        )}
                        <span>{t("Describe this image")}</span>
                      </button>
                    )}
                    {isMobile && fullscreenSupported && (
                      <button
                        type="button"
                        role="menuitem"
                        className="image-detail__more-item"
                        onClick={() => {
                          setMoreMenuOpen(false);
                          onToggleFullscreen();
                        }}
                      >
                        {isFullscreen ? (
                          <Minimize size={15} aria-hidden="true" />
                        ) : (
                          <Maximize size={15} aria-hidden="true" />
                        )}
                        <span>
                          {isFullscreen
                            ? t("Exit fullscreen")
                            : t("Enter fullscreen")}
                        </span>
                      </button>
                    )}
                    {isMobile && onRequestDelete && (
                      <>
                        <span
                          className="image-detail__more-sep"
                          role="separator"
                        />
                        <button
                          type="button"
                          role="menuitem"
                          className="image-detail__more-item image-detail__more-item--danger"
                          disabled={deleting}
                          onClick={() => {
                            setMoreMenuOpen(false);
                            onRequestDelete();
                          }}
                        >
                          <Trash2 size={15} aria-hidden="true" />
                          <span>{t("Delete image")}</span>
                        </button>
                      </>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Bottom unified floating dock: navigation + zoom + opt-in original + optional filmstrip */}
        <div
          className="image-detail__stage-bottom"
          data-lightbox-hud="true"
        >
          {draftPromote && (
            <div
              onPointerEnter={clearIdleTimer}
              onPointerLeave={scheduleIdle}
            >
              {draftPromote}
            </div>
          )}
          <div
            className="lightbox-zoom-bar"
            role="toolbar"
            aria-label={t("Zoom controls")}
            onPointerEnter={clearIdleTimer}
            onPointerLeave={scheduleIdle}
          >
            {hasNavigation && (
              <>
                <Tooltip label={t("Previous image")} placement="top">
                  <button
                    type="button"
                    className="lightbox-zoom-bar__btn image-detail__stage-nav image-detail__stage-nav--prev"
                    onClick={onPrevious ?? undefined}
                    disabled={!onPrevious}
                    aria-label={t("Previous image")}
                    aria-keyshortcuts="ArrowLeft"
                  >
                    <ChevronLeft size={15} aria-hidden="true" />
                  </button>
                </Tooltip>
                {position !== undefined && total !== undefined && total > 0 && (
                  <span className="lightbox-zoom-bar__counter image-detail__stage-counter">
                    {position} / {total}
                  </span>
                )}
                <Tooltip label={t("Next image")} placement="top">
                  <button
                    type="button"
                    className="lightbox-zoom-bar__btn image-detail__stage-nav image-detail__stage-nav--next"
                    onClick={onNext ?? undefined}
                    disabled={!onNext}
                    aria-label={t("Next image")}
                    aria-keyshortcuts="ArrowRight"
                  >
                    <ChevronRight size={15} aria-hidden="true" />
                  </button>
                </Tooltip>
                <span className="lightbox-zoom-bar__sep" aria-hidden="true" />
              </>
            )}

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

            <Tooltip label={t("Actual size (1:1)")} placement="top">
              <button
                type="button"
                className={`lightbox-zoom-bar__chip lightbox-zoom-bar__chip--actual ${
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

            {(canLoadFull || fullLoaded) && (
              <>
                <span className="lightbox-zoom-bar__sep" aria-hidden="true" />
                {canLoadFull ? (
                  <Tooltip
                    label={t("Load full resolution · {size}", {
                      size: formatBytes(image.size),
                    })}
                    placement="top"
                  >
                    <button
                      type="button"
                      className={`lightbox-zoom-bar__chip lightbox-zoom-bar__original ${
                        isZoomed && !fullRequested ? "is-hinted" : ""
                      }`.trim()}
                      onClick={onRequestFull}
                      disabled={fullRequested}
                      aria-busy={fullRequested}
                      aria-keyshortcuts="O"
                      aria-label={t("Load full resolution, {size}", {
                        size: formatBytes(image.size),
                      })}
                    >
                      {fullRequested ? (
                        <LoaderCircle
                          size={12}
                          className="spin"
                          aria-hidden="true"
                        />
                      ) : (
                        <Maximize2 size={12} aria-hidden="true" />
                      )}
                      <span>
                        {fullRequested ? t("Loading original") : t("Full")}
                      </span>
                      {!fullRequested && image.size != null && image.size > 0 && (
                        <span className="lightbox-zoom-bar__size">
                          {formatBytes(image.size)}
                        </span>
                      )}
                    </button>
                  </Tooltip>
                ) : (
                  <span
                    className="lightbox-zoom-bar__badge is-full"
                    title={t("Showing the original file")}
                  >
                    <Check size={12} aria-hidden="true" />
                    <span>{t("Full")}</span>
                  </span>
                )}
              </>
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
                    aria-keyshortcuts="G T"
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
            <div
              onPointerEnter={clearIdleTimer}
              onPointerLeave={scheduleIdle}
            >
              <LightboxFilmstrip
                items={items}
                activeId={image.id}
                onSelect={onSelectImage}
              />
            </div>
          )}
        </div>
      </div>
    );
  },
);
