import {
  CircleAlert,
  LoaderCircle,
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

import { useI18n } from "../i18n";
import { useDismissiblePopover } from "../hooks/useDismissiblePopover";
import { classifySwipe } from "../hooks/useSwipe";
import {
  clamp,
  DEFAULT_BASE_MAX_SCALE,
  DEFAULT_MIN_SCALE,
  DEFAULT_ZOOM_STEP,
  useZoomPan,
  type ZoomPoint,
} from "../hooks/useZoomPan";
import type { ImageSource } from "../lib/images";
import type { ImageRecord, StudioWorkflowDefinition } from "../types/api";
import { LightboxStageHud } from "../features/lightbox/LightboxStageHud";

const MIN_SCALE = DEFAULT_MIN_SCALE;
const BASE_MAX_SCALE = DEFAULT_BASE_MAX_SCALE;
const ZOOM_STEP = DEFAULT_ZOOM_STEP;
const HUD_IDLE_MS = 1800;
const HUD_WAKE_MOVE_THRESHOLD = 6;
const DOUBLE_TAP_MS = 300;
const DOUBLE_TAP_DISTANCE = 28;
/** A downward swipe closes the viewer only past this travel, in px. */
const SWIPE_CLOSE_DISTANCE = 84;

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
    const { t } = useI18n();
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
      isZoomed,
      isActualSize,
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
          const swipe = classifySwipe(origin, {
            x: event.clientX,
            y: event.clientY,
            at: Date.now(),
          });
          if (swipe?.direction === "left" || swipe?.direction === "right") {
            const move = swipe.direction === "left" ? onNext : onPrevious;
            move?.();
            return;
          }
          if (swipe && isMobile && !infoOpen) {
            if (
              swipe.direction === "down" &&
              swipe.dy >= SWIPE_CLOSE_DISTANCE &&
              !deleting
            ) {
              onClose();
              return;
            }
            if (swipe.direction === "up") {
              onToggleInfo();
              return;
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

    return (
      <div
        ref={stageRef}
        className="media-stage image-detail__stage"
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
          <div className="viewer__frame relative w-full h-full overflow-clip">
            <div
              className={`viewer__canvas origin-center will-change-transform size-full absolute inset-0 ${animatedZoom ? "is-animated" : ""}`.trim()}
              style={{
                transform: `translate3d(${pan.x}px, ${pan.y}px, 0) scale(${scale})`,
              }}
            >
              <img
                key={`placeholder-${imageRevision}`}
                className="viewer__layer size-full absolute inset-0 pointer-events-none viewer__layer--placeholder"
                src={placeholder.src}
                alt=""
                aria-hidden="true"
                decoding="async"
                draggable={false}
              />
              <img
                key={`preview-${imageRevision}`}
                className={`viewer__layer size-full absolute inset-0 pointer-events-none viewer__layer--preview z-1 ${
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
                  className={`viewer__layer size-full absolute inset-0 pointer-events-none viewer__layer--full z-2 ${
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
              <div className="viewer__error -translate-x-1/2 -translate-y-1/2 absolute z-3 grid justify-items-center gap-2.5 min-w-[min(280px,_calc(100%_-_32px))] p-4 text-ink text-center border border-line rounded-md shadow-lg" role="alert" data-lightbox-hud="true">
                <CircleAlert size={22} aria-hidden="true" />
                <p className="m-0">{t("Could not load image preview")}</p>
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

        <LightboxStageHud
          image={image}
          infoOpen={infoOpen}
          isMobile={isMobile}
          deleting={deleting}
          onToggleInfo={onToggleInfo}
          onClose={onClose}
          onPrevious={onPrevious}
          onNext={onNext}
          position={position}
          total={total}
          onToggleFavorite={onToggleFavorite}
          favoritePending={favoritePending}
          fullscreenSupported={fullscreenSupported}
          isFullscreen={isFullscreen}
          onToggleFullscreen={onToggleFullscreen}
          items={items}
          onSelectImage={onSelectImage}
          filmstripOpen={filmstripOpen}
          onToggleFilmstrip={onToggleFilmstrip}
          closeButtonRef={closeButtonRef}
          onOpenChatEdit={onOpenChatEdit}
          onRemix={onRemix}
          onOpenRedraw={onOpenRedraw}
          editWorkflows={editWorkflows}
          sendingEdit={sendingEdit}
          onSelectEditWorkflow={onSelectEditWorkflow}
          onSendToWorkflow={onSendToWorkflow}
          onDescribe={onDescribe}
          describing={describing}
          onRequestDelete={onRequestDelete}
          draftPromote={draftPromote}
          moreMenuOpen={moreMenuOpen}
          onSetMoreMenuOpen={setMoreMenuOpen}
          moreContainerRef={moreContainerRef}
          moreTriggerRef={moreTriggerRef}
          onMoreBlur={handleMoreBlur}
          onMoreTriggerKeyDown={handleMoreTriggerKeyDown}
          clearIdleTimer={clearIdleTimer}
          scheduleIdle={scheduleIdle}
          isZoomed={isZoomed}
          isActualSize={isActualSize}
          zoomPercent={zoomPercent}
          zoomOut={zoomOut}
          zoomIn={zoomIn}
          resetZoom={resetZoom}
          toggleActualSize={toggleActualSize}
          canLoadFull={canLoadFull}
          fullRequested={fullRequested}
          fullLoaded={fullLoaded}
          onRequestFull={onRequestFull}
          hasNavigation={hasNavigation}
          hasFilmstripItems={hasFilmstripItems}
          showFilmstrip={showFilmstrip}
          hasMoreItems={hasMoreItems}
          hasCreativeRailGroup={hasCreativeRailGroup}
        />
      </div>
    );
  },
);
