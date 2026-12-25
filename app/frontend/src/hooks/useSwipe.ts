import { useMemo, useRef } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";

/** Travel, in px, before a drag counts as a swipe rather than a tap. */
const SWIPE_THRESHOLD = 56;

/**
 * A swipe has to be clearly along one axis: a mostly-vertical drag belongs
 * to the scroller underneath, not to the pager.
 */
const SWIPE_RATIO = 1.4;

/** A slow drag is a considered gesture, not a flick, so it is ignored. */
const SWIPE_TIMEOUT_MS = 800;

export interface SwipePoint {
  x: number;
  y: number;
  /** ``Date.now()`` when the pointer was at this point. */
  at: number;
}

export interface Swipe {
  direction: "left" | "right" | "up" | "down";
  dx: number;
  dy: number;
}

/**
 * A quick drag that travelled far enough along one clear axis, or null.
 * "left" means the content was dragged leftwards.
 */
export function classifySwipe(from: SwipePoint, to: SwipePoint): Swipe | null {
  if (to.at - from.at > SWIPE_TIMEOUT_MS) {
    return null;
  }
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  if (Math.abs(dx) >= SWIPE_THRESHOLD && Math.abs(dx) >= Math.abs(dy) * SWIPE_RATIO) {
    return { direction: dx < 0 ? "left" : "right", dx, dy };
  }
  if (Math.abs(dy) >= SWIPE_THRESHOLD && Math.abs(dy) >= Math.abs(dx) * SWIPE_RATIO) {
    return { direction: dy < 0 ? "up" : "down", dx, dy };
  }
  return null;
}

interface SwipeHandlers {
  onSwipeLeft?: (() => void) | null;
  onSwipeRight?: (() => void) | null;
  disabled?: boolean;
}

interface SwipeBinding {
  onPointerDown: (event: ReactPointerEvent<HTMLElement>) => void;
  onPointerUp: (event: ReactPointerEvent<HTMLElement>) => void;
  onPointerCancel: () => void;
}

/**
 * Horizontal swipe paging for touch and pen.
 *
 * Mouse drags are deliberately excluded: on the desktop the arrows and the
 * keyboard already page, and claiming mouse drags would break text selection.
 */
export function useSwipe({
  onSwipeLeft,
  onSwipeRight,
  disabled = false,
}: SwipeHandlers): SwipeBinding {
  const origin = useRef<(SwipePoint & { id: number }) | null>(null);
  // The binding reads the callbacks from a ref, so it is created once and
  // stays stable across renders.
  const handlers = useRef({ onSwipeLeft, onSwipeRight, disabled });
  handlers.current = { onSwipeLeft, onSwipeRight, disabled };

  return useMemo(() => ({
    onPointerDown: (event: ReactPointerEvent<HTMLElement>) => {
      if (handlers.current.disabled || event.pointerType === "mouse") {
        origin.current = null;
        return;
      }
      origin.current = {
        x: event.clientX,
        y: event.clientY,
        at: Date.now(),
        id: event.pointerId,
      };
    },
    onPointerUp: (event: ReactPointerEvent<HTMLElement>) => {
      const from = origin.current;
      origin.current = null;
      if (!from || from.id !== event.pointerId || handlers.current.disabled) {
        return;
      }
      const swipe = classifySwipe(from, {
        x: event.clientX,
        y: event.clientY,
        at: Date.now(),
      });
      // Dragging the image leftwards pulls the next one into view, matching
      // every native photo viewer.
      if (swipe?.direction === "left") handlers.current.onSwipeLeft?.();
      else if (swipe?.direction === "right") handlers.current.onSwipeRight?.();
    },
    onPointerCancel: () => {
      origin.current = null;
    },
  }), []);
}
