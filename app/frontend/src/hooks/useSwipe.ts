import { useRef } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";

/** Travel, in px, before a drag counts as a swipe rather than a tap. */
export const SWIPE_THRESHOLD = 56;

/**
 * A swipe has to be clearly sideways: a mostly-vertical drag belongs to the
 * scroller underneath, not to the pager.
 */
export const SWIPE_RATIO = 1.4;

/** A slow drag is a considered gesture, not a flick, so it is ignored. */
export const SWIPE_TIMEOUT_MS = 800;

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

interface Origin {
  x: number;
  y: number;
  at: number;
  id: number;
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
  const origin = useRef<Origin | null>(null);
  // Reading the callbacks from a ref keeps the binding stable across renders.
  const handlers = useRef({ onSwipeLeft, onSwipeRight, disabled });
  handlers.current = { onSwipeLeft, onSwipeRight, disabled };

  const start = (event: ReactPointerEvent<HTMLElement>) => {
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
  };

  const end = (event: ReactPointerEvent<HTMLElement>) => {
    const from = origin.current;
    origin.current = null;
    if (!from || from.id !== event.pointerId || handlers.current.disabled) {
      return;
    }
    if (Date.now() - from.at > SWIPE_TIMEOUT_MS) {
      return;
    }
    const dx = event.clientX - from.x;
    const dy = event.clientY - from.y;
    if (Math.abs(dx) < SWIPE_THRESHOLD) {
      return;
    }
    if (Math.abs(dx) < Math.abs(dy) * SWIPE_RATIO) {
      return;
    }
    // Dragging the image leftwards pulls the next one into view, matching
    // every native photo viewer.
    const move = dx < 0 ? handlers.current.onSwipeLeft : handlers.current.onSwipeRight;
    move?.();
  };

  return {
    onPointerDown: start,
    onPointerUp: end,
    onPointerCancel: () => {
      origin.current = null;
    },
  };
}
