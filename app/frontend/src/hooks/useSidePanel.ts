import {
  type Dispatch,
  type SetStateAction,
  useCallback,
  useEffect,
  useState,
} from "react";

import { dialogOpen } from "./useOverlay";

/** At this width and below, side panels overlay the page instead of docking. */
export const NARROW_PANEL_QUERY = "(max-width: 1180px)";

function narrowNow(): boolean {
  if (typeof window === "undefined") return false;
  return typeof window.matchMedia === "function"
    ? window.matchMedia(NARROW_PANEL_QUERY).matches
    : window.innerWidth <= 1180;
}

/** Whether side panels overlay the page (the same breakpoint as the CSS). */
export function useNarrowViewport(): boolean {
  const [narrow, setNarrow] = useState(narrowNow);
  useEffect(() => {
    if (typeof window.matchMedia !== "function") return undefined;
    const media = window.matchMedia(NARROW_PANEL_QUERY);
    const update = () => setNarrow(media.matches);
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);
  return narrow;
}

interface SidePanelOptions {
  /** Open on mount; defaults to open where the panel docks beside the page. */
  initialOpen?: boolean;
  /** The queue drawer; at most one right-side panel is open at a time. */
  queueOpen?: boolean;
  onCloseQueue?: () => void;
  /** Close the overlay (narrow) panel on Escape when no dialog is above it. */
  closeOnEscape?: boolean;
  /** False while the panel has nothing to show and stays hidden even when open. */
  available?: boolean;
}

export interface SidePanel {
  open: boolean;
  setOpen: Dispatch<SetStateAction<boolean>>;
  /** Toggle the panel; opening it closes the queue drawer. */
  toggle: () => void;
  narrow: boolean;
}

/** A view's right-side panel (inspector, sessions, comparison controls). */
export function useSidePanel({
  initialOpen,
  queueOpen = false,
  onCloseQueue,
  closeOnEscape = false,
  available = true,
}: SidePanelOptions = {}): SidePanel {
  const narrow = useNarrowViewport();
  const [open, setOpen] = useState(() => initialOpen ?? !narrowNow());

  useEffect(() => {
    if (queueOpen && narrow) setOpen(false);
  }, [narrow, queueOpen]);

  const toggle = useCallback(() => {
    const next = !open;
    setOpen(next);
    if (next) onCloseQueue?.();
  }, [onCloseQueue, open]);

  useEffect(() => {
    if (!closeOnEscape || !open || !available || !narrow) return undefined;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented || dialogOpen()) return;
      event.preventDefault();
      setOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [available, closeOnEscape, narrow, open]);

  return { open, setOpen, toggle, narrow };
}
