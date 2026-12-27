import {
  type KeyboardEvent,
  useCallback,
  useLayoutEffect,
  useRef,
  useState,
} from "react";

export interface GalleryItem { id: string }

/** Rows mounted beyond each edge of the viewport. */
export const OVERSCAN_ROWS = 3;

/** How a layout moves between cards; each returns an index into the item list. */
export interface GalleryNavigation {
  above: (index: number) => number;
  below: (index: number) => number;
  pageAbove: (index: number) => number;
  pageBelow: (index: number) => number;
}

/** A row's extent in document coordinates. */
export interface RowSpan { top: number; bottom: number }

/** The card that anchored the reader's scroll position before a change. */
export interface GalleryAnchor {
  id: string;
  index: number;
  items: readonly GalleryItem[];
  /** The list replacement (filter or reload) the anchor was taken in. */
  replacement: number;
}

/**
 * The anchor card, or its nearest surviving neighbour when local deletions
 * removed it. A replaced list (new filter, full reload) has no continuity.
 */
export function survivingAnchor(
  anchor: GalleryAnchor,
  items: readonly GalleryItem[],
  replacement: number,
): string | undefined {
  const loaded = new Set(items.map((item) => item.id));
  if (loaded.has(anchor.id)) return anchor.id;
  if (replacement !== anchor.replacement) return undefined;
  for (let distance = 1; distance < anchor.items.length; distance++) {
    for (const index of [anchor.index + distance, anchor.index - distance]) {
      const item = anchor.items[index];
      if (item && loaded.has(item.id)) return item.id;
    }
  }
  return undefined;
}

interface FocusRequest { id: string; favorite: boolean }

interface GalleryViewportOptions {
  container: HTMLElement | null;
  /** False while the layout is hidden; it then ignores events and focus. */
  active: boolean;
  items: readonly GalleryItem[];
  /** Re-measure the layout; ``resized`` is true for size changes. */
  measure: (resized: boolean) => void;
  navigation: GalleryNavigation;
  /** The extent of the row holding ``index``, or null when it is unknown. */
  rowSpan: (index: number) => RowSpan | null;
  /** True while the layout is restoring a scroll anchor; focus waits for it. */
  busy?: () => boolean;
  /** Changes whenever geometry or mounted rows change, so pending focus retries. */
  layoutKey: unknown;
}

/**
 * What the square and justified gallery windows share: scroll, resize and
 * focus tracking, keyboard movement between cards (arrows, Page Up/Down,
 * Home/End, Tab between a card's buttons), and focusing a card, scrolling
 * its row into view first.
 */
export function useGalleryViewport({
  container,
  active,
  items,
  measure,
  navigation,
  rowSpan,
  busy,
  layoutKey,
}: GalleryViewportOptions) {
  const [focusedId, setFocusedId] = useState<string | null>(null);
  const [focusRequest, setFocusRequest] = useState<FocusRequest | null>(null);
  const itemsRef = useRef(items);
  itemsRef.current = items;
  const layoutRef = useRef({ navigation, rowSpan, busy, measure });
  layoutRef.current = { navigation, rowSpan, busy, measure };

  useLayoutEffect(() => {
    if (!container || !active) return;
    let frame: number | undefined;
    const onScroll = () => {
      if (frame !== undefined) return;
      frame = window.requestAnimationFrame(() => {
        frame = undefined;
        layoutRef.current.measure(false);
      });
    };
    const onResize = () => layoutRef.current.measure(true);
    const onFocus = (event: FocusEvent) => {
      const target = event.target instanceof Element ? event.target : null;
      const card = target?.closest<HTMLElement>("[data-gallery-id]");
      if (card && container.contains(card)) {
        setFocusedId(card.dataset.galleryId ?? null);
      } else if (!target?.closest('[role="dialog"]')) {
        setFocusedId(null);
      }
    };
    const observer = typeof ResizeObserver === "undefined"
      ? null : new ResizeObserver(onResize);
    observer?.observe(container);
    if (container.parentElement) observer?.observe(container.parentElement);
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onResize);
    document.addEventListener("focusin", onFocus);
    return () => {
      if (frame !== undefined) window.cancelAnimationFrame(frame);
      observer?.disconnect();
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", onResize);
      document.removeEventListener("focusin", onFocus);
    };
  }, [active, container]);

  // Focus the requested card once its row is mounted, scrolling the row into
  // view: focusing with preventScroll alone could leave focus off-screen.
  useLayoutEffect(() => {
    if (!focusRequest || !container || !active) return;
    if (layoutRef.current.busy?.()) return;
    const index = items.findIndex((item) => item.id === focusRequest.id);
    if (index < 0) {
      setFocusRequest(null);
      return;
    }
    const card = [...container.querySelectorAll<HTMLElement>("[data-gallery-id]")]
      .find((node) => node.dataset.galleryId === focusRequest.id);
    card?.querySelector<HTMLButtonElement>(focusRequest.favorite
      ? ".gallery-card__favorite" : ".gallery-card__button")
      ?.focus({ preventScroll: true });
    const span = layoutRef.current.rowSpan(index);
    if (span) {
      const viewTop = window.scrollY;
      const viewBottom = viewTop + window.innerHeight;
      if (span.top < viewTop || span.bottom > viewBottom) {
        window.scrollTo({
          top: span.top < viewTop ? span.top : span.bottom - window.innerHeight,
          behavior: "instant",
        });
        layoutRef.current.measure(false);
      }
    }
    setFocusRequest(null);
  }, [active, container, focusRequest, items, layoutKey]);

  const onKeyDown = useCallback((event: KeyboardEvent<HTMLElement>) => {
    const target = event.target instanceof Element ? event.target : null;
    const card = target?.closest<HTMLElement>("[data-gallery-id]");
    if (!card) return;
    const listed = itemsRef.current;
    const index = listed.findIndex((item) => item.id === card.dataset.galleryId);
    if (index < 0) return;
    const favorite = target?.classList.contains("gallery-card__favorite") ?? false;
    const nav = layoutRef.current.navigation;
    let next = index;
    let nextFavorite = favorite;
    switch (event.key) {
      case "ArrowRight": next += 1; break;
      case "ArrowLeft": next -= 1; break;
      case "ArrowDown": next = nav.below(index); break;
      case "ArrowUp": next = nav.above(index); break;
      case "PageDown": next = nav.pageBelow(index); break;
      case "PageUp": next = nav.pageAbove(index); break;
      case "Home": next = 0; break;
      case "End": next = listed.length - 1; break;
      case "Tab":
        // Tab walks each card's main button then its favorite button, so the
        // order survives rows that are not mounted.
        if ((!event.shiftKey && !favorite) || (event.shiftKey && favorite)) return;
        next += event.shiftKey ? -1 : 1;
        if (next < 0 || next >= listed.length) return;
        nextFavorite = event.shiftKey;
        break;
      default: return;
    }
    event.preventDefault();
    next = Math.min(listed.length - 1, Math.max(0, next));
    const item = listed[next];
    if (item) {
      setFocusedId(item.id);
      setFocusRequest({ id: item.id, favorite: nextFavorite });
    }
  }, []);

  const focusImage = useCallback((id: string) => {
    if (
      !active ||
      !container?.isConnected ||
      !itemsRef.current.some((item) => item.id === id)
    ) {
      return false;
    }
    setFocusedId(id);
    setFocusRequest({ id, favorite: false });
    return true;
  }, [active, container]);

  return {
    focusedId,
    focusRequestId: focusRequest?.id ?? null,
    onKeyDown,
    focusImage,
  };
}
