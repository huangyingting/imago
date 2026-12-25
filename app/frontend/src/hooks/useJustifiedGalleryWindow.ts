import {
  type KeyboardEvent,
  useCallback,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import {
  computeJustifiedLayout,
  type JustifiedItemInput,
  type JustifiedRow,
} from "../lib/justifiedLayout";

const OVERSCAN_ROWS = 3;
const JUSTIFIED_GAP = 6;

const TARGET_ROW_HEIGHT: Record<string, number> = {
  compact: 168,
  cozy: 236,
  roomy: 316,
};

export function useJustifiedGalleryWindow<T extends JustifiedItemInput>(
  items: readonly T[],
  density: string,
  active: boolean,
) {
  const [container, setContainer] = useState<HTMLElement | null>(null);
  const [containerWidth, setContainerWidth] = useState(1040);
  const [scrollState, setScrollState] = useState({
    top: 0,
    scroll: 0,
    viewport: 900,
  });
  const [focusedId, setFocusedId] = useState<string | null>(null);
  const [focusRequest, setFocusRequest] = useState<{
    id: string;
    favorite: boolean;
  } | null>(null);

  const itemsRef = useRef(items);
  itemsRef.current = items;

  const targetRowHeight = TARGET_ROW_HEIGHT[density] ?? TARGET_ROW_HEIGHT.cozy;

  const layout = useMemo(
    () =>
      active
        ? computeJustifiedLayout(items, containerWidth, targetRowHeight, JUSTIFIED_GAP)
        : { rows: [] as JustifiedRow<T>[], totalHeight: 0 },
    [active, containerWidth, items, targetRowHeight],
  );
  const layoutRef = useRef(layout);
  layoutRef.current = layout;

  const measure = useCallback(() => {
    if (!container || !active) return;
    const rect = container.getBoundingClientRect();
    const width = rect.width > 0 ? Math.floor(rect.width) : 1040;
    const top = rect.top + window.scrollY;
    const scroll = window.scrollY;
    const viewport = window.innerHeight || 900;
    setContainerWidth((prev) => (prev === width ? prev : width));
    setScrollState((prev) =>
      prev.top === top && prev.scroll === scroll && prev.viewport === viewport
        ? prev
        : { top, scroll, viewport },
    );
  }, [active, container]);

  useLayoutEffect(() => {
    measure();
  }, [measure, density, items.length]);

  useLayoutEffect(() => {
    if (!container || !active) return;
    let frame: number | undefined;
    const onScroll = () => {
      if (frame !== undefined) return;
      frame = window.requestAnimationFrame(() => {
        frame = undefined;
        measure();
      });
    };
    const onResize = () => measure();
    const onFocus = (event: FocusEvent) => {
      const target = event.target instanceof Element ? event.target : null;
      const card = target?.closest<HTMLElement>("[data-gallery-id]");
      if (card && container.contains(card)) {
        setFocusedId(card.dataset.galleryId ?? null);
      } else if (!target?.closest('[role="dialog"]')) {
        setFocusedId(null);
      }
    };
    const observer =
      typeof ResizeObserver === "undefined"
        ? null
        : new ResizeObserver(onResize);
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
  }, [active, container, measure]);

  const windowSlice = useMemo(() => {
    const rows = layout.rows;
    if (rows.length === 0) {
      return { topSpace: 0, bottomSpace: 0, rows: [] as JustifiedRow<T>[] };
    }
    const { top, scroll, viewport } = scrollState;
    const viewTop = scroll - top;
    const viewBottom = viewTop + viewport;

    let first = 0;
    while (first < rows.length && rows[first].top + rows[first].height < viewTop) {
      first += 1;
    }
    let last = first;
    while (last < rows.length && rows[last].top <= viewBottom) {
      last += 1;
    }
    const startRow = Math.max(0, Math.min(rows.length - 1, first - OVERSCAN_ROWS));
    const endRow = Math.min(rows.length, Math.max(startRow + 1, last + OVERSCAN_ROWS));

    // Keep focused row mounted so keyboard navigation never drops focus.
    const pinnedRow = focusedId
      ? rows.findIndex((row) => row.items.some((tile) => tile.item.id === focusedId))
      : -1;
    const finalStart = pinnedRow >= 0 ? Math.min(startRow, pinnedRow) : startRow;
    const finalEnd = pinnedRow >= 0 ? Math.max(endRow, pinnedRow + 1) : endRow;

    const topSpace = finalStart > 0 ? Math.max(0, rows[finalStart].top - JUSTIFIED_GAP) : 0;
    const lastMounted = rows[finalEnd - 1];
    const bottomSpace =
      finalEnd < rows.length
        ? Math.max(0, layout.totalHeight - (lastMounted.top + lastMounted.height + JUSTIFIED_GAP))
        : 0;

    return {
      topSpace,
      bottomSpace,
      rows: rows.slice(finalStart, finalEnd),
    };
  }, [focusedId, layout, scrollState]);

  useLayoutEffect(() => {
    if (!focusRequest || !container || !active) return;
    const card = [...container.querySelectorAll<HTMLElement>("[data-gallery-id]")]
      .find((node) => node.dataset.galleryId === focusRequest.id);
    card
      ?.querySelector<HTMLButtonElement>(
        focusRequest.favorite ? ".gallery-card__favorite" : ".gallery-card__button",
      )
      ?.focus({ preventScroll: true });
    setFocusRequest(null);
  }, [active, container, focusRequest, windowSlice]);

  const onKeyDown = useCallback((event: KeyboardEvent<HTMLElement>) => {
    const target = event.target instanceof Element ? event.target : null;
    const card = target?.closest<HTMLElement>("[data-gallery-id]");
    if (!card) return;
    const listed = itemsRef.current;
    const rows = layoutRef.current.rows;
    const index = listed.findIndex((item) => item.id === card.dataset.galleryId);
    if (index < 0) return;
    const favorite = target?.classList.contains("gallery-card__favorite") ?? false;
    let next = index;
    const rowIdx = rows.findIndex((row) =>
      row.items.some((tile) => tile.index === index),
    );
    const colIdx =
      rowIdx >= 0
        ? rows[rowIdx].items.findIndex((tile) => tile.index === index)
        : 0;

    switch (event.key) {
      case "ArrowRight":
        next = Math.min(listed.length - 1, index + 1);
        break;
      case "ArrowLeft":
        next = Math.max(0, index - 1);
        break;
      case "ArrowDown":
        if (rowIdx >= 0 && rowIdx + 1 < rows.length) {
          const targetRow = rows[rowIdx + 1];
          next = targetRow.items[Math.min(colIdx, targetRow.items.length - 1)].index;
        }
        break;
      case "ArrowUp":
        if (rowIdx > 0) {
          const targetRow = rows[rowIdx - 1];
          next = targetRow.items[Math.min(colIdx, targetRow.items.length - 1)].index;
        }
        break;
      case "Home":
        next = 0;
        break;
      case "End":
        next = listed.length - 1;
        break;
      default:
        return;
    }
    if (next === index) return;
    event.preventDefault();
    const targetItem = listed[next];
    if (targetItem) {
      setFocusedId(targetItem.id);
      setFocusRequest({ id: targetItem.id, favorite });
    }
  }, []);

  const attachGrid = useCallback((node: HTMLElement | null) => {
    setContainer(node);
  }, []);

  const focusImage = useCallback((id: string): boolean => {
    if (!itemsRef.current.some((item) => item.id === id)) {
      return false;
    }
    setFocusedId(id);
    setFocusRequest({ id, favorite: false });
    return true;
  }, []);

  return {
    attachGrid,
    topSpace: windowSlice.topSpace,
    bottomSpace: windowSlice.bottomSpace,
    rows: windowSlice.rows,
    onKeyDown,
    focusImage,
  };
}
