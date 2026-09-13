import {
  type KeyboardEvent,
  useCallback,
  useLayoutEffect,
  useRef,
  useState,
} from "react";

interface Item { id: string }
interface Geometry {
  columns: number;
  stride: number;
  gap: number;
  top: number;
  first: number;
  last: number;
}
interface Anchor {
  id: string;
  index: number;
  offset: number;
  scroll: number;
  top: number;
  items: readonly Item[];
  replacement: number;
}

function breakPadding(count: number, columns: number, breakAfter: number) {
  if (breakAfter <= 0 || breakAfter >= count) return 0;
  return (columns - (breakAfter % columns)) % columns;
}

function visualIndex(index: number, breakAfter: number, padding: number) {
  return index >= breakAfter ? index + padding : index;
}

function physicalIndex(
  visual: number,
  count: number,
  breakAfter: number,
  padding: number,
  direction = 1,
) {
  if (visual < breakAfter) return Math.max(0, visual);
  if (visual < breakAfter + padding) {
    return direction < 0
      ? Math.max(0, breakAfter - 1)
      : Math.min(count - 1, breakAfter);
  }
  return Math.min(count - 1, Math.max(0, visual - padding));
}

function captureAnchor(
  items: readonly Item[],
  geometry: Geometry,
  replacement: number,
  breakAfter: number,
  preferredId?: string,
): Anchor | null {
  const { columns, stride, top } = geometry;
  const padding = breakPadding(items.length, columns, breakAfter);
  const scroll = window.scrollY;
  const row = Math.min(
    Math.max(0, Math.ceil((items.length + padding) / columns) - 1),
    Math.max(0, Math.floor((scroll - top) / stride)));
  const preferred = preferredId ? items.findIndex((item) => item.id === preferredId) : -1;
  const index = preferred >= 0
    ? preferred
    : physicalIndex(
        row * columns,
        items.length,
        breakAfter,
        padding,
      );
  const item = items[index];
  return item ? {
    id: item.id, index, scroll, top, items, replacement,
    offset: scroll - top -
      Math.floor(visualIndex(index, breakAfter, padding) / columns) * stride,
  } : null;
}

function survivingAnchor(anchor: Anchor, items: readonly Item[], replacement: number) {
  const loaded = new Set(items.map((item) => item.id));
  if (loaded.has(anchor.id)) return anchor.id;
  if (replacement !== anchor.replacement) return undefined;
  // Local deletion/unsaving retains list continuity, unlike a replaced page.
  for (let distance = 1; distance < anchor.items.length; distance++) {
    for (const index of [anchor.index + distance, anchor.index - distance]) {
      const item = anchor.items[index];
      if (item && loaded.has(item.id)) return item.id;
    }
  }
  return undefined;
}

const OVERSCAN_ROWS = 3;

export function galleryRowWindow(
  count: number,
  columns: number,
  stride: number,
  top: number,
  scroll: number,
  viewport: number,
) {
  const rows = Math.ceil(count / columns);
  const first = Math.min(
    Math.max(0, rows - 1),
    Math.max(0, Math.floor((scroll - top) / stride) - OVERSCAN_ROWS),
  );
  const last = Math.min(rows, Math.max(first + 1,
    Math.ceil((scroll + viewport - top) / stride) + OVERSCAN_ROWS));
  return { first, last };
}

/** Keep the browser's document scroll and CSS grid tracks, retiring only rows. */
export function useGalleryWindow(
  items: readonly Item[],
  density: string,
  replacement = 0,
  breakAfter = 0,
) {
  const [grid, setGrid] = useState<HTMLElement | null>(null);
  const [geometry, setGeometry] = useState<Geometry>({
    columns: 4, stride: 208, gap: 12, top: 0, first: 0, last: 10,
  });
  const geometryRef = useRef(geometry);
  const itemsRef = useRef(items);
  itemsRef.current = items;
  const replacementRef = useRef(replacement);
  replacementRef.current = replacement;
  const breakAfterRef = useRef(breakAfter);
  breakAfterRef.current = breakAfter;
  const anchorRef = useRef<Anchor | null>(null);
  const pendingRestoreRef = useRef<{
    geometry: Geometry;
    scroll: number;
    preferredId?: string;
  } | null>(null);
  const [focusedId, setFocusedId] = useState<string | null>(null);
  const [focusRequest, setFocusRequest] = useState<{
    id: string; favorite: boolean;
  } | null>(null);

  const measure = useCallback((restoreAnchor = false) => {
    if (!grid) return;
    const rect = grid.getBoundingClientRect();
    // No layout (SSR/test renderers): still bound the initial mount.
    if (!rect.width) return;
    const style = window.getComputedStyle(grid);
    const gap = parseFloat(style.columnGap) ||
      parseFloat(style.getPropertyValue("--tile-gap")) || 0;
    const minimum = parseFloat(style.getPropertyValue("--tile")) || 196;
    const columns = Math.max(1, Math.floor((rect.width + gap) / (minimum + gap)));
    const stride = (rect.width - (columns - 1) * gap) / columns + gap;
    const top = rect.top + window.scrollY;
    const listed = itemsRef.current;
    const previous = geometryRef.current;
    const layoutChanged = columns !== previous.columns ||
      stride !== previous.stride || gap !== previous.gap || top !== previous.top;
    const anchor = anchorRef.current;
    const padding = breakPadding(listed.length, columns, breakAfterRef.current);
    let scroll = window.scrollY;
    let preferredId: string | undefined;
    const restoring = Boolean(anchor && anchor.scroll > anchor.top &&
      (restoreAnchor || layoutChanged || pendingRestoreRef.current));
    if (restoring && anchor) {
      preferredId = survivingAnchor(anchor, listed, replacementRef.current);
      const index = listed.findIndex((item) => item.id === preferredId);
      scroll = Math.max(0, index < 0 ? top :
        top + Math.floor(
          visualIndex(index, breakAfterRef.current, padding) / columns,
        ) * stride + anchor.offset);
    }
    const { first, last } = galleryRowWindow(
      listed.length + padding,
      columns,
      stride,
      top,
      scroll,
      window.innerHeight,
    );
    const next = { columns, stride, gap, top, first, last };
    if (restoring) {
      // Keep the original anchor until these spacer dimensions reach the DOM.
      // Scrolling sooner can be clamped against the previous document height.
      pendingRestoreRef.current = { geometry: next, scroll, preferredId };
      setGeometry(next);
      return;
    }
    setGeometry((current) =>
      Object.keys(next).every((key) =>
        current[key as keyof Geometry] === next[key as keyof Geometry])
        ? current : next);
    if (!anchor || anchor.scroll !== scroll || anchor.items !== listed) {
      anchorRef.current = captureAnchor(
        listed,
        next,
        replacementRef.current,
        breakAfterRef.current,
      );
    }
  }, [grid]);

  useLayoutEffect(() => {
    measure(true);
  }, [breakAfter, density, items, replacement, measure]);

  useLayoutEffect(() => {
    geometryRef.current = geometry;
    const pending = pendingRestoreRef.current;
    if (!grid || !pending || pending.geometry !== geometry) return;
    if (Math.abs(pending.scroll - window.scrollY) > 1) {
      window.scrollTo({ top: pending.scroll, behavior: "instant" });
    }
    pendingRestoreRef.current = null;
    const restored = Math.abs(pending.scroll - window.scrollY) <= 1;
    anchorRef.current = captureAnchor(
      itemsRef.current, geometry, replacementRef.current,
      breakAfterRef.current,
      restored ? pending.preferredId : undefined,
    );
    if (!restored) measure();
  }, [geometry, grid, measure]);

  useLayoutEffect(() => {
    if (!grid) return;
    let frame: number | undefined;
    const onScroll = () => {
      if (frame !== undefined) return;
      frame = window.requestAnimationFrame(() => {
        frame = undefined;
        measure();
      });
    };
    const onResize = () => measure(true);
    const onFocus = (event: FocusEvent) => {
      const target = event.target instanceof Element ? event.target : null;
      const card = target?.closest<HTMLElement>("[data-gallery-id]");
      if (card && grid.contains(card)) {
        setFocusedId(card.dataset.galleryId ?? null);
      } else if (!target?.closest('[role="dialog"]')) {
        setFocusedId(null);
      }
    };
    const observer = typeof ResizeObserver === "undefined"
      ? null : new ResizeObserver(onResize);
    observer?.observe(grid);
    if (grid.parentElement) observer?.observe(grid.parentElement);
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
  }, [grid, measure]);

  useLayoutEffect(() => {
    if (!focusRequest || !grid) return;
    if (pendingRestoreRef.current) return;
    const index = items.findIndex((item) => item.id === focusRequest.id);
    if (index < 0) {
      setFocusRequest(null);
      return;
    }
    const card = [...grid.querySelectorAll<HTMLElement>("[data-gallery-id]")]
      .find((node) => node.dataset.galleryId === focusRequest.id);
    card?.querySelector<HTMLButtonElement>(focusRequest.favorite
      ? ".gallery-card__favorite" : ".gallery-card__button")
      ?.focus({ preventScroll: true });
    const { columns, stride, gap, top } = geometryRef.current;
    const padding = breakPadding(items.length, columns, breakAfter);
    const rowTop = top + Math.floor(
      visualIndex(index, breakAfter, padding) / columns,
    ) * stride;
    const rowBottom = rowTop + stride - gap;
    if (rowTop < window.scrollY || rowBottom > window.scrollY + window.innerHeight) {
      window.scrollTo({
        top: rowTop < window.scrollY ? rowTop : rowBottom - window.innerHeight,
        behavior: "instant",
      });
      measure();
    }
    setFocusRequest(null);
  }, [breakAfter, focusRequest, geometry, grid, items, measure]);

  const onKeyDown = useCallback((event: KeyboardEvent<HTMLElement>) => {
    const target = event.target instanceof Element ? event.target : null;
    const card = target?.closest<HTMLElement>("[data-gallery-id]");
    if (!card) return;
    const listed = itemsRef.current;
    const index = listed.findIndex((item) => item.id === card.dataset.galleryId);
    const favorite = target?.classList.contains("gallery-card__favorite") ?? false;
    let next = index;
    let nextFavorite = favorite;
    const { columns, stride } = geometryRef.current;
    const boundary = breakAfterRef.current;
    const padding = breakPadding(listed.length, columns, boundary);
    const pageRows = Math.max(1, Math.floor(window.innerHeight / stride));
    switch (event.key) {
      case "ArrowRight": next += 1; break;
      case "ArrowLeft": next -= 1; break;
      case "ArrowDown":
        next = physicalIndex(
          visualIndex(index, boundary, padding) + columns,
          listed.length,
          boundary,
          padding,
        );
        break;
      case "ArrowUp":
        next = physicalIndex(
          visualIndex(index, boundary, padding) - columns,
          listed.length,
          boundary,
          padding,
          -1,
        );
        break;
      case "PageDown":
        next = physicalIndex(
          visualIndex(index, boundary, padding) + pageRows * columns,
          listed.length,
          boundary,
          padding,
        );
        break;
      case "PageUp":
        next = physicalIndex(
          visualIndex(index, boundary, padding) - pageRows * columns,
          listed.length,
          boundary,
          padding,
          -1,
        );
        break;
      case "Home": next = 0; break;
      case "End": next = listed.length - 1; break;
      case "Tab":
        if ((!event.shiftKey && !favorite) || (event.shiftKey && favorite)) return;
        next += event.shiftKey ? -1 : 1;
        if (next < 0 || next >= listed.length) return;
        nextFavorite = event.shiftKey;
        break;
      default: return;
    }
    event.preventDefault();
    next = Math.min(listed.length - 1, Math.max(0, next));
    if (listed[next]) {
      setFocusedId(listed[next].id);
      setFocusRequest({ id: listed[next].id, favorite: nextFavorite });
    }
  }, []);

  const focusImage = useCallback((id: string) => {
    if (!grid?.isConnected || !itemsRef.current.some((item) => item.id === id)) return false;
    setFocusedId(id);
    setFocusRequest({ id, favorite: false });
    return true;
  }, [grid]);

  const padding = breakPadding(
    items.length,
    geometry.columns,
    breakAfter,
  );
  const rows = new Set<number>();
  const rowCount = Math.ceil(
    (items.length + padding) / geometry.columns,
  );
  for (let row = geometry.first; row < Math.min(rowCount, geometry.last); row++) {
    rows.add(row);
  }
  for (const id of [focusedId, focusRequest?.id]) {
    const index = id ? items.findIndex((item) => item.id === id) : -1;
    if (index >= 0) {
      rows.add(Math.floor(
        visualIndex(index, breakAfter, padding) / geometry.columns,
      ));
    }
  }
  const segments: Array<
    { kind: "space"; row: number; height: number } |
    {
      kind: "row";
      row: number;
      start: number;
      end: number;
      padding: number;
    }
  > = [];
  let cursor = 0;
  for (const row of [...rows].sort((a, b) => a - b)) {
    if (row > cursor) {
      segments.push({
        kind: "space", row: cursor,
        height: (row - cursor) * geometry.stride - geometry.gap,
      });
    }
    const visualStart = row * geometry.columns;
    const visualEnd = Math.min(
      items.length + padding,
      (row + 1) * geometry.columns,
    );
    if (
      padding > 0
      && visualStart < breakAfter
      && visualEnd > breakAfter
    ) {
      segments.push({
        kind: "row",
        row,
        start: visualStart,
        end: breakAfter,
        padding,
      });
    } else {
      segments.push({
        kind: "row",
        row,
        start: visualStart >= breakAfter + padding
          ? visualStart - padding
          : visualStart,
        end: visualEnd > breakAfter
          ? visualEnd - padding
          : visualEnd,
        padding: 0,
      });
    }
    cursor = row + 1;
  }
  if (cursor < rowCount) {
    segments.push({
      kind: "space", row: cursor,
      height: (rowCount - cursor) * geometry.stride - geometry.gap,
    });
  }

  return { attachGrid: setGrid, segments, onKeyDown, focusImage };
}
