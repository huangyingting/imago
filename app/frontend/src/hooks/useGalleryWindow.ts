import {
  useCallback,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import {
  type GalleryAnchor,
  type GalleryItem as Item,
  type GalleryNavigation,
  OVERSCAN_ROWS,
  survivingAnchor,
  useGalleryViewport,
} from "./useGalleryViewport";

interface Geometry {
  columns: number;
  stride: number;
  gap: number;
  top: number;
  first: number;
  last: number;
}
interface Anchor extends GalleryAnchor {
  offset: number;
  scroll: number;
  top: number;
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

function galleryRowWindow(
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

  const navigation = useMemo<GalleryNavigation>(() => {
    const move = (index: number, rows: number) => {
      const listed = itemsRef.current;
      const { columns } = geometryRef.current;
      const boundary = breakAfterRef.current;
      const padding = breakPadding(listed.length, columns, boundary);
      return physicalIndex(
        visualIndex(index, boundary, padding) + rows * columns,
        listed.length,
        boundary,
        padding,
        rows < 0 ? -1 : 1,
      );
    };
    const pageRows = () =>
      Math.max(1, Math.floor(window.innerHeight / geometryRef.current.stride));
    return {
      above: (index) => move(index, -1),
      below: (index) => move(index, 1),
      pageAbove: (index) => move(index, -pageRows()),
      pageBelow: (index) => move(index, pageRows()),
    };
  }, []);

  const rowSpan = useCallback((index: number) => {
    const { columns, stride, gap, top } = geometryRef.current;
    const boundary = breakAfterRef.current;
    const padding = breakPadding(itemsRef.current.length, columns, boundary);
    const rowTop = top + Math.floor(
      visualIndex(index, boundary, padding) / columns,
    ) * stride;
    return { top: rowTop, bottom: rowTop + stride - gap };
  }, []);

  const { focusedId, focusRequestId, onKeyDown, focusImage } = useGalleryViewport({
    container: grid,
    active: true,
    items,
    measure: (resized) => measure(resized),
    navigation,
    rowSpan,
    busy: () => pendingRestoreRef.current !== null,
    layoutKey: geometry,
  });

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
  for (const id of [focusedId, focusRequestId]) {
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
