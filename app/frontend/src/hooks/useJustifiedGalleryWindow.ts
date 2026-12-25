import {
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
import {
  type GalleryAnchor,
  type GalleryNavigation,
  OVERSCAN_ROWS,
  survivingAnchor,
  useGalleryViewport,
} from "./useGalleryViewport";

const JUSTIFIED_GAP = 6;

const TARGET_ROW_HEIGHT: Record<string, number> = {
  compact: 168,
  cozy: 236,
  roomy: 316,
};

interface Metrics {
  /** The container's top in document coordinates. */
  top: number;
  scroll: number;
  viewport: number;
}

interface Anchor extends GalleryAnchor {
  /** Scroll position minus the anchor row's top. */
  offset: number;
  scroll: number;
  top: number;
}

interface RowRange { start: number; end: number }

/** The rows meeting the viewport, widened by the overscan. */
function visibleRows(
  rows: readonly JustifiedRow[],
  { top, scroll, viewport }: Metrics,
): RowRange {
  if (rows.length === 0) return { start: 0, end: 0 };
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
  const start = Math.max(0, Math.min(rows.length - 1, first - OVERSCAN_ROWS));
  const end = Math.min(rows.length, Math.max(start + 1, last + OVERSCAN_ROWS));
  return { start, end };
}

function rowOf(rows: readonly JustifiedRow[], index: number): number {
  return rows.findIndex((row) => row.items.some((tile) => tile.index === index));
}

/**
 * Justified ("natural" aspect) gallery rows, mounted only near the viewport.
 *
 * Scrolling re-renders only when the mounted row range changes. When the
 * layout changes under a reader who has scrolled into the gallery (new
 * images at the head, a resize, a deletion), the card at the top of the
 * viewport stays where it was.
 */
export function useJustifiedGalleryWindow<T extends JustifiedItemInput>(
  items: readonly T[],
  density: string,
  active: boolean,
  replacement = 0,
) {
  const [container, setContainer] = useState<HTMLElement | null>(null);
  const [containerWidth, setContainerWidth] = useState(1040);
  const [range, setRange] = useState<RowRange>({ start: 0, end: 0 });
  const metricsRef = useRef<Metrics>({ top: 0, scroll: 0, viewport: 900 });
  const anchorRef = useRef<Anchor | null>(null);
  const replacementRef = useRef(replacement);
  replacementRef.current = replacement;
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

  const captureAnchor = useCallback(() => {
    const { rows } = layoutRef.current;
    const { top, scroll } = metricsRef.current;
    const row = rows.find((candidate) => candidate.top + candidate.height >= scroll - top);
    const tile = row?.items[0];
    anchorRef.current = row && tile ? {
      id: tile.item.id,
      index: tile.index,
      items: itemsRef.current,
      replacement: replacementRef.current,
      offset: scroll - top - row.top,
      scroll,
      top,
    } : null;
  }, []);

  const measure = useCallback(() => {
    if (!container || !active) return;
    const rect = container.getBoundingClientRect();
    const width = rect.width > 0 ? Math.floor(rect.width) : 1040;
    metricsRef.current = {
      top: rect.top + window.scrollY,
      scroll: window.scrollY,
      viewport: window.innerHeight || 900,
    };
    setContainerWidth((previous) => (previous === width ? previous : width));
    const next = visibleRows(layoutRef.current.rows, metricsRef.current);
    setRange((current) =>
      current.start === next.start && current.end === next.end ? current : next);
    captureAnchor();
  }, [active, captureAnchor, container]);

  // Keep the anchored card in place across layout changes, then re-measure.
  useLayoutEffect(() => {
    if (!active) {
      anchorRef.current = null;
      return;
    }
    const anchor = anchorRef.current;
    if (container && anchor && anchor.scroll > anchor.top) {
      const listed = itemsRef.current;
      const id = survivingAnchor(anchor, listed, replacementRef.current);
      const tileIndex = id === undefined
        ? -1
        : listed.findIndex((item) => item.id === id);
      const row = tileIndex >= 0 ? layout.rows[rowOf(layout.rows, tileIndex)] : undefined;
      if (row) {
        const top = container.getBoundingClientRect().top + window.scrollY;
        const target = Math.max(0, top + row.top + anchor.offset);
        if (Math.abs(target - window.scrollY) > 1) {
          window.scrollTo({ top: target, behavior: "instant" });
        }
      }
    }
    measure();
  }, [active, container, layout, measure]);

  const navigation = useMemo<GalleryNavigation>(() => {
    const step = (index: number, direction: 1 | -1) => {
      const { rows } = layoutRef.current;
      const rowIndex = rowOf(rows, index);
      const target = rows[rowIndex + direction];
      if (rowIndex < 0 || !target) return index;
      const column = rows[rowIndex].items.findIndex((tile) => tile.index === index);
      return target.items[Math.min(column, target.items.length - 1)].index;
    };
    const page = (index: number, direction: 1 | -1) => {
      const { rows } = layoutRef.current;
      const startRow = rows[rowOf(rows, index)];
      if (!startRow) return index;
      const screen = metricsRef.current.viewport;
      let next = index;
      for (;;) {
        const candidate = step(next, direction);
        const row = rows[rowOf(rows, candidate)];
        if (candidate === next || !row || Math.abs(row.top - startRow.top) > screen) break;
        next = candidate;
      }
      // Always move at least one row when there is one.
      return next === index ? step(index, direction) : next;
    };
    return {
      above: (index) => step(index, -1),
      below: (index) => step(index, 1),
      pageAbove: (index) => page(index, -1),
      pageBelow: (index) => page(index, 1),
    };
  }, []);

  const rowSpan = useCallback((index: number) => {
    const { rows } = layoutRef.current;
    const row = rows[rowOf(rows, index)];
    if (!row) return null;
    const top = metricsRef.current.top + row.top;
    return { top, bottom: top + row.height };
  }, []);

  const { focusedId, focusRequestId, onKeyDown, focusImage } = useGalleryViewport({
    container,
    active,
    items,
    measure: () => measure(),
    navigation,
    rowSpan,
    layoutKey: range,
  });

  const windowSlice = useMemo(() => {
    const rows = layout.rows;
    if (rows.length === 0) {
      return { topSpace: 0, bottomSpace: 0, rows: [] as JustifiedRow<T>[] };
    }
    let start = Math.min(range.start, rows.length - 1);
    let end = Math.min(rows.length, Math.max(start + 1, range.end));
    // Keep focused (and about-to-be-focused) rows mounted so keyboard
    // navigation never drops focus.
    for (const id of [focusedId, focusRequestId]) {
      const pinned = id
        ? rows.findIndex((row) => row.items.some((tile) => tile.item.id === id))
        : -1;
      if (pinned >= 0) {
        start = Math.min(start, pinned);
        end = Math.max(end, pinned + 1);
      }
    }
    const topSpace = start > 0 ? Math.max(0, rows[start].top - JUSTIFIED_GAP) : 0;
    const lastMounted = rows[end - 1];
    const bottomSpace =
      end < rows.length
        ? Math.max(0, layout.totalHeight - (lastMounted.top + lastMounted.height + JUSTIFIED_GAP))
        : 0;
    return { topSpace, bottomSpace, rows: rows.slice(start, end) };
  }, [focusRequestId, focusedId, layout, range]);

  return {
    attachGrid: setContainer,
    topSpace: windowSlice.topSpace,
    bottomSpace: windowSlice.bottomSpace,
    rows: windowSlice.rows,
    onKeyDown,
    focusImage,
  };
}
