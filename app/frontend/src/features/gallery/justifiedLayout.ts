export interface JustifiedItemInput {
  id: string;
  width: number;
  height: number;
}

export interface JustifiedTile<T extends JustifiedItemInput = JustifiedItemInput> {
  item: T;
  index: number;
  width: number;
  height: number;
}

export interface JustifiedRow<T extends JustifiedItemInput = JustifiedItemInput> {
  rowIndex: number;
  top: number;
  height: number;
  items: JustifiedTile<T>[];
}

export interface JustifiedLayout<T extends JustifiedItemInput = JustifiedItemInput> {
  rows: JustifiedRow<T>[];
  totalHeight: number;
}

const MIN_RATIO = 0.42;
const MAX_RATIO = 3.0;

function safeRatio(width: number, height: number): number {
  const w = width > 0 ? width : 1;
  const h = height > 0 ? height : 1;
  return Math.min(MAX_RATIO, Math.max(MIN_RATIO, w / h));
}

/**
 * Computes equal-height justified rows (Google Photos / Flickr style) that
 * preserve each image's natural aspect ratio with flush left/right edges.
 */
export function computeJustifiedLayout<T extends JustifiedItemInput>(
  items: readonly T[],
  containerWidth: number,
  targetRowHeight: number,
  gap: number,
): JustifiedLayout<T> {
  if (items.length === 0) {
    return { rows: [], totalHeight: 0 };
  }
  const width = Math.max(200, containerWidth);
  const targetH = Math.max(96, targetRowHeight);
  const safeGap = Math.max(0, gap);
  const rows: JustifiedRow<T>[] = [];

  let cursor = 0;
  let top = 0;

  while (cursor < items.length) {
    const rowItems: Array<{ item: T; index: number; ratio: number }> = [];
    let ratioSum = 0;

    while (cursor < items.length) {
      const item = items[cursor];
      const ratio = safeRatio(item.width, item.height);
      const nextRatioSum = ratioSum + ratio;
      const nextGaps = rowItems.length * safeGap;
      const projectedWidth = nextRatioSum * targetH + nextGaps;

      rowItems.push({ item, index: cursor, ratio });
      ratioSum = nextRatioSum;
      cursor += 1;

      if (projectedWidth >= width) {
        // Check if dropping the last item gets closer to target row height
        // when at least 2 items are present and adding it squishes too much.
        if (rowItems.length > 1) {
          const withHeight = (width - (rowItems.length - 1) * safeGap) / ratioSum;
          const prevRatioSum = ratioSum - ratio;
          const withoutHeight =
            (width - (rowItems.length - 2) * safeGap) / prevRatioSum;
          if (
            withHeight < targetH * 0.72 &&
            withoutHeight <= targetH * 1.42 &&
            Math.abs(withoutHeight - targetH) < Math.abs(withHeight - targetH)
          ) {
            rowItems.pop();
            ratioSum = prevRatioSum;
            cursor -= 1;
          }
        }
        break;
      }
    }

    const isLastIncomplete =
      cursor === items.length &&
      ratioSum * targetH + (rowItems.length - 1) * safeGap < width * 0.88;

    const totalGaps = (rowItems.length - 1) * safeGap;
    const rawHeight = isLastIncomplete
      ? targetH
      : (width - totalGaps) / Math.max(0.01, ratioSum);
    const rowHeight = isLastIncomplete
      ? targetH
      : Math.max(targetH * 0.56, Math.min(targetH * 1.48, rawHeight));

    const tiles: JustifiedTile<T>[] = [];
    let usedWidth = 0;

    for (let i = 0; i < rowItems.length; i++) {
      const entry = rowItems[i];
      let tileWidth = entry.ratio * rowHeight;
      if (!isLastIncomplete && i === rowItems.length - 1) {
        tileWidth = Math.max(48, width - totalGaps - usedWidth);
      } else {
        tileWidth = Math.min(width, Math.max(48, tileWidth));
      }
      usedWidth += tileWidth;
      tiles.push({
        item: entry.item,
        index: entry.index,
        width: Math.round(tileWidth * 100) / 100,
        height: Math.round(rowHeight * 100) / 100,
      });
    }

    const roundedH = Math.round(rowHeight * 100) / 100;
    rows.push({
      rowIndex: rows.length,
      top,
      height: roundedH,
      items: tiles,
    });
    top += roundedH + safeGap;
  }

  return {
    rows,
    totalHeight: Math.max(0, top - safeGap),
  };
}
