export interface ComparisonViewerImage {
  id: string;
  width: number;
  height: number;
}

export interface ComparisonViewerPlacement {
  column: number;
  row: number;
  columnSpan: number;
  rowSpan: number;
}

export interface ComparisonViewerImagePlacement
  extends ComparisonViewerPlacement {
  id: string;
}

export interface ComparisonViewerLayout {
  columns: number;
  rows: number;
  images: ComparisonViewerImagePlacement[];
  info: ComparisonViewerPlacement;
}

interface LayoutCandidate extends ComparisonViewerLayout {
  score: number;
  emptyCells: number;
}

const GRID_GAP = 1;
const GROUP_CAPTION_HEIGHT = 46;

function occupiedCells(
  column: number,
  row: number,
  columnSpan: number,
  rowSpan: number,
): Set<string> {
  const occupied = new Set<string>();
  for (let y = row; y < row + rowSpan; y += 1) {
    for (let x = column; x < column + columnSpan; x += 1) {
      occupied.add(`${x}:${y}`);
    }
  }
  return occupied;
}

function distanceToInfo(
  image: ComparisonViewerPlacement,
  info: ComparisonViewerPlacement,
): number {
  const columnDistance = Math.max(
    info.column - (image.column + image.columnSpan),
    image.column - (info.column + info.columnSpan),
    0,
  );
  const rowDistance = Math.max(
    info.row - (image.row + image.rowSpan),
    image.row - (info.row + info.rowSpan),
    0,
  );
  return columnDistance + rowDistance;
}

/**
 * Finds a compact grid that gives every image the largest possible contained
 * area, then places the information tile without making it unreadable.
 */
export function calculateComparisonViewerLayout(
  images: ComparisonViewerImage[],
  width: number,
  height: number,
  selectedId: string,
  showCaptions: boolean,
): ComparisonViewerLayout {
  const safeWidth = Math.max(1, width);
  const safeHeight = Math.max(1, height);
  const viewportArea = safeWidth * safeHeight;
  const itemCount = images.length;
  const maximumDimension = Math.max(2, itemCount + 1);
  let best: LayoutCandidate | null = null;

  for (let columns = 1; columns <= maximumDimension; columns += 1) {
    for (let rows = 1; rows <= maximumDimension; rows += 1) {
      const capacity = columns * rows;
      for (let columnSpan = 1; columnSpan <= Math.min(2, columns); columnSpan += 1) {
        for (let rowSpan = 1; rowSpan <= Math.min(2, rows); rowSpan += 1) {
          const infoCells = columnSpan * rowSpan;
          if (infoCells > 2 || capacity - infoCells < itemCount) {
            continue;
          }
          const emptyCells = capacity - infoCells - itemCount;
          if (emptyCells > 2) {
            continue;
          }

          const cellWidth =
            (safeWidth - GRID_GAP * Math.max(0, columns - 1)) / columns;
          const cellHeight =
            (safeHeight - GRID_GAP * Math.max(0, rows - 1)) / rows;
          if (cellWidth <= 0 || cellHeight <= 0) {
            continue;
          }

          for (let infoRow = 0; infoRow <= rows - rowSpan; infoRow += 1) {
            for (
              let infoColumn = 0;
              infoColumn <= columns - columnSpan;
              infoColumn += 1
            ) {
              const occupied = occupiedCells(
                infoColumn,
                infoRow,
                columnSpan,
                rowSpan,
              );
              const available: ComparisonViewerPlacement[] = [];
              for (let row = 0; row < rows; row += 1) {
                for (let column = 0; column < columns; column += 1) {
                  if (!occupied.has(`${column}:${row}`)) {
                    available.push({
                      column: column + 1,
                      row: row + 1,
                      columnSpan: 1,
                      rowSpan: 1,
                    });
                  }
                }
              }
              const placements = images.map((image, index) => ({
                ...available[index],
                id: image.id,
              }));
              const captionHeight = showCaptions ? GROUP_CAPTION_HEIGHT : 0;
              const imageAreas = images.map((image) => {
                const ratio =
                  image.width > 0 && image.height > 0
                    ? image.width / image.height
                    : 1;
                const mediaHeight = Math.max(1, cellHeight - captionHeight);
                const fittedWidth = Math.min(cellWidth, mediaHeight * ratio);
                const fittedHeight = Math.min(
                  mediaHeight,
                  fittedWidth / ratio,
                );
                return fittedWidth * fittedHeight;
              });
              const totalImageArea = imageAreas.reduce(
                (sum, area) => sum + area,
                0,
              );
              const smallestImageArea = Math.min(...imageAreas);
              const infoWidth =
                cellWidth * columnSpan + GRID_GAP * (columnSpan - 1);
              const infoHeight =
                cellHeight * rowSpan + GRID_GAP * (rowSpan - 1);
              const targetInfoWidth = Math.min(
                320,
                Math.max(200, safeWidth * 0.34),
              );
              const targetInfoHeight = Math.min(
                190,
                Math.max(140, safeHeight * 0.28),
              );
              const infoReadability =
                Math.min(1, infoWidth / targetInfoWidth)
                * Math.min(1, infoHeight / targetInfoHeight);
              const info: ComparisonViewerPlacement = {
                column: infoColumn + 1,
                row: infoRow + 1,
                columnSpan,
                rowSpan,
              };
              const selected = placements.find(
                (placement) => placement.id === selectedId,
              );
              const adjacency = selected
                ? 1 / (1 + distanceToInfo(selected, info))
                : 0;
              const preferRightEdge =
                safeWidth >= safeHeight && columns > 1;
              const edgePreference = preferRightEdge
                ? (infoColumn + columnSpan) / columns
                : (infoRow + rowSpan) / rows;
              const score =
                totalImageArea
                + smallestImageArea * 0.45
                + viewportArea * 0.06 * infoReadability
                - viewportArea * 0.4 * (1 - infoReadability) ** 2
                - emptyCells * cellWidth * cellHeight * 0.12
                + viewportArea * 0.012 * edgePreference
                + viewportArea * 0.008 * adjacency;
              const candidate: LayoutCandidate = {
                columns,
                rows,
                images: placements,
                info,
                score,
                emptyCells,
              };
              if (
                !best
                || candidate.score > best.score
                || (
                  candidate.score === best.score
                  && candidate.emptyCells < best.emptyCells
                )
              ) {
                best = candidate;
              }
            }
          }
        }
      }
    }
  }

  if (!best) {
    return {
      columns: 1,
      rows: itemCount + 1,
      images: images.map((image, index) => ({
        id: image.id,
        column: 1,
        row: index + 1,
        columnSpan: 1,
        rowSpan: 1,
      })),
      info: {
        column: 1,
        row: itemCount + 1,
        columnSpan: 1,
        rowSpan: 1,
      },
    };
  }

  return {
    columns: best.columns,
    rows: best.rows,
    images: best.images,
    info: best.info,
  };
}
