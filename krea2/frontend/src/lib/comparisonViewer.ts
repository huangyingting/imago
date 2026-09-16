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
  infoPosition: "right" | "bottom";
  infoSize: number;
  stageWidth: number;
  stageHeight: number;
  stageFillAxis: "width" | "height" | "both" | "none";
  uniformAspectRatio: boolean;
}

interface LayoutCandidate extends ComparisonViewerLayout {
  score: number;
  emptyCells: number;
  infoArea: number;
}

const GRID_GAP = 0;
const SIDE_PANEL_MIN_WIDTH = 300;
const SIDE_PANEL_MAX_WIDTH = 360;
const SIDE_PANEL_VIEWPORT_RATIO = 0.22;

function imageRatio(image: ComparisonViewerImage): number {
  return image.width > 0 && image.height > 0
    ? image.width / image.height
    : 1;
}

function sameAspectRatio(images: ComparisonViewerImage[]): boolean {
  const first = imageRatio(images[0]!);
  return images.every(
    (image) => Math.abs(imageRatio(image) - first) < 1e-6,
  );
}

function fittedArea(
  image: ComparisonViewerImage,
  cellWidth: number,
  cellHeight: number,
): number {
  const ratio = imageRatio(image);
  const width = Math.min(cellWidth, cellHeight * ratio);
  const height = Math.min(cellHeight, width / ratio);
  return width * height;
}

function imagePlacements(
  images: ComparisonViewerImage[],
  columns: number,
): ComparisonViewerImagePlacement[] {
  return images.map((image, index) => ({
    id: image.id,
    column: index % columns + 1,
    row: Math.floor(index / columns) + 1,
    columnSpan: 1,
    rowSpan: 1,
  }));
}

function candidateForRightInfo(
  images: ComparisonViewerImage[],
  width: number,
  height: number,
  columns: number,
  rows: number,
  sidePanelWidth: number,
): LayoutCandidate | null {
  const maximumStageWidth = width - sidePanelWidth - GRID_GAP;
  const cellHeight =
    (height - GRID_GAP * Math.max(0, rows - 1)) / rows;
  const maximumCellWidth =
    (
      maximumStageWidth
      - GRID_GAP * Math.max(0, columns - 1)
    ) / columns;
  if (maximumCellWidth <= 0 || cellHeight <= 0) return null;

  const widestRatio = Math.max(...images.map(imageRatio));
  const cellWidth = maximumCellWidth >= cellHeight * widestRatio
    ? cellHeight * widestRatio
    : maximumCellWidth;
  const fittedCellHeight = Math.min(cellHeight, cellWidth / widestRatio);
  const stageWidth =
    cellWidth * columns + GRID_GAP * Math.max(0, columns - 1);
  const stageHeight =
    fittedCellHeight * rows + GRID_GAP * Math.max(0, rows - 1);
  const fillsWidth = Math.abs(stageWidth - maximumStageWidth) < 1e-6;
  const fillsHeight = Math.abs(stageHeight - height) < 1e-6;
  const imageAreas = images.map((image) =>
    fittedArea(image, cellWidth, fittedCellHeight)
  );
  const emptyCells = columns * rows - images.length;
  const infoArea = sidePanelWidth * height;
  const totalImageArea = imageAreas.reduce((sum, area) => sum + area, 0);
  const smallestImageArea = Math.min(...imageAreas);

  return {
    columns,
    rows,
    images: imagePlacements(images, columns),
    infoPosition: "right",
    infoSize: sidePanelWidth,
    stageWidth,
    stageHeight,
    stageFillAxis: fillsWidth && fillsHeight
      ? "both"
      : fillsWidth
        ? "width"
        : "height",
    uniformAspectRatio: sameAspectRatio(images),
    emptyCells,
    infoArea,
    score:
      totalImageArea
      + smallestImageArea * 0.35
      - emptyCells * cellWidth * cellHeight * 0.1,
  };
}

function candidateForBottomInfo(
  images: ComparisonViewerImage[],
  width: number,
  height: number,
  columns: number,
  rows: number,
  minimumInfoHeight: number,
): LayoutCandidate | null {
  const maximumStageHeight = height - minimumInfoHeight - GRID_GAP;
  const cellWidth =
    (width - GRID_GAP * Math.max(0, columns - 1)) / columns;
  const maximumCellHeight =
    (
      maximumStageHeight
      - GRID_GAP * Math.max(0, rows - 1)
    ) / rows;
  if (cellWidth <= 0 || maximumCellHeight <= 0) return null;

  const narrowestRatio = Math.min(...images.map(imageRatio));
  const cellHeight = maximumCellHeight >= cellWidth / narrowestRatio
    ? cellWidth / narrowestRatio
    : maximumCellHeight;
  const fittedCellWidth = Math.min(cellWidth, cellHeight * narrowestRatio);
  const stageWidth =
    fittedCellWidth * columns + GRID_GAP * Math.max(0, columns - 1);
  const stageHeight =
    cellHeight * rows + GRID_GAP * Math.max(0, rows - 1);
  const fillsWidth = Math.abs(stageWidth - width) < 1e-6;
  const fillsHeight = Math.abs(stageHeight - maximumStageHeight) < 1e-6;
  const imageAreas = images.map((image) =>
    fittedArea(image, fittedCellWidth, cellHeight)
  );
  const emptyCells = columns * rows - images.length;
  const infoArea = width * Math.max(0, height - stageHeight - GRID_GAP);
  const totalImageArea = imageAreas.reduce((sum, area) => sum + area, 0);
  const smallestImageArea = Math.min(...imageAreas);

  return {
    columns,
    rows,
    images: imagePlacements(images, columns),
    infoPosition: "bottom",
    infoSize: minimumInfoHeight,
    stageWidth,
    stageHeight,
    stageFillAxis: fillsWidth && fillsHeight
      ? "both"
      : fillsWidth
        ? "width"
        : "height",
    uniformAspectRatio: sameAspectRatio(images),
    emptyCells,
    infoArea,
    score:
      totalImageArea
      + smallestImageArea * 0.35
      - emptyCells * cellWidth * cellHeight * 0.1,
  };
}

/**
 * Maximizes the contained image area first, then gives the remaining strip to
 * the information panel. Images always occupy a regular M×N grid.
 */
export function calculateComparisonViewerLayout(
  images: ComparisonViewerImage[],
  width: number,
  height: number,
): ComparisonViewerLayout {
  const safeImages = images.length > 0
    ? images
    : [{ id: "empty", width: 1, height: 1 }];
  const safeWidth = Math.max(1, width);
  const safeHeight = Math.max(1, height);
  const sidePanelWidth = Math.min(
    SIDE_PANEL_MAX_WIDTH,
    Math.max(SIDE_PANEL_MIN_WIDTH, safeWidth * SIDE_PANEL_VIEWPORT_RATIO),
  );
  const minimumInfoHeight = safeWidth >= 621
    ? Math.min(
        132,
        Math.max(112, safeHeight * 0.11),
        safeHeight * 0.35,
      )
    : Math.min(
        240,
        Math.max(168, safeHeight * 0.24),
        safeHeight * 0.42,
      );
  const workspaceRatio = safeWidth / safeHeight;
  const bottomOnly = workspaceRatio < 1;
  let best: LayoutCandidate | null = null;

  for (let columns = 1; columns <= safeImages.length; columns += 1) {
    const rows = Math.ceil(safeImages.length / columns);
    const candidates = [
      bottomOnly
        ? null
        : candidateForRightInfo(
        safeImages,
        safeWidth,
        safeHeight,
        columns,
        rows,
        sidePanelWidth,
      ),
      candidateForBottomInfo(
        safeImages,
        safeWidth,
        safeHeight,
        columns,
        rows,
        minimumInfoHeight,
      ),
    ];
    for (const candidate of candidates) {
      if (
        candidate
        && (
          !best
          || candidate.score > best.score
          || (
            candidate.score === best.score
            && candidate.emptyCells < best.emptyCells
          )
          || (
            candidate.score === best.score
            && candidate.emptyCells === best.emptyCells
            && candidate.infoArea > best.infoArea
          )
        )
      ) {
        best = candidate;
      }
    }
  }

  if (!best) {
    const fallbackInfoHeight = Math.min(
      minimumInfoHeight,
      Math.max(0, safeHeight - GRID_GAP - 1),
    );
    return {
      columns: 1,
      rows: safeImages.length,
      images: imagePlacements(safeImages, 1),
      infoPosition: "bottom",
      infoSize: fallbackInfoHeight,
      stageWidth: safeWidth,
      stageHeight: Math.max(
        1,
        safeHeight - fallbackInfoHeight - GRID_GAP,
      ),
      stageFillAxis: "none",
      uniformAspectRatio: sameAspectRatio(safeImages),
    };
  }

  return {
    columns: best.columns,
    rows: best.rows,
    images: best.images,
    infoPosition: best.infoPosition,
    infoSize: best.infoSize,
    stageWidth: best.stageWidth,
    stageHeight: best.stageHeight,
    stageFillAxis: best.stageFillAxis,
    uniformAspectRatio: best.uniformAspectRatio,
  };
}
