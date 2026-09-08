import { describe, expect, it } from "vitest";

import {
  calculateComparisonViewerLayout,
  type ComparisonViewerLayout,
} from "../src/lib/comparisonViewer";

function occupied(layout: ComparisonViewerLayout): string[] {
  const cells: string[] = [];
  for (const placement of [...layout.images, layout.info]) {
    for (
      let row = placement.row;
      row < placement.row + placement.rowSpan;
      row += 1
    ) {
      for (
        let column = placement.column;
        column < placement.column + placement.columnSpan;
        column += 1
      ) {
        expect(column).toBeLessThanOrEqual(layout.columns);
        expect(row).toBeLessThanOrEqual(layout.rows);
        cells.push(`${column}:${row}`);
      }
    }
  }
  return cells;
}

describe("comparison viewer layout", () => {
  it("adapts a mixed image group to the viewport without overlapping tiles", () => {
    const images = Array.from({ length: 5 }, (_, index) => ({
      id: `image-${index}`,
      width: index % 2 === 0 ? 2048 : 1024,
      height: index % 2 === 0 ? 1024 : 2048,
    }));

    const wide = calculateComparisonViewerLayout(
      images,
      1920,
      1080,
      "image-0",
      true,
    );
    const tall = calculateComparisonViewerLayout(
      images,
      390,
      844,
      "image-0",
      true,
    );

    expect(wide.columns).toBeGreaterThan(wide.rows);
    expect(tall.rows).toBeGreaterThan(tall.columns);
    expect(new Set(occupied(wide))).toHaveLength(occupied(wide).length);
    expect(new Set(occupied(tall))).toHaveLength(occupied(tall).length);
  });

  it("moves the information tile around a single image based on its shape", () => {
    const landscape = calculateComparisonViewerLayout(
      [{ id: "landscape", width: 2048, height: 1024 }],
      1920,
      1080,
      "landscape",
      false,
    );
    const portrait = calculateComparisonViewerLayout(
      [{ id: "portrait", width: 1024, height: 2048 }],
      1920,
      1080,
      "portrait",
      false,
    );

    expect(landscape.info.row).toBe(2);
    expect(portrait.info.column).toBe(2);
    expect(new Set(occupied(landscape))).toHaveLength(2);
    expect(new Set(occupied(portrait))).toHaveLength(2);
  });
});
