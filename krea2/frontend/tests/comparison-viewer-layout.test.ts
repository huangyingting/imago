import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import {
  calculateComparisonViewerLayout,
  type ComparisonViewerLayout,
} from "../src/lib/comparisonViewer";

function occupied(layout: ComparisonViewerLayout): string[] {
  const cells: string[] = [];
  for (const placement of layout.images) {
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
  it("pins the full source image inside its media box without cropping", () => {
    const styles = readFileSync(
      resolve("frontend/src/styles.css"),
      "utf8",
    );
    const rule = styles.match(
      /\.comparison-image-viewer__media img\s*\{([^}]+)\}/,
    )?.[1];

    expect(rule).toContain("position: absolute");
    expect(rule).toContain("inset: 0");
    expect(rule).toContain("width: 100%");
    expect(rule).toContain("height: 100%");
    expect(rule).toContain("object-fit: contain");
    expect(rule).toContain("object-position: center");
    expect(styles).not.toMatch(
      /\.comparison-image-viewer__tile:hover[^}]+transform:\s*scale/,
    );
  });

  it("keeps compact result details readable without scrolling", () => {
    const styles = readFileSync(
      resolve("frontend/src/styles.css"),
      "utf8",
    );
    const triggerRule = styles.match(
      /\.comparison-grid__info-toggle\s*\{([^}]+)\}/,
    )?.[1];
    const detailsRule = styles.match(
      /\.comparison-grid__details\s*\{([^}]+)\}/,
    )?.[1];
    const promptRule = styles.match(
      /\.comparison-grid__details p\s*\{([^}]+)\}/,
    )?.[1];

    expect(triggerRule).not.toContain("position: absolute");
    expect(detailsRule).toContain("inset: 0");
    expect(detailsRule).toContain("overflow: hidden");
    expect(detailsRule).toContain("place-content: center");
    expect(detailsRule).toContain("justify-items: center");
    expect(detailsRule).toContain("text-align: center");
    expect(detailsRule).toContain("border: 0");
    expect(detailsRule).toContain("border-radius: 0");
    expect(detailsRule).toContain("transparent");
    expect(promptRule).toContain("text-overflow: ellipsis");
    expect(promptRule).toContain("-webkit-line-clamp: 7");
  });

  it("maximizes a mixed image grid before assigning the remaining strip", () => {
    const images = Array.from({ length: 5 }, (_, index) => ({
      id: `image-${index}`,
      width: index % 2 === 0 ? 2048 : 1024,
      height: index % 2 === 0 ? 1024 : 2048,
    }));

    const wide = calculateComparisonViewerLayout(
      images,
      1920,
      1080,
    );
    const tall = calculateComparisonViewerLayout(
      images,
      390,
      844,
    );

    expect(wide.infoPosition).toBe("right");
    expect(tall.rows).toBeGreaterThan(tall.columns);
    expect(tall.infoPosition).toBe("bottom");
    expect(new Set(occupied(wide))).toHaveLength(occupied(wide).length);
    expect(new Set(occupied(tall))).toHaveLength(occupied(tall).length);
    expect(wide.stageWidth).toBeLessThanOrEqual(1920);
    expect(wide.stageHeight).toBeLessThanOrEqual(1080);
    expect(tall.stageWidth).toBeLessThanOrEqual(390);
    expect(tall.stageHeight).toBeLessThanOrEqual(844);
  });

  it("puts single-image details in the unused side or bottom strip", () => {
    const landscape = calculateComparisonViewerLayout(
      [{ id: "landscape", width: 2048, height: 1024 }],
      1920,
      1080,
    );
    const portrait = calculateComparisonViewerLayout(
      [{ id: "portrait", width: 1024, height: 2048 }],
      1920,
      1080,
    );

    expect(landscape.infoPosition).toBe("bottom");
    expect(landscape.stageWidth).toBe(1920);
    expect(landscape.stageHeight).toBeLessThan(1080);
    expect(portrait.infoPosition).toBe("right");
    expect(portrait.stageWidth).toBeLessThan(1920);
    expect(portrait.stageHeight).toBe(1080);
    expect(new Set(occupied(landscape))).toHaveLength(1);
    expect(new Set(occupied(portrait))).toHaveLength(1);
  });

  it("uses a regular 2x2 image grid when it yields the largest square images", () => {
    const layout = calculateComparisonViewerLayout(
      Array.from({ length: 4 }, (_, index) => ({
        id: `square-${index}`,
        width: 1024,
        height: 1024,
      })),
      1920,
      1080,
    );

    expect(layout.columns).toBe(2);
    expect(layout.rows).toBe(2);
    expect(layout.infoPosition).toBe("right");
    expect(1920 - layout.stageWidth - 1).toBeCloseTo(400);
    expect(layout.stageHeight).toBe(1080);
  });

  it("reserves the shared responsive width for a right-side panel", () => {
    const layout = calculateComparisonViewerLayout(
      [{ id: "portrait", width: 1024, height: 2048 }],
      1200,
      900,
    );

    expect(layout.infoPosition).toBe("right");
    expect(1200 - layout.stageWidth - 1).toBeCloseTo(340);
  });
});
