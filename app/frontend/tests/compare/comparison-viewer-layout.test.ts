import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";

import {
  calculateComparisonViewerLayout,
  type ComparisonViewerLayout,
} from "../../src/features/compare/comparisonViewer";

function loadStylesheet(entryPath: string): string {
  const absolute = resolve(entryPath);
  const raw = readFileSync(absolute, "utf8");
  return raw.replace(
    /@import\s+["']([^"']+)["'](?:\s+layer\([^)]+\))?\s*;/g,
    (_, specifier: string) =>
      specifier.startsWith(".") ? loadStylesheet(resolve(dirname(absolute), specifier)) : "",
  );
}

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
    const styles = loadStylesheet("frontend/src/styles.css");
    const rule = styles.match(
      /\.comparison-image-viewer__media img\s*\{([^}]+)\}/,
    )?.[1];

    expect(rule).toContain("position: absolute");
    expect(rule).toContain("inset: 0");
    expect(rule).toContain("width: 100%");
    expect(rule).toContain("height: 100%");
    expect(rule).toContain("margin: 0");
    expect(rule).toContain("padding: 0");
    expect(rule).toContain("object-fit: contain");
    expect(rule).toContain("object-position: center");
    expect(styles).toMatch(
      /\.comparison-image-viewer__layout\[data-uniform-aspect-ratio="true"\]\s+\.comparison-image-viewer__media img\s*\{[^}]*object-fit:\s*fill/s,
    );
    expect(styles).not.toMatch(
      /\.comparison-image-viewer__tile:hover[^}]+transform:\s*scale/,
    );
  });

  it("keeps checks beside controls while image-overlay prompts scroll", () => {
    const styles = loadStylesheet("frontend/src/styles.css");
    const sectionRule = styles.match(
      /\.comparison-image-viewer > section\s*\{([^}]+)\}/,
    )?.[1];
    const controlsRule = styles.match(
      /\.comparison-image-viewer__controls\s*\{([^}]+)\}/,
    )?.[1];
    const contentRule = [
      ...styles.matchAll(
        /\.comparison-image-viewer__content\s*\{([^}]+)\}/g,
      ),
    ].map((match) => match[1]).find(
      (rule) => rule?.includes("overflow-y: auto"),
    );
    const infoRule = styles.match(
      /\.comparison-image-viewer__info\s*\{([^}]+)\}/,
    )?.[1];
    const titleRule = styles.match(
      /\.comparison-image-viewer__controls h2\s*\{([^}]+)\}/,
    )?.[1];

    expect(sectionRule).toContain("grid-template-rows: minmax(0, 1fr)");
    expect(styles).not.toContain(".comparison-image-viewer__toolbar");
    expect(controlsRule).toContain("display: grid");
    expect(controlsRule).toContain("grid-column: 1");
    expect(controlsRule).toContain("grid-row: 2");
    expect(controlsRule).toContain("border-top: 1px solid var(--line)");
    expect(controlsRule).toContain('"title actions"');
    expect(controlsRule).toContain('"mode mode"');
    expect(titleRule).toContain("font-size: var(--step-3)");
    expect(contentRule).toContain("overflow-y: auto");
    expect(contentRule).toContain("overscroll-behavior: contain");
    expect(contentRule).toContain("font-size: var(--step-1)");
    expect(contentRule).toContain("grid-row: 1");
    expect(infoRule).toContain("overflow: hidden");
    expect(infoRule).toContain(
      "grid-template-rows: minmax(0, 1fr) auto",
    );
    expect(styles).toMatch(
      /\.comparison-image-viewer__prompt-overlay\s*\{[^}]*overflow:\s*auto;[^}]*overscroll-behavior:\s*contain/s,
    );
    expect(styles).toMatch(
      /\.comparison-image-viewer__prompt-toggle\s*\{[^}]*align-self:\s*start;[^}]*justify-self:\s*end/s,
    );
    expect(styles).not.toMatch(
      /@container comparison-viewer-info[^}]+\{[^}]*\.comparison-image-viewer__mode-switch[^}]*display:\s*none/s,
    );
    expect(styles).toMatch(
      /\.comparison-image-viewer__layout\[data-info-position="bottom"\][\s\S]*?\.comparison-image-viewer__controls\s*\{[^}]*grid-column:\s*1;[^}]*grid-row:\s*2/s,
    );
    expect(styles).toMatch(
      /@media\s*\(min-width:\s*761px\)[\s\S]*?\.comparison-image-viewer__layout\[data-info-position="bottom"\][\s\S]*?\.comparison-image-viewer__controls\s*\{[^}]*grid-column:\s*2;[^}]*grid-row:\s*1/s,
    );
    expect(styles).toMatch(
      /@media\s*\(min-width:\s*761px\)[\s\S]*?\.comparison-image-viewer__layout\[data-info-position="bottom"\][\s\S]*?\.comparison-image-viewer__content\s*\{[^}]*grid-column:\s*1;[^}]*grid-row:\s*1/s,
    );
  });

  it("centers seamless image tiles without gutters", () => {
    const styles = loadStylesheet("frontend/src/styles.css");
    const stageRule = styles.match(
      /\.comparison-image-viewer__stage\s*\{([^}]+)\}/,
    )?.[1];
    const layoutRule = styles.match(
      /\.comparison-image-viewer__layout\s*\{([^}]+)\}/,
    )?.[1];
    const tileRule = styles.match(
      /\.comparison-image-viewer__tile\s*\{([^}]+)\}/,
    )?.[1];
    const mediaRule = styles.match(
      /\.comparison-image-viewer__media\s*\{([^}]+)\}/,
    )?.[1];
    const infoRule = styles.match(
      /\.comparison-image-viewer__info\s*\{([^}]+)\}/,
    )?.[1];

    expect(layoutRule).toContain("gap: 0");
    expect(layoutRule).toContain("margin: 0");
    expect(layoutRule).toContain("padding: 0");
    expect(stageRule).toContain("gap: 0");
    expect(stageRule).toContain("margin: 0");
    expect(stageRule).toContain("padding: 0");
    expect(stageRule).toContain("justify-self: center");
    expect(stageRule).toContain("align-self: center");
    expect(tileRule).toContain("margin: 0");
    expect(tileRule).toContain("padding: 0");
    expect(tileRule).toContain("border-radius: 0");
    expect(mediaRule).toContain("margin: 0");
    expect(mediaRule).toContain("padding: 0");
    expect(infoRule).toContain("position: absolute");
    expect(infoRule).toContain("top: 0");
    expect(infoRule).toContain("right: 0");
    expect(infoRule).toContain("bottom: 0");
    expect(infoRule).toContain("left: auto");
    expect(infoRule).toContain(
      "width: var(--viewer-info-size, var(--side-panel-width))",
    );
    expect(infoRule).toContain("margin: 0");
    expect(styles).toMatch(
      /\.comparison-image-viewer__layout\[data-info-position="bottom"\][\s\S]*?\.comparison-image-viewer__info\s*\{[^}]*top:\s*auto;[^}]*right:\s*0;[^}]*bottom:\s*0;[^}]*left:\s*0;[^}]*width:\s*auto;[^}]*height:\s*var\(--viewer-info-size,\s*180px\)/s,
    );
    expect(styles).not.toMatch(
      /\.comparison-image-viewer__stage\s*\{[^}]*(?:justify-self|align-self):\s*end/s,
    );
    expect(styles).toMatch(
      /\.comparison-image-viewer__layout\[data-stage-fill-axis="width"\][\s\S]*?\.comparison-image-viewer__stage\s*\{[^}]*width:\s*100%/s,
    );
    expect(styles).toMatch(
      /\.comparison-image-viewer__layout\[data-stage-fill-axis="height"\][\s\S]*?\.comparison-image-viewer__stage\s*\{[^}]*height:\s*100%/s,
    );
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

    expect(wide.infoPosition).toBe("bottom");
    expect(tall.infoPosition).toBe("bottom");
    expect(wide.columns * wide.rows).toBe(images.length);
    expect(tall.columns * tall.rows).toBe(images.length);
    expect(wide.uniformAspectRatio).toBe(false);
    expect(tall.uniformAspectRatio).toBe(false);
    expect(new Set(occupied(wide))).toHaveLength(occupied(wide).length);
    expect(new Set(occupied(tall))).toHaveLength(occupied(tall).length);
    expect(wide.stageWidth).toBeLessThanOrEqual(1920);
    expect(wide.stageHeight).toBeLessThanOrEqual(1080);
    expect(tall.stageWidth).toBeLessThanOrEqual(390);
    expect(tall.stageHeight).toBeLessThanOrEqual(844);
  });

  it("chooses a compact panel position that maximizes one complete image", () => {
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
    expect(landscape.infoSize).toBeCloseTo(118.8);
    expect(landscape.stageWidth).toBe(1920);
    expect(landscape.stageWidth / landscape.stageHeight).toBeCloseTo(2);
    expect(portrait.infoPosition).toBe("right");
    expect(portrait.infoSize).toBe(360);
    expect(portrait.stageWidth).toBeLessThan(1920);
    expect(portrait.stageWidth / portrait.stageHeight).toBeCloseTo(0.5);
    expect(new Set(occupied(landscape))).toHaveLength(1);
    expect(new Set(occupied(portrait))).toHaveLength(1);
  });

  it("evaluates both panel edges even on a portrait viewport", () => {
    const portraitImage = calculateComparisonViewerLayout(
      [{ id: "portrait", width: 1024, height: 4096 }],
      800,
      1000,
    );
    const landscapeImage = calculateComparisonViewerLayout(
      [{ id: "landscape", width: 4096, height: 1024 }],
      800,
      1000,
    );

    expect(portraitImage.infoPosition).toBe("right");
    expect(landscapeImage.infoPosition).toBe("bottom");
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
    expect(layout.infoSize).toBe(360);
    expect(layout.stageWidth / layout.stageHeight).toBeCloseTo(1);
    expect(layout.stageWidth + layout.infoSize).toBeLessThanOrEqual(1920);
    expect(layout.stageHeight).toBe(1080);
  });

  it("uses a complete strip for three landscape results", () => {
    const layout = calculateComparisonViewerLayout(
      Array.from({ length: 3 }, (_, index) => ({
        id: `landscape-${index}`,
        width: 2048,
        height: 1024,
      })),
      1920,
      1080,
    );

    expect(layout.columns * layout.rows).toBe(3);
    expect([
      [1, 3],
      [3, 1],
    ]).toContainEqual([layout.columns, layout.rows]);
    expect(layout.stageFillAxis).not.toBe("none");
  });

  it("keeps a compact right panel directly beside a portrait image", () => {
    const layout = calculateComparisonViewerLayout(
      [{ id: "portrait", width: 1024, height: 2048 }],
      1200,
      900,
    );

    expect(layout.infoPosition).toBe("right");
    expect(layout.infoSize).toBe(300);
    expect(layout.stageWidth / layout.stageHeight).toBeCloseTo(0.5);
    expect(layout.stageWidth + layout.infoSize).toBeLessThanOrEqual(1200);
  });

  it("uses predictable panel positions across common screen ratios", () => {
    const images = [
      { id: "a", width: 1024, height: 1024 },
      { id: "b", width: 1024, height: 1024 },
    ];

    expect(calculateComparisonViewerLayout(images, 1920, 1016).infoPosition)
      .toBe("bottom");
    expect(calculateComparisonViewerLayout(images, 2560, 1016).infoPosition)
      .toBe("right");
    expect(calculateComparisonViewerLayout(images, 1024, 704).infoPosition)
      .toBe("bottom");
    expect(calculateComparisonViewerLayout(images, 768, 960).infoPosition)
      .toBe("right");
    expect(calculateComparisonViewerLayout(images, 390, 760).infoPosition)
      .toBe("bottom");
    expect(calculateComparisonViewerLayout(images, 844, 326).infoPosition)
      .toBe("right");
  });

  it("preserves a seamless source-ratio grid for one to eight results", () => {
    for (let count = 1; count <= 8; count += 1) {
      const layout = calculateComparisonViewerLayout(
        Array.from({ length: count }, (_, index) => ({
          id: `result-${index}`,
          width: 1024,
          height: 1024,
        })),
        1920,
        1080,
      );
      const cellWidth = layout.stageWidth / layout.columns;
      const cellHeight = layout.stageHeight / layout.rows;

      expect(cellWidth / cellHeight).toBeCloseTo(1);
      expect(layout.columns * layout.rows).toBe(count);
      expect(layout.uniformAspectRatio).toBe(true);
      expect(layout.stageFillAxis).not.toBe("none");
      if (
        layout.stageFillAxis === "width"
        || layout.stageFillAxis === "both"
      ) {
        expect(layout.stageWidth).toBeCloseTo(
          layout.infoPosition === "right"
            ? 1920 - layout.infoSize
            : 1920,
        );
      }
      if (
        layout.stageFillAxis === "height"
        || layout.stageFillAxis === "both"
      ) {
        expect(layout.stageHeight).toBeCloseTo(
          layout.infoPosition === "bottom"
            ? 1080 - layout.infoSize
            : 1080,
        );
      }
      if (count > 1) {
        expect(
          layout.images.some((image, index) =>
            layout.images.slice(index + 1).some((candidate) =>
              (
                image.row === candidate.row
                && Math.abs(image.column - candidate.column) === 1
              )
              || (
                image.column === candidate.column
                && Math.abs(image.row - candidate.row) === 1
              )
            )
          ),
        ).toBe(true);
      }
      expect(
        layout.infoPosition === "right"
          ? layout.stageWidth + layout.infoSize
          : layout.stageHeight + layout.infoSize,
      ).toBeLessThanOrEqual(
        layout.infoPosition === "right" ? 1920 : 1080,
      );
    }
  });

  it("fills a 16:9 screen with two seamless square results and a compact footer", () => {
    const layout = calculateComparisonViewerLayout(
      [
        { id: "a", width: 1024, height: 1024 },
        { id: "b", width: 1024, height: 1024 },
      ],
      1920,
      1080,
    );

    expect(layout.infoPosition).toBe("bottom");
    expect(layout.columns).toBe(2);
    expect(layout.rows).toBe(1);
    expect(layout.stageWidth).toBe(1920);
    expect(layout.stageHeight).toBe(960);
    expect(layout.infoSize).toBeCloseTo(118.8);
    expect(layout.stageFillAxis).toBe("width");
    expect(layout.uniformAspectRatio).toBe(true);
  });

  it("keeps both stage and details viable in a very short viewport", () => {
    const layout = calculateComparisonViewerLayout(
      [
        { id: "a", width: 1024, height: 1024 },
        { id: "b", width: 1024, height: 1024 },
      ],
      320,
      160,
    );

    expect(layout.stageWidth).toBeGreaterThan(0);
    expect(layout.stageHeight).toBeGreaterThan(0);
    expect(layout.stageWidth).toBeLessThanOrEqual(320);
    expect(layout.stageHeight).toBeLessThan(160);
  });

  it("fits the eight-configuration maximum on landscape and portrait screens", () => {
    const images = Array.from({ length: 8 }, (_, index) => ({
      id: `configuration-${index}`,
      width: index % 3 === 0 ? 2048 : 1024,
      height: index % 3 === 1 ? 2048 : 1024,
    }));

    for (const [width, height] of [[1920, 1080], [1080, 1920]]) {
      const layout = calculateComparisonViewerLayout(images, width, height);
      const cells = occupied(layout);

      expect(layout.images).toHaveLength(8);
      expect(new Set(cells)).toHaveLength(cells.length);
      expect(layout.stageWidth).toBeLessThanOrEqual(width);
      expect(layout.stageHeight).toBeLessThanOrEqual(height);
    }
  });
});
