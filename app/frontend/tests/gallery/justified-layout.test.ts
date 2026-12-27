import { describe, expect, it } from "vitest";

import { computeJustifiedLayout } from "../../src/features/gallery/justifiedLayout";

describe("computeJustifiedLayout", () => {
  it("packs landscape and portrait tiles into flush equal-height rows", () => {
    const items = [
      { id: "a", width: 1600, height: 900 },
      { id: "b", width: 900, height: 1600 },
      { id: "c", width: 1200, height: 800 },
      { id: "d", width: 1000, height: 1000 },
      { id: "e", width: 1600, height: 900 },
    ];
    const layout = computeJustifiedLayout(items, 900, 220, 6);
    expect(layout.rows.length).toBeGreaterThanOrEqual(2);
    // Every non-final row fills the container width exactly.
    for (let i = 0; i < layout.rows.length - 1; i++) {
      const row = layout.rows[i];
      const totalWidth =
        row.items.reduce((sum, tile) => sum + tile.width, 0) +
        6 * (row.items.length - 1);
      expect(Math.abs(totalWidth - 900)).toBeLessThanOrEqual(2);
      // Every tile in a row shares the exact row height.
      for (const tile of row.items) {
        expect(tile.height).toBe(row.height);
      }
    }
    // Preserves item count and order.
    const flattened = layout.rows.flatMap((row) =>
      row.items.map((tile) => tile.item.id),
    );
    expect(flattened).toEqual(["a", "b", "c", "d", "e"]);
  });

  it("does not stretch an incomplete final row across the full width", () => {
    const items = [{ id: "solo", width: 800, height: 800 }];
    const layout = computeJustifiedLayout(items, 1000, 220, 6);
    expect(layout.rows).toHaveLength(1);
    expect(layout.rows[0].items[0].width).toBe(220);
    expect(layout.rows[0].items[0].height).toBe(220);
  });

  it("clamps extreme aspect ratios safely", () => {
    const items = [
      { id: "ultra-wide", width: 10000, height: 100 },
      { id: "ultra-tall", width: 100, height: 10000 },
    ];
    const layout = computeJustifiedLayout(items, 1000, 200, 6);
    const tiles = layout.rows.flatMap((row) => row.items);
    for (const tile of tiles) {
      const ratio = tile.width / tile.height;
      expect(ratio).toBeGreaterThanOrEqual(0.4);
      expect(ratio).toBeLessThanOrEqual(3.1);
    }
  });
});
