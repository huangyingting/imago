import { describe, expect, it } from "vitest";

import { mergeImages, refreshHead } from "../src/views/GalleryView";
import type { ImageRecord } from "../src/types/api";

function makeImage(id: string, modifiedAt: string): ImageRecord {
  return {
    id,
    origin: "job",
    path: `/data/out/${id}.png`,
    width: 1024,
    height: 1024,
    format: "png",
    size: 1_000_000,
    modified_at: modifiedAt,
    urls: {
      image: `/v1/images/${id}/file`,
      thumbnail: `/v1/images/${id}/thumbnail`,
      generation_data: `/v1/images/${id}/generation-data`,
    },
  };
}

const loaded = [
  makeImage("d", "2026-01-04T00:00:00Z"),
  makeImage("c", "2026-01-03T00:00:00Z"),
  makeImage("b", "2026-01-02T00:00:00Z"),
  makeImage("a", "2026-01-01T00:00:00Z"),
];

describe("mergeImages", () => {
  it("keeps a directly resolved old image in chronological order", () => {
    const head = [
      makeImage("e", "2026-01-05T00:00:00Z"),
      makeImage("d", "2026-01-04T00:00:00Z"),
    ];
    const resolved = makeImage("a", "2026-01-01T00:00:00Z");
    const nextPage = [
      makeImage("c", "2026-01-03T00:00:00Z"),
      makeImage("b", "2026-01-02T00:00:00Z"),
    ];

    expect(
      mergeImages(mergeImages(head, [resolved]), nextPage).map(
        (image) => image.id,
      ),
    ).toEqual(["e", "d", "c", "b", "a"]);
  });
});

describe("refreshHead", () => {
  it("keeps the pages already scrolled through", () => {
    const head = [
      makeImage("e", "2026-01-05T00:00:00Z"),
      makeImage("d", "2026-01-04T00:00:00Z"),
      makeImage("c", "2026-01-03T00:00:00Z"),
    ];

    expect(refreshHead(loaded, head, true).map((image) => image.id)).toEqual([
      "e",
      "d",
      "c",
      "b",
      "a",
    ]);
  });

  it("replaces the list outright when the fresh page is the whole gallery", () => {
    const head = [makeImage("e", "2026-01-05T00:00:00Z")];

    expect(refreshHead(loaded, head, false).map((image) => image.id)).toEqual([
      "e",
    ]);
  });

  it("drops stale copies of images the fresh page still reports", () => {
    const renamed = makeImage("c", "2026-01-06T00:00:00Z");
    const head = [renamed, makeImage("d", "2026-01-04T00:00:00Z")];

    const result = refreshHead(loaded, head, true);

    expect(result.filter((image) => image.id === "c")).toHaveLength(1);
    expect(result[0].modified_at).toBe("2026-01-06T00:00:00Z");
  });

  it("never re-adds images older pages no longer reach", () => {
    // Anything newer than the oldest fresh entry but missing from it was
    // deleted, so keeping it would resurrect a dead tile.
    const head = [
      makeImage("e", "2026-01-05T00:00:00Z"),
      makeImage("c", "2026-01-03T00:00:00Z"),
    ];

    expect(refreshHead(loaded, head, true).map((image) => image.id)).toEqual([
      "e",
      "c",
      "b",
      "a",
    ]);
  });
});
