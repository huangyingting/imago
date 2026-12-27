import { describe, expect, it } from "vitest";

import { mergeImages, refreshHead } from "../../src/lib/gallery";
import type { ImageRecord } from "../../src/types/api";

function makeImage(id: string, modifiedAt: string): ImageRecord {
  return {
    id,
    revision: `rev-${id}`,
    origin: "create",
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

  it("preserves object identity for an unchanged revision", () => {
    const original = makeImage("a", "2026-01-01T00:00:00Z");
    const repeated = { ...original };

    expect(mergeImages([original], [repeated])[0]).toBe(original);
  });
});

describe("refreshHead", () => {
  it("keeps the pages already scrolled through", () => {
    const head = [
      makeImage("e", "2026-01-05T00:00:00Z"),
      makeImage("d", "2026-01-04T00:00:00Z"),
      makeImage("c", "2026-01-03T00:00:00Z"),
    ];

    const refreshed = refreshHead(loaded, head, true);

    expect(refreshed.images.map((image) => image.id)).toEqual([
      "e", "d", "c", "b", "a",
    ]);
    expect(refreshed.preserveCursor).toBe(true);
  });

  it("replaces the list outright when the fresh page is the whole gallery", () => {
    const head = [makeImage("e", "2026-01-05T00:00:00Z")];

    expect(refreshHead(loaded, head, false)).toEqual({
      images: head,
      preserveCursor: false,
    });
  });

  it("drops stale copies of images the fresh page still reports", () => {
    const renamed = {
      ...makeImage("c", "2026-01-06T00:00:00Z"),
      revision: "rev-c-new",
    };
    const head = [renamed, makeImage("d", "2026-01-04T00:00:00Z")];

    const result = refreshHead(loaded, head, true).images;

    expect(result.filter((image) => image.id === "c")).toHaveLength(1);
    expect(result[0].modified_at).toBe("2026-01-06T00:00:00Z");
  });

  it("reuses unchanged head records so memoized cards stay idle", () => {
    const repeated = loaded.map((image) => ({ ...image }));

    const result = refreshHead(loaded, repeated, false).images;

    result.forEach((image, index) => {
      expect(image).toBe(loaded[index]);
    });
  });

  it("never re-adds images older pages no longer reach", () => {
    // Anything newer than the oldest fresh entry but missing from it was
    // deleted, so keeping it would resurrect a dead tile.
    const head = [
      makeImage("e", "2026-01-05T00:00:00Z"),
      makeImage("c", "2026-01-03T00:00:00Z"),
    ];

    expect(
      refreshHead(loaded, head, true).images.map((image) => image.id),
    ).toEqual(["e", "c", "b", "a"]);
  });

  it("resets pagination when a full page of additions removes the overlap", () => {
    const head = [
      makeImage("h", "2026-01-08T00:00:00Z"),
      makeImage("g", "2026-01-07T00:00:00Z"),
      makeImage("f", "2026-01-06T00:00:00Z"),
    ];

    expect(refreshHead(loaded, head, true)).toEqual({
      images: head,
      preserveCursor: false,
    });
  });

  it("keeps the open image while rebuilding a discontinuous page chain", () => {
    const head = [
      makeImage("h", "2026-01-08T00:00:00Z"),
      makeImage("g", "2026-01-07T00:00:00Z"),
    ];

    const refreshed = refreshHead(loaded, head, true, "b");

    expect(refreshed.images.map((image) => image.id)).toEqual(["h", "g", "b"]);
    expect(refreshed.preserveCursor).toBe(false);
  });

  it("does not mistake a directly resolved image for page overlap", () => {
    const pinned = makeImage("h", "2026-01-08T00:00:00Z");
    const head = [pinned, makeImage("g", "2026-01-07T00:00:00Z")];
    const current = [pinned, ...loaded];
    const knownHead = new Map(
      loaded.map((image) => [image.id, image.revision]),
    );

    const refreshed = refreshHead(current, head, true, "h", knownHead);

    expect(refreshed.images.map((image) => image.id)).toEqual(["h", "g"]);
    expect(refreshed.preserveCursor).toBe(false);
  });

  it("keeps the fresh revision when the pinned path was replaced", () => {
    const stale = makeImage("h", "2026-01-01T00:00:00Z");
    const replacement = {
      ...makeImage("h", "2026-01-08T00:00:00Z"),
      revision: "rev-h-new",
    };
    const knownHead = new Map([["h", stale.revision]]);

    const refreshed = refreshHead(
      [stale],
      [replacement],
      true,
      "h",
      knownHead,
    );

    expect(refreshed.images).toEqual([replacement]);
    expect(refreshed.preserveCursor).toBe(false);
  });

  it("updates favorite state even when the image revision is unchanged", () => {
    const existing = { ...makeImage("h", "2026-01-01T00:00:00Z"), favorite: false };
    const updated = { ...existing, favorite: true };

    const refreshed = refreshHead([existing], [updated], false);

    expect(refreshed.images).toEqual([updated]);
    expect(refreshed.images[0].favorite).toBe(true);
  });
});
