import { afterEach, describe, expect, it, vi } from "vitest";

import {
  GRID_THUMBNAIL_SIDES,
  PREVIEW_SIDE,
  hasFullResolution,
  placeholderSource,
  previewSource,
  scaledSize,
  thumbnailSrcSet,
  thumbnailUrl,
} from "../../src/lib/images";
import type { ImageRecord } from "../../src/types/api";
import { api } from "../../src/lib/api";
import { COMPOSER_LIMITS, GENERATION_DEFAULTS, composerOptions } from "../backendFixtures";

afterEach(() => {
  vi.restoreAllMocks();
});

function makeImage(overrides: Partial<ImageRecord> = {}): ImageRecord {
  return {
    id: "abc123",
    revision: "rev-1",
    origin: "create",
    path: "/data/out/sample.png",
    width: 1536,
    height: 1024,
    format: "png",
    size: 2_400_000,
    modified_at: "2026-01-01T00:00:00Z",
    urls: {
      image: "/v1/images/abc123/file",
      thumbnail: "/v1/images/abc123/thumbnail",
      generation_data: "/v1/images/abc123/generation-data",
    },
    ...overrides,
  };
}

const REV = "rev-1";

describe("thumbnailUrl", () => {
  it("requests an explicit max_side", () => {
    expect(thumbnailUrl(makeImage(), 512)).toBe(
      `/v1/images/abc123/thumbnail?max_side=512&rev=${REV}`,
    );
  });

  it("clamps to the server limit and keeps existing query parameters", () => {
    // The service publishes its thumbnail limit with the defaults.
    vi.spyOn(api, "cachedDefaults").mockReturnValue({
      ...GENERATION_DEFAULTS,
      options: composerOptions(),
    });
    const image = makeImage({
      urls: {
        image: "/v1/images/abc123/file",
        thumbnail: "/v1/images/abc123/thumbnail?v=2",
        generation_data: "/v1/images/abc123/generation-data",
      },
    });
    expect(thumbnailUrl(image, 4096)).toBe(
      `/v1/images/abc123/thumbnail?v=2&max_side=${COMPOSER_LIMITS.max_thumbnail_side}&rev=${REV}`,
    );
    expect(thumbnailUrl(image, 0)).toBe(
      `/v1/images/abc123/thumbnail?v=2&max_side=1&rev=${REV}`,
    );
  });

  it("changes the revision when the file behind the record changes", () => {
    const before = thumbnailUrl(makeImage(), 512);
    const resaved = thumbnailUrl(
      makeImage({ revision: "rev-2" }),
      512,
    );

    // Tiles are served as immutable, so a new file has to mean a new URL.
    expect(resaved).not.toBe(before);
  });
});

describe("scaledSize", () => {
  it("fits inside the box while preserving the aspect ratio", () => {
    expect(scaledSize(makeImage(), 512)).toEqual({ width: 512, height: 341 });
    expect(scaledSize(makeImage({ width: 1024, height: 1536 }), 512)).toEqual({
      width: 341,
      height: 512,
    });
  });

  it("never upscales smaller originals", () => {
    const small = makeImage({ width: 320, height: 200 });
    expect(scaledSize(small, 1024)).toEqual({ width: 320, height: 200 });
  });
});

describe("thumbnailSrcSet", () => {
  it("describes each candidate with its real decoded width", () => {
    expect(thumbnailSrcSet(makeImage())).toBe(
      `/v1/images/abc123/thumbnail?max_side=256&rev=${REV} 256w, ` +
        `/v1/images/abc123/thumbnail?max_side=512&rev=${REV} 512w`,
    );
  });

  it("keeps the grid within 512px", () => {
    expect(Math.max(...GRID_THUMBNAIL_SIDES)).toBe(512);
  });

  it("drops duplicate widths for tiny images", () => {
    const tiny = makeImage({ width: 128, height: 128 });
    expect(thumbnailSrcSet(tiny)).toBe(
      `/v1/images/abc123/thumbnail?max_side=256&rev=${REV} 128w`,
    );
  });
});

describe("preview sources", () => {
  it("uses a cached 512px frame as the instant placeholder", () => {
    expect(placeholderSource(makeImage()).src).toBe(
      `/v1/images/abc123/thumbnail?max_side=512&rev=${REV}`,
    );
  });

  it("loads a 1024px WebP preview instead of the original", () => {
    const preview = previewSource(makeImage());
    expect(preview.src).toBe(
      `/v1/images/abc123/thumbnail?max_side=1024&rev=${REV}`,
    );
    expect(preview).toMatchObject({ width: 1024, height: 683 });
  });

  it("only offers the original when it adds detail", () => {
    expect(hasFullResolution(makeImage())).toBe(true);
    expect(hasFullResolution(makeImage({ width: 512, height: 512 }))).toBe(
      false,
    );
  });
});


describe("thumbnail sides", () => {
  it("asks only for the sides the service encodes ahead of requests", () => {
    expect([...GRID_THUMBNAIL_SIDES, PREVIEW_SIDE]).toEqual(COMPOSER_LIMITS.thumbnail_sides);
  });
});
