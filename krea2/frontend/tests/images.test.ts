import { describe, expect, it } from "vitest";

import {
  GRID_THUMBNAIL_SIDES,
  hasFullResolution,
  placeholderSource,
  previewSource,
  scaledSize,
  thumbnailSrcSet,
  thumbnailUrl,
} from "../src/lib/images";
import type { ImageRecord } from "../src/types/api";

function makeImage(overrides: Partial<ImageRecord> = {}): ImageRecord {
  return {
    id: "abc123",
    origin: "job",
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

describe("thumbnailUrl", () => {
  it("requests an explicit max_side", () => {
    expect(thumbnailUrl(makeImage(), 512)).toBe(
      "/v1/images/abc123/thumbnail?max_side=512",
    );
  });

  it("clamps to the server limit and keeps existing query parameters", () => {
    const image = makeImage({
      urls: {
        image: "/v1/images/abc123/file",
        thumbnail: "/v1/images/abc123/thumbnail?v=2",
        generation_data: "/v1/images/abc123/generation-data",
      },
    });
    expect(thumbnailUrl(image, 4096)).toBe(
      "/v1/images/abc123/thumbnail?v=2&max_side=1024",
    );
    expect(thumbnailUrl(image, 0)).toBe(
      "/v1/images/abc123/thumbnail?v=2&max_side=1",
    );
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
      "/v1/images/abc123/thumbnail?max_side=256 256w, " +
        "/v1/images/abc123/thumbnail?max_side=512 512w",
    );
  });

  it("keeps the grid within 512px", () => {
    expect(Math.max(...GRID_THUMBNAIL_SIDES)).toBe(512);
  });

  it("drops duplicate widths for tiny images", () => {
    const tiny = makeImage({ width: 128, height: 128 });
    expect(thumbnailSrcSet(tiny)).toBe(
      "/v1/images/abc123/thumbnail?max_side=256 128w",
    );
  });
});

describe("preview sources", () => {
  it("uses a cached 512px frame as the instant placeholder", () => {
    expect(placeholderSource(makeImage()).src).toBe(
      "/v1/images/abc123/thumbnail?max_side=512",
    );
  });

  it("loads a 1024px WebP preview instead of the original", () => {
    const preview = previewSource(makeImage());
    expect(preview.src).toBe("/v1/images/abc123/thumbnail?max_side=1024");
    expect(preview).toMatchObject({ width: 1024, height: 683 });
  });

  it("only offers the original when it adds detail", () => {
    expect(hasFullResolution(makeImage())).toBe(true);
    expect(hasFullResolution(makeImage({ width: 512, height: 512 }))).toBe(
      false,
    );
  });
});
