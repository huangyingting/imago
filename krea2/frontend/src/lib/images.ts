import type { ImageRecord } from "../types/api";

/** Widths requested for gallery tiles; the largest never exceeds 512px. */
export const GRID_THUMBNAIL_SIDES = [256, 512] as const;

/** Side length used for the click-to-load detail preview. */
export const PREVIEW_SIDE = 1024;

/** Server-side cap enforced by `GET /v1/images/{id}/thumbnail`. */
export const MAX_THUMBNAIL_SIDE = 1024;

export interface ImageSource {
  src: string;
  width: number;
  height: number;
}

function clampSide(maxSide: number): number {
  const rounded = Math.round(maxSide);
  if (!Number.isFinite(rounded)) {
    return GRID_THUMBNAIL_SIDES[0];
  }
  return Math.min(Math.max(rounded, 1), MAX_THUMBNAIL_SIDE);
}

/**
 * Token that changes whenever the file behind the record changes. Thumbnails
 * are served as immutable, so the URL has to carry the revision itself —
 * otherwise a regenerated image would keep serving the cached tile.
 */
function revision(image: ImageRecord): string {
  const modified = Date.parse(image.modified_at);
  const stamp = Number.isFinite(modified) ? modified : 0;
  return `${stamp.toString(36)}${Math.max(0, Math.round(image.size)).toString(36)}`;
}

export function thumbnailUrl(image: ImageRecord, maxSide: number): string {
  const separator = image.urls.thumbnail.includes("?") ? "&" : "?";
  return (
    `${image.urls.thumbnail}${separator}max_side=${clampSide(maxSide)}` +
    `&rev=${revision(image)}`
  );
}

/**
 * Mirrors Pillow's `Image.thumbnail`: fit inside a square box without
 * upscaling, so `srcset` descriptors match the bytes the server returns.
 */
export function scaledSize(
  image: ImageRecord,
  maxSide: number,
): { width: number; height: number } {
  const width = Math.max(1, Math.round(image.width));
  const height = Math.max(1, Math.round(image.height));
  const side = clampSide(maxSide);
  const scale = Math.min(side / width, side / height);
  if (scale >= 1) {
    return { width, height };
  }
  return {
    width: Math.max(1, Math.round(width * scale)),
    height: Math.max(1, Math.round(height * scale)),
  };
}

export function thumbnailSource(
  image: ImageRecord,
  maxSide: number,
): ImageSource {
  return { src: thumbnailUrl(image, maxSide), ...scaledSize(image, maxSide) };
}

/**
 * Builds a `srcset` whose descriptors are the real decoded widths, skipping
 * duplicates so small images are never requested twice.
 */
export function thumbnailSrcSet(
  image: ImageRecord,
  sides: readonly number[] = GRID_THUMBNAIL_SIDES,
): string {
  const seen = new Set<number>();
  const entries: string[] = [];
  for (const side of [...sides].sort((left, right) => left - right)) {
    const { width } = scaledSize(image, side);
    if (seen.has(width)) {
      continue;
    }
    seen.add(width);
    entries.push(`${thumbnailUrl(image, side)} ${width}w`);
  }
  return entries.join(", ");
}

/** Low-resolution frame reused as the instant placeholder in the viewer. */
export function placeholderSource(image: ImageRecord): ImageSource {
  return thumbnailSource(image, GRID_THUMBNAIL_SIDES.at(-1) ?? 512);
}

/** Bandwidth-friendly WebP preview loaded when an image is opened. */
export function previewSource(image: ImageRecord): ImageSource {
  return thumbnailSource(image, PREVIEW_SIDE);
}

/** True when the original file adds detail beyond the 1024px preview. */
export function hasFullResolution(image: ImageRecord): boolean {
  return Math.max(image.width, image.height) > PREVIEW_SIDE;
}

/**
 * Matches a catalog entry against an absolute path reported by a finished
 * job. Records carry a path relative to their root, so the job's path is
 * matched on that tail rather than compared outright.
 */
export function matchesOutputPath(
  image: ImageRecord,
  outputPath: string,
): boolean {
  const target = outputPath.replaceAll("\\", "/").trim();
  const relative = image.path.replaceAll("\\", "/").trim();
  if (!target || !relative) {
    return false;
  }
  return target === relative || target.endsWith(`/${relative}`);
}
