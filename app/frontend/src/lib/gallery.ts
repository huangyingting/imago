/** The gallery's image list: ordering, merging pages, refreshing the first
 * page, and what to show after a delete. */
import type { ImageRecord } from "../types/api";

function compareImages(left: ImageRecord, right: ImageRecord): number {
  const descending = (first: string, second: string) =>
    first === second ? 0 : first > second ? -1 : 1;
  const modified = descending(left.modified_at, right.modified_at);
  if (modified !== 0) {
    return modified;
  }
  const origin = descending(left.origin, right.origin);
  return origin || descending(left.path, right.path);
}

export function mergeImages(current: ImageRecord[], next: ImageRecord[]) {
  const images = new Map(current.map((image) => [image.id, image]));
  next.forEach((image) => {
    const existing = images.get(image.id);
    images.set(
      image.id,
      existing?.revision === image.revision ? existing : image,
    );
  });
  return [...images.values()].sort(compareImages);
}

export function adjacentImageAfterDelete(
  images: ImageRecord[],
  deletedId: string,
): ImageRecord | null {
  const index = images.findIndex((image) => image.id === deletedId);
  if (index < 0) {
    return null;
  }
  return images[index + 1] ?? images[index - 1] ?? null;
}

export function cursorAfterDelete(
  images: ImageRecord[],
  deletedId: string,
  cursor: string | null,
): string | null {
  if (cursor !== deletedId) {
    return cursor;
  }
  const index = images.findIndex((image) => image.id === deletedId);
  return index > 0 ? images[index - 1].id : null;
}

export interface HeadRefresh {
  images: ImageRecord[];
  preserveCursor: boolean;
}

/**
 * Splices a freshly fetched first page onto the front of the list. A new
 * render only invalidates the newest page, so the pages the reader already
 * scrolled through are kept when the pages overlap. No overlap means at
 * least one full page arrived, so retaining the old cursor would skip the
 * intervening images.
 */
export function refreshHead(
  current: ImageRecord[],
  head: ImageRecord[],
  hasMore: boolean,
  pinnedId: string | null = null,
  continuity: ReadonlyMap<string, string> | null = null,
): HeadRefresh {
  const currentById = new Map(current.map((image) => [image.id, image]));
  const stableHead = head.map((image) => {
    const existing = currentById.get(image.id);
    return existing?.revision === image.revision &&
      existing.favorite === image.favorite
      ? existing
      : image;
  });
  if (!hasMore) {
    return { images: stableHead, preserveCursor: false };
  }
  const fresh = new Set(stableHead.map((image) => image.id));
  const knownHead =
    continuity ??
    new Map(current.map((image) => [image.id, image.revision]));
  const overlaps = stableHead.some(
    (image) => knownHead.get(image.id) === image.revision,
  );
  if (!overlaps) {
    const pinned = fresh.has(pinnedId ?? "")
      ? null
      : current.find((image) => image.id === pinnedId);
    return {
      images: pinned ? mergeImages(stableHead, [pinned]) : stableHead,
      preserveCursor: false,
    };
  }
  const oldest = head[head.length - 1];
  const tail = current.filter(
    (image) =>
      !fresh.has(image.id) &&
      (!oldest || image.modified_at <= oldest.modified_at),
  );
  return {
    images: [...stableHead, ...tail],
    preserveCursor: tail.length > 0,
  };
}
