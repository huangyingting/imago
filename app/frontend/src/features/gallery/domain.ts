import type { MessageKey } from "../../i18n";
import { readStored } from "../../lib/storage";
import { STORAGE_KEYS } from "../../lib/storageKeys";
import type { ImageOrigin, ImageRecord } from "../../types/api";
import { GALLERY_ORIGINS } from "../../lib/imageOrigins";

export type GalleryDensity = "compact" | "cozy" | "roomy";
export type GalleryOrigin = "all" | ImageOrigin;
export type GalleryAspect = "natural" | "square";
export type GallerySort = "newest" | "oldest" | "largest" | "resolution";

export const DENSITIES: Array<{
  id: GalleryDensity;
  label: MessageKey;
  sizes: string;
}> = [
  {
    id: "compact",
    label: "Dense",
    sizes: "(max-width: 430px) 40vw, (max-width: 980px) 25vw, 150px",
  },
  {
    id: "cozy",
    label: "Standard",
    sizes: "(max-width: 430px) 45vw, (max-width: 980px) 33vw, 240px",
  },
  {
    id: "roomy",
    label: "Large",
    sizes: "(max-width: 430px) 90vw, (max-width: 980px) 50vw, 340px",
  },
];

export const DENSITY_KEY = STORAGE_KEYS.galleryDensity;
export const ASPECT_KEY = STORAGE_KEYS.galleryAspect;
export const SORT_KEY = STORAGE_KEYS.gallerySort;
export const SEARCH_DEBOUNCE_MS = 250;

export const ASPECT_OPTIONS: Array<{ id: GalleryAspect; label: MessageKey }> = [
  { id: "natural", label: "Natural" },
  { id: "square", label: "Square" },
];

export const SORT_OPTIONS: Array<{ id: GallerySort; label: MessageKey }> = [
  { id: "newest", label: "Newest" },
  { id: "oldest", label: "Oldest" },
  { id: "largest", label: "Largest file" },
  { id: "resolution", label: "Highest resolution" },
];

export const ORIGINS: Array<{ id: GalleryOrigin; label: MessageKey }> = [
  { id: "all", label: "All origins" },
  ...GALLERY_ORIGINS.map(({ id, label }) => ({ id, label })),
];

export function initialDensity(): GalleryDensity {
  if (typeof window === "undefined") {
    return "cozy";
  }
  const stored = readStored(DENSITY_KEY);
  return stored === "compact" || stored === "cozy" || stored === "roomy"
    ? stored
    : "cozy";
}

export function initialAspect(): GalleryAspect {
  if (typeof window === "undefined") {
    return "natural";
  }
  const stored = readStored(ASPECT_KEY);
  return stored === "square" || stored === "natural" ? stored : "natural";
}

export function initialSort(): GallerySort {
  if (typeof window === "undefined") {
    return "newest";
  }
  const stored = readStored(SORT_KEY);
  return stored === "newest" ||
    stored === "oldest" ||
    stored === "largest" ||
    stored === "resolution"
    ? stored
    : "newest";
}

export function sortGalleryImages(
  items: ImageRecord[],
  sort: GallerySort,
): ImageRecord[] {
  if (sort === "newest" || items.length <= 1) {
    return items;
  }
  const copy = [...items];
  if (sort === "oldest") {
    copy.sort(
      (a, b) =>
        a.modified_at.localeCompare(b.modified_at) || a.id.localeCompare(b.id),
    );
  } else if (sort === "largest") {
    copy.sort(
      (a, b) =>
        b.size - a.size || b.modified_at.localeCompare(a.modified_at),
    );
  } else if (sort === "resolution") {
    copy.sort(
      (a, b) =>
        b.width * b.height - a.width * a.height ||
        b.modified_at.localeCompare(a.modified_at),
    );
  }
  return copy;
}
