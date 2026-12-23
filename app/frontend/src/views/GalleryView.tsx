import {
  Check,
  CheckSquare,
  CircleAlert,
  Download,
  Heart,
  Images,
  LoaderCircle,
  RefreshCw,
  Search,
  Trash2,
  Wand2,
  X,
} from "lucide-react";
import {
  Fragment,
  type KeyboardEvent,
  memo,
  useCallback,
  useEffect,
  useId,
  useRef,
  useState,
} from "react";

import { ImageDetailDrawer } from "../components/ImageDetailDrawer";
import { Select } from "../components/Select";
import { Tooltip } from "../components/Tooltip";
import type { NotificationInput } from "../hooks/useNotifications";
import { useGalleryWindow } from "../hooks/useGalleryWindow";
import { type MessageKey, useI18n } from "../i18n";
import { ApiError, api, errorMessage } from "../lib/api";
import type { GenerationRemix } from "../lib/generation";
import {
  fileName,
  formatRelativeTime,
} from "../lib/format";
import {
  GRID_THUMBNAIL_SIDES,
  previewSource,
  thumbnailSrcSet,
  thumbnailUrl,
} from "../lib/images";
import { isEditableTarget } from "../lib/keyboard";
import type { ImageOrigin, ImageRecord } from "../types/api";

export interface GalleryFocus {
  /** Absolute path reported by the job that produced the image. */
  path: string;
  /** Distinguishes repeat requests for the same path. */
  token: number;
}

export interface GalleryUpdate {
  /** Distinguishes each live catalog mutation. */
  token: number;
  /** True while this mutation still needs a catalog refresh. */
  pending: boolean;
  /** False when reconnect recovery requires an authoritative first page. */
  preserveTail: boolean;
  /** Image IDs deleted in this or another browser tab. */
  deletedIds: string[];
}

interface GalleryViewProps {
  /** Live catalog mutations received from the event stream. */
  update: GalleryUpdate;
  /** Clears mutations after their refresh has completed. */
  onUpdateHandled?: (token: number) => void;
  /** Opens a specific image as soon as the catalog reports it. */
  focus?: GalleryFocus | null;
  /** Clears a consumed one-shot focus request in the parent. */
  onFocusHandled?: (token: number) => void;
  /** Sends embedded generation settings back to the Studio composer. */
  onRemix?: (remix: GenerationRemix) => void;
  /** Sends one or more selected gallery image IDs into the Workflows wizard. */
  onSendToWorkflow?: (imageIds: string[]) => void;
  onNotify: (input: NotificationInput) => void;
}

type Density = "compact" | "cozy" | "roomy";
type GalleryOrigin = "all" | ImageOrigin;

const DENSITIES: Array<{ id: Density; label: MessageKey; sizes: string }> = [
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

const DENSITY_KEY = "imago-studio-density";
const SEARCH_DEBOUNCE_MS = 250;
const ORIGINS: Array<{ id: GalleryOrigin; label: MessageKey }> = [
  { id: "all", label: "All" },
  { id: "job", label: "Studio" },
  { id: "idle", label: "Idle" },
  { id: "source", label: "Source" },
];

function initialDensity(): Density {
  if (typeof window === "undefined") {
    return "cozy";
  }
  try {
    const stored = window.localStorage.getItem(DENSITY_KEY);
    if (stored === "compact" || stored === "cozy" || stored === "roomy") {
      return stored;
    }
  } catch {
    /* Persistence is best effort only. */
  }
  return "cozy";
}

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

interface GalleryCardProps {
  image: ImageRecord;
  position: number;
  total: number;
  sizes: string;
  eager: boolean;
  highPriority: boolean;
  selectable: boolean;
  selected: boolean;
  favoritePending: boolean;
  onSelect: (id: string, extend: boolean) => void;
  onToggleFavorite: (image: ImageRecord) => void;
}

const GalleryCard = memo(function GalleryCard({
  image,
  position,
  total,
  sizes,
  eager,
  highPriority,
  selectable,
  selected,
  favoritePending,
  onSelect,
  onToggleFavorite,
}: GalleryCardProps) {
  const { locale, t } = useI18n();
  const favorite = image.favorite === true;
  return (
    <article
      className={`gallery-card ${selected ? "is-selected" : ""}`.trim()}
      data-gallery-id={image.id}
      role="listitem"
      aria-posinset={position}
      aria-setsize={total}
    >
      <button
        type="button"
        className="gallery-card__button"
        onClick={(event) => onSelect(image.id, event.shiftKey)}
        aria-label={
          selectable
            ? t(selected ? "Deselect {path}" : "Select {path}", {
                path: image.path,
              })
            : t("View details for {path}", { path: image.path })
        }
        aria-pressed={selectable ? selected : undefined}
      >
        <span className="gallery-card__image">
          <img
            src={thumbnailUrl(image, GRID_THUMBNAIL_SIDES[1])}
            srcSet={thumbnailSrcSet(image)}
            sizes={sizes}
            alt={image.path}
            loading={eager ? "eager" : "lazy"}
            decoding="async"
            fetchPriority={highPriority ? "high" : "auto"}
            draggable={false}
          />
          {selectable && (
            <span
              className={`gallery-card__check ${
                selected ? "is-on" : ""
              }`.trim()}
              aria-hidden="true"
            >
              {selected && <Check size={14} />}
            </span>
          )}
          <span className={`origin-badge origin-badge--${image.origin}`}>
            {image.origin === "job"
              ? t("Studio")
              : image.origin === "idle"
                ? t("Idle")
                : t("Source")}
          </span>
          <span className="gallery-card__meta">
            <strong>{fileName(image.path)}</strong>
            <span>
              {image.width} × {image.height}
              <time dateTime={image.modified_at}>
                {formatRelativeTime(image.modified_at, locale)}
              </time>
            </span>
          </span>
        </span>
      </button>
      <button
        type="button"
        className={`gallery-card__favorite ${favorite ? "is-on" : ""}`.trim()}
        onClick={() => onToggleFavorite(image)}
        disabled={favoritePending}
        aria-busy={favoritePending}
        aria-pressed={favorite}
        aria-label={t(favorite ? "Unsave {path}" : "Save {path}", {
          path: image.path,
        })}
      >
        <Heart size={15} aria-hidden="true" />
      </button>
    </article>
  );
});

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

function GalleryViewComponent({
  update,
  onUpdateHandled,
  focus = null,
  onFocusHandled,
  onRemix,
  onSendToWorkflow,
  onNotify,
}: GalleryViewProps) {
  const { locale, t } = useI18n();
  const [images, setImages] = useState<ImageRecord[]>([]);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [keyboardDeleteId, setKeyboardDeleteId] = useState<string | null>(
    null,
  );
  const [density, setDensity] = useState<Density>(initialDensity);
  const [windowReplacement, setWindowReplacement] = useState(0);
  const [gridBreakId, setGridBreakId] = useState<string | null>(null);
  const gridBreakIndex = gridBreakId
    ? images.findIndex((image) => image.id === gridBreakId)
    : 0;
  const windowing = useGalleryWindow(
    images,
    density,
    windowReplacement,
    Math.max(0, gridBreakIndex),
  );
  const [query, setQuery] = useState("");
  const searchRef = useRef<HTMLInputElement>(null);
  const [debouncedQuery, setDebouncedQuery] = useState("");
  const [origin, setOrigin] = useState<GalleryOrigin>("all");
  const [total, setTotal] = useState<number | null>(null);
  // How many images one bulk request may name; every listed page reports it,
  // and nothing can be selected before the first one arrives.
  const [maxBulkIds, setMaxBulkIds] = useState(Number.POSITIVE_INFINITY);
  const [favoritesOnly, setFavoritesOnly] = useState(false);
  const [favoriteCount, setFavoriteCount] = useState<number | null>(null);
  const [favoritePendingIds, setFavoritePendingIds] =
    useState<ReadonlySet<string>>(() => new Set());
  const [selectionMode, setSelectionMode] = useState(false);
  const [selectedIds, setSelectedIds] = useState<ReadonlySet<string>>(
    () => new Set(),
  );
  const [bulkBusy, setBulkBusy] = useState<"delete" | "download" | null>(null);
  const [confirmBulkDelete, setConfirmBulkDelete] = useState(false);
  const bulkDeleteQuestionId = useId();
  const bulkDeleteKeepRef = useRef<HTMLButtonElement>(null);
  const bulkDeleteTriggerRef = useRef<HTMLButtonElement>(null);
  const selectionModeButtonRef = useRef<HTMLButtonElement>(null);
  const bulkDeleteOriginRef = useRef<HTMLElement | null>(null);
  const restoreBulkDeleteFocusRef = useRef(false);
  const focusAfterSelectionExitRef = useRef(false);
  const selectionModeRef = useRef(selectionMode);
  selectionModeRef.current = selectionMode;
  const selectedIdsRef = useRef<ReadonlySet<string>>(selectedIds);
  selectedIdsRef.current = selectedIds;
  const anchorRef = useRef<string | null>(null);
  const controllerRef = useRef<AbortController | null>(null);
  // Focus is an action request, not persistent selection state.
  const handledFocusRef = useRef<number | null>(null);
  const handledUpdateRef = useRef(0);
  const initialUpdateRef = useRef(update);
  const imagesRef = useRef<ImageRecord[]>(images);
  imagesRef.current = images;
  const selectedIdRef = useRef<string | null>(selectedId);
  selectedIdRef.current = selectedId;
  const favoritesOnlyRef = useRef(favoritesOnly);
  favoritesOnlyRef.current = favoritesOnly;
  const favoritePendingRef = useRef<ReadonlySet<string>>(favoritePendingIds);
  favoritePendingRef.current = favoritePendingIds;
  const nextCursorRef = useRef<string | null>(nextCursor);
  nextCursorRef.current = nextCursor;
  const headRef = useRef<ReadonlyMap<string, string>>(new Map());
  const inFlightRef = useRef(false);
  const pendingHeadRefreshRef = useRef<{ token: number; preserveTail: boolean } | null>(null);
  const sentinelRef = useRef<HTMLDivElement | null>(null);
  const observerRef = useRef<IntersectionObserver | null>(null);
  const activeOrigin = origin === "all" ? undefined : origin;
  const filterKey =
    `${activeOrigin ?? ""}\0${debouncedQuery}\0${favoritesOnly ? "1" : ""}`;
  const appliedFilterRef = useRef(filterKey);
  const filtersActive = Boolean(
    debouncedQuery || activeOrigin || favoritesOnly,
  );
  const attachSentinel = useCallback((node: HTMLDivElement | null) => {
    sentinelRef.current = node;
    const observer = observerRef.current;
    if (!observer) {
      return;
    }
    observer.disconnect();
    if (node) {
      observer.observe(node);
    }
  }, []);
  const sizes =
    DENSITIES.find((option) => option.id === density)?.sizes ??
    DENSITIES[1].sizes;
  const selectedIndex = selectedId
    ? images.findIndex((image) => image.id === selectedId)
    : -1;
  const selected = selectedIndex >= 0 ? images[selectedIndex] : null;
  const previousImage = selectedIndex > 0 ? images[selectedIndex - 1] : null;
  const nextImage =
    selectedIndex >= 0 && selectedIndex < images.length - 1
      ? images[selectedIndex + 1]
      : null;
  const notifySelectionLimit = useCallback(() => {
    onNotify({
      tone: "info",
      title: t("You can select up to {count} images at a time.", {
        count: maxBulkIds.toLocaleString(locale),
      }),
    });
  }, [locale, maxBulkIds, onNotify, t]);

  const selectImage = useCallback((id: string | null) => {
    selectedIdRef.current = id;
    setSelectedId(id);
  }, []);

  /**
   * One click handler for both gallery modes.
   *
   * The mutable pieces live in refs so the memoized cards keep a stable
   * callback and only re-render when their own selected state changes.
   */
  const handleCardActivate = useCallback(
    (id: string, extend: boolean) => {
      if (!selectionModeRef.current) {
        selectImage(id);
        return;
      }
      const listed = imagesRef.current;
      const anchor = anchorRef.current;
      const next = new Set(selectedIdsRef.current);
      if (extend && anchor && anchor !== id) {
        const from = listed.findIndex((image) => image.id === anchor);
        const to = listed.findIndex((image) => image.id === id);
        if (from >= 0 && to >= 0) {
          const [start, end] = from < to ? [from, to] : [to, from];
          // A shift-click extends the run rather than replacing it, so
          // several ranges can be gathered before acting on them.
          for (const image of listed.slice(start, end + 1)) {
            if (
              !next.has(image.id)
              && next.size >= maxBulkIds
            ) {
              notifySelectionLimit();
              break;
            }
            next.add(image.id);
          }
          selectedIdsRef.current = next;
          setSelectedIds(next);
          return;
        }
      }
      if (next.has(id)) {
        next.delete(id);
      } else {
        if (next.size >= maxBulkIds) {
          notifySelectionLimit();
          return;
        }
        next.add(id);
      }
      anchorRef.current = id;
      selectedIdsRef.current = next;
      setSelectedIds(next);
    },
    [maxBulkIds, notifySelectionLimit, selectImage],
  );

  /**
   * Drops rows the server no longer lists. Every mutable read goes through a
   * ref so the callback stays stable for the memoized tiles.
   */
  const removeImages = useCallback(
    (ids: ReadonlySet<string>) => {
      if (ids.size === 0) {
        return;
      }
      controllerRef.current?.abort();
      controllerRef.current = null;
      inFlightRef.current = false;
      setLoading(false);
      setLoadingMore(false);
      setError(null);
      let cursor = nextCursorRef.current;
      let remaining = imagesRef.current;
      for (const imageId of ids) {
        cursor = cursorAfterDelete(remaining, imageId, cursor);
        remaining = remaining.filter((item) => item.id !== imageId);
      }
      imagesRef.current = remaining;
      nextCursorRef.current = cursor;
      headRef.current = new Map(
        [...headRef.current].filter(([imageId]) => !ids.has(imageId)),
      );
      setNextCursor(cursor);
      setImages(remaining);
      setTotal((current) =>
        current === null ? null : Math.max(0, current - ids.size),
      );
      if (selectedIdRef.current && ids.has(selectedIdRef.current)) {
        selectImage(null);
      }
    },
    [selectImage],
  );

  /**
   * Marks are written through: the tile flips immediately and rolls back if
   * the service rejects it, so a slow disk never leaves the grid lying.
   */
  const handleToggleFavorite = useCallback(
    (image: ImageRecord) => {
      if (favoritePendingRef.current.has(image.id)) {
        return;
      }
      const pending = new Set(favoritePendingRef.current);
      pending.add(image.id);
      favoritePendingRef.current = pending;
      setFavoritePendingIds(pending);
      const next = image.favorite !== true;
      const apply = (favorite: boolean) => {
        const updated = imagesRef.current.map((item) =>
          item.id === image.id ? { ...item, favorite } : item,
        );
        imagesRef.current = updated;
        setImages(updated);
      };
      apply(next);
      setFavoriteCount((current) =>
        current === null ? null : Math.max(0, current + (next ? 1 : -1)),
      );
      void api
        .setFavorite(image.id, next)
        .then(() => {
          // Unsaving inside the saved-only view must retire the tile, or the
          // grid keeps showing a row the filter no longer matches.
          if (!next && favoritesOnlyRef.current) {
            removeImages(new Set([image.id]));
          }
        })
        .catch((cause: unknown) => {
          apply(!next);
          setFavoriteCount((current) =>
            current === null ? null : Math.max(0, current + (next ? -1 : 1)),
          );
          onNotify({
            tone: "error",
            title: next
              ? t("Could not save the image")
              : t("Could not unsave it"),
            description: errorMessage(cause, locale),
          });
        })
        .finally(() => {
          const remaining = new Set(favoritePendingRef.current);
          remaining.delete(image.id);
          favoritePendingRef.current = remaining;
          setFavoritePendingIds(remaining);
        });
    },
    [locale, onNotify, removeImages, t],
  );

  const replaceSelection = useCallback((ids: Iterable<string>) => {
    const next = new Set<string>();
    for (const id of ids) {
      next.add(id);
      if (next.size === maxBulkIds) break;
    }
    selectedIdsRef.current = next;
    setSelectedIds(next);
  }, [maxBulkIds]);

  const exitSelection = useCallback((restoreFocus = false) => {
    if (restoreFocus) focusAfterSelectionExitRef.current = true;
    anchorRef.current = null;
    setConfirmBulkDelete(false);
    setSelectionMode(false);
    replaceSelection([]);
  }, [replaceSelection]);

  const requestBulkDelete = useCallback((origin?: HTMLElement | null) => {
    bulkDeleteOriginRef.current =
      origin
      ?? (document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null);
    setConfirmBulkDelete(true);
  }, []);

  const cancelBulkDelete = useCallback(() => {
    restoreBulkDeleteFocusRef.current = true;
    setConfirmBulkDelete(false);
  }, []);

  useEffect(() => {
    if (confirmBulkDelete) {
      bulkDeleteKeepRef.current?.focus({ preventScroll: true });
    } else if (restoreBulkDeleteFocusRef.current) {
      restoreBulkDeleteFocusRef.current = false;
      const origin = bulkDeleteOriginRef.current;
      if (origin?.isConnected) {
        origin.focus({ preventScroll: true });
      } else {
        bulkDeleteTriggerRef.current?.focus({ preventScroll: true });
      }
    }
  }, [confirmBulkDelete]);

  useEffect(() => {
    if (!selectionMode && focusAfterSelectionExitRef.current) {
      focusAfterSelectionExitRef.current = false;
      selectionModeButtonRef.current?.focus({ preventScroll: true });
    }
  }, [selectionMode]);

  useEffect(() => {
    const handleEscape = (event: globalThis.KeyboardEvent) => {
      if (
        event.key !== "Escape"
        || event.defaultPrevented
        || isEditableTarget(event.target)
        || document.querySelector('[role="dialog"][aria-modal="true"]')
      ) {
        return;
      }
      if (confirmBulkDelete && bulkBusy === null) {
        event.preventDefault();
        cancelBulkDelete();
      } else if (selectionMode) {
        event.preventDefault();
        exitSelection(true);
      }
    };
    document.addEventListener("keydown", handleEscape);
    return () => document.removeEventListener("keydown", handleEscape);
  }, [
    bulkBusy,
    cancelBulkDelete,
    confirmBulkDelete,
    exitSelection,
    selectionMode,
  ]);

  useEffect(() => {
    const loaded = new Set(images.map((image) => image.id));
    const remaining = [...selectedIdsRef.current].filter((id) => loaded.has(id));
    if (remaining.length !== selectedIdsRef.current.size) replaceSelection(remaining);
    if (anchorRef.current && !loaded.has(anchorRef.current)) anchorRef.current = null;
  }, [images, replaceSelection]);

  useEffect(() => {
    const normalized = query.trim();
    if (normalized === debouncedQuery) {
      return;
    }
    const timer = window.setTimeout(
      () => setDebouncedQuery(normalized),
      SEARCH_DEBOUNCE_MS,
    );
    return () => window.clearTimeout(timer);
  }, [debouncedQuery, query]);

  useEffect(() => {
    if (!selected) {
      return;
    }
    [previousImage, nextImage].forEach((neighbour) => {
      if (neighbour) {
        const preload = new Image();
        preload.decoding = "async";
        preload.src = previewSource(neighbour).src;
      }
    });
  }, [selected, previousImage, nextImage]);

  const fetchPage = useCallback(
    async (cursor: string | null, replace: boolean, keepTail = false) => {
      if (inFlightRef.current && !replace) {
        return false;
      }
      controllerRef.current?.abort();
      const controller = new AbortController();
      controllerRef.current = controller;
      inFlightRef.current = true;
      if (replace) {
        setLoading(true);
      } else {
        setLoadingMore(true);
      }
      setError(null);
      try {
        const response = await api.images(
          50,
          cursor,
          controller.signal,
          {
            query: debouncedQuery || undefined,
            origin: activeOrigin,
            favorite: favoritesOnly || undefined,
          },
        );
        if (controller.signal.aborted || controllerRef.current !== controller) {
          return false;
        }
        const continuity = headRef.current;
        const currentIds = new Set(
          imagesRef.current.map((image) => image.id),
        );
        const freshImages = response.images.filter(
          (image) => !currentIds.has(image.id),
        );
        const insertFreshHead =
          replace
          && keepTail
          && imagesRef.current.length > 0
          && freshImages.length > 0
          && freshImages.length < response.images.length;
        const previousHeadId = imagesRef.current[0]?.id ?? null;
        const preserveVisibleRows =
          insertFreshHead
          && previousHeadId !== null
          && (document
            .querySelector<HTMLElement>(".gallery-grid")
            ?.getBoundingClientRect().top ?? 0) < 0;
        const refreshed =
          replace && keepTail
            ? refreshHead(
                imagesRef.current,
                response.images,
                Boolean(response.next_cursor),
                selectedIdRef.current,
                continuity,
              )
            : null;
        if (preserveVisibleRows) {
          setGridBreakId((current) => current ?? previousHeadId);
        }
        const replacement = refreshed?.images ?? response.images;
        if (replace && (!keepTail || !refreshed?.preserveCursor)) {
          setWindowReplacement((current) => current + 1);
          setGridBreakId(null);
        }
        if (
          replace &&
          selectedIdRef.current &&
          !replacement.some((image) => image.id === selectedIdRef.current)
        ) {
          selectImage(null);
        }
        setImages((current) => {
          const next = refreshed
            ? refreshHead(
                current,
                response.images,
                Boolean(response.next_cursor),
                selectedIdRef.current,
                continuity,
              ).images
            : replace
              ? response.images
              : mergeImages(current, response.images);
          imagesRef.current = next;
          return next;
        });
        if (replace) {
          headRef.current = new Map(
            response.images.map((image) => [image.id, image.revision]),
          );
        }
        // A preserved tail already reaches further than the refreshed page,
        // so its cursor is the one that still points at unseen images.
        if (!refreshed?.preserveCursor) {
          nextCursorRef.current = response.next_cursor;
          setNextCursor(response.next_cursor);
        }
        setTotal(response.total);
        setMaxBulkIds(response.max_bulk_ids);
        setFavoriteCount(response.favorites);
        return true;
      } catch (nextError) {
        if (controller.signal.aborted || controllerRef.current !== controller) {
          return false;
        }
        if (
          !(nextError instanceof DOMException) ||
          nextError.name !== "AbortError"
        ) {
          setError(nextError);
        }
        return false;
      } finally {
        if (controllerRef.current === controller) {
          inFlightRef.current = false;
          if (!controller.signal.aborted) {
            setLoading(false);
            setLoadingMore(false);
          }
        }
      }
    },
    [activeOrigin, debouncedQuery, favoritesOnly, selectImage],
  );

  useEffect(() => {
    if (gridBreakId && !images.some((image) => image.id === gridBreakId)) {
      setGridBreakId(null);
    }
  }, [gridBreakId, images]);

  useEffect(() => {
    const filterChanged = appliedFilterRef.current !== filterKey;
    appliedFilterRef.current = filterKey;
    if (filterChanged || !initialUpdateRef.current.pending) {
      void fetchPage(null, true);
    }
    return () => controllerRef.current?.abort();
  }, [fetchPage, filterKey]);

  useEffect(() => {
    if (
      !update.pending ||
      update.token <= handledUpdateRef.current
    ) {
      return;
    }
    const deleted = new Set(update.deletedIds);
    if (deleted.size > 0) {
      const listed = imagesRef.current;
      let remaining = listed;
      let selected = selectedIdRef.current;
      let cursor = nextCursorRef.current;
      let removed = 0;
      for (const imageId of deleted) {
        if (!remaining.some((image) => image.id === imageId)) {
          continue;
        }
        removed += 1;
        if (selected === imageId) {
          selected = adjacentImageAfterDelete(remaining, imageId)?.id ?? null;
        }
        cursor = cursorAfterDelete(remaining, imageId, cursor);
        remaining = remaining.filter((image) => image.id !== imageId);
      }
      controllerRef.current?.abort();
      controllerRef.current = null;
      inFlightRef.current = false;
      imagesRef.current = remaining;
      selectedIdRef.current = selected;
      nextCursorRef.current = cursor;
      headRef.current = new Map(
        [...headRef.current].filter(([imageId]) => !deleted.has(imageId)),
      );
      if (selectedIdsRef.current.size > 0) {
        replaceSelection(
          [...selectedIdsRef.current].filter((imageId) => !deleted.has(imageId)),
        );
      }
      setLoading(false);
      setLoadingMore(false);
      setError(null);
      setImages(remaining);
      setSelectedId(selected);
      setNextCursor(cursor);
      if (removed > 0) {
        setTotal((current) =>
          current === null ? null : Math.max(0, current - removed),
        );
      }
    }
    const runUpdateFetch = (token: number, preserveTail: boolean) => {
      if (inFlightRef.current) {
        pendingHeadRefreshRef.current = { token, preserveTail };
        return;
      }
      void fetchPage(null, true, preserveTail).then((completed) => {
        if (completed) {
          handledUpdateRef.current = Math.max(handledUpdateRef.current, token);
          onUpdateHandled?.(token);
        }
        const pending = pendingHeadRefreshRef.current;
        if (pending && pending.token > handledUpdateRef.current) {
          pendingHeadRefreshRef.current = null;
          runUpdateFetch(pending.token, pending.preserveTail);
        }
      });
    };
    runUpdateFetch(update.token, update.preserveTail);
  }, [
    fetchPage,
    onUpdateHandled,
    replaceSelection,
    update.deletedIds,
    update.pending,
    update.preserveTail,
    update.token,
  ]);

  useEffect(() => {
    if (
      !focus ||
      loading ||
      handledFocusRef.current === focus.token
    ) {
      return;
    }

    const controller = new AbortController();
    void api
      .resolveImage(focus.path, controller.signal)
      .then(({ image }) => {
        if (controller.signal.aborted) {
          return;
        }
        handledFocusRef.current = focus.token;
        setImages((current) => {
          const next = mergeImages(current, [image]);
          imagesRef.current = next;
          return next;
        });
        selectImage(image.id);
        onFocusHandled?.(focus.token);
      })
      .catch((cause: unknown) => {
        if (cause instanceof DOMException && cause.name === "AbortError") {
          return;
        }
        handledFocusRef.current = focus.token;
        const missing = cause instanceof ApiError && cause.status === 404;
        onNotify({
          key: `gallery:focus:${focus.token}`,
          tone: "error",
          title: missing
            ? t("Image no longer available")
            : t("Could not open image"),
          description: missing ? undefined : errorMessage(cause, locale),
        });
        onFocusHandled?.(focus.token);
      });
    return () => controller.abort();
  }, [focus, loading, onFocusHandled, onNotify, selectImage, t]);

  const canLoadMore = Boolean(nextCursor) && !loading && !loadingMore && !error;
  const readyRef = useRef({ nextCursor, canLoadMore });
  readyRef.current = { nextCursor, canLoadMore };

  useEffect(() => {
    if (typeof IntersectionObserver === "undefined") {
      return;
    }
    const observer = new IntersectionObserver(
      (entries) => {
        const { nextCursor: cursor, canLoadMore: ready } = readyRef.current;
        if (entries.some((entry) => entry.isIntersecting) && cursor && ready) {
          void fetchPage(cursor, false);
        }
      },
      { rootMargin: "900px 0px" },
    );
    observerRef.current = observer;
    if (sentinelRef.current) {
      observer.observe(sentinelRef.current);
    }
    return () => {
      observer.disconnect();
      observerRef.current = null;
    };
  }, [fetchPage]);

  useEffect(() => {
    const node = sentinelRef.current;
    if (!node || !nextCursor || !canLoadMore) {
      return;
    }
    if (node.getBoundingClientRect().top <= window.innerHeight + 900) {
      void fetchPage(nextCursor, false);
    }
  }, [canLoadMore, fetchPage, images.length, nextCursor]);

  const changeDensity = (next: Density) => {
    setDensity(next);
    try {
      window.localStorage.setItem(DENSITY_KEY, next);
    } catch {
      /* Persistence is best effort only. */
    }
  };

  const clearFilters = () => {
    setQuery("");
    setDebouncedQuery("");
    setOrigin("all");
    setFavoritesOnly(false);
  };

  const handleDeleted = (image: ImageRecord) => {
    const listed = imagesRef.current;
    if (!listed.some((item) => item.id === image.id)) {
      return;
    }
    const adjacent = adjacentImageAfterDelete(listed, image.id);
    controllerRef.current?.abort();
    controllerRef.current = null;
    inFlightRef.current = false;
    setLoading(false);
    setLoadingMore(false);
    setError(null);
    const cursor = cursorAfterDelete(
      listed,
      image.id,
      nextCursorRef.current,
    );
    const remaining = listed.filter((item) => item.id !== image.id);
    imagesRef.current = remaining;
    nextCursorRef.current = cursor;
    headRef.current = new Map(
      [...headRef.current].filter(([imageId]) => imageId !== image.id),
    );
    setNextCursor(cursor);
    setImages(remaining);
    setTotal((current) =>
      current === null ? null : Math.max(0, current - 1),
    );
    selectImage(adjacent?.id ?? null);
  };

  const handleBulkDelete = async () => {
    const ids = [...selectedIds].slice(0, maxBulkIds);
    if (ids.length === 0) {
      return;
    }
    setBulkBusy("delete");
    try {
      const response = await api.deleteImages(ids);
      removeImages(new Set([...response.deleted, ...response.missing]));
      if (response.failed.length > 0) {
        replaceSelection(response.failed);
      } else {
        focusAfterSelectionExitRef.current = true;
        exitSelection();
      }
      onNotify({
        tone: response.failed.length > 0 ? "error" : "success",
        title:
          response.deleted.length > 0
            ? t(
                response.deleted.length === 1
                  ? "Deleted {count} image"
                  : "Deleted {count} images",
                { count: response.deleted.length.toLocaleString(locale) },
              )
            : t("Could not delete the selection"),
        description:
          response.failed.length > 0
            ? t("{count} could not be removed.", {
                count: response.failed.length.toLocaleString(locale),
              })
            : undefined,
      });
    } catch (cause) {
      onNotify({
        tone: "error",
        title: t("Could not delete the selection"),
        description: errorMessage(cause, locale),
      });
    } finally {
      setBulkBusy(null);
    }
  };

  const handleBulkDownload = async () => {
    const ids = [...selectedIds].slice(0, maxBulkIds);
    if (ids.length === 0) {
      return;
    }
    setBulkBusy("download");
    try {
      const archive = await api.archiveImages(ids);
      const url = URL.createObjectURL(archive);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = `imago-images-${ids.length}.zip`;
      document.body.append(anchor);
      anchor.click();
      anchor.remove();
      // Revoking straight away can cancel the download in some browsers.
      window.setTimeout(() => URL.revokeObjectURL(url), 30_000);
      onNotify({
        tone: "success",
        title: t(
          ids.length === 1
            ? "Downloading {count} image"
            : "Downloading {count} images",
          { count: ids.length.toLocaleString(locale) },
        ),
      });
    } catch (cause) {
      onNotify({
        tone: "error",
        title: t("Could not download the selection"),
        description: errorMessage(cause, locale),
      });
    } finally {
      setBulkBusy(null);
    }
  };

  const handleGridKeyDown = useCallback(
    (event: KeyboardEvent<HTMLElement>) => {
      if (event.key !== "Delete") {
        windowing.onKeyDown(event);
        return;
      }
      const target = event.target instanceof Element ? event.target : null;
      const card = target?.closest<HTMLElement>("[data-gallery-id]");
      const imageId = card?.dataset.galleryId;
      if (!imageId) {
        return;
      }
      event.preventDefault();
      if (selectionModeRef.current) {
        if (selectedIdsRef.current.size > 0) {
          requestBulkDelete(
            event.target instanceof HTMLElement ? event.target : null,
          );
        }
        return;
      }
      setKeyboardDeleteId(imageId);
      selectImage(imageId);
    },
    [requestBulkDelete, selectImage, windowing],
  );

  return (
    <div className="view gallery-view" aria-busy={loading}>
      <h1 className="sr-only">{t("Gallery")}</h1>
      <header className="gallery-header">
        <div className="gallery-discovery">
          <div className="gallery-search" role="search">
            <Search size={16} aria-hidden="true" />
            <input
              ref={searchRef}
              type="search"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder={t("Search prompts, filenames, and models")}
              aria-label={t("Search gallery")}
              maxLength={256}
            />
            {query && (
              <button
                type="button"
                className="gallery-search__clear"
                onClick={() => {
                  setQuery("");
                  setDebouncedQuery("");
                }}
                aria-label={t("Clear gallery search")}
              >
                <X size={14} aria-hidden="true" />
              </button>
            )}
          </div>
          <div className="gallery-discovery__actions">
            <div
              className="segmented"
              role="group"
              aria-label={t("Filter gallery by origin")}
            >
              {ORIGINS.map((option) => (
                <button
                  type="button"
                  key={option.id}
                  className={`segmented__option ${
                    origin === option.id ? "is-active" : ""
                  }`}
                  onClick={() => setOrigin(option.id)}
                  aria-pressed={origin === option.id}
                >
                  {t(option.label)}
                </button>
              ))}
            </div>
            {(total !== null || images.length > 0) && (
              <span className="count-chip">
                {total !== null
                  ? total.toLocaleString(locale)
                  : images.length.toLocaleString(locale)}
                {total === null && nextCursor ? "+" : ""}
              </span>
            )}
            <div className="gallery-density">
              <Select
                id="gallery-density"
                compact
                ariaLabel={t("Gallery tile size")}
                value={density}
                options={DENSITIES.map((option) => ({
                  value: option.id,
                  label: t(option.label),
                }))}
                onChange={(value) => {
                  const option = DENSITIES.find((item) => item.id === value);
                  if (option) changeDensity(option.id);
                }}
              />
            </div>
            <Tooltip
              label={
                favoritesOnly
                  ? t("Show the whole library")
                  : favoriteCount === null
                    ? t("Show saved images")
                    : t("Show saved images ({count})", {
                        count: favoriteCount.toLocaleString(locale),
                      })
              }
              placement="bottom"
            >
              <button
                type="button"
                className={`icon-button ${
                  favoritesOnly ? "is-active" : ""
                }`.trim()}
                onClick={() => setFavoritesOnly((current) => !current)}
                aria-pressed={favoritesOnly}
                aria-label={t("Show saved images only")}
              >
                <Heart size={17} aria-hidden="true" />
              </button>
            </Tooltip>
            <Tooltip
              label={
                selectionMode
                  ? t("Leave selection mode")
                  : t("Select images")
              }
              placement="bottom"
            >
              <button
                type="button"
                className={`icon-button ${selectionMode ? "is-active" : ""}`.trim()}
                onClick={() =>
                  selectionMode ? exitSelection() : setSelectionMode(true)
                }
                aria-pressed={selectionMode}
                aria-label={
                  selectionMode
                    ? t("Leave selection mode")
                    : t("Select images")
                }
                ref={selectionModeButtonRef}
              >
                <CheckSquare size={17} aria-hidden="true" />
              </button>
            </Tooltip>
            <Tooltip label={t("Refresh gallery")} placement="bottom">
              <button
                type="button"
                className="icon-button"
                onClick={() => void fetchPage(null, true)}
                disabled={loading}
                aria-busy={loading}
                aria-label={t("Refresh gallery")}
              >
                <RefreshCw
                  size={17}
                  className={loading ? "spin" : undefined}
                  aria-hidden="true"
                />
              </button>
            </Tooltip>
          </div>
        </div>
      </header>

      {selectionMode && (
        <div
          className="gallery-selection"
          role="group"
          aria-label={t("Selection")}
          aria-keyshortcuts="Escape"
        >
          <span className="gallery-selection__count">
            {t("{count} selected", {
              count: selectedIds.size.toLocaleString(locale),
            })}
          </span>
          <button
            type="button"
            className="text-button"
            onClick={() => {
              replaceSelection(images.map((image) => image.id));
              if (images.length > maxBulkIds) {
                notifySelectionLimit();
              }
            }}
            disabled={images.length === 0}
          >
            {images.length > maxBulkIds
              ? t("Select first {count}", {
                  count: maxBulkIds.toLocaleString(locale),
                })
              : t("Select loaded")}
          </button>
          <button
            type="button"
            className="text-button"
            onClick={() => replaceSelection([])}
            disabled={selectedIds.size === 0}
          >
            {t("Clear")}
          </button>
          <span className="gallery-selection__spacer" />
          {confirmBulkDelete ? (
            <Fragment key="bulk-delete-confirm">
              <span
                className="gallery-selection__confirm"
                id={bulkDeleteQuestionId}
              >
                {t("Delete {count} permanently?", {
                  count: selectedIds.size.toLocaleString(locale),
                })}
              </span>
              <button
                type="button"
                className="button button--secondary button--small"
                onClick={cancelBulkDelete}
                disabled={bulkBusy !== null}
                aria-describedby={bulkDeleteQuestionId}
                ref={bulkDeleteKeepRef}
              >
                {t("Keep")}
              </button>
              <button
                type="button"
                className="button button--danger button--small"
                onClick={() => void handleBulkDelete()}
                disabled={bulkBusy !== null}
                aria-busy={bulkBusy === "delete"}
                aria-describedby={bulkDeleteQuestionId}
              >
                {bulkBusy === "delete" ? (
                  <LoaderCircle size={14} className="spin" aria-hidden="true" />
                ) : (
                  <Trash2 size={14} aria-hidden="true" />
                )}
                {t("Delete")}
              </button>
            </Fragment>
          ) : (
            <Fragment key="bulk-actions">
              {onSendToWorkflow && (
                <button
                  type="button"
                  className="button button--primary button--small"
                  onClick={() => {
                    const ids = [...selectedIds];
                    if (ids.length === 0) return;
                    exitSelection();
                    onSendToWorkflow(ids);
                  }}
                  disabled={selectedIds.size === 0 || bulkBusy !== null}
                >
                  <Wand2 size={14} aria-hidden="true" />
                  {t("Run in Workflows")}
                </button>
              )}
              <button
                type="button"
                className="button button--secondary button--small"
                onClick={() => void handleBulkDownload()}
                disabled={selectedIds.size === 0 || bulkBusy !== null}
                aria-busy={bulkBusy === "download"}
              >
                {bulkBusy === "download" ? (
                  <LoaderCircle size={14} className="spin" aria-hidden="true" />
                ) : (
                  <Download size={14} aria-hidden="true" />
                )}
                {t("Download")}
              </button>
              <button
                type="button"
                className="button button--danger-quiet button--small"
                onClick={(event) => requestBulkDelete(event.currentTarget)}
                disabled={selectedIds.size === 0 || bulkBusy !== null}
                ref={bulkDeleteTriggerRef}
              >
                <Trash2 size={14} aria-hidden="true" />
                {t("Delete")}
              </button>
            </Fragment>
          )}
        </div>
      )}

      {Boolean(error) && images.length > 0 && (
        <div className="notice notice--warning">
          <CircleAlert size={17} aria-hidden="true" />
          <span>
            {t("The gallery may be incomplete. {error}", {
              error: errorMessage(error, locale),
            })}
          </span>
          <button
            type="button"
            className="text-button"
            onClick={() => void fetchPage(null, true)}
          >
            {t("Retry")}
          </button>
        </div>
      )}

      {loading && images.length === 0 ? (
        <div
          className="gallery-grid gallery-grid--loading"
          data-density={density}
          aria-label={t("Loading gallery")}
        >
          {Array.from({ length: 12 }, (_, index) => (
            <div
              className="gallery-card gallery-card--skeleton skeleton"
              key={index}
            />
          ))}
        </div>
      ) : images.length > 0 ? (
        <>
          <p className="sr-only" id="gallery-keyboard-help">
            {t(
              "Use arrow keys to move between images, Page Up and Page Down to move by a screen, Home and End to reach the first and last loaded images, or Delete to remove the focused image.",
            )}
          </p>
          <section
            className="gallery-grid gallery-grid--windowed"
            ref={windowing.attachGrid}
            data-density={density}
            role="list"
            aria-label={t("Image gallery")}
            aria-describedby="gallery-keyboard-help"
            aria-keyshortcuts="ArrowUp ArrowDown ArrowLeft ArrowRight PageUp PageDown Home End Delete"
            onKeyDown={handleGridKeyDown}
          >
            {windowing.segments.flatMap((segment) => {
              if (segment.kind === "space") {
                return [
                  <div
                    key={`space-${segment.row}`}
                    className="gallery-grid__space"
                    ref={(node) => {
                      node?.style.setProperty(
                        "--gallery-space",
                        `${segment.height}px`,
                      );
                    }}
                    aria-hidden="true"
                  />,
                ];
              }
              return [
                ...images
                  .slice(segment.start, segment.end)
                  .map((image, offset) => (
                    <GalleryCard
                      key={image.id}
                      image={image}
                      position={segment.start + offset + 1}
                      total={images.length}
                      sizes={sizes}
                      eager={segment.start + offset < 8}
                      highPriority={segment.start + offset < 4}
                      selectable={selectionMode}
                      selected={selectedIds.has(image.id)}
                      favoritePending={favoritePendingIds.has(image.id)}
                      onSelect={handleCardActivate}
                      onToggleFavorite={handleToggleFavorite}
                    />
                  )),
                ...Array.from({ length: segment.padding }, (_, index) => (
                  <div
                    className="gallery-grid__placeholder"
                    aria-hidden="true"
                    key={`pad-${segment.row}-${index}`}
                  />
                )),
              ];
            })}
          </section>

          <div className="gallery-sentinel" ref={attachSentinel}>
            {loadingMore && (
              <span className="gallery-sentinel__status">
                <LoaderCircle size={15} className="spin" aria-hidden="true" />
                {t("Loading more")}
              </span>
            )}
            {!loadingMore && !nextCursor && images.length > 12 && (
              <span className="gallery-sentinel__status gallery-sentinel__status--end">
                {t("End of library")}
              </span>
            )}
          </div>
        </>
      ) : error ? (
        <section className="empty-state panel">
          <span className="empty-state__icon">
            <CircleAlert size={24} aria-hidden="true" />
          </span>
          <h2>{t("Gallery unavailable")}</h2>
          <p>{errorMessage(error, locale)}</p>
          <button
            type="button"
            className="button button--secondary"
            onClick={() => void fetchPage(null, true)}
          >
            <RefreshCw size={16} aria-hidden="true" />
            {t("Try again")}
          </button>
        </section>
      ) : (
        <section className="empty-state panel">
          <span className="empty-state__icon">
            <Images size={24} aria-hidden="true" />
          </span>
          <h2>
            {favoritesOnly
              ? t("Nothing saved yet")
              : filtersActive
                ? t("No images match")
                : t("Your visual library starts here")}
          </h2>
          <p>
            {favoritesOnly
              ? t("Use the heart on a tile to keep the frames worth returning to.")
              : filtersActive
                ? t("Try a different prompt, filename, model, or image source.")
                : t("Generated and imported images will appear in this local gallery.")}
          </p>
          {filtersActive && (
            <button
              type="button"
              className="button button--secondary"
              onClick={clearFilters}
            >
              <X size={16} aria-hidden="true" />
              {t("Clear filters")}
            </button>
          )}
        </section>
      )}

      {selected && (
        <ImageDetailDrawer
          image={selected}
          onClose={() => {
            setKeyboardDeleteId(null);
            selectImage(null);
          }}
          onRestoreFocus={() => {
            if (!windowing.focusImage(selected.id)) {
              searchRef.current?.focus({ preventScroll: true });
            }
          }}
          deleteRequested={keyboardDeleteId === selected.id}
          onDeleteRequestHandled={() => setKeyboardDeleteId(null)}
          onDeleted={handleDeleted}
          onToggleFavorite={handleToggleFavorite}
          favoritePending={favoritePendingIds.has(selected.id)}
          onRemix={onRemix}
          onSendToWorkflow={onSendToWorkflow}
          onNotify={onNotify}
          onPrevious={
            previousImage ? () => selectImage(previousImage.id) : null
          }
          onNext={nextImage ? () => selectImage(nextImage.id) : null}
          position={selectedIndex + 1}
          total={images.length}
        />
      )}
    </div>
  );
}

export const GalleryView = memo(GalleryViewComponent);
