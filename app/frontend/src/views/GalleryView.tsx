import {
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
  useMemo,
  useRef,
  useState,
} from "react";

import { GalleryCard } from "../components/GalleryCard";
import { ImageDetailDrawer } from "../components/LazyImageDetailDrawer";
import { SegmentedControl } from "../components/SegmentedControl";
import { Select } from "../components/Select";
import { Tooltip } from "../components/Tooltip";
import type { NotificationInput } from "../hooks/useNotifications";
import type { RouteParamPatch, RouteParams } from "../hooks/useViewNavigation";
import { useGallerySelection } from "../hooks/useGallerySelection";
import { useGalleryWindow } from "../hooks/useGalleryWindow";
import { useJustifiedGalleryWindow } from "../hooks/useJustifiedGalleryWindow";
import { type MessageKey, useI18n } from "../i18n";
import { ApiError, api, errorMessage, isAbortError } from "../lib/api";
import type { GenerationRemix } from "../lib/generation";
import {
  previewSource,
} from "../lib/images";
import {
  adjacentImageAfterDelete,
  cursorAfterDelete,
  mergeImages,
  refreshHead,
} from "../lib/gallery";
import { isEditableTarget } from "../lib/keyboard";
import type { ImageOrigin, ImageRecord } from "../types/api";
import { readStored, writeStored } from "../lib/storage";
import { STORAGE_KEYS } from "../lib/storageKeys";
import { downloadBlob } from "../lib/download";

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
  /** Whether the gallery view is currently visible (false while kept alive in background). */
  active?: boolean;
  /** Route query parameters parsed from `#gallery?...`. */
  routeParams?: RouteParams;
  /** Updates `#gallery?...` query parameters (`replace: false` pushes history). */
  onUpdateRouteParams?: (
    patch: RouteParamPatch,
    options?: { replace?: boolean },
  ) => void;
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
  /** Opens conversational chat editing on a gallery image. */
  onOpenChatEdit?: (imageId: string) => void;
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

const DENSITY_KEY = STORAGE_KEYS.galleryDensity;
const ASPECT_KEY = STORAGE_KEYS.galleryAspect;
const SORT_KEY = STORAGE_KEYS.gallerySort;
const SEARCH_DEBOUNCE_MS = 250;

type GalleryAspect = "natural" | "square";
type GallerySort = "newest" | "oldest" | "largest" | "resolution";

const ASPECT_OPTIONS: Array<{ id: GalleryAspect; label: MessageKey }> = [
  { id: "natural", label: "Natural" },
  { id: "square", label: "Square" },
];

const SORT_OPTIONS: Array<{ id: GallerySort; label: MessageKey }> = [
  { id: "newest", label: "Newest" },
  { id: "oldest", label: "Oldest" },
  { id: "largest", label: "Largest file" },
  { id: "resolution", label: "Highest resolution" },
];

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
  const stored = readStored(DENSITY_KEY);
  return stored === "compact" || stored === "cozy" || stored === "roomy" ? stored : "cozy";
}

function initialAspect(): GalleryAspect {
  if (typeof window === "undefined") {
    return "natural";
  }
  const stored = readStored(ASPECT_KEY);
  return stored === "square" || stored === "natural" ? stored : "natural";
}

function initialSort(): GallerySort {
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

function sortGalleryImages(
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


function GalleryViewComponent({
  active = true,
  routeParams,
  onUpdateRouteParams,
  update,
  onUpdateHandled,
  focus = null,
  onFocusHandled,
  onRemix,
  onSendToWorkflow,
  onOpenChatEdit,
  onNotify,
}: GalleryViewProps) {
  const { locale, t } = useI18n();
  const localeRef = useRef(locale);
  localeRef.current = locale;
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
  const [aspectMode, setAspectMode] = useState<GalleryAspect>(initialAspect);
  const [sortOrder, setSortOrder] = useState<GallerySort>(initialSort);
  const [windowReplacement, setWindowReplacement] = useState(0);
  const [gridBreakId, setGridBreakId] = useState<string | null>(null);
  const visibleImages = useMemo(
    () => sortGalleryImages(images, sortOrder),
    [images, sortOrder],
  );
  const visibleImagesRef = useRef<ImageRecord[]>(visibleImages);
  visibleImagesRef.current = visibleImages;
  const gridBreakIndex = gridBreakId
    ? visibleImages.findIndex((image) => image.id === gridBreakId)
    : 0;
  const windowing = useGalleryWindow(
    visibleImages,
    density,
    windowReplacement,
    Math.max(0, gridBreakIndex),
  );
  const justifiedWindowing = useJustifiedGalleryWindow(
    visibleImages,
    density,
    active && aspectMode === "natural",
    windowReplacement,
  );
  const [query, setQuery] = useState(() => routeParams?.q ?? "");
  const searchRef = useRef<HTMLInputElement>(null);
  const [debouncedQuery, setDebouncedQuery] = useState(
    () => (routeParams?.q ?? "").trim(),
  );
  const [origin, setOrigin] = useState<GalleryOrigin>(() => {
    const param = routeParams?.origin;
    return param === "job" || param === "source" || param === "idle"
      ? param
      : "all";
  });
  const [total, setTotal] = useState<number | null>(null);
  // How many images one bulk request may name; every listed page reports it,
  // and nothing can be selected before the first one arrives.
  const [maxBulkIds, setMaxBulkIds] = useState(Number.POSITIVE_INFINITY);
  const [favoritesOnly, setFavoritesOnly] = useState(
    () => routeParams?.fav === "1",
  );
  const [favoriteCount, setFavoriteCount] = useState<number | null>(null);
  const [favoritePendingIds, setFavoritePendingIds] =
    useState<ReadonlySet<string>>(() => new Set());
  const {
    selectionMode,
    setSelectionMode,
    selectedIds,
    setSelectedIds,
    bulkBusy,
    setBulkBusy,
    confirmBulkDelete,
    bulkDeleteKeepRef,
    bulkDeleteTriggerRef,
    selectionModeButtonRef,
    focusAfterSelectionExitRef,
    selectionModeRef,
    selectedIdsRef,
    anchorRef,
    replaceSelection,
    exitSelection,
    requestBulkDelete,
    cancelBulkDelete,
  } = useGallerySelection(maxBulkIds);
  const bulkDeleteQuestionId = useId();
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
  // Runs an update parked while another fetch was in flight; every fetch
  // calls it when it finishes, a "load more" page included.
  const drainPendingRefreshRef = useRef<(() => void) | null>(null);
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
    ? visibleImages.findIndex((image) => image.id === selectedId)
    : -1;
  const selected = selectedIndex >= 0 ? visibleImages[selectedIndex] : null;
  const previousImage =
    selectedIndex > 0 ? visibleImages[selectedIndex - 1] : null;
  const nextImage =
    selectedIndex >= 0 && selectedIndex < visibleImages.length - 1
      ? visibleImages[selectedIndex + 1]
      : null;
  const notifySelectionLimit = useCallback(() => {
    onNotify({
      tone: "info",
      title: t("You can select up to {count} images at a time.", {
        count: maxBulkIds.toLocaleString(locale),
      }),
    });
  }, [locale, maxBulkIds, onNotify, t]);

  const activeRef = useRef(active);
  activeRef.current = active;
  const onUpdateRouteParamsRef = useRef(onUpdateRouteParams);
  onUpdateRouteParamsRef.current = onUpdateRouteParams;

  const setSelectedImageState = useCallback((id: string | null) => {
    selectedIdRef.current = id;
    setSelectedId(id);
  }, []);

  const selectImage = useCallback((id: string | null) => {
    const wasOpen = selectedIdRef.current !== null;
    setSelectedImageState(id);
    if (!activeRef.current || !onUpdateRouteParamsRef.current) {
      return;
    }
    if (id) {
      onUpdateRouteParamsRef.current(
        { img: id },
        { replace: wasOpen },
      );
    } else {
      onUpdateRouteParamsRef.current({ img: null }, { replace: true });
    }
  }, [setSelectedImageState]);
  const selectImageRecord = useCallback(
    (image: ImageRecord) => selectImage(image.id),
    [selectImage],
  );

  const routeImg = routeParams?.img ?? null;
  const prevRouteImgRef = useRef<string | null>(routeImg);

  useEffect(() => {
    if (!active) {
      prevRouteImgRef.current = routeImg;
      return;
    }
    const previous = prevRouteImgRef.current;
    prevRouteImgRef.current = routeImg;
    if (!routeImg) {
      if (previous && selectedIdRef.current !== null) {
        setKeyboardDeleteId(null);
        setSelectedImageState(null);
      }
      return;
    }
    if (routeImg === selectedIdRef.current) {
      return;
    }
    if (visibleImages.some((image) => image.id === routeImg)) {
      setSelectedImageState(routeImg);
    }
  }, [active, routeImg, setSelectedImageState, visibleImages]);

  useEffect(() => {
    if (!active || !onUpdateRouteParams) {
      return;
    }
    onUpdateRouteParams(
      {
        q: debouncedQuery || null,
        origin: origin === "all" ? null : origin,
        fav: favoritesOnly ? "1" : null,
      },
      { replace: true },
    );
  }, [active, debouncedQuery, favoritesOnly, onUpdateRouteParams, origin]);

  const toggleSelectionForId = useCallback(
    (id: string, extend: boolean) => {
      const listed = visibleImagesRef.current;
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
            if (!next.has(image.id) && next.size >= maxBulkIds) {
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
    [anchorRef, maxBulkIds, notifySelectionLimit, selectedIdsRef, setSelectedIds],
  );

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
      toggleSelectionForId(id, extend);
    },
    [selectImage, selectionModeRef, toggleSelectionForId],
  );

  /** Direct hover-checkbox click enters multi-select mode immediately. */
  const handleQuickSelect = useCallback(
    (id: string, extend: boolean) => {
      if (!selectionModeRef.current) {
        selectionModeRef.current = true;
        setSelectionMode(true);
      }
      toggleSelectionForId(id, extend);
    },
    [selectionModeRef, setSelectionMode, toggleSelectionForId],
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

  useEffect(() => {
    if (!active) {
      return;
    }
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
    active,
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
        if (!isAbortError(nextError)) {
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
        drainPendingRefreshRef.current?.();
      });
    };
    drainPendingRefreshRef.current = () => {
      const pending = pendingHeadRefreshRef.current;
      if (pending && pending.token > handledUpdateRef.current) {
        pendingHeadRefreshRef.current = null;
        runUpdateFetch(pending.token, pending.preserveTail);
      }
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
        if (isAbortError(cause)) {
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
          description: missing ? undefined : errorMessage(cause, localeRef.current),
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
          void fetchPage(cursor, false).then(() => drainPendingRefreshRef.current?.());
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
      void fetchPage(nextCursor, false).then(() => drainPendingRefreshRef.current?.());
    }
  }, [canLoadMore, fetchPage, images.length, nextCursor]);

  const changeDensity = (next: Density) => {
    setDensity(next);
    writeStored(DENSITY_KEY, next);
  };

  const changeAspect = (next: GalleryAspect) => {
    setAspectMode(next);
    writeStored(ASPECT_KEY, next);
  };

  const changeSort = (next: GallerySort) => {
    setSortOrder(next);
    writeStored(SORT_KEY, next);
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
      downloadBlob(archive, `imago-images-${ids.length}.zip`);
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
        if (aspectMode === "natural") {
          justifiedWindowing.onKeyDown(event);
        } else {
          windowing.onKeyDown(event);
        }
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
    [aspectMode, justifiedWindowing, requestBulkDelete, selectImage, windowing],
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
            <SegmentedControl
              options={ORIGINS.map((option) => ({ id: option.id, label: t(option.label) }))}
              value={origin}
              onChange={setOrigin}
              ariaLabel={t("Filter gallery by origin")}
            />
            {(total !== null || images.length > 0) && (
              <span className="count-chip">
                {total !== null
                  ? total.toLocaleString(locale)
                  : images.length.toLocaleString(locale)}
                {total === null && nextCursor ? "+" : ""}
              </span>
            )}
            <div className="gallery-sort">
              <Select
                id="gallery-sort"
                compact
                ariaLabel={t("Sort gallery")}
                value={sortOrder}
                options={SORT_OPTIONS.map((option) => ({
                  value: option.id,
                  label: t(option.label),
                }))}
                onChange={(value) => {
                  const option = SORT_OPTIONS.find((item) => item.id === value);
                  if (option) changeSort(option.id);
                }}
              />
            </div>
            <SegmentedControl
              options={ASPECT_OPTIONS.map((option) => ({
                id: option.id,
                label: t(option.label),
              }))}
              value={aspectMode}
              onChange={changeAspect}
              ariaLabel={t("Gallery aspect ratio")}
            />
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
          {aspectMode === "natural" ? (
            <section
              className="gallery-grid gallery-grid--justified"
              ref={justifiedWindowing.attachGrid}
              data-density={density}
              role="list"
              aria-label={t("Image gallery")}
              aria-describedby="gallery-keyboard-help"
              aria-keyshortcuts="ArrowUp ArrowDown ArrowLeft ArrowRight PageUp PageDown Home End Delete"
              onKeyDown={handleGridKeyDown}
            >
              {justifiedWindowing.topSpace > 0 && (
                <div
                  className="gallery-grid__space"
                  ref={(node) => {
                    node?.style.setProperty(
                      "--gallery-space",
                      `${justifiedWindowing.topSpace}px`,
                    );
                  }}
                  aria-hidden="true"
                />
              )}
              {justifiedWindowing.rows.map((row) => (
                <div
                  key={`jrow-${row.rowIndex}`}
                  className="gallery-justified__row"
                >
                  {row.items.map((tile) => (
                    <GalleryCard
                      key={tile.item.id}
                      image={tile.item}
                      position={tile.index + 1}
                      total={visibleImages.length}
                      sizes={sizes}
                      eager={tile.index < 8}
                      highPriority={tile.index < 4}
                      selectable={selectionMode}
                      selected={selectedIds.has(tile.item.id)}
                      favoritePending={favoritePendingIds.has(tile.item.id)}
                      onSelect={handleCardActivate}
                      onQuickSelect={handleQuickSelect}
                      onQuickEdit={onOpenChatEdit}
                      onToggleFavorite={handleToggleFavorite}
                      tileWidth={tile.width}
                      tileHeight={tile.height}
                    />
                  ))}
                </div>
              ))}
              {justifiedWindowing.bottomSpace > 0 && (
                <div
                  className="gallery-grid__space"
                  ref={(node) => {
                    node?.style.setProperty(
                      "--gallery-space",
                      `${justifiedWindowing.bottomSpace}px`,
                    );
                  }}
                  aria-hidden="true"
                />
              )}
            </section>
          ) : (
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
                  ...visibleImages
                    .slice(segment.start, segment.end)
                    .map((image, offset) => (
                      <GalleryCard
                        key={image.id}
                        image={image}
                        position={segment.start + offset + 1}
                        total={visibleImages.length}
                        sizes={sizes}
                        eager={segment.start + offset < 8}
                        highPriority={segment.start + offset < 4}
                        selectable={selectionMode}
                        selected={selectedIds.has(image.id)}
                        favoritePending={favoritePendingIds.has(image.id)}
                        onSelect={handleCardActivate}
                        onQuickSelect={handleQuickSelect}
                        onQuickEdit={onOpenChatEdit}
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
          )}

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

      {active && selected && (
        <ImageDetailDrawer
          image={selected}
          items={visibleImages}
          onSelectImage={selectImageRecord}
          onClose={() => {
            setKeyboardDeleteId(null);
            selectImage(null);
          }}
          onRestoreFocus={() => {
            const focused =
              aspectMode === "natural"
                ? justifiedWindowing.focusImage(selected.id)
                : windowing.focusImage(selected.id);
            if (focused) {
              return;
            }
            const cardBtn = document.querySelector<HTMLButtonElement>(
              `[data-gallery-id="${CSS.escape(selected.id)}"] .gallery-card__button`,
            );
            if (cardBtn) {
              cardBtn.focus({ preventScroll: true });
            } else {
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
          onOpenChatEdit={onOpenChatEdit}
          onNotify={onNotify}
          onPrevious={
            previousImage ? () => selectImage(previousImage.id) : null
          }
          onNext={nextImage ? () => selectImage(nextImage.id) : null}
          position={selectedIndex + 1}
          total={visibleImages.length}
        />
      )}
    </div>
  );
}

export const GalleryView = memo(GalleryViewComponent);
