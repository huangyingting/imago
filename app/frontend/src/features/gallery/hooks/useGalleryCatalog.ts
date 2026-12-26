import {
  type Dispatch,
  type RefObject,
  type SetStateAction,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";

import type { NotificationInput } from "../../../hooks/useNotifications";
import type { Locale, Translate } from "../../../i18n";
import { ApiError, api, errorMessage, isAbortError } from "../../../lib/api";
import {
  adjacentImageAfterDelete,
  cursorAfterDelete,
  mergeImages,
  refreshHead,
} from "../../../lib/gallery";
import type { ImageOrigin, ImageRecord } from "../../../types/api";
import type { GalleryFocus, GalleryUpdate } from "../../../views/GalleryView";

export interface UseGalleryCatalogOptions {
  locale: Locale;
  t: Translate;
  debouncedQuery: string;
  activeOrigin: ImageOrigin | undefined;
  favoritesOnly: boolean;
  filterKey: string;
  update: GalleryUpdate;
  onUpdateHandled?: (token: number) => void;
  focus: GalleryFocus | null;
  onFocusHandled?: (token: number) => void;
  selectedIdRef: RefObject<string | null>;
  setSelectedId: Dispatch<SetStateAction<string | null>>;
  selectImage: (id: string | null) => void;
  selectedIdsRef: RefObject<ReadonlySet<string>>;
  replaceSelection: (ids: Iterable<string>) => void;
  setMaxBulkIds: Dispatch<SetStateAction<number>>;
  onNotify: (input: NotificationInput) => void;
}

/**
 * Owns gallery cursor paging, live SSE head refresh & deletion reconciliation,
 * infinite scroll sentinel observation, optimistic favorites, and focus lookup.
 */
export function useGalleryCatalog({
  locale,
  t,
  debouncedQuery,
  activeOrigin,
  favoritesOnly,
  filterKey,
  update,
  onUpdateHandled,
  focus,
  onFocusHandled,
  selectedIdRef,
  setSelectedId,
  selectImage,
  selectedIdsRef,
  replaceSelection,
  setMaxBulkIds,
  onNotify,
}: UseGalleryCatalogOptions) {
  const localeRef = useRef(locale);
  localeRef.current = locale;
  const [images, setImages] = useState<ImageRecord[]>([]);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [total, setTotal] = useState<number | null>(null);
  const [favoriteCount, setFavoriteCount] = useState<number | null>(null);
  const [favoritePendingIds, setFavoritePendingIds] =
    useState<ReadonlySet<string>>(() => new Set());
  const [windowReplacement, setWindowReplacement] = useState(0);
  const [gridBreakId, setGridBreakId] = useState<string | null>(null);

  const controllerRef = useRef<AbortController | null>(null);
  const handledFocusRef = useRef<number | null>(null);
  const handledUpdateRef = useRef(0);
  const initialUpdateRef = useRef(update);
  const imagesRef = useRef<ImageRecord[]>(images);
  imagesRef.current = images;
  const favoritesOnlyRef = useRef(favoritesOnly);
  favoritesOnlyRef.current = favoritesOnly;
  const favoritePendingRef = useRef<ReadonlySet<string>>(favoritePendingIds);
  favoritePendingRef.current = favoritePendingIds;
  const nextCursorRef = useRef<string | null>(nextCursor);
  nextCursorRef.current = nextCursor;
  const headRef = useRef<ReadonlyMap<string, string>>(new Map());
  const inFlightRef = useRef(false);
  const pendingHeadRefreshRef = useRef<{
    token: number;
    preserveTail: boolean;
  } | null>(null);
  const drainPendingRefreshRef = useRef<(() => void) | null>(null);
  const sentinelRef = useRef<HTMLDivElement | null>(null);
  const observerRef = useRef<IntersectionObserver | null>(null);
  const appliedFilterRef = useRef(filterKey);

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
    [selectImage, selectedIdRef],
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
        const response = await api.images(50, cursor, controller.signal, {
          query: debouncedQuery || undefined,
          origin: activeOrigin,
          favorite: favoritesOnly || undefined,
        });
        if (controller.signal.aborted || controllerRef.current !== controller) {
          return false;
        }
        const continuity = headRef.current;
        const currentIds = new Set(imagesRef.current.map((image) => image.id));
        const freshImages = response.images.filter(
          (image) => !currentIds.has(image.id),
        );
        const insertFreshHead =
          replace &&
          keepTail &&
          imagesRef.current.length > 0 &&
          freshImages.length > 0 &&
          freshImages.length < response.images.length;
        const previousHeadId = imagesRef.current[0]?.id ?? null;
        const preserveVisibleRows =
          insertFreshHead &&
          previousHeadId !== null &&
          (document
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
    [
      activeOrigin,
      debouncedQuery,
      favoritesOnly,
      selectImage,
      selectedIdRef,
      setMaxBulkIds,
    ],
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
    if (!update.pending || update.token <= handledUpdateRef.current) {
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
          [...selectedIdsRef.current].filter(
            (imageId) => !deleted.has(imageId),
          ),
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
    selectedIdRef,
    selectedIdsRef,
    setSelectedId,
    update.deletedIds,
    update.pending,
    update.preserveTail,
    update.token,
  ]);

  useEffect(() => {
    if (!focus || loading || handledFocusRef.current === focus.token) {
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
          description: missing
            ? undefined
            : errorMessage(cause, localeRef.current),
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
          void fetchPage(cursor, false).then(() =>
            drainPendingRefreshRef.current?.(),
          );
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
      void fetchPage(nextCursor, false).then(() =>
        drainPendingRefreshRef.current?.(),
      );
    }
  }, [canLoadMore, fetchPage, images.length, nextCursor]);

  const handleDeleted = useCallback(
    (image: ImageRecord) => {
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
    },
    [selectImage],
  );

  return {
    images,
    nextCursor,
    loading,
    loadingMore,
    error,
    total,
    favoriteCount,
    favoritePendingIds,
    windowReplacement,
    gridBreakId,
    attachSentinel,
    fetchPage,
    removeImages,
    handleToggleFavorite,
    handleDeleted,
  };
}
