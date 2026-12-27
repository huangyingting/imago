import { CircleAlert } from "lucide-react";
import {
  type KeyboardEvent,
  memo,
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";

import { ImageDetailDrawer } from "../components/LazyImageDetailDrawer";
import { Button, Notice } from "../components/ui";
import { GalleryGridStage } from "../features/gallery/components/GalleryGridStage";
import { GallerySelectionBar } from "../features/gallery/components/GallerySelectionBar";
import { GalleryToolbar } from "../features/gallery/components/GalleryToolbar";
import { TrashDialog } from "../features/gallery/components/TrashDialog";
import {
  ASPECT_KEY,
  DENSITIES,
  DENSITY_KEY,
  SEARCH_DEBOUNCE_MS,
  SORT_KEY,
  initialAspect,
  initialDensity,
  initialSort,
  sortGalleryImages,
  type GalleryAspect,
  type GalleryDensity,
  type GalleryOrigin,
  type GallerySort,
} from "../features/gallery/domain";
import { useGalleryCatalog } from "../features/gallery/hooks/useGalleryCatalog";
import { useGallerySelection } from "../features/gallery/hooks/useGallerySelection";
import { useGalleryWindow } from "../features/gallery/hooks/useGalleryWindow";
import { useJustifiedGalleryWindow } from "../features/gallery/hooks/useJustifiedGalleryWindow";
import type { NotificationInput } from "../hooks/useNotifications";
import type { RouteParamPatch, RouteParams } from "../hooks/useViewNavigation";
import { useI18n } from "../i18n";
import { api, errorMessage } from "../lib/api";
import { downloadBlob } from "../lib/download";
import type { GenerationRemix } from "../lib/generation";
import { previewSource } from "../lib/images";
import { isEditableTarget } from "../lib/keyboard";
import { writeStored } from "../lib/storage";
import type { ImageRecord } from "../types/api";
import type { GalleryFocus, GalleryUpdate } from "../types/workspace";
import { isGalleryOrigin } from "../lib/imageOrigins";

export type { GalleryFocus, GalleryUpdate };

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
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [keyboardDeleteId, setKeyboardDeleteId] = useState<string | null>(null);
  const [density, setDensity] = useState<GalleryDensity>(initialDensity);
  const [aspectMode, setAspectMode] = useState<GalleryAspect>(initialAspect);
  const [sortOrder, setSortOrder] = useState<GallerySort>(initialSort);
  const [query, setQuery] = useState(() => routeParams?.q ?? "");
  const searchRef = useRef<HTMLInputElement>(null);
  const [debouncedQuery, setDebouncedQuery] = useState(() =>
    (routeParams?.q ?? "").trim(),
  );
  const [origin, setOrigin] = useState<GalleryOrigin>(() => {
    const param = routeParams?.origin;
    return isGalleryOrigin(param) ? param : "all";
  });
  const [favoritesOnly, setFavoritesOnly] = useState(
    () => routeParams?.fav === "1",
  );
  // How many images one bulk request may name; every listed page reports it,
  // and nothing can be selected before the first one arrives.
  const [maxBulkIds, setMaxBulkIds] = useState(Number.POSITIVE_INFINITY);
  const [trashOpen, setTrashOpen] = useState(false);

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

  const selectedIdRef = useRef<string | null>(selectedId);
  selectedIdRef.current = selectedId;
  const activeRef = useRef(active);
  activeRef.current = active;
  const onUpdateRouteParamsRef = useRef(onUpdateRouteParams);
  onUpdateRouteParamsRef.current = onUpdateRouteParams;

  const setSelectedImageState = useCallback((id: string | null) => {
    selectedIdRef.current = id;
    setSelectedId(id);
  }, []);

  const selectImage = useCallback(
    (id: string | null) => {
      const wasOpen = selectedIdRef.current !== null;
      setSelectedImageState(id);
      if (!activeRef.current || !onUpdateRouteParamsRef.current) {
        return;
      }
      if (id) {
        onUpdateRouteParamsRef.current({ img: id }, { replace: wasOpen });
      } else {
        onUpdateRouteParamsRef.current({ img: null }, { replace: true });
      }
    },
    [setSelectedImageState],
  );
  const selectImageRecord = useCallback(
    (image: ImageRecord) => selectImage(image.id),
    [selectImage],
  );

  const activeOrigin = origin === "all" ? undefined : origin;
  const filterKey = `${activeOrigin ?? ""}\0${debouncedQuery}\0${favoritesOnly ? "1" : ""}`;
  const filtersActive = Boolean(
    debouncedQuery || activeOrigin || favoritesOnly,
  );

  const {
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
  } = useGalleryCatalog({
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
  });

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
    [
      anchorRef,
      maxBulkIds,
      notifySelectionLimit,
      selectedIdsRef,
      setSelectedIds,
    ],
  );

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

  useEffect(() => {
    if (!active) {
      return;
    }
    const handleEscape = (event: globalThis.KeyboardEvent) => {
      if (
        event.key !== "Escape" ||
        event.defaultPrevented ||
        isEditableTarget(event.target) ||
        document.querySelector('[role="dialog"][aria-modal="true"]')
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
    const remaining = [...selectedIdsRef.current].filter((id) =>
      loaded.has(id),
    );
    if (remaining.length !== selectedIdsRef.current.size) {
      replaceSelection(remaining);
    }
    if (anchorRef.current && !loaded.has(anchorRef.current)) {
      anchorRef.current = null;
    }
  }, [anchorRef, images, replaceSelection, selectedIdsRef]);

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

  const changeDensity = (next: GalleryDensity) => {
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
                  ? "Moved {count} image to the trash"
                  : "Moved {count} images to the trash",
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
    [
      aspectMode,
      justifiedWindowing,
      requestBulkDelete,
      selectImage,
      selectedIdsRef,
      selectionModeRef,
      windowing,
    ],
  );

  return (
    <div className="view gallery-view relative max-w-none pb-6" aria-busy={loading}>
      <h1 className="sr-only">{t("Gallery")}</h1>
      <GalleryToolbar
        searchRef={searchRef}
        query={query}
        onQueryChange={setQuery}
        onClearQuery={() => {
          setQuery("");
          setDebouncedQuery("");
        }}
        origin={origin}
        onOriginChange={setOrigin}
        total={total}
        loadedCount={images.length}
        hasNextCursor={Boolean(nextCursor)}
        sortOrder={sortOrder}
        onSortChange={changeSort}
        aspectMode={aspectMode}
        onAspectChange={changeAspect}
        density={density}
        onDensityChange={changeDensity}
        favoritesOnly={favoritesOnly}
        favoriteCount={favoriteCount}
        onToggleFavoritesOnly={() => setFavoritesOnly((current) => !current)}
        selectionMode={selectionMode}
        selectionModeButtonRef={selectionModeButtonRef}
        onToggleSelectionMode={() =>
          selectionMode ? exitSelection() : setSelectionMode(true)
        }
        loading={loading}
        onRefresh={() => void fetchPage(null, true)}
        onOpenTrash={() => setTrashOpen(true)}
      />
      {trashOpen && (
        <TrashDialog
          onClose={() => setTrashOpen(false)}
          onRestored={() => void fetchPage(null, true)}
          onNotify={onNotify}
        />
      )}

      {selectionMode && (
        <GallerySelectionBar
          selectedCount={selectedIds.size}
          loadedCount={images.length}
          maxBulkIds={maxBulkIds}
          confirmBulkDelete={confirmBulkDelete}
          bulkBusy={bulkBusy}
          bulkDeleteQuestionId={bulkDeleteQuestionId}
          bulkDeleteKeepRef={bulkDeleteKeepRef}
          bulkDeleteTriggerRef={bulkDeleteTriggerRef}
          onSelectLoaded={() => {
            replaceSelection(images.map((image) => image.id));
            if (images.length > maxBulkIds) {
              notifySelectionLimit();
            }
          }}
          onClearSelection={() => replaceSelection([])}
          onCancelBulkDelete={cancelBulkDelete}
          onConfirmBulkDelete={() => void handleBulkDelete()}
          onRequestBulkDelete={requestBulkDelete}
          onBulkDownload={() => void handleBulkDownload()}
          onSendToWorkflow={
            onSendToWorkflow
              ? () => {
                  const ids = [...selectedIds];
                  if (ids.length === 0) return;
                  exitSelection();
                  onSendToWorkflow(ids);
                }
              : undefined
          }
        />
      )}

      {Boolean(error) && images.length > 0 && (
        <Notice
          tone="warning"
          icon={<CircleAlert size={17} aria-hidden="true" />}
          action={
            <Button
              variant="text"
              onClick={() => void fetchPage(null, true)}
            >
              {t("Retry")}
            </Button>
          }
        >
          <span>
            {t("The gallery may be incomplete. {error}", {
              error: errorMessage(error, locale),
            })}
          </span>
        </Notice>
      )}

      <GalleryGridStage
        loading={loading}
        loadingMore={loadingMore}
        error={error}
        imagesCount={images.length}
        visibleImages={visibleImages}
        nextCursor={nextCursor}
        density={density}
        aspectMode={aspectMode}
        sizes={sizes}
        selectionMode={selectionMode}
        selectedIds={selectedIds}
        favoritePendingIds={favoritePendingIds}
        favoritesOnly={favoritesOnly}
        filtersActive={filtersActive}
        windowing={windowing}
        justifiedWindowing={justifiedWindowing}
        attachSentinel={attachSentinel}
        onGridKeyDown={handleGridKeyDown}
        onCardActivate={handleCardActivate}
        onQuickSelect={handleQuickSelect}
        onOpenChatEdit={onOpenChatEdit}
        onToggleFavorite={handleToggleFavorite}
        onRetry={() => void fetchPage(null, true)}
        onClearFilters={clearFilters}
      />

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
