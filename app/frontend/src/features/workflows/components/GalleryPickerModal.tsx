import { Check, Heart, LoaderCircle, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import {
  Badge,
  Button,
  EmptyState,
  IconButton,
  MediaThumb,
  Modal,
  Notice,
  SearchInput,
  SegmentedControl,
  Tooltip,
} from "../../../ui";
import { type MessageKey, useI18n } from "../../../i18n";
import { api, errorMessage } from "../../../lib/api";
import { fileName } from "../../../lib/format";
import { thumbnailUrl } from "../../../lib/images";
import type {
  IdentityReference,
  ImageOrigin,
  ImageRecord,
} from "../../../types/api";
import { GALLERY_ORIGINS } from "../../../lib/imageOrigins";

type PickerOrigin = "all" | ImageOrigin;

const PICKER_ORIGINS: ReadonlyArray<{ id: PickerOrigin; label: MessageKey }> = [
  { id: "all", label: "All" },
  ...GALLERY_ORIGINS.map(({ id, label }) => ({ id, label })),
];

const MAX_PICKED_PREVIEW = 5;

interface GalleryPickerModalProps {
  open: boolean;
  kind: "source" | "identity" | "mask";
  multiple: boolean;
  maxSelect: number;
  slotTitle: string;
  onClose: () => void;
  onImported: (references: IdentityReference[]) => void;
  onSelectImages?: (images: ImageRecord[]) => void;
}

export function GalleryPickerModal({
  open,
  kind,
  multiple,
  maxSelect,
  slotTitle,
  onClose,
  onImported,
  onSelectImages,
}: GalleryPickerModalProps) {
  const { locale, t } = useI18n();
  const [query, setQuery] = useState("");
  const [debouncedQuery, setDebouncedQuery] = useState("");
  const [origin, setOrigin] = useState<PickerOrigin>("all");
  const [favoritesOnly, setFavoritesOnly] = useState(false);
  const [images, setImages] = useState<ImageRecord[]>([]);
  const [total, setTotal] = useState<number | null>(null);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [importing, setImporting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedItems, setSelectedItems] = useState<ImageRecord[]>([]);

  const effectiveMax = multiple ? Math.max(1, maxSelect) : 1;

  useEffect(() => {
    if (!open) return;
    setQuery("");
    setDebouncedQuery("");
    setOrigin("all");
    setFavoritesOnly(false);
    setSelectedItems([]);
    setError(null);
  }, [open, slotTitle]);

  useEffect(() => {
    const timer = window.setTimeout(() => setDebouncedQuery(query.trim()), 200);
    return () => window.clearTimeout(timer);
  }, [query]);

  const fetchImages = useCallback(
    async (cursor: string | null, replace: boolean, signal?: AbortSignal) => {
      if (replace) {
        setLoading(true);
      } else {
        setLoadingMore(true);
      }
      setError(null);
      try {
        const res = await api.images(36, cursor, signal, {
          query: debouncedQuery || undefined,
          origin: origin === "all" ? undefined : origin,
          favorite: favoritesOnly || undefined,
        });
        if (signal?.aborted) return;
        setImages((prev) => (replace ? res.images : [...prev, ...res.images]));
        setTotal(typeof res.total === "number" ? res.total : null);
        setNextCursor(res.next_cursor);
      } catch (err) {
        if (signal?.aborted) return;
        setError(errorMessage(err, locale));
      } finally {
        if (!signal?.aborted) {
          setLoading(false);
          setLoadingMore(false);
        }
      }
    },
    [debouncedQuery, favoritesOnly, locale, origin],
  );

  // The current search's controller: "Load more" pages share it, so a new
  // search or filter change aborts them instead of appending stale results.
  const searchController = useRef<AbortController | null>(null);
  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    searchController.current = controller;
    void fetchImages(null, true, controller.signal);
    return () => controller.abort();
  }, [open, fetchImages]);

  const selectedIndexById = useMemo(() => {
    const map = new Map<string, number>();
    selectedItems.forEach((item, index) => map.set(item.id, index));
    return map;
  }, [selectedItems]);

  if (!open) return null;

  const hasActiveFilters =
    query.trim().length > 0 || origin !== "all" || favoritesOnly;
  const atSelectionCap = multiple && selectedItems.length >= effectiveMax;

  const clearFilters = () => {
    setQuery("");
    setDebouncedQuery("");
    setOrigin("all");
    setFavoritesOnly(false);
  };

  const toggleSelect = (image: ImageRecord) => {
    setSelectedItems((prev) => {
      if (prev.some((item) => item.id === image.id)) {
        return prev.filter((item) => item.id !== image.id);
      }
      if (!multiple || effectiveMax <= 1) {
        return [image];
      }
      if (prev.length >= effectiveMax) {
        return prev;
      }
      return [...prev, image];
    });
  };

  const confirmSelection = async (chosen: ImageRecord[]) => {
    if (chosen.length === 0 || importing) return;
    if (onSelectImages) {
      onSelectImages(chosen);
      onClose();
      return;
    }
    setImporting(true);
    setError(null);
    try {
      const response = await api.importCatalogImagesAsReferences({
        image_ids: chosen.map((item) => item.id),
        kind,
      });
      if (response.references.length === 0) {
        setError(t("Selected images are no longer available in the gallery."));
        return;
      }
      onImported(response.references);
      onClose();
    } catch (err) {
      setError(errorMessage(err, locale));
    } finally {
      setImporting(false);
    }
  };

  const handleConfirm = () => confirmSelection(selectedItems);

  const previewItems = selectedItems.slice(0, MAX_PICKED_PREVIEW);
  const hiddenPickedCount = selectedItems.length - previewItems.length;

  return (
    <Modal
      title={`${t("Pick from Gallery")} · ${slotTitle}`}
      description={
        multiple
          ? t("Select up to {max} images directly from your gallery.", {
              max: effectiveMax,
            })
          : t("Select a gallery image to bind to this slot.")
      }
      onClose={onClose}
      closeLabel={t("Close")}
      closeDisabled={importing}
      size="xl"
      className="workflow-gallery-picker w-[min(1040px,94vw)] h-[min(82dvh,780px)] max-h-[calc(100dvh-28px)] max-tablet:w-full max-tablet:h-[min(88dvh,720px)] max-mobile:h-[calc(100dvh-20px)]"
      headerClassName="px-[18px] py-[13px] max-mobile:px-3.5 max-mobile:py-3"
      contentClassName="flex flex-col overflow-hidden"
    >
      <div className="flex flex-none flex-wrap items-center gap-2.5 border-b border-line bg-surface px-[18px] py-2.5 max-tablet:gap-2 max-tablet:px-3.5">
        <SearchInput
          className="min-w-0 flex-[1_1_220px] max-tablet:basis-full"
          iconSize={15}
          value={query}
          onChange={setQuery}
          placeholder={t("Search gallery images…")}
          ariaLabel={t("Search gallery images…")}
          clearLabel={t("Clear")}
        />
        <div className="gallery-picker__filters flex flex-none flex-wrap items-center gap-2 max-tablet:w-full max-tablet:justify-between">
          <SegmentedControl
            className="segmented--tight"
            options={PICKER_ORIGINS.map((item) => ({
              id: item.id,
              label: t(item.label),
            }))}
            value={origin}
            onChange={setOrigin}
            ariaLabel={t("Filter gallery by origin")}
          />
          <IconButton
            size="sm"
            label={t("Show saved images only")}
            tooltip={
              favoritesOnly
                ? t("Show the whole library")
                : t("Show saved images")
            }
            active={favoritesOnly}
            aria-pressed={favoritesOnly}
            onClick={() => setFavoritesOnly((prev) => !prev)}
          >
            <Heart size={15} aria-hidden="true" />
          </IconButton>
          {total !== null && (
            <Badge tone="neutral" mono>
              {total.toLocaleString(locale)}
            </Badge>
          )}
        </div>
      </div>

      <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto overscroll-contain bg-canvas px-[18px] py-3.5 max-tablet:px-3.5 max-tablet:py-3">
        {error && (
          <Notice tone="danger" compact role="alert">
            {error}
          </Notice>
        )}

        {loading && images.length === 0 ? (
          <EmptyState
            as="div"
            compact
            description={t("Loading gallery images…")}
          >
            <LoaderCircle className="spin" size={18} aria-hidden="true" />
          </EmptyState>
        ) : images.length === 0 ? (
          <EmptyState as="div" compact description={t("No gallery images found.")}>
            {hasActiveFilters && (
              <Button variant="secondary" size="small" onClick={clearFilters}>
                {t("Clear filters")}
              </Button>
            )}
          </EmptyState>
        ) : (
          <>
            <div
              className={`grid grid-cols-[repeat(auto-fill,minmax(144px,1fr))] gap-2.5 transition-opacity duration-150 ease-standard max-tablet:grid-cols-[repeat(auto-fill,minmax(118px,1fr))] max-tablet:gap-2 max-mobile:grid-cols-[repeat(auto-fill,minmax(104px,1fr))] ${loading ? "pointer-events-none opacity-55" : ""}`.trim()}
            >
              {images.map((image) => {
                const selectedIdx = selectedIndexById.get(image.id) ?? -1;
                const isSelected = selectedIdx !== -1;
                const isCapped = atSelectionCap && !isSelected;
                const name = fileName(image.path);
                const dims = `${image.width}×${image.height}`;
                return (
                  <Tooltip
                    key={image.id}
                    label={`${name} · ${dims}`}
                    placement="top"
                  >
                    <MediaThumb
                      selected={isSelected}
                      className={`workflow-gallery-picker__card group relative aspect-square border-2 bg-surface-2 ${isSelected ? "border-accent ring-2 ring-accent-soft" : "border-line hover:enabled:border-line-strong"} ${isCapped ? "opacity-48" : ""}`.trim()}
                      onClick={() => toggleSelect(image)}
                      onDoubleClick={
                        !multiple
                          ? () => {
                              setSelectedItems([image]);
                              void confirmSelection([image]);
                            }
                          : undefined
                      }
                      aria-pressed={isSelected}
                    >
                      <img
                        className="media-cover transition-transform duration-300 ease-expo group-hover:scale-[1.03]"
                        src={thumbnailUrl(image, 256)}
                        alt={name}
                        loading="lazy"
                      />
                      {image.favorite && (
                        <span
                          className="pointer-events-none absolute top-1.5 left-1.5 grid h-5 w-5 place-items-center rounded-full bg-media-control text-hot"
                          aria-hidden="true"
                        >
                          <Heart size={11} fill="currentColor" />
                        </span>
                      )}
                      {isSelected && (
                        <Badge className="absolute top-1.5 right-1.5 min-h-[22px] min-w-[22px] border-transparent bg-accent-fill px-1.5 text-accent-contrast shadow-sm">
                          {multiple ? selectedIdx + 1 : <Check size={12} />}
                        </Badge>
                      )}
                      <span
                        className="media-card__overlay pointer-events-none absolute flex items-baseline justify-between gap-1.5 px-2 pt-5 pb-1.5 text-2xs text-media-ink group-hover:translate-y-0 group-hover:opacity-100 group-focus-visible:translate-y-0 group-focus-visible:opacity-100"
                        aria-hidden="true"
                      >
                        <span className="u-truncate">{name}</span>
                        <span className="flex-none font-mono opacity-85">
                          {dims}
                        </span>
                      </span>
                    </MediaThumb>
                  </Tooltip>
                );
              })}
            </div>
            {nextCursor && (
              <div className="flex items-center justify-center gap-2.5 pt-1 pb-1.5">
                {total !== null && (
                  <span className="u-mono-meta">
                    {images.length.toLocaleString(locale)} /{" "}
                    {total.toLocaleString(locale)}
                  </span>
                )}
                <Button
                  variant="secondary"
                  size="small"
                  busy={loadingMore}
                  disabled={loadingMore}
                  onClick={() =>
                    void fetchImages(
                      nextCursor,
                      false,
                      searchController.current?.signal,
                    )
                  }
                >
                  {loadingMore ? t("Loading…") : t("Load more")}
                </Button>
              </div>
            )}
          </>
        )}
      </div>

      <footer className="flex flex-none flex-wrap items-center justify-between gap-3 border-t border-line bg-surface px-[18px] py-3 max-tablet:px-3.5 max-tablet:py-2.5">
        <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
          <Badge
            tone={selectedItems.length > 0 ? "accent" : "neutral"}
            mono
          >
            {selectedItems.length} / {effectiveMax}
          </Badge>
          {selectedItems.length > 0 && (
            <>
              <div className="flex min-w-0 items-center gap-[5px]">
                {previewItems.map((item) => {
                  const name = fileName(item.path);
                  return (
                    <Tooltip
                      key={item.id}
                      label={t("Deselect {path}", { path: name })}
                      placement="top"
                    >
                      <MediaThumb
                        className="gallery-picker__picked-item group relative h-[30px] w-[30px] flex-none rounded-xs"
                        onClick={() => toggleSelect(item)}
                        disabled={importing}
                        aria-label={t("Deselect {path}", { path: name })}
                      >
                        <img
                          className="media-cover"
                          src={thumbnailUrl(item, 128)}
                          alt=""
                        />
                        <span
                          className="absolute inset-0 grid place-items-center bg-media-overlay text-media-ink opacity-0 transition-opacity duration-150 ease-standard group-hover:opacity-100 group-focus-visible:opacity-100"
                          aria-hidden="true"
                        >
                          <X size={12} />
                        </span>
                      </MediaThumb>
                    </Tooltip>
                  );
                })}
                {hiddenPickedCount > 0 && (
                  <Badge tone="neutral" mono>
                    +{hiddenPickedCount}
                  </Badge>
                )}
              </div>
              <Button
                variant="text"
                size="small"
                disabled={importing}
                onClick={() => setSelectedItems([])}
              >
                {t("Clear selection")}
              </Button>
            </>
          )}
        </div>

        <div className="gallery-picker__actions ml-auto flex flex-none items-center gap-2 max-mobile:ml-0 max-mobile:grid max-mobile:w-full max-mobile:grid-cols-2">
          <Button
            variant="secondary"
            className="max-mobile:w-full"
            onClick={onClose}
            disabled={importing}
          >
            {t("Cancel")}
          </Button>
          <Button
            variant="primary"
            className="max-mobile:w-full"
            busy={importing}
            disabled={selectedItems.length === 0}
            onClick={() => void handleConfirm()}
          >
            <span>
              {importing
                ? t("Importing…")
                : t("Use {count} selected", { count: selectedItems.length })}
            </span>
          </Button>
        </div>
      </footer>
    </Modal>
  );
}
