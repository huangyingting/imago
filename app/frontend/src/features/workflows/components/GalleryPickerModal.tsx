import { Check, Heart, LoaderCircle, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { Modal } from "../../../components/Modal";
import { SegmentedControl } from "../../../components/SegmentedControl";
import { Tooltip } from "../../../components/Tooltip";
import {
  Badge,
  Button,
  EmptyState,
  IconButton,
  Notice,
  SearchInput,
} from "../../../components/ui";
import { type MessageKey, useI18n } from "../../../i18n";
import { api, errorMessage } from "../../../lib/api";
import { fileName } from "../../../lib/format";
import { thumbnailUrl } from "../../../lib/images";
import type {
  IdentityReference,
  ImageOrigin,
  ImageRecord,
} from "../../../types/api";

type PickerOrigin = "all" | ImageOrigin;

const PICKER_ORIGINS: ReadonlyArray<{ id: PickerOrigin; label: MessageKey }> = [
  { id: "all", label: "All" },
  { id: "job", label: "Studio" },
  { id: "idle", label: "Idle" },
  { id: "source", label: "Source" },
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
      className="workflow-gallery-picker"
    >
      <div className="gallery-picker__toolbar">
        <SearchInput
          className="gallery-picker__search"
          iconSize={15}
          value={query}
          onChange={setQuery}
          placeholder={t("Search gallery images…")}
          ariaLabel={t("Search gallery images…")}
          clearLabel={t("Clear")}
        />
        <div className="gallery-picker__filters">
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

      <div className="gallery-picker__stage">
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
              className={`gallery-picker__grid ${loading ? "is-loading" : ""}`.trim()}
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
                    <button
                      type="button"
                      className={`media-thumb-btn workflow-gallery-picker__card ${
                        isSelected ? "is-selected" : ""
                      } ${isCapped ? "is-capped" : ""}`.trim()}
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
                        className="media-cover workflow-gallery-picker__img"
                        src={thumbnailUrl(image, 256)}
                        alt={name}
                        loading="lazy"
                      />
                      {image.favorite && (
                        <span
                          className="workflow-gallery-picker__fav"
                          aria-hidden="true"
                        >
                          <Heart size={11} />
                        </span>
                      )}
                      {isSelected && (
                        <Badge className="workflow-gallery-picker__check">
                          {multiple ? selectedIdx + 1 : <Check size={12} />}
                        </Badge>
                      )}
                      <span
                        className="media-card__overlay workflow-gallery-picker__meta"
                        aria-hidden="true"
                      >
                        <span className="u-truncate">{name}</span>
                        <span className="workflow-gallery-picker__dims">
                          {dims}
                        </span>
                      </span>
                    </button>
                  </Tooltip>
                );
              })}
            </div>
            {nextCursor && (
              <div className="gallery-picker__more">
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

      <footer className="gallery-picker__footer">
        <div className="gallery-picker__selection">
          <Badge
            tone={selectedItems.length > 0 ? "accent" : "neutral"}
            mono
          >
            {selectedItems.length} / {effectiveMax}
          </Badge>
          {selectedItems.length > 0 && (
            <>
              <div className="gallery-picker__picked">
                {previewItems.map((item) => {
                  const name = fileName(item.path);
                  return (
                    <Tooltip
                      key={item.id}
                      label={t("Deselect {path}", { path: name })}
                      placement="top"
                    >
                      <button
                        type="button"
                        className="media-thumb-btn gallery-picker__picked-item"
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
                          className="gallery-picker__picked-remove"
                          aria-hidden="true"
                        >
                          <X size={12} />
                        </span>
                      </button>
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

        <div className="gallery-picker__actions">
          <Button variant="secondary" onClick={onClose} disabled={importing}>
            {t("Cancel")}
          </Button>
          <Button
            variant="primary"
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
