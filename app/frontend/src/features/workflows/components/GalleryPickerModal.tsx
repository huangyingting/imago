import { Check, LoaderCircle } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import { Modal } from "../../../components/Modal";
import { Tooltip } from "../../../components/Tooltip";
import { EmptyState, Notice, SearchInput } from "../../../components/ui";
import { useI18n } from "../../../i18n";
import { api, errorMessage } from "../../../lib/api";
import { fileName } from "../../../lib/format";
import { thumbnailUrl } from "../../../lib/images";
import type { IdentityReference, ImageRecord } from "../../../types/api";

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
  const [images, setImages] = useState<ImageRecord[]>([]);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [importing, setImporting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);

  useEffect(() => {
    if (!open) return;
    setSelectedIds([]);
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
        });
        if (signal?.aborted) return;
        setImages((prev) => (replace ? res.images : [...prev, ...res.images]));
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
    [debouncedQuery],
  );

  // The current search's controller: "Load more" pages share it, so a new
  // search aborts them instead of appending the old search's results.
  const searchController = useRef<AbortController | null>(null);
  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    searchController.current = controller;
    void fetchImages(null, true, controller.signal);
    return () => controller.abort();
  }, [open, fetchImages]);

  if (!open) return null;

  const toggleSelect = (imageId: string) => {
    setSelectedIds((prev) => {
      if (prev.includes(imageId)) {
        return prev.filter((id) => id !== imageId);
      }
      if (!multiple || maxSelect <= 1) {
        return [imageId];
      }
      if (prev.length >= maxSelect) {
        return prev;
      }
      return [...prev, imageId];
    });
  };

  const handleConfirm = async () => {
    if (selectedIds.length === 0) return;
    if (onSelectImages) {
      const byId = new Map(images.map((item) => [item.id, item]));
      const chosen = selectedIds
        .map((id) => byId.get(id))
        .filter((item): item is ImageRecord => Boolean(item));
      if (chosen.length === 0) return;
      onSelectImages(chosen);
      onClose();
      return;
    }
    setImporting(true);
    setError(null);
    try {
      const response = await api.importCatalogImagesAsReferences({
        image_ids: selectedIds,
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

  return (
    <Modal
      title={`${t("Pick from Gallery")} · ${slotTitle}`}
      description={multiple
        ? t("Select up to {max} images directly from your gallery.", {
            max: maxSelect,
          })
        : t("Select a gallery image to bind to this slot.")}
      onClose={onClose}
      closeLabel={t("Close")}
      closeDisabled={importing}
      size="xl"
      className="workflow-gallery-picker"
    >

        <div className="surface-row surface-row--wrap gap-2.5">
          <SearchInput
            className="flex-[1_1_240px]"
            iconSize={15}
            value={query}
            onChange={setQuery}
            placeholder={t("Search gallery images…")}
            ariaLabel={t("Search gallery images…")}
            clearLabel={t("Clear")}
          />
          <span className="u-mono-meta whitespace-nowrap">
            {selectedIds.length} / {multiple ? maxSelect : 1}
          </span>
        </div>

        {error && (
          <Notice tone="danger" compact role="alert">
            {error}
          </Notice>
        )}

        <div className="min-h-[220px] max-h-[52vh] overflow-y-auto flex flex-col gap-3">
          {loading && images.length === 0 ? (
            <EmptyState as="div" compact description={t("Loading gallery images…")} />
          ) : images.length === 0 ? (
            <EmptyState as="div" compact description={t("No gallery images found.")} />
          ) : (
            <>
              <div className="grid grid-cols-[repeat(auto-fill,minmax(124px,1fr))] gap-2.5">
                {images.map((image) => {
                  const selectedIdx = selectedIds.indexOf(image.id);
                  const isSelected = selectedIdx !== -1;
                  return (
                    <Tooltip key={image.id} label={fileName(image.path)} placement="top">
                      <button
                        type="button"
                        className={`workflow-gallery-picker__card relative aspect-square p-0 rounded-sm overflow-hidden cursor-pointer border-2 bg-surface-2 ${isSelected ? "is-selected border-accent" : "border-transparent"}`}
                        onClick={() => toggleSelect(image.id)}
                        aria-pressed={isSelected}
                      >
                        <img
                          className="media-cover"
                          src={thumbnailUrl(image, 256)}
                          alt={fileName(image.path)}
                          loading="lazy"
                        />
                        {isSelected && (
                          <span className="badge top-1.5 right-1.5 absolute gap-[3px] min-h-0 py-0.5 px-1.5 border-transparent bg-accent-fill text-accent-contrast">
                            {multiple ? selectedIdx + 1 : <Check size={12} />}
                          </span>
                        )}
                      </button>
                    </Tooltip>
                  );
                })}
              </div>
              {nextCursor && (
                <div className="flex justify-center pt-1 px-0 pb-2">
                  <button
                    type="button"
                    className="button button--secondary button--small"
                    disabled={loadingMore}
                    onClick={() => void fetchImages(nextCursor, false, searchController.current?.signal)}
                  >
                    {loadingMore ? t("Loading…") : t("Load more")}
                  </button>
                </div>
              )}
            </>
          )}
        </div>

        <footer className="flex justify-end gap-2 pt-3 border-t border-t-line">
          <button
            type="button"
            className="button button--secondary"
            onClick={onClose}
            disabled={importing}
          >
            {t("Cancel")}
          </button>
          <button
            type="button"
            className="button button--primary"
            disabled={selectedIds.length === 0 || importing}
            onClick={() => void handleConfirm()}
          >
            {importing && (
              <LoaderCircle size={14} className="spin" aria-hidden="true" />
            )}
            <span>
              {importing
                ? t("Importing…")
                : t("Use {count} selected", { count: selectedIds.length })}
            </span>
          </button>
        </footer>
    </Modal>
  );
}
