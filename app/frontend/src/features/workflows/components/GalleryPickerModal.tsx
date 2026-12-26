import { Check, LoaderCircle, Search } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import { Modal } from "../../../components/Modal";
import { Tooltip } from "../../../components/Tooltip";
import { EmptyState, Notice } from "../../../components/ui";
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

        <div className="surface-row surface-row--wrap workflow-gallery-picker__toolbar">
          <div className="search-input workflow-gallery-picker__search">
            <Search size={15} aria-hidden="true" />
            <input
              type="search"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder={t("Search gallery images…")}
              aria-label={t("Search gallery images…")}
            />
          </div>
          <span className="u-mono-meta workflow-slot-count">
            {selectedIds.length} / {multiple ? maxSelect : 1}
          </span>
        </div>

        {error && (
          <Notice tone="danger" compact role="alert">
            {error}
          </Notice>
        )}

        <div className="workflow-gallery-picker__grid-wrap">
          {loading && images.length === 0 ? (
            <EmptyState as="div" compact description={t("Loading gallery images…")} />
          ) : images.length === 0 ? (
            <EmptyState as="div" compact description={t("No gallery images found.")} />
          ) : (
            <>
              <div className="workflow-gallery-picker__grid">
                {images.map((image) => {
                  const selectedIdx = selectedIds.indexOf(image.id);
                  const isSelected = selectedIdx !== -1;
                  return (
                    <Tooltip key={image.id} label={fileName(image.path)} placement="top">
                      <button
                        type="button"
                        className={`workflow-gallery-picker__card ${isSelected ? "is-selected" : ""}`}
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
                          <span className="badge workflow-gallery-picker__badge">
                            {multiple ? selectedIdx + 1 : <Check size={12} />}
                          </span>
                        )}
                      </button>
                    </Tooltip>
                  );
                })}
              </div>
              {nextCursor && (
                <div className="workflow-gallery-picker__more">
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

        <footer className="workflow-editor-modal__foot">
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
