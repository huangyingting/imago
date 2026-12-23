import { Check, LoaderCircle, Search, X } from "lucide-react";
import { useCallback, useEffect, useState } from "react";

import { useI18n } from "../../../i18n";
import { api } from "../../../lib/api";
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
}

export function GalleryPickerModal({
  open,
  kind,
  multiple,
  maxSelect,
  slotTitle,
  onClose,
  onImported,
}: GalleryPickerModalProps) {
  const { t } = useI18n();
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
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (!signal?.aborted) {
          setLoading(false);
          setLoadingMore(false);
        }
      }
    },
    [debouncedQuery],
  );

  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    void fetchImages(null, true, controller.signal);
    return () => controller.abort();
  }, [open, fetchImages]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !importing) {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, importing, onClose]);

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
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setImporting(false);
    }
  };

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onClick={(event) => {
        if (event.target === event.currentTarget && !importing) onClose();
      }}
    >
      <div
        className="modal workflow-gallery-picker"
        role="dialog"
        aria-modal="true"
        aria-labelledby="workflow-gallery-picker-title"
      >
        <header className="workflow-editor-modal__head">
          <div>
            <h2 id="workflow-gallery-picker-title">
              {t("Pick from Gallery")} · {slotTitle}
            </h2>
            <p className="workflow-editor-modal__sub">
              {multiple
                ? t("Select up to {max} images directly from your gallery.", {
                    max: maxSelect,
                  })
                : t("Select a gallery image to bind to this slot.")}
            </p>
          </div>
          <button
            type="button"
            className="icon-button"
            aria-label={t("Close")}
            onClick={onClose}
            disabled={importing}
          >
            <X size={16} aria-hidden="true" />
          </button>
        </header>

        <div className="workflow-gallery-picker__toolbar">
          <div className="workflow-gallery-picker__search">
            <Search size={15} aria-hidden="true" />
            <input
              type="search"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder={t("Search gallery images…")}
              aria-label={t("Search gallery images…")}
            />
          </div>
          <span className="workflow-slot-count">
            {selectedIds.length} / {multiple ? maxSelect : 1}
          </span>
        </div>

        {error && (
          <p className="workflow-inline-error" role="alert">
            {error}
          </p>
        )}

        <div className="workflow-gallery-picker__grid-wrap">
          {loading && images.length === 0 ? (
            <div className="workflow-empty workflow-empty--compact">
              <p>{t("Loading gallery images…")}</p>
            </div>
          ) : images.length === 0 ? (
            <div className="workflow-empty workflow-empty--compact">
              <p>{t("No gallery images found.")}</p>
            </div>
          ) : (
            <>
              <div className="workflow-gallery-picker__grid">
                {images.map((image) => {
                  const selectedIdx = selectedIds.indexOf(image.id);
                  const isSelected = selectedIdx !== -1;
                  return (
                    <button
                      key={image.id}
                      type="button"
                      className={`workflow-gallery-picker__card ${isSelected ? "is-selected" : ""}`}
                      onClick={() => toggleSelect(image.id)}
                      aria-pressed={isSelected}
                      title={fileName(image.path)}
                    >
                      <img
                        src={thumbnailUrl(image, 256)}
                        alt={fileName(image.path)}
                        loading="lazy"
                      />
                      {isSelected && (
                        <span className="workflow-gallery-picker__badge">
                          {multiple ? selectedIdx + 1 : <Check size={12} />}
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
              {nextCursor && (
                <div className="workflow-gallery-picker__more">
                  <button
                    type="button"
                    className="button button--ghost button--sm"
                    disabled={loadingMore}
                    onClick={() => void fetchImages(nextCursor, false)}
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
            className="button button--ghost"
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
      </div>
    </div>
  );
}
