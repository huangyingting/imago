import { CircleAlert, Images, LoaderCircle, RefreshCw, X } from "lucide-react";
import type { KeyboardEvent } from "react";

import { GalleryCard } from "../../../components/GalleryCard";
import { EmptyState } from "../../../components/ui";
import type { useGalleryWindow } from "../../../hooks/useGalleryWindow";
import type { useJustifiedGalleryWindow } from "../../../hooks/useJustifiedGalleryWindow";
import { useI18n } from "../../../i18n";
import { errorMessage } from "../../../lib/api";
import type { ImageRecord } from "../../../types/api";
import type { GalleryAspect, GalleryDensity } from "../domain";

export interface GalleryGridStageProps {
  loading: boolean;
  loadingMore: boolean;
  error: unknown;
  imagesCount: number;
  visibleImages: ImageRecord[];
  nextCursor: string | null;
  density: GalleryDensity;
  aspectMode: GalleryAspect;
  sizes: string;
  selectionMode: boolean;
  selectedIds: ReadonlySet<string>;
  favoritePendingIds: ReadonlySet<string>;
  favoritesOnly: boolean;
  filtersActive: boolean;
  windowing: ReturnType<typeof useGalleryWindow>;
  justifiedWindowing: ReturnType<typeof useJustifiedGalleryWindow<ImageRecord>>;
  attachSentinel: (node: HTMLDivElement | null) => void;
  onGridKeyDown: (event: KeyboardEvent<HTMLElement>) => void;
  onCardActivate: (id: string, extend: boolean) => void;
  onQuickSelect: (id: string, extend: boolean) => void;
  onOpenChatEdit?: (imageId: string) => void;
  onToggleFavorite: (image: ImageRecord) => void;
  onRetry: () => void;
  onClearFilters: () => void;
}

export function GalleryGridStage({
  loading,
  loadingMore,
  error,
  imagesCount,
  visibleImages,
  nextCursor,
  density,
  aspectMode,
  sizes,
  selectionMode,
  selectedIds,
  favoritePendingIds,
  favoritesOnly,
  filtersActive,
  windowing,
  justifiedWindowing,
  attachSentinel,
  onGridKeyDown,
  onCardActivate,
  onQuickSelect,
  onOpenChatEdit,
  onToggleFavorite,
  onRetry,
  onClearFilters,
}: GalleryGridStageProps) {
  const { locale, t } = useI18n();

  if (loading && imagesCount === 0) {
    return (
      <div
        className="gallery-grid gallery-grid--loading"
        data-density={density}
        aria-label={t("Loading gallery")}
      >
        {Array.from({ length: 12 }, (_, index) => (
          <div
            className="gallery-card flex min-w-0 aspect-square animate-none rounded-none skeleton"
            key={index}
          />
        ))}
      </div>
    );
  }

  if (imagesCount > 0) {
    return (
      <>
        <p className="sr-only" id="gallery-keyboard-help">
          {t(
            "Use arrow keys to move between images, Page Up and Page Down to move by a screen, Home and End to reach the first and last loaded images, or Delete to remove the focused image.",
          )}
        </p>
        {aspectMode === "natural" ? (
          <section
            className="gallery-grid gallery-grid--justified flex-col"
            ref={justifiedWindowing.attachGrid}
            data-density={density}
            role="list"
            aria-label={t("Image gallery")}
            aria-describedby="gallery-keyboard-help"
            aria-keyshortcuts="ArrowUp ArrowDown ArrowLeft ArrowRight PageUp PageDown Home End Delete"
            onKeyDown={onGridKeyDown}
          >
            {justifiedWindowing.topSpace > 0 && (
              <div
                className="gallery-grid__space col-span-full h-[var(--gallery-space,_0px)] pointer-events-none"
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
                className="flex items-stretch gap-1.5 min-w-0"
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
                    onSelect={onCardActivate}
                    onQuickSelect={onQuickSelect}
                    onQuickEdit={onOpenChatEdit}
                    onToggleFavorite={onToggleFavorite}
                    tileWidth={tile.width}
                    tileHeight={tile.height}
                  />
                ))}
              </div>
            ))}
            {justifiedWindowing.bottomSpace > 0 && (
              <div
                className="gallery-grid__space col-span-full h-[var(--gallery-space,_0px)] pointer-events-none"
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
            onKeyDown={onGridKeyDown}
          >
            {windowing.segments.flatMap((segment) => {
              if (segment.kind === "space") {
                return [
                  <div
                    key={`space-${segment.row}`}
                    className="gallery-grid__space col-span-full h-[var(--gallery-space,_0px)] pointer-events-none"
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
                      onSelect={onCardActivate}
                      onQuickSelect={onQuickSelect}
                      onQuickEdit={onOpenChatEdit}
                      onToggleFavorite={onToggleFavorite}
                    />
                  )),
                ...Array.from({ length: segment.padding }, (_, index) => (
                  <div
                    className="aspect-square invisible pointer-events-none"
                    aria-hidden="true"
                    key={`pad-${segment.row}-${index}`}
                  />
                )),
              ];
            })}
          </section>
        )}

        <div className="gallery-sentinel flex justify-center items-center min-h-[46px] py-1 px-0" ref={attachSentinel}>
          {loadingMore && (
            <span className="u-eyebrow inline-flex items-center gap-2 tracking-[0.14em] animate-[fade_0.2s_var(--ease)]">
              <LoaderCircle size={15} className="spin" aria-hidden="true" />
              {t("Loading more")}
            </span>
          )}
          {!loadingMore && !nextCursor && imagesCount > 12 && (
            <span className="u-eyebrow inline-flex items-center gap-2 tracking-[0.14em] opacity-60 animate-[fade_0.2s_var(--ease)]">
              {t("End of library")}
            </span>
          )}
        </div>
      </>
    );
  }

  if (error) {
    return (
      <EmptyState
        panel
        icon={<CircleAlert size={24} />}
        title={t("Gallery unavailable")}
        description={errorMessage(error, locale)}
        action={
          <button
            type="button"
            className="button button--secondary"
            onClick={onRetry}
          >
            <RefreshCw size={16} aria-hidden="true" />
            {t("Try again")}
          </button>
        }
      />
    );
  }

  return (
    <EmptyState
      panel
      icon={<Images size={24} />}
      title={
        favoritesOnly
          ? t("Nothing saved yet")
          : filtersActive
            ? t("No images match")
            : t("Your visual library starts here")
      }
      description={
        favoritesOnly
          ? t("Use the heart on a tile to keep the frames worth returning to.")
          : filtersActive
            ? t("Try a different prompt, filename, model, or image source.")
            : t("Generated and imported images will appear in this local gallery.")
      }
      action={
        filtersActive ? (
          <button
            type="button"
            className="button button--secondary"
            onClick={onClearFilters}
          >
            <X size={16} aria-hidden="true" />
            {t("Clear filters")}
          </button>
        ) : undefined
      }
    />
  );
}
