import { Check, Download, Heart, MessagesSquare } from "lucide-react";
import { memo } from "react";

import { useI18n } from "../../../i18n";
import { Tooltip } from "../../../components/ui/Tooltip";
import { IconButton } from "../../../components/ui";
import { fileName, formatRelativeTime } from "../../../lib/format";
import { GRID_THUMBNAIL_SIDES, thumbnailSrcSet, thumbnailUrl } from "../../../lib/images";
import type { ImageRecord } from "../../../types/api";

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
  onQuickSelect?: (id: string, extend: boolean) => void;
  onQuickEdit?: (imageId: string) => void;
  onToggleFavorite: (image: ImageRecord) => void;
  tileWidth?: number;
  tileHeight?: number;
}

export const GalleryCard = memo(function GalleryCard({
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
  onQuickSelect,
  onQuickEdit,
  onToggleFavorite,
  tileWidth,
  tileHeight,
}: GalleryCardProps) {
  const { locale, t } = useI18n();
  const favorite = image.favorite === true;
  const justified = Boolean(tileWidth && tileHeight);
  return (
    <article
      className={`gallery-card flex min-w-0 ${justified ? "gallery-card--justified flex-none rounded-xs overflow-hidden" : ""} ${selected ? "is-selected" : ""} ${selectable ? "is-selectable" : ""}`.trim()}
      data-gallery-id={image.id}
      role="listitem"
      aria-posinset={position}
      aria-setsize={total}
      style={
        justified
          ? { width: `${tileWidth}px`, height: `${tileHeight}px` }
          : undefined
      }
    >
      <button
        type="button"
        className="gallery-card__button block w-full p-0 bg-surface-3 border-0 rounded-none overflow-hidden text-left cursor-pointer focus-visible:relative focus-visible:z-1"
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
        <span className="gallery-card__image relative block aspect-square bg-surface-3 overflow-hidden">
          <img
            className="media-cover"
            src={thumbnailUrl(image, GRID_THUMBNAIL_SIDES[1])}
            srcSet={thumbnailSrcSet(image)}
            sizes={sizes}
            alt={image.path}
            loading={eager ? "eager" : "lazy"}
            decoding="async"
            fetchPriority={highPriority ? "high" : "auto"}
            draggable={false}
          />
          <span
            className={`media-pill absolute top-[9px] left-[9px] border-0 tracking-[0.12em] ${
              image.origin === "job"
                ? "bg-accent text-accent-contrast"
                : image.origin === "idle"
                  ? "bg-ink text-paper"
                  : "bg-media/72"
            }`}
          >
            {image.origin === "job"
              ? t("Studio")
              : image.origin === "idle"
                ? t("Idle")
                : t("Source")}
          </span>
          <span className="media-card__overlay gallery-card__meta absolute grid gap-0.5 text-media-ink">
            <strong className="u-truncate text-xs font-semibold tracking-[-0.01em]">{fileName(image.path)}</strong>
            <span className="flex items-center justify-between gap-2.5 text-media-muted font-mono text-2xs tracking-[0.04em] whitespace-nowrap">
              {image.width} × {image.height}
              <time dateTime={image.modified_at}>
                {formatRelativeTime(image.modified_at, locale)}
              </time>
            </span>
          </span>
        </span>
      </button>
      {onQuickSelect && (
        <IconButton
          variant="media"
          size="sm"
          tooltip={false}
          className={`gallery-card__check top-2 right-2 size-6 absolute z-2 rounded-sm border-[1.5px] text-accent-contrast hover:scale-[1.04] ${
            selected
              ? "is-on bg-accent border-accent"
              : "border-media-line-strong hover:border-media-ink"
          } ${selectable ? "is-visible" : ""}`.trim()}
          onClick={(event) => {
            event.stopPropagation();
            onQuickSelect(image.id, event.shiftKey);
          }}
          aria-pressed={selected}
          label={t(selected ? "Deselect {path}" : "Select {path}", {
            path: image.path,
          })}
        >
          {selected && <Check size={13} aria-hidden="true" />}
        </IconButton>
      )}
      {!selectable && (
        <div className="gallery-card__quick right-10 bottom-2 absolute z-2 inline-flex items-center gap-1">
          {onQuickEdit && (
            <IconButton
              variant="media"
              size="sm"
              tooltip={t("Chat edit")}
              tooltipPlacement="top"
              className="border-transparent"
              onClick={(event) => {
                event.stopPropagation();
                onQuickEdit(image.id);
              }}
              label={t("Quick edit {path}", { path: image.path })}
            >
              <MessagesSquare size={14} aria-hidden="true" />
            </IconButton>
          )}
          <Tooltip label={t("Download image")} placement="top">
            <a
              className="media-btn media-btn--sm border-transparent"
              href={image.urls.image}
              download
              onClick={(event) => event.stopPropagation()}
              aria-label={t("Download {path}", { path: image.path })}
            >
              <Download size={14} aria-hidden="true" />
            </a>
          </Tooltip>
        </div>
      )}
      <IconButton
        variant="media"
        size="sm"
        tooltip={false}
        className={`media-btn--fav gallery-card__favorite hover:scale-110 active:scale-[0.88] ${favorite ? "is-on" : ""}`.trim()}
        onClick={() => onToggleFavorite(image)}
        disabled={favoritePending}
        aria-busy={favoritePending}
        aria-pressed={favorite}
        label={t(favorite ? "Unsave {path}" : "Save {path}", {
          path: image.path,
        })}
      >
        <Heart size={15} aria-hidden="true" />
      </IconButton>
    </article>
  );
});
