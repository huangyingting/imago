import { Check, Heart } from "lucide-react";
import { memo } from "react";

import { useI18n } from "../i18n";
import { fileName, formatRelativeTime } from "../lib/format";
import { GRID_THUMBNAIL_SIDES, thumbnailSrcSet, thumbnailUrl } from "../lib/images";
import type { ImageRecord } from "../types/api";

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
  onToggleFavorite: (image: ImageRecord) => void;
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
  onToggleFavorite,
}: GalleryCardProps) {
  const { locale, t } = useI18n();
  const favorite = image.favorite === true;
  return (
    <article
      className={`gallery-card ${selected ? "is-selected" : ""}`.trim()}
      data-gallery-id={image.id}
      role="listitem"
      aria-posinset={position}
      aria-setsize={total}
    >
      <button
        type="button"
        className="gallery-card__button"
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
        <span className="gallery-card__image">
          <img
            src={thumbnailUrl(image, GRID_THUMBNAIL_SIDES[1])}
            srcSet={thumbnailSrcSet(image)}
            sizes={sizes}
            alt={image.path}
            loading={eager ? "eager" : "lazy"}
            decoding="async"
            fetchPriority={highPriority ? "high" : "auto"}
            draggable={false}
          />
          {selectable && (
            <span
              className={`gallery-card__check ${
                selected ? "is-on" : ""
              }`.trim()}
              aria-hidden="true"
            >
              {selected && <Check size={14} />}
            </span>
          )}
          <span className={`origin-badge origin-badge--${image.origin}`}>
            {image.origin === "job"
              ? t("Studio")
              : image.origin === "idle"
                ? t("Idle")
                : t("Source")}
          </span>
          <span className="gallery-card__meta">
            <strong>{fileName(image.path)}</strong>
            <span>
              {image.width} × {image.height}
              <time dateTime={image.modified_at}>
                {formatRelativeTime(image.modified_at, locale)}
              </time>
            </span>
          </span>
        </span>
      </button>
      <button
        type="button"
        className={`gallery-card__favorite ${favorite ? "is-on" : ""}`.trim()}
        onClick={() => onToggleFavorite(image)}
        disabled={favoritePending}
        aria-busy={favoritePending}
        aria-pressed={favorite}
        aria-label={t(favorite ? "Unsave {path}" : "Save {path}", {
          path: image.path,
        })}
      >
        <Heart size={15} aria-hidden="true" />
      </button>
    </article>
  );
});
