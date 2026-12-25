import { memo, useEffect, useMemo, useRef } from "react";

import { useI18n } from "../i18n";
import { fileName } from "../lib/format";
import { thumbnailSource } from "../lib/images";
import type { ImageRecord } from "../types/api";

const FILMSTRIP_WINDOW_RADIUS = 25;

interface LightboxFilmstripProps {
  items: readonly ImageRecord[];
  activeId: string;
  onSelect: (image: ImageRecord) => void;
}

export const LightboxFilmstrip = memo(function LightboxFilmstrip({
  items,
  activeId,
  onSelect,
}: LightboxFilmstripProps) {
  const { t } = useI18n();
  const trackRef = useRef<HTMLDivElement>(null);
  const activeButtonRef = useRef<HTMLButtonElement>(null);

  const visibleItems = useMemo(() => {
    if (items.length <= FILMSTRIP_WINDOW_RADIUS * 2 + 1) {
      return items;
    }
    const activeIndex = items.findIndex((item) => item.id === activeId);
    const center = activeIndex >= 0 ? activeIndex : 0;
    const start = Math.max(0, center - FILMSTRIP_WINDOW_RADIUS);
    const end = Math.min(items.length, center + FILMSTRIP_WINDOW_RADIUS + 1);
    return items.slice(start, end);
  }, [items, activeId]);

  useEffect(() => {
    const button = activeButtonRef.current;
    if (!button || typeof button.scrollIntoView !== "function") {
      return;
    }
    button.scrollIntoView({
      inline: "center",
      block: "nearest",
      behavior: "smooth",
    });
  }, [activeId]);

  if (items.length <= 1) {
    return null;
  }

  return (
    <div
      className="lightbox-filmstrip"
      data-lightbox-hud="true"
      onWheel={(event) => {
        event.stopPropagation();
        const track = trackRef.current;
        if (!track) return;
        if (Math.abs(event.deltaY) > Math.abs(event.deltaX)) {
          track.scrollLeft += event.deltaY;
        }
      }}
    >
      <div
        ref={trackRef}
        className="lightbox-filmstrip__track"
        role="listbox"
        aria-label={t("Image filmstrip")}
      >
        {visibleItems.map((item) => {
          const active = item.id === activeId;
          const thumb = thumbnailSource(item, 256);
          return (
            <button
              key={`${item.id}:${item.revision}`}
              ref={active ? activeButtonRef : undefined}
              type="button"
              role="option"
              aria-selected={active}
              aria-current={active ? "true" : undefined}
              aria-label={fileName(item.path)}
              className={`lightbox-filmstrip__item ${active ? "is-active" : ""}`.trim()}
              onClick={() => {
                if (!active) {
                  onSelect(item);
                }
              }}
            >
              <img
                src={thumb.src}
                width={thumb.width}
                height={thumb.height}
                alt=""
                loading="lazy"
                decoding="async"
                draggable={false}
              />
            </button>
          );
        })}
      </div>
    </div>
  );
});
