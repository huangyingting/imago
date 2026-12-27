import { memo, useEffect, useMemo, useRef } from "react";

import { useI18n } from "../../i18n";
import { fileName } from "../../lib/format";
import { thumbnailSource } from "../../lib/images";
import type { ImageRecord } from "../../types/api";

const FILMSTRIP_WINDOW_RADIUS = 25;

interface LightboxFilmstripProps {
  items: readonly ImageRecord[];
  activeId: string;
  onSelect: (image: ImageRecord) => void;
  onPointerEnter?: () => void;
  onPointerLeave?: () => void;
}

export const LightboxFilmstrip = memo(function LightboxFilmstrip({
  items,
  activeId,
  onSelect,
  onPointerEnter,
  onPointerLeave,
}: LightboxFilmstripProps) {
  const { t } = useI18n();
  const trackRef = useRef<HTMLDivElement>(null);
  const activeButtonRef = useRef<HTMLButtonElement>(null);
  const didMountScrollRef = useRef(false);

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
    const track = trackRef.current;
    const button = activeButtonRef.current;
    if (!track || !button) {
      return;
    }
    const behavior: ScrollBehavior = didMountScrollRef.current
      ? "smooth"
      : "instant";
    didMountScrollRef.current = true;
    const maxScroll = Math.max(0, track.scrollWidth - track.clientWidth);
    const targetLeft = Math.min(
      maxScroll,
      Math.max(
        0,
        button.offsetLeft + button.offsetWidth / 2 - track.clientWidth / 2,
      ),
    );
    if (typeof track.scrollTo === "function") {
      track.scrollTo({ left: targetLeft, behavior });
    } else {
      track.scrollLeft = targetLeft;
    }
  }, [activeId]);

  if (items.length <= 1) {
    return null;
  }

  return (
    <div
      className="media-panel lightbox-filmstrip w-fit min-w-0 overflow-hidden py-1.5 px-2"
      data-lightbox-hud="true"
      onPointerEnter={onPointerEnter}
      onPointerLeave={onPointerLeave}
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
        className="lightbox-filmstrip__track flex snap-x snap-proximity overflow-x-auto overflow-y-hidden relative items-center gap-1.5 w-full max-w-full p-0.5 scroll-none"
        role="group"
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
              aria-current={active ? "true" : undefined}
              aria-label={fileName(item.path)}
              className={`lightbox-filmstrip__item snap-center relative flex-none p-0 rounded-sm overflow-hidden cursor-pointer ${active ? "is-active" : ""}`.trim()}
              onClick={() => {
                if (!active) {
                  onSelect(item);
                }
              }}
            >
              <img
                className="media-cover pointer-events-none"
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
