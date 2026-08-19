import {
  CircleAlert,
  Images,
  LoaderCircle,
  RefreshCw,
} from "lucide-react";
import {
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";

import { ImageDetailDrawer } from "../components/ImageDetailDrawer";
import { Tooltip } from "../components/Tooltip";
import type { NotificationInput } from "../hooks/useNotifications";
import { ApiError, api, errorMessage } from "../lib/api";
import {
  fileName,
  formatRelativeTime,
} from "../lib/format";
import {
  GRID_THUMBNAIL_SIDES,
  previewSource,
  thumbnailSrcSet,
  thumbnailUrl,
} from "../lib/images";
import type { ImageRecord } from "../types/api";

export interface GalleryFocus {
  /** Absolute path reported by the job that produced the image. */
  path: string;
  /** Distinguishes repeat requests for the same path. */
  token: number;
}

interface GalleryViewProps {
  /** Bumped by the live event stream when the service writes new images. */
  revision: number;
  /** Opens a specific image as soon as the catalog reports it. */
  focus?: GalleryFocus | null;
  /** Clears a consumed one-shot focus request in the parent. */
  onFocusHandled?: (token: number) => void;
  onNotify: (input: NotificationInput) => void;
}

type Density = "compact" | "cozy" | "roomy";

const DENSITIES: Array<{ id: Density; label: string; sizes: string }> = [
  {
    id: "compact",
    label: "Dense",
    sizes: "(max-width: 430px) 40vw, (max-width: 980px) 25vw, 150px",
  },
  {
    id: "cozy",
    label: "Standard",
    sizes: "(max-width: 430px) 45vw, (max-width: 980px) 33vw, 240px",
  },
  {
    id: "roomy",
    label: "Large",
    sizes: "(max-width: 430px) 90vw, (max-width: 980px) 50vw, 340px",
  },
];

const DENSITY_KEY = "krea2-studio-density";

function initialDensity(): Density {
  if (typeof window === "undefined") {
    return "cozy";
  }
  try {
    const stored = window.localStorage.getItem(DENSITY_KEY);
    if (stored === "compact" || stored === "cozy" || stored === "roomy") {
      return stored;
    }
  } catch {
    /* Persistence is best effort only. */
  }
  return "cozy";
}

function compareImages(left: ImageRecord, right: ImageRecord): number {
  const descending = (first: string, second: string) =>
    first === second ? 0 : first > second ? -1 : 1;
  const modified = descending(left.modified_at, right.modified_at);
  if (modified !== 0) {
    return modified;
  }
  const origin = descending(left.origin, right.origin);
  return origin || descending(left.path, right.path);
}

export function mergeImages(current: ImageRecord[], next: ImageRecord[]) {
  const images = new Map(current.map((image) => [image.id, image]));
  next.forEach((image) => images.set(image.id, image));
  return [...images.values()].sort(compareImages);
}

export function adjacentImageAfterDelete(
  images: ImageRecord[],
  deletedId: string,
): ImageRecord | null {
  const index = images.findIndex((image) => image.id === deletedId);
  if (index < 0) {
    return null;
  }
  return images[index + 1] ?? images[index - 1] ?? null;
}

export function cursorAfterDelete(
  images: ImageRecord[],
  deletedId: string,
  cursor: string | null,
): string | null {
  if (cursor !== deletedId) {
    return cursor;
  }
  const index = images.findIndex((image) => image.id === deletedId);
  return index > 0 ? images[index - 1].id : null;
}

/**
 * Splices a freshly fetched first page onto the front of the list. A new
 * render only invalidates the newest page, so the pages the reader already
 * scrolled through are kept instead of being dropped and re-fetched.
 */
export function refreshHead(
  current: ImageRecord[],
  head: ImageRecord[],
  hasMore: boolean,
) {
  if (!hasMore) {
    return head;
  }
  const fresh = new Set(head.map((image) => image.id));
  const oldest = head[head.length - 1];
  const tail = current.filter(
    (image) =>
      !fresh.has(image.id) &&
      (!oldest || image.modified_at <= oldest.modified_at),
  );
  return [...head, ...tail];
}

export function GalleryView({
  revision,
  focus = null,
  onFocusHandled,
  onNotify,
}: GalleryViewProps) {
  const [images, setImages] = useState<ImageRecord[]>([]);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [density, setDensity] = useState<Density>(initialDensity);
  const controllerRef = useRef<AbortController | null>(null);
  // Focus is an action request, not persistent selection state.
  const handledFocusRef = useRef<number | null>(null);
  const imagesRef = useRef<ImageRecord[]>(images);
  imagesRef.current = images;
  const inFlightRef = useRef(false);
  const sentinelRef = useRef<HTMLDivElement | null>(null);
  const observerRef = useRef<IntersectionObserver | null>(null);
  const attachSentinel = useCallback((node: HTMLDivElement | null) => {
    sentinelRef.current = node;
    const observer = observerRef.current;
    if (!observer) {
      return;
    }
    observer.disconnect();
    if (node) {
      observer.observe(node);
    }
  }, []);
  const sizes =
    DENSITIES.find((option) => option.id === density)?.sizes ??
    DENSITIES[1].sizes;
  const selectedIndex = selectedId
    ? images.findIndex((image) => image.id === selectedId)
    : -1;
  const selected = selectedIndex >= 0 ? images[selectedIndex] : null;
  const previousImage = selectedIndex > 0 ? images[selectedIndex - 1] : null;
  const nextImage =
    selectedIndex >= 0 && selectedIndex < images.length - 1
      ? images[selectedIndex + 1]
      : null;

  useEffect(() => {
    if (!selected) {
      return;
    }
    [previousImage, nextImage].forEach((neighbour) => {
      if (neighbour) {
        const preload = new Image();
        preload.decoding = "async";
        preload.src = previewSource(neighbour).src;
      }
    });
  }, [selected, previousImage, nextImage]);

  const fetchPage = useCallback(
    async (cursor: string | null, replace: boolean, keepTail = false) => {
      if (inFlightRef.current && !replace) {
        return;
      }
      controllerRef.current?.abort();
      const controller = new AbortController();
      controllerRef.current = controller;
      inFlightRef.current = true;
      if (replace) {
        setLoading(true);
      } else {
        setLoadingMore(true);
      }
      setError(null);
      try {
        const response = await api.images(50, cursor, controller.signal);
        const merged =
          replace && keepTail
            ? refreshHead(
                imagesRef.current,
                response.images,
                Boolean(response.next_cursor),
              )
            : null;
        setImages((current) => {
          if (merged) {
            return merged;
          }
          return replace ? response.images : mergeImages(current, response.images);
        });
        // A preserved tail already reaches further than the refreshed page,
        // so its cursor is the one that still points at unseen images.
        if (!merged || merged.length <= response.images.length) {
          setNextCursor(response.next_cursor);
        }
      } catch (nextError) {
        if (
          !(nextError instanceof DOMException) ||
          nextError.name !== "AbortError"
        ) {
          setError(nextError);
        }
      } finally {
        if (controllerRef.current === controller) {
          inFlightRef.current = false;
          if (!controller.signal.aborted) {
            setLoading(false);
            setLoadingMore(false);
          }
        }
      }
    },
    [],
  );

  useEffect(() => {
    void fetchPage(null, true);
    return () => controllerRef.current?.abort();
  }, [fetchPage]);

  useEffect(() => {
    if (revision > 0) {
      void fetchPage(null, true, true);
    }
  }, [fetchPage, revision]);

  useEffect(() => {
    if (
      !focus ||
      loading ||
      handledFocusRef.current === focus.token
    ) {
      return;
    }

    const controller = new AbortController();
    void api
      .resolveImage(focus.path, controller.signal)
      .then(({ image }) => {
        if (controller.signal.aborted) {
          return;
        }
        handledFocusRef.current = focus.token;
        setImages((current) => mergeImages(current, [image]));
        setSelectedId(image.id);
        onFocusHandled?.(focus.token);
      })
      .catch((cause: unknown) => {
        if (cause instanceof DOMException && cause.name === "AbortError") {
          return;
        }
        handledFocusRef.current = focus.token;
        const missing = cause instanceof ApiError && cause.status === 404;
        onNotify({
          key: `gallery:focus:${focus.token}`,
          tone: "error",
          title: missing ? "Image no longer available" : "Could not open image",
          description: missing
            ? "The generated file is no longer in local storage."
            : errorMessage(cause),
        });
        onFocusHandled?.(focus.token);
      });
    return () => controller.abort();
  }, [focus, loading, onFocusHandled, onNotify]);

  const canLoadMore = Boolean(nextCursor) && !loading && !loadingMore && !error;
  const readyRef = useRef({ nextCursor, canLoadMore });
  readyRef.current = { nextCursor, canLoadMore };

  useEffect(() => {
    if (typeof IntersectionObserver === "undefined") {
      return;
    }
    const observer = new IntersectionObserver(
      (entries) => {
        const { nextCursor: cursor, canLoadMore: ready } = readyRef.current;
        if (entries.some((entry) => entry.isIntersecting) && cursor && ready) {
          void fetchPage(cursor, false);
        }
      },
      { rootMargin: "900px 0px" },
    );
    observerRef.current = observer;
    if (sentinelRef.current) {
      observer.observe(sentinelRef.current);
    }
    return () => {
      observer.disconnect();
      observerRef.current = null;
    };
  }, [fetchPage]);

  useEffect(() => {
    const node = sentinelRef.current;
    if (!node || !nextCursor || !canLoadMore) {
      return;
    }
    if (node.getBoundingClientRect().top <= window.innerHeight + 900) {
      void fetchPage(nextCursor, false);
    }
  }, [canLoadMore, fetchPage, images.length, nextCursor]);

  const changeDensity = (next: Density) => {
    setDensity(next);
    try {
      window.localStorage.setItem(DENSITY_KEY, next);
    } catch {
      /* Persistence is best effort only. */
    }
  };

  const handleDeleted = (image: ImageRecord) => {
    const listed = imagesRef.current;
    const adjacent = adjacentImageAfterDelete(listed, image.id);
    controllerRef.current?.abort();
    controllerRef.current = null;
    inFlightRef.current = false;
    setLoading(false);
    setLoadingMore(false);
    setError(null);
    setNextCursor((cursor) =>
      cursorAfterDelete(listed, image.id, cursor),
    );
    setImages((current) => current.filter((item) => item.id !== image.id));
    setSelectedId(adjacent?.id ?? null);
  };

  return (
    <div className="view gallery-view">
      <header className="view-header gallery-header">
        <div>
          <p className="eyebrow">Local gallery</p>
          <h1>Gallery</h1>
        </div>
        <div className="gallery-header__actions">
          {images.length > 0 && (
            <span className="count-chip">
              {images.length.toLocaleString()}
              {nextCursor ? "+" : ""}
            </span>
          )}
          <div
            className="segmented"
            role="group"
            aria-label="Gallery tile size"
          >
            {DENSITIES.map((option) => (
              <button
                type="button"
                key={option.id}
                className={`segmented__option ${
                  density === option.id ? "is-active" : ""
                }`}
                onClick={() => changeDensity(option.id)}
                aria-pressed={density === option.id}
              >
                {option.label}
              </button>
            ))}
          </div>
          <Tooltip label="Refresh gallery" placement="bottom">
            <button
              type="button"
              className="icon-button"
              onClick={() => void fetchPage(null, true)}
              disabled={loading}
              aria-label="Refresh gallery"
            >
              <RefreshCw
                size={17}
                className={loading ? "spin" : undefined}
                aria-hidden="true"
              />
            </button>
          </Tooltip>
        </div>
      </header>

      {Boolean(error) && images.length > 0 && (
        <div className="notice notice--warning">
          <CircleAlert size={17} aria-hidden="true" />
          <span>
            The gallery may be incomplete. {errorMessage(error)}
          </span>
          <button
            type="button"
            className="text-button"
            onClick={() => void fetchPage(null, true)}
          >
            Retry
          </button>
        </div>
      )}

      {loading && images.length === 0 ? (
        <div
          className="gallery-grid gallery-grid--loading"
          data-density={density}
          aria-label="Loading gallery"
        >
          {Array.from({ length: 12 }, (_, index) => (
            <div
              className="gallery-card gallery-card--skeleton skeleton"
              key={index}
            />
          ))}
        </div>
      ) : images.length > 0 ? (
        <>
          <section
            className="gallery-grid"
            data-density={density}
            aria-label="Image gallery"
          >
            {images.map((image, index) => (
              <article className="gallery-card" key={image.id}>
                <button
                  type="button"
                  className="gallery-card__button"
                  onClick={() => setSelectedId(image.id)}
                  aria-label={`View details for ${image.path}`}
                >
                  <span className="gallery-card__image">
                    <img
                      src={thumbnailUrl(image, GRID_THUMBNAIL_SIDES[1])}
                      srcSet={thumbnailSrcSet(image)}
                      sizes={sizes}
                      alt={image.path}
                      loading={index < 8 ? "eager" : "lazy"}
                      decoding="async"
                      fetchPriority={index < 4 ? "high" : "auto"}
                      draggable={false}
                    />
                    <span
                      className={`origin-badge origin-badge--${image.origin}`}
                    >
                      {image.origin === "job" ? "Studio" : "Source"}
                    </span>
                    <span className="gallery-card__meta">
                      <strong>{fileName(image.path)}</strong>
                      <span>
                        {image.width} × {image.height}
                        <time dateTime={image.modified_at}>
                          {formatRelativeTime(image.modified_at)}
                        </time>
                      </span>
                    </span>
                  </span>
                </button>
              </article>
            ))}
          </section>

          <div className="gallery-sentinel" ref={attachSentinel}>
            {loadingMore && (
              <span className="gallery-sentinel__status">
                <LoaderCircle size={15} className="spin" aria-hidden="true" />
                Loading more
              </span>
            )}
            {!loadingMore && !nextCursor && images.length > 12 && (
              <span className="gallery-sentinel__status gallery-sentinel__status--end">
                End of library
              </span>
            )}
          </div>
        </>
      ) : error ? (
        <section className="empty-state panel">
          <span className="empty-state__icon">
            <CircleAlert size={24} aria-hidden="true" />
          </span>
          <h2>Gallery unavailable</h2>
          <p>{errorMessage(error)}</p>
          <button
            type="button"
            className="button button--secondary"
            onClick={() => void fetchPage(null, true)}
          >
            <RefreshCw size={16} aria-hidden="true" />
            Try again
          </button>
        </section>
      ) : (
        <section className="empty-state panel">
          <span className="empty-state__icon">
            <Images size={24} aria-hidden="true" />
          </span>
          <h2>Your visual library starts here</h2>
          <p>Generated and imported images will appear in this local gallery.</p>
        </section>
      )}

      {selected && (
        <ImageDetailDrawer
          image={selected}
          onClose={() => setSelectedId(null)}
          onDeleted={handleDeleted}
          onNotify={onNotify}
          onPrevious={
            previousImage ? () => setSelectedId(previousImage.id) : null
          }
          onNext={nextImage ? () => setSelectedId(nextImage.id) : null}
          position={selectedIndex + 1}
          total={images.length}
        />
      )}
    </div>
  );
}
