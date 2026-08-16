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
import { api, errorMessage } from "../lib/api";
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

interface GalleryViewProps {
  onToast: (message: string, tone?: "success" | "error" | "info") => void;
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

function mergeImages(current: ImageRecord[], next: ImageRecord[]) {
  const images = new Map(current.map((image) => [image.id, image]));
  next.forEach((image) => images.set(image.id, image));
  return [...images.values()];
}

export function GalleryView({ onToast }: GalleryViewProps) {
  const [images, setImages] = useState<ImageRecord[]>([]);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [density, setDensity] = useState<Density>(initialDensity);
  const controllerRef = useRef<AbortController | null>(null);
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
    async (cursor: string | null, replace: boolean) => {
      controllerRef.current?.abort();
      const controller = new AbortController();
      controllerRef.current = controller;
      if (replace) {
        setLoading(true);
      } else {
        setLoadingMore(true);
      }
      setError(null);
      try {
        const response = await api.images(50, cursor, controller.signal);
        setImages((current) =>
          replace
            ? response.images
            : mergeImages(current, response.images),
        );
        setNextCursor(response.next_cursor);
      } catch (nextError) {
        if (
          !(nextError instanceof DOMException) ||
          nextError.name !== "AbortError"
        ) {
          setError(nextError);
        }
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false);
          setLoadingMore(false);
        }
      }
    },
    [],
  );

  useEffect(() => {
    void fetchPage(null, true);
    return () => controllerRef.current?.abort();
  }, [fetchPage]);

  const changeDensity = (next: Density) => {
    setDensity(next);
    try {
      window.localStorage.setItem(DENSITY_KEY, next);
    } catch {
      /* Persistence is best effort only. */
    }
  };

  const handleDeleted = (image: ImageRecord) => {
    setImages((current) => current.filter((item) => item.id !== image.id));
    setSelectedId(null);
  };

  return (
    <div className="view gallery-view">
      <header className="view-header gallery-header">
        <div>
          <p className="eyebrow">Generated locally</p>
          <h1>Gallery</h1>
          <p>
            Browse source and Studio images, inspect every setting, and keep
            only what matters.
          </p>
        </div>
        <div className="gallery-header__actions">
          {images.length > 0 && (
            <span>
              {images.length.toLocaleString()}{" "}
              {images.length === 1 ? "image" : "images"} loaded
            </span>
          )}
          <button
            type="button"
            className="button button--secondary"
            onClick={() => void fetchPage(null, true)}
            disabled={loading}
          >
            <RefreshCw
              size={16}
              className={loading ? "spin" : undefined}
              aria-hidden="true"
            />
            Refresh
          </button>
        </div>
      </header>

      <div className="gallery-toolbar">
        <span className="gallery-toolbar__label">
          Thumbnails stream as WebP · previews load on open
        </span>
        <div
          className="density-toggle"
          role="group"
          aria-label="Gallery tile size"
        >
          {DENSITIES.map((option) => (
            <button
              type="button"
              key={option.id}
              className={`density-toggle__option ${
                density === option.id ? "is-active" : ""
              }`}
              onClick={() => changeDensity(option.id)}
              aria-pressed={density === option.id}
            >
              {option.label}
            </button>
          ))}
        </div>
      </div>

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
                  </span>
                  <span className="gallery-card__caption">
                    <strong title={image.path}>{fileName(image.path)}</strong>
                    <span>
                      {image.width} × {image.height}
                      <time
                        dateTime={image.modified_at}
                        title={new Date(image.modified_at).toLocaleString()}
                      >
                        {formatRelativeTime(image.modified_at)}
                      </time>
                    </span>
                  </span>
                </button>
              </article>
            ))}
          </section>

          {nextCursor && (
            <div className="load-more">
              <button
                type="button"
                className="button button--secondary"
                onClick={() => void fetchPage(nextCursor, false)}
                disabled={loadingMore}
              >
                {loadingMore && (
                  <LoaderCircle
                    size={16}
                    className="spin"
                    aria-hidden="true"
                  />
                )}
                {loadingMore ? "Loading…" : "Load more"}
              </button>
            </div>
          )}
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
          onToast={onToast}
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
