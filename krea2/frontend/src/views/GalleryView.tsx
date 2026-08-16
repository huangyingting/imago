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
import type { ImageRecord } from "../types/api";

interface GalleryViewProps {
  onToast: (message: string, tone?: "success" | "error" | "info") => void;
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
  const [selected, setSelected] = useState<ImageRecord | null>(null);
  const controllerRef = useRef<AbortController | null>(null);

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

  const handleDeleted = (image: ImageRecord) => {
    setImages((current) => current.filter((item) => item.id !== image.id));
    setSelected(null);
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
        <div className="gallery-grid gallery-grid--loading" aria-label="Loading gallery">
          {Array.from({ length: 9 }, (_, index) => (
            <div
              className="gallery-card gallery-card--skeleton skeleton"
              key={index}
            />
          ))}
        </div>
      ) : images.length > 0 ? (
        <>
          <section className="gallery-grid" aria-label="Image gallery">
            {images.map((image) => (
              <article className="gallery-card" key={image.id}>
                <button
                  type="button"
                  className="gallery-card__button"
                  onClick={() => setSelected(image)}
                  aria-label={`View details for ${image.path}`}
                >
                  <span className="gallery-card__image">
                    <img
                      src={image.urls.thumbnail}
                      alt={image.path}
                      loading="lazy"
                      width={image.width}
                      height={image.height}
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
          onClose={() => setSelected(null)}
          onDeleted={handleDeleted}
          onToast={onToast}
        />
      )}
    </div>
  );
}
